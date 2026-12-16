"""Super-group folds (v1) for leak-free cross-validation.

Two training scenes (stems; EO and IR of one stem are one
node) end in the same super-group when any of these holds:
1. scene similarity: in EO or IR, the best normalised cross-correlation of small grayscale
   thumbnails over shifts up to 25% of the frame reaches that modality's threshold, the 99th
   percentile of each test image's similarity to its nearest training image (test scenes are
   new sites, so this rarely joins two different sites);
2. identical label sets;
3. a shared physical hotspot: hotspot panels warped to 64x40, minus the median of the normal
   panels of their image, blurred and normalised; cosine similarity (best of 4 flips) at
   least the 99.9th percentile of normal-vs-normal residuals from different images.
Left out after a check (2026-10-09): 180-degree EO links (their threshold is lower, 0.874,
and they chain look-alike sites: largest group 185 -> 352 images) and crack identity (its
threshold is 0.727 and it chains everything into one 643-image group). A crack shares its
scene with that scene's IR, so hotspot identity also ties repeated cracks together.
Folds: the three largest super-groups get a fold each; the rest go greedily to the fold with
the fewest anomalies (groups with anomalies) or images (the others).

Usage: uv run python -m solar.supergroups   # writes configs/folds/v1.json
"""

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from solar.data import ANOMALY, MODALITIES, REPO, TEST_DIR, TRAIN_DIR, list_stems, load_labelme

VERSION = "v1"
K = 5
THUMB = {"EO": (48, 27), "IR": (40, 32)}
MAX_SHIFT = 0.25
PATCH = (64, 40)
OUT = REPO / "configs" / "folds" / f"{VERSION}.json"


def thumbs(split_dir, modality: str, rotate: bool = False) -> np.ndarray:
    w, h = THUMB[modality]
    out = []
    for s in list_stems(split_dir, modality):
        im = (
            Image.open(split_dir / modality / "image" / f"{s}.jpg")
            .convert("L")
            .resize((w, h), Image.BOX)
        )
        a = np.asarray(im, np.float32)
        if rotate:
            a = a[::-1, ::-1]
        a = a - a.mean()
        n = np.linalg.norm(a)
        out.append(a / n if n > 0 else a)
    return np.stack(out)


def _shift_rows(args) -> np.ndarray:
    fa_rows, fb, shape, rows, cols = args
    h2, w2 = shape
    out = np.empty((len(fa_rows), fb.shape[0]), np.float32)
    for i, fa in enumerate(fa_rows):
        cc = np.fft.irfft2(fa[None] * fb, s=(h2, w2))
        out[i] = cc[:, rows][:, :, cols].reshape(fb.shape[0], -1).max(axis=1)
    return out


def shift_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Max over shifts up to MAX_SHIFT of the zero-padded cross-correlation; a (n,h,w), b (m,h,w)."""
    _, h, w = a.shape
    fa = np.fft.rfft2(a, s=(2 * h, 2 * w)).astype(np.complex64)
    fb = np.conj(np.fft.rfft2(b, s=(2 * h, 2 * w))).astype(np.complex64)
    sy, sx = int(h * MAX_SHIFT), int(w * MAX_SHIFT)
    rows = np.r_[0 : sy + 1, 2 * h - sy : 2 * h]
    cols = np.r_[0 : sx + 1, 2 * w - sx : 2 * w]
    chunks = np.array_split(np.arange(len(fa)), 32)
    with ProcessPoolExecutor() as ex:
        parts = ex.map(_shift_rows, [(fa[c], fb, (2 * h, 2 * w), rows, cols) for c in chunks])
    return np.concatenate(list(parts))


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        return True


def _order_quad(pts) -> np.ndarray:
    p = np.asarray(pts, dtype=float)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def _rectify(img: Image.Image, quad: np.ndarray, size: tuple[int, int] = PATCH) -> np.ndarray:
    q = np.asarray(quad, float)
    top, left = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    if left > top:
        q = np.roll(q, -1, axis=0)  # long side on top
    w, h = size
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    a, b = [], []
    for (x, y), (u, v) in zip(dst, q, strict=True):
        a += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    coeffs = np.linalg.solve(np.asarray(a, float), np.asarray(b, float))
    return np.asarray(
        img.transform(size, Image.PERSPECTIVE, list(coeffs), Image.BILINEAR), np.float32
    )


def _z(x: np.ndarray) -> np.ndarray:
    x = ndimage.gaussian_filter(x, 1.0)
    x = x - x.mean()
    n = np.linalg.norm(x)
    return (x / n if n > 0 else x).astype(np.float32)


def _residuals(modality: str, label: str, rng: random.Random, null_images: int = 450):
    defects, normals = [], []
    stems = list_stems(TRAIN_DIR, modality)
    for s in stems:
        objs = load_labelme(TRAIN_DIR / modality / "label" / f"{s}.json")
        bad = [o for o in objs if o["label"] == label and len(o["points"]) == 4]
        good = [o for o in objs if o["label"] == "solar_panel" and len(o["points"]) == 4]
        want_null = rng.random() < null_images / len(stems)
        if not bad and not want_null:
            continue
        img = Image.open(TRAIN_DIR / modality / "image" / f"{s}.jpg").convert("L")
        g = [_rectify(img, _order_quad(o["points"])) for o in good]
        med = np.median(np.stack(g), axis=0) if len(g) >= 3 else None
        for o in bad:
            a = _rectify(img, _order_quad(o["points"]))
            defects.append((s, _z(a - med if med is not None else a - a.mean())))
        if want_null and med is not None and len(g) >= 4:
            for a in rng.sample(g, min(2, len(g))):
                normals.append((s, _z(a - med)))
    return defects, normals


def _flip_sim(da: list[np.ndarray], db: list[np.ndarray]) -> np.ndarray:
    a = np.stack([np.stack([x, x[:, ::-1], x[::-1], x[::-1, ::-1]]).reshape(4, -1) for x in da])
    b = np.stack([x.reshape(-1) for x in db])
    n = len(da)
    return (a.reshape(n * 4, -1) @ b.T).reshape(n, 4, -1).max(axis=1)


def link(seed: int = 0):
    """The union-find of the three link kinds over the training stems, with the link counts, the
    thresholds and each stem's anomaly count."""
    stems = list_stems(TRAIN_DIR, "EO")
    idx = {s: i for i, s in enumerate(stems)}
    uf = UnionFind(len(stems))
    links, thresholds = Counter(), {}
    anomalies = Counter()
    for m in MODALITIES:
        same = defaultdict(list)
        for s in stems:
            objs = load_labelme(TRAIN_DIR / m / "label" / f"{s}.json")
            anomalies[s] += sum(o["label"] in ANOMALY for o in objs)
            key = json.dumps(
                sorted([o["label"], *[[round(x), round(y)] for x, y in o["points"]]] for o in objs)
            )
            same[key].append(idx[s])
        for group in same.values():
            for j in group[1:]:
                links[f"{m}_identical_labels"] += uf.union(group[0], j)
        tr, te = thumbs(TRAIN_DIR, m), thumbs(TEST_DIR, m)
        thr = float(np.percentile(shift_sim(te, tr).max(axis=1), 99))
        sim = shift_sim(tr, tr)
        np.fill_diagonal(sim, -1)
        thresholds[f"{m}_similar"] = round(thr, 4)
        for i, j in zip(*np.nonzero(np.triu(np.maximum(sim, sim.T) >= thr, 1)), strict=True):
            links[f"{m}_similar"] += uf.union(int(i), int(j))
    rng = random.Random(seed)
    for m, label in (("IR", "hotspot"),):
        defects, normals = _residuals(m, label, rng)
        ns = np.array([s for s, _ in normals])
        nsim = _flip_sim([x for _, x in normals], [x for _, x in normals])
        thr = float(np.percentile(nsim[np.triu(ns[:, None] != ns[None, :], 1)], 99.9))
        thresholds[f"{label}_identity"] = round(thr, 4)
        ds = [s for s, _ in defects]
        sim = _flip_sim([x for _, x in defects], [x for _, x in defects])
        for i, j in zip(*np.nonzero(np.triu(sim >= thr, 1)), strict=True):
            if ds[i] != ds[j]:
                links[f"{label}_identity"] += uf.union(idx[ds[i]], idx[ds[j]])
    return stems, uf, links, thresholds, anomalies


def build(k: int = K, seed: int = 0) -> dict:
    stems, uf, links, thresholds, anomalies = link(seed)
    idx = {s: i for i, s in enumerate(stems)}
    groups = defaultdict(list)
    for s in stems:
        groups[uf.find(idx[s])].append(s)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    folds, fold_imgs, fold_anom = {}, [0] * k, [0] * k
    for f, g in enumerate(ordered[:3]):  # the three largest each get a fold
        for s in g:
            folds[s] = f
        fold_imgs[f] += len(g)
        fold_anom[f] += sum(anomalies[s] for s in g)
    rest = sorted(ordered[3:], key=lambda g: (-sum(anomalies[s] for s in g), -len(g), g[0]))
    for g in rest:
        n_anom = sum(anomalies[s] for s in g)
        load = fold_anom if n_anom else fold_imgs
        f = min(range(k), key=lambda i: (load[i], fold_imgs[i], i))
        for s in g:
            folds[s] = f
        fold_imgs[f] += len(g)
        fold_anom[f] += n_anom
    sizes = [len(g) for g in groups.values()]
    kish = sum(sizes) ** 2 / sum(x * x for x in sizes)
    return {
        "version": VERSION,
        "k": k,
        "method": __doc__.split("\n\n")[1].replace("\n", " "),
        "thresholds": thresholds,
        "links_added": dict(links),
        "groups": len(groups),
        "largest_groups": sorted(sizes, reverse=True)[:5],
        "kish_effective_groups": round(kish, 1),
        "per_fold": [{"images": fold_imgs[i], "anomalies": fold_anom[i]} for i in range(k)],
        "folds": folds,
    }


def main():
    out = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "folds"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

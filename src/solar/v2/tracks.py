"""Physical panels of the colour IR test frames: which boxes on different frames show
the same panel, from the image content and the boxes only.

1. Every colour IR frame -> its residual image: each box's palette position (`intensity_rgb`)
   resampled to 40 x 64, minus its median, minus the image's typical box (pixel-wise median, needs
   `MIN_PANELS`) and a robust plane (`_plane_residual`), pasted back inside the box less an 8 %
   margin; scaled by the robust sigma, clipped to +-5, block mean to 1/2, standardised. The
   repeated panel pattern, which makes every shift by a panel pitch look alike, cancels; spots,
   soiling and cell marks that differ per panel stay.
2. Every pair of frames -> masked normalised cross-correlation over all shifts (Padfield 2012),
   at least a quarter of the smaller foreground overlapping; the best NCC and its shift.
3. Pairs at NCC >= 0.5 (closes every triangle of frames): box centres that are mutual
   nearest after the shift and within a third of the median box width are the same panel;
   union-find over those links gives the tracks.

Keys only load the files. The pairs run in sorted key order (the
NCC is symmetric, so the order only names which frame of a pair comes first); a track's id is its
rank by smallest (key, box index), so ids do not depend on the order of `pred`. Overlapping boxes
paste in box order (later ones on top), . 200 frames take about
100 s and 4.2 GB with 4 threads.
"""

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image

from solar.data import DATA
from solar.hotblob2 import MIN_PANELS, _plane_residual, intensity_rgb
from solar.masksnap import mask_from_rgb

ROOT = DATA / "test_set"
DS = 2  # block mean of the residual image
PATCH = (40, 64)  # (width, height) every box is resampled to
MIN_OVERLAP = 0.25  # of the smaller foreground of the two frames
NCC_MIN = 0.5
CHUNK = 32  # frames per batch of NCC maps; other splits move an NCC by ~1e-7


def residual_frame(rgb: np.ndarray, polygons: list) -> tuple[np.ndarray, np.ndarray]:
    """The standardised residual image at 1/`DS` and its mask (IR)."""
    v = intensity_rgb(rgb)[0]
    H, W = v.shape
    boxes, patches = [], []
    for pts in polygons:
        pts = np.asarray(pts, float)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        crop = Image.fromarray(v[y0:y1, x0:x1].astype(np.float32))
        p = np.asarray(crop.resize(PATCH, Image.BILINEAR), np.float32)
        boxes.append((x0, y0, x1, y1))
        patches.append(p - np.median(p))
    R = np.zeros((H, W), np.float32)
    M = np.zeros((H, W), np.float32)
    if len(patches) >= MIN_PANELS:
        tmpl = np.median(np.stack(patches), axis=0)
        for (x0, y0, x1, y1), p in zip(boxes, patches, strict=True):
            r = _plane_residual(p - tmpl)
            back = Image.fromarray(r).resize((x1 - x0, y1 - y0), Image.BILINEAR)
            back = np.asarray(back, np.float32)
            iy, ix = max(1, round(0.08 * (y1 - y0))), max(1, round(0.08 * (x1 - x0)))
            R[y0 + iy : y1 - iy, x0 + ix : x1 - ix] = back[iy:-iy, ix:-ix]
            M[y0 + iy : y1 - iy, x0 + ix : x1 - ix] = 1
    m = M > 0
    if m.any():
        sig = 1.4826 * np.median(np.abs(R[m] - np.median(R[m]))) + 1e-6
        R = np.clip(R / sig, -5, 5)
    h, w = H // DS, W // DS
    s = (R * M)[: h * DS, : w * DS].reshape(h, DS, w, DS).sum((1, 3))
    n = M[: h * DS, : w * DS].reshape(h, DS, w, DS).sum((1, 3))
    mm = n >= 0.75 * DS * DS  # a cell counts when three quarters of it is inside boxes
    x = np.where(mm, s / np.maximum(n, 1), 0.0)
    if mm.sum() > 10:
        x = np.where(mm, (x - x[mm].mean()) / (x[mm].std() + 1e-6), 0.0)
    return x.astype(np.float32), mm.astype(np.float32)


class _Spectra:
    """FFTs of f*m, f^2*m and m of every frame, zero-padded to twice the size."""

    def __init__(self, frames: list[tuple[np.ndarray, np.ndarray]]):
        h = max(a.shape[0] for a, _ in frames)  # one size for all (the test IR frames share one)
        w = max(a.shape[1] for a, _ in frames)
        f = np.stack([np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1]))) for a, _ in frames])
        m = np.stack([np.pad(b, ((0, h - b.shape[0]), (0, w - b.shape[1]))) for _, b in frames])
        self.s = (2 * h, 2 * w)
        self.area = m.sum((1, 2))
        self.f1 = np.fft.rfft2(f * m, s=self.s).astype(np.complex64)
        self.f2 = np.fft.rfft2(f * f * m, s=self.s).astype(np.complex64)
        self.fm = np.fft.rfft2(m, s=self.s).astype(np.complex64)

    def best(self, i: int, js: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Best NCC and its shift (dy, dx cells) of frame i against the consecutive frames js. The
        map at shift u compares frame_i(x + u) with frame_j(x); a shift whose overlap is under
        `MIN_OVERLAP` of the smaller foreground is -inf; ties go to the first shift."""

        def cc(a, b):
            return np.fft.irfft2(a * np.conj(b), s=self.s)

        sl = slice(int(js[0]), int(js[-1]) + 1)
        a1, a2, am = self.f1[i][None], self.f2[i][None], self.fm[i][None]
        b1, b2, bm = self.f1[sl], self.f2[sl], self.fm[sl]
        n = cc(am, bm)
        sf, sg = cc(a1, bm), cc(am, b1)
        sff, sgg, sfg = cc(a2, bm), cc(am, b2), cc(a1, b1)
        n = np.maximum(n, 1e-3)
        num = sfg - sf * sg / n
        den = np.sqrt(np.maximum((sff - sf * sf / n) * (sgg - sg * sg / n), 1e-6))
        ncc = num / den
        need = MIN_OVERLAP * np.minimum(self.area[i], self.area[sl])[:, None, None]
        ncc[n < need] = -np.inf
        flat = ncc.reshape(len(js), -1)
        arg = flat.argmax(1)
        H, W = self.s
        dy, dx = np.unravel_index(arg, (H, W))  # flat index -> signed shift
        dy = np.where(dy >= H // 2, dy - H, dy)
        dx = np.where(dx >= W // 2, dx - W, dx)
        return flat[np.arange(len(js)), arg], np.stack([dy, dx], -1)


def frame_pairs(frames: list, workers: int | None = None) -> np.ndarray:
    """(i, j, NCC, dy, dx) for every pair of frames i < j, the shift in pixels: a point x of frame
    j sits at x + (dx, dy) in frame i. Threads share the spectra (numpy's FFT frees the GIL)."""
    n = len(frames)
    if n < 2:
        return np.zeros((0, 5))
    sp = _Spectra(frames)
    tasks = [
        (i, js)
        for i in range(n - 1)
        for js in np.array_split(np.arange(i + 1, n), max(1, (n - i - 1) // CHUNK))
    ]
    with ThreadPoolExecutor(workers or min(4, os.cpu_count() or 1)) as ex:
        out = list(ex.map(lambda t: sp.best(*t), tasks))
    rows = [
        (i, j, best[t], sh[t, 0] * DS, sh[t, 1] * DS)
        for (i, js), (best, sh) in zip(tasks, out, strict=True)
        for t, j in enumerate(js)
    ]
    return np.array(rows, np.float64)


def _find(parent: list, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]  # path halving
        x = parent[x]
    return x


def link_tracks(keys: list, polygons: list, pairs: np.ndarray, ncc_min: float = NCC_MIN) -> dict:
    """Tracks from the frame pairs: per pair at NCC >= `ncc_min`, box centres
    of frame j moved by the shift that are mutual nearest to a centre of frame i and within a third
    of the median box width join one track. Every box gets a track (alone: a track of one)."""
    cen = [np.reshape([np.mean(np.asarray(p, float), 0) for p in ps], (-1, 2)) for ps in polygons]
    wh = [np.ptp(np.asarray(p, float), axis=0) for ps in polygons for p in ps]
    width = np.median(np.reshape(wh, (-1, 2)), axis=0)  # (w, h) of the boxes, px
    tol = width[0] / 3
    off = np.cumsum([0] + [len(ps) for ps in polygons])
    parent = list(range(int(off[-1])))
    links = 0
    for i, j, _, dy, dx in pairs[pairs[:, 2] >= ncc_min]:
        i, j = int(i), int(j)
        a, b = cen[i], cen[j] + np.array([dx, dy])
        if len(a) == 0 or len(b) == 0:
            continue
        d = np.linalg.norm(a[:, None] - b[None], axis=2)
        ai, bj = d.argmin(1), d.argmin(0)  # ties go to the first box
        for p, q in enumerate(ai):
            if bj[q] == p and d[p, q] <= tol:
                ra, rb = _find(parent, int(off[i] + p)), _find(parent, int(off[j] + q))
                if ra != rb:
                    parent[ra] = rb
                links += 1
    groups: dict[int, list] = {}
    for f, k in enumerate(keys):
        for p in range(len(polygons[f])):
            groups.setdefault(_find(parent, int(off[f] + p)), []).append((k, p))
    members = sorted(sorted(g) for g in groups.values())  # canonical: by smallest (key, index)
    track = {m: t for t, g in enumerate(members) for m in g}
    multi = [g for g in members if len(g) >= 2]
    return {
        "track": track,
        "members": members,
        "panel_px": width.tolist(),
        "stats": {
            "frames": len(keys),
            "boxes": int(off[-1]),
            "pairs_kept": int((pairs[:, 2] >= ncc_min).sum()) if len(pairs) else 0,
            "links": links,
            "tracks_multi": len(multi),
            "boxes_in_multi": sum(len(g) for g in multi),
            "tracks_two_in_one_frame": sum(len({k for k, _ in g}) < len(g) for g in multi),
        },
    }


def _frame(task):
    """Whether the image is false colour, and if so its residual frame."""
    path, polygons = task
    rgb = np.asarray(Image.open(path).convert("RGB"))
    colour = mask_from_rgb(rgb)[1]
    return colour, residual_frame(rgb, polygons) if colour else None


def physical_panels(
    pred: dict, root=ROOT, ncc_min: float = NCC_MIN, workers: int | None = None
) -> dict:
    """The physical panel of every box of the colour IR frames of `pred` ({key: objects}, keys
    relative to `root`): `track` {(key, index): id}, `members` (per id its (key, index) boxes),
    `keys` (the colour frames in pair order), `pairs` (`frame_pairs`), `panel_px` and `stats`.
    Boxes of grey frames and frames without boxes have no entry."""
    cands = sorted(k for k in pred if k.split("/")[1] == "IR" and pred[k])
    tasks = [(root / k, [o["points"] for o in pred[k]]) for k in cands]
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        loaded = list(ex.map(_frame, tasks))
    keys = [k for k, (colour, _) in zip(cands, loaded, strict=True) if colour]
    frames = [fr for colour, fr in loaded if colour]
    pairs = frame_pairs(frames, workers)
    out = link_tracks(keys, [[o["points"] for o in pred[k]] for k in keys], pairs, ncc_min)
    return {"keys": keys, "pairs": pairs, **out}

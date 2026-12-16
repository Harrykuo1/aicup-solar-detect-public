"""Provisional scene-grouped folds (v0) for cross-validation on the training set.

Random splits leak: the training set has many identical and near-identical frames
(docs/data.md section 7). Scenes are grouped by union-find over three kinds of links:
identical label sets, EO thumbnail similarity above a threshold, and IR thumbnail similarity
above the threshold; EO and IR of the same stem always share a group. Groups go to folds
greedily, anomaly-bearing groups first, so each fold gets a similar share of anomalies.

This is the first, simple split; `solar.supergroups` holds the leak-free one.

Usage: uv run python -m solar.folds   # writes configs/folds/v0.json
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from solar.data import ANOMALY, MODALITIES, REPO, TRAIN_DIR, list_stems, load_labelme

VERSION = "v0"
K = 5
THRESHOLD = 0.95
OUT = REPO / "configs" / "folds" / f"{VERSION}.json"


def thumb(path, size=(32, 18)) -> np.ndarray:
    im = Image.open(path)
    im.draft("L", (size[0] * 8, size[1] * 8))
    a = np.asarray(im.convert("L").resize(size, Image.BILINEAR), dtype=np.float32).ravel()
    a = a - a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 0 else a


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        self.parent[self.find(a)] = self.find(b)


def build(k: int = K, threshold: float = THRESHOLD) -> dict:
    stems = list_stems(TRAIN_DIR, "EO")
    idx = {s: i for i, s in enumerate(stems)}
    uf = UnionFind(len(stems))
    anomalies = Counter()
    links = Counter()
    for m in MODALITIES:
        same = defaultdict(list)
        for s in stems:
            objs = load_labelme(TRAIN_DIR / m / "label" / f"{s}.json")
            anomalies[s] += sum(o["label"] in ANOMALY for o in objs)
            key = json.dumps(
                sorted([o["label"], *[[round(x), round(y)] for x, y in o["points"]]] for o in objs)
            )
            same[key].append(s)
        for group in same.values():
            for s in group[1:]:
                uf.union(idx[group[0]], idx[s])
                links[f"{m}_identical_labels"] += 1
        v = np.stack([thumb(TRAIN_DIR / m / "image" / f"{s}.jpg") for s in stems])
        sim = v @ v.T
        for i, j in zip(*np.nonzero(np.triu(sim > threshold, 1)), strict=True):
            uf.union(int(i), int(j))
            links[f"{m}_similar"] += 1

    groups = defaultdict(list)
    for s in stems:
        groups[uf.find(idx[s])].append(s)
    ordered = sorted(
        groups.values(),
        key=lambda g: (
            -int(any(anomalies[s] for s in g)),
            -sum(anomalies[s] for s in g),
            -len(g),
            g[0],
        ),
    )
    fold_imgs, fold_anom = [0] * k, [0] * k
    folds = {}
    for g in ordered:
        n_anom = sum(anomalies[s] for s in g)
        load = fold_anom if n_anom else fold_imgs
        f = min(range(k), key=lambda i: (load[i], fold_imgs[i], i))
        for s in g:
            folds[s] = f
        fold_imgs[f] += len(g)
        fold_anom[f] += n_anom
    sizes = Counter(len(g) for g in groups.values())
    return {
        "version": VERSION,
        "k": k,
        "threshold": threshold,
        "method": __doc__.split("\n\n")[1].replace("\n", " "),
        "groups": len(groups),
        "largest_group": max(len(g) for g in groups.values()),
        "group_size_histogram": {str(a): b for a, b in sorted(sizes.items())},
        "links": dict(links),
        "per_fold": [{"images": fold_imgs[i], "anomalies": fold_anom[i]} for i in range(k)],
        "folds": folds,
    }


def load_folds(path="configs/folds/v2.json") -> dict[str, int]:
    """Stem -> fold from a folds file (absolute, or relative to the repository)."""
    path = Path(path)
    path = path if path.is_absolute() else REPO / path
    with open(path, encoding="utf-8") as f:
        return json.load(f)["folds"]


def main():
    out = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "folds"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

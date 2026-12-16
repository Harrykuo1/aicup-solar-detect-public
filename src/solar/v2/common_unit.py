"""Common-unit heat: one heat unit for S's colour IR frames.

S's colour frames are overlapping takes, each with its own IRONBOW stretch. The palette position of
one physical panel in frame f is modelled as a_f * T_panel + b_f (astronomy's ubercal, remote
sensing's radiometric block adjustment): per box the 25 / 50 / 75 percentiles of the inner patch,
fitted by alternating least squares with Huber weights over the physical panels seen in two boxes
or more (`solar.v2.tracks`), the median a_f fixed at 1. dT = peak / a_f is then the heat in one unit
for the whole site; `peak` is v2's spot before it is divided by the frame's sigma.

The drop head (`hot.common_unit_drop` of the build): the pool is the colour hotspots with v2 above
the colour gate; by the residual of log dT on a Huber quadratic in v2, the lowest go back to normal
panels, at most `per_panel` boxes of one physical panel and `n` in all. Left out: the boxes
`hot_spot_drop` dropped that a later step sent again, from the build's label record.
An image that would lose all its hotspots keeps its highest-v2 one (as `drop_hot_panels`).
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from solar.hotblob2 import (  # supergroups' rectifier, as the v2 scores use it
    MIN_PANELS,
    _order_quad,
    _plane_residual,
    _rectify,
    _robust_z,
    intensity_rgb,
)
from solar.postprocess import reduce_to_quad
from solar.v2.tracks import physical_panels

QS = (25, 50, 75)
CONFLICT_IOU = 0.5  # box overlap that makes a pool box one the spot drop dropped
NDIGITS = 2  # the outlines are measured as `solar.submit.dump_submission` writes them


def _quad(poly):
    q = reduce_to_quad(poly) if len(poly) >= 4 else None
    return None if q is None else _order_quad(q)


def peak_uv(resid: np.ndarray) -> tuple[float, float]:
    """Where v2's smoothed spot peaks in a residual patch (3 x 3 mean of the patch less its 3-pixel
    rim), as a fraction of the patch's rows and columns; exact ties are averaged."""
    sm = uniform_filter(resid[3:-3, 3:-3], size=3, mode="nearest")
    yy, xx = np.nonzero(sm == sm.max())
    return (yy.mean() + 3) / (resid.shape[0] - 1), (xx.mean() + 3) / (resid.shape[1] - 1)


def measure(rgb: np.ndarray, polys: list) -> dict:
    """Per box the palette quantiles of the inner patch, v2's raw `spot` (not divided by sigma),
    v2 itself (as `hotblob2.hot_scores_v2`) and where the spot peaks (`uv`, `peak_uv`)."""
    arr, _ = intensity_rgb(rgb)
    img = Image.fromarray(arr.astype(np.float32))
    rect = [None if q is None else _rectify(img, q) for q in map(_quad, polys)]
    patches = [None if p is None else p - np.median(p) for p in rect]
    good = [p for p in patches if p is not None]
    tmpl = (
        np.median(np.stack(good), axis=0)
        if len(good) >= MIN_PANELS
        else np.zeros((40, 64), np.float32)
    )
    resid = [None if p is None else _plane_residual(p - tmpl) for p in patches]
    pooled = np.concatenate([r[3:-3, 3:-3].ravel() for r in resid if r is not None] or [[0.0]])
    sigma = 1.4826 * float(np.median(np.abs(pooled - np.median(pooled)))) + 1e-3
    n = len(polys)
    q, spot, area = np.full((n, len(QS)), np.nan), np.full(n, np.nan), np.full(n, np.nan)
    uv = np.full((n, 2), np.nan)
    for j, (p, r) in enumerate(zip(rect, resid, strict=True)):
        if p is None:
            continue
        q[j] = np.percentile(p[3:-3, 3:-3], QS)
        inner = r[3:-3, 3:-3]
        spot[j] = float(uniform_filter(inner, size=3, mode="nearest").max())
        area[j] = float(np.percentile(inner, 80))
        uv[j] = peak_uv(r)
    parts = np.stack([spot / sigma, area / sigma], 1).astype(np.float32)
    v2 = np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))
    return {"q": q, "spot": spot, "v2": v2, "uv": uv}


def _frame(task):
    path, polys = task
    return measure(np.asarray(Image.open(path).convert("RGB")), polys)


def _panels(a, b, frame, track, y, w, nt):
    af, bf = a[frame][:, None], b[frame][:, None]
    num, den = np.zeros((nt, y.shape[1])), np.zeros((nt, y.shape[1]))
    np.add.at(num, track, w * af * (y - bf))
    np.add.at(den, track, w * af**2)
    return num / np.maximum(den, 1e-9)


def ubercal(frame, track, y, nf: int, iters: int = 30):
    """y (n, k) observed in `frame` of `track` (ids from 0): y = a_f * T_t + b_f with Huber
    weights; the median a_f is 1. A frame with fewer than 2 rows keeps a = 1, b = 0."""
    nt = int(track.max()) + 1
    a, b, w = np.ones(nf), np.zeros(nf), np.ones_like(y)
    rows = np.bincount(frame, minlength=nf)
    for _ in range(iters):
        x = _panels(a, b, frame, track, y, w, nt)[track]

        def s(v):
            return np.bincount(frame, v.sum(1), nf)

        sw, sx, sy, sxx, sxy = s(w), s(w * x), s(w * y), s(w * x * x), s(w * x * y)
        det = sw * sxx - sx**2
        ok = (rows >= 2) & (det > 1e-9)
        a[ok] = (sw * sxy - sx * sy)[ok] / det[ok]
        b[ok] = (sy[ok] - a[ok] * sx[ok]) / sw[ok]
        a = a / np.median(a[ok])
        res = y - (
            a[frame][:, None] * _panels(a, b, frame, track, y, w, nt)[track] + b[frame][:, None]
        )
        u = np.abs(res) / (1.345 * (1.4826 * np.median(np.abs(res)) + 1e-6))
        w = np.where(u <= 1, 1.0, 1.0 / u)
    return a, b, _panels(a, b, frame, track, y, w, nt)


def huber_quadratic(x, y, iters: int = 50) -> np.ndarray:
    X = np.stack([np.ones_like(x), x, x * x], 1)
    w = np.ones_like(y)
    for _ in range(iters):
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        res = y - X @ beta
        u = np.abs(res) / (1.345 * (1.4826 * np.median(np.abs(res)) + 1e-9))
        w = np.where(u <= 1, 1.0, 1.0 / u)
    return beta


def residual_list(pool, v2, heat, track, exclude, n: int, per: int):
    """The pool rows by the residual of log heat on a robust quadratic in v2, lowest first,
    without `exclude` and at most `per` per track: (the first `n`, every pool row's residual)."""
    x, y = v2[pool], np.log(np.clip(heat[pool], 1e-3, None))
    beta = huber_quadratic(x, y)
    res = y - (beta[0] + beta[1] * x + beta[2] * x * x)
    taken, used = [], {}
    for j in np.argsort(res, kind="stable"):
        r = int(pool[j])
        if r in exclude or used.get(track[r], 0) >= per:
            continue
        used[track[r]] = used.get(track[r], 0) + 1
        taken.append(r)
        if len(taken) == n:
            break
    return taken, res


def _box(points) -> np.ndarray:
    p = np.asarray(points, float)
    return np.r_[p.min(0), p.max(0)]


def _iou(u, v) -> float:
    w = np.clip(np.minimum(u[2:], v[2:]) - np.maximum(u[:2], v[:2]), 0, None).prod()
    return w / ((u[2:] - u[:2]).prod() + (v[2:] - v[:2]).prod() - w)


def d3a_conflicts(pred: dict, rows: dict, d3a_changed: dict) -> set:
    """The `rows` ({row: (key, index)}) whose box overlaps, by CONFLICT_IOU or more, a hotspot
    that the spot drop turned normal (`d3a_changed`: the `changed` part of its `label_changes`)."""
    dropped = {
        k: [_box(o["points"]) for o in items if o["from"] == "hotspot"]
        for k, items in d3a_changed.items()
    }
    out = set()
    for r, (k, i) in rows.items():
        b = _box(pred[k][i]["points"])
        if any(_iou(b, d) >= CONFLICT_IOU for d in dropped.get(k, [])):
            out.add(r)
    return out


def keep_one_per_image(taken: list, key_of: list, v2, hot: dict) -> tuple[list, int]:
    """`taken` (rows; `key_of[row]` is its image) less, for every image of which it holds all
    `hot[image]` hotspots, the one with the highest v2; and how many images that kept."""
    per = {}
    for r in taken:
        per.setdefault(key_of[r], []).append(r)
    keep = {max(rs, key=lambda r: v2[r]) for k, rs in per.items() if len(rs) == hot[k]}
    return [r for r in taken if r not in keep], len(keep)


def drop_common_unit(
    pred: dict, root, gate: float, n: int, per_panel: int, d3a_changed: dict, workers=None
) -> dict:
    """The drop head on the colour IR frames of `pred` (in place); returns the counts."""
    view = {  # the IR outlines as the submission writes them
        k: [{"points": [[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]]}
            for o in v]
        for k, v in pred.items()
        if k.split("/")[1] == "IR"
    }  # fmt: skip
    phys = physical_panels(view, root, workers=workers)
    keys = phys["keys"]
    tasks = [(root / k, [o["points"] for o in view[k]]) for k in keys]
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        meas = dict(zip(keys, ex.map(_frame, tasks), strict=True))
    rk = [(k, i) for k in keys for i in range(len(pred[k]))]
    index = {k: f for f, k in enumerate(keys)}
    frame = np.array([index[k] for k, _ in rk])
    q = np.concatenate([meas[k]["q"] for k in keys])
    spot = np.concatenate([meas[k]["spot"] for k in keys])
    v2 = np.concatenate([meas[k]["v2"] for k in keys])
    label = np.array([pred[k][i]["label"] for k, i in rk])
    track = np.array([phys["track"][x] for x in rk])
    tinv = np.unique(track, return_inverse=True)[1]
    rows = np.where((np.bincount(tinv)[tinv] >= 2) & ~np.isnan(q).any(1))[0]
    inv = np.unique(track[rows], return_inverse=True)[1]
    a, _, _ = ubercal(frame[rows], inv, q[rows], len(keys))
    dT = spot / a[frame]
    pool = np.where((label == "hotspot") & (v2 > gate) & ~np.isnan(dT))[0]
    exclude = d3a_conflicts(view, {int(r): rk[r] for r in pool}, d3a_changed)
    taken, _ = residual_list(pool, v2, dT, track, exclude, n, per_panel)
    hot = {k: sum(o["label"] == "hotspot" for o in pred[k]) for k in keys}
    taken, covered = keep_one_per_image(taken, [k for k, _ in rk], v2, hot)
    for r in taken:
        k, i = rk[r]
        pred[k][i]["label"] = "solar_panel"
        pred[k][i].pop("reason", None)
    return {
        "frames": len(keys),
        "fit_boxes": len(rows),
        "a_f_p10_p90": [round(float(np.percentile(a, p)), 4) for p in (10, 90)],
        "pool": len(pool),
        "d3a_conflicts_left_out": len(exclude),
        "dropped": len(taken),
        "physical_panels": len(set(track[taken].tolist())),
        "kept_for_cover": covered,
    }

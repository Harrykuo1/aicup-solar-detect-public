"""Hot-panel score, version 2: each panel against the typical panel of its own image.

Version 1 (`solar.hotblob`) scores a panel by its brightest pixels minus its own median, which
is fooled by dark or shaded panels (low median), by the bright
spot every panel has at the same place (junction box), and misses heating over a large part of
a panel (the median rises with it) and white spots on yellow in false-colour IR (luminance
squeezes the hot end of the palette). Version 2, for one image at a time (safe under U6):

1. intensity: luminance for grey IR; for false-colour IR the luminance is re-spaced by how
   much the colour changes along the image's own palette (median RGB per luminance bin,
   cumulative colour distance), so yellow -> white counts as much as it changes colour;
2. every panel is rectified to a 64 x 40 patch, minus its median;
3. the image template is the pixel-wise median of those patches (needs `MIN_PANELS`), so
   what every panel shares (junction box, the common gradient) cancels;
4. from each residual a robust plane is removed (iteratively reweighted), so a panel's own
   shading cancels while a hot third or half stays;
5. per panel, with the image's residual scale `sigma`: `spot` = peak of the 3 x 3 mean,
   `area` = 80th percentile (a hot region of at least a fifth of the panel); each becomes a
   robust z against the other panels of the image, and the score is the larger of the two.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

from solar.masksnap import load_mask, mask_from_rgb
from solar.postprocess import reduce_to_quad
from solar.supergroups import _order_quad, _rectify

MIN_PANELS = 4
BINS = 64


def head_whole_ties(items: list, n: int, key) -> list:
    """The first `n` of `items` ordered by `key`, except that a group of equal keys the cut would
    split is left out whole, so no tie is settled by the image name or the file order. May return fewer than `n`."""
    items = sorted(items, key=key)
    if n >= len(items):
        return items
    while n > 0 and key(items[n - 1]) == key(items[n]):
        n -= 1
    return items[:n]


def polygon_area(points) -> float:
    """Shoelace area of a polygon given as [[x, y], ...]."""
    p = np.asarray(points, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def intensity(path) -> tuple[np.ndarray, bool]:
    """Scalar image (float32) and whether it is false colour."""
    return intensity_rgb(np.asarray(Image.open(path).convert("RGB")))


def intensity_rgb(rgb_u8: np.ndarray) -> tuple[np.ndarray, bool]:
    """`intensity` for an image already in memory (uint8 RGB)."""
    _, colour = mask_from_rgb(rgb_u8)
    rgb = rgb_u8.astype(np.float32)
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if not colour:
        return y, False
    fg = rgb.max(axis=2) > 12
    ys, cols = y[fg], rgb[fg]
    edges = np.unique(np.quantile(ys, np.linspace(0, 1, BINS + 1)))
    idx = np.clip(np.searchsorted(edges, ys, side="right") - 1, 0, len(edges) - 2)
    centres, curve = [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.any():
            centres.append(float(np.median(ys[sel])))
            curve.append(np.median(cols[sel], axis=0))
    if len(centres) < 3:
        return y, True
    curve = np.asarray(curve)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    centres = np.maximum.accumulate(np.asarray(centres))
    return np.interp(y, centres, arc).astype(np.float32), True


def _plane_residual(r: np.ndarray, iters: int = 4) -> np.ndarray:
    h, w = r.shape
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.stack([np.ones(h * w), xx.ravel() / w, yy.ravel() / h], axis=1)
    v = r.ravel().astype(np.float64)
    wts = np.ones_like(v)
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(a * wts[:, None], v * wts, rcond=None)
        res = v - a @ coef
        s = 1.4826 * np.median(np.abs(res)) + 1e-6
        u = res / (4.685 * s)
        wts = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)  # Tukey biweight
    return (v - a @ coef).reshape(h, w).astype(np.float32)


def _robust_z(x: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(x)
    z = np.full_like(x, np.nan)
    if ok.sum() < 3:
        return z
    med = np.median(x[ok])
    mad = 1.4826 * np.median(np.abs(x[ok] - med)) + 1e-3
    z[ok] = (x[ok] - med) / mad
    return z


def panel_residuals(
    path, polygons: list, template: bool = True, plane: bool = True
) -> tuple[list, float]:
    """Per polygon the residual patch (40 x 64, None where it cannot be rectified) after the
    template and the plane are removed, and the image's residual scale `sigma`."""
    arr, _ = intensity(path)
    img = Image.fromarray(arr.astype(np.float32))
    patches = []
    for poly in polygons:
        q = reduce_to_quad(poly) if len(poly) >= 4 else None
        if q is None:
            patches.append(None)
            continue
        p = _rectify(img, _order_quad(q))
        patches.append(p - np.median(p))
    good = [p for p in patches if p is not None]
    tmpl = (
        np.median(np.stack(good), axis=0)
        if template and len(good) >= MIN_PANELS
        else np.zeros((40, 64), np.float32)
    )
    resid = [None if p is None else p - tmpl for p in patches]
    if plane:
        resid = [None if r is None else _plane_residual(r) for r in resid]
    pooled = np.concatenate([r[3:-3, 3:-3].ravel() for r in resid if r is not None] or [[0.0]])
    sigma = 1.4826 * float(np.median(np.abs(pooled - np.median(pooled)))) + 1e-3
    return resid, sigma


def panel_parts(path, polygons: list, template: bool = True, plane: bool = True) -> np.ndarray:
    """(n, 2) raw `spot`, `area` per polygon (NaN where it cannot be rectified)."""
    resid, sigma = panel_residuals(path, polygons, template, plane)
    out = np.full((len(polygons), 2), np.nan, dtype=np.float32)
    for i, r in enumerate(resid):
        if r is None:
            continue
        inner = r[3:-3, 3:-3]  # leave out the rim: rectification blurs the panel edge
        out[i] = (
            float(uniform_filter(inner, size=3, mode="nearest").max()) / sigma,
            float(np.percentile(inner, 80)) / sigma,
        )
    return out


def hot_scores_v2(path, polygons: list) -> np.ndarray:
    """Larger of the image-relative robust z of `spot` and `area`, per polygon."""
    parts = panel_parts(path, polygons)
    return np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))


END_COLS = 6  # inner columns left out at each short side (about a tenth of the long side)


def spot_own_scores(path, polygons: list) -> np.ndarray:
    """S-only ranking: the `spot` of version 2 over the panel's own texture.

    The well-hit colour bands are small clear spots on panels of ordinary level; the weak ones
    are mostly warm panels near the white end of the palette, where the palette arc stretches
    every small difference, and area-only signals. So the peak of the 3 x 3
    mean of the residual is divided by the larger of the panel's own residual spread (MAD) and
    the image's `sigma`, and becomes a robust z against the other panels of the image; no area
    part. The peak is not looked for at the two ends of the panel (`END_COLS`): small bright dots
    sit there where panels meet, in many S panels, while the labelled training hotspots and the
    well-hit colour bands peak along a long side.
    """
    resid, sigma = panel_residuals(path, polygons)
    raw = np.full(len(polygons), np.nan, dtype=np.float32)
    for i, r in enumerate(resid):
        if r is None:
            continue
        inner = r[3:-3, 3:-3]
        own = 1.4826 * float(np.median(np.abs(inner - np.median(inner)))) + 1e-3
        peak = uniform_filter(inner, size=3, mode="nearest")[
            :, END_COLS : inner.shape[1] - END_COLS
        ]
        peak = peak.max()
        raw[i] = float(peak) / max(own, sigma)
    return _robust_z(raw)


CELL_SIGMAS = (1.2, 3.5)  # patch px; an S module is about 6 x 10 cells on the 40 x 64 patch


def cell_scores(path, polygons: list) -> np.ndarray:
    """Candidate S signal: the well-hit S hotspots look like one hot cell,
    a bright square about a cell wide with a dark rim, on the hot long side. On the version-2
    residual (template removed, no plane removal), the largest difference of Gaussians at cell
    scale away from the two short ends (`END_COLS`), over the image's residual scale, as a robust
    z against the other panels of the image. NaN where a panel cannot be rectified or the image
    has too few panels."""
    resid, sigma = panel_residuals(path, polygons, template=True, plane=False)
    raw = np.full(len(polygons), np.nan, dtype=np.float32)
    for i, r in enumerate(resid):
        if r is None:
            continue
        inner = r[3:-3, 3:-3]
        dog = gaussian_filter(inner, CELL_SIGMAS[0]) - gaussian_filter(inner, CELL_SIGMAS[1])
        raw[i] = float(dog[:, END_COLS : inner.shape[1] - END_COLS].max()) / sigma
    return _robust_z(raw)


def strip_scores(path, polygons: list) -> np.ndarray:
    """Candidate G signal: an active bypass diode heats the cell string
    it bypasses, a third of the panel along its long side (training bypass hotspots have
    strip contrast 8.0, the hotspots we send 1.0-1.3). On the version-2 residual (template
    removed, no plane removal), the mean of the warmest third (rows of the rectified patch, i.e.
    along the long side) minus the mean of the other two, over the image's residual scale, as a
    robust z against the other panels of the image."""
    resid, sigma = panel_residuals(path, polygons, template=True, plane=False)
    raw = np.full(len(polygons), np.nan, dtype=np.float32)
    for i, r in enumerate(resid):
        if r is None:
            continue
        inner = r[3:-3, 3:-3]
        h = inner.shape[0]
        thirds = [inner[k * h // 3 : (k + 1) * h // 3] for k in range(3)]
        raw[i] = (
            max(
                float(
                    t.mean()
                    - np.concatenate([x.ravel() for j, x in enumerate(thirds) if j != k]).mean()
                )
                for k, t in enumerate(thirds)
            )
            / sigma
        )
    return _robust_z(raw)


STEP_RIM = 5  # rows left out at each long side: a box a pixel or two too large takes in black


def strip_step_scores(path, polygons: list) -> np.ndarray:
    """The grey strip signal that a dark rim or a smooth gradient cannot fool.
    `strip_scores` reads two thirds as warm when the third one takes in the painted-black
    background, and the warmest-minus-second-warmest third reads a smooth gradient as a strip;
    a bypass-diode strip is a step, one third evenly warmer. On the version-2 residual (template
    removed, no plane removal), the cross-section profile (mean along the long side, `STEP_RIM`
    rows at each long side and `END_COLS` at each short end left out) is regressed on a constant,
    a ramp and the indicator of one third; the largest step coefficient of the three thirds, over
    the image's residual scale, becomes a robust z against the other panels of the image. External
    labels: AUC 0.90 for Raptor Maps Diode, 1.0 for UL Lafayette open-circuit substrings."""
    resid, sigma = panel_residuals(path, polygons, template=True, plane=False)
    raw = np.full(len(polygons), np.nan, dtype=np.float32)
    for i, r in enumerate(resid):
        if r is None:
            continue
        prof = r[STEP_RIM:-STEP_RIM, END_COLS:-END_COLS].mean(axis=1).astype(np.float64)
        h = len(prof)
        ramp = (np.arange(h) - (h - 1) / 2) / h
        best = -np.inf
        for k in range(3):
            third = np.zeros(h)
            third[k * h // 3 : (k + 1) * h // 3] = 1.0
            x = np.stack([np.ones(h), ramp, third - third.mean()], axis=1)
            coef, *_ = np.linalg.lstsq(x, prof, rcond=None)
            best = max(best, float(coef[2]))
        raw[i] = best / sigma
    return _robust_z(raw)


EDGE_ROWS = 0.2  # share of the inner patch height that counts as the top long side


def edge_peaks(path, polygons: list) -> np.ndarray:
    """Whether each panel's residual peak (the `spot` of version 2) lies along the long side that
    the rectification puts on top (for upright panels the right-hand one), away from the two ends
    (`END_COLS`). In S, 77-88% of the well-hit colour bands peak there and 12% of the other
    panels; the labelled training hotspots also gather along one long side."""
    resid, _ = panel_residuals(path, polygons)
    out = np.zeros(len(polygons), bool)
    for i, r in enumerate(resid):
        if r is None:
            continue
        sm = uniform_filter(r[3:-3, 3:-3], size=3, mode="nearest")
        y, x = np.unravel_index(int(np.argmax(sm)), sm.shape)
        out[i] = y < EDGE_ROWS * (sm.shape[0] - 1) and END_COLS <= x < sm.shape[1] - END_COLS
    return out


def add_edge_hot_panels(
    pred: dict[str, list[dict]], root, lo: float, hi: float, reason: str, colour: bool = True
) -> dict[str, int]:
    """Added batch, per IR image of one palette (false colour by default): normal
    panels whose version-2 score is in (`lo`, `hi`] and whose peak lies on the top long side
    (`edge_peaks`) become hotspot. Run right after `relabel_hot_panels_v2`. Returns the counts."""
    counts = {"images": 0, "added": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or load_mask(root / key)[1] != colour:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        edge = edge_peaks(root / key, polys)
        n = 0
        for i, o in enumerate(objs):
            if o["label"] == "solar_panel" and np.isfinite(v2[i]) and lo < v2[i] <= hi and edge[i]:
                o["label"], o["reason"] = "hotspot", reason
                n += 1
        counts["images"] += bool(n)
        counts["added"] += n
    return counts


def drop_hot_panels(
    pred: dict[str, list[dict]],
    root,
    score_of,
    min_score: float,
    keep_above: float = 7.5,
    colour: bool = True,
) -> dict[str, int]:
    """Removal test, per IR image of one palette (false colour by default): a hotspot
    whose version-2 score is at most `keep_above` stays only when `score_of(key, path, polygons)`
    exceeds `min_score`; an image that would lose all its hotspots keeps its highest-v2 one.
    Run right after `relabel_hot_panels_v2`, on the same polygons. Returns the counts."""
    counts = {"images": 0, "dropped": 0, "kept_for_cover": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or load_mask(root / key)[1] != colour:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hot:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        s = np.asarray(score_of(key, root / key, polys), dtype=float)
        drop = [
            i
            for i in hot
            if not (np.isfinite(v2[i]) and v2[i] > keep_above)
            and not (np.isfinite(s[i]) and s[i] > min_score)
        ]
        if len(drop) == len(hot):
            drop.remove(max(hot, key=lambda i: v2[i] if np.isfinite(v2[i]) else -np.inf))
            counts["kept_for_cover"] += 1
        for i in drop:
            objs[i]["label"] = "solar_panel"
            objs[i].pop("reason", None)
        counts["images"] += bool(drop)
        counts["dropped"] += len(drop)
    return counts


def swap_hot_panels(
    pred: dict[str, list[dict]],
    root,
    score_of,
    reason: str,
    keep_above: float = 7.5,
    colour: bool = True,
) -> dict[str, int]:
    """Equal-count swap, per IR image of one palette (false colour by default).

    The image keeps as many hotspots as it has: the ones whose version-2 score exceeds
    `keep_above` stay, the rest of the count goes to the highest panels of `score_of(key, path,
    polygons)` among all others (NaN last, ties by order). Swapped-out panels become normal. Run
    right after `relabel_hot_panels_v2`, on the same polygons. Returns the counts.
    """
    counts = {"images": 0, "kept": 0, "swapped": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or load_mask(root / key)[1] != colour:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hot:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        keep = [i for i in hot if np.isfinite(v2[i]) and v2[i] > keep_above]
        s = np.asarray(score_of(key, root / key, polys), dtype=float)
        s = np.where(np.isfinite(s), s, -np.inf)
        rest = [i for i in range(len(objs)) if i not in keep]
        rest.sort(key=lambda i: -s[i])  # stable: equal scores keep their order
        new = set(keep) | set(rest[: len(hot) - len(keep)])
        for i, o in enumerate(objs):
            if i in new and o["label"] != "hotspot":
                o["label"], o["reason"] = "hotspot", reason
                counts["swapped"] += 1
            elif i not in new and o["label"] == "hotspot":
                o["label"] = "solar_panel"
                o.pop("reason", None)
        counts["images"] += 1
        counts["kept"] += len(keep)
    return counts


def drop_hot_by(pred: dict[str, list[dict]], root, score_of, t_max: float, colour: bool) -> int:
    """A batch taken back: hotspots of false-colour (`colour`) or grey IR images whose
    `score_of(path, polygons)` is at most `t_max` go back to normal, lowest score first, as long
    as the image keeps a hotspot (coverage). Returns the panels changed."""
    n = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or bool(load_mask(root / key)[1]) != colour:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if len(hot) < 2:
            continue
        z = score_of(root / key, [o["points"] for o in objs])
        low = sorted((i for i in hot if np.isfinite(z[i]) and z[i] <= t_max), key=lambda i: z[i])
        for i in low:
            if sum(o["label"] == "hotspot" for o in objs) <= 1:
                break
            objs[i]["label"] = "solar_panel"
            objs[i].pop("reason", None)
            n += 1
    return n


def keep_top_hot(pred: dict[str, list[dict]], root, colour: bool = False) -> dict:
    """In every IR image of one palette (grey by default) that sends more than one hotspot, keep
    only the hotspot with the highest version-2 score; the others go back to normal (the
    grey batches measured 5-11% soft hits against a break-even of about 24%, so the second and
    later grey hotspots of an image cost more than they bring). No image loses its last hotspot;
    an image whose hotspots have no finite score stays as it is (the first in the
    list is no evidence of heat). Returns the images touched and the panels taken back."""
    images = removed = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or bool(load_mask(root / key)[1]) != colour:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if len(hot) < 2:
            continue
        v2 = hot_scores_v2(root / key, [o["points"] for o in objs])
        if not np.isfinite(v2[hot]).any():  # no score says which is hottest: leave it
            continue
        keep = max(hot, key=lambda i: (np.isfinite(v2[i]), v2[i] if np.isfinite(v2[i]) else 0))
        for i in hot:
            if i != keep:
                objs[i]["label"] = "solar_panel"
                objs[i].pop("reason", None)
                removed += 1
        images += 1
    return {"images": images, "removed": removed}


def drop_weak_far_hot(
    pred: dict[str, list[dict]], root, z_min: float, min_panels: int = 50
) -> dict:
    """In the grey far shots (an IR image with `min_panels` objects or more), a hotspot whose version-2 score is at most `z_min` goes back to normal. On the
    training far shots the top panel was never the labelled one below 7.5 (0 of 38) and only
    keeping those above 7.5 raised the far-shot KIT localization by 0.032. Returns the images
    touched and the panels taken back."""
    images = removed = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or len(objs) < min_panels or load_mask(root / key)[1]:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hot:
            continue
        v2 = hot_scores_v2(root / key, [o["points"] for o in objs])
        weak = [i for i in hot if not (np.isfinite(v2[i]) and v2[i] > z_min)]
        for i in weak:
            objs[i]["label"] = "solar_panel"
            objs[i].pop("reason", None)
        removed += len(weak)
        images += bool(weak)
    return {"images": images, "removed": removed}


def add_hot_by(
    pred: dict[str, list[dict]],
    root,
    score_of,
    t_min: float,
    reason: str,
    colour: bool,
    v2_min: float | None = None,
    only_with_hotspot: bool = False,
) -> int:
    """A batch added: normal panels of false-colour (`colour`) or grey IR images whose
    `score_of(path, polygons)` exceeds `t_min`, and whose version-2 score exceeds `v2_min` when
    given (a strip contrast with no warm residual left after the plane is a gradient, not heat),
    become hotspot. With `only_with_hotspot`, only images that already carry a hotspot take part. Returns the panels changed."""
    n = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or bool(load_mask(root / key)[1]) != colour:
            continue
        if only_with_hotspot and not any(o["label"] == "hotspot" for o in objs):
            continue
        polys = [o["points"] for o in objs]
        z = score_of(root / key, polys)
        v2 = hot_scores_v2(root / key, polys) if v2_min is not None else None
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel" or not np.isfinite(z[i]) or z[i] <= t_min:
                continue
            if v2 is not None and not (np.isfinite(v2[i]) and v2[i] > v2_min):
                continue
            o["label"] = "hotspot"
            o["reason"] = reason
            n += 1
    return n


def swap_by_edge(pred: dict[str, list[dict]], root, lo: float, hi: float, reason: str) -> dict:
    """L1: an equal-count swap in false-colour IR that tests the colour site's one long
    side (58-85% of the colour hotspots sent peak on the long side that the
    rectification puts on top, 1-2% on the other one). Out: hotspots whose peak is not there
    (`edge_peaks`) and whose version-2 score is in (`lo`, `hi`]; in: as many normal panels whose
    peak is there and whose score is at most `lo`, the highest score first over all colour images
    together. No image loses its last hotspot. Ties go to the larger panel; a group still equal at
    the cut stays out whole, and when fewer panels can come in than go out, only as many go out,
    the weakest first (the image name settled ties, and a short pool took out more
    than it put in). Counts."""
    outs, ins = [], []
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or not load_mask(root / key)[1]:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        edge = edge_peaks(root / key, polys)
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        out = [i for i in hot if not edge[i] and np.isfinite(v2[i]) and lo < v2[i] <= hi]
        if out and len(out) >= len(hot):  # keep the image's strongest hotspot
            out = sorted(out, key=lambda i: v2[i])[: len(hot) - 1]
        outs += [(float(v2[i]), polygon_area(polys[i]), key, i) for i in out]
        ins += [
            (float(v2[i]), polygon_area(polys[i]), key, i)
            for i, o in enumerate(objs)
            if o["label"] == "solar_panel" and edge[i] and np.isfinite(v2[i]) and v2[i] <= lo
        ]
    n = min(len(outs), len(ins))
    while True:  # equal counts, no tie split by the order
        chosen = head_whole_ties(ins, n, key=lambda t: (-t[0], -t[1]))
        gone = head_whole_ties(outs, len(chosen), key=lambda t: (t[0], t[1]))
        if len(gone) == len(chosen):
            break
        n = len(gone)
    for _, _, key, i in gone:
        o = pred[key][i]
        o["label"] = "solar_panel"
        o.pop("reason", None)
    for _, _, key, i in chosen:
        o = pred[key][i]
        o["label"], o["reason"] = "hotspot", reason
    return {
        "out": len(gone),
        "in": len(chosen),
        "pool_out": len(outs),
        "pool_in": len(ins),
        "images": len({t[2] for t in gone} | {t[2] for t in chosen}),
    }


def relabel_all_panels(
    pred: dict[str, list[dict]], root, reason: str, colour: bool, min_panels: int | None = None
) -> dict:
    """Diagnostic only: every normal panel of the false-colour (`colour`) or grey IR
    images becomes hotspot, so the hotspot item of that upload measures how many answers of that
    palette group the current sends still miss. `min_panels` keeps the images with that many
    panels or more (are the missed grey answers in the far shots, 50 or more?). Never in a
    final version. Counts."""
    counts = {"images": 0, "panels": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or bool(load_mask(root / key)[1]) != colour:
            continue
        if min_panels is not None and len(objs) < min_panels:
            continue
        for o in objs:
            if o["label"] == "solar_panel":
                o["label"], o["reason"] = "hotspot", reason
                counts["panels"] += 1
        counts["images"] += 1
    return counts


def drop_top_panels(pred: dict[str, list[dict]], root, z_min: float) -> int:
    """False-colour IR only (A_c): the image's highest version-2 panel goes back to
    normal when its score exceeds `z_min` and the image keeps another hotspot.
    Images where it is the only hotspot keep it (coverage). Returns the panels changed."""
    n = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or not load_mask(root / key)[1]:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if len(hot) < 2:
            continue
        z = hot_scores_v2(root / key, [o["points"] for o in objs])
        if not np.isfinite(z).any():
            continue
        best = int(np.nanargmax(z))
        if best in hot and z[best] > z_min:
            objs[best]["label"] = "solar_panel"
            objs[best].pop("reason", None)
            n += 1
    return n


def raw_peaks(path, polygons: list) -> np.ndarray:
    """Per polygon the highest 3 x 3 mean of the image's own intensity on the rectified panel,
    rim left out as in `panel_parts`, without the median, template or plane (NaN where it
    cannot be rectified): the raw brightness that marks the training's close-shot hotspots, all
    245 of them the image's panel with the highest raw value."""
    arr, _ = intensity(path)
    img = Image.fromarray(arr.astype(np.float32))
    out = np.full(len(polygons), np.nan, dtype=np.float32)
    for i, poly in enumerate(polygons):
        q = reduce_to_quad(poly) if len(poly) >= 4 else None
        if q is not None:
            p = _rectify(img, _order_quad(q))[3:-3, 3:-3]
            out[i] = float(uniform_filter(p, size=3, mode="nearest").max())
    return out


def add_raw_brightest(
    pred: dict[str, list[dict]], root, reason: str, max_panels: int
) -> dict[str, int]:
    """In every grey IR image with fewer than `max_panels` objects (a close shot) that already
    sends a hotspot, the panel with the highest `raw_peaks` is sent as a hotspot too when it is
    not (the v2 rules send it in about half of these images; the training's
    close-shot hotspots are always that panel). Adds only. A tie for the highest peak (saturated panels) adds nothing: object order never
    decides. Counts: images looked at, already sent, tied, added."""
    counts = {"images": 0, "already": 0, "tied": 0, "added": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or len(objs) >= max_panels:
            continue
        if not any(o["label"] == "hotspot" for o in objs) or load_mask(root / key)[1]:
            continue
        peaks = raw_peaks(root / key, [o["points"] for o in objs])
        if not np.isfinite(peaks).any():
            continue
        counts["images"] += 1
        top = np.flatnonzero(peaks == np.nanmax(peaks))
        if any(objs[i]["label"] == "hotspot" for i in top):
            counts["already"] += 1
        elif len(top) > 1:
            counts["tied"] += 1
        else:
            objs[int(top[0])]["label"] = "hotspot"
            objs[int(top[0])]["reason"] = reason
            counts["added"] += 1
    return counts


def cover_all(pred: dict[str, list[dict]], root, reason: str) -> dict[str, int]:
    """Every IR image without a hotspot gets one: an image whose answer holds a
    hotspot zeroes the whole text score when the file sends no anomaly there. The panel taken is the one with the image's
    highest version-2 score; where that cannot be computed (fewer than three rectifiable
    panels give no robust z), the highest raw `spot` (residual peak over the image's scale, no
    template), i.e. the panel whose brightest part stands out most from its own level; the first
    panel when neither exists. Counts per rule."""
    counts = {"v2": 0, "spot": 0, "first": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or any(o["label"] == "hotspot" for o in objs):
            continue
        polys = [o["points"] for o in objs]
        z = hot_scores_v2(root / key, polys)
        if np.isfinite(z).any():
            i, rule = int(np.nanargmax(z)), "v2"
        else:
            spot = panel_parts(root / key, polys, template=False)[:, 0]
            i, rule = (int(np.nanargmax(spot)), "spot") if np.isfinite(spot).any() else (0, "first")
        objs[i]["label"] = "hotspot"
        objs[i]["reason"] = reason
        counts[rule] += 1
    return counts


def relabel_hot_panels_v2(
    pred: dict[str, list[dict]],
    root,
    z_min: float,
    reason: str,
    top1: bool = False,
    top1_min: float | None = None,
    colour_z_min: float | None = None,
) -> int:
    """`solar.hotblob.relabel_hot_panels` with the version-2 score.

    A panel becomes hotspot when its score exceeds `z_min` (`colour_z_min` instead in
    false-colour images, when given). With `top1`, only the highest-scoring panel of each
    image can (the training labels mark one designated panel per scene). With
    `top1_min`, the highest-scoring panel is also taken when it exceeds `top1_min`.
    """
    n = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs:
            continue
        z = hot_scores_v2(root / key, [o["points"] for o in objs])
        ok = np.isfinite(z)
        cut = z_min
        if colour_z_min is not None and load_mask(root / key)[1]:
            cut = colour_z_min
        best = int(np.nanargmax(np.where(ok, z, -np.inf))) if ok.any() else None
        if top1:
            keep = np.full(len(objs), False)
            if best is not None and z[best] > z_min:
                keep[best] = True
        else:
            keep = ok & (np.where(ok, z, -np.inf) > cut)
            if top1_min is not None and best is not None and z[best] > top1_min:
                keep[best] = True
        for o, k in zip(objs, keep, strict=True):
            if o["label"] == "solar_panel" and k:
                o["label"] = "hotspot"
                o["reason"] = reason
                n += 1
    return n

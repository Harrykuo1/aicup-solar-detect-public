"""Hot-panel classifier: a small CNN that tells heat from the bright marks every panel has.

The version-2 score (`solar.hotblob2`) only finds strong heat: synthetic heat of 12-24 grey
levels is mostly missed and uniform whole-panel warmth never, because normal panels carry
marks of the same size (junction box, reflections, frame). Training labels are selective, so they cannot teach "hot or not" on their own. Here the positives are the labelled
hotspots plus synthetic heat put on unlabelled panels (spot, one or two cells, a third, a half, the
whole panel; random size and strength), the negatives are unlabelled panels with a low v2 score.

Input per panel, as version 2 sees it: the panel rectified to 40 x 64 in the image's intensity
(false colour mapped back along its palette), with two channels
  0: the panel minus its median minus the image template (pixel-wise median of all panels),
  1: the panel minus the median level of the image's panels,
both divided by the image's residual scale, so what all panels share cancels and the level of a
whole warm panel stays visible. Every image is used twice: grey as given and mapped through an
ironbow palette (like the 200 colour test images) and saved as JPEG.

Three ways to get the synthetic positives (`--synth`):
  patch: heat added to the rectified patch, after the palette (version 1);
  image: heat added to the grey image before the palette and the JPEG, the image's statistics
         computed again (`build_synth`; the shape `half` is held out for the evaluation);
  none:  no synthetic heat, the labelled hotspots only (the control the idea card asks for);
  external: as `image`, but the heat has the shape of a real fault: a heat map taken from the
         expert-labelled external crops (spot, strip and crack families of `solar.external`), warped onto the panel like the other shapes
         (`external_shapes`, `build_synth --source external`).
  paired: the `external` positives were saved through one JPEG more
         than the real panels they were told apart from (grey: re-saving a training image with no
         heat at all raised the logit by 3.5), the negatives stopped at v2 < 3 below the band the
         CNN is used in, and every shape took the same 6-64 grey levels. Here the real labelled
         hotspots against real negatives (both as cached) keep the classification loss, and the
         external heat only enters as before / after pairs: one unlabelled panel of v2 < 7.5,
         the image without and with the heat through the same palette and the same JPEG round
         trip, at its family's strength (`PAIR_FAMILY_AMPS`); a ranking loss asks the heated copy
         to score higher than the plain one. Nothing but the heat separates the two members, and
         nothing asks a panel that may carry unlabelled heat to look normal (`build_pairs`).
         V4: the same pairs with the scale held (`--logit-l2`: V3's
         logits spread to a standard deviation of 165, which broke every fused score) and every
         training patch through 0-2 random JPEG round trips (`--jpeg-aug`; both members of a pair
         the same), as insurance against the compression shortcut.

Commands:
    python -m solar.hotcnn cache --run-dir R      # patches of every training IR panel
    python -m solar.hotcnn synth --run-dir R [--source hand|external]
                                                  # image-domain synthetic positives
    python -m solar.hotcnn pairs --run-dir R [--ext-sources raptor,ul]
                                                  # before / after pairs
    python -m solar.hotcnn train --run-dir R --fold K|all --synth patch|image|none|external|paired
                                                  [--arch hotnet|wide] [--steps N]
                                                  [--logit-l2 L] [--jpeg-aug]  (V4)
"""

import argparse
import io
import json
import os
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from solar.data import TRAIN_DIR, list_stems, load_labelme
from solar.folds import load_folds
from solar.hotblob2 import (
    MIN_PANELS,
    _robust_z,
    edge_peaks,
    head_whole_ties,
    hot_scores_v2,
    intensity_rgb,
    panel_parts,
)
from solar.masksnap import DARK
from solar.postprocess import reduce_to_quad
from solar.repro import provenance
from solar.supergroups import PATCH, _order_quad, _rectify

# a finer panel: SOLAR_PATCH_SCALE=2
# rectifies the CNN's panels to 80 x 128 in one batch's processes; v2 and the other readers of
# `supergroups.PATCH` keep 40 x 64
SCALE = int(os.environ.get("SOLAR_PATCH_SCALE", "1"))
H, W = 40 * SCALE, 64 * SCALE
CLIP = 12.0
NEG_MAX_V2 = 3.0  # unlabelled panels above this may be unlabelled heat (21% of images)
FOLDS_FILE = "configs/folds/v1.json"
SHAPES = ("spot", "cell", "two_cells", "third", "half", "whole")
IMAGE_SHAPES = ("spot", "cell", "third", "whole", "pair")  # `half` held out
IMAGE_AMPS = (6.0, 64.0)  # grey levels, log-uniform (labelled spots: median 67)
SYNTHS = ("patch", "image", "none", "external", "paired")
# input channels: base = the two above;
# palette adds how close the panel is to the top of its image's range (white or yellow?);
# column adds the panel against the median of its neighbours along its long axis (S: a column
# of a 4-wide strip), found from each image's own outlines
# crop: the panel on its own, stretched 1st-99th percentile for
# teachers that are single-module crops with no image around them (PVF-10, Raptor Maps, UL)
INPUTS = {"base": 2, "palette": 3, "column": 3, "both": 4, "crop": 2}
NEEDS_IMAGE_EXTRA = ("palette", "column", "both")  # need `top` and `nbr` (image_stats extra)
TOP_Q = 99.9  # the image top: this percentile of the intensity on the lit pixels
ARCHS = ("hotnet", "wide")  # wide: residual blocks with squeeze-excitation, about 5x the weights
PAIR_FAMILY_AMPS = {"spot": (15.0, 80.0), "strip": (3.0, 20.0), "crack": (6.0, 40.0)}
PAIR_MAX_V2 = 7.5  # panels heated for the pairs: unlabelled, v2 below the band's top
PAIR_MARGIN = 1.0  # logit gap the ranking loss asks of a heated copy over the plain one
JPEG_AUG_ROUNDS = (0, 2)  # V4: random JPEG round trips per training patch (both ends included)
JPEG_AUG_QUALITY = (75, 95)
EXT_FAMILIES = ("spot", "strip", "crack")
EXT_PER_FAMILY = 1500
EXT_MIN_PEAK = 0.25  # heat that stands out less than this (stretched units) is no shape


def _lut(anchors) -> np.ndarray:
    x = np.array([a for a, _ in anchors])
    c = np.array([rgb for _, rgb in anchors], float)
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, x, c[:, k]) for k in range(3)], 1).round().astype(np.uint8)


IRONBOW = _lut(  # purple, magenta, red, orange, yellow, white
    [
        (0.0, (40, 0, 70)),
        (0.2, (90, 0, 140)),
        (0.4, (175, 0, 140)),
        (0.55, (225, 40, 70)),
        (0.7, (250, 120, 0)),
        (0.85, (255, 200, 40)),
        (1.0, (255, 255, 255)),
    ]
)


def colourize(g: np.ndarray, fg: np.ndarray, lut: np.ndarray = IRONBOW) -> np.ndarray:
    """Per-image range stretch of the foreground, then the palette; background stays black."""
    lo, hi = np.percentile(g[fg], [0.5, 99.5])
    t = np.clip((g - lo) / max(hi - lo, 1.0), 0, 1)
    rgb = lut[np.round(t * 255).astype(int)]
    rgb[~fg] = 0
    return rgb


def jpeg_roundtrip(rgb: np.ndarray, quality: int = 90) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def jpeg_patch(p: np.ndarray, rounds: int, quality: int) -> np.ndarray:
    """A raw intensity patch through `rounds` JPEG round trips at `quality`, on the 8-bit range
    of its own minimum and maximum (V4's augmentation; 0 rounds returns it unchanged)."""
    if rounds == 0:
        return p
    lo, hi = float(p.min()), float(p.max())
    if hi - lo < 1e-6:
        return p
    u = np.clip(np.round((p - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)
    for _ in range(rounds):
        buf = io.BytesIO()
        Image.fromarray(u).save(buf, format="JPEG", quality=quality)
        u = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
    return (lo + u.astype(np.float32) * (hi - lo) / 255.0).astype(np.float32)


def _jpeg_draw(rng: np.random.Generator) -> tuple[int, int]:
    lo, hi = JPEG_AUG_ROUNDS
    return int(rng.integers(lo, hi + 1)), int(
        rng.integers(JPEG_AUG_QUALITY[0], JPEG_AUG_QUALITY[1] + 1)
    )


def _homography(q: np.ndarray) -> np.ndarray:
    """3 x 3 map from patch coordinates (long side on top, PATCH) to image coordinates."""
    q = np.asarray(q, float)
    if np.linalg.norm(q[3] - q[0]) > np.linalg.norm(q[1] - q[0]):
        q = np.roll(q, -1, axis=0)
    w, h = PATCH
    a, b = [], []
    for (x, y), (u, v) in zip([[0, 0], [w, 0], [w, h], [0, h]], q, strict=True):
        a += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    c = np.linalg.solve(np.asarray(a, float), np.asarray(b, float))
    return np.array([[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], 1.0]])


def heat_image(
    g: np.ndarray, q, shape: str, amp: float, rng: np.random.Generator, ext=None
) -> np.ndarray:
    """Copy of the grey image `g` (float) with heat of `shape` added on the panel `q` (spot, cell, third, half, whole; `pair` heats the whole panel, its mate is heated apart;
    `external` uses the heat map `ext`, 40 x 64 in the patch frame, peak 1)."""
    hmat = np.linalg.inv(_homography(q))
    x0, y0 = np.floor(np.asarray(q).min(axis=0)).astype(int)
    x1, y1 = np.ceil(np.asarray(q).max(axis=0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, g.shape[1]), min(y1, g.shape[0])
    ys, xs = np.mgrid[y0:y1, x0:x1]
    p = hmat @ np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(xs.size)])
    u, v = (p[0] / p[2]).reshape(xs.shape), (p[1] / p[2]).reshape(xs.shape)
    w, h = PATCH
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if shape == "spot":
        cu, cv = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
        wt = np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * 2.5**2))
    elif shape == "cell":
        cu, cv = rng.integers(10) * w / 10, rng.integers(6) * h / 6
        wt = ((u >= cu) & (u < cu + w / 10) & (v >= cv) & (v < cv + h / 6)).astype(float)
    elif shape == "third":
        k = rng.integers(3)
        wt = ((v >= k * h / 3) & (v < (k + 1) * h / 3)).astype(float)
    elif shape == "half":
        wt = (u < w / 2).astype(float) if rng.random() < 0.5 else (u >= w / 2).astype(float)
    elif shape in ("whole", "pair"):
        wt = np.ones_like(u)
    elif shape == "external":
        wt = map_coordinates(np.asarray(ext, float), [v - 0.5, u - 0.5], order=1, mode="nearest")
    else:
        raise ValueError(shape)
    out = g.copy()
    out[y0:y1, x0:x1] += amp * wt * inside
    return out


def grey_rgb(g: np.ndarray) -> np.ndarray:
    return np.repeat(np.clip(np.round(g), 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def quads_of(polygons) -> list:
    out = []
    for poly in polygons:
        q = reduce_to_quad(poly) if len(poly) >= 4 else None
        out.append(None if q is None else _order_quad(q))
    return out


def column_neighbours(quads: list, k: int = 4) -> list:
    """Per panel, up to `k` other panels along its own long axis (the nearest first): centres
    0.5-3.5 panel lengths away along it and under half a panel width across it. Geometry of
    the image's own outlines only."""
    cen, ax, length, width = [], [], [], []
    for q in quads:
        if q is None:
            cen.append(None)
            ax.append(None)
            length.append(0.0)
            width.append(0.0)
            continue
        q = np.asarray(q, float)
        sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        i = int(np.argmin(sides))  # a short side; the long axis joins its midpoint to the other
        a = (q[(i + 2) % 4] + q[(i + 3) % 4]) / 2 - (q[i] + q[(i + 1) % 4]) / 2
        cen.append(q.mean(axis=0))
        ax.append(a / (np.linalg.norm(a) + 1e-9))
        length.append(float(np.linalg.norm(a)))
        width.append(float(min(sides)))
    out = []
    for i in range(len(quads)):
        if cen[i] is None:
            out.append([])
            continue
        b = np.array([-ax[i][1], ax[i][0]])
        cands = []
        for j in range(len(quads)):
            if j == i or cen[j] is None:
                continue
            d = cen[j] - cen[i]
            along, across = abs(float(d @ ax[i])), abs(float(d @ b))
            if 0.5 * length[i] < along < 3.5 * length[i] and across < 0.5 * width[i]:
                cands.append((along, j))
        out.append([j for _, j in sorted(cands)[:k]])
    return out


def image_stats(rgb: np.ndarray, quads: list, extra: bool = False) -> dict:
    """Rectified panels (raw intensity) and the image-level normalisers; `extra` adds the image
    top (`top`) and, per panel, the median of its column neighbours' patches (`nbr`, None when it
    has none) for the palette and column inputs."""
    arr, colour = intensity_rgb(rgb)
    out = stats_of(arr, rgb.max(axis=2) > DARK, quads, extra)
    out["colour"] = colour
    return out


def stats_of(arr: np.ndarray, lit: np.ndarray, quads: list, extra: bool = False) -> dict:
    """`image_stats` from an intensity image `arr` and its lit mask (the same statistics
    of the image read as within-image percentiles, `solar.hotrank.percentile_image`)."""
    img = Image.fromarray(arr.astype(np.float32))
    patches = [None if q is None else _rectify(img, q, (W, H)) for q in quads]
    good = [p for p in patches if p is not None]
    med = np.array([np.median(p) if p is not None else np.nan for p in patches], np.float32)
    if len(good) >= MIN_PANELS:
        tmpl = np.median(np.stack([p - np.median(p) for p in good]), axis=0)
    else:
        tmpl = np.zeros((H, W), np.float32)
    b = 3 * SCALE  # the frame left out, the same share of the panel at any scale
    inner = np.concatenate(
        [(p - np.median(p) - tmpl)[b:-b, b:-b].ravel() for p in good] or [np.zeros(1)]
    )
    sigma = 1.4826 * float(np.median(np.abs(inner - np.median(inner)))) + 1e-3
    ok = med[np.isfinite(med)]
    lev_m = float(np.median(ok)) if len(ok) else 0.0
    lev_s = 1.4826 * float(np.median(np.abs(ok - lev_m))) if len(ok) else 0.0
    out = {
        "patches": patches,
        "tmpl": tmpl.astype(np.float32),
        "sigma": sigma,
        "lev_m": lev_m,
        "lev_s": max(lev_s, sigma),
    }
    if extra:
        lit = arr[lit]
        out["top"] = float(np.percentile(lit, TOP_Q)) if lit.size else 1.0
        nb = column_neighbours(quads)
        good_nb = [[j for j in nb[i] if patches[j] is not None] for i in range(len(patches))]
        out["nbr"] = [
            np.median(np.stack([patches[j] for j in g]), axis=0)
            if patches[i] is not None and g
            else None
            for i, g in enumerate(good_nb)
        ]
        out["nbr_n"] = [len(g) if patches[i] is not None else 0 for i, g in enumerate(good_nb)]
    return out


def channels(
    p: np.ndarray,
    tmpl: np.ndarray,
    sigma: float,
    lev_m: float,
    lev_s: float,
    *,
    inputs: str = "base",
    top: float | None = None,
    nbr: np.ndarray | None = None,
):
    """The input channels of one rectified panel: the panel against the image template and
    against the image level (base); `palette` adds its place under the image top (0 at the top,
    negative below); `column` adds it against the median of its column neighbours (`nbr`; with
    none, against the template, the same as the first channel). `crop` reads the panel alone:
    stretched on its own (1st-99th percentile), its deviation from its median and its fine
    detail (minus a blur), so a crop teacher and our panels meet on equal terms."""
    if inputs == "crop":
        lo, hi = np.percentile(p, [1, 99])
        q = np.clip((p - lo) / max(hi - lo, 1e-3), -0.25, 1.25)
        cs = [(q - np.median(q)) * 4, (q - gaussian_filter(q, 2)) * 8]
        return np.clip(np.stack(cs), -CLIP, CLIP).astype(np.float32)
    c0 = (p - np.median(p) - tmpl) / sigma
    c1 = (p - lev_m) / lev_s
    cs = [c0, c1]
    if inputs in ("palette", "both"):
        cs.append((p / max(float(top), 1e-3) - 0.8) * 10)
    if inputs in ("column", "both"):
        cs.append(c0 if nbr is None else (p - nbr) / sigma)
    return np.clip(np.stack(cs), -CLIP, CLIP).astype(np.float32)


def synth_heat(p: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """A copy of the raw patch with heat of a random shape and strength (2-25 x sigma)."""
    shape = SHAPES[rng.integers(len(SHAPES))]
    amp = sigma * float(np.exp(rng.uniform(np.log(2.0), np.log(25.0))))
    yy, xx = np.mgrid[0:H, 0:W]
    if shape == "spot":
        cy, cx, s = rng.uniform(4, H - 4), rng.uniform(4, W - 4), rng.uniform(1.5, 4.0)
        w = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s**2))
    elif shape in ("cell", "two_cells"):
        ch, cw = H / 6, W / 10
        r, c = rng.integers(6), rng.integers(10)
        w = ((yy >= r * ch) & (yy < (r + 1) * ch) & (xx >= c * cw) & (xx < (c + 1) * cw)).astype(
            float
        )
        if shape == "two_cells":
            c2 = min(c + 1, 9) if rng.random() < 0.5 else c
            r2 = r if c2 != c else min(r + 1, 5)
            w += (yy >= r2 * ch) & (yy < (r2 + 1) * ch) & (xx >= c2 * cw) & (xx < (c2 + 1) * cw)
            w = np.minimum(w, 1.0)
    elif shape == "third":
        k = rng.integers(3)
        w = ((yy >= k * H / 3) & (yy < (k + 1) * H / 3)).astype(float)
    elif shape == "half":
        w = (xx < W / 2).astype(float) if rng.random() < 0.5 else (xx >= W / 2).astype(float)
    else:
        w = np.ones((H, W))
    w = gaussian_filter(w * rng.uniform(0.8, 1.0, size=(H, W)), rng.uniform(0.6, 1.2))
    return (p + amp * w / max(w.max(), 1e-6)).astype(np.float32)


# ---------------------------------------------------------------- cache of training patches


def _cache_image(stem: str):
    path = TRAIN_DIR / "IR" / "image" / f"{stem}.jpg"
    objs = load_labelme(TRAIN_DIR / "IR" / "label" / f"{stem}.json")
    if len(objs) < MIN_PANELS:
        return None
    polys = [o["points"] for o in objs]
    quads = quads_of(polys)
    label = np.array([o["label"] == "hotspot" for o in objs])
    rgb0 = np.asarray(Image.open(path).convert("RGB"))
    g = rgb0.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    fg = rgb0.max(axis=2) > DARK
    out = []
    for variant, rgb in (("grey", rgb0), ("ironbow", jpeg_roundtrip(colourize(g, fg)))):
        st = image_stats(rgb, quads)
        if variant == "grey":
            parts = panel_parts(path, polys)
        else:  # v2 sees the same pixels, from a lossless file
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "v.png"
                Image.fromarray(rgb).save(f)
                parts = panel_parts(f, polys)
        v2 = np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))
        out.append((variant, st, v2))
    return stem, label, quads, out


def build_cache(run_dir: Path, limit: int | None = None) -> Path:
    folds = load_folds(FOLDS_FILE)
    stems = list_stems(TRAIN_DIR, "IR")[:limit]
    with ProcessPoolExecutor() as ex:
        rows = [r for r in ex.map(_cache_image, stems, chunksize=4) if r]
    patches, img_idx, label, v2, panel_idx = [], [], [], [], []
    tmpl, sigma, lev_m, lev_s, img_stem, img_variant, img_fold = [], [], [], [], [], [], []
    for stem, lab, _, variants in rows:
        for variant, st, z in variants:
            m = len(tmpl)
            tmpl.append(st["tmpl"])
            sigma.append(st["sigma"])
            lev_m.append(st["lev_m"])
            lev_s.append(st["lev_s"])
            img_stem.append(stem)
            img_variant.append(variant)
            img_fold.append(folds[stem])
            for i, p in enumerate(st["patches"]):
                if p is None:
                    continue
                patches.append(p.astype(np.float16))
                img_idx.append(m)
                panel_idx.append(i)
                v2.append(z[i])
                if lab[i]:
                    label.append(1)
                elif np.isfinite(z[i]) and z[i] < NEG_MAX_V2:
                    label.append(0)
                else:
                    label.append(-1)  # possibly unlabelled heat: left out of training
    out = run_dir / "cache.npz"
    np.savez_compressed(
        out,
        patches=np.stack(patches),
        img_idx=np.array(img_idx, np.int32),
        panel_idx=np.array(panel_idx, np.int32),
        label=np.array(label, np.int8),
        v2=np.array(v2, np.float32),
        tmpl=np.stack(tmpl).astype(np.float16),
        sigma=np.array(sigma, np.float32),
        lev_m=np.array(lev_m, np.float32),
        lev_s=np.array(lev_s, np.float32),
        img_stem=np.array(img_stem),
        img_variant=np.array(img_variant),
        img_fold=np.array(img_fold, np.int8),
    )
    return out


def external_shapes(seed: int = 0, sources=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heat maps (n, 40, 64), peak 1, of real faults: every external crop of the
    `EXT_FAMILIES` stretched on its own (`solar.external.normalise`), minus its source's median
    normal crop (what a healthy module of that source looks like), minus its own median; the
    positive part smoothed (sigma 0.5) and scaled to a peak of 1. Crops whose heat stands out by
    less than `EXT_MIN_PEAK` are left out; at most `EXT_PER_FAMILY` per family, seeded.
    `sources` keeps the crops of those sources only (default all; an uploaded version uses only
    sources whose licence allows it: PVF-10 stays out until its authors agree).
    Returns the maps, their families and their sources."""
    from solar.external import build, normalise

    recs, patches = build()
    n = np.stack([normalise(p) for p in patches])
    src = np.array([r["source"] for r in recs])
    fam = np.array([r["family"] for r in recs])
    tmpl = {s: np.median(n[(src == s) & (fam == "normal")], axis=0) for s in sorted(set(src))}
    rng = np.random.default_rng(seed)
    maps, fams, srcs = [], [], []
    use = np.ones(len(src), bool) if sources is None else np.isin(src, list(sources))
    for f in EXT_FAMILIES:
        kept = 0
        for i in rng.permutation(np.flatnonzero((fam == f) & use)):
            h = n[i] - tmpl[src[i]]
            h = gaussian_filter(np.clip(h - np.median(h), 0, None), 0.5)
            if h.max() < EXT_MIN_PEAK:
                continue
            maps.append((h / h.max()).astype(np.float32))
            fams.append(f)
            srcs.append(src[i])
            kept += 1
            if kept == EXT_PER_FAMILY:
                break
    return np.stack(maps), np.array(fams), np.array(srcs)


_BANK: dict = {}


def _load_bank(path):
    z = np.load(path)
    _BANK.update(maps=z["maps"].astype(np.float32), families=z["families"])


def _synth_image(args):
    """Image-domain synthetic positives of one training image (both palettes)."""
    stem, per_image, seed = args
    path = TRAIN_DIR / "IR" / "image" / f"{stem}.jpg"
    objs = load_labelme(TRAIN_DIR / "IR" / "label" / f"{stem}.json")
    if len(objs) < MIN_PANELS:
        return None
    polys = [o["points"] for o in objs]
    quads = quads_of(polys)
    label = np.array([o["label"] == "hotspot" for o in objs])
    parts = panel_parts(path, polys)
    v2 = np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))
    cand = [
        i
        for i in range(len(polys))
        if not label[i] and quads[i] is not None and np.isfinite(v2[i]) and v2[i] < 2
    ]
    if not cand:
        return None
    rgb0 = np.asarray(Image.open(path).convert("RGB"))
    g = rgb0.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    fg = rgb0.max(axis=2) > DARK
    centres = np.array(
        [np.asarray(q).mean(0) if q is not None else (np.inf, np.inf) for q in quads]
    )
    rng = np.random.default_rng([seed, zlib.crc32(stem.encode())])
    out = []
    for variant in ("grey", "ironbow"):
        for _ in range(per_image):
            i = int(rng.choice(cand))
            if _BANK:  # external shapes, random flips
                j = int(rng.integers(len(_BANK["maps"])))
                ext = _BANK["maps"][j]
                if rng.random() < 0.5:
                    ext = ext[::-1]
                if rng.random() < 0.5:
                    ext = ext[:, ::-1]
                shape = f"ext_{_BANK['families'][j]}"
            else:
                ext = None
                shape = IMAGE_SHAPES[rng.integers(len(IMAGE_SHAPES))]
            amp = float(np.exp(rng.uniform(np.log(IMAGE_AMPS[0]), np.log(IMAGE_AMPS[1]))))
            gh = heat_image(g, quads[i], "external" if ext is not None else shape, amp, rng, ext)
            if shape == "pair":
                dist = np.linalg.norm(centres - centres[i], axis=1)
                dist[i] = np.inf
                mate = int(np.argmin(dist))
                if quads[mate] is not None:
                    gh = heat_image(gh, quads[mate], "whole", amp, rng)
            rgb = jpeg_roundtrip(grey_rgb(gh) if variant == "grey" else colourize(gh, fg))
            st = image_stats(rgb, quads)
            if st["patches"][i] is None:
                continue
            out.append(
                (
                    variant,
                    shape,
                    amp,
                    st["patches"][i].astype(np.float16),
                    st["tmpl"].astype(np.float16),
                    st["sigma"],
                    st["lev_m"],
                    st["lev_s"],
                )
            )
    return stem, out


def build_synth(
    run_dir: Path,
    per_image: int = 8,
    seed: int = 0,
    limit=None,
    source: str = "hand",
    ext_sources=None,
) -> Path:
    """`synth.npz` (`source` hand) or `synth_external.npz` (`source` external): per training
    image and palette, `per_image` copies with one unlabelled panel (v2 < 2) heated in the grey
    image before the palette and the JPEG (hand: `IMAGE_SHAPES`; external: the heat maps of
    `external_shapes`, saved as `ext_shapes.npz`; strength `IMAGE_AMPS` either way); the heated
    panel's patch and the statistics of the heated image."""
    folds = load_folds(FOLDS_FILE)
    stems = list_stems(TRAIN_DIR, "IR")[:limit]
    init, initargs = None, ()
    if source == "external":
        maps, fams, srcs = external_shapes(seed, ext_sources)
        bank = run_dir / "ext_shapes.npz"
        np.savez_compressed(bank, maps=maps.astype(np.float16), families=fams, sources=srcs)
        print({s: int((srcs == s).sum()) for s in sorted(set(srcs))}, flush=True)
        init, initargs = _load_bank, (bank,)
    with ProcessPoolExecutor(initializer=init, initargs=initargs) as ex:
        rows = [
            r
            for r in ex.map(_synth_image, [(st, per_image, seed) for st in stems], chunksize=4)
            if r
        ]
    cols = {k: [] for k in ("variant", "shape", "amp", "patches", "tmpl", "sigma", "lev_m")}
    cols.update(lev_s=[], fold=[], stem=[])
    for stem, samples in rows:
        for variant, shape, amp, p, t, sg, lm, ls in samples:
            for k, v in zip(
                ("variant", "shape", "amp", "patches", "tmpl", "sigma", "lev_m", "lev_s"),
                (variant, shape, amp, p, t, sg, lm, ls),
                strict=True,
            ):
                cols[k].append(v)
            cols["fold"].append(folds[stem])
            cols["stem"].append(stem)
    out = run_dir / ("synth_external.npz" if source == "external" else "synth.npz")
    np.savez_compressed(
        out,
        variant=np.array(cols["variant"]),
        shape=np.array(cols["shape"]),
        amp=np.array(cols["amp"], np.float32),
        patches=np.stack(cols["patches"]),
        tmpl=np.stack(cols["tmpl"]),
        sigma=np.array(cols["sigma"], np.float32),
        lev_m=np.array(cols["lev_m"], np.float32),
        lev_s=np.array(cols["lev_s"], np.float32),
        fold=np.array(cols["fold"], np.int8),
        stem=np.array(cols["stem"]),
    )
    return out


def _synth_pair_image(args):
    """Before / after pairs of one training image (both palettes; `build_pairs`)."""
    stem, per_image, seed = args
    path = TRAIN_DIR / "IR" / "image" / f"{stem}.jpg"
    objs = load_labelme(TRAIN_DIR / "IR" / "label" / f"{stem}.json")
    if len(objs) < MIN_PANELS:
        return None
    polys = [o["points"] for o in objs]
    quads = quads_of(polys)
    label = np.array([o["label"] == "hotspot" for o in objs])
    parts = panel_parts(path, polys)
    v2 = np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))
    cand = [
        i
        for i in range(len(polys))
        if not label[i] and quads[i] is not None and np.isfinite(v2[i]) and v2[i] < PAIR_MAX_V2
    ]
    if not cand:
        return None
    rgb0 = np.asarray(Image.open(path).convert("RGB"))
    g = rgb0.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    fg = rgb0.max(axis=2) > DARK
    rng = np.random.default_rng([seed, zlib.crc32(stem.encode()), 3])
    out = []
    for variant in ("grey", "ironbow"):

        def render(x, variant=variant):  # the same palette and JPEG for both members
            return jpeg_roundtrip(grey_rgb(x) if variant == "grey" else colourize(x, fg))

        before = image_stats(render(g), quads)
        for _ in range(per_image):
            i = int(rng.choice(cand))
            if before["patches"][i] is None:
                continue
            j = int(rng.integers(len(_BANK["maps"])))
            ext = _BANK["maps"][j]
            if rng.random() < 0.5:
                ext = ext[::-1]
            if rng.random() < 0.5:
                ext = ext[:, ::-1]
            fam = str(_BANK["families"][j])
            lo, hi = PAIR_FAMILY_AMPS[fam]
            amp = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            after = image_stats(render(heat_image(g, quads[i], "external", amp, rng, ext)), quads)
            if after["patches"][i] is None:
                continue
            out.append(
                (
                    variant,
                    fam,
                    amp,
                    float(v2[i]),
                    *(
                        st[k] if k != "patches" else st[k][i]
                        for st in (after, before)
                        for k in ("patches", "tmpl", "sigma", "lev_m", "lev_s")
                    ),
                )
            )
    return stem, out


PAIR_COLS = ("patches", "tmpl", "sigma", "lev_m", "lev_s")


def build_pairs(run_dir: Path, per_image: int = 8, seed: int = 0, limit=None, ext_sources=None):
    """`synth_paired.npz`: per training image and palette, `per_image` before / after pairs
    (`_synth_pair_image`); the heat maps of `external_shapes` are saved as `ext_shapes.npz`."""
    folds = load_folds(FOLDS_FILE)
    stems = list_stems(TRAIN_DIR, "IR")[:limit]
    maps, fams, srcs = external_shapes(seed, ext_sources)
    bank = run_dir / "ext_shapes.npz"
    np.savez_compressed(bank, maps=maps.astype(np.float16), families=fams, sources=srcs)
    print({s: int((srcs == s).sum()) for s in sorted(set(srcs))}, flush=True)
    with ProcessPoolExecutor(initializer=_load_bank, initargs=(bank,)) as ex:
        rows = [
            r
            for r in ex.map(_synth_pair_image, [(st, per_image, seed) for st in stems], chunksize=4)
            if r
        ]
    cols = {k: [] for k in ("variant", "family", "amp", "base_v2", "fold", "stem")}
    for side in ("a", "b"):
        cols.update({f"{k}_{side}": [] for k in PAIR_COLS})
    for stem, samples in rows:
        for variant, fam, amp, bv2, *rest in samples:
            for k, v in zip(
                ("variant", "family", "amp", "base_v2"), (variant, fam, amp, bv2), strict=True
            ):
                cols[k].append(v)
            for n, (side, k) in enumerate((s, k) for s in ("a", "b") for k in PAIR_COLS):
                v = rest[n]
                cols[f"{k}_{side}"].append(v.astype(np.float16) if k in ("patches", "tmpl") else v)
            cols["fold"].append(folds[stem])
            cols["stem"].append(stem)
    out = run_dir / "synth_paired.npz"
    arrays = {}
    for k, v in cols.items():
        if k.startswith(("patches", "tmpl")):
            arrays[k] = np.stack(v)
        elif k in ("variant", "family", "stem"):
            arrays[k] = np.array(v)
        elif k == "fold":
            arrays[k] = np.array(v, np.int8)
        else:
            arrays[k] = np.array(v, np.float32)
    np.savez_compressed(out, **arrays)
    return out


# ---------------------------------------------------------------- model


def make_model(arch: str = "hotnet", in_ch: int = 2):
    import torch
    from torch import nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class Res(nn.Module):  # two 3 x 3 convolutions, squeeze-excitation, a skip
        def __init__(self, i, o):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o),
            )  # fmt: skip
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(o, max(o // 8, 4), 1), nn.ReLU(inplace=True),
                nn.Conv2d(max(o // 8, 4), o, 1), nn.Sigmoid(),
            )  # fmt: skip
            self.skip = nn.Identity() if i == o else nn.Conv2d(i, o, 1)

        def forward(self, x):
            h = self.body(x)
            return torch.relu(h * self.se(h) + self.skip(x))

    class WideNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                *block(in_ch, 48), Res(48, 48), Res(48, 48), nn.MaxPool2d(2),
                Res(48, 96), Res(96, 96), nn.MaxPool2d(2),
                Res(96, 192), Res(192, 192),
            )  # fmt: skip
            self.head = nn.Sequential(nn.Linear(384, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

        def forward(self, x):
            h = self.f(x)
            h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
            return self.head(h).squeeze(1)

    class HotNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                *block(in_ch, 32), *block(32, 32), nn.MaxPool2d(2),
                *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
                *block(64, 128), *block(128, 128),
            )  # fmt: skip
            self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

        def forward(self, x):
            import torch

            h = self.f(x)
            h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
            return self.head(h).squeeze(1)

    if arch not in ARCHS:
        raise ValueError(arch)
    return HotNet() if arch == "hotnet" else WideNet()


class Cache:
    def __init__(self, path: Path):
        z = np.load(path)
        self.__dict__.update({k: z[k] for k in z.files})

    def x(
        self,
        rows,
        heat_rng: np.random.Generator | None = None,
        flip_rng=None,
        jpeg_rng=None,
        inputs: str = "base",
    ) -> np.ndarray:
        if inputs in NEEDS_IMAGE_EXTRA and not hasattr(self, "nbr"):
            raise ValueError(f"inputs {inputs!r} need a cache with `top` and `nbr`")
        out = np.empty((len(rows), INPUTS[inputs], H, W), np.float32)
        for n, r in enumerate(rows):
            m = self.img_idx[r]
            p = self.patches[r].astype(np.float32)
            if heat_rng is not None:
                p = synth_heat(p, float(self.sigma[m]), heat_rng)
            if jpeg_rng is not None:
                p = jpeg_patch(p, *_jpeg_draw(jpeg_rng))
            extra = {"inputs": "crop"} if inputs == "crop" else {}
            if inputs in NEEDS_IMAGE_EXTRA:
                nb = self.nbr[r].astype(np.float32) if self.nbr_n[r] > 0 else None
                extra = {"inputs": inputs, "top": float(self.top[m]), "nbr": nb}
            c = channels(
                p,
                self.tmpl[m].astype(np.float32),
                self.sigma[m],
                self.lev_m[m],
                self.lev_s[m],
                **extra,
            )
            if flip_rng is not None:
                if flip_rng.random() < 0.5:
                    c = c[:, ::-1]
                if flip_rng.random() < 0.5:
                    c = c[:, :, ::-1]
            out[n] = c
        return out


class Synth:
    """Image-domain synthetic positives (`build_synth`)."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.__dict__.update({k: z[k] for k in z.files})

    def x(self, rows, flip_rng=None) -> np.ndarray:
        out = np.empty((len(rows), 2, H, W), np.float32)
        for n, r in enumerate(rows):
            c = channels(
                self.patches[r].astype(np.float32),
                self.tmpl[r].astype(np.float32),
                self.sigma[r],
                self.lev_m[r],
                self.lev_s[r],
            )
            if flip_rng is not None:
                if flip_rng.random() < 0.5:
                    c = c[:, ::-1]
                if flip_rng.random() < 0.5:
                    c = c[:, :, ::-1]
            out[n] = c
        return out


class Pairs:
    """Before / after pairs (`build_pairs`); both members of a row get the same flips."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.__dict__.update({k: z[k] for k in z.files})

    def x(self, rows, flip_rng=None, jpeg_rng=None) -> tuple[np.ndarray, np.ndarray]:
        out = {side: np.empty((len(rows), 2, H, W), np.float32) for side in ("a", "b")}
        for n, r in enumerate(rows):
            flips = (
                (flip_rng.random() < 0.5, flip_rng.random() < 0.5)
                if flip_rng is not None
                else (False, False)
            )
            jpeg = _jpeg_draw(jpeg_rng) if jpeg_rng is not None else (0, 0)  # same for a and b
            for side in ("a", "b"):
                c = channels(
                    jpeg_patch(getattr(self, f"patches_{side}")[r].astype(np.float32), *jpeg),
                    getattr(self, f"tmpl_{side}")[r].astype(np.float32),
                    getattr(self, f"sigma_{side}")[r],
                    getattr(self, f"lev_m_{side}")[r],
                    getattr(self, f"lev_s_{side}")[r],
                )
                if flips[0]:
                    c = c[:, ::-1]
                if flips[1]:
                    c = c[:, :, ::-1]
                out[side][n] = c
        return out["a"], out["b"]


def variant_name(synth: str, arch: str = "hotnet") -> str:
    """Folder of a trained variant: the synth, then the architecture when it is not the default
    (`paired`, `paired_wide`); `train(tag=...)` names a control run apart (e.g. `paired_s20`)."""
    return synth + ("" if arch == "hotnet" else f"_{arch}")


def train(
    cache: Cache,
    fold: str,
    run_dir: Path,
    steps: int = 4000,
    seed: int = 0,
    synth: str = "patch",
    synth_cache: Synth | Pairs | None = None,
    arch: str = "hotnet",
    tag: str | None = None,
    logit_l2: float = 0.0,
    jpeg_aug: bool = False,
    inputs: str = "base",
) -> Path:
    """One model on every fold but `fold` (or all images); weights in `run_dir/<tag>/` (default
    `variant_name`). `steps` 0 keeps the random initial weights (a control). Paired only (V4):
    `logit_l2` adds that weight times the mean squared logit to the loss, `jpeg_aug` sends every
    patch through 0-2 random JPEG round trips. `inputs` other than base need real
    positives only (`synth` none) and a cache built with them."""
    if inputs != "base" and synth != "none":
        raise ValueError("the palette and column inputs exist for real positives only")
    if SCALE != 1 and synth != "none":
        raise ValueError("synthetic heat is drawn in the 40 x 64 frame (SOLAR_PATCH_SCALE=1)")
    import torch

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    img_fold = cache.img_fold[cache.img_idx]
    use = np.ones(len(cache.label), bool) if fold == "all" else img_fold != int(fold)
    pos = np.flatnonzero(use & (cache.label == 1))
    neg = np.flatnonzero(use & (cache.label == 0))
    syn = None
    if synth in ("image", "external", "paired"):
        syn = np.flatnonzero(
            np.ones(len(synth_cache.fold), bool) if fold == "all" else synth_cache.fold != int(fold)
        )
    rng = np.random.default_rng([seed, zlib.crc32(fold.encode())])
    model = make_model(arch, INPUTS[inputs]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = (
        torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps) if steps else None
    )
    lossf = torch.nn.BCEWithLogitsLoss()
    n_pos, n_syn, n_neg = 48, 104, 104
    n_pair = 96  # paired: 48 real positives and 104 real negatives, plus 96 pairs
    log = []
    model.train()
    for step in range(steps):
        if synth == "paired":
            jr = rng if jpeg_aug else None
            xr = np.concatenate(
                [
                    cache.x(rng.choice(pos, n_pos), flip_rng=rng, jpeg_rng=jr),
                    cache.x(rng.choice(neg, n_neg), flip_rng=rng, jpeg_rng=jr),
                ]
            )
            xa, xb = synth_cache.x(rng.choice(syn, n_pair), flip_rng=rng, jpeg_rng=jr)
            yr = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.float32)
            out = model(torch.from_numpy(np.concatenate([xr, xa, xb])).to(dev))
            n = len(xr)
            gap = out[n : n + n_pair] - out[n + n_pair :]
            loss = (
                lossf(out[:n], torch.from_numpy(yr).to(dev))
                + torch.nn.functional.softplus(PAIR_MARGIN - gap).mean()
                + logit_l2 * out.pow(2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % 200 == 0 or step == steps - 1:
                log.append(
                    {
                        "step": step,
                        "loss": round(loss.item(), 4),
                        "pair_gap": round(gap.mean().item(), 3),
                        "logit_sd": round(out.std().item(), 3),
                    }
                )
                print(fold, step, round(loss.item(), 4), round(gap.mean().item(), 3), flush=True)
            continue
        if synth == "none":  # the same number of positives, all real
            parts = [cache.x(rng.choice(pos, n_pos + n_syn), flip_rng=rng, inputs=inputs)]
        elif synth in ("image", "external"):
            parts = [
                cache.x(rng.choice(pos, n_pos), flip_rng=rng),
                synth_cache.x(rng.choice(syn, n_syn), flip_rng=rng),
            ]
        else:
            parts = [
                cache.x(rng.choice(pos, n_pos), flip_rng=rng),
                cache.x(rng.choice(neg, n_syn), heat_rng=rng, flip_rng=rng),
            ]
        x = np.concatenate(parts + [cache.x(rng.choice(neg, n_neg), flip_rng=rng, inputs=inputs)])
        y = np.concatenate([np.ones(n_pos + n_syn), np.zeros(n_neg)]).astype(np.float32)
        xb, yb = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        loss = lossf(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(loss.item(), 4)})
            print(fold, step, round(loss.item(), 4), flush=True)
    name = tag or variant_name(synth, arch)
    (run_dir / name).mkdir(parents=True, exist_ok=True)
    out = run_dir / name / f"hotcnn_{fold}.pt"
    state = model.state_dict()
    if (
        inputs != "base" or SCALE != 1
    ):  # a scale other than 1 is recorded, so load_model can check it
        torch.save({"arch": arch, "state": state, "inputs": inputs, "scale": SCALE}, out)
    else:  # the format of every earlier run
        torch.save(state if arch == "hotnet" else {"arch": arch, "state": state}, out)
    (run_dir / name / f"train_{fold}.json").write_text(
        json.dumps(
            {
                "fold": fold,
                "steps": steps,
                "seed": seed,
                "synth": synth,
                "arch": arch,
                "weights": int(sum(t.numel() for t in model.parameters())),
                "pos": len(pos),
                "neg": len(neg),
                "synthetic_pool": None if syn is None else len(syn),
                "logit_l2": logit_l2,
                "jpeg_aug": jpeg_aug,
                "inputs": inputs,
                "log": log,
            }
        ),
        encoding="utf-8",
    )
    return out


def load_model(path: Path, device: str = "cpu"):
    import torch

    obj = torch.load(path, map_location=device)
    # the net takes any size, so a wrong SOLAR_PATCH_SCALE fails silently; a
    # checkpoint without the field was trained at 40 x 64
    trained = obj.get("scale", 1) if isinstance(obj, dict) and "state" in obj else 1
    if trained != SCALE:
        raise ValueError(
            f"{path} was trained at SOLAR_PATCH_SCALE={trained}, this process has {SCALE}"
        )
    inputs = "base"
    if isinstance(obj, dict) and "arch" in obj:  # a non-default architecture
        inputs = obj.get("inputs", "base")  # palette / column inputs
        model = make_model(obj["arch"], INPUTS[inputs])
        model.load_state_dict(obj["state"])
    else:
        model = make_model()
        model.load_state_dict(obj)
    model.inputs = inputs
    return model.to(device).eval()


def predict(model, x: np.ndarray, device: str = "cpu", batch: int = 1024) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[i : i + batch]).to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def score_image(model, rgb: np.ndarray, polygons: list, device: str = "cpu") -> np.ndarray:
    """CNN logit of every polygon of one image (NaN where it cannot be rectified or the image
    has too few panels for a template)."""
    inputs = getattr(model, "inputs", "base")
    quads = quads_of(polygons)
    st = image_stats(rgb, quads, extra=inputs in NEEDS_IMAGE_EXTRA)
    out = np.full(len(polygons), np.nan, np.float32)
    rows = [i for i, p in enumerate(st["patches"]) if p is not None]
    if len(rows) < MIN_PANELS:
        return out
    if inputs in NEEDS_IMAGE_EXTRA:
        extra = lambda i: {"inputs": inputs, "top": st["top"], "nbr": st["nbr"][i]}
    else:
        extra = lambda i: {"inputs": inputs} if inputs == "crop" else {}
    x = np.stack(
        [
            channels(
                st["patches"][i], st["tmpl"], st["sigma"], st["lev_m"], st["lev_s"], **extra(i)
            )
            for i in rows
        ]
    )
    out[rows] = predict(model, x, device)
    return out


def swap_by_cnn(pred: dict, root, model, k: int, reason: str) -> dict:
    """An equal swap in false-colour IR by the CNN logit,
    among panels whose peak is off the top long side only (`edge_peaks`), so it leaves the
    position question of L1 alone. Out: the `k` sent hotspots of v2 <= 7.5 with the lowest logit
    over all colour images together (an image keeps its last hotspot, edge ones included); in: as
    many normal panels of v2 > 3 with the highest logit. Run on the final outlines. Counts."""
    from solar.masksnap import load_mask

    outs, ins, n_hot = [], [], {}
    for key in sorted(pred):
        objs = pred[key]
        if key.split("/")[1] != "IR" or not objs or not load_mask(root / key)[1]:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        edge = edge_peaks(root / key, polys)
        rgb = np.asarray(Image.open(root / key).convert("RGB"))
        logit = score_image(model, rgb, polys)
        n_hot[key] = sum(o["label"] == "hotspot" for o in objs)
        for i, o in enumerate(objs):
            if edge[i] or not (np.isfinite(v2[i]) and np.isfinite(logit[i])):
                continue
            if o["label"] == "hotspot" and v2[i] <= 7.5:
                outs.append((float(logit[i]), key, i, float(v2[i])))
            elif o["label"] == "solar_panel" and v2[i] > 3:
                ins.append((float(logit[i]), key, i, float(v2[i])))
    # ties: the lower v2 leaves first and the higher v2 comes in first (no file order)
    outs.sort(key=lambda t: (t[0], t[3]))
    ins.sort(key=lambda t: (-t[0], -t[3]))
    k = min(k, len(ins))  # an equal swap even when few panels can come in
    chosen_out, last = [], None
    for t in outs:
        _, key, i, _ = t
        if len(chosen_out) == k:
            break
        if n_hot[key] > 1:
            chosen_out.append((key, i))
            n_hot[key] -= 1
            last = t
    chosen_in = [(key, i) for _, key, i, _ in ins[: len(chosen_out)]]
    # a tie across either cut would be settled by the file order: stop
    taken, m = set(chosen_out), len(chosen_out)
    if (
        last is not None
        and any(
            (t[0], t[3]) == (last[0], last[3]) and (t[1], t[2]) not in taken and n_hot[t[1]] > 1
            for t in outs
        )
    ) or (0 < m < len(ins) and (ins[m - 1][0], ins[m - 1][3]) == (ins[m][0], ins[m][3])):
        raise RuntimeError("a tie at the cut would be settled by the file order (rules.md 12)")
    for key, i in chosen_out:
        o = pred[key][i]
        o["label"] = "solar_panel"
        o.pop("reason", None)
    for key, i in chosen_in:
        o = pred[key][i]
        o["label"], o["reason"] = "hotspot", reason
    return {
        "out": len(chosen_out),
        "in": len(chosen_in),
        "images": len({k for k, _ in chosen_out} | {k for k, _ in chosen_in}),
    }


def black_share(rgb: np.ndarray, polygons: list) -> np.ndarray:
    """Share of each rectified panel on the image's black background (NaN where the panel cannot
    be rectified). Such a panel's dark part lowers its median, so the rest looks warm against the
    template. One image only."""
    from solar.masksnap import mask_from_rgb

    img = Image.fromarray(mask_from_rgb(rgb)[0].astype(np.float32))
    out = np.full(len(polygons), np.nan, np.float32)
    for i, q in enumerate(quads_of(polygons)):
        if q is not None:
            out[i] = float((_rectify(img, q) < 0.5).mean())
    return out


def add_by_cnn(
    pred: dict,
    root,
    model,
    k: int,
    lo: float,
    hi: float,
    reason: str,
    max_black: float | None = None,
) -> dict:
    """Add only: in false-colour IR, among normal panels whose peak
    is off the top long side and whose v2 is in (`lo`, `hi`] (a band), the `k` with the highest CNN
    logit become hotspots (ties: the higher v2). Nothing is taken out. With `max_black`, panels with more
    than that share on the black background (`black_share`) are left out of the pool. Run
    on the final outlines. Counts."""
    from solar.masksnap import load_mask

    cands, n_black = [], 0
    for key in sorted(pred):
        objs = pred[key]
        if key.split("/")[1] != "IR" or not objs or not load_mask(root / key)[1]:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        edge = edge_peaks(root / key, polys)
        rgb = np.asarray(Image.open(root / key).convert("RGB"))
        logit = score_image(model, rgb, polys)
        black = None if max_black is None else black_share(rgb, polys)
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel" or edge[i]:
                continue
            if np.isfinite(v2[i]) and np.isfinite(logit[i]) and lo < v2[i] <= hi:
                if black is not None and not black[i] <= max_black:
                    n_black += 1
                    continue
                cands.append((float(logit[i]), float(v2[i]), key, i))
    # ties: the higher v2; still equal at the cut -> the group stays out
    chosen = head_whole_ties(cands, k, key=lambda t: (-t[0], -t[1]))
    for _, _, key, i in chosen:
        pred[key][i]["label"], pred[key][i]["reason"] = "hotspot", reason
    out = {
        "pool": len(cands),
        "added": len(chosen),
        "images": len({key for _, _, key, _ in chosen}),
        "band": [lo, hi],
    }
    if max_black is not None:
        out |= {"max_black": max_black, "black_left_out": n_black}
    return out


def rerank_by_cnn(pred: dict, root, model, reason: str, protect_v2: float | None = None) -> dict:
    """In false-colour IR, every
    panel whose peak is off the top long side is re-chosen by the fixed sum v2 + CNN logit (both
    in their own units, no test statistics), keeping the number of off-edge hotspots; panels on
    the top long side stay as they are (the position question is L1's). Every image that sends
    a hotspot keeps one: an image without a kept hotspot keeps its best off-edge panel. With
    `protect_v2`, sent hotspots of v2 above it stay as well and are not re-chosen (the
    logit spreads 2.2 times as wide as v2, so the plain sum dropped 17 strong local hot spots,
    v2 7.8-11.9, that `swap_by_cnn` would never touch). A hotspot without a finite score stays and
    counts as kept. Ties go to the higher v2, not to the file order. Run on the final outlines.
    Counts."""
    from solar.masksnap import load_mask

    cands, edge_hot, had_hot, n_hot, kept = [], {}, set(), 0, 0
    for key in sorted(pred):
        objs = pred[key]
        if key.split("/")[1] != "IR" or not objs or not load_mask(root / key)[1]:
            continue
        polys = [o["points"] for o in objs]
        v2 = hot_scores_v2(root / key, polys)
        edge = edge_peaks(root / key, polys)
        rgb = np.asarray(Image.open(root / key).convert("RGB"))
        logit = score_image(model, rgb, polys)
        for i, o in enumerate(objs):
            if o["label"] == "hotspot":
                had_hot.add(key)
            if edge[i]:
                edge_hot[key] = edge_hot.get(key, 0) + (o["label"] == "hotspot")
                continue
            fixed = not (np.isfinite(v2[i]) and np.isfinite(logit[i])) or (
                protect_v2 is not None and o["label"] == "hotspot" and v2[i] > protect_v2
            )
            if fixed:  # stays as it is and keeps its image covered
                if o["label"] == "hotspot":
                    edge_hot[key] = edge_hot.get(key, 0) + 1
                    kept += 1
                continue
            cands.append((float(v2[i] + logit[i]), key, i, float(v2[i])))
            n_hot += o["label"] == "hotspot"
    cands.sort(key=lambda t: (-t[0], -t[3]))  # ties: the higher v2 first
    chosen = set()
    for _, key, i, _ in cands:  # an image left without a kept hotspot keeps its best panel
        if key in had_hot and not edge_hot.get(key) and not any(k == key for k, _ in chosen):
            chosen.add((key, i))
    last = None
    for t in cands:
        if len(chosen) >= n_hot:
            break
        if (t[1], t[2]) not in chosen:
            chosen.add((t[1], t[2]))
            last = t
    # a tie across the cut would be settled by the file order: stop
    if last is not None and any(
        (t[0], t[3]) == (last[0], last[3]) and (t[1], t[2]) not in chosen for t in cands
    ):
        raise RuntimeError("a tie at the cut would be settled by the file order (rules.md 12)")
    added = removed = 0
    touched = set()
    for _, key, i, _ in cands:
        o = pred[key][i]
        want = (key, i) in chosen
        if want and o["label"] != "hotspot":
            o["label"], o["reason"] = "hotspot", reason
            added += 1
            touched.add(key)
        elif not want and o["label"] == "hotspot":
            o["label"] = "solar_panel"
            o.pop("reason", None)
            removed += 1
            touched.add(key)
    return {
        "off_edge_hotspots": n_hot,
        "kept_fixed": kept,
        "added": added,
        "removed": removed,
        "images": len(touched),
    }


def polygons_sha(polygons: list) -> str:
    """Fingerprint of an image's polygon list (written next to the scores)."""
    import hashlib

    return hashlib.sha256(json.dumps(polygons).encode()).hexdigest()[:16]


def cnn_score_of(scores: dict):
    """`score_of(key, path, polygons)` for `solar.hotblob2.swap_hot_panels` from precomputed CNN
    logits (`test_scores.json`); refuses scores computed on other polygons."""

    def score_of(key, path, polygons):
        rec = scores["images"].get(key)
        if rec is None or rec["polygons_sha"] != polygons_sha(polygons):
            raise ValueError(f"CNN scores do not match the panels of {key}")
        return np.array([np.nan if v is None else v for v in rec["cnn"]], float)

    return score_of


def relabel_with_scores(
    pred: dict[str, list[dict]],
    scores: dict,
    reason: str,
    add_grey: float | None = None,
    add_colour: float | None = None,
    drop_below: float | None = None,
) -> dict[str, int]:
    """Change hotspot labels of IR images with precomputed CNN logits (`test_scores.json`,
    computed on the same panels before snapping): normal panels above the grey or colour cut-off
    become hotspot; hotspots below `drop_below` become normal, except the best one of an image
    that would otherwise lose all its hotspots (an IR image that had a hotspot keeps one; the text
    score fell to 0 when such images were empty or repeated a sentence)."""
    counts = {"added": 0, "dropped": 0, "kept_for_cover": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs:
            continue
        rec = scores["images"].get(key)
        if rec is None or rec["polygons_sha"] != polygons_sha([o["points"] for o in objs]):
            raise ValueError(f"CNN scores do not match the panels of {key}")
        z = np.array([np.nan if v is None else v for v in rec["cnn"]], float)
        add = add_colour if rec["colour"] else add_grey
        had = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if add is not None:
            for i, o in enumerate(objs):
                if o["label"] == "solar_panel" and np.isfinite(z[i]) and z[i] > add:
                    o["label"], o["reason"] = "hotspot", reason
                    counts["added"] += 1
        if drop_below is not None and had:
            hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
            low = [i for i in hot if not (np.isfinite(z[i]) and z[i] >= drop_below)]
            if len(low) == len(hot):  # keep the best one so the image is not left empty
                best = max(hot, key=lambda i: z[i] if np.isfinite(z[i]) else -np.inf)
                low.remove(best)
                counts["kept_for_cover"] += 1
            for i in low:
                objs[i]["label"] = "solar_panel"
                objs[i].pop("reason", None)
                counts["dropped"] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "synth", "pairs", "train"])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--fold", default="all")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--synth", choices=SYNTHS, default="patch")
    ap.add_argument("--arch", choices=ARCHS, default="hotnet")
    ap.add_argument("--tag", default=None, help="train: output folder (default: synth[_arch])")
    ap.add_argument("--per-image", type=int, default=8, help="synth: copies per image and palette")
    ap.add_argument("--source", choices=["hand", "external"], default="hand", help="synth shapes")
    ap.add_argument(
        "--ext-sources", default=None, help="synth --source external: comma list, e.g. raptor,ul"
    )
    ap.add_argument("--limit", type=int, default=None, help="first N images (smoke tests)")
    ap.add_argument("--logit-l2", type=float, default=0.0, help="train, paired: V4 scale hold")
    ap.add_argument("--jpeg-aug", action="store_true", help="train, paired: V4 random JPEG")
    args = ap.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    prov = args.run_dir / "provenance.json"
    if not prov.exists():
        prov.write_text(json.dumps(provenance(), indent=1), encoding="utf-8")
    if args.cmd == "cache":
        print(build_cache(args.run_dir, args.limit))
    elif args.cmd == "pairs":
        ext = None if args.ext_sources is None else args.ext_sources.split(",")
        print(build_pairs(args.run_dir, args.per_image, limit=args.limit, ext_sources=ext))
    elif args.cmd == "synth":
        ext = None if args.ext_sources is None else args.ext_sources.split(",")
        print(
            build_synth(
                args.run_dir, args.per_image, limit=args.limit, source=args.source, ext_sources=ext
            )
        )
    else:
        names = {"image": "synth.npz", "external": "synth_external.npz"}
        if args.synth == "paired":
            sc = Pairs(args.run_dir / "synth_paired.npz")
        else:
            sc = Synth(args.run_dir / names[args.synth]) if args.synth in names else None
        cache = Cache(args.run_dir / "cache.npz")
        print(
            train(
                cache,
                args.fold,
                args.run_dir,
                args.steps,
                synth=args.synth,
                synth_cache=sc,
                arch=args.arch,
                tag=args.tag,
                logit_l2=args.logit_l2,
                jpeg_aug=args.jpeg_aug,
            )
        )


if __name__ == "__main__":
    main()

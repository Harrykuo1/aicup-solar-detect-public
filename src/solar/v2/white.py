"""The colour white add: among the unsent colour IR panels off the black background whose white share
is above `white_min`, the `n` that HotCNN scores highest become hotspots; or, with `logit_min`, every
one it scores at or above that logit.

The constants come from the official training set and the external data, not the test images: white
share above 0.02 (both external sets pick 0.02 on the coarse grid, the training set 0.2; most sets
win) and HotCNN's own probability 0.5 (logit 0, the largest Youden J on the external out-of-fold
scores).

What it picks: a near-white spot on a panel that HotCNN, taught by external real fault labels only
(hot spot, diode, bypass; never an official hot label), calls a local fault. The white share is the
share of the panel at or above the image's 95th percentile of its own palette position. Run on the
outlines as they stand after the IR normal NMS; ties at the cut leave the tied group out.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from solar.hotblob2 import head_whole_ties, intensity_rgb
from solar.masksnap import load_mask

_MODEL = {}


def white_share(rgb: np.ndarray, polygons: list) -> np.ndarray:
    """Share of each panel (eroded 2 px; NaN under 30 px) at or above the image's 95th percentile
    of palette position over the non-black foreground."""
    y = intensity_rgb(rgb)[0].astype(np.float32)
    fg = rgb.max(axis=2) > 12
    t = float(np.percentile(y[fg], 95))
    out = np.full(len(polygons), np.nan, np.float32)
    for j, pts in enumerate(polygons):
        img = Image.new("L", (y.shape[1], y.shape[0]), 0)
        ImageDraw.Draw(img).polygon([(float(a), float(b)) for a, b in pts], fill=1)
        m = binary_erosion(np.asarray(img, bool), iterations=2)
        if m.sum() >= 30:
            out[j] = float((y[m] >= t).mean())
    return out


def _features(task):
    """CNN logit, black share and white share of every polygon of one image."""
    import torch

    from solar.hotcnn import black_share, load_model, score_image

    path, polygons, model = task
    if model not in _MODEL:  # once per worker
        torch.set_num_threads(1)
        _MODEL[model] = load_model(model)
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return (
        score_image(_MODEL[model], rgb, polygons),
        black_share(rgb, polygons),
        white_share(rgb, polygons),
    )


def add_white(
    pred: dict,
    root,
    model,
    n: int | None,
    white_min: float,
    black_max: float,
    reason: str,
    workers: int | None = None,
    logit_min: float | None = None,
) -> dict:
    """Relabel the chosen normal panels of the colour IR images to hotspots, in place. Counts."""
    keys = [
        k for k in sorted(pred) if k.split("/")[1] == "IR" and pred[k] and load_mask(root / k)[1]
    ]
    tasks = [(root / k, [o["points"] for o in pred[k]], str(model)) for k in keys]
    workers = workers or min(6, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as ex:
        feats = list(ex.map(_features, tasks))
    cands, unsent, black_out, not_white = [], 0, 0, 0
    for k, (logit, black, white) in zip(keys, feats, strict=True):
        for i, o in enumerate(pred[k]):
            if o["label"] != "solar_panel" or not np.isfinite(logit[i]):
                continue
            unsent += 1
            if not black[i] <= black_max:
                black_out += 1
            elif not np.nan_to_num(white[i], nan=0.0) > white_min:
                not_white += 1
            else:
                cands.append((float(logit[i]), k, i))
    if logit_min is None:
        chosen = head_whole_ties(cands, n, key=lambda t: -t[0])
    else:  # every candidate at or above the cut: the set does not depend on any order
        chosen = [c for c in cands if c[0] >= logit_min]
    for _, k, i in chosen:
        pred[k][i]["label"], pred[k][i]["reason"] = "hotspot", reason
    return {
        "images": len(keys),
        "unsent_scored": unsent,
        "black_left_out": black_out,
        "not_white": not_white,
        "pool": len(cands),
        "added": len(chosen),
        "added_images": len({k for _, k, _ in chosen}),
        "score_at_cut": round(min(c[0] for c in chosen), 4) if chosen else None,
    }

"""Corner fusion of several panel models (measured on the EO side of the scale
diagnostic, whose normal-panel and crack items are otherwise idle).

A local check (super-group folds v1, fold 2) found the corners of a panel taken as the median over four models
(a YOLO11 baseline as the primary, a background-augmented YOLO11, YOLO26 and RF-DETR) better than the primary alone after the edge fit: all panels F1 EO +0.0020, IR +0.0014. Every model's raw predictions go through the steps the primary went
through (selection at its thresholds, snapping to the image's mask, 4 points with the edge fit);
the primary's objects keep their label, reason and count, only their corners move, to the median
of the primary and every other model's best match (IoU >= `MIN_IOU`).
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from solar.data import DATA, REPO
from solar.evaluate import to_polygon
from solar.masksnap import snap_image
from solar.postprocess import sample_style, select_all

MIN_IOU = 0.7


def fuse(primary: list[dict], others: list[list[dict]], stat: str = "median"):
    """Primary objects with corners averaged with each other model's best match (IoU >= MIN_IOU),
    and how many other models matched each primary object."""
    other_polys = [[(o, to_polygon(o["points"])) for o in objs] for objs in others]
    out, counts = [], []
    for p in primary:
        q0 = np.asarray(p["points"], float)
        g0 = to_polygon(p["points"])
        stack = [q0]
        if g0 is not None and len(q0) == 4:
            for polys in other_polys:
                best, best_iou = None, MIN_IOU
                for o, g in polys:
                    if g is None or len(o["points"]) != 4 or not g.intersects(g0):
                        continue
                    inter = g.intersection(g0).area
                    iou = inter / (g.area + g0.area - inter)
                    if iou >= best_iou:
                        best, best_iou = np.asarray(o["points"], float), iou
                if best is not None:
                    shift = min(
                        range(4), key=lambda s: np.linalg.norm(np.roll(best, -s, axis=0) - q0)
                    )
                    stack.append(np.roll(best, -shift, axis=0))
        counts.append(len(stack) - 1)
        corners = np.median(stack, axis=0) if stat == "median" else np.mean(stack, axis=0)
        out.append({**p, "points": corners.tolist()})
    return out, counts


def _prepare(task):
    """One image of one other model: snapped and written as 4 points with the edge fit."""
    key, objs, reach, min_iou = task
    offset = 0.5 if key.split("/")[1] == "EO" else 0.0  # pixel convention
    snapped, _ = snap_image(
        DATA / "test_set" / key,
        objs,
        reach=reach,
        min_iou=min_iou,
        offset=offset,
        skip_colour=False,
        labels=("solar_panel", "crack", "hotspot"),
    )
    return key, sample_style(snapped, fit_edges=True)


def fuse_modality(
    pred: dict[str, list[dict]],
    cfg: dict,
    primary_thresholds: dict,
    modality: str = "EO",
    reach: float = 6.0,
    min_iou: float = 0.7,
) -> dict:
    """Move the corners of every `modality` object of `pred` (already written as 4 points) to the
    median over the primary and the models of `cfg` ({"models": {name: {"predictions": path to
    <modality>_all.json, "thresholds": path or null for the primary's}}, "stat": "median"}).
    Returns the counts: objects, how many other models matched, the corner moves."""
    anom = "crack" if modality == "EO" else "hotspot"
    keys = sorted(k for k in pred if k.split("/")[1] == modality)
    others = []
    for c in cfg["models"].values():
        raw = json.loads((REPO / c["predictions"]).read_text("utf-8"))
        th = (
            json.loads((REPO / c["thresholds"]).read_text("utf-8"))[modality]
            if c.get("thresholds")
            else primary_thresholds
        )
        sel = select_all(
            {k: raw.get(k, []) for k in keys},
            thresholds={"solar_panel": th["normal_t"], anom: th["anomaly_t"]},
            mode=th["mode"],
        )
        del raw
        with ProcessPoolExecutor() as ex:
            others.append(
                dict(ex.map(_prepare, [(k, sel[k], reach, min_iou) for k in keys], chunksize=8))
            )
    matched, moves = [], []
    for k in keys:
        fused, counts = fuse(pred[k], [o[k] for o in others], cfg.get("stat", "median"))
        for a, b in zip(pred[k], fused, strict=True):
            moves.append(float(np.linalg.norm(np.subtract(b["points"], a["points"]), axis=1).max()))
        matched += counts
        pred[k] = fused
    m = np.array(matched)
    return {
        "modality": modality,
        "objects": len(m),
        "matched_all": round(float((m == len(others)).mean()), 4) if len(m) else None,
        "matched_none": round(float((m == 0).mean()), 4) if len(m) else None,
        "move_median_px": round(float(np.median(moves)), 3) if moves else None,
        "move_p90_px": round(float(np.percentile(moves, 90)), 3) if moves else None,
    }

"""The crack vote: which EO panels are cracks is decided by the plain EO recipe (no background
replacement) trained four times, the baseline run (A6000, official data only) and seeds 0, 1 and 2
(3090); a panel of the primary's selection is a crack when at least `min_votes` of them (2) have a
crack box on it (IoU >= `min_iou`), and normal otherwise. The outlines stay the primary's.

Why: with one machine and one recipe, the seeds alone send 45, 61 and 49 crack images and differ
by 2-16 (as much as the baseline against the 3090 retrain); the 19 images they disagree on are
confident both ways (one seed about 0.58, another no box at all), so a retrain elsewhere flips about
that many, and the baseline is one more draw of the same recipe. Two of the four: 55 images, 52 of
them the baseline's; the three seeds alone at two of three: 50, 47 of them the baseline's. On the
primary's selection every voted crack lands on one of its objects (IoU median 0.99), so the vote
only relabels.
"""

import json

import numpy as np

from solar.data import REPO
from solar.evaluate import pair_areas, to_polygon
from solar.postprocess import select_all


def _iou(a: list, b: list) -> np.ndarray:
    inter = pair_areas(a, b)
    area_a = np.array([g.area if g is not None else 0.0 for g in a])
    area_b = np.array([g.area if g is not None else 0.0 for g in b])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def member_cracks(paths: list, threshold: dict) -> list[dict]:
    """Per member, {EO key: crack polygons} at the EO selection thresholds of the build."""
    out = []
    for p in paths:
        raw = json.loads((REPO / p).read_text("utf-8"))
        sel = select_all(
            {k: v for k, v in raw.items() if k.split("/")[1] == "EO"},
            thresholds={"solar_panel": threshold["normal_t"], "crack": threshold["anomaly_t"]},
            mode=threshold["mode"],
        )
        out.append({k: [o["points"] for o in v if o["label"] == "crack"] for k, v in sel.items()})
    return out


def vote_cracks(
    pred: dict, members: list[dict], reason: str, min_votes: int = 2, min_iou: float = 0.5
) -> dict:
    """Relabel the EO objects of `pred` in place by the members' crack votes. Counts."""
    counts = {"kept": 0, "added": 0, "removed": 0, "images": 0}
    for key, objs in pred.items():
        if key.split("/")[1] != "EO" or not objs:
            continue
        polys = [to_polygon(o["points"]) for o in objs]
        votes = np.zeros(len(objs), int)
        for m in members:
            cracks = [g for g in map(to_polygon, m.get(key, [])) if g is not None]
            if not cracks:
                continue
            iou = _iou(cracks, polys)
            hit = np.zeros(len(objs), bool)
            for row in iou:  # each member box votes once, for the object it overlaps most
                j = int(np.argmax(row))
                if row[j] >= min_iou:
                    hit[j] = True
            votes += hit
        for o, v in zip(objs, votes, strict=True):
            was = o["label"] == "crack"
            if v >= min_votes:
                o["label"], o["reason"] = "crack", reason
                counts["kept" if was else "added"] += 1
            elif was:
                o["label"] = "solar_panel"
                o.pop("reason", None)
                counts["removed"] += 1
        counts["images"] += any(o["label"] == "crack" for o in objs)
    return counts

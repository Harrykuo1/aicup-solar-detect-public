"""Two last clean-ups of a submission, both global rules with no per-image list.

1. `dedupe_exact`: a polygon given twice with the same label is kept once (the first). One base version had one such EO
   normal box (test_333); the second copy can only add to the denominator.
2. `drop_normals_on_anomalies`: the official post-processing (course slides p40, the tutorial's `yolo2dets.py`): a
   normal box whose IoU with an anomaly box of the same image reaches `iou_min` is dropped, so one module carries
   one label. The tutorial measures IoU on axis-aligned boxes; here it is the polygon IoU the kit scores with (on
   both find the same three boxes).
"""

from shapely.geometry import Polygon

ANOMALIES = ("hotspot", "crack")


def _key(o: dict) -> tuple:
    return o["label"], tuple(sorted((float(x), float(y)) for x, y in o["points"]))


def dedupe_exact(pred: dict[str, list[dict]]) -> dict:
    """Drop every later copy of an identical (label, vertex set) in an image; returns the counts."""
    dropped, images = 0, 0
    for k, objs in pred.items():
        seen, keep = set(), []
        for o in objs:
            key = _key(o)
            if key in seen:
                continue
            seen.add(key)
            keep.append(o)
        if len(keep) != len(objs):
            dropped += len(objs) - len(keep)
            images += 1
            pred[k] = keep
    return {"dropped": dropped, "images": images}


def _poly(points) -> Polygon:
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def iou(a, b) -> float:
    pa, pb = _poly(a), _poly(b)
    if pa.is_empty or pb.is_empty or not pa.intersects(pb):
        return 0.0
    inter = pa.intersection(pb).area
    union = pa.union(pb).area
    return float(inter / union) if union > 0 else 0.0


def drop_normals_on_anomalies(pred: dict[str, list[dict]], iou_min: float) -> dict:
    """Drop normal boxes with IoU >= iou_min against an anomaly box of the same image; returns the counts."""
    dropped, images = 0, 0
    for k, objs in pred.items():
        anomalies = [o["points"] for o in objs if o["label"] in ANOMALIES]
        if not anomalies:
            continue
        keep = [
            o
            for o in objs
            if o["label"] in ANOMALIES or max(iou(o["points"], a) for a in anomalies) < iou_min
        ]
        if len(keep) != len(objs):
            dropped += len(objs) - len(keep)
            images += 1
            pred[k] = keep
    return {"dropped": dropped, "images": images}

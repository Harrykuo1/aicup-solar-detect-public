"""EO owner rule: delete a normal panel box that spans two other boxes.

On one EO image's final outlines, a `solar_panel` box p is deleted when two other boxes q1, q2
(any label) exist with, for each q: area(p) >= ratio x area(q) and area(p n q) >= inside x
area(q); IoU(q1, q2) < iou; and area(p n (q1 u q2)) >= cover x area(p). What it picks on the
image: one box drawn over two neighbouring panels that are also boxed on their own. All decisions
are taken on the image's set as it comes in, at once; anomalies are never deleted.
"""

import numpy as np
import shapely

from solar.evaluate import pair_areas, to_polygon

DEFAULT = {"ratio": 1.35, "inside": 0.45, "iou": 0.2, "cover": 0.75}


def owner_drop(polys: list, candidate: list[bool], c: dict) -> set[int]:
    """Indices of the boxes the rule deletes; `candidate[i]` says box i may be deleted."""
    n = len(polys)
    if n < 3:
        return set()
    area = np.array([p.area for p in polys])
    inter = pair_areas(polys, polys)
    out = set()
    for j in range(n):
        if not candidate[j]:
            continue
        qs = np.flatnonzero((area * c["ratio"] <= area[j]) & (inter[j] >= c["inside"] * area))
        qs = qs[qs != j]
        done = False
        for a in range(len(qs)):
            for b in range(a + 1, len(qs)):
                k, m = qs[a], qs[b]
                if inter[k, m] / (area[k] + area[m] - inter[k, m]) >= c["iou"]:
                    continue
                cover = shapely.intersection(polys[j], shapely.union(polys[k], polys[m])).area
                if cover >= c["cover"] * area[j]:
                    out.add(j)
                    done = True
                    break
            if done:
                break
    return out


def drop_owner(pred: dict, c: dict) -> dict:
    """Delete, on every EO image of `pred` (in place), the normal boxes the rule picks."""
    stats = {"images": 0, "dropped": 0}
    for k in sorted(pred):
        if k.split("/")[1] != "EO" or len(pred[k]) < 3:
            continue
        objs = pred[k]
        polys = [to_polygon(o["points"]) for o in objs]
        ok = [i for i, p in enumerate(polys) if p is not None]
        geo = [polys[i] for i in ok]
        cand = [objs[i]["label"] == "solar_panel" for i in ok]
        drop = {ok[j] for j in owner_drop(geo, cand, c)}
        if drop:
            pred[k] = [o for i, o in enumerate(objs) if i not in drop]
            stats["images"] += 1
            stats["dropped"] += len(drop)
    return stats

"""Turn raw model predictions into submission objects.

Raw predictions (`solar.yolo_baseline`) keep a confidence and a mask contour per object.
Post-processing decides, without retraining:
- which objects to send: one confidence threshold per label;
- one label per panel: when an anomaly and a normal prediction overlap (IoU > `overlap_iou`),
  the anomaly that passed its own threshold wins, since each panel is exactly one class;
- the polygon: ``contour`` (simplified mask outline), ``minrect`` (minimum rotated
  rectangle), or ``quad`` (convex hull reduced to 4 vertices by dropping, one at a time, the
  vertex whose removal loses the least area).
`transfer_labels` keeps one model's panels but takes the anomaly labels from another set of
predictions (for example a new panel model with the anomaly choice of an earlier version).
"""

import itertools
from collections.abc import Collection

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon

from solar.data import ANOMALY
from solar.evaluate import pair_areas, to_polygon

MODES = ("contour", "minrect", "quad")


def _ring(geom) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in list(geom.exterior.coords)[:-1]]


def reduce_to_quad(points) -> list[list[float]] | None:
    hull = MultiPoint([tuple(p) for p in points]).convex_hull
    if hull.geom_type != "Polygon":
        return None
    pts = np.asarray(_ring(hull))
    while len(pts) > 4:
        prev, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
        a, b = pts - prev, nxt - prev
        loss = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])  # triangle area removed
        pts = np.delete(pts, int(np.argmin(loss)), axis=0)
    return pts.tolist()


def shape(points, mode: str, tolerance: float = 1.0) -> list[list[float]] | None:
    geom = to_polygon(points)
    if geom is None:
        return None
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    if mode == "contour":
        s = geom.simplify(tolerance, preserve_topology=True)
        out = _ring(s if s.geom_type == "Polygon" and not s.is_empty else geom)
        return out if 3 <= len(out) <= 100 else _ring(geom.minimum_rotated_rectangle)
    if mode == "minrect":
        return _ring(geom.minimum_rotated_rectangle)
    if mode == "quad":
        return reduce_to_quad(_ring(geom))
    raise ValueError(f"unknown mode {mode!r}")


def select(
    objs: list[dict],
    thresholds: dict[str, float],
    mode: str = "quad",
    overlap_iou: float = 0.5,
    reasons: dict[str, str] | None = None,
) -> list[dict]:
    """Submission objects for one image from its raw predictions."""
    kept = [o for o in objs if o["conf"] >= thresholds.get(o["label"], 1.1)]
    polys = [shape(o["points"], mode) for o in kept]
    kept = [(o, p) for o, p in zip(kept, polys, strict=True) if p is not None]
    anomalies = [k for k in kept if k[0]["label"] in ANOMALY]
    normals = [k for k in kept if k[0]["label"] not in ANOMALY]
    if anomalies and normals:
        a_geo = [Polygon(p) for _, p in anomalies]
        n_geo = [Polygon(p) for _, p in normals]
        inter = pair_areas(a_geo, n_geo)
        a_area = shapely.area(np.array(a_geo, dtype=object))
        n_area = shapely.area(np.array(n_geo, dtype=object))
        iou = inter / (a_area[:, None] + n_area[None, :] - inter)
        drop = set(np.nonzero((iou > overlap_iou).any(axis=0))[0].tolist())
        normals = [k for i, k in enumerate(normals) if i not in drop]
    out = []
    for o, p in anomalies + normals:
        obj = {"label": o["label"], "points": p}
        if o["label"] in ANOMALY:
            obj["reason"] = (reasons or {}).get(o["label"], "")
        out.append(obj)
    return out


def select_all(raw: dict[str, list[dict]], **kwargs) -> dict[str, list[dict]]:
    return {k: select(v, **kwargs) for k, v in raw.items()}


def add_labels_from(
    pred: dict[str, list[dict]],
    source: dict[str, list[dict]],
    reasons: dict[str, str],
    min_conf: float,
    min_iou: float = 0.5,
    labels: tuple[str, ...] = ("crack",),
) -> dict[str, int]:
    """Unlike `transfer_labels`, adds on top: each `source` object with a label in `labels` and
    `conf` >= `min_conf` labels the normal `pred` panel of the same image it overlaps most (IoU >=
    `min_iou`, each used once, largest overlaps first); panels already anomalous stay as they are.
    For a second model's cracks (the background-augmented model sees cracks in test EO
    images where the baseline has none). Returns counts of added, already anomalous and unmatched."""
    counts = {"added": 0, "already": 0, "unmatched": 0}
    for key, objs in pred.items():
        src = [
            o for o in source.get(key, []) if o["label"] in labels and o.get("conf", 0) >= min_conf
        ]
        if not src:
            continue
        if not objs:
            counts["unmatched"] += len(src)
            continue
        a = [to_polygon(o["points"]) for o in src]
        b = [to_polygon(o["points"]) for o in objs]
        inter = pair_areas(a, b)
        area_a = np.array([g.area if g is not None else 0.0 for g in a])
        area_b = np.array([g.area if g is not None else 0.0 for g in b])
        union = area_a[:, None] + area_b[None, :] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        used_a, used_b = set(), set()
        for i, j in sorted(np.ndindex(iou.shape), key=lambda ij: -iou[ij]):
            if iou[i, j] < min_iou:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            if objs[j]["label"] != "solar_panel":
                counts["already"] += 1
                continue
            objs[j]["label"] = src[i]["label"]
            objs[j]["reason"] = reasons.get(src[i]["label"], "")
            counts["added"] += 1
        counts["unmatched"] += len(src) - len(used_a)
    return counts


def transfer_labels(
    pred: dict[str, list[dict]],
    source: dict[str, list[dict]],
    reasons: dict[str, str],
    min_iou: float = 0.5,
    labels: tuple[str, ...] = ANOMALY,
) -> dict[str, int]:
    """Relabel `pred` in place: every object becomes normal, then each object of `source`
    whose label is in `labels` labels the `pred` object of the same image it overlaps most
    (IoU >= `min_iou`, each object used once, largest overlaps first). Returns counts of
    transferred and unmatched."""
    counts = {"transferred": 0, "unmatched": 0}
    for key, objs in pred.items():
        for o in objs:
            o["label"] = "solar_panel"
            o.pop("reason", None)
        src = [o for o in source.get(key, []) if o["label"] in labels]
        if not src:
            continue
        if not objs:
            counts["unmatched"] += len(src)
            continue
        a = [to_polygon(o["points"]) for o in src]
        b = [to_polygon(o["points"]) for o in objs]
        inter = pair_areas(a, b)
        area_a = np.array([g.area if g is not None else 0.0 for g in a])
        area_b = np.array([g.area if g is not None else 0.0 for g in b])
        union = area_a[:, None] + area_b[None, :] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        used_a, used_b = set(), set()
        for i, j in sorted(np.ndindex(iou.shape), key=lambda ij: -iou[ij]):
            if iou[i, j] < min_iou:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            objs[j]["label"] = src[i]["label"]
            objs[j]["reason"] = reasons.get(src[i]["label"], "")
        counts["transferred"] += len(used_a)
        counts["unmatched"] += len(src) - len(used_a)
    return counts


def keep_labels(
    pred: dict[str, list[dict]], reasons: dict[str, str], labels: tuple[str, ...]
) -> dict[str, int]:
    """Relabel `pred` in place: every object becomes normal except the ones the model itself
    labelled with one of `labels`, which keep that label with its reason. The same result as
    `transfer_labels` from a version whose objects of `labels` are these very objects (cracks taken from the same model), without needing that version's file."""
    counts = {"kept": 0}
    for objs in pred.values():
        for o in objs:
            label = o["label"]
            o["label"] = "solar_panel"
            o.pop("reason", None)
            if label in labels:
                o["label"] = label
                o["reason"] = reasons.get(label, "")
                counts["kept"] += 1
    return counts


def clockwise_from_top_left(quad) -> list[list[float]]:
    """The 4 vertices ordered top-left, top-right, bottom-right, bottom-left (as the official
    sample writes them; clockwise on screen, where y points down)."""
    q = np.asarray(quad, dtype=float)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    return [[float(x), float(y)] for x, y in q]


def fit_quad_edges(
    outline, quad, band: float = 2.0, cap: float = 3.0, step: float = 0.5
) -> list[list[float]]:
    """`quad` (4 corners in order) with each corner moved to the meeting point of lines fitted
    (total least squares) to the `outline` points along the middle 80% of the two neighbouring
    sides, within `band` pixels of the side (the reduction from the hull cuts corners).
    The quad is returned unchanged when a side has too few points to fit, two lines are nearly
    parallel, or a corner would move more than `cap` pixels."""
    q = np.asarray(quad, float)
    ring = to_polygon(outline)
    if len(q) != 4 or ring is None or ring.geom_type != "Polygon":
        return quad
    pts = np.asarray(shapely.segmentize(ring.exterior, step).coords)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            return quad
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        t, s = (pts - a) @ u, (pts - a) @ n
        sel = (t > 0.1 * length) & (t < 0.9 * length) & (np.abs(s) < band)
        if sel.sum() < 5:
            lines.append((a, u))
            continue
        p = pts[sel]
        c = p.mean(axis=0)
        lines.append((c, np.linalg.svd(p - c)[2][0]))
    corners = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        m = np.array([d1, -d2]).T
        if abs(np.linalg.det(m)) < 1e-6:
            return quad
        corners.append(p1 + np.linalg.solve(m, p2 - p1)[0] * d1)
    corners = np.array(corners)
    if float(np.linalg.norm(corners - q, axis=1).max()) > cap:
        return quad
    return corners.tolist()


def sample_style(
    objs: list[dict], fit_edges: bool = False, fit_labels: Collection[str] | None = None
) -> list[dict]:
    """Objects of one image written like the official sample: every polygon as 4 points
    from the top-left corner, clockwise; normal panels first, anomalies after them. With
    `fit_edges`, the corners of a polygon reduced from an outline are refined by
    `fit_quad_edges`; `fit_labels` limits that to these labels (a test on one class)."""
    out = []
    for o in objs:
        q = reduce_to_quad(o["points"]) if len(o["points"]) != 4 else o["points"]
        fit = fit_edges and (fit_labels is None or o["label"] in fit_labels)
        if q is None:
            g = to_polygon(o["points"])
            if g is None:
                continue
            q = _ring(g.minimum_rotated_rectangle)
        elif fit and len(o["points"]) > 4 and len(q) == 4:
            q = fit_quad_edges(o["points"], clockwise_from_top_left(q))
        out.append({**o, "points": clockwise_from_top_left(q)})
    return [o for o in out if o["label"] == "solar_panel"] + [
        o for o in out if o["label"] != "solar_panel"
    ]


def drop_crack_images(pred: dict[str, list[dict]], frac: float, seed: int) -> list[str]:
    """Diagnostic only: the crack objects of a seeded random share `frac` of the EO
    images that carry one are removed, so the text item of that upload says whether an image whose
    answer holds a crack, sent without any crack, zeroes the text as it does in IR. The
    draw only picks images for a measurement; it never enters a model. Never in a
    final version. Returns the keys changed."""
    keys = sorted(
        k
        for k, objs in pred.items()
        if k.split("/")[1] == "EO" and any(o["label"] == "crack" for o in objs)
    )
    n = round(frac * len(keys))
    pick = sorted(keys[i] for i in np.random.default_rng(seed).choice(len(keys), n, replace=False))
    for k in pick:
        pred[k] = [o for o in pred[k] if o["label"] != "crack"]
    return pick


def dedupe_same_class(objs: list[dict], min_iou: float = 0.5) -> list[dict]:
    """Drop the smaller of two anomalies of the same label that overlap with IoU > `min_iou`
    (one panel boxed twice). Normal panels are left alone."""
    polys = [to_polygon(o["points"]) for o in objs]
    drop = set()
    for i, j in itertools.combinations(range(len(objs)), 2):
        a, b = objs[i], objs[j]
        if a["label"] == "solar_panel" or a["label"] != b["label"] or i in drop or j in drop:
            continue
        pa, pb = polys[i], polys[j]
        if pa is None or pb is None:
            continue
        inter = pa.intersection(pb).area
        if inter / (pa.area + pb.area - inter) > min_iou:
            drop.add(i if pa.area < pb.area else j)
    return [o for k, o in enumerate(objs) if k not in drop]


def distinct_reasons(
    objs: list[dict], ranked: dict[str, list[str]], parent: list[dict] | None = None
) -> list[dict]:
    """Give every anomaly of an image its own sentence of `ranked[label]`.

    Without `parent`, the k-th anomaly of a label gets the k-th sentence. With `parent` (the same
    image in an earlier version), an anomaly with the same label and the same polygon keeps that
    version's sentence when it is in `ranked[label]`; the others take the best sentences not used
    yet in the image (adding or removing anomalies leaves the others' text unchanged).
    """
    keep = {}
    for o in parent or []:
        if o["label"] != "solar_panel" and o.get("reason") in ranked.get(o["label"], []):
            keep[(o["label"], _points_key(o["points"]))] = o["reason"]
    used: dict[str, set] = {}
    out = [dict(o) for o in objs]
    for o in out:
        r = (
            keep.get((o["label"], _points_key(o["points"])))
            if o["label"] != "solar_panel"
            else None
        )
        if r is not None and r not in used.setdefault(o["label"], set()):
            o["reason"] = r
            used[o["label"]].add(r)
        elif o["label"] != "solar_panel":
            o.pop("reason", None)
    for o in out:
        if o["label"] == "solar_panel" or "reason" in o:
            continue
        free = [x for x in ranked[o["label"]] if x not in used.setdefault(o["label"], set())]
        if not free:
            n = sum(x["label"] == o["label"] for x in out)
            raise ValueError(
                f"{n} {o['label']} in one image, only {len(ranked[o['label']])} sentences"
            )
        o["reason"] = free[0]
        used[o["label"]].add(free[0])
    return out


def same_reason(objs: list[dict], ranked: dict[str, list[str]]) -> list[dict]:
    """Every anomaly gets the first (best) sentence of its label, repeats allowed (the test of
    whether a sentence repeated within an image zeroes the text)."""
    return [
        o if o["label"] == "solar_panel" else {**o, "reason": ranked[o["label"]][0]} for o in objs
    ]


def _points_key(points) -> tuple:
    return tuple((round(float(x), 3), round(float(y), 3)) for x, y in points)


def drop_low_conf_normals(
    pred: dict[str, list[dict]],
    raw: dict[str, list[dict]],
    t: float,
    modality: str = "IR",
    min_iou: float = 0.5,
) -> dict[str, int]:
    """The IR normal-panel threshold (0.8 beat 0.5 out of fold), applied at the very end
    (both responders): a normal panel of `modality` goes when no raw `solar_panel` detection
    that overlaps it by `min_iou` or more has confidence `t` or more. Every hot score was computed
    with these panels in the image and no hotspot is touched, unlike raising the threshold at the
    selection; a panel no raw detection overlaps
    stays. Counts."""
    dropped, images = 0, 0
    for key, objs in pred.items():
        if f"/{modality}/" not in key or not objs:
            continue
        dets = [d for d in raw.get(key, []) if d["label"] == "solar_panel"]
        normals = [i for i, o in enumerate(objs) if o["label"] == "solar_panel"]
        if not dets or not normals:
            continue
        a = [to_polygon(objs[i]["points"]) for i in normals]
        b = [to_polygon(d["points"]) for d in dets]
        inter = pair_areas(a, b)
        area_a = np.array([g.area if g is not None else 0.0 for g in a])
        area_b = np.array([g.area if g is not None else 0.0 for g in b])
        union = area_a[:, None] + area_b[None, :] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        conf = np.array([d["conf"] for d in dets])
        drop = set()
        for n, i in enumerate(normals):
            over = iou[n] >= min_iou
            if over.any() and conf[over].max() < t:
                drop.add(i)
        if drop:
            pred[key] = [o for i, o in enumerate(objs) if i not in drop]
            dropped += len(drop)
            images += 1
    return {"dropped": dropped, "images": images}


def _det_conf(objs: list[dict], dets: list[dict], min_iou: float) -> np.ndarray:
    """Per object, the highest confidence of the raw detections overlapping it by `min_iou` or
    more (0 when none)."""
    if not objs or not dets:
        return np.zeros(len(objs))
    a = [to_polygon(o["points"]) for o in objs]
    b = [to_polygon(d["points"]) for d in dets]
    inter = pair_areas(a, b)
    area_a = np.array([g.area if g is not None else 0.0 for g in a])
    area_b = np.array([g.area if g is not None else 0.0 for g in b])
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    conf = np.array([d["conf"] for d in dets])
    return np.where(iou >= min_iou, conf[None, :], 0.0).max(axis=1)


def nms_normals(
    pred: dict[str, list[dict]],
    raw: dict[str, list[dict]],
    iou_t: float = 0.3,
    modality: str = "IR",
    min_iou: float = 0.5,
    prefer: str = "size",
) -> dict[str, int]:
    """In the grey far shots of the test, 6% of the IR panels overlap another box of the
    same image by IoU > 0.3 (duplicates, and boxes over two panels; colour 0.02%). Among normal
    panels of `modality` that overlap by more than `iou_t`, a greedy pass keeps first the box
    whose area is closest to the image's median panel (`prefer` "size": a box over two panels is
    about twice as large), then the one whose raw detection is more confident (`prefer` "conf":
    confidence first). Hotspots stay and are not compared. Counts."""
    dropped, images = 0, 0
    for key, objs in pred.items():
        if f"/{modality}/" not in key or len(objs) < 2:
            continue
        normals = [i for i, o in enumerate(objs) if o["label"] == "solar_panel"]
        if len(normals) < 2:
            continue
        polys = [to_polygon(objs[i]["points"]) for i in normals]
        inter = pair_areas(polys, polys)
        area = np.array([g.area if g is not None else 0.0 for g in polys])
        union = area[:, None] + area[None, :] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        np.fill_diagonal(iou, 0.0)
        if not (iou > iou_t).any():
            continue
        dets = [d for d in raw.get(key, []) if d["label"] == "solar_panel"]
        conf = _det_conf([objs[i] for i in normals], dets, min_iou)
        med = float(np.median(area[area > 0])) if (area > 0).any() else 1.0
        off = np.abs(np.log(np.maximum(area, 1e-6) / med))
        if prefer == "size":
            order = sorted(range(len(normals)), key=lambda n: (round(off[n], 1), -conf[n]))
        else:
            order = sorted(range(len(normals)), key=lambda n: (-conf[n], off[n]))
        kept, gone = [], set()
        for n in order:
            if all(iou[n, m] <= iou_t for m in kept):
                kept.append(n)
            else:
                gone.add(normals[n])
        if gone:
            pred[key] = [o for i, o in enumerate(objs) if i not in gone]
            dropped += len(gone)
            images += 1
    return {"dropped": dropped, "images": images}


def _slabs(points: list, k: int) -> list[list[list[float]]]:
    """`k` pieces of one outline cut across its long side: a quadrilateral splits exactly along
    its two long edges (four-point pieces, the corner order kept); any other outline is cut by
    slabs of its minimum rotated rectangle."""
    if len(points) == 4:
        q = np.asarray(points, float)
        if np.hypot(*(q[1] - q[0])) >= np.hypot(*(q[2] - q[1])):
            a = [q[0] + (q[1] - q[0]) * j / k for j in range(k + 1)]  # top edge
            b = [q[3] + (q[2] - q[3]) * j / k for j in range(k + 1)]  # bottom edge
            parts = [[a[j], a[j + 1], b[j + 1], b[j]] for j in range(k)]
        else:
            a = [q[1] + (q[2] - q[1]) * j / k for j in range(k + 1)]  # right edge
            b = [q[0] + (q[3] - q[0]) * j / k for j in range(k + 1)]  # left edge
            parts = [[b[j], a[j], a[j + 1], b[j + 1]] for j in range(k)]
        return [[[round(float(x), 2), round(float(y), 2)] for x, y in s] for s in parts]
    p = to_polygon(points)
    r = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = r[1] - r[0], r[3] - r[0]
    along, across = (e1, e2) if np.hypot(*e1) >= np.hypot(*e2) else (e2, e1)
    out = []
    for j in range(k):
        q0 = r[0] + along * j / k
        part = shapely.intersection(
            p, Polygon([q0, q0 + along / k, q0 + along / k + across, q0 + across])
        )
        if part.geom_type == "Polygon" and part.area > 0:
            out.append(
                [[round(float(x), 2), round(float(y), 2)] for x, y in part.exterior.coords[:-1]]
            )
    return out


def split_large_normals(
    objs: list[dict], big: float = 1.6, sole: float = 0.3
) -> tuple[list[dict], int]:
    """A normal box larger than `big` times the image's median box and less than
    `sole` covered by the image's other (not large) boxes is taken to cover several panels, and is
    cut into round(area / median) pieces across its long side. In the test's far-scene EO images
    7.4% of the boxes are that large and none is covered; the training ground truth has none.
    Returns the new objects and how many boxes were cut."""
    polys = [to_polygon(o["points"]) for o in objs]
    area = np.array([g.area if g is not None else 0.0 for g in polys])
    if not (area > 0).any():
        return objs, 0
    med = float(np.median(area[area > 0]))
    large = area > big * med
    out, n = [], 0
    for i, (o, g) in enumerate(zip(objs, polys, strict=True)):
        if o["label"] != "solar_panel" or g is None or not large[i]:
            out.append(o)
            continue
        others = [polys[j] for j in range(len(objs))
                  if j != i and polys[j] is not None and not large[j] and polys[j].intersects(g)]  # fmt: skip
        cov = shapely.intersection(g, shapely.union_all(others)).area / g.area if others else 0.0
        if cov >= sole:
            out.append(o)
            continue
        pieces = _slabs(o["points"], max(2, round(area[i] / med)))
        out += [{**{k: v for k, v in o.items() if k != "points"}, "points": s} for s in pieces]
        n += 1
    return out, n

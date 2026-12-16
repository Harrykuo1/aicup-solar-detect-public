"""Local evaluator: final = 0.7 * localization F1 (TIoU-based) + 0.3 * root-cause text F1.

`KIT` follows the official evaluation kit (author-kit_1012 README sections 3.1 and 5-7). `PLATFORM` is an earlier variant
(F1 per class averaged over solar_panel, crack and hotspot; soft TIoU credit). The other options of
`EvalConfig` stay for older analyses; its defaults stay as first
written so that those rerun unchanged.

Scoring runs in two steps so that subsets (strata, bootstrap resamples) only need sums:
`accumulate` matches every image once and keeps per-image, per-class counts and credit sums;
`summarize` turns any list of those into scores.

Localization, per class and image: predictions are matched one-to-one to ground truth of
the same class when IoU clears `match_iou` (``>=``, or ``>`` with `match_strict`). A matched
pair adds a recall credit and a precision credit; recall = sum of recall credits /
ground-truth count, precision = sum of precision credits / prediction count. Every submitted
object counts as a prediction, including invalid polygons.

Credit options:
- ``binary``: 1 for both sides (plain F1 at an IoU threshold).
- ``iou``: IoU for both sides.
- ``tiou_simple``: IoU times the covered share of the ground truth (recall side) and IoU
  times the share of the prediction inside the ground truth (precision side).
- ``tiou_paper``: our reading of Liu et al. 2019 (CVPR, arXiv:1904.00813): the recall side
  as above; the precision side is IoU times (1 - area of other ground-truth objects of any
  class inside the prediction / prediction area). Overlaps are summed per object, which
  assumes ground-truth polygons do not overlap each other.
- ``tiou_code``: the authors' public reference script, re-implemented from its logic (it has
  no licence file): recall IoU * f(uncovered GT / GT area), precision IoU * f(Ot / prediction
  area) with Ot = |D n U| - |D n G n U|, U = union of the other same-class ground truths that
  touch D, and f(x) = 1 if x <= 0.01 else 1 - x. With ``matching="index"`` and
  ``match_strict=True`` (`REFERENCE`) it behaves like the script; perfect answers score 1.

- ``kit``: no IoU threshold. Each ground truth g takes the prediction p of largest
  intersection area (ties: the earlier prediction), r(g) = IoU(g, p) * intersection / area(g);
  each prediction p takes the ground truth g of largest intersection area (ties: the earlier
  one), s(p) = IoU(p, g) * (1 - o), o = area of p inside the other same-class ground truths
  (their union) and outside g, over area(p); of the predictions that took the same ground
  truth only the best s(p) is kept (ties: the earlier one). Ground truths and predictions with
  zero area count in the denominators. Text pairs come from a separate greedy one-to-one
  matching at IoU >= 0.5 (`matching` and `match_iou` as set in `KIT`).

Matching options: ``hungarian`` (largest IoU sum), ``hungarian_count`` (most pairs, then
largest IoU sum), ``greedy`` (pairs by descending IoU), ``index`` (reference script: each
ground truth in file order takes the first unmatched prediction in submission order).
`truncate` cuts every coordinate to an integer first, as the ICDAR 2015 script does.

Aggregates: ``pooled`` (all classes together), ``macro`` (F1 per class, mean over classes
present), ``macro_modality`` (F1 per modality and class, mean over the cells present),
``image_mean`` (pooled F1 per image, mean over images with any object).

Polygon repair: ``make_valid`` keeps every polygonal part of an invalid outline; ``buffer0``
(the kit, 3.1) uses shapely's ``buffer(0)``, which can keep only part of it (a figure eight
keeps one loop).

Text: each matched anomaly pair (crack, hotspot) is scored by a text scorer
(`solar.text_metric`); a missing or blank reason scores 0; with several references the
scores are combined by `ref_agg` (max or mean); scores are clipped to [0, 1].
``matched_mean`` averages over matched pairs (0 when none match); ``f1`` divides the summed
scores by the anomaly prediction count (precision) and the anomaly ground-truth count
(recall). ``kit`` (7.2-7.5): no clipping (rescaled BERTScore can be negative; a non-finite
score is 0); every anomaly ground truth has a root-cause category (`category`, by default its
label); per category the mean score of its matched ground truths m_k; raw = harmonic mean of
m_k over the categories present in the ground truth of the image set, 0 when any category has
no matched ground truth or m_k <= 0; text = clip((raw - 0.30) / 0.40, 0, 1). The official
categories and references are not published, so local kit text is only a proxy (kit 10.3):
references are each ground truth's own reason unless `references` maps categories to
sentences.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon, box

from solar.data import ANOMALY, CLASSES

TextScorer = Callable[[Sequence[str], Sequence[str]], list[float]]

CREDITS = ("binary", "iou", "tiou_simple", "tiou_paper", "tiou_code", "kit")
MATCHINGS = ("hungarian", "hungarian_count", "greedy", "index")
AGGREGATES = ("pooled", "macro", "macro_modality", "image_mean")
TEXT_MODES = ("matched_mean", "f1", "kit")
REF_AGGS = ("max", "mean")
REPAIRS = ("make_valid", "buffer0")
KIT_RAW_ZERO, KIT_RAW_ONE = 0.30, 0.70


@dataclass(frozen=True)
class EvalConfig:
    match_iou: float = 0.5
    match_strict: bool = False
    credit: str = "tiou_paper"
    matching: str = "hungarian"
    truncate: bool = False
    aggregate: str = "pooled"
    text: str = "matched_mean"
    ref_agg: str = "max"
    loc_weight: float = 0.7
    text_weight: float = 0.3
    repair: str = "make_valid"

    def __post_init__(self):
        for value, allowed in (
            (self.credit, CREDITS),
            (self.matching, MATCHINGS),
            (self.aggregate, AGGREGATES),
            (self.text, TEXT_MODES),
            (self.ref_agg, REF_AGGS),
            (self.repair, REPAIRS),
        ):
            if value not in allowed:
                raise ValueError(f"{value!r} is not one of {allowed}")


# The earlier variant: per-class F1 averaged over the three classes, soft credit.
PLATFORM = EvalConfig(credit="tiou_paper", aggregate="macro")
# The same with the TIoU authors' reference behaviour.
REFERENCE = EvalConfig(credit="tiou_code", matching="index", match_strict=True, aggregate="macro")
# The evaluation kit (author-kit_1012, sections 5-7).
KIT = EvalConfig(credit="kit", matching="greedy", aggregate="macro", text="kit", repair="buffer0")


def _polygon_parts(geom) -> list[Polygon]:
    """All polygons inside a geometry, however deeply nested (a repaired self-touching outline
    can come back as a GeometryCollection holding a MultiPolygon and lines)."""
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _polygon_parts(g)]


def to_polygon(points, truncate: bool = False, repair: str = "make_valid") -> Polygon | None:
    """Polygon of a point list; two points mean an axis-aligned rectangle (official rule)."""
    pts = [(float(x), float(y)) for x, y in points]
    if truncate:
        pts = [(float(math.trunc(x)), float(math.trunc(y))) for x, y in pts]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        geom = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    elif len(pts) >= 3:
        geom = Polygon(pts)
        if not geom.is_valid:
            fixed = geom.buffer(0) if repair == "buffer0" else shapely.make_valid(geom)
            parts = _polygon_parts(fixed)
            geom = shapely.union_all(parts) if parts else None
    else:
        return None
    if geom is None or geom.is_empty or geom.area <= 0:
        return None
    return geom


def pair_areas(a: list, b: list) -> np.ndarray:
    """Intersection areas between every geometry of `a` and of `b`."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    ga, gb = np.array(a, dtype=object), np.array(b, dtype=object)
    ba, bb = shapely.bounds(ga), shapely.bounds(gb)
    hit = (
        (ba[:, None, 0] < bb[None, :, 2])
        & (bb[None, :, 0] < ba[:, None, 2])
        & (ba[:, None, 1] < bb[None, :, 3])
        & (bb[None, :, 1] < ba[:, None, 3])
    )
    out = np.zeros(hit.shape)
    i, j = np.nonzero(hit)
    if len(i):
        out[i, j] = shapely.area(shapely.intersection(ga[i], gb[j]))
    return out


def _match(iou: np.ndarray, cfg: EvalConfig) -> list[tuple[int, int]]:
    if iou.size == 0:
        return []
    ok = iou > cfg.match_iou if cfg.match_strict else iou >= cfg.match_iou
    if cfg.matching in ("hungarian", "hungarian_count"):
        # a bonus larger than any IoU sum makes the number of pairs dominate
        bonus = iou.shape[0] + 1.0 if cfg.matching == "hungarian_count" else 0.0
        rows, cols = linear_sum_assignment(np.where(ok, -(iou + bonus), 0.0))
        return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if ok[r, c]]
    used_c, out = set(), []
    if cfg.matching == "index":
        for r in range(iou.shape[0]):
            for c in np.nonzero(ok[r])[0]:
                if int(c) not in used_c:
                    used_c.add(int(c))
                    out.append((r, int(c)))
                    break
        return out
    used_r = set()
    pairs = sorted(zip(*np.nonzero(ok), strict=True), key=lambda rc: (-iou[rc], rc))
    for r, c in pairs:
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            out.append((int(r), int(c)))
    return out


def _tol(x: float) -> float:
    return 1.0 if x <= 0.01 else 1.0 - x


def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _references(reason) -> list[str]:
    if reason is None:
        return []
    return [reason] if isinstance(reason, str) else [r for r in reason if isinstance(r, str)]


def modality_of(key: str) -> str:
    """EO or IR from a key like test/EO/image/test_001.jpg ('' for other keys)."""
    parts = key.split("/")
    return parts[1] if len(parts) > 1 else ""


@dataclass
class ImageAcc:
    """Per-image matching result: per class [n_gt, n_pred, sum_r, sum_p, matched]."""

    key: str
    modality: str
    cls: dict[str, list[float]]
    text_pairs: list[tuple] = field(default_factory=list)
    text_scores: list[float] | None = None
    matches: list[tuple] = field(default_factory=list)
    text_cats: list[str] = field(default_factory=list)  # category of each text pair's ground truth
    gt_cats: list[str] = field(default_factory=list)  # category of every anomaly ground truth


Category = Callable[[dict], str]


def _kit_class(g_geo: list, p_geo: list) -> tuple[np.ndarray, np.ndarray]:
    """r(g) of every ground truth and s(p) of every prediction of one class in one image, as the
    kit's section 5 (both lists valid polygons, in file order)."""
    inter = pair_areas(g_geo, p_geo)
    g_area = np.array([g.area for g in g_geo])
    p_area = np.array([q.area for q in p_geo])
    iou = inter / (g_area[:, None] + p_area[None, :] - inter)
    r = np.zeros(len(g_geo))
    for k in range(len(g_geo)):
        c = int(np.argmax(inter[k]))  # the first of equal areas: the earlier prediction
        if inter[k, c] > 0:
            r[k] = iou[k, c] * inter[k, c] / g_area[k]
    best = np.argmax(inter, axis=0)  # the first of equal areas: the earlier ground truth
    s = np.zeros(len(p_geo))
    for c in range(len(p_geo)):
        g = int(best[c])
        if inter[g, c] <= 0:
            continue
        others = [g_geo[k] for k in range(len(g_geo)) if k != g and inter[k, c] > 0]
        o = 0.0
        if others:
            inside = shapely.intersection(p_geo[c], shapely.union_all(others))
            o = max(0.0, inside.area - shapely.intersection(inside, g_geo[g]).area)
        s[c] = iou[g, c] * (1 - o / p_area[c])
    took = inter[best, np.arange(len(p_geo))] > 0
    for g in np.unique(best[took]):
        same = np.flatnonzero(took & (best == g))
        keep = same[int(np.argmax(s[same]))]  # the first of equal scores: the earlier prediction
        s[same[same != keep]] = 0.0
    return r, s


def _label(o: dict) -> str:
    return o["label"]


def score_image(
    key: str,
    gt_objs: list[dict],
    pred_objs: list[dict],
    cfg: EvalConfig,
    category: Category | None = None,
) -> ImageAcc:
    acc = ImageAcc(key, modality_of(key), {c: [0, 0, 0.0, 0.0, 0] for c in CLASSES})
    g_polys = [to_polygon(o["points"], cfg.truncate, cfg.repair) for o in gt_objs]
    p_polys = [to_polygon(o["points"], cfg.truncate, cfg.repair) for o in pred_objs]
    g_valid = [i for i, g in enumerate(g_polys) if g is not None]
    if cfg.credit == "kit":
        return _score_image_kit(acc, gt_objs, pred_objs, g_polys, p_polys, cfg, category or _label)
    for cls in CLASSES:
        gi = [i for i in g_valid if gt_objs[i]["label"] == cls]
        pi = [i for i, o in enumerate(pred_objs) if o["label"] == cls]
        a = acc.cls[cls]
        a[0] += len(gi)
        a[1] += len(pi)
        pi_ok = [i for i in pi if p_polys[i] is not None]
        if not gi or not pi_ok:
            continue
        g_geo, p_geo = [g_polys[i] for i in gi], [p_polys[i] for i in pi_ok]
        inter = pair_areas(g_geo, p_geo)
        g_area = np.array([g.area for g in g_geo])
        p_area = np.array([p.area for p in p_geo])
        iou = inter / (g_area[:, None] + p_area[None, :] - inter)
        if cfg.credit == "tiou_paper":
            on_gt = pair_areas([g_polys[i] for i in g_valid], p_geo).sum(axis=0)
        for r, c in _match(iou, cfg):
            v = iou[r, c]
            if cfg.credit == "binary":
                cr = cp = 1.0
            elif cfg.credit == "iou":
                cr = cp = v
            elif cfg.credit == "tiou_simple":
                cr, cp = v * inter[r, c] / g_area[r], v * inter[r, c] / p_area[c]
            elif cfg.credit == "tiou_paper":
                outlier = max(0.0, on_gt[c] - inter[r, c])
                cr, cp = v * inter[r, c] / g_area[r], v * (1 - outlier / p_area[c])
            else:  # tiou_code
                cr = v * _tol((g_area[r] - inter[r, c]) / g_area[r])
                others = [g_geo[k] for k in range(len(g_geo)) if k != r and inter[k, c] > 0]
                ot = 0.0
                if others:
                    u = shapely.union_all(others)
                    ot = (
                        shapely.intersection(p_geo[c], u).area
                        - shapely.intersection(shapely.intersection(p_geo[c], g_geo[r]), u).area
                    )
                    ot = ot if ot > 1e-10 else 0.0
                cp = v * _tol(ot / p_area[c])
            a[2] += cr
            a[3] += cp
            a[4] += 1
            g_idx, p_idx = gi[r], pi_ok[c]
            acc.matches.append((cls, g_idx, p_idx, float(v), float(cr), float(cp)))
            if cls in ANOMALY:
                acc.text_pairs.append(
                    (
                        cls,
                        g_idx,
                        p_idx,
                        _references(gt_objs[g_idx].get("reason")),
                        pred_objs[p_idx].get("reason"),
                    )
                )
    return acc


def _score_image_kit(acc, gt_objs, pred_objs, g_polys, p_polys, cfg, category) -> ImageAcc:
    """`score_image` for `credit="kit"`: section 5 credit per class; the text pairs (and
    `matches`) from the greedy IoU >= 0.5 matching of section 6."""
    for cls in CLASSES:
        gi_all = [i for i, o in enumerate(gt_objs) if o["label"] == cls]
        gi = [i for i in gi_all if g_polys[i] is not None]
        pi = [i for i, o in enumerate(pred_objs) if o["label"] == cls]
        pi_ok = [i for i in pi if p_polys[i] is not None]
        a = acc.cls[cls]
        a[0] += len(gi_all)
        a[1] += len(pi)
        if cls in ANOMALY:
            acc.gt_cats += [category(gt_objs[i]) for i in gi_all]
        if not gi or not pi_ok:
            continue
        g_geo, p_geo = [g_polys[i] for i in gi], [p_polys[i] for i in pi_ok]
        r, s = _kit_class(g_geo, p_geo)
        a[2] += float(r.sum())
        a[3] += float(s.sum())
        a[4] += int((s > 0).sum())
        inter = pair_areas(g_geo, p_geo)
        g_area = np.array([g.area for g in g_geo])
        p_area = np.array([q.area for q in p_geo])
        iou = inter / (g_area[:, None] + p_area[None, :] - inter)
        for k, c in _match(iou, cfg):
            g_idx, p_idx = gi[k], pi_ok[c]
            acc.matches.append((cls, g_idx, p_idx, float(iou[k, c]), float(r[k]), float(s[c])))
            if cls in ANOMALY:
                gt = gt_objs[g_idx]
                acc.text_pairs.append(
                    (
                        cls,
                        g_idx,
                        p_idx,
                        _references(gt.get("reason")),
                        pred_objs[p_idx].get("reason"),
                    )
                )
                acc.text_cats.append(category(gt))
    return acc


def accumulate(
    gt: dict[str, list[dict]],
    pred: dict[str, list[dict]],
    cfg: EvalConfig,
    category: Category | None = None,
) -> list[ImageAcc]:
    """Match every ground-truth image once. Keys absent from `gt` are an error. `category`
    names the root-cause category of an anomaly ground truth (kit text only)."""
    unknown = sorted(set(pred) - set(gt))
    if unknown:
        raise KeyError(f"{len(unknown)} predicted keys are not in the ground truth: {unknown[:3]}")
    return [score_image(k, objs, pred.get(k, []), cfg, category) for k, objs in gt.items()]


def score_text(
    accs: list[ImageAcc],
    scorer: TextScorer,
    cfg: EvalConfig,
    references: dict[str, list[str]] | None = None,
) -> None:
    """Fill `text_scores` of every image: one score per matched anomaly pair. With `references`
    (kit text) a pair is compared with every sentence of its ground truth's category instead of
    the ground truth's own reason."""
    kit = cfg.text == "kit"
    flat_c, flat_r, owner = [], [], []
    for ai, acc in enumerate(accs):
        acc.text_scores = [0.0] * len(acc.text_pairs)
        for pi, (*_, refs, cand) in enumerate(acc.text_pairs):
            if references is not None and kit:
                refs = references.get(acc.text_cats[pi], [])
            if isinstance(cand, str) and cand.strip():
                for ref in refs:
                    flat_c.append(cand.strip() if kit else cand)
                    flat_r.append(ref)
                    owner.append((ai, pi))
    per_pair: dict[tuple[int, int], list[float]] = {}
    for o, s in zip(owner, scorer(flat_c, flat_r) if flat_c else [], strict=True):
        if kit:
            per_pair.setdefault(o, []).append(s if math.isfinite(s) else 0.0)
        else:
            per_pair.setdefault(o, []).append(min(1.0, max(0.0, s)))
    for (ai, pi), vals in per_pair.items():
        accs[ai].text_scores[pi] = max(vals) if cfg.ref_agg == "max" else float(np.mean(vals))


def _pr(a) -> tuple[float, float]:
    p = a[3] / a[1] if a[1] else 0.0
    r = a[2] / a[0] if a[0] else 0.0
    return p, r


def _kit_text(accs: list[ImageAcc]) -> tuple[float, float, dict]:
    """Kit 7.5: (F1_TEXT, raw, {category: mean score or None when none matched})."""
    present = {c for acc in accs for c in acc.gt_cats}
    per: dict[str, list[float]] = {}
    for acc in accs:
        for cat, s in zip(acc.text_cats, acc.text_scores, strict=True):
            per.setdefault(cat, []).append(s)
    means = {c: (float(np.mean(per[c])) if c in per else None) for c in sorted(present)}
    if not present or any(m is None or m <= 0 for m in means.values()):
        raw = 0.0
    else:
        raw = len(means) / sum(1 / m for m in means.values())
    text = min(max((raw - KIT_RAW_ZERO) / (KIT_RAW_ONE - KIT_RAW_ZERO), 0.0), 1.0)
    return text, raw, means


def summarize(accs: list[ImageAcc], cfg: EvalConfig) -> dict:
    """Scores of a set of images; the text part needs `score_text` to have run."""
    cells: dict[tuple[str, str], np.ndarray] = {}
    for acc in accs:
        for cls, a in acc.cls.items():
            key = (acc.modality, cls)
            cells[key] = cells.get(key, np.zeros(5)) + np.asarray(a, dtype=float)
    per_class = {}
    for cls in CLASSES:
        a = sum((v for (_, c), v in cells.items() if c == cls), np.zeros(5))
        p, r = _pr(a)
        per_class[cls] = {
            "n_gt": int(a[0]),
            "n_pred": int(a[1]),
            "sum_r": float(a[2]),
            "sum_p": float(a[3]),
            "matched": int(a[4]),
            "precision": p,
            "recall": r,
            "f1": _f1(p, r),
        }
    if cfg.aggregate == "pooled":
        loc = _f1(*_pr(sum(cells.values(), np.zeros(5))))
    elif cfg.aggregate == "macro":
        present = [v for v in per_class.values() if v["n_gt"] or v["n_pred"]]
        loc = float(np.mean([v["f1"] for v in present])) if present else 0.0
    elif cfg.aggregate == "macro_modality":
        present = [v for v in cells.values() if v[0] or v[1]]
        loc = float(np.mean([_f1(*_pr(v)) for v in present])) if present else 0.0
    else:  # image_mean
        vals = []
        for acc in accs:
            a = np.sum([np.asarray(v, dtype=float) for v in acc.cls.values()], axis=0)
            if a[0] or a[1]:
                vals.append(_f1(*_pr(a)))
        loc = float(np.mean(vals)) if vals else 0.0
    out = {"config": asdict(cfg), "loc": loc, "per_class": per_class}
    if accs and all(acc.text_scores is not None for acc in accs):
        scores = [s for acc in accs for s in acc.text_scores]
        total = sum(scores)
        if cfg.text == "kit":
            text, out["text_raw"], out["text_categories"] = _kit_text(accs)
        elif cfg.text == "matched_mean":
            text = total / len(scores) if scores else 0.0
        else:
            n_pred = sum(per_class[c]["n_pred"] for c in ANOMALY)
            n_gt = sum(per_class[c]["n_gt"] for c in ANOMALY)
            text = _f1(total / n_pred if n_pred else 0.0, total / n_gt if n_gt else 0.0)
        out["text"] = text
        out["score"] = cfg.loc_weight * loc + cfg.text_weight * text
    return out


def evaluate(
    gt: dict[str, list[dict]],
    pred: dict[str, list[dict]],
    config: EvalConfig | None = None,
    text_scorer: TextScorer | None = None,
    details: bool = False,
    category: Category | None = None,
    references: dict[str, list[str]] | None = None,
) -> dict:
    """Score `pred` against `gt`; both map image keys to lists of {label, points, reason}.

    Images missing from `pred` count as empty predictions. Without `text_scorer` the text
    part is not computed. `category` and `references` are for kit text (module docstring).
    """
    cfg = config or EvalConfig()
    accs = accumulate(gt, pred, cfg, category)
    if text_scorer is not None:
        score_text(accs, text_scorer, cfg, references)
    result = summarize(accs, cfg)
    if details:
        result["matches"] = [(a.key, *m) for a in accs for m in a.matches]
        if text_scorer is not None:
            result["text_pairs"] = [
                (a.key, *tp[:3], s)
                for a in accs
                for tp, s in zip(a.text_pairs, a.text_scores, strict=True)
            ]
    return result

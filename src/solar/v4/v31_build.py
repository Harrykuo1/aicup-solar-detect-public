"""Deterministic builder for v3.1.x submissions (routed 150ep multi-model x 4-way TTA geometry).

Key properties:
- Can build either on top of a verified `--base-sub` (fast iteration) OR 100% from scratch
  (omitting `--base-sub`, invoking `solar.v4.v3_build.build_v3` from raw predictions/models).
- Routed IR geometry (`build_routed_ir_geometry`):
  * Colour IR (200 imgs): pure smock_b 150ep (+ 1280px / self-trained) x TTA4 -> close_seams ->
    push_to_black -> coordinate transfer onto base objects (guarantees 100% hotspot preservation).
  * Grey Close IR (421 imgs): full 150ep IR ensemble x TTA4 -> coordinate transfer onto base
    objects (guarantees 100% grey-close hotspot preservation).
  * Grey Far IR (75 imgs): full 150ep IR + far_extra x TTA4 -> optional D2 consensus -> replace
    box set with guaranteed max-IoU transfer of all base far hotspots (9/9).
- Routed EO geometry (`build_routed_eo_geometry`):
  * Close EO (< dense_eo_min, 421 imgs): 150ep 1280px ensemble x TTA4.
  * Dense/Far EO (>= dense_eo_min, 275 imgs = 200 Colour + 75 Far): 150ep 1920px ensemble x TTA4
    with ZERO 60ep-1280 drag -> eo_owner_drop -> nms_normals -> eo_border_snap -> eo_normal_nms ->
    replace box set with guaranteed max-IoU transfer of all base EO cracks (56/56).
- Exact geometric `[0, W] x [0, H]` clip on all 1,392 images, canonical sorting & rounding,
  official `make_submission.py --check`, and full manifest with SHA-256 provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects
from shapely.geometry import MultiPoint

from solar.data import DATA, REPO
from solar.evaluate import pair_areas, to_polygon
from solar.hotblob2 import hot_scores_v2
from solar.masksnap import load_mask
from solar.repro import provenance
from solar.submit import OFFICIAL_CHECKER, official_check
from solar.v2.strip import strip_panels
from solar.v4.make_selftrain_pseudo import classify_test_keys
from solar.v4.tta4 import VARIANTS
from solar.v4.tta4_fusion import (
    build_routed_eo_geometry,
    build_routed_ir_geometry,
    clip_submission_bounds,
    resolve_repo_path,
)
from solar.v4.tta4_fusion import (
    transfer_geometry_1to1 as transfer_geometry,
)
from solar.v4.v3_build import apply_eo_normal_nms

TEST_ROOT = DATA / "test_set"
NDIGITS = 2


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _transfer_anomalies_to_new_boxes(
    new_objs: list[dict],
    base_objs: list[dict],
    anom_label: str,
    min_iou: float = 0.50,
) -> tuple[list[dict], int, int]:
    """Transfer all anomaly labels/reasons from `base_objs` onto `new_objs` by greedy max IoU.

    Any base anomaly that has no >= min_iou match in `new_objs` is appended directly so zero
    anomalies are ever lost.
    """
    out = [{"label": "solar_panel", "points": o["points"]} for o in new_objs]
    base_anoms = [o for o in base_objs if o["label"] == anom_label]
    if not base_anoms:
        return out, 0, 0

    pa = [to_polygon(o["points"]) for o in base_anoms]
    pb = [to_polygon(o["points"]) for o in out]
    matched = fallback = 0
    used_b: set[int] = set()

    if pb:
        inter = pair_areas(pa, pb)
        aa = np.array([p.area if p is not None else 0.0 for p in pa])
        ab = np.array([p.area if p is not None else 0.0 for p in pb])
        iou = inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)
        pairs = [
            (float(iou[i, j]), i, j)
            for i in range(len(base_anoms))
            for j in range(len(out))
            if iou[i, j] >= min_iou
        ]
        pairs.sort(reverse=True)
        used_a: set[int] = set()
        for _, i, j in pairs:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            out[j] = {
                "label": anom_label,
                "points": out[j]["points"],
                "reason": base_anoms[i]["reason"],
            }
            matched += 1
        for i, o in enumerate(base_anoms):
            if i not in used_a:
                # If an unused new box already encloses >=85% of the old anomaly box, transfer onto it
                # rather than appending a nested duplicate polygon on the same panel.
                best_j, best_cov = -1, 0.0
                if aa[i] > 1.0:
                    for j in range(len(out)):
                        if j not in used_b and ab[j] > 1.0:
                            cov = float(inter[i, j] / min(aa[i], ab[j]))
                            if cov > best_cov:
                                best_cov, best_j = cov, j
                if best_j >= 0 and best_cov >= 0.85:
                    used_b.add(best_j)
                    out[best_j] = {
                        "label": anom_label,
                        "points": out[best_j]["points"],
                        "reason": o["reason"],
                    }
                    matched += 1
                else:
                    out.append(dict(o))
                    fallback += 1
    else:
        for o in base_anoms:
            out.append(dict(o))
            fallback += 1

    return out, matched, fallback


def _dedupe_nested_same_class(
    pred: dict[str, list[dict]],
    keys: list[str],
    *,
    iou_min: float = 0.50,
    cover_min: float = 0.75,
) -> dict[str, int]:
    """Remove smaller nested same-class duplicate polygons (fixes IoU<0.5 nested hotspot FPs)."""
    dropped_norm = dropped_anom = 0
    for k in keys:
        objs = pred.get(k, [])
        if len(objs) < 2:
            continue
        polys = [to_polygon(o["points"]) for o in objs]
        areas = [p.area if p is not None else 0.0 for p in polys]
        norm_areas = [a for o, a in zip(objs, areas, strict=True) if o["label"] == "solar_panel" and a > 1.0]
        med_norm = float(np.median(norm_areas)) if norm_areas else 0.0
        drop = [False] * len(objs)
        for i in range(len(objs)):
            if drop[i] or polys[i] is None or areas[i] <= 1.0:
                continue
            for j in range(i + 1, len(objs)):
                if drop[j] or polys[j] is None or areas[j] <= 1.0:
                    continue
                if objs[i]["label"] != objs[j]["label"]:
                    continue
                if not polys[i].intersects(polys[j]):
                    continue
                inter = polys[i].intersection(polys[j]).area
                if inter <= 0.0:
                    continue
                cov = inter / min(areas[i], areas[j])
                iou = inter / max(areas[i] + areas[j] - inter, 1e-9)
                if cov >= cover_min or iou >= iou_min:
                    if objs[i]["label"] == "solar_panel" and med_norm > 0.0:
                        victim = i if abs(areas[i] - med_norm) > abs(areas[j] - med_norm) else j
                    else:
                        victim = i if areas[i] < areas[j] else j
                    drop[victim] = True
                    if objs[victim]["label"] == "solar_panel":
                        dropped_norm += 1
                    else:
                        dropped_anom += 1
                    if victim == i:
                        break
        if any(drop):
            pred[k] = [o for o, d in zip(objs, drop, strict=True) if not d]
    return {"dropped_normal": dropped_norm, "dropped_anomaly": dropped_anom}


def _recompute_far_gap_hotspots(
    pred: dict[str, list[dict]],
    keys: list[str],
    cfg: dict,
    root: Path = TEST_ROOT,
) -> dict[str, int]:
    """Recompute hot_far_gap directly on upgraded Far IR boxes (fixes stale-transfer bug)."""
    min_gap = float(cfg.get("min_gap", 4.2))
    min_v2 = float(cfg.get("min_v2", 4.178))
    min_panels = int(cfg.get("min_panels", 50))
    min_p99_excess = cfg.get("min_p99_excess")
    min_area_frac = cfg.get("min_area_frac")
    reason = (
        str(cfg["reason"])
        if "reason" in cfg
        else json.loads((REPO / cfg["reason_file"]).read_text("utf-8"))["hotspot"][0]
    )
    before = kept = added = removed = rejected_guard = 0
    for k in keys:
        objs = pred.get(k, [])
        if len(objs) < min_panels:
            continue
        had_hot = any(o["label"] == "hotspot" for o in objs)
        before += sum(o["label"] == "hotspot" for o in objs)
        for o in objs:
            if o["label"] == "hotspot":
                o["label"] = "solar_panel"
                o.pop("reason", None)
        z = hot_scores_v2(root / k, [o["points"] for o in objs])
        pairs = sorted(((float(v), i) for i, v in enumerate(z) if math.isfinite(v)), reverse=True)
        if len(pairs) >= 2 and pairs[0][0] >= min_v2 and (pairs[0][0] - pairs[1][0]) >= min_gap:
            top_i = pairs[0][1]
            guard_ok = True
            if min_p99_excess is not None or min_area_frac is not None:
                p99, areas = _panel_grey_p99_and_areas(root / k, objs)
                med_p99 = float(np.median(p99))
                med_a = float(np.median(areas))
                if min_p99_excess is not None and (float(p99[top_i]) - med_p99) < float(min_p99_excess):
                    guard_ok = False
                if min_area_frac is not None and med_a > 0.0 and float(areas[top_i]) < float(min_area_frac) * med_a:
                    guard_ok = False
            if guard_ok:
                objs[top_i] = {"label": "hotspot", "points": objs[top_i]["points"], "reason": reason}
                kept += 1
                if not had_hot:
                    added += 1
            else:
                rejected_guard += 1
                if had_hot:
                    removed += 1
        elif had_hot:
            removed += 1
    return {
        "images": len(keys),
        "before": before,
        "after": kept,
        "added": added,
        "removed": removed,
        "rejected_guard": rejected_guard,
    }


def _panel_grey_p99_and_areas(path: Path, objs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Per-panel 99th-percentile non-black grayscale intensity and mask pixel area."""
    g = np.asarray(Image.open(path).convert("L"))
    h, w = g.shape
    p99 = np.zeros(len(objs), dtype=np.float64)
    areas = np.zeros(len(objs), dtype=np.float64)
    for i, o in enumerate(objs):
        pts = np.asarray(o["points"], dtype=np.float32)
        if len(pts) < 3:
            continue
        x0, y0 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
        x1, y1 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m, [np.rint(pts - [x0, y0]).astype(np.int32)], 1)
        areas[i] = float(m.sum())
        vals = g[y0:y1, x0:x1][m > 0]
        vals = vals[vals > 12]
        if len(vals) >= 10:
            p99[i] = float(np.percentile(vals, 99))
    return p99, areas


def _apply_grey_close_strip_v2(
    pred: dict[str, list[dict]],
    keys: list[str],
    cfg: dict,
    root: Path = TEST_ROOT,
) -> dict[str, int]:
    """Warmth-guarded bypass-diode strip rescue on Grey Close IR (train-verified d_min=25, uni=1.0)."""
    d_min = float(cfg.get("d_min", 25.0))
    step_min = float(cfg.get("step_min", 2.0))
    uni_min = float(cfg.get("uni_min", 1.0))
    edge_tol = float(cfg.get("edge_tol", 2.0))
    max_raw_rank = int(cfg.get("max_raw_rank", 2))
    min_p99_excess = float(cfg.get("min_p99_excess", 15.0))
    max_v2 = float(cfg.get("max_v2", 7.5))
    drop_cold_strip_max_v2 = cfg.get("drop_cold_strip_max_v2")
    drop_cold_strip_max_p99_excess = float(cfg.get("drop_cold_strip_max_p99_excess", 0.0))
    reason = (
        str(cfg["reason"])
        if "reason" in cfg
        else json.loads((REPO / cfg["reason_file"]).read_text("utf-8"))["hotspot"][0]
    )
    added = rejected_guard = imgs_added = dropped_cold_strip = 0
    for k in sorted(keys):
        objs = pred.get(k, [])
        if not objs:
            continue
        polys = [o["points"] for o in objs]
        if drop_cold_strip_max_v2 is not None and any(o["label"] == "hotspot" for o in objs):
            z_cur = hot_scores_v2(root / k, polys)
            p99_cur, _ = _panel_grey_p99_and_areas(root / k, objs)
            med_cur = float(np.median(p99_cur))
            for i, o in enumerate(objs):
                if o["label"] != "hotspot":
                    continue
                v_i = float(z_cur[i]) if math.isfinite(z_cur[i]) else -999.0
                if v_i < float(drop_cold_strip_max_v2) and (float(p99_cur[i]) - med_cur) < drop_cold_strip_max_p99_excess:
                    objs[i] = {"label": "solar_panel", "points": o["points"]}
                    dropped_cold_strip += 1
        picks = strip_panels(root / k, polys, d_min, step_min, uni_min, edge_tol)
        cand_idxs = [i for i, (o, ok) in enumerate(zip(objs, picks, strict=True)) if ok and o["label"] == "solar_panel"]
        if not cand_idxs:
            continue
        z = hot_scores_v2(root / k, polys)
        p99, _ = _panel_grey_p99_and_areas(root / k, objs)
        med_p99 = float(np.median(p99))
        ranks = np.argsort(np.argsort(-p99)) + 1
        added_here = 0
        for i in cand_idxs:
            v2_ok = (not math.isfinite(z[i])) or float(z[i]) <= max_v2
            warm_ok = int(ranks[i]) <= max_raw_rank and (float(p99[i]) - med_p99) >= min_p99_excess
            if v2_ok and warm_ok:
                objs[i] = {"label": "hotspot", "points": objs[i]["points"], "reason": reason}
                added += 1
                added_here += 1
            else:
                rejected_guard += 1
        if added_here:
            imgs_added += 1
    return {
        "added": added,
        "rejected_guard": rejected_guard,
        "imgs_added": imgs_added,
        "dropped_cold_strip": dropped_cold_strip,
    }


def _apply_grey_close_cluster_hedge(
    pred: dict[str, list[dict]],
    keys: list[str],
    cfg: dict,
    root: Path = TEST_ROOT,
) -> dict[str, int]:
    """Unsupervised visual-cluster 1-per-cluster Private F1_TEXT hedge on Grey Close IR.

    Groups Grey Close IR images strictly by image content (32x32 normalized grayscale cosine
    similarity connected components, zero filenames/scene IDs). For every visual cluster with
    >= min_cluster_imgs images and 0 current hotspots, labels the single highest-v2 panel in that
    cluster that also passes physical size and warmth guards as hotspot.
    """
    min_imgs = int(cfg.get("min_cluster_imgs", 5))
    sim_thr = float(cfg.get("sim_thr", 0.80))
    linkage_mode = str(cfg.get("linkage", "single"))
    min_v2 = float(cfg.get("min_v2", 3.0))
    min_objs = int(cfg.get("min_objs", 4))
    min_area_frac = float(cfg.get("min_area_frac", 0.40))
    max_raw_rank = int(cfg.get("max_raw_rank", 2))
    min_p99_excess = float(cfg.get("min_p99_excess", 15.0))
    reason = (
        str(cfg["reason"])
        if "reason" in cfg
        else json.loads((REPO / cfg["reason_file"]).read_text("utf-8"))["hotspot"][0]
    )
    if not keys:
        return {"clusters_total": 0, "clusters_hedged": 0, "panels_added": 0, "imgs_covered_added": 0}

    # Build L2-normalized 32x32 grayscale descriptors strictly from image pixels
    descs = []
    for k in keys:
        im = Image.open(root / k).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32).ravel()
        arr = arr - float(arr.mean())
        nrm = float(np.linalg.norm(arr))
        descs.append(arr / max(nrm, 1e-6))
    mat = np.stack(descs, axis=0)
    sim = mat @ mat.T

    n = len(keys)
    clusters: dict[int, list[str]] = defaultdict(list)
    if linkage_mode in ("average", "complete"):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        dist = np.clip(1.0 - sim.astype(np.float64), 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        z_link = linkage(squareform(dist, checks=False), method=linkage_mode)
        labels = fcluster(z_link, t=1.0 - sim_thr, criterion="distance")
        for idx, k in enumerate(keys):
            clusters[int(labels[idx])].append(k)
    else:
        # Legacy Union-Find single-linkage connected components on cosine >= sim_thr
        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(n):
            for j in range(i + 1, n):
                if sim[i, j] >= sim_thr:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        for idx, k in enumerate(keys):
            clusters[find(idx)].append(k)

    hedged = added = imgs_added = 0
    for c_keys in clusters.values():
        if len(c_keys) < min_imgs:
            continue
        has_hot = any(o["label"] == "hotspot" for k in c_keys for o in pred.get(k, []))
        if has_hot:
            continue
        best_v = -1e9
        best_target: tuple[str, int] | None = None
        for k in sorted(c_keys):
            objs = pred.get(k, [])
            if len(objs) < min_objs:
                continue
            z = hot_scores_v2(root / k, [o["points"] for o in objs])
            p99, areas = _panel_grey_p99_and_areas(root / k, objs)
            med_p99 = float(np.median(p99))
            med_a = float(np.median(areas))
            ranks = np.argsort(np.argsort(-p99)) + 1
            for i, v in enumerate(z):
                if not math.isfinite(v) or float(v) <= best_v:
                    continue
                if med_a > 0.0 and areas[i] < min_area_frac * med_a:
                    continue
                if int(ranks[i]) > max_raw_rank or (float(p99[i]) - med_p99) < min_p99_excess:
                    continue
                best_v = float(v)
                best_target = (k, i)
        if best_target is not None and best_v >= min_v2:
            tk, ti = best_target
            pred[tk][ti] = {"label": "hotspot", "points": pred[tk][ti]["points"], "reason": reason}
            hedged += 1
            added += 1
            imgs_added += len(c_keys)

    return {
        "clusters_total": len(clusters),
        "clusters_hedged": hedged,
        "panels_added": added,
        "imgs_covered_added": imgs_added,
    }


def _apply_eo_close_crack_consensus(
    pred: dict[str, list[dict]],
    keys: list[str],
    cfg: dict,
    root: Path = TEST_ROOT,
) -> dict[str, int]:
    """Recover missed eo_close cracks via upright (orig+hflip) consensus + optional paired IR heat guard."""
    tta_dirs = [resolve_repo_path(p) for p in cfg["tta_dirs"]]
    variants = tuple(cfg.get("variants", ("orig", "hflip")))
    min_score = float(cfg.get("min_score", 0.40))
    min_votes = int(cfg.get("min_votes", 2))
    min_iou = float(cfg.get("min_iou", 0.40))
    min_paired_ir_v2 = float(cfg.get("min_paired_ir_v2", 10.0))
    reason = (
        str(cfg["reason"])
        if "reason" in cfg
        else json.loads((REPO / cfg["reason_file"]).read_text("utf-8"))["crack"][0]
    )

    pass_files = [d / f"{v}.json" for d in tta_dirs for v in variants if (d / f"{v}.json").exists()]
    if not pass_files:
        return {"passes": 0, "added": 0}

    def _bb(pts):
        a = np.asarray(pts, float)
        return (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))

    def _iou(b1, b2):
        inter = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0])) * max(
            0.0, min(b1[3], b2[3]) - max(b1[1], b2[1])
        )
        if inter <= 0.0:
            return 0.0
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / max(a1 + a2 - inter, 1e-9)

    cracks_by_k: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    key_set = set(keys)
    for pf in pass_files:
        d = json.loads(pf.read_text("utf-8"))
        for k, objs in d.items():
            if k not in key_set:
                continue
            for o in objs:
                if o.get("label") == "crack":
                    sc = float(o.get("score", o.get("conf", 0.0)))
                    if sc >= min_score:
                        cracks_by_k[k].append(_bb(o["points"]))

    added = 0
    for k in sorted(keys):
        objs = pred.get(k, [])
        if not objs or k not in cracks_by_k:
            continue
        boxes = [_bb(o["points"]) for o in objs]
        votes = [0] * len(objs)
        for cbb in cracks_by_k[k]:
            best_j, best_i = -1, 0.0
            for j, obb in enumerate(boxes):
                iv = _iou(cbb, obb)
                if iv > best_i:
                    best_i, best_j = iv, j
            if best_j >= 0 and best_i >= min_iou:
                votes[best_j] += 1
        cand_js = [j for j, o in enumerate(objs) if o["label"] != "crack" and votes[j] >= min_votes]
        if not cand_js:
            continue
        if min_paired_ir_v2 > 0.0:
            ir_k = k.replace("/EO/", "/IR/")
            ir_objs = pred.get(ir_k, [])
            if not ir_objs:
                continue
            iv2 = hot_scores_v2(root / ir_k, [x["points"] for x in ir_objs])
            imx = float(np.nanmax(iv2)) if len(iv2) and np.isfinite(iv2).any() else -1.0
            if imx < min_paired_ir_v2:
                continue
        for j in cand_js:
            objs[j] = {"label": "crack", "points": objs[j]["points"], "reason": reason}
            added += 1
    return {"passes": len(pass_files), "added": added}


def recover_border_pentagons(
    path: Path,
    objs: list[dict],
    *,
    offset: float = 0.5,
    min_area_gain: float = 1.015,
    max_area_ratio: float = 1.65,
    border_tol: float = 8.0,
    simplify_tol: float = 0.8,
    max_delta_ov: float = 0.03,
) -> tuple[list[dict], int, int]:
    """Recover chopped-off border-clipped pentagons via Voronoi non-black convex hull (OOF-verified)."""
    if not objs:
        return objs, 0, 0
    mask, _ = load_mask(path)
    h, w = mask.shape
    raw = [to_polygon(o["points"]) for o in objs]
    border_idxs = set()
    for i, o in enumerate(objs):
        pts = np.asarray(o["points"], float)
        if (
            pts[:, 0].min() <= border_tol
            or pts[:, 0].max() >= w - border_tol
            or pts[:, 1].min() <= border_tol
            or pts[:, 1].max() >= h - border_tol
        ):
            border_idxs.add(i)
    if not border_idxs:
        return objs, 0, 0

    canvas = Image.new("I", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    order = sorted(range(len(objs)), key=lambda i: -(raw[i].area if raw[i] is not None else 0.0))
    for i in order:
        if raw[i] is not None and len(objs[i]["points"]) >= 3:
            draw.polygon([tuple(p) for p in objs[i]["points"]], fill=i + 1)
    lab = np.asarray(canvas, dtype=np.int32)
    dist, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
    reach = 150.0 if w > 1000 else 60.0
    assign = np.where(mask & (dist <= reach), lab[iy, ix], 0)

    out = [dict(o) for o in objs]
    fixed = recovered_px = 0
    for i, sl in enumerate(find_objects(assign)):
        if sl is None or i not in border_idxs or raw[i] is None:
            continue
        region = assign[sl] == i + 1
        if int(region.sum()) < 40:
            continue
        added_mask = region & (lab[sl] != i + 1)
        if int(added_mask.sum()) < 30:
            continue
        edge = region & ~binary_erosion(region)
        r, c = np.nonzero(edge)
        pts = np.stack([c + sl[1].start + offset, r + sl[0].start + offset], axis=1)
        hull = MultiPoint([tuple(p) for p in pts]).convex_hull
        if hull.geom_type != "Polygon":
            continue
        s = hull.simplify(simplify_tol, preserve_topology=True)
        if s.geom_type != "Polygon" or not s.is_valid:
            continue
        ratio = s.area / max(raw[i].area, 1.0)
        if not (min_area_gain <= ratio <= max_area_ratio):
            continue
        bad_ov = False
        for j, rj in enumerate(raw):
            if j == i or rj is None:
                continue
            if s.intersects(rj):
                ov = s.intersection(rj).area
                old_ov = raw[i].intersection(rj).area if raw[i].intersects(rj) else 0.0
                if (ov - old_ov) > max_delta_ov * min(s.area, rj.area):
                    bad_ov = True
                    break
        if bad_ov:
            continue
        coords = []
        for x, y in list(s.exterior.coords)[:-1]:
            fx, fy = float(x), float(y)
            if offset == 0.5:
                if abs(fx - 0.5) < 0.05:
                    fx = 0.0
                elif abs(fx - (w - 0.5)) < 0.05:
                    fx = float(w)
                if abs(fy - 0.5) < 0.05:
                    fy = 0.0
                elif abs(fy - (h - 0.5)) < 0.05:
                    fy = float(h)
            coords.append([fx, fy])
        if 3 <= len(coords) <= 12:
            out[i] = {**objs[i], "points": coords}
            fixed += 1
            recovered_px += int(added_mask.sum())
    return out, fixed, recovered_px


def _apply_border_pentagons(
    pred: dict[str, list[dict]],
    keys: list[str],
    offset: float,
    cfg: dict,
    root: Path = TEST_ROOT,
) -> dict[str, int]:
    fixed = imgs = px = 0
    for k in sorted(keys):
        upd, nf, npx = recover_border_pentagons(
            root / k,
            pred.get(k, []),
            offset=offset,
            min_area_gain=float(cfg.get("min_area_gain", 1.015)),
            max_area_ratio=float(cfg.get("max_area_ratio", 1.65)),
            border_tol=float(cfg.get("border_tol", 8.0)),
            simplify_tol=float(cfg.get("simplify_tol", 0.8)),
            max_delta_ov=float(cfg.get("max_delta_ov", 0.03)),
        )
        if nf > 0:
            pred[k] = upd
            fixed += nf
            imgs += 1
            px += npx
    return {"fixed_boxes": fixed, "imgs_touched": imgs, "recovered_px": px}


def _apply_eo_dense_crack_consensus(
    pred: dict[str, list[dict]],
    keys: list[str],
    cfg: dict,
) -> dict[str, int]:
    """Upgrade eo_dense crack labels using 150ep high-res TTA4 multi-model consensus."""
    tta_dirs = [resolve_repo_path(p) for p in cfg["tta_dirs"]]
    min_add_frac = float(cfg.get("min_add_frac", 0.64))
    min_keep_frac = float(cfg.get("min_keep_frac", 0.21))
    min_iou = float(cfg.get("min_iou", 0.40))
    reason = (
        str(cfg["reason"])
        if "reason" in cfg
        else json.loads((REPO / cfg["reason_file"]).read_text("utf-8"))["crack"][0]
    )

    pass_files = [d / f"{v}.json" for d in tta_dirs for v in VARIANTS if (d / f"{v}.json").exists()]
    if not pass_files:
        return {"passes": 0, "added": 0, "dropped": 0, "kept": 0}

    def _bb(pts):
        a = np.asarray(pts, float)
        return (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))

    def _iou(b1, b2):
        inter = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0])) * max(
            0.0, min(b1[3], b2[3]) - max(b1[1], b2[1])
        )
        if inter <= 0.0:
            return 0.0
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / max(a1 + a2 - inter, 1e-9)

    cracks_by_k: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    key_set = set(keys)
    for pf in pass_files:
        d = json.loads(pf.read_text("utf-8"))
        for k, objs in d.items():
            if k not in key_set:
                continue
            for o in objs:
                if o.get("label") == "crack":
                    cracks_by_k[k].append(_bb(o["points"]))

    n_passes = len(pass_files)
    added = dropped = kept = 0
    for k in keys:
        objs = pred.get(k, [])
        if not objs:
            continue
        boxes = [_bb(o["points"]) for o in objs]
        votes = [0] * len(objs)
        for cbb in cracks_by_k.get(k, []):
            best_j, best_i = -1, 0.0
            for j, obb in enumerate(boxes):
                iv = _iou(cbb, obb)
                if iv > best_i:
                    best_i, best_j = iv, j
            if best_j >= 0 and best_i >= min_iou:
                votes[best_j] += 1
        for j, o in enumerate(objs):
            frac = votes[j] / float(n_passes)
            is_cr = o["label"] == "crack"
            if is_cr:
                if frac < min_keep_frac:
                    objs[j] = {"label": "solar_panel", "points": o["points"]}
                    dropped += 1
                else:
                    kept += 1
            elif frac >= min_add_frac:
                objs[j] = {"label": "crack", "points": o["points"], "reason": reason}
                added += 1

    return {"passes": n_passes, "added": added, "dropped": dropped, "kept": kept}


def _quad_axes(pts: list[list[float]]) -> tuple[float, float]:
    """Return average (edge01/23, edge12/30) lengths of a 4-vertex quad."""
    q = np.asarray(pts, dtype=np.float64)
    e01 = float(np.hypot(*(q[1] - q[0])))
    e12 = float(np.hypot(*(q[2] - q[1])))
    e23 = float(np.hypot(*(q[3] - q[2])))
    e30 = float(np.hypot(*(q[0] - q[3])))
    return 0.5 * (e01 + e23), 0.5 * (e12 + e30)


def _split_quad_axis(pts: list[list[float]], axis: int, k: int) -> list[list[list[float]]]:
    """Linearly subdivide a quad into k equal panels along axis 0 (e01/e23) or 1 (e12/e30)."""
    q = np.asarray(pts, dtype=np.float64)
    if axis == 0:
        a = [q[0] + (q[1] - q[0]) * j / k for j in range(k + 1)]
        b = [q[3] + (q[2] - q[3]) * j / k for j in range(k + 1)]
        parts = [[a[j], a[j + 1], b[j + 1], b[j]] for j in range(k)]
    else:
        a = [q[1] + (q[2] - q[1]) * j / k for j in range(k + 1)]
        b = [q[0] + (q[3] - q[0]) * j / k for j in range(k + 1)]
        parts = [[b[j], a[j], a[j + 1], b[j + 1]] for j in range(k)]
    return [[[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in s] for s in parts]


def _half_rgb_diff(rgb: np.ndarray, piece_list: list[list[list[float]]]) -> float:
    """Max pairwise channel difference of median non-black RGB across split pieces.

    Distinguishes genuine merged panel pairs (identical blue/dark PV surfaces, diff <= 11)
    from background/grass bleed false merges (diff >= 20).
    """
    h, w = rgb.shape[:2]
    meds = []
    for pts in piece_list:
        a = np.asarray(pts, dtype=np.float64)
        x0, y0 = max(0, int(a[:, 0].min())), max(0, int(a[:, 1].min()))
        x1, y1 = min(w, int(a[:, 0].max()) + 1), min(h, int(a[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            return 999.0
        m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m, [np.rint(a - [x0, y0]).astype(np.int32)], 1)
        pix = rgb[y0:y1, x0:x1][m > 0]
        pix = pix[pix.max(axis=1) > 12]
        if len(pix) < 10:
            return 999.0
        meds.append(np.median(pix, axis=0))
    return float(
        max(
            np.abs(meds[i] - meds[j]).max()
            for i in range(len(meds))
            for j in range(i + 1, len(meds))
        )
    )


def _apply_eo_dense_split_local_merged(
    pred: dict[str, list[dict]],
    keys: list[str],
    cfg: dict,
    *,
    root: Path = TEST_ROOT,
) -> dict:
    """Split sole merged multi-panel solar_panel quads on dense EO images.

    Uses LOCAL K-nearest-neighbor anisotropic dimension ratios (immune to perspective
    foreshortening on oblique Far-EO scenes) plus an RGB half-similarity guard to reject
    background/grass border bleed while preserving all cracks untouched.
    """
    area_min = float(cfg.get("area_min", 1.65))
    global_area_min = float(cfg.get("global_area_min", 1.40))
    axis_min = float(cfg.get("axis_min", 1.60))
    orth_tol = float(cfg.get("orth_tol", 0.25))
    sole = float(cfg.get("sole", 0.30))
    knn = int(cfg.get("knn", 6))
    max_k_split = int(cfg.get("max_k_split", 4))
    max_half_rgb_diff = float(cfg.get("max_half_rgb_diff", 15.0))

    cut_imgs = cut_boxes = net_added = rejected_rgb = 0
    for k in keys:
        objs = pred.get(k, [])
        n = len(objs)
        if n < 5:
            continue
        polys = [to_polygon(o["points"]) for o in objs]
        areas = np.array([g.area if g is not None else 0.0 for g in polys], dtype=np.float64)
        ctrs = np.array(
            [[g.centroid.x, g.centroid.y] if g is not None else [0.0, 0.0] for g in polys],
            dtype=np.float64,
        )
        wh = np.zeros((n, 2), dtype=np.float64)
        is_quad = np.zeros(n, dtype=bool)
        for i, o in enumerate(objs):
            if (
                o.get("label") == "solar_panel"
                and len(o["points"]) == 4
                and polys[i] is not None
                and areas[i] > 1.0
            ):
                wh[i] = _quad_axes(o["points"])
                is_quad[i] = True
        if int(is_quad.sum()) < 5:
            continue
        glob_med_a = float(np.median(areas[is_quad]))

        dmat = np.hypot(ctrs[:, None, 0] - ctrs[None, :, 0], ctrs[:, None, 1] - ctrs[None, :, 1])
        rgb_img: np.ndarray | None = None
        out: list[dict] = []
        img_cuts = 0
        for i, (o, g) in enumerate(zip(objs, polys)):
            if o.get("label") != "solar_panel" or not is_quad[i]:
                out.append(o)
                continue
            if g is None or not g.is_valid or g.convex_hull.area <= 0.0:
                out.append(o)
                continue
            if g.area / g.convex_hull.area < 0.95:
                out.append(o)
                continue
            if global_area_min > 0.0 and areas[i] < global_area_min * glob_med_a:
                out.append(o)
                continue
            nbrs = [
                int(j) for j in np.argsort(dmat[i], kind="stable") if j != i and is_quad[j]
            ][:knn]
            if len(nbrs) < 3:
                out.append(o)
                continue
            loc_a = float(np.median(areas[nbrs]))
            loc_w = float(np.median(wh[nbrs, 0]))
            loc_h = float(np.median(wh[nbrs, 1]))
            if areas[i] < area_min * loc_a:
                out.append(o)
                continue
            wr = wh[i, 0] / max(loc_w, 1e-6)
            hr = wh[i, 1] / max(loc_h, 1e-6)
            axis, k_split = -1, 0
            if wr >= axis_min and abs(hr - 1.0) <= orth_tol:
                axis, k_split = 0, min(max_k_split, max(2, round(wr)))
            elif hr >= axis_min and abs(wr - 1.0) <= orth_tol:
                axis, k_split = 1, min(max_k_split, max(2, round(hr)))
            if axis < 0:
                out.append(o)
                continue
            others = [
                polys[j]
                for j in range(n)
                if j != i
                and polys[j] is not None
                and areas[j] < area_min * loc_a
                and polys[j].intersects(g)
            ]
            cov = sum(g.intersection(p).area for p in others) / areas[i] if others else 0.0
            if cov >= sole:
                out.append(o)
                continue
            pieces = _split_quad_axis(o["points"], axis, k_split)
            if not all((pg := to_polygon(s)) is not None and pg.is_valid and pg.area > 1.0 for s in pieces):
                out.append(o)
                continue
            if max_half_rgb_diff > 0.0:
                if rgb_img is None:
                    rgb_img = np.asarray(Image.open(root / k).convert("RGB"))
                if _half_rgb_diff(rgb_img, pieces) > max_half_rgb_diff:
                    rejected_rgb += 1
                    out.append(o)
                    continue
            out.extend(
                {**{kk: vv for kk, vv in o.items() if kk != "points"}, "points": s} for s in pieces
            )
            img_cuts += 1
            cut_boxes += 1
            net_added += len(pieces) - 1
        if img_cuts > 0:
            cut_imgs += 1
            pred[k] = out

    return {
        "cut_imgs": cut_imgs,
        "cut_boxes": cut_boxes,
        "net_added": net_added,
        "rejected_rgb": rejected_rgb,
    }


def _canonicalize(pred: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Round coordinates deterministically, sort normals before anomalies, sort image keys."""
    out: dict[str, list[dict]] = {}
    for k in sorted(pred):
        normals, anoms = [], []
        seen: set[tuple] = set()
        for o in pred[k]:
            pts = [[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]]
            sig = (o["label"], tuple(tuple(p) for p in pts))
            if sig in seen:
                continue
            seen.add(sig)
            item: dict = {"label": o["label"], "points": pts}
            if o["label"] != "solar_panel" and "reason" in o:
                item["reason"] = o["reason"]
            if o["label"] == "solar_panel":
                normals.append(item)
            else:
                anoms.append(item)
        out[k] = normals + anoms
    return out


def build_v31(
    cfg_path: Path,
    out_path: Path,
    *,
    base_sub_path: Path | None = None,
) -> dict:
    cfg = json.loads(cfg_path.read_text("utf-8"))
    if base_sub_path is not None:
        base_pred = json.loads(base_sub_path.read_text("utf-8"))
        base_info = {
            "prebuilt_base_sub": str(base_sub_path),
            "prebuilt_sha256": _sha256(base_sub_path),
        }
    else:
        v3_base_cfg = resolve_repo_path(cfg["v3_base_config"])
        tmp_dir = out_path.parent / "_from_scratch_v3_base"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "solar.v4.v3_build",
                "--config",
                str(v3_base_cfg),
                "--out",
                str(tmp_dir),
            ],
            check=True,
        )
        tmp_sub = tmp_dir / "submission.json"
        base_info = {"from_scratch_v3_config": str(v3_base_cfg), "base_sha256": _sha256(tmp_sub)}
        base_pred = json.loads(tmp_sub.read_text("utf-8"))
        shutil.rmtree(tmp_dir, ignore_errors=True)

    dense_eo_min = int(cfg.get("dense_eo_min", 40))
    groups = classify_test_keys(base_pred, dense_eo_min=dense_eo_min)
    pred = {k: [dict(o) for o in base_pred[k]] for k in sorted(base_pred)}
    stats: dict = {"groups": {k: len(v) for k, v in groups.items()}}

    # 1. Routed IR geometry
    ir_cfg = cfg.get("routed_ir_tta4")
    if ir_cfg:
        ir_fused, ir_st = build_routed_ir_geometry(
            groups["ir_colour"],
            groups["ir_grey_close"],
            groups["ir_grey_far"],
            colour_primary_dir=resolve_repo_path(ir_cfg["colour_primary_dir"]),
            colour_member_dirs=[resolve_repo_path(p) for p in ir_cfg.get("colour_member_dirs", [])],
            grey_primary_dir=resolve_repo_path(ir_cfg["grey_primary_dir"]),
            grey_member_dirs=[resolve_repo_path(p) for p in ir_cfg.get("grey_member_dirs", [])],
            far_extra_dirs=[resolve_repo_path(p) for p in ir_cfg.get("far_extra_dirs", [])],
            far_primary_dir=(
                resolve_repo_path(ir_cfg["far_primary_dir"])
                if ir_cfg.get("far_primary_dir")
                else None
            ),
            ir_colour_sides=ir_cfg.get("ir_colour_sides"),
            apply_close_seams=bool(ir_cfg.get("apply_close_seams", True)),
            use_tta4=bool(ir_cfg.get("use_tta4", True)),
            shift_xy=tuple(ir_cfg.get("shift_xy", [0.5, 0.5])),
            colour_consensus=ir_cfg.get("colour_consensus"),
            grey_consensus=ir_cfg.get("grey_consensus"),
            far_consensus=ir_cfg.get("far_consensus"),
            far_use_grey_members=bool(ir_cfg.get("far_use_grey_members", True)),
            grey_close_offset=float(ir_cfg.get("grey_close_offset", 0.0)),
            grey_close_4side=ir_cfg.get("grey_close_4side"),
            colour_h_seam_bias=float(ir_cfg.get("colour_h_seam_bias", 0.0)),
            colour_oblique_push=bool(ir_cfg.get("colour_oblique_push", False)),
            colour_bisect_overlaps=bool(ir_cfg.get("colour_bisect_overlaps", False)),
            colour_corner_dirs=(
                [resolve_repo_path(p) for p in ir_cfg["colour_corner_dirs"]]
                if ir_cfg.get("colour_corner_dirs")
                else None
            ),
            grey_corner_dirs=(
                [resolve_repo_path(p) for p in ir_cfg["grey_corner_dirs"]]
                if ir_cfg.get("grey_corner_dirs")
                else None
            ),
            far_corner_dirs=(
                [resolve_repo_path(p) for p in ir_cfg["far_corner_dirs"]]
                if ir_cfg.get("far_corner_dirs")
                else None
            ),
            root=TEST_ROOT,
        )
        ir_nms_cfg = cfg.get("ir_nms")
        if ir_nms_cfg:
            ir_st["ir_pre_nms"] = _dedupe_nested_same_class(
                ir_fused,
                groups["ir_colour"] + groups["ir_grey_close"] + groups["ir_grey_far"],
                iou_min=float(ir_nms_cfg.get("iou_min", 0.50)),
                cover_min=float(ir_nms_cfg.get("cover_min", 0.75)),
            )
        # Colour IR & Grey Close IR: transfer (default) or replace with guaranteed hotspot preservation
        min_iou_ir = float(ir_cfg.get("transfer_min_iou", 0.50))
        for gname, mode_key in (("ir_colour", "colour_mode"), ("ir_grey_close", "grey_close_mode")):
            gmode = ir_cfg.get(mode_key, "transfer")
            if gmode == "replace":
                hot_m = hot_fb = 0
                before_n = sum(len(pred[k]) for k in groups[gname])
                for k in groups[gname]:
                    upd, m, fb = _transfer_anomalies_to_new_boxes(
                        ir_fused[k], pred[k], "hotspot", min_iou=min_iou_ir
                    )
                    pred[k] = upd
                    hot_m += m
                    hot_fb += fb
                ir_st[f"{gname}_replace"] = {
                    "before_boxes": before_n,
                    "after_boxes": sum(len(pred[k]) for k in groups[gname]),
                    "hotspots_matched": hot_m,
                    "hotspots_fallback": hot_fb,
                }
            else:
                tot = matched = 0
                all_moves: list[float] = []
                for k in groups[gname]:
                    tot += len(pred[k])
                    upd, m, moves = transfer_geometry(pred[k], ir_fused[k], min_iou=min_iou_ir)
                    pred[k] = upd
                    matched += m
                    all_moves.extend(moves)
                ir_st[f"{gname}_transfer"] = {
                    "total": tot,
                    "matched": matched,
                    "med_max_move_px": round(float(np.median(all_moves)), 3) if all_moves else 0.0,
                }
        # Grey Far IR: replace box set + guaranteed hotspot transfer
        far_mode = ir_cfg.get("far_mode", "replace")
        if far_mode == "replace":
            hot_m = hot_fb = 0
            before_far = sum(len(pred[k]) for k in groups["ir_grey_far"])
            for k in groups["ir_grey_far"]:
                upd, m, fb = _transfer_anomalies_to_new_boxes(
                    ir_fused[k], pred[k], "hotspot", min_iou=min_iou_ir
                )
                pred[k] = upd
                hot_m += m
                hot_fb += fb
            after_far = sum(len(pred[k]) for k in groups["ir_grey_far"])
            ir_st["ir_grey_far_replace"] = {
                "before_boxes": before_far,
                "after_boxes": after_far,
                "hotspots_matched": hot_m,
                "hotspots_fallback": hot_fb,
            }
        else:
            tot = matched = 0
            for k in groups["ir_grey_far"]:
                tot += len(pred[k])
                upd, m, _ = transfer_geometry(pred[k], ir_fused[k], min_iou=min_iou_ir)
                pred[k] = upd
                matched += m
            ir_st["ir_grey_far_transfer"] = {"total": tot, "matched": matched}
        if ir_nms_cfg:
            ir_st["ir_post_nms"] = _dedupe_nested_same_class(
                pred,
                groups["ir_colour"] + groups["ir_grey_close"] + groups["ir_grey_far"],
                iou_min=float(ir_nms_cfg.get("iou_min", 0.50)),
                cover_min=float(ir_nms_cfg.get("cover_min", 0.75)),
            )
        far_gap_cfg = cfg.get("far_gap_recompute")
        if far_gap_cfg:
            ir_st["far_gap_recompute"] = _recompute_far_gap_hotspots(
                pred, groups["ir_grey_far"], far_gap_cfg, root=TEST_ROOT
            )
        strip_v2_cfg = cfg.get("grey_close_strip_v2")
        if strip_v2_cfg:
            ir_st["grey_close_strip_v2"] = _apply_grey_close_strip_v2(
                pred, groups["ir_grey_close"], strip_v2_cfg, root=TEST_ROOT
            )
        hedge_cfg = cfg.get("grey_close_cluster_hedge")
        if hedge_cfg:
            ir_st["grey_close_cluster_hedge"] = _apply_grey_close_cluster_hedge(
                pred, groups["ir_grey_close"], hedge_cfg, root=TEST_ROOT
            )
        pent_cfg = cfg.get("border_pentagons")
        if pent_cfg and pent_cfg.get("ir_grey_close", True):
            ir_st["ir_border_pentagons"] = _apply_border_pentagons(
                pred, groups["ir_grey_close"], 0.0, pent_cfg, root=TEST_ROOT
            )
        stats["routed_ir_tta4"] = ir_st

    # 2. Routed EO geometry
    eo_cfg = cfg.get("routed_eo_tta4")
    if eo_cfg:
        nms_cfg = cfg.get("eo_normal_nms")
        eo_fused, eo_st = build_routed_eo_geometry(
            groups["eo_close"],
            groups["eo_dense"],
            close_primary_dir=resolve_repo_path(eo_cfg["close_primary_dir"]),
            close_member_dirs=[resolve_repo_path(p) for p in eo_cfg.get("close_member_dirs", [])],
            dense_primary_dir=resolve_repo_path(eo_cfg["dense_primary_dir"]),
            dense_member_dirs=[resolve_repo_path(p) for p in eo_cfg.get("dense_member_dirs", [])],
            eo_owner_drop_cfg=eo_cfg.get("eo_owner_drop"),
            use_tta4=bool(eo_cfg.get("use_tta4", True)),
            shift_xy=tuple(eo_cfg.get("shift_xy", [0.5, 0.5])),
            close_consensus=eo_cfg.get("close_consensus"),
            dense_consensus=eo_cfg.get("dense_consensus"),
            eo_expand=float(eo_cfg.get("eo_expand", 0.0)),
            eo_expand_seam_safe=bool(eo_cfg.get("eo_expand_seam_safe", False)),
            eo_expand_seam_tol=float(eo_cfg.get("eo_expand_seam_tol", 1.2)),
            eo_fill_holes_cfg=eo_cfg.get("eo_fill_holes"),
            eo_normal_nms_cfg=nms_cfg,
            eo_nms_modality=str(eo_cfg.get("eo_nms_modality", "IR")),
            dense_corner_dirs=(
                [resolve_repo_path(p) for p in eo_cfg["dense_corner_dirs"]]
                if eo_cfg.get("dense_corner_dirs")
                else None
            ),
            root=TEST_ROOT,
        )
        if nms_cfg and "eo_normal_nms" not in eo_st:
            eo_st["eo_normal_nms"] = apply_eo_normal_nms(
                eo_fused,
                iou_min=float(nms_cfg["iou_min"]),
                cover_min=float(nms_cfg["cover_min"]),
            )
        eo_mode = eo_cfg.get("eo_mode", "replace")
        min_iou_eo = float(eo_cfg.get("transfer_min_iou", 0.50))
        if eo_mode == "replace":
            cm = cfb = 0
            before_close = sum(len(pred[k]) for k in groups["eo_close"])
            before_dense = sum(len(pred[k]) for k in groups["eo_dense"])
            for k in groups["eo_close"] + groups["eo_dense"]:
                upd, m, fb = _transfer_anomalies_to_new_boxes(
                    eo_fused[k], pred[k], "crack", min_iou=min_iou_eo
                )
                pred[k] = upd
                cm += m
                cfb += fb
            eo_st["eo_replace"] = {
                "close_before": before_close,
                "close_after": sum(len(pred[k]) for k in groups["eo_close"]),
                "dense_before": before_dense,
                "dense_after": sum(len(pred[k]) for k in groups["eo_dense"]),
                "cracks_matched": cm,
                "cracks_fallback": cfb,
            }
        else:
            tot = matched = 0
            for k in groups["eo_close"] + groups["eo_dense"]:
                tot += len(pred[k])
                upd, m, _ = transfer_geometry(pred[k], eo_fused[k], min_iou=min_iou_eo)
                pred[k] = upd
                matched += m
            eo_st["eo_transfer"] = {"total": tot, "matched": matched}
        cr_cons_cfg = cfg.get("eo_dense_crack_consensus")
        if cr_cons_cfg:
            eo_st["eo_dense_crack_consensus"] = _apply_eo_dense_crack_consensus(
                pred, groups["eo_dense"], cr_cons_cfg
            )
        cr_close_cfg = cfg.get("eo_close_crack_consensus")
        if cr_close_cfg:
            eo_st["eo_close_crack_consensus"] = _apply_eo_close_crack_consensus(
                pred, groups["eo_close"], cr_close_cfg, root=TEST_ROOT
            )
        pent_cfg = cfg.get("border_pentagons")
        if pent_cfg and pent_cfg.get("eo_close", True):
            eo_st["eo_border_pentagons"] = _apply_border_pentagons(
                pred, groups["eo_close"], 0.5, pent_cfg, root=TEST_ROOT
            )
        stats["routed_eo_tta4"] = eo_st

    # 2b. Optional surgical EO dense merged-box split (OOF-verified local-KNN + RGB guard)
    split_cfg = cfg.get("eo_dense_split_local_merged")
    if split_cfg and split_cfg.get("enabled", True):
        stats["eo_dense_split_local_merged"] = _apply_eo_dense_split_local_merged(
            pred, groups["eo_dense"], split_cfg, root=TEST_ROOT
        )

    # 3. Exact geometric [0, W] x [0, H] bounds clip
    if cfg.get("clip_bounds", True):
        stats["clip_bounds"] = clip_submission_bounds(pred, TEST_ROOT)

    # 4. Canonicalize & write JSON
    pred = _canonicalize(pred)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")

    # 5. Mandatory official check
    chk_ok, chk_out = official_check(out_path)
    if not chk_ok:
        raise RuntimeError(f"Official checker FAILED:\n{chk_out}")

    counts: dict[str, int] = {}
    for objs in pred.values():
        for o in objs:
            counts[o["label"]] = counts.get(o["label"], 0) + 1

    manifest = {
        "config_path": str(cfg_path),
        "config_sha256": _sha256(cfg_path),
        "v31_config": cfg,
        "v31_stats": stats,
        "base_info": base_info,
        "objects": sum(counts.values()),
        "labels": dict(sorted(counts.items())),
        "submission_sha256": _sha256(out_path),
        "official_checker_sha256": _sha256(OFFICIAL_CHECKER),
        "official_check_passed": True,
        "official_check_output": chk_out,
        "provenance": provenance(),
    }
    man_path = out_path.parent / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {out_path} ({manifest['objects']} objs, labels={manifest['labels']})")
    print(f"SHA256: {manifest['submission_sha256']}")
    print(chk_out.strip())
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-sub", type=Path, default=None)
    args = ap.parse_args()
    build_v31(
        resolve_repo_path(args.config),
        resolve_repo_path(args.out),
        base_sub_path=resolve_repo_path(args.base_sub) if args.base_sub else None,
    )


if __name__ == "__main__":
    main()

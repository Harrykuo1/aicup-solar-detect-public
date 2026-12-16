"""Routed 150-epoch multi-model + 4-way flip TTA (shift=0.5, 0.5) geometry fusion for v3.1.x.

Key OOF-verified routing rules:
- Colour IR (200 imgs): fuse ONLY the smock_b 150ep family x 4-way TTA (avoids -0.003 grey-model drag),
  followed by close_seams + ir_colour_sides (push_to_black) + clip_bounds.
- Grey Close IR (421 imgs) & Grey Far IR (75 imgs): fuse full 150ep IR ensemble (+ irfar1280 /
  smockl_ir1280 on Far IR) x 4-way TTA (0.5, 0.5), followed by clip_bounds.
- Close EO (<40 panels, 421 imgs): fuse 150ep EO ensemble at 1280px x 4-way TTA (0.5, 0.5).
- Dense / Far EO (>=40 panels, 275 imgs = 200 Colour EO + 75 Far EO): fuse 150ep EO ensemble at
  1920px x 4-way TTA (0.5, 0.5) with ZERO 60ep-1280 drag, followed by eo_border_snap + clip_bounds.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image

from solar.data import DATA, REPO
from solar.evaluate import to_polygon
from solar.fusion import fuse
from solar.masksnap import load_mask, snap_image
from solar.postprocess import nms_normals, sample_style, select_all
from solar.seams import (
    bisect_same_class_overlaps,
    close_seams,
    push_to_black,
    push_to_black_oblique,
)
from solar.v2.build import eo_border_snap
from solar.v2.owner import drop_owner
from solar.v4.tta4 import VARIANTS

TEST_ROOT = DATA / "test_set"


def _shift_variant(preds: dict[str, list[dict]], variant: str, sx: float, sy: float) -> dict[str, list[dict]]:
    if variant == "orig" or (sx == 0.0 and sy == 0.0):
        return preds
    dx = -sx if variant in ("hflip", "hvflip") else 0.0
    dy = -sy if variant in ("vflip", "hvflip") else 0.0
    out: dict[str, list[dict]] = {}
    for k, objs in preds.items():
        out[k] = [
            {**o, "points": [[x + dx, y + dy] for x, y in o["points"]]}
            for o in objs
        ]
    return out


def _worker_init() -> None:
    import gc

    import cv2

    gc.disable()  # a collection in a forked worker copies the parent's predictions (2 GB each)
    cv2.setNumThreads(1)


def _prep_one(task):
    key, objs, root_str, reach, min_iou, labels, fit_edges, skip_colour, offset_override = task
    offset = (
        float(offset_override)
        if offset_override is not None
        else (0.5 if key.split("/")[1] == "EO" else 0.0)
    )
    snapped, _ = snap_image(
        Path(root_str) / key,
        objs,
        reach=reach,
        min_iou=min_iou,
        offset=offset,
        skip_colour=skip_colour,
        labels=labels,
    )
    return key, sample_style(snapped, fit_edges=fit_edges)


def load_and_prepare_variants(
    tta_dir: Path,
    keys: list[str],
    modality: str,
    *,
    variants: tuple[str, ...] = VARIANTS,
    shift_xy: tuple[float, float] = (0.5, 0.5),
    normal_t: float = 0.5,
    anomaly_t: float = 0.03,
    reach: float = 6.0,
    min_iou: float = 0.7,
    root: Path = TEST_ROOT,
    skip_colour: bool = False,
    fit_edges: bool = True,
    workers: int | None = None,
    offset_by_key: dict[str, float] | None = None,
) -> dict[str, dict[str, list[dict]]]:
    """Load raw TTA4 JSONs from `tta_dir`, apply shift_xy, select, snap, and fit_edges."""
    anom = "crack" if modality == "EO" else "hotspot"
    labels = ("solar_panel", anom)
    sx, sy = shift_xy
    prepared: dict[str, dict[str, list[dict]]] = {}
    max_w = workers or min(8, os.cpu_count() or 1)
    root_str = str(root)
    with ProcessPoolExecutor(max_w, initializer=_worker_init) as ex:
        for v in variants:
            p = tta_dir / f"{v}.json"
            raw_all = json.loads(p.read_text("utf-8"))
            sub = {k: raw_all.get(k, []) for k in keys}
            del raw_all
            shifted = _shift_variant(sub, v, sx, sy)
            sel = select_all(
                shifted, thresholds={"solar_panel": normal_t, anom: anomaly_t}, mode="quad"
            )
            tasks = [
                (
                    k,
                    sel[k],
                    root_str,
                    reach,
                    min_iou,
                    labels,
                    fit_edges,
                    skip_colour,
                    offset_by_key.get(k) if offset_by_key else None,
                )
                for k in keys
            ]
            prepared[v] = dict(ex.map(_prep_one, tasks, chunksize=8))
    print(f"[tta4_fusion] prepared {tta_dir.parent.name}/{tta_dir.name} ({len(keys)} imgs x {len(variants)})", flush=True)
    return prepared


def clip_polygon_bounds(pts: list[list[float]], width: float, height: float) -> list[list[float]]:
    """Clip polygon geometrically to [0, width] x [0, height] (preserves exact border pentagons)."""
    p = np.asarray(pts, float)
    if (
        p[:, 0].min() >= 0.0
        and p[:, 0].max() <= width
        and p[:, 1].min() >= 0.0
        and p[:, 1].max() <= height
    ):
        return pts
    poly = shapely.Polygon(p).buffer(0)
    frame = shapely.box(0.0, 0.0, width, height)
    inter = poly.intersection(frame)
    if inter.geom_type == "MultiPolygon":
        inter = max(inter.geoms, key=lambda g: g.area)
    if inter.geom_type != "Polygon" or inter.area <= 0:
        return [
            [float(np.clip(x, 0.0, width)), float(np.clip(y, 0.0, height))]
            for x, y in pts
        ]
    coords = list(inter.exterior.coords)[:-1]
    if len(coords) > 12:
        coords = list(inter.simplify(0.25, preserve_topology=True).exterior.coords)[:-1]
    return [[float(x), float(y)] for x, y in coords]


def clip_submission_bounds(pred: dict[str, list[dict]], root: Path = TEST_ROOT) -> dict:
    """Clip any out-of-bounds vertices to [0, W] x [0, H] across all images in place."""
    clipped = 0
    for k in sorted(pred):
        objs = pred[k]
        if not objs:
            continue
        with Image.open(root / k) as im:
            w, h = float(im.width), float(im.height)
        for o in objs:
            new_pts = clip_polygon_bounds(o["points"], w, h)
            if new_pts != o["points"]:
                o["points"] = new_pts
                clipped += 1
    return {"clipped_polygons": clipped}


def transfer_geometry_1to1(
    base_objs: list[dict],
    cand_objs: list[dict],
    min_iou: float = 0.5,
) -> tuple[list[dict], int, list[float]]:
    """Transfer updated polygon geometry 1-to-1 by greedy IoU onto base_objs (labels/reasons untouched)."""
    if not base_objs or not cand_objs:
        return [dict(o) for o in base_objs], 0, []
    sh_a = [shapely.Polygon(o["points"]).buffer(0) for o in base_objs]
    sh_b = [shapely.Polygon(o["points"]).buffer(0) for o in cand_objs]
    pairs: list[tuple[float, int, int]] = []
    for i, pa in enumerate(sh_a):
        if pa.area <= 0:
            continue
        for j, pb in enumerate(sh_b):
            if pb.area <= 0 or not pa.intersects(pb):
                continue
            inter = pa.intersection(pb).area
            u = pa.union(pb).area
            iou = inter / u if u > 0 else 0.0
            if iou >= min_iou:
                pairs.append((iou, i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_a: set[int] = set()
    used_b: set[int] = set()
    out = [dict(o) for o in base_objs]
    moves: list[float] = []
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        old_p = np.asarray(base_objs[i]["points"], float)
        new_p = np.asarray(cand_objs[j]["points"], float)
        if len(old_p) == len(new_p):
            moves.append(float(np.linalg.norm(new_p - old_p, axis=1).max()))
        out[i] = {**base_objs[i], "points": cand_objs[j]["points"]}
    return out, len(used_a), moves


def consensus_fuse(
    primary: list[dict],
    others: list[list[dict]],
    *,
    k_drop: int = -1,
    k_add: int = 9999,
    min_iou: float = 0.5,
    corner_iou: float = 0.7,
    add_iou: float = 0.5,
    overlap_iou: float = 0.35,
    stat: str = "median",
    corner_indices: set[int] | None = None,
    primary_in_corners: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    """Multi-model + TTA4 consensus voting (OOF-verified across EO +0.00145, Colour IR +0.00093,
    Grey IR +0.00056): prunes orphan primary boxes with <= k_drop supporting passes, refines corners
    of kept boxes with matches >= corner_iou, and adds unmatched clusters with >= k_add distinct votes.
    When `corner_indices` is provided, ALL passes vote on survival/addition while ONLY high-res passes
    in `corner_indices` (plus primary if `primary_in_corners`) determine the median polygon vertices.
    """
    other_polys = [[(o, to_polygon(o["points"])) for o in objs] for objs in others]
    used = [[False] * len(objs) for objs in others]
    kept: list[dict] = []
    kept_polys = []
    pruned = 0

    for p in primary:
        q0 = np.asarray(p["points"], float)
        g0 = to_polygon(p["points"])
        stack_all = [q0]
        stack_hi = [q0] if (corner_indices is None or primary_in_corners) else []
        votes = 0
        if g0 is not None and len(q0) == 4:
            for m_i, polys in enumerate(other_polys):
                best_j, best_iou = -1, min_iou
                for j, (o, g) in enumerate(polys):
                    if g is None or len(o["points"]) != 4 or not g.intersects(g0):
                        continue
                    inter = g.intersection(g0).area
                    iou = inter / (g.area + g0.area - inter)
                    if iou >= best_iou:
                        best_j, best_iou = j, iou
                if best_j >= 0:
                    votes += 1
                    used[m_i][best_j] = True
                    if best_iou >= corner_iou:
                        best = np.asarray(polys[best_j][0]["points"], float)
                        shift = min(
                            range(4), key=lambda s: np.linalg.norm(np.roll(best, -s, axis=0) - q0)
                        )
                        aligned = np.roll(best, -shift, axis=0)
                        stack_all.append(aligned)
                        if corner_indices is None or m_i in corner_indices:
                            stack_hi.append(aligned)
        if votes > k_drop:
            use_stack = stack_hi if stack_hi else stack_all
            corners = np.median(use_stack, axis=0) if stat == "median" else np.mean(use_stack, axis=0)
            kept.append({**p, "points": corners.tolist()})
            kept_polys.append(to_polygon(corners.tolist()))
        else:
            pruned += 1

    added = 0
    if k_add <= len(others):
        unmatched = []
        for m_i, polys in enumerate(other_polys):
            for j, (o, g) in enumerate(polys):
                if not used[m_i][j] and g is not None and len(o["points"]) == 4:
                    unmatched.append((m_i, np.asarray(o["points"], float), g))
        taken = [False] * len(unmatched)
        for a in range(len(unmatched)):
            if taken[a]:
                continue
            m_a, q_a, g_a = unmatched[a]
            taken[a] = True
            seen_m = {m_a}
            stack_all = [q_a]
            stack_hi = [q_a] if (corner_indices is None or m_a in corner_indices) else []
            for b in range(a + 1, len(unmatched)):
                if taken[b]:
                    continue
                m_b, q_b, g_b = unmatched[b]
                if m_b in seen_m or not g_a.intersects(g_b):
                    continue
                inter = g_a.intersection(g_b).area
                iou = inter / (g_a.area + g_b.area - inter)
                if iou >= add_iou:
                    taken[b] = True
                    seen_m.add(m_b)
                    shift = min(
                        range(4), key=lambda s: np.linalg.norm(np.roll(q_b, -s, axis=0) - q_a)
                    )
                    aligned = np.roll(q_b, -shift, axis=0)
                    stack_all.append(aligned)
                    if corner_indices is None or m_b in corner_indices:
                        stack_hi.append(aligned)
            if len(seen_m) >= k_add:
                use_stack = stack_hi if stack_hi else stack_all
                corners = (
                    np.median(use_stack, axis=0) if stat == "median" else np.mean(use_stack, axis=0)
                )
                g_new = to_polygon(corners.tolist())
                if g_new is None:
                    continue
                overlap = False
                for g_k in kept_polys:
                    if g_k is not None and g_new.intersects(g_k):
                        inter = g_new.intersection(g_k).area
                        if inter / (g_new.area + g_k.area - inter) >= overlap_iou:
                            overlap = True
                            break
                if not overlap:
                    kept.append({"label": "solar_panel", "points": corners.tolist()})
                    kept_polys.append(g_new)
                    added += 1

    return kept, {"pruned": pruned, "added": added}


def _fuse_with_cfg(
    primary: list[dict],
    others: list[list[dict]],
    consensus_cfg: dict | None,
    *,
    corner_indices: set[int] | None = None,
    primary_in_corners: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    if not consensus_cfg:
        if corner_indices is None:
            fused, _ = fuse(primary, others, "median")
            return fused, {"pruned": 0, "added": 0}
        return consensus_fuse(
            primary,
            others,
            k_drop=-1,
            k_add=9999,
            corner_indices=corner_indices,
            primary_in_corners=primary_in_corners,
        )
    n_other = len(others)
    k_drop = int(consensus_cfg["k_drop"]) if "k_drop" in consensus_cfg else (
        round(n_other * float(consensus_cfg["drop_frac"]))
        if "drop_frac" in consensus_cfg
        else -1
    )
    k_add = int(consensus_cfg["k_add"]) if "k_add" in consensus_cfg else (
        round(n_other * float(consensus_cfg["add_frac"]))
        if "add_frac" in consensus_cfg
        else 9999
    )
    return consensus_fuse(
        primary,
        others,
        k_drop=k_drop,
        k_add=k_add,
        min_iou=float(consensus_cfg.get("min_iou", 0.5)),
        corner_iou=float(consensus_cfg.get("corner_iou", 0.7)),
        add_iou=float(consensus_cfg.get("add_iou", 0.5)),
        overlap_iou=float(consensus_cfg.get("overlap_iou", 0.35)),
        corner_indices=corner_indices,
        primary_in_corners=primary_in_corners,
    )


def build_routed_ir_geometry(
    keys_colour: list[str],
    keys_grey_close: list[str],
    keys_grey_far: list[str],
    *,
    colour_primary_dir: Path,
    colour_member_dirs: list[Path],
    grey_primary_dir: Path,
    grey_member_dirs: list[Path],
    far_extra_dirs: list[Path],
    far_primary_dir: Path | None = None,
    ir_colour_sides: dict[str, float] | None = None,
    apply_close_seams: bool = True,
    use_tta4: bool = True,
    shift_xy: tuple[float, float] = (0.5, 0.5),
    colour_consensus: dict | None = None,
    grey_consensus: dict | None = None,
    far_consensus: dict | None = None,
    far_use_grey_members: bool = True,
    grey_close_offset: float = 0.0,
    grey_close_4side: list[float] | None = None,
    colour_h_seam_bias: float = 0.0,
    colour_oblique_push: bool = False,
    colour_bisect_overlaps: bool = False,
    colour_corner_dirs: list[Path] | None = None,
    grey_corner_dirs: list[Path] | None = None,
    far_corner_dirs: list[Path] | None = None,
    root: Path = TEST_ROOT,
) -> tuple[dict[str, list[dict]], dict]:
    """Build fused IR polygon geometry with separate Colour / Grey-Close / Grey-Far routing."""
    variants = VARIANTS if use_tta4 else ("orig",)
    out: dict[str, list[dict]] = {}
    stats: dict = {"colour": {}, "grey_close": {}, "grey_far": {}}

    # 1. Colour IR: pure smock_b family!
    if keys_colour:
        prim_v = load_and_prepare_variants(
            colour_primary_dir, keys_colour, "IR", variants=variants, shift_xy=shift_xy, root=root
        )
        raw_prim = json.loads((colour_primary_dir / "orig.json").read_text("utf-8"))
        base = {k: prim_v["orig"][k] for k in keys_colour}
        nms_normals(base, {k: raw_prim.get(k, []) for k in keys_colour}, 0.3, prefer="size")
        others_list = [prim_v[v] for v in variants[1:]]
        other_src_dirs = [colour_primary_dir.resolve()] * len(variants[1:])
        for md in colour_member_dirs:
            mv = load_and_prepare_variants(
                md, keys_colour, "IR", variants=variants, shift_xy=shift_xy, root=root
            )
            others_list.extend(mv[v] for v in variants)
            other_src_dirs.extend([md.resolve()] * len(variants))
        c_corner_idx = None
        c_prim_hi = True
        if colour_corner_dirs:
            c_hi_set = {d.resolve() for d in colour_corner_dirs}
            c_corner_idx = {i for i, d in enumerate(other_src_dirs) if d in c_hi_set}
            c_prim_hi = colour_primary_dir.resolve() in c_hi_set
        c_pruned = c_added = 0
        for k in keys_colour:
            fused, cst = _fuse_with_cfg(
                base[k],
                [o[k] for o in others_list],
                colour_consensus,
                corner_indices=c_corner_idx,
                primary_in_corners=c_prim_hi,
            )
            c_pruned += cst["pruned"]
            c_added += cst["added"]
            if apply_close_seams or ir_colour_sides:
                nonblack, _ = load_mask(root / k)
                if apply_close_seams:
                    fused, _ = close_seams(fused, nonblack, h_seam_bias=colour_h_seam_bias)
                if ir_colour_sides:
                    if colour_oblique_push:
                        fused, _ = push_to_black_oblique(fused, nonblack, targets=ir_colour_sides)
                    else:
                        fused, _ = push_to_black(fused, nonblack, targets=ir_colour_sides)
            if colour_bisect_overlaps:
                fused, _ = bisect_same_class_overlaps(fused)
            out[k] = fused
        stats["colour"] = {
            "imgs": len(keys_colour),
            "passes": 1 + len(others_list),
            "pruned": c_pruned,
            "added": c_added,
        }

    # 2. Grey Close + Grey Far IR: full 150ep ensemble (+ far_extra_dirs on Far IR!)
    keys_grey = sorted(set(keys_grey_close) | set(keys_grey_far))
    if keys_grey:
        grey_off_map = (
            {k: grey_close_offset for k in keys_grey_close}
            if (grey_close_offset != 0.0 and not grey_close_4side)
            else None
        )
        prim_v = load_and_prepare_variants(
            grey_primary_dir,
            keys_grey,
            "IR",
            variants=variants,
            shift_xy=shift_xy,
            root=root,
            offset_by_key=grey_off_map,
        )
        raw_prim = json.loads((grey_primary_dir / "orig.json").read_text("utf-8"))
        base = {k: prim_v["orig"][k] for k in keys_grey}
        nms_normals(base, {k: raw_prim.get(k, []) for k in keys_grey}, 0.3, prefer="size")
        others_grey = [prim_v[v] for v in variants[1:]]
        grey_src_dirs = [grey_primary_dir.resolve()] * len(variants[1:])
        for md in grey_member_dirs:
            mv = load_and_prepare_variants(
                md,
                keys_grey,
                "IR",
                variants=variants,
                shift_xy=shift_xy,
                root=root,
                offset_by_key=grey_off_map,
            )
            others_grey.extend(mv[v] for v in variants)
            grey_src_dirs.extend([md.resolve()] * len(variants))
        others_far_extra = []
        far_extra_src_dirs: list[Path] = []
        far_base = None
        if keys_grey_far:
            if far_primary_dir is not None:
                fp_v = load_and_prepare_variants(
                    far_primary_dir,
                    keys_grey_far,
                    "IR",
                    variants=variants,
                    shift_xy=shift_xy,
                    root=root,
                )
                raw_fp = json.loads((far_primary_dir / "orig.json").read_text("utf-8"))
                far_base = {k: fp_v["orig"][k] for k in keys_grey_far}
                nms_normals(
                    far_base, {k: raw_fp.get(k, []) for k in keys_grey_far}, 0.3, prefer="size"
                )
                others_far_extra.extend(fp_v[v] for v in variants[1:])
                far_extra_src_dirs.extend([far_primary_dir.resolve()] * len(variants[1:]))
                if far_use_grey_members:
                    others_far_extra.append(prim_v["orig"])
                    far_extra_src_dirs.append(grey_primary_dir.resolve())
            for md in far_extra_dirs:
                mv = load_and_prepare_variants(
                    md, keys_grey_far, "IR", variants=variants, shift_xy=shift_xy, root=root
                )
                others_far_extra.extend(mv[v] for v in variants)
                far_extra_src_dirs.extend([md.resolve()] * len(variants))
        g_corner_idx = None
        g_prim_hi = True
        if grey_corner_dirs:
            g_hi_set = {d.resolve() for d in grey_corner_dirs}
            g_corner_idx = {i for i, d in enumerate(grey_src_dirs) if d in g_hi_set}
            g_prim_hi = grey_primary_dir.resolve() in g_hi_set
        f_corner_idx = None
        f_prim_hi = True
        if far_corner_dirs:
            f_hi_set = {d.resolve() for d in far_corner_dirs}
            f_src_all = (grey_src_dirs if far_use_grey_members else []) + far_extra_src_dirs
            f_corner_idx = {i for i, d in enumerate(f_src_all) if d in f_hi_set}
            f_prim_dir = far_primary_dir if far_primary_dir is not None else grey_primary_dir
            f_prim_hi = f_prim_dir.resolve() in f_hi_set
        far_set = set(keys_grey_far)
        gc_pruned = gc_added = gf_pruned = gf_added = 0
        for k in keys_grey:
            o_list = [o[k] for o in others_grey]
            if k in far_set:
                f_list = (o_list if far_use_grey_members else []) + [
                    o[k] for o in others_far_extra
                ]
                b_k = far_base[k] if far_base is not None else base[k]
                fused, cst = _fuse_with_cfg(
                    b_k,
                    f_list,
                    far_consensus,
                    corner_indices=f_corner_idx,
                    primary_in_corners=f_prim_hi,
                )
                gf_pruned += cst["pruned"]
                gf_added += cst["added"]
            else:
                fused, cst = _fuse_with_cfg(
                    base[k],
                    o_list,
                    grey_consensus,
                    corner_indices=g_corner_idx,
                    primary_in_corners=g_prim_hi,
                )
                gc_pruned += cst["pruned"]
                gc_added += cst["added"]
                if grey_close_4side is not None and len(grey_close_4side) == 4:
                    dl, dr, dt, db = (float(v) for v in grey_close_4side)
                    shifted = []
                    for o in fused:
                        pts = np.asarray(o["points"], float).copy()
                        cx, cy = pts.mean(0)
                        pts[:, 0] = np.where(pts[:, 0] < cx, pts[:, 0] + dl, pts[:, 0] + dr)
                        pts[:, 1] = np.where(pts[:, 1] < cy, pts[:, 1] + dt, pts[:, 1] + db)
                        shifted.append({**o, "points": pts.tolist()})
                    fused = shifted
            out[k] = fused
        stats["grey_close"] = {
            "imgs": len(keys_grey_close),
            "passes": 1 + len(others_grey),
            "pruned": gc_pruned,
            "added": gc_added,
        }
        stats["grey_far"] = {
            "imgs": len(keys_grey_far),
            "passes": 1 + (len(others_grey) if far_use_grey_members else 0) + len(others_far_extra),
            "pruned": gf_pruned,
            "added": gf_added,
        }

    return out, stats


def _fill_eo_nonblack_holes(
    objs_by_key: dict[str, list[dict]],
    keys: list[str],
    root: Path,
    *,
    min_area_ratio: float = 0.45,
    split_ratio: float = 1.50,
    morph_k: int = 5,
) -> dict[str, int]:
    """Recover missed panels whose exact outlines exist as uncovered non-black mask holes."""
    holes_found = panels_added = 0
    ker = np.ones((morph_k, morph_k), np.uint8)
    for k in keys:
        objs = objs_by_key.get(k, [])
        if not objs:
            continue
        nb, _ = load_mask(root / k)
        h, w = nb.shape
        cov = np.zeros((h, w), dtype=np.uint8)
        areas, ws, hs = [], [], []
        for o in objs:
            pts = np.round(np.asarray(o["points"], float)).astype(np.int32)
            cv2.fillPoly(cov, [pts], 1)
            areas.append(cv2.contourArea(pts))
            ws.append(float(pts[:, 0].max() - pts[:, 0].min()))
            hs.append(float(pts[:, 1].max() - pts[:, 1].min()))
        med_a = float(np.median(areas))
        med_w = max(float(np.median(ws)), 1.0)
        med_h = max(float(np.median(hs)), 1.0)
        if med_a <= 10.0:
            continue
        uncov = ((nb > 0) & (cov == 0)).astype(np.uint8)
        uncov_c = cv2.morphologyEx(uncov, cv2.MORPH_OPEN, ker)
        num, _lbl, stats, _ = cv2.connectedComponentsWithStats(uncov_c)
        added_here = []
        for c in range(1, num):
            area = int(stats[c, cv2.CC_STAT_AREA])
            ratio = area / med_a
            if ratio < min_area_ratio:
                continue
            holes_found += 1
            # Recover full un-opened mask within dilated bbox of this component for tight corners!
            x0 = max(0, int(stats[c, cv2.CC_STAT_LEFT]) - morph_k)
            y0 = max(0, int(stats[c, cv2.CC_STAT_TOP]) - morph_k)
            x1 = min(w, int(stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH]) + morph_k)
            y1 = min(h, int(stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT]) + morph_k)
            ys, xs = np.nonzero(uncov[y0:y1, x0:x1])
            if len(xs) < 10:
                continue
            bx0, bx1 = float(x0 + xs.min()), float(x0 + xs.max())
            by0, by1 = float(y0 + ys.min()), float(y0 + ys.max())
            bw, bh = bx1 - bx0, by1 - by0
            if ratio >= split_ratio:
                # Split along the axis that is multiple of median panel size
                n_split = max(2, round(ratio))
                if (bh / med_h) >= (bw / med_w):
                    edges = np.linspace(by0, by1, n_split + 1)
                    for s_i in range(n_split):
                        ya, yb = float(edges[s_i]), float(edges[s_i + 1])
                        added_here.append(
                            {
                                "label": "solar_panel",
                                "points": [[bx0, ya], [bx1, ya], [bx1, yb], [bx0, yb]],
                            }
                        )
                else:
                    edges = np.linspace(bx0, bx1, n_split + 1)
                    for s_i in range(n_split):
                        xa, xb = float(edges[s_i]), float(edges[s_i + 1])
                        added_here.append(
                            {
                                "label": "solar_panel",
                                "points": [[xa, by0], [xb, by0], [xb, by1], [xa, by1]],
                            }
                        )
            else:
                added_here.append(
                    {
                        "label": "solar_panel",
                        "points": [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]],
                    }
                )
        if added_here:
            objs_by_key[k] = objs + added_here
            panels_added += len(added_here)
    return {"holes_found": holes_found, "panels_added": panels_added}


def build_routed_eo_geometry(
    keys_close: list[str],
    keys_dense: list[str],
    *,
    close_primary_dir: Path,
    close_member_dirs: list[Path],
    dense_primary_dir: Path,
    dense_member_dirs: list[Path],
    eo_owner_drop_cfg: dict | None = None,
    use_tta4: bool = True,
    shift_xy: tuple[float, float] = (0.5, 0.5),
    close_consensus: dict | None = None,
    dense_consensus: dict | None = None,
    eo_expand: float = 0.0,
    eo_expand_seam_safe: bool = False,
    eo_expand_seam_tol: float = 1.2,
    eo_fill_holes_cfg: dict | None = None,
    eo_normal_nms_cfg: dict | None = None,
    eo_nms_modality: str = "IR",
    dense_corner_dirs: list[Path] | None = None,
    root: Path = TEST_ROOT,
) -> tuple[dict[str, list[dict]], dict]:
    """Build fused EO polygon geometry with separate Close (1280px) vs Dense/Far (1920px+) routing."""
    variants = VARIANTS if use_tta4 else ("orig",)
    out: dict[str, list[dict]] = {}
    stats: dict = {}

    for group_name, keys, prim_dir, mem_dirs, cons_cfg, c_dirs in (
        ("close_1280", keys_close, close_primary_dir, close_member_dirs, close_consensus, None),
        ("dense_1920", keys_dense, dense_primary_dir, dense_member_dirs, dense_consensus, dense_corner_dirs),
    ):
        if not keys:
            continue
        prim_v = load_and_prepare_variants(
            prim_dir, keys, "EO", variants=variants, shift_xy=shift_xy, root=root
        )
        raw_prim = json.loads((prim_dir / "orig.json").read_text("utf-8"))
        base = {k: prim_v["orig"][k] for k in keys}
        others_list = [prim_v[v] for v in variants[1:]]
        other_src_dirs = [prim_dir.resolve()] * len(variants[1:])
        for md in mem_dirs:
            mv = load_and_prepare_variants(
                md, keys, "EO", variants=variants, shift_xy=shift_xy, root=root
            )
            others_list.extend(mv[v] for v in variants)
            other_src_dirs.extend([md.resolve()] * len(variants))
        e_corner_idx = None
        e_prim_hi = True
        if c_dirs:
            e_hi_set = {d.resolve() for d in c_dirs}
            e_corner_idx = {i for i, d in enumerate(other_src_dirs) if d in e_hi_set}
            e_prim_hi = prim_dir.resolve() in e_hi_set
        g_pruned = g_added = 0
        for k in keys:
            fused, cst = _fuse_with_cfg(
                base[k],
                [o[k] for o in others_list],
                cons_cfg,
                corner_indices=e_corner_idx,
                primary_in_corners=e_prim_hi,
            )
            g_pruned += cst["pruned"]
            g_added += cst["added"]
            out[k] = fused
        sub_out = {k: out[k] for k in keys}
        if eo_owner_drop_cfg:
            drop_owner(sub_out, eo_owner_drop_cfg)
        nms_normals(
            sub_out,
            {k: raw_prim.get(k, []) for k in keys},
            0.3,
            modality=eo_nms_modality,
            prefer="size",
        )
        for k in keys:
            out[k] = sub_out[k]
        stats[group_name] = {
            "imgs": len(keys),
            "passes": 1 + len(others_list),
            "pruned": g_pruned,
            "added": g_added,
        }

    eo_border_snap(out)
    # Run eo_normal_nms BEFORE _fill_eo_nonblack_holes so merged 2-panel boxes are pruned first
    # and the uncovered single panels they hid are cleanly recovered by hole-filling!
    if eo_normal_nms_cfg:
        from solar.v4.v3_build import apply_eo_normal_nms

        stats["eo_normal_nms"] = apply_eo_normal_nms(
            out,
            iou_min=float(eo_normal_nms_cfg["iou_min"]),
            cover_min=float(eo_normal_nms_cfg["cover_min"]),
        )
    if eo_fill_holes_cfg and keys_dense:
        stats["eo_fill_holes"] = _fill_eo_nonblack_holes(
            out,
            keys_dense,
            root,
            min_area_ratio=float(eo_fill_holes_cfg.get("min_area_ratio", 0.45)),
            split_ratio=float(eo_fill_holes_cfg.get("split_ratio", 1.50)),
            morph_k=int(eo_fill_holes_cfg.get("morph_k", 5)),
        )
    if eo_expand != 0.0:
        if eo_expand_seam_safe:
            from shapely.geometry import Point

            for k, objs in out.items():
                if not objs:
                    continue
                polys = [to_polygon(o["points"]) for o in objs]
                tree = shapely.STRtree([p if p is not None else shapely.Polygon() for p in polys])
                expanded = []
                for idx_i, o in enumerate(objs):
                    pts = np.asarray(o["points"], float).copy()
                    pi = polys[idx_i]
                    if pi is None or len(pts) != 4:
                        expanded.append(dict(o))
                        continue
                    nb_polys = [
                        polys[int(j)]
                        for j in tree.query(pi.buffer(eo_expand_seam_tol + 0.5))
                        if int(j) != idx_i and polys[int(j)] is not None
                    ]
                    cx, cy = pts.mean(0)
                    x_left = pts[:, 0] < cx
                    y_top = pts[:, 1] < cy

                    def _side_free(mask: np.ndarray, _pts=pts, _nbs=nb_polys) -> bool:
                        if not mask.any() or not _nbs:
                            return True
                        mp = _pts[mask].mean(0)
                        pt_g = Point(float(mp[0]), float(mp[1]))
                        return all(pt_g.distance(nb) > eo_expand_seam_tol for nb in _nbs)

                    dl = -eo_expand if _side_free(x_left) else 0.0
                    dr = +eo_expand if _side_free(~x_left) else 0.0
                    dt = -eo_expand if _side_free(y_top) else 0.0
                    db = +eo_expand if _side_free(~y_top) else 0.0
                    pts[:, 0] = np.where(x_left, pts[:, 0] + dl, pts[:, 0] + dr)
                    pts[:, 1] = np.where(y_top, pts[:, 1] + dt, pts[:, 1] + db)
                    expanded.append({**o, "points": pts.tolist()})
                out[k] = expanded
            stats["eo_expand"] = {"delta": eo_expand, "seam_safe": True, "tol": eo_expand_seam_tol}
        else:
            for k, objs in out.items():
                expanded = []
                for o in objs:
                    pts = np.asarray(o["points"], float).copy()
                    cx, cy = pts.mean(0)
                    pts[:, 0] = np.where(pts[:, 0] < cx, pts[:, 0] - eo_expand, pts[:, 0] + eo_expand)
                    pts[:, 1] = np.where(pts[:, 1] < cy, pts[:, 1] - eo_expand, pts[:, 1] + eo_expand)
                    expanded.append({**o, "points": pts.tolist()})
                out[k] = expanded
            stats["eo_expand"] = eo_expand
    return out, stats


def resolve_repo_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO / path

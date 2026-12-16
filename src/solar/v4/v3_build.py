"""v3 submission builder: extends v2 cleanly without modifying any existing v2 code.

All outputs are fully reproducible from raw predictions, pass the official checker, and write
`<out>/submission.json` + `<out>/manifest.json`.

Usage:
    uv run --locked python -m solar.v4.v3_build --config configs/v3/build_v3.0.0.json --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from solar.data import DATA, REPO, TEST_DIR, split_keys
from solar.hotblob2 import hot_scores_v2
from solar.masksnap import load_mask
from solar.repro import provenance
from solar.submit import OFFICIAL_CHECKER, TEST_LIST, dump_submission, official_check
from solar.v2 import build as v2_build
from solar.v2.common_unit import NDIGITS
from solar.v2.strip import strip_panels

ROOT = DATA / "test_set"
_P1_CACHE: dict[str, object] = {}


def apply_eo_normal_nms(pred: dict, iou_min: float = 0.50, cover_min: float = 0.85) -> dict:
    """Drop duplicate/nested EO `solar_panel` boxes (never touches `crack`)."""
    images = dropped = 0
    for k in sorted(pred):
        if k.split("/")[1] != "EO" or len(pred[k]) < 2:
            continue
        objs = pred[k]
        shs, areas = [], []
        for o in objs:
            p = shapely.Polygon(o["points"])
            if not p.is_valid:
                p = p.buffer(0)
            shs.append(p)
            areas.append(float(p.area))
        med = float(np.median(areas)) if areas else 1.0
        drop: set[int] = set()
        tree = shapely.STRtree(shs)
        for i, p in enumerate(shs):
            if i in drop or objs[i]["label"] != "solar_panel":
                continue
            for j in tree.query(p, predicate="intersects"):
                if j <= i or j in drop or objs[j]["label"] != "solar_panel":
                    continue
                inter = float(p.intersection(shs[j]).area)
                u = float(p.union(shs[j]).area)
                mi = min(areas[i], areas[j])
                if (u > 0 and inter / u >= iou_min) or (mi > 0 and inter / mi >= cover_min):
                    di = abs(math.log(max(areas[i], 1.0) / max(med, 1.0)))
                    dj = abs(math.log(max(areas[j], 1.0) / max(med, 1.0)))
                    drop.add(i if di > dj else j)
                    if i in drop:
                        break
        if drop:
            pred[k] = [o for idx, o in enumerate(objs) if idx not in drop]
            images += 1
            dropped += len(drop)
    return {"images": images, "dropped": dropped}


def _score_grey_close_task(task):
    import cv2

    from solar.v2.consensus import load_p1, p1_boxes, panel_detections

    key, polys, p1_path, p1_sha, strip_cfg = task
    if p1_path not in _P1_CACHE:
        import torch

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        _P1_CACHE[p1_path] = load_p1(Path(p1_path), p1_sha)

    path = ROOT / key
    n = len(polys)
    v2 = hot_scores_v2(path, polys)
    strips = strip_panels(
        path,
        polys,
        strip_cfg["d_min"],
        strip_cfg["step_min"],
        strip_cfg["uni_min"],
        strip_cfg.get("edge_tol", 2.0),
    )
    rgb = np.asarray(Image.open(path).convert("RGB"))
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    peak_str, _ = panel_detections(grey, polys)
    boxes = p1_boxes(_P1_CACHE[p1_path], rgb, 0.05)
    shs = shapely.buffer([shapely.Polygon(q) for q in polys], 0)
    tree = shapely.STRtree(shs)
    p1 = np.zeros(n, dtype=float)
    for (x0, y0, x1, y1), conf in boxes:
        b = shapely.box(x0, y0, x1, y1)
        ids = tree.query(b.centroid, predicate="intersects")
        if len(ids) == 0:
            continue
        owners = ids[shapely.area(shapely.intersection(shs[ids], b)) >= b.area / 2]
        if len(owners) == 1 and conf > p1[owners[0]]:
            p1[owners[0]] = conf

    h, w = grey.shape
    p995 = np.full(n, np.nan)
    for i, poly in enumerate(polys):
        pts = np.asarray(poly, dtype=np.float32)
        if len(pts) < 3:
            continue
        x0, y0 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
        x1, y1 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m, [np.rint(pts - [x0, y0]).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        vals = grey[y0:y1, x0:x1][m > 0]
        vals = vals[vals > 12]
        if len(vals) >= 20:
            p995[i] = float(np.percentile(vals, 99.5))

    return key, v2, strips, peak_str, p1, p995


def apply_grey_close_v3(pred: dict, cfg: dict) -> dict:
    """Replace grey-close IR hotspot labels with the clean physical+detector rule."""
    far_min = int(cfg.get("far_min", 50))
    v2_min = float(cfg.get("v2_min", 3.0))
    v2_cap = float(cfg.get("v2_cap", 7.5))
    p1_min = float(cfg.get("p1_min", 0.25))
    peak_min = float(cfg.get("peak_min", 4.0))
    d_top2_min = float(cfg.get("d_top2_min", 25.0))
    reason = json.loads((REPO / cfg["grey_hotspot_reason"]).read_text("utf-8"))["hotspot"][0]

    # Optional extra local detector JSON ({key: [[x0,y0,x1,y1,conf_mean,conf_max], ...]})
    extra_det = None
    extra_thr = float(cfg.get("local_det_min", 0.35))
    if cfg.get("local_det_preds"):
        extra_det = json.loads((REPO / cfg["local_det_preds"]).read_text("utf-8"))

    keys = []
    tasks = []
    for k in sorted(pred):
        objs = pred[k]
        if k.split("/")[1] != "IR" or not objs or len(objs) >= far_min:
            continue
        if load_mask(ROOT / k)[1]:
            continue
        keys.append(k)
        polys = [
            [[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]]
            for o in objs
        ]
        tasks.append((k, polys, str(REPO / cfg["p1"]), cfg["p1_sha256"], cfg["strip"]))

    before_hot = sum(o["label"] == "hotspot" for k in keys for o in pred[k])
    after_hot = kept_strip = kept_local = added = dropped = 0

    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        results = list(ex.map(_score_grey_close_task, tasks, chunksize=4))

    for k, v2, strips, peak_str, p1, p995 in results:
        objs = pred[k]
        n = len(objs)
        # Optional extra local detector ownership per panel
        det_conf = np.zeros(n, dtype=float)
        if extra_det is not None and k in extra_det:
            shs = shapely.buffer([shapely.Polygon(o["points"]) for o in objs], 0)
            tree = shapely.STRtree(shs)
            for row in extra_det[k]:
                x0, y0, x1, y1, c_mean = row[:5]
                if c_mean < extra_thr or x1 <= x0 or y1 <= y0:
                    continue
                b = shapely.box(x0, y0, x1, y1)
                ids = tree.query(b.centroid, predicate="intersects")
                if len(ids) == 0:
                    continue
                owners = ids[shapely.area(shapely.intersection(shs[ids], b)) >= b.area / 2]
                if len(owners) == 1 and c_mean > det_conf[owners[0]]:
                    det_conf[owners[0]] = c_mean

        for i, o in enumerate(objs):
            was_hot = o["label"] == "hotspot"
            is_strip = bool(strips[i])
            if is_strip:
                want_hot = True
                kept_strip += 1
            elif (not np.isfinite(v2[i])) or v2[i] > v2_cap or v2[i] < v2_min:
                want_hot = False
            else:
                others_p = [p995[j] for j in range(n) if j != i and np.isfinite(p995[j])]
                d_top2 = float(p995[i] - max(others_p)) if (others_p and np.isfinite(p995[i])) else 0.0
                want_hot = bool(
                    p1[i] >= p1_min
                    or (np.isfinite(peak_str[i]) and peak_str[i] >= peak_min)
                    or d_top2 >= d_top2_min
                    or det_conf[i] >= extra_thr
                )
                if want_hot:
                    kept_local += 1

            if want_hot:
                after_hot += 1
                if not was_hot:
                    o["label"] = "hotspot"
                    o["reason"] = reason
                    added += 1
            elif was_hot:
                o["label"] = "solar_panel"
                o.pop("reason", None)
                dropped += 1

    return {
        "grey_close_images": len(keys),
        "before_hot": before_hot,
        "after_hot": after_hot,
        "kept_strip": kept_strip,
        "kept_local": kept_local,
        "added": added,
        "dropped": dropped,
    }


def apply_ir_geometry_v3(pred: dict, base_cfg: dict, fusion_cfg_path: str, min_iou: float = 0.80) -> dict:
    """Rebuild IR polygon coordinates cleanly from raw predictions using a new corner-median fusion
    config (never double-fusing!), then transfer the updated coordinates onto `pred`'s exact IR
    objects (preserving 100% of labels and reasons)."""
    from solar.fusion import fuse_modality
    from solar.postprocess import nms_normals, sample_style, select_all
    from solar.seams import close_seams, push_to_black

    th = v2_build._load(base_cfg["thresholds"])["IR"]
    raw = v2_build._load(base_cfg["predictions"]["IR"])
    sel = select_all(
        raw,
        thresholds={"solar_panel": th["normal_t"], "hotspot": th["anomaly_t"]},
        mode=th["mode"],
    )
    if base_cfg.get("ir_far"):
        far_cfg = base_cfg["ir_far"]
        far = sorted(
            k
            for k, v in sel.items()
            if len(v) >= far_cfg["min_panels"] and not load_mask(ROOT / k)[1]
        )
        other = v2_build._load(far_cfg["predictions"])
        sub_far = {k: other.get(k, []) for k in far}
        sel_far = select_all(
            sub_far,
            thresholds={"solar_panel": th["normal_t"], "hotspot": th["anomaly_t"]},
            mode=th["mode"],
        )
        raw_ir = {**raw, **sub_far}
        ir_pred = {**sel, **sel_far}
    else:
        raw_ir = raw
        ir_pred = sel

    s = {**v2_build.SNAP, **(base_cfg.get("snap") or {})}
    tasks = [(k, ir_pred[k], s["reach"], s["min_iou"], tuple(s["labels"])) for k in sorted(ir_pred)]
    with ProcessPoolExecutor() as ex:
        for k, objs, _ in ex.map(v2_build._snap, tasks, chunksize=8):
            ir_pred[k] = sample_style(objs, fit_edges=bool(base_cfg.get("fit_edges")))

    if base_cfg.get("ir_normal_nms") is not None:
        nms_normals(ir_pred, raw_ir, base_cfg["ir_normal_nms"], prefer="size")

    fusion_cfg = v2_build._load(fusion_cfg_path)
    fuse_stats = fuse_modality(
        ir_pred, fusion_cfg, th, "IR", reach=s["reach"], min_iou=s["min_iou"]
    )

    for k in sorted(ir_pred):
        if not ir_pred[k]:
            continue
        nonblack, colour = load_mask(ROOT / k)
        if not colour:
            continue
        if base_cfg.get("ir_colour_close_seams"):
            ir_pred[k], _ = close_seams(ir_pred[k], nonblack)
        if base_cfg.get("ir_colour_sides"):
            ir_pred[k], _ = push_to_black(ir_pred[k], nonblack, targets=base_cfg["ir_colour_sides"])

    # Transfer updated coordinates 1-to-1 by best IoU onto `pred`'s exact IR objects
    updated = kept = 0
    moves_all: list[float] = []
    moves_col_hot: list[float] = []
    for k in sorted(pred):
        if k.split("/")[1] != "IR" or not pred[k]:
            continue
        cands = ir_pred.get(k, [])
        if not cands:
            kept += len(pred[k])
            continue
        _, is_col = load_mask(ROOT / k)
        sh_a = [shapely.Polygon(o["points"]).buffer(0) for o in pred[k]]
        sh_b = [shapely.Polygon(o["points"]).buffer(0) for o in cands]
        pairs = []
        for i, pa in enumerate(sh_a):
            for j, pb in enumerate(sh_b):
                if not pa.intersects(pb):
                    continue
                inter = pa.intersection(pb).area
                u = pa.union(pb).area
                iou = inter / u if u > 0 else 0.0
                if iou >= min_iou:
                    pairs.append((iou, i, j))
        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        used_a: set[int] = set()
        used_b: set[int] = set()
        for _, i, j in pairs:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            old_pts = pred[k][i]["points"]
            new_pts = cands[j]["points"]
            if len(old_pts) == len(new_pts):
                dpx = float(np.linalg.norm(np.subtract(new_pts, old_pts), axis=1).max())
                moves_all.append(dpx)
                if is_col and pred[k][i]["label"] == "hotspot":
                    moves_col_hot.append(dpx)
            pred[k][i]["points"] = new_pts
            updated += 1
        kept += len(pred[k]) - len(used_a)

    return {
        "fusion_cfg": fusion_cfg_path,
        "fuse_stats": fuse_stats,
        "updated": updated,
        "kept_unmatched": kept,
        "move_median_px": round(float(np.median(moves_all)), 4) if moves_all else 0.0,
        "move_p90_px": round(float(np.percentile(moves_all, 90)), 4) if moves_all else 0.0,
        "col_hot_move_median_px": round(float(np.median(moves_col_hot)), 4) if moves_col_hot else 0.0,
        "col_hot_move_p90_px": round(float(np.percentile(moves_col_hot, 90)), 4) if moves_col_hot else 0.0,
    }


def apply_protected_colour_drop(pred: dict, cfg: dict) -> dict:
    """Scale-up of the strictly local-hotspot-protected colour drop without the 1/photo cap.

    Drops sent colour hotspots that have NO owned P1 box, finite local_peak <= peak_max,
    black_share <= black_max, an anchor hotspot (add > anchor_min) in the same photo, and
    mean(add_head, drop_head) < mean_max (keeping at least 1 hotspot per photo).
    """
    from solar.v2.consensus import KEY, _colour_keys, _evidence, head_scores

    add_model = REPO / cfg["add_model"]
    drop_model = REPO / cfg["drop_model"]
    nets = [REPO / p for p in cfg["nets"]]
    p1_path = REPO / cfg["p1"]
    p1_sha = cfg["p1_sha256"]
    p1_min_conf = float(cfg.get("p1_min_conf", 0.25))
    peak_max = float(cfg.get("peak_max", 3.0))
    black_max = float(cfg.get("black_max", 0.02))
    anchor_min = float(cfg.get("anchor_min", 0.35987906067760134))
    mean_max = float(cfg.get("mean_max", 0.42))

    # Score both linear heads on current colour outlines (runs ProcessPoolExecutor before P1 load)
    hs_stats = head_scores(pred, ROOT, add_model, drop_model, nets)
    keys = _colour_keys(pred, ROOT)
    polys = {
        k: [[[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]] for o in pred[k]]
        for k in keys
    }
    tasks = [(ROOT / k, polys[k], p1_path, p1_sha, p1_min_conf) for k in keys]
    dropped = 0
    imgs_touched = 0
    add_vals, drop_vals = [], []
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
        for k, (black, strength, owned) in zip(keys, ex.map(_evidence, tasks), strict=True):
            objs = pred[k]
            add = np.array([o.get(KEY, (math.nan, math.nan))[0] for o in objs], dtype=float)
            drop = np.array([o.get(KEY, (math.nan, math.nan))[1] for o in objs], dtype=float)
            base = np.array([o["label"] == "hotspot" for o in objs], dtype=bool)
            elig = np.asarray(black, dtype=float) <= black_max
            st = np.asarray(strength, dtype=float)
            ow = np.asarray(owned, dtype=bool)
            scored = base & elig & np.isfinite(add) & np.isfinite(drop)
            if not (scored & (add > anchor_min)).any():
                continue
            cold = np.isfinite(st) & (st <= peak_max) & (~ow)
            mean_h = 0.5 * (add + drop)
            cands = np.flatnonzero(scored & cold & (mean_h < mean_max))
            if not len(cands):
                continue
            n_hot = int(base.sum())
            if len(cands) >= n_hot:
                order = np.argsort(mean_h[cands], kind="mergesort")
                cands = cands[order[: max(0, n_hot - 1)]]
            if len(cands):
                imgs_touched += 1
                for i in cands:
                    objs[int(i)]["label"] = "solar_panel"
                    objs[int(i)].pop("reason", None)
                    add_vals.append(float(add[int(i)]))
                    drop_vals.append(float(drop[int(i)]))
                    dropped += 1
    for objs in pred.values():
        for o in objs:
            o.pop(KEY, None)
    return {
        "frames": len(keys),
        "head_scores": hs_stats,
        "dropped": dropped,
        "images_touched": imgs_touched,
        "mean_add": round(float(np.mean(add_vals)), 4) if add_vals else None,
        "mean_drop": round(float(np.mean(drop_vals)), 4) if drop_vals else None,
    }


def apply_clip_bounds(pred: dict) -> dict:
    """Geometrically clip out-of-bounds polygons to [0, W] x [0, H] (matching 0-OOB train GT)."""
    clipped_boxes = {"EO": 0, "IR": 0}
    pentagons = {"EO": 0, "IR": 0}
    for k in sorted(pred):
        mod = k.split("/")[1]
        w, h = (1920.0, 1080.0) if mod == "EO" else (640.0, 512.0)
        rect = shapely.box(0.0, 0.0, w, h)
        for o in pred[k]:
            pts = np.asarray(o["points"], dtype=float)
            if (
                pts[:, 0].min() >= 0.0
                and pts[:, 1].min() >= 0.0
                and pts[:, 0].max() <= w
                and pts[:, 1].max() <= h
            ):
                continue
            p = shapely.Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            c = p.intersection(rect)
            if c.geom_type == "MultiPolygon":
                c = max(c.geoms, key=lambda g: g.area)
            if c.geom_type != "Polygon" or c.area < 10.0:
                continue
            coords = [
                [float(np.clip(x, 0.0, w)), float(np.clip(y, 0.0, h))]
                for x, y in list(c.exterior.coords)[:-1]
            ]
            if 3 <= len(coords) <= 100:
                o["points"] = coords
                clipped_boxes[mod] += 1
                if len(coords) >= 5:
                    pentagons[mod] += 1
    return {"clipped_boxes": clipped_boxes, "pentagons": pentagons}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-sub", type=Path, default=None, help="Optional prebuilt base submission JSON (skips slow v2_build when base_config matches)")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    if (out / "submission.json").exists():
        sys.exit(f"{out / 'submission.json'} already exists")
    prov = provenance()
    if prov["dirty"] and not args.allow_dirty:
        sys.exit("refusing to build: tracked files have uncommitted changes")

    v3_cfg = json.loads(args.config.read_text("utf-8"))
    base_cfg_path = REPO / v3_cfg["base_config"]
    base_cfg = json.loads(base_cfg_path.read_text("utf-8"))
    if v3_cfg.get("ir_corner_fusion_v3"):
        base_cfg["ir_corner_median"] = v3_cfg["ir_corner_fusion_v3"]

    if args.base_sub is not None:
        if v3_cfg.get("ir_corner_fusion_v3"):
            sys.exit("--base-sub cannot be used together with ir_corner_fusion_v3")
        print(f"=== Loading prebuilt base submission ({args.base_sub}) ===", flush=True)
        pred = json.loads(args.base_sub.read_text("utf-8"))
        base_stats = {"prebuilt_base_sub": str(args.base_sub), "prebuilt_sha256": sha256(args.base_sub)}
    else:
        print(f"=== Running base v2 build ({v3_cfg['base_config']}) ===", flush=True)
        pred, base_stats = v2_build.build(base_cfg)

    v3_stats = {}
    if v3_cfg.get("eo_normal_nms"):
        c = v3_cfg["eo_normal_nms"]
        v3_stats["eo_normal_nms"] = apply_eo_normal_nms(
            pred, float(c.get("iou_min", 0.50)), float(c.get("cover_min", 0.85))
        )
        print("eo_normal_nms:", json.dumps(v3_stats["eo_normal_nms"]), flush=True)

    if v3_cfg.get("grey_close_v3"):
        v3_stats["grey_close_v3"] = apply_grey_close_v3(pred, v3_cfg["grey_close_v3"])
        print("grey_close_v3:", json.dumps(v3_stats["grey_close_v3"]), flush=True)

    if v3_cfg.get("protected_colour_drop"):
        v3_stats["protected_colour_drop"] = apply_protected_colour_drop(
            pred, v3_cfg["protected_colour_drop"]
        )
        print("protected_colour_drop:", json.dumps(v3_stats["protected_colour_drop"]), flush=True)

    if v3_cfg.get("ir_geometry_v3"):
        c = v3_cfg["ir_geometry_v3"]
        v3_stats["ir_geometry_v3"] = apply_ir_geometry_v3(
            pred, base_cfg, c["fusion_cfg"], float(c.get("min_iou", 0.80))
        )
        print("ir_geometry_v3:", json.dumps(v3_stats["ir_geometry_v3"]), flush=True)

    if v3_cfg.get("clip_bounds"):
        v3_stats["clip_bounds"] = apply_clip_bounds(pred)
        print("clip_bounds:", json.dumps(v3_stats["clip_bounds"]), flush=True)

    out.mkdir(parents=True, exist_ok=True)
    sub = out / "submission.json"
    dump_submission(pred, sub, split_keys(TEST_DIR, "test"))
    ok, check = official_check(sub)

    labels: dict[str, int] = {}
    for objs in pred.values():
        for o in objs:
            labels[o["label"]] = labels.get(o["label"], 0) + 1
    manifest = {
        "config_path": str(args.config),
        "config_sha256": sha256(args.config),
        "v3_config": v3_cfg,
        "v3_stats": v3_stats,
        "base_stats": base_stats,
        "objects": sum(labels.values()),
        "labels": dict(sorted(labels.items())),
        "submission_sha256": sha256(sub),
        "test_list_sha256": sha256(TEST_LIST),
        "official_checker_sha256": sha256(OFFICIAL_CHECKER),
        "official_check_passed": ok,
        "official_check_output": check,
        "provenance": prov,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(check, end="")
    print(f"{sub}: {manifest['objects']} objects {manifest['labels']}")
    print(f"sha256 {manifest['submission_sha256']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

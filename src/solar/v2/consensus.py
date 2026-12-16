"""The colour consensus drop.

In a colour IR photo that sends at least two hotspots, one of them with the add head's
probability above `p_max`, the hotspot the add head scores lowest goes back to a normal panel when
- both linear heads (`solar.v2.head`: the drop head and the add head) give it a probability below
  `p_max` (0.3599: the hit rate at which one removal leaves the expected total unchanged; a constant
  of the score, not a cut fitted to answers);
- its black-background share is at most `black_max` (the add head's own gate);
- it shows no local hot spot: no box of the PV-HSD-2025 authors' published YOLOv8n-P1 detector
  (full photo, confidence >= `p1_min_conf`) has at least half its area on this panel alone, and the
  panel's strongest local peak on the official grey conversion (a centre window brighter than every
  direction of two rings 0.75 and 1.25 cell pitches out, over the panel's own noise) is measured and
  at most `peak_max`;
- it is the unique lowest such hotspot of its photo (a tie changes nothing).
At most one panel per photo. Labels only; outlines, other hotspots and their sentences stay.

The heads score the outlines as they stand at the head steps (`hot_consensus_scores`, right after
`hot_head_add`: the outlines of the reference file); the rest reads the final outlines as the
file writes them (two decimals), after the reasons.
"""

import hashlib
import io
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import shapely
from PIL import Image

from solar import tiled
from solar.hotcnn import black_share
from solar.masksnap import load_mask
from solar.v2 import head as heads
from solar.v2.common_unit import NDIGITS

KEY = "_consensus"  # (add, drop) head probabilities kept on each colour object until the drop
ADDED = "_head_added"  # a colour object `hot.head_add` made a hotspot (for `trim_adds`)
_P1 = {}


# ---- local peaks (local_detector_contrast.py, equal_peak_shape.py) ----------------------
TRIGGER = 3.0
_SQUARE3 = np.ones((3, 3), dtype=np.uint8)


def _rounded(value):
    return math.floor(value + 0.5)


@lru_cache(maxsize=64)
def _rings(inner, outer):
    axis = np.arange(-outer, outer + 1)
    squared = axis[:, None] ** 2 + axis[None, :] ** 2
    near = np.abs(np.sqrt(squared) - inner) <= 0.5
    far = np.abs(np.sqrt(squared) - outer) <= 0.5
    return (near | far).astype(np.uint8)


def _erode(mask, kernel):
    return cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _board_peaks(delta, noise, x0, y0, half_width):
    active = (delta > TRIGGER * noise).astype(np.uint8)
    count, ids, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
    hits = []
    for label in range(1, count):
        left, top, width, height, _ = stats[label]
        region = np.s_[top : top + height, left : left + width]
        ys, xs = np.nonzero(ids[region] == label)
        values = delta[region][ys, xs]
        peak = int(values.max())
        xs, ys = xs[values == peak], ys[values == peak]
        nearest = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        x, y = int(x0 + left + xs[nearest]), int(y0 + top + ys[nearest])
        # 整數座標為像素中心，方窗的真實面積是 (2a + 1)² 像素。
        radius = half_width + 0.5
        hits.append(
            {
                "x": x,
                "y": y,
                "score": peak / noise,
                "radius": half_width,
                "box": [x - radius, y - radius, x + radius, y + radius],
            }
        )
    return hits


def _one_board(grey, median3, polygon, locate):
    region = _visible_mask(polygon, grey.shape)
    if region is None:
        return np.nan, []
    window, inside = region
    contours, _ = cv2.findContours(
        inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.nan, []
    # 板框已內縮一像素，短邊加回兩像素估計可見板寬。
    short = min(cv2.minAreaRect(np.concatenate(contours))[1]) + 2
    pitch = max(2, _rounded(short / 6))
    half_width = max(1, _rounded(pitch / 4))
    inner = max(2, _rounded(0.75 * pitch))
    outer = max(inner + 1, _rounded(1.25 * pitch))
    raw = grey[window]
    if min(raw.shape) <= 2 * (outer + half_width):
        return np.nan, []

    valid = (inside & (raw > 12)).astype(np.uint8)
    noise_valid = _erode(valid, _SQUARE3)
    width = 2 * half_width + 1
    footprint = noise_valid if half_width == 1 else _erode(valid, np.ones((width, width), np.uint8))
    # 影像和板框四周視為未知。距離大於外圈最遠半徑等價於整個圓盤都在安全區裡。
    dist = cv2.distanceTransform(np.pad(footprint, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]
    safe = dist > outer + 0.5
    if not safe.any():
        return np.nan, []

    pooled = noise_valid.astype(bool)
    noise = max(
        6.0, 1.4826 * np.median(np.abs(raw[pooled].astype(np.int16) - median3[window][pooled]))
    )
    smooth = median3[window] if half_width == 1 else cv2.medianBlur(raw, width)
    back = cv2.dilate(smooth, _rings(inner, outer), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    delta = np.where(safe, np.maximum(0, smooth.astype(np.int16) - back), 0)
    score = float(delta.max() / noise)
    hits = []
    if locate and score > TRIGGER:
        hits = _board_peaks(delta, noise, window[1].start, window[0].start, half_width)
    return score, hits


def _measure(plane, polygons, locate):
    grey = np.asarray(plane)
    if grey.ndim != 2 or grey.dtype != np.uint8:
        raise ValueError("plane 須為原圖尺寸的二維 uint8 灰階陣列")
    scores = np.full(len(polygons), np.nan, dtype=float)
    detections = [[] for _ in polygons]
    if grey.size and len(polygons):
        median3 = cv2.medianBlur(grey, 3)
        for i, polygon in enumerate(polygons):
            scores[i], detections[i] = _one_board(grey, median3, polygon, locate)
    return scores, detections


def panel_detections(plane, polygons):
    """回傳同序每板分數及局部候選清單，座標直接對應傳入的原圖。"""
    return _measure(plane, polygons, True)


def _visible_mask(polygon, shape):
    if isinstance(polygon, dict):
        polygon = polygon.get("points")
    try:
        points = np.asarray(polygon, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        points = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    # 保留下個 1/16 像素，並避開 OpenCV 使用的有號 32 位數座標溢位。
    if len(points) < 3 or np.abs(points).max() >= 2**26:
        return None
    if cv2.contourArea(points.astype(np.float32)) <= 0:
        return None
    height, width = shape
    x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    x1, y1 = np.minimum([width, height], np.ceil(points.max(axis=0)).astype(int) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    contour = np.rint((points - [x0, y0]) * 16).astype(np.int32)
    cv2.fillPoly(mask, [contour], color=1, shift=4)
    interior = cv2.erode(mask, None, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return (slice(y0, y1), slice(x0, x1)), interior


# ---- the official grey conversion (annotation_peak_transfer.py `luminance`) -------------
def luminance(path):
    bgr = cv2.imread(str(path))
    assert bgr is not None
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    colour = np.ptp(bgr, axis=2).mean() > 2
    if colour:
        ok, buf = cv2.imencode(path.suffix, cv2.merge([g, g, g]), [cv2.IMWRITE_JPEG_QUALITY, 100])
        assert ok
        g = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    return g, colour


# ---- the published P1 detector (published_p1.py, local_detector_infer.py) ---------------
def load_p1(path, sha256):
    """The PV-HSD-2025 authors' YOLOv8n-P1 weights, checked against `sha256`."""
    import torch
    from torch import nn
    from ultralytics.nn import modules, tasks

    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError(f"{path}: SHA-256 differs from the registered P1 weights")
    allowed = [set, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.MaxPool2d,
               nn.Upsample, modules.Bottleneck, modules.C2f, modules.DFL, modules.SPPF, modules.Concat,
               modules.Conv, modules.DWConv, modules.Detect, tasks.DetectionModel]  # fmt: skip
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    assert model.stride.tolist() == [2, 4, 8, 16, 32] and model.model[-1].nc == 1
    return model.fuse(verbose=False)


def p1_infer(model, rgb):
    import torch
    from ultralytics.utils.nms import non_max_suppression

    h, w = rgb.shape[:2]
    ratio = 640 / max(h, w)
    sw, sh = round(w * ratio), round(h * ratio)
    left, upper = (640 - sw) // 2, (640 - sh) // 2
    padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    padded[upper : upper + sh, left : left + sw] = cv2.resize(
        rgb, (sw, sh), interpolation=cv2.INTER_LINEAR
    )
    data = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)))[None].float() / 255.0
    with torch.inference_mode():
        output = model(data)
        pred = non_max_suppression(output, conf_thres=0.001, iou_thres=0.7, nc=1, max_det=300,
                                   max_time_img=5)[0]  # fmt: skip
    det = pred.numpy().copy()
    det[:, [0, 2]] = np.clip((det[:, [0, 2]] - left) / ratio, 0, w)
    det[:, [1, 3]] = np.clip((det[:, [1, 3]] - upper) / ratio, 0, h)
    return det


def p1_boxes(model, rgb, min_conf):
    """`detect(path, "p1", "full", min_conf)`: [(xyxy, conf)] of the whole photo."""
    height, width = rgb.shape[:2]
    out = []
    for x, y, right, bottom in tiled.tiles(width, height, 1):
        for d in p1_infer(model, rgb[y:bottom, x:right]):
            if not (d[2] > d[0] and d[3] > d[1]):
                continue
            xyxy = [v + s for v, s in zip(d[:4].astype(float).tolist(), (x, y, x, y), strict=True)]
            conf = float(d[4])
            if conf >= min_conf and xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                out.append((tuple(xyxy), conf))
    return out


def p1_owned(polys, boxes, min_conf):
    """`board_evidence`: a P1 box whose area lies at least half on one panel alone."""
    panels = shapely.buffer([shapely.Polygon(p) for p in polys], 0)
    tree = shapely.STRtree(panels)
    owned = np.zeros(len(panels), dtype=bool)
    for (x0, y0, x1, y1), confidence in boxes:
        if confidence < min_conf or x1 <= x0 or y1 <= y0:
            continue
        b = shapely.box(x0, y0, x1, y1)
        ids = tree.query(b.centroid, predicate="intersects")
        owners = ids[shapely.area(shapely.intersection(panels[ids], b)) >= b.area / 2]
        if len(owners) == 1:
            owned[owners[0]] = True
    return owned


# ---- the choice (local_detector_candidate.py `changes`, local_detector_consensus.py) ------
def unique_weakest(pool, head):
    valid = pool & np.isfinite(head)
    found = np.zeros(len(pool), dtype=bool)
    if valid.any():
        tied = valid & (head == head[valid].min())
        if tied.sum() == 1:
            found = tied
    return found


def choose(base, eligible, add, drop, strength, owned, p_max, peak_max):
    """The photo's panel to drop (index) or None."""
    cold = np.isfinite(strength) & (strength <= peak_max)
    scored = base & eligible & np.isfinite(add)
    low = scored & (add < p_max)
    if not (scored & (add > p_max)).any():
        return None
    weak = np.flatnonzero(unique_weakest(low & cold & ~owned, add))
    if not len(weak):
        return None
    i = int(weak[0])
    return i if np.isfinite(drop[i]) and drop[i] < p_max else None


def trim_added(objs, add, p_max) -> int:
    """The add head's own hotspots (`ADDED`) it scores below `p_max` back to normal (in place)."""
    n = 0
    for o, a in zip(objs, add, strict=True):
        if o.get(ADDED) and o["label"] == "hotspot" and a < p_max:
            o["label"] = "solar_panel"
            o.pop("reason", None)
            n += 1
    return n


def trim_both(objs, add, drop, p_max) -> int:
    """Every hotspot both heads score below `p_max` back to normal (in place), lowest add-head
    probability first, an image's last hotspot kept."""
    hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
    low = sorted((i for i in hot if add[i] < p_max and drop[i] < p_max), key=lambda i: add[i])
    n = 0
    for i in low:
        if len(hot) - n <= 1:
            break
        objs[i]["label"] = "solar_panel"
        objs[i].pop("reason", None)
        n += 1
    return n


# ---- the build steps ------------------------------------------------------------------------------
def _colour_keys(pred, root):
    return [
        k for k in sorted(pred) if k.split("/")[1] == "IR" and pred[k] and load_mask(root / k)[1]
    ]


def head_scores(pred, root, add_model, drop_model, nets, added=None, workers=None) -> dict:
    """Both heads' probabilities on the current outlines (as the file writes them) of every colour
    object, kept under `KEY` (in place); the objects `added` ({key: indices}, the add head's own
    hotspots) are marked `ADDED`; counts."""
    add, drop = heads.load_head(add_model), heads.load_head(drop_model)
    for k in ("net_mu", "net_sd"):
        np.testing.assert_array_equal(add[k], drop[k])
    view = heads._view(pred)
    keys = [k for k in sorted(view) if load_mask(root / k)[1]]
    nets = [str(p) for p in nets]
    tasks = [(root / k, view[k], nets, add["net_mu"], add["net_sd"]) for k in keys]
    n = 0
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        for k, inp in zip(keys, ex.map(heads._image, tasks), strict=True):
            pa, pd = heads.head_prob(*inp, add), heads.head_prob(*inp, drop)
            for o, a, d in zip(pred[k], pa, pd, strict=True):
                o[KEY] = (float(a), float(d))
                n += 1
    marked = 0
    for k, idx in (added or {}).items():
        for i in idx:
            pred[k][i][ADDED] = True
            marked += 1
    return {"frames": len(keys), "scored": n, "marked_added": marked}


def _evidence(task):
    """Black share, local peak strength and P1 ownership of one photo's outlines."""
    path, polys, p1_path, p1_sha, min_conf = task
    if p1_path not in _P1:  # once per worker, one thread
        import torch

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        _P1[p1_path] = load_p1(p1_path, p1_sha)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    black = black_share(rgb, polys)
    grey, colour = luminance(path)
    assert colour
    strength, _ = panel_detections(grey, polys)
    owned = p1_owned(polys, p1_boxes(_P1[p1_path], rgb, min_conf), min_conf)
    return black, strength, owned


def consensus_drop(
    pred,
    root,
    p1_path,
    p1_sha,
    p1_min_conf,
    peak_max,
    p_max,
    black_max,
    trim_adds=False,
    trim_both_heads=False,
    workers=None,
):
    """The drop on the final colour outlines (in place); counts. With `trim_adds`: after the drop, every hotspot the add head itself made
    (`ADDED`) whose add-head probability is below `p_max` goes back too: the add head's own
    estimate says it does not pay (its 150 run down to 0.20). With `trim_both_heads`:
    after the drop, every colour hotspot both heads score below `p_max` goes back, an image's last
    colour hotspot kept (the heads are about calibrated on a rolling-forward exam)."""
    keys = _colour_keys(pred, root)
    polys = {k: [[[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]]
                 for o in pred[k]] for k in keys}  # fmt: skip
    tasks = [(root / k, polys[k], p1_path, p1_sha, p1_min_conf) for k in keys]
    dropped, missing, trimmed, both = [], 0, 0, 0
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        for k, (black, strength, owned) in zip(keys, ex.map(_evidence, tasks), strict=True):
            objs = pred[k]
            missing += sum(KEY not in o for o in objs)
            add = np.array([o.get(KEY, (math.nan, math.nan))[0] for o in objs], dtype=float)
            drop = np.array([o.get(KEY, (math.nan, math.nan))[1] for o in objs], dtype=float)
            base = np.array([o["label"] == "hotspot" for o in objs])
            i = choose(base, np.asarray(black) <= black_max, add, drop, np.asarray(strength), owned,
                       p_max, peak_max)  # fmt: skip
            if i is not None:
                objs[i]["label"] = "solar_panel"
                objs[i].pop("reason", None)
                dropped.append(k)
            if trim_adds:
                trimmed += trim_added(objs, add, p_max)
            if trim_both_heads:
                both += trim_both(objs, add, drop, p_max)
    for k in pred:
        for o in pred[k]:
            o.pop(KEY, None)
            o.pop(ADDED, None)
    out = {"frames": len(keys), "dropped": len(dropped), "unscored_objects": missing}
    out |= {"trimmed_adds": trimmed} if trim_adds else {}
    return out | ({"trimmed_both_heads": both} if trim_both_heads else {})

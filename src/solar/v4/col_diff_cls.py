"""v4 6-channel Same-Column Differential RGB ConvNeXt-Small classifier.

Trained on external + official training thermal data:
- official train IR (exact GT panel polygons + real same-column above/below neighbors,
  augmented with randomized Ironbow colormaps + native greyscale)
- rf_tunghai_drone (Taiwan drone Ironbow single-cell hotspots + clean shifted refs)
- pv_hsd (Ironbow + greyscale hotspots + clean shifted refs)

Input: 6 x 96 x 64 rectified panel tensor (portrait orientation: long axis vertical):
- Channels 0..2: ImageNet-normalized Target panel RGB
- Channels 3..5: Same-column above/below differential RGB:
  clip((Target_RGB - Ref_RGB) / 0.25, -4, 4)
  which cancels 4-column rack tilt gradients and camera vignetting while preserving
  localized RGB hot cells and dark-rimmed over-range white squares.

Domain-matched augmentations:
- Random low-res downscale/upscale (28..52 x 44..82 -> 64 x 96) matching far-shot IR
- Shared smooth rack gradient added to BOTH target and reference (teaches Col-3 glare rejection)
- Smooth low-frequency non-spot negative perturbations

Usage:
    uv run --locked python -m solar.v4.col_diff_cls train --out runs/v4_col_diff --epochs 14
    uv run --locked python -m solar.v4.col_diff_cls infer --ckpt runs/v4_col_diff/best.pt \
        --sub submissions/v2.0.72/v2.0.72_submission.json --out runs/v4_col_diff/scores_test.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as M
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from solar.data import DATA, TRAIN_DIR, load_labelme, split_keys
from solar.hotblob2 import _order_quad, reduce_to_quad
from solar.masksnap import load_mask
from solar.repro import provenance
from solar.v4.rgb_ctx_cls import IMAGENET_MEAN, IMAGENET_STD, grey_to_ironbow

EXT_ROOT = DATA / "external"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
PW, PH = 64, 96  # rectified (width, height) in portrait panel orientation


def rectify_panel_rgb(rgb: np.ndarray, poly: list) -> tuple[np.ndarray | None, dict | None]:
    """Warp panel polygon to portrait (PH, PW, 3) float32 in [0, 1] and return local frame geometry."""
    q = reduce_to_quad(poly)
    if q is None or len(q) != 4:
        return None, None
    q = _order_quad(q).astype(np.float32)  # [TL, TR, BR, BL]
    top_v = q[1] - q[0]
    bot_v = q[2] - q[3]
    left_v = q[3] - q[0]
    right_v = q[2] - q[1]
    w_est = 0.5 * (float(np.linalg.norm(top_v)) + float(np.linalg.norm(bot_v)))
    h_est = 0.5 * (float(np.linalg.norm(left_v)) + float(np.linalg.norm(right_v)))
    if w_est < 5.0 or h_est < 5.0:
        return None, None

    # Ensure long axis maps to vertical PH so all panels share consistent portrait geometry
    if w_est > h_est:
        q = np.roll(q, -1, axis=0)
        w_est, h_est = h_est, w_est

    dst = np.array([[0, 0], [PW - 1, 0], [PW - 1, PH - 1], [0, PH - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(q, dst)
    patch = cv2.warpPerspective(rgb, mat, (PW, PH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    patch = patch.astype(np.float32) / 255.0

    center = q.mean(axis=0)
    u_short = 0.5 * ((q[1] - q[0]) + (q[2] - q[3]))
    u_long = 0.5 * ((q[3] - q[0]) + (q[2] - q[1]))
    u_short = u_short / (float(np.linalg.norm(u_short)) + 1e-6)
    u_long = u_long / (float(np.linalg.norm(u_long)) + 1e-6)
    return patch, {"c": center, "us": u_short, "ul": u_long, "w": w_est, "h": h_est}


def compute_image_col_refs(
    rgb: np.ndarray, polys: list
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """Rectify all panels of an image and pair each with its same-column above/below reference."""
    n = len(polys)
    patches: list[np.ndarray | None] = [None] * n
    geoms: list[dict | None] = [None] * n
    valid_patches = []
    for i, poly in enumerate(polys):
        p, g = rectify_panel_rgb(rgb, poly)
        patches[i] = p
        geoms[i] = g
        if p is not None:
            valid_patches.append(p)
    if not valid_patches:
        return patches, [None] * n
    img_med = np.median(np.stack(valid_patches, axis=0), axis=0).astype(np.float32)

    refs: list[np.ndarray | None] = [None] * n
    valid_ids = [i for i in range(n) if patches[i] is not None and geoms[i] is not None]
    centers = np.array([geoms[i]["c"] for i in valid_ids], dtype=np.float32)

    for loc_idx, i in enumerate(valid_ids):
        g = geoms[i]
        d = centers - g["c"][None, :]
        ds = d @ g["us"]
        dl = d @ g["ul"]
        pw, ph = g["w"], g["h"]

        # Immediate same-column above & below neighbors
        same_col = np.abs(ds) <= 0.48 * pw
        above_mask = same_col & (dl >= -1.80 * ph) & (dl <= -0.45 * ph)
        below_mask = same_col & (dl >= 0.45 * ph) & (dl <= 1.80 * ph)
        above_mask[loc_idx] = False
        below_mask[loc_idx] = False

        neigh = []
        if above_mask.any():
            cand = np.where(above_mask)[0]
            best = cand[int(np.argmin(np.abs(dl[cand] + ph) + 0.5 * np.abs(ds[cand])))]
            neigh.append(patches[valid_ids[best]])
        if below_mask.any():
            cand = np.where(below_mask)[0]
            best = cand[int(np.argmin(np.abs(dl[cand] - ph) + 0.5 * np.abs(ds[cand])))]
            neigh.append(patches[valid_ids[best]])

        if len(neigh) == 2:
            refs[i] = 0.5 * (neigh[0] + neigh[1])
        elif len(neigh) == 1:
            refs[i] = neigh[0]
        else:
            refs[i] = img_med
    return patches, refs


def make_6ch(target: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Build (6, PH, PW) float32 tensor from [0,1] RGB target and reference."""
    t_chw = target.transpose(2, 0, 1)
    r_chw = ref.transpose(2, 0, 1)
    ch_rgb = (t_chw - IMAGENET_MEAN) / IMAGENET_STD
    ch_diff = np.clip((t_chw - r_chw) / 0.25, -4.0, 4.0)
    return np.concatenate([ch_rgb, ch_diff], axis=0).astype(np.float32)


def _load_yolo_boxes(lbl_path: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    if not lbl_path.exists():
        return []
    out = []
    for ln in lbl_path.read_text("utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 5:
            _, xc, yc, bw, bh = map(float, parts)
            x0, y0 = (xc - bw / 2) * w, (yc - bh / 2) * h
            x1, y1 = (xc + bw / 2) * w, (yc + bh / 2) * h
        elif len(parts) > 5 and len(parts) % 2 == 1:
            coords = list(map(float, parts[1:]))
            xs, ys = coords[0::2], coords[1::2]
            x0, x1 = min(xs) * w, max(xs) * w
            y0, y1 = min(ys) * h, max(ys) * h
        else:
            continue
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(w), x1), min(float(h), y1)
        if x1 - x0 >= 3.0 and y1 - y0 >= 3.0:
            out.append((x0, y0, x1, y1))
    return out


def _collect_external_images(val_frac: float = 0.12, seed: int = 42):
    """Collect (img_path, boxes) for rf_tunghai_drone + pv_hsd, split deterministically."""
    rng = random.Random(seed)
    items = []

    # 1) rf_tunghai_drone
    th_root = EXT_ROOT / "rf_tunghai_drone"
    if th_root.exists():
        for sp in ("train", "valid"):
            img_dir = th_root / sp / "images"
            lbl_dir = th_root / sp / "labels"
            if not img_dir.exists():
                continue
            for p in sorted(img_dir.iterdir()):
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                items.append(("tunghai", sp == "valid", p, lbl_dir / f"{p.stem}.txt"))

    # 2) pv_hsd
    pv_root = EXT_ROOT / "pv_hsd"
    if pv_root.exists():
        for p in sorted(pv_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            if "images" not in p.parts:
                continue
            lbl = Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
            is_val = ("val" in p.parts) or ("valid" in p.parts)
            items.append(("pv_hsd", is_val, p, lbl))

    # Build cached box lists
    train_ext, val_ext = [], []
    for src, is_val, img_p, lbl_p in items:
        try:
            with Image.open(img_p) as im:
                w, h = im.size
        except OSError:
            continue
        boxes = _load_yolo_boxes(lbl_p, w, h)
        rec = (src, img_p, w, h, boxes)
        if is_val:
            val_ext.append(rec)
        else:
            train_ext.append(rec)

    if not val_ext:
        rng.shuffle(train_ext)
        n_val = int(len(train_ext) * val_frac)
        val_ext = train_ext[:n_val]
        train_ext = train_ext[n_val:]
    return train_ext, val_ext


def _collect_official_train_ir(seed: int = 42):
    """Collect official train_set IR panels (real polygons + same-column neighbors)."""
    keys = sorted(k for k in split_keys(TRAIN_DIR, "train") if "/IR/" in k)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(len(keys) * 0.12))
    val_keys = set(keys[:n_val])

    tr_recs, va_recs = [], []
    for k in keys:
        img_p = DATA / "train_set" / k
        lbl_p = img_p.parent.parent / "label" / f"{img_p.stem}.json"
        if not lbl_p.exists():
            continue
        ann = load_labelme(lbl_p)
        if not ann:
            continue
        polys = [o["points"] for o in ann]
        labels = [1 if o["label"] == "hotspot" else 0 for o in ann]
        rec = (img_p, polys, labels)
        if k in val_keys:
            va_recs.append(rec)
        else:
            tr_recs.append(rec)
    return tr_recs, va_recs


def _crop_box(rgb: np.ndarray, cx: float, cy: float, pw: float, ph: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0 = round(cx - pw / 2)
    y0 = round(cy - ph / 2)
    x1 = round(cx + pw / 2)
    y1 = round(cy + ph / 2)
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    if x1c - x0c < 4 or y1c - y0c < 4:
        return np.zeros((PH, PW, 3), dtype=np.float32)
    crop = rgb[y0c:y1c, x0c:x1c]
    return cv2.resize(crop, (PW, PH), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0


def _intersects_any(cx: float, cy: float, pw: float, ph: float, boxes: list) -> bool:
    x0, y0, x1, y1 = cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2
    for bx0, by0, bx1, by1 in boxes:
        ix = min(x1, bx1) - max(x0, bx0)
        iy = min(y1, by1) - max(y0, by0)
        if ix > 0 and iy > 0 and (ix * iy) > 0.15 * max((bx1 - bx0) * (by1 - by0), 1.0):
            return True
    return False


class ColDiffDataset(Dataset):
    """Balanced dynamic dataset of 6-channel same-column differential panel crops."""

    def __init__(self, ext_recs: list, off_recs: list, length: int, is_train: bool, seed: int = 42):
        self.ext_pos = [r for r in ext_recs if r[4]]
        self.ext_all = ext_recs
        self.off_pos = [r for r in off_recs if any(r[2])]
        self.off_all = off_recs
        self.length = length
        self.is_train = is_train
        self.seed = seed

        # Pre-cache official train IR rectified pairs in memory (only ~1k images -> super fast!)
        self.off_cache: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.off_pos_idx: list[int] = []
        self.off_neg_idx: list[int] = []
        for img_p, polys, labels in off_recs:
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            patches, refs = compute_image_col_refs(rgb, polys)
            for p, r, y in zip(patches, refs, labels, strict=True):
                if p is None or r is None:
                    continue
                idx = len(self.off_cache)
                # Store uint8 to save RAM
                self.off_cache.append(
                    (np.clip(p * 255, 0, 255).astype(np.uint8), np.clip(r * 255, 0, 255).astype(np.uint8), y)
                )
                if y == 1:
                    self.off_pos_idx.append(idx)
                else:
                    self.off_neg_idx.append(idx)

    def __len__(self) -> int:
        return self.length

    def _augment_pair(self, tgt: np.ndarray, ref: np.ndarray, y: int, rng: np.random.Generator):
        # 1) Geometric flips (identical for tgt & ref)
        if rng.random() < 0.5:
            tgt = tgt[:, ::-1, :].copy()
            ref = ref[:, ::-1, :].copy()
        if rng.random() < 0.5:
            tgt = tgt[::-1, :, :].copy()
            ref = ref[::-1, :, :].copy()

        # 2) S-group far-shot low-resolution blur simulation (CRITICAL!)
        if rng.random() < 0.65:
            w_lr = int(rng.integers(24, 54))
            h_lr = round(w_lr * (PH / PW))
            tgt = cv2.resize(
                cv2.resize(tgt, (w_lr, h_lr), interpolation=cv2.INTER_AREA),
                (PW, PH),
                interpolation=cv2.INTER_LINEAR,
            )
            ref = cv2.resize(
                cv2.resize(ref, (w_lr, h_lr), interpolation=cv2.INTER_AREA),
                (PW, PH),
                interpolation=cv2.INTER_LINEAR,
            )

        # 3) Shared rack illumination / Col-3 gradient (cancels in diff ch3..5!)
        if rng.random() < 0.55:
            gx = np.linspace(rng.uniform(-0.14, 0.14), rng.uniform(-0.14, 0.14), PW, dtype=np.float32)
            gy = np.linspace(rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), PH, dtype=np.float32)
            grad = (gy[:, None] + gx[None, :])[:, :, None]
            shift = rng.uniform(-0.10, 0.14, size=(1, 1, 3)).astype(np.float32)
            tgt = np.clip(tgt + grad + shift, 0.0, 1.0)
            ref = np.clip(ref + grad + shift, 0.0, 1.0)

        # 4) Hard negative: smooth broad whole-panel offset (simulates glare/diode shading without local spot)
        if y == 0 and rng.random() < 0.25:
            gx = np.linspace(rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), PW, dtype=np.float32)
            gy = np.linspace(rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), PH, dtype=np.float32)
            offset = rng.uniform(0.03, 0.16)
            tgt = np.clip(tgt + offset + (gy[:, None] + gx[None, :])[:, :, None], 0.0, 1.0)

        # 5) Mild sensor noise
        if rng.random() < 0.35:
            sigma = float(rng.uniform(0.005, 0.025))
            tgt = np.clip(tgt + rng.normal(0, sigma, tgt.shape).astype(np.float32), 0.0, 1.0)
            ref = np.clip(ref + rng.normal(0, sigma, ref.shape).astype(np.float32), 0.0, 1.0)

        return tgt, ref

    def _sample_official(self, want_pos: bool, rng: np.random.Generator):
        pool = self.off_pos_idx if (want_pos and self.off_pos_idx) else self.off_neg_idx
        p_u8, r_u8, y = self.off_cache[int(rng.integers(0, len(pool)))]
        # Convert greyscale to randomized Ironbow 75% of the time!
        if rng.random() < 0.75:
            # Apply SAME Ironbow stretch to both target & ref so temperature scale matches!
            g_both = np.concatenate([p_u8[:, :, 0], r_u8[:, :, 0]], axis=1)
            rgb_both = grey_to_ironbow(g_both, rng)
            tgt = rgb_both[:, :PW].astype(np.float32) / 255.0
            ref = rgb_both[:, PW:].astype(np.float32) / 255.0
        else:
            tgt = p_u8.astype(np.float32) / 255.0
            ref = r_u8.astype(np.float32) / 255.0
        return tgt, ref, y

    def _sample_external(self, want_pos: bool, rng: np.random.Generator):
        if want_pos:
            _, img_p, w, h, boxes = self.ext_pos[int(rng.integers(0, len(self.ext_pos)))]
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            bx0, by0, bx1, by1 = boxes[int(rng.integers(0, len(boxes)))]
            bw = max(bx1 - bx0, 6.0)
            bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            # Panel crop size: hotspot is ~12%..48% of panel width
            pw = float(np.clip(bw / rng.uniform(0.14, 0.45), 24.0, min(w * 0.45, 220.0)))
            ph = float(np.clip(pw * rng.uniform(1.3, 1.8), 36.0, min(h * 0.65, 320.0)))
            # Random offset so hotspot sits anywhere inside panel (interior, corner, edge)
            cx = bcx + rng.uniform(-0.35 * pw, 0.35 * pw)
            cy = bcy + rng.uniform(-0.35 * ph, 0.35 * ph)
            cx = float(np.clip(cx, pw / 2, max(pw / 2, w - pw / 2)))
            cy = float(np.clip(cy, ph / 2, max(ph / 2, h - ph / 2)))
            tgt = _crop_box(rgb, cx, cy, pw, ph)
            # Clean same-column reference shifted above/below (fallback left/right)
            refs = []
            for dx, dy in [(0, -ph), (0, ph), (-pw, 0), (pw, 0)]:
                rx, ry = cx + dx, cy + dy
                if rx < pw * 0.4 or rx > w - pw * 0.4 or ry < ph * 0.4 or ry > h - ph * 0.4:
                    continue
                if not _intersects_any(rx, ry, pw, ph, boxes):
                    refs.append(_crop_box(rgb, rx, ry, pw, ph))
                if len(refs) == 2:
                    break
            if len(refs) == 2:
                ref = 0.5 * (refs[0] + refs[1])
            elif len(refs) == 1:
                ref = refs[0]
            else:
                ref = np.full_like(tgt, np.median(tgt, axis=(0, 1), keepdims=True))
            return tgt, ref, 1
        else:
            _, img_p, w, h, boxes = self.ext_all[int(rng.integers(0, len(self.ext_all)))]
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            pw = float(rng.uniform(28.0, min(w * 0.35, 160.0)))
            ph = float(np.clip(pw * rng.uniform(1.3, 1.8), 42.0, min(h * 0.55, 240.0)))
            # Try to find a clean negative region (avoiding all hotspot boxes)
            cx, cy = w * 0.5, h * 0.5
            for _ in range(12):
                tcx = float(rng.uniform(pw / 2, max(pw / 2 + 1, w - pw / 2)))
                tcy = float(rng.uniform(ph / 2, max(ph / 2 + 1, h - ph / 2)))
                if not _intersects_any(tcx, tcy, pw, ph, boxes):
                    cx, cy = tcx, tcy
                    break
            tgt = _crop_box(rgb, cx, cy, pw, ph)
            refs = []
            for dx, dy in [(0, -ph), (0, ph), (-pw, 0), (pw, 0)]:
                rx, ry = cx + dx, cy + dy
                if rx < pw * 0.4 or rx > w - pw * 0.4 or ry < ph * 0.4 or ry > h - ph * 0.4:
                    continue
                if not _intersects_any(rx, ry, pw, ph, boxes):
                    refs.append(_crop_box(rgb, rx, ry, pw, ph))
                if len(refs) == 2:
                    break
            if len(refs) == 2:
                ref = 0.5 * (refs[0] + refs[1])
            elif len(refs) == 1:
                ref = refs[0]
            else:
                ref = tgt.copy()
            return tgt, ref, 0

    def __getitem__(self, idx: int):
        seed = (self.seed * 1000003 + idx) if not self.is_train else None
        rng = np.random.default_rng(seed)
        want_pos = bool(idx % 2 == 0) if not self.is_train else bool(rng.random() < 0.45)
        use_off = bool(rng.random() < 0.25) and bool(self.off_pos_idx)
        if use_off:
            tgt, ref, y = self._sample_official(want_pos, rng)
        else:
            tgt, ref, y = self._sample_external(want_pos, rng)
        if self.is_train:
            tgt, ref = self._augment_pair(tgt, ref, y, rng)
        x = make_6ch(tgt, ref)
        return torch.from_numpy(x), torch.tensor(float(y), dtype=torch.float32)


def build_model(pretrained: bool = True, init_ckpt: str | None = None) -> nn.Module:
    weights = M.ConvNeXt_Small_Weights.IMAGENET1K_V1 if (pretrained and not init_ckpt) else None
    net = M.convnext_small(weights=weights)
    old = net.features[0][0]
    new = nn.Conv2d(6, old.out_channels, kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
    if init_ckpt:
        sd = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        w0 = sd.pop("features.0.0.weight")
        b0 = sd.pop("features.0.0.bias")
        sd.pop("classifier.2.weight", None)
        sd.pop("classifier.2.bias", None)
        net.load_state_dict(sd, strict=False)
        with torch.no_grad():
            new.weight[:, :3] = w0[:, :3]
            new.weight[:, 3:] = 0.5 * w0[:, :3]
            new.bias.copy_(b0)
    else:
        with torch.no_grad():
            new.weight[:, :3] = old.weight
            new.weight[:, 3:] = 0.5 * old.weight
            new.bias.copy_(old.bias)
    net.features[0][0] = new
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    return net


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    n1, n0 = len(pos), len(neg)
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def train(args: argparse.Namespace) -> None:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    tr_ext, va_ext = _collect_external_images(seed=args.seed)
    tr_off, va_off = _collect_official_train_ir(seed=args.seed)
    print(
        f"Data: ext train={len(tr_ext)} val={len(va_ext)} | off train={len(tr_off)} val={len(va_off)}",
        flush=True,
    )

    tr_ds = ColDiffDataset(tr_ext, tr_off, length=args.steps_per_epoch * args.batch, is_train=True, seed=args.seed)
    va_ds = ColDiffDataset(va_ext, va_off, length=2400, is_train=False, seed=args.seed + 999)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=True, init_ckpt=args.init_ckpt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_auc = -1.0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x).squeeze(1)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in va_dl:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(x).squeeze(1)
                ys.append(y.numpy())
                ps.append(logits.float().cpu().numpy())
        y_all = np.concatenate(ys)
        p_all = np.concatenate(ps)
        auc = roc_auc(y_all, p_all)
        acc = float(((p_all > 0) == (y_all > 0.5)).mean())
        rec = {"epoch": ep, "tr_loss": round(tr_loss / len(tr_dl), 4), "val_auc": round(auc, 5), "val_acc": round(acc, 4)}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "val_auc": best_auc, "epoch": ep, "provenance": provenance()}, out / "best.pt")

    (out / "summary.json").write_text(
        json.dumps({"best_auc": best_auc, "history": hist, "provenance": provenance()}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Done. best_auc={best_auc:.5f} -> {out / 'best.pt'}", flush=True)


@torch.no_grad()
def infer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    sub = json.loads(Path(args.sub).read_text("utf-8"))
    root = DATA / ("test_set" if args.split == "test" else "train_set")
    out_scores: dict[str, list[float]] = {}

    ir_keys = sorted(k for k in sub if "/IR/" in k)
    for k in ir_keys:
        objs = sub[k]
        if not objs:
            out_scores[k] = []
            continue
        p = root / k
        if args.colour_only and not load_mask(p)[1]:
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        polys = [o["points"] for o in objs]
        patches, refs = compute_image_col_refs(rgb, polys)

        scores = [float("nan")] * len(objs)
        valid_ids = [i for i in range(len(objs)) if patches[i] is not None and refs[i] is not None]
        if valid_ids:
            xs = np.stack([make_6ch(patches[i], refs[i]) for i in valid_ids], axis=0)
            preds = np.zeros(len(valid_ids), dtype=np.float64)
            for s in range(0, len(valid_ids), 64):
                xb = torch.from_numpy(xs[s : s + 64]).to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    # 4-way flip TTA
                    l0 = model(xb).squeeze(1)
                    l1 = model(torch.flip(xb, dims=[3])).squeeze(1)
                    l2 = model(torch.flip(xb, dims=[2])).squeeze(1)
                    l3 = model(torch.flip(xb, dims=[2, 3])).squeeze(1)
                    avg = 0.25 * (l0 + l1 + l2 + l3)
                preds[s : s + 64] = avg.float().cpu().numpy()
            for idx, sc in zip(valid_ids, preds, strict=True):
                scores[idx] = round(float(sc), 5)
        out_scores[k] = scores

    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_scores), encoding="utf-8")
    print(f"Wrote {len(out_scores)} IR images to {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--out", required=True)
    tr.add_argument("--epochs", type=int, default=14)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--steps-per-epoch", type=int, default=200)
    tr.add_argument("--lr", type=float, default=1.5e-4)
    tr.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--init-ckpt", default=None)

    inf = sub.add_parser("infer")
    inf.add_argument("--ckpt", required=True)
    inf.add_argument("--sub", required=True)
    inf.add_argument("--out", required=True)
    inf.add_argument("--split", default="test", choices=["test", "train"])
    inf.add_argument("--colour-only", action="store_true")

    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()

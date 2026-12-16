"""v4 4-channel RGB + target-panel-mask ConvNeXt-Small context classifier.

Trained on external + official training thermal data:
- pv_hsd (Ironbow + greyscale local hot_spot boxes)
- rf_tunghai_drone (Taiwan drone Ironbow local fault boxes)
- official train IR (428 labelled hotspot scenes, both native greyscale and synthetic Ironbow)

Input: 4 x 128 x 128 tensor:
- Channels 0..2: ImageNet-normalized crisp RGB crop centered on target panel with ~2.2x context
  (shows the target panel AND its immediate same-column / adjacent neighbors!)
- Channel 3: Exact binary mask of the target panel (1.0 inside target panel, 0.0 outside),
  teaching exact spatial ownership so hot spots on adjacent neighbor panels are rejected!

Hard negatives include:
1) clean non-fault panels/regions from the same images,
2) neighbor-bleed hard negatives (target mask placed immediately adjacent to a real hot spot!),
3) bright non-fault regions (glare / warm gradient without a real hot spot).

Usage:
    uv run --locked python -m solar.v4.rgb_ctx_cls train --out runs/v4_rgb_ctx --epochs 16
    uv run --locked python -m solar.v4.rgb_ctx_cls infer --ckpt runs/v4_rgb_ctx/best.pt \
        --sub submissions/v2.0.72/v2.0.72_submission.json --out runs/v4_rgb_ctx/scores_test.json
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
from solar.masksnap import load_mask
from solar.repro import provenance

EXT_ROOT = DATA / "external"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

# Standard Ironbow LUT (purple -> magenta -> red -> orange -> yellow -> white) for grey->colour aug
_IRONBOW_STOPS = np.array([
    [0.00, 18, 0, 40],
    [0.18, 90, 0, 145],
    [0.36, 180, 20, 130],
    [0.54, 235, 85, 25],
    [0.72, 252, 165, 5],
    [0.88, 255, 235, 65],
    [1.00, 255, 255, 255],
], dtype=np.float32)


def _make_ironbow_lut() -> np.ndarray:
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack([
        np.interp(xs, _IRONBOW_STOPS[:, 0], _IRONBOW_STOPS[:, c]) for c in (1, 2, 3)
    ], axis=1)
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


IRONBOW_LUT = _make_ironbow_lut()


def grey_to_ironbow(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply randomized contrast-stretched Ironbow colormap to a uint8 greyscale IR image."""
    fg = gray > 12
    if fg.sum() < 50:
        return IRONBOW_LUT[gray]
    lo = float(np.percentile(gray[fg], rng.uniform(0.5, 8.0)))
    hi = float(np.percentile(gray[fg], rng.uniform(96.0, 100.0)))
    hi = max(hi, lo + 15.0)
    norm = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    # Slight gamma jitter to mimic camera auto-range variations
    gamma = float(rng.uniform(0.8, 1.25))
    idx = np.clip(np.rint((norm ** gamma) * 255.0), 0, 255).astype(np.uint8)
    rgb = IRONBOW_LUT[idx]
    rgb[~fg] = 0
    return rgb


def build_convnext_4ch(pretrained: bool = True) -> nn.Module:
    """ConvNeXt-Small with a 4th input channel (target panel mask), zero-initialized on conv1."""
    os.environ.setdefault("TORCH_HOME", str(DATA / "pretrained/torch"))
    weights = M.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
    net = M.convnext_small(weights=weights)
    old_conv: nn.Conv2d = net.features[0][0]
    new_conv = nn.Conv2d(
        4, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = old_conv.weight
        new_conv.weight[:, 3:] = 0.0
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    net.features[0][0] = new_conv
    in_f = net.classifier[2].in_features
    net.classifier[2] = nn.Linear(in_f, 1)
    return net


def _parse_yolo_boxes(lp: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    if not lp.exists():
        return []
    boxes = []
    for raw in lp.read_text("utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        vals = [float(x) for x in parts[1:]]
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x0, x1 = (cx - bw / 2) * w, (cx + bw / 2) * w
            y0, y1 = (cy - bh / 2) * h, (cy + bh / 2) * h
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs = [v * w for v in vals[0::2]]
            ys = [v * h for v in vals[1::2]]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        else:
            continue
        if x1 > x0 + 1 and y1 > y0 + 1:
            boxes.append((x0, y0, x1, y1))
    return boxes


def crop_context_4ch(
    rgb: np.ndarray,
    poly: list[list[float]],
    size: int = 128,
    ctx_scale: float = 2.3,
) -> np.ndarray:
    """Crop a square context window around `poly` and rasterize exact target-panel mask in ch 3."""
    h, w = rgb.shape[:2]
    pts = np.asarray(poly, dtype=np.float32)
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    pw, ph = max(x1 - x0, 4.0), max(y1 - y0, 4.0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(pw, ph) * ctx_scale
    wx0, wy0 = round(cx - side / 2), round(cy - side / 2)
    wx1, wy1 = round(cx + side / 2), round(cy + side / 2)
    win_w, win_h = max(wx1 - wx0, 4), max(wy1 - wy0, 4)

    patch = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    sx0, sy0 = max(0, wx0), max(0, wy0)
    sx1, sy1 = min(w, wx1), min(h, wy1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - wy0 : sy1 - wy0, sx0 - wx0 : sx1 - wx0] = rgb[sy0:sy1, sx0:sx1]

    mask = np.zeros((win_h, win_w), dtype=np.uint8)
    rel = np.rint(pts - np.array([wx0, wy0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [rel], 255)

    rgb_res = cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
    msk_res = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

    x = rgb_res.astype(np.float32).transpose(2, 0, 1) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    m = (msk_res.astype(np.float32) / 255.0)[None, :, :]
    return np.concatenate([x, m], axis=0)


def _box_overlaps_any(rect, boxes, margin: float = 2.0) -> bool:
    rx0, ry0, rx1, ry1 = rect
    for bx0, by0, bx1, by1 in boxes:
        if min(rx1, bx1 + margin) > max(rx0, bx0 - margin) and min(ry1, by1 + margin) > max(ry0, by0 - margin):
            return True
    return False


class ExternalContextDataset(Dataset):
    """Balanced positive + hard-negative 4-channel RGB context crops from external + official train."""

    def __init__(self, split: str = "train", size: int = 128, seed: int = 0, samples_per_epoch: int = 18000):
        self.split = split
        self.size = size
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        self.det_items: list[dict] = []  # (path, boxes) from pv_hsd & rf_tunghai_drone
        self.official_items: list[dict] = []  # (path, hot_polys, norm_polys) from official train IR

        # 1. External local-hotspot datasets (pv_hsd + rf_tunghai_drone)
        sp_name = "train" if split == "train" else "valid"
        for src in ("pv_hsd", "rf_tunghai_drone"):
            idir = EXT_ROOT / src / sp_name / "images"
            ldir = EXT_ROOT / src / sp_name / "labels"
            if not idir.exists():
                continue
            for im_p in sorted(idir.iterdir()):
                if im_p.suffix.lower() not in IMG_EXTS:
                    continue
                lp = ldir / f"{im_p.stem}.txt"
                if not lp.exists():
                    continue
                # Store normalized boxes; convert to pixel on load
                raw_lines = [l.strip() for l in lp.read_text("utf-8").splitlines() if l.strip()]
                if raw_lines:
                    self.det_items.append({"path": im_p, "lp": lp, "src": src})

        # 2. Official training IR (only scenes that HAVE labelled hotspots -> clean positive/negative contrast!
        #    Hold out 15% of hotspot scenes by group hash for val)
        train_root = DATA / "train_set"
        for k in split_keys(TRAIN_DIR, "train"):
            if "/IR/" not in k:
                continue
            im_p = train_root / k
            lbl_p = im_p.parent.parent / "label" / f"{im_p.stem}.json"
            if not lbl_p.exists():
                continue
            shapes = load_labelme(lbl_p)
            hots = [s["points"] for s in shapes if s["label"] == "hotspot"]
            norms = [s["points"] for s in shapes if s["label"] == "solar_panel"]
            if not hots or len(norms) < 2:
                continue
            # Deterministic 85/15 split by image stem
            in_val = (hash(im_p.stem) % 100) < 15
            if (split == "val") == in_val:
                self.official_items.append({"path": im_p, "hots": hots, "norms": norms})

        print(f"[ExternalContextDataset:{split}] det_imgs={len(self.det_items)}, official_hot_imgs={len(self.official_items)}", flush=True)

    def __len__(self) -> int:
        return self.samples_per_epoch if self.split == "train" else 3000

    def _sample_det(self, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        item = self.det_items[int(rng.integers(0, len(self.det_items)))]
        bgr = cv2.imread(str(item["path"]))
        if bgr is None:
            return np.zeros((4, self.size, self.size), dtype=np.float32), 0.0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        boxes = _parse_yolo_boxes(item["lp"], w, h)
        if not boxes:
            return np.zeros((4, self.size, self.size), dtype=np.float32), 0.0

        # Occasional greyscale conversion so model handles both Ironbow & greyscale
        if self.split == "train" and rng.random() < 0.15:
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rgb = cv2.merge([g, g, g])

        is_pos = rng.random() < 0.5
        bx0, by0, bx1, by1 = boxes[int(rng.integers(0, len(boxes)))]
        bw, bh = max(bx1 - bx0, 4.0), max(by1 - by0, 4.0)
        # Synthesize a realistic solar panel box around (or next to!) the local hot spot
        # S-group panel aspect ratio is ~1:1.65 (vertical or horizontal); scale relative to spot size
        p_short = float(np.clip(max(bw, bh) * rng.uniform(2.2, 5.5), 24.0, min(w, h) * 0.35))
        p_long = p_short * float(rng.uniform(1.3, 1.9))
        pw, ph = (p_short, p_long) if rng.random() < 0.7 else (p_long, p_short)

        if is_pos:
            # Place panel so the hot spot lies cleanly INSIDE it (including near edges, like S-group!)
            bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            ox = rng.uniform(-0.38 * pw, 0.38 * pw)
            oy = rng.uniform(-0.38 * ph, 0.38 * ph)
            px0, py0 = bcx - pw / 2 + ox, bcy - ph / 2 + oy
            px1, py1 = px0 + pw, py0 + ph
            label = 1.0
        else:
            label = 0.0
            # 50% neighbor-bleed hard negative (immediately adjacent to a real hot spot, IoU=0!)
            # 50% random non-fault solar region in the same image
            rect = None
            if rng.random() < 0.55:
                for _ in range(12):
                    side = int(rng.integers(0, 4))
                    gap = float(rng.uniform(1.0, 5.0))
                    if side == 0:
                        px0 = bx1 + gap; py0 = 0.5 * (by0 + by1) - ph / 2 + rng.uniform(-0.3 * ph, 0.3 * ph)
                    elif side == 1:
                        px0 = bx0 - gap - pw; py0 = 0.5 * (by0 + by1) - ph / 2 + rng.uniform(-0.3 * ph, 0.3 * ph)
                    elif side == 2:
                        py0 = by1 + gap; px0 = 0.5 * (bx0 + bx1) - pw / 2 + rng.uniform(-0.3 * pw, 0.3 * pw)
                    else:
                        py0 = by0 - gap - ph; px0 = 0.5 * (bx0 + bx1) - pw / 2 + rng.uniform(-0.3 * pw, 0.3 * pw)
                    cand = (px0, py0, px0 + pw, py0 + ph)
                    if 0 <= cand[0] and cand[2] <= w and 0 <= cand[1] and cand[3] <= h and not _box_overlaps_any(cand, boxes, margin=1.5):
                        rect = cand
                        break
            if rect is None:
                for _ in range(25):
                    px0 = float(rng.uniform(0, max(1.0, w - pw)))
                    py0 = float(rng.uniform(0, max(1.0, h - ph)))
                    cand = (px0, py0, px0 + pw, py0 + ph)
                    if not _box_overlaps_any(cand, boxes, margin=2.0):
                        # Prefer foreground/bright areas over pure black
                        sub = rgb[int(py0):int(py0 + ph), int(px0):int(px0 + pw)]
                        if sub.size and sub.mean() > 25:
                            rect = cand
                            break
            if rect is None:
                px0, py0 = 0.0, 0.0
                px1, py1 = pw, ph
            else:
                px0, py0, px1, py1 = rect

        poly = [[px0, py0], [px1, py0], [px1, py1], [px0, py1]]
        x = crop_context_4ch(rgb, poly, size=self.size)
        return x, label

    def _sample_official(self, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        item = self.official_items[int(rng.integers(0, len(self.official_items)))]
        bgr = cv2.imread(str(item["path"]))
        if bgr is None:
            return np.zeros((4, self.size, self.size), dtype=np.float32), 0.0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # 60% synthetic Ironbow colormap (teaches S-group colour transfer!), 40% native greyscale
        if rng.random() < 0.60:
            rgb = grey_to_ironbow(gray, rng)
        else:
            rgb = cv2.merge([gray, gray, gray])

        is_pos = rng.random() < 0.5
        if is_pos:
            poly = item["hots"][int(rng.integers(0, len(item["hots"])))]
            label = 1.0
        else:
            poly = item["norms"][int(rng.integers(0, len(item["norms"])))]
            label = 0.0
        x = crop_context_4ch(rgb, poly, size=self.size)
        return x, label

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(idx + 99991) if self.split != "train" else np.random.default_rng()
        # 75% external local-hotspot datasets (pv_hsd + tunghai), 25% official train scenes
        if self.official_items and rng.random() < 0.25:
            x, y = self._sample_official(rng)
        else:
            x, y = self._sample_det(rng)

        if self.split == "train":
            # Random flips + 90-deg rotations (all thermal/spatial symmetries!)
            if rng.random() < 0.5:
                x = x[:, :, ::-1].copy()
            if rng.random() < 0.5:
                x = x[:, ::-1, :].copy()
            k = int(rng.integers(0, 4))
            if k:
                x = np.rot90(x, k, axes=(1, 2)).copy()
            # Mild brightness/contrast jitter on RGB channels only
            if rng.random() < 0.5:
                scale = float(rng.uniform(0.88, 1.12))
                shift = float(rng.uniform(-0.10, 0.10))
                x[:3] = x[:3] * scale + shift

        return torch.from_numpy(x.astype(np.float32)), torch.tensor(y, dtype=torch.float32)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_tr = ExternalContextDataset("train", size=args.size, seed=args.seed, samples_per_epoch=args.samples)
    ds_va = ExternalContextDataset("val", size=args.size, seed=args.seed + 1)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    model = build_convnext_4ch(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(xb).squeeze(1)
                loss = crit(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        ys, ps = [], []
        va_loss = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for xb, yb in dl_va:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                logits = model(xb).squeeze(1)
                va_loss += float(crit(logits, yb).item())
                ys.append(yb.cpu().numpy())
                ps.append(logits.float().cpu().numpy())
        ys = np.concatenate(ys)
        ps = np.concatenate(ps)
        # Compute ROC-AUC cleanly via rank sum
        order = np.argsort(ps)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(ps) + 1)
        n_pos = int((ys == 1).sum())
        n_neg = len(ys) - n_pos
        auc = float((ranks[ys == 1].sum() - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1))
        acc = float(((ps > 0) == (ys > 0.5)).mean())
        row = {
            "epoch": ep,
            "tr_loss": round(tr_loss / len(dl_tr), 4),
            "va_loss": round(va_loss / len(dl_va), 4),
            "va_auc": round(auc, 5),
            "va_acc": round(acc, 4),
        }
        history.append(row)
        print(f"ep {ep:02d}/{args.epochs} | tr_loss={row['tr_loss']:.4f} va_loss={row['va_loss']:.4f} va_auc={row['va_auc']:.5f} va_acc={row['va_acc']:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "size": args.size, "epoch": ep, "va_auc": auc}, out_dir / "best.pt")

    (out_dir / "history.json").write_text(json.dumps({"best_auc": best_auc, "history": history, "provenance": provenance()}, indent=2))
    print(f"DONE training ConvNeXt-4ch: best_auc={best_auc:.5f} -> {out_dir / 'best.pt'}", flush=True)


def infer(args):
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    size = int(ckpt.get("size", 128))
    model = build_convnext_4ch(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    sub = json.loads(Path(args.sub).read_text("utf-8"))
    root = DATA / "test_set"
    ir_keys = sorted(k for k in sub if "/IR/" in k and sub[k])
    scores: dict[str, list[float]] = {}

    for idx, k in enumerate(ir_keys):
        objs = sub[k]
        rgb = np.asarray(Image.open(root / k).convert("RGB"))
        # Filter if only colour requested
        if args.colour_only and not load_mask(root / k)[1]:
            continue
        crops = np.stack([crop_context_4ch(rgb, o["points"], size=size) for o in objs], axis=0)
        # 4-way flip TTA (orig, hflip, vflip, hvflip)
        logits_sum = np.zeros(len(objs), dtype=np.float64)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for fl in ((), (3,), (2,), (2, 3)):
                arr = np.flip(crops, axis=fl).copy() if fl else crops
                out_l = []
                for s in range(0, len(arr), 128):
                    xb = torch.from_numpy(arr[s : s + 128]).to(device)
                    out_l.append(model(xb).squeeze(1).float().cpu().numpy())
                logits_sum += np.concatenate(out_l)
        scores[k] = [round(float(v / 4.0), 5) for v in logits_sum]
        if (idx + 1) % 100 == 0 or idx + 1 == len(ir_keys):
            print(f"  inferred {idx + 1}/{len(ir_keys)} IR images", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores), encoding="utf-8")
    print(f"Saved {len(scores)} image score lists to {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    tr = sp.add_parser("train")
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--epochs", type=int, default=16)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--samples", type=int, default=16000)
    tr.add_argument("--size", type=int, default=128)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default="0")

    inf = sp.add_parser("infer")
    inf.add_argument("--ckpt", type=Path, required=True)
    inf.add_argument("--sub", type=Path, required=True)
    inf.add_argument("--out", type=Path, required=True)
    inf.add_argument("--colour-only", action="store_true")
    inf.add_argument("--device", default="0")

    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()

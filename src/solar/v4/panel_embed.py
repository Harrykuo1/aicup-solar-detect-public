"""Panel embeddings of the colour infrared images, one row per panel of artifacts/panels.npz.

Three of the six embeddings the colour hotspot classifier (`solar.v4.comb514`) reads; the two SigLIP
models are in `solar.v4.foundation_embed`:

  ranknet   the three HotRankNet seeds' pooled trunk (mean and max, 384 each), 1152 values
            -> artifacts/emb_hotrank.npz
  coldiff   the second-stage ConvNeXt-Small's 768 penultimate values, averaged over four flips
            -> runs/20261202-001000_v3_models/emb_col_diff.npz
  dinov2l   DINOv2-Large (frozen): the class token and the mean patch token, 2048 values
            -> runs/20261024-201219_e0056_vit/emb_large_panel.npz

All weights are fixed here: nothing is trained on the test images. The outlines are those of the
reference prediction (submissions/v1.0.46), the same file that defines the rows of panels.npz.
Rows that are not colour infrared panels stay NaN.

Run: python -m solar.v4.panel_embed {ranknet,coldiff,dinov2l} [--out FILE] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from solar.data import DATA, REPO

PANELS = REPO / "artifacts/panels.npz"
INPUTS = REPO / "artifacts/inputs.npz"
REFERENCE = REPO / "submissions/v1.0.46/v1.0.46_submission.json"
TEST_ROOT = DATA / "test_set"
RANK_RUN = REPO / "runs/20261020-140000_e0038_rank"
COLDIFF = REPO / "runs/20261202-001000_v3_models/col_diff_best.pt"
OUT = {
    "ranknet": REPO / "artifacts/emb_hotrank.npz",
    "coldiff": REPO / "runs/20261202-001000_v3_models/emb_col_diff.npz",
    "dinov2l": REPO / "runs/20261024-201219_e0056_vit/emb_large_panel.npz",
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _rgb(key: str) -> np.ndarray:
    return np.asarray(Image.open(TEST_ROOT / key).convert("RGB"))


def _rows_by_image(z, limit: int | None) -> dict[str, list[int]]:
    key = z["key"].astype(str)
    rows: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(z["colour"]):
        rows[key[r]].append(int(r))
    return {k: rows[k] for k in sorted(rows)[:limit]}


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def ranknet(limit: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HotRankNet, on the CPU as in the final version."""
    from solar.hotctx import base_channels
    from solar.hotrank import _both_stats, _quads, load

    z = np.load(PANELS)
    ref = json.loads(REFERENCE.read_text("utf-8"))
    nets = [load(RANK_RUN / f"full_ref_s{s}/model.pt") for s in range(3)]
    emb = np.full((len(z["key"]), 384 * len(nets)), np.nan, np.float32)
    for k, rows in _rows_by_image(z, limit).items():
        st, _ = _both_stats(_rgb(k), _quads([o["points"] for o in ref[k]]), kinds=("L",))
        ok = [r for r in rows if st["patches"][z["i"][r]] is not None]
        if not ok:
            continue
        p = np.stack([st["patches"][z["i"][r]] for r in ok]).astype(np.float32)
        level = [np.float32(st[n]) for n in ("sigma", "lev_m", "lev_s")]
        x = torch.from_numpy(base_channels(p, st["tmpl"], *level))
        out = []
        for net in nets:
            h = net.f(x)
            out.append(torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1).numpy())
        emb[ok] = np.concatenate(out, axis=1)
    return z["key"], z["i"], emb


@torch.no_grad()
def coldiff(limit: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same-column difference ConvNeXt-Small, four flips averaged."""
    from solar.v4.col_diff_cls import build_model, compute_image_col_refs, make_6ch

    z = np.load(PANELS)
    ref = json.loads(REFERENCE.read_text("utf-8"))
    dev = _device()
    net = build_model(pretrained=False)
    net.load_state_dict(torch.load(COLDIFF, map_location="cpu", weights_only=False)["model"])
    net.to(dev).eval()
    emb = np.full((len(z["key"]), 768), np.nan, np.float32)
    for k, rows in _rows_by_image(z, limit).items():
        patches, refs = compute_image_col_refs(_rgb(k), [o["points"] for o in ref[k]])
        ok = [r for r in rows if patches[z["i"][r]] is not None and refs[z["i"][r]] is not None]
        if not ok:
            continue
        x6 = np.stack([make_6ch(patches[z["i"][r]], refs[z["i"][r]]) for r in ok])
        total = np.zeros((len(ok), 768), np.float64)
        with torch.amp.autocast("cuda", enabled=dev == "cuda"):
            for s in range(0, len(ok), 128):
                xb = torch.from_numpy(x6[s : s + 128]).to(dev)
                for dims in ([], [3], [2], [2, 3]):
                    h = net.avgpool(net.features(torch.flip(xb, dims=dims) if dims else xb))
                    feat = net.classifier[1](net.classifier[0](h))
                    total[s : s + 128] += feat.float().cpu().numpy()
        emb[ok] = (total / 4.0).astype(np.float32)
    return z["key"], z["i"], emb


def _upright(rgb: np.ndarray, quad: np.ndarray, w: int, h: int) -> np.ndarray:
    """The panel as an upright w x h crop, its short side across."""
    q = np.asarray(quad, np.float32)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    c = q.mean(axis=0)
    q = c + (q - c)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


@torch.no_grad()
def dinov2l(limit: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """facebook/dinov2-large on 112 x 182 crops (8 x 13 patches)."""
    from transformers import Dinov2Model

    z = np.load(INPUTS)
    dev = _device()
    net = Dinov2Model.from_pretrained("facebook/dinov2-large").to(dev).eval()
    rows, crops = [], []
    for k, rs in _rows_by_image(z, limit).items():
        rgb = _rgb(k)
        rows += rs
        crops += [_upright(rgb, z["points"][r], 112, 182) for r in rs]
    out = []
    for s in range(0, len(crops), 64):
        x = np.stack(crops[s : s + 64]).astype(np.float32) / 255.0
        x = np.ascontiguousarray(((x - MEAN) / STD).transpose(0, 3, 1, 2))
        h = net(pixel_values=torch.from_numpy(x).to(dev)).last_hidden_state
        out.append(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1).cpu().numpy())
    emb = np.full((len(z["key"]), 2048), np.nan, np.float32)
    emb[rows] = np.concatenate(out)
    return z["key"], z["i"], emb


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=list(OUT))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (a check)")
    args = ap.parse_args()
    out = args.out or OUT[args.model]
    t0 = time.time()
    key, i, emb = {"ranknet": ranknet, "coldiff": coldiff, "dinov2l": dinov2l}[args.model](
        args.limit
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, key=key, i=i, emb=emb)
    n = int(np.isfinite(emb).all(axis=1).sum())
    print(f"{args.model}: {n} panels, {emb.shape[1]} values -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

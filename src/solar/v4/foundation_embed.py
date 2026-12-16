"""Frozen SigLIP and SigLIP 2 embeddings of the colour infrared panels.

Both models are open (Apache-2.0) and used as released: nothing is trained on the test images. Each
panel outline of artifacts/inputs.npz is warped, with a tenth of its own size around it, to an
upright 384 x 384 crop; the embedding is the average over the crop and its mirror image. The rows
are those of artifacts/panels.npz, and rows that are not colour infrared panels stay NaN.

  siglip400m         google/siglip-so400m-patch14-384: the pooled output, 1152 values
  siglip2_giant_384  google/siglip2-giant-opt-patch16-384: the pooled output and the mean patch
                     token, 3072 values

Writes DIR/emb_<tag>_ir_panel.npz {key, i, emb}.
Run: python -m solar.v4.foundation_embed --out DIR [--only TAG ...] [--limit N]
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
from solar.repro import provenance

INPUTS_PATH = REPO / "artifacts/inputs.npz"
SIZE, MARGIN = 384, 0.1
SPECS = {
    "siglip400m": {
        "repo_id": "google/siglip-so400m-patch14-384",
        "batch": 64,
        "patch_mean": False,
    },
    "siglip2_giant_384": {
        "repo_id": "google/siglip2-giant-opt-patch16-384",
        "batch": 32,
        "patch_mean": True,
    },
}


def _warp_quad(rgb: np.ndarray, q: np.ndarray, margin: float, w: int, h: int) -> np.ndarray:
    """Warp 4-corner quad to upright (h, w, 3) crop with `margin` panel sizes around."""
    q = np.asarray(q, dtype=np.float32)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    c = q.mean(axis=0)
    q = c + (q - c) * (1.0 + 2.0 * margin)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


@torch.no_grad()
def _embed(net, crops: list[np.ndarray], batch: int, patch_mean: bool, dev: str) -> np.ndarray:
    outs = []
    for s in range(0, len(crops), batch):
        x = np.stack(crops[s : s + batch]).astype(np.float32) / 255.0
        x = np.ascontiguousarray(((x - np.float32(0.5)) / np.float32(0.5)).transpose(0, 3, 1, 2))
        xb = torch.from_numpy(x).to(dev)
        acc = None
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            for view in (xb, torch.flip(xb, dims=[3])):
                res = net(pixel_values=view)
                feat = res.pooler_output
                if patch_mean:
                    feat = torch.cat([feat, res.last_hidden_state.mean(dim=1)], dim=1)
                feat = feat.float()
                acc = feat if acc is None else acc + feat
        outs.append((acc / 2.0).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> None:
    from transformers import SiglipVisionModel

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=list(SPECS), default=list(SPECS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (a check)")
    args = ap.parse_args()

    z = np.load(INPUTS_PATH)
    rows_of: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(z["colour"]):
        rows_of[str(z["key"][r])].append(int(r))
    rows, crops = [], []
    for k in sorted(rows_of)[: args.limit]:
        rgb = np.asarray(Image.open(DATA / "test_set" / k).convert("RGB"))
        for r in rows_of[k]:
            rows.append(r)
            crops.append(_warp_quad(rgb, z["points"][r], MARGIN, SIZE, SIZE))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"provenance": provenance(), "results": {}}
    for tag in args.only:
        spec = SPECS[tag]
        t0 = time.time()
        net = SiglipVisionModel.from_pretrained(spec["repo_id"]).to(dev).eval()
        arr = _embed(net, crops, spec["batch"], spec["patch_mean"], dev)
        emb = np.full((len(z["key"]), arr.shape[1]), np.nan, dtype=np.float32)
        emb[rows] = arr.astype(np.float32)
        out = args.out / f"emb_{tag}_ir_panel.npz"
        np.savez_compressed(out, key=z["key"], i=z["i"], emb=emb)
        summary["results"][tag] = {"rows": len(rows), "dim": int(arr.shape[1])}
        print(f"{tag}: {len(rows)} panels, {arr.shape[1]} values -> {out} ({time.time() - t0:.0f} s)")
        del net
        if dev == "cuda":
            torch.cuda.empty_cache()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

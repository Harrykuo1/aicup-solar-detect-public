"""Tiled detection: the far-shot grey test images show panels of 16-35 px,
where the ThermoSolar and PV-HSD detectors are nearly silent (0.9% and
0.5% of such panels flagged). Every IR image is cut into a `grid` x `grid` of overlapping tiles;
each tile goes to the detector at the same input size, so it is seen about `grid` times larger;
the boxes go back to image pixels, and boxes of one class that overlap (IoU >= 0.5) across tiles
keep the most confident one. Inference only, with the weights the two batches trained.

Server batch `scripts/run_tiled.sh`:
    python -m solar.tiled --detector thermosolar|pvhsd --weights-run R --out-dir O [--grid 2]
writes O/detections_<detector>_tiled<grid>.json in the format of `detections.json`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from solar.data import TEST_DIR, TRAIN_DIR, list_stems
from solar.thermosolar import CONF_MIN, to_grey

OVERLAP = 0.2  # share of a tile shared with its neighbour


def tiles(w: int, h: int, grid: int, overlap: float = OVERLAP) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of `grid` x `grid` tiles covering a w x h image, neighbours sharing
    `overlap` of a tile."""
    if grid == 1:
        return [(0, 0, w, h)]
    tw = int(np.ceil(w / (grid - (grid - 1) * overlap)))
    th = int(np.ceil(h / (grid - (grid - 1) * overlap)))
    xs = np.linspace(0, w - tw, grid).round().astype(int)
    ys = np.linspace(0, h - th, grid).round().astype(int)
    return [(int(x), int(y), int(x) + tw, int(y) + th) for y in ys for x in xs]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge(dets: list[dict], iou: float = 0.5) -> list[dict]:
    """Per class, the most confident of boxes that overlap by `iou` or more (greedy)."""
    out = []
    for cls in sorted({d["cls"] for d in dets}):
        kept = []
        for d in sorted((d for d in dets if d["cls"] == cls), key=lambda d: -d["conf"]):
            if all(_iou(d["xyxy"], k["xyxy"]) < iou for k in kept):
                kept.append(d)
        out += kept
    return out


def detect_tiled(model, names: list, rgb: np.ndarray, grid: int, imgsz: int = 640) -> list[dict]:
    h, w = rgb.shape[:2]
    dets = []
    for x0, y0, x1, y1 in tiles(w, h, grid):
        tile = np.ascontiguousarray(rgb[y0:y1, x0:x1, ::-1])  # BGR for Ultralytics
        r = model.predict(tile, imgsz=imgsz, conf=CONF_MIN, verbose=False)[0]
        for b, p, c in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True
        ):
            dets.append(
                {
                    "cls": names[int(c)],
                    "conf": round(float(p), 4),
                    "xyxy": [
                        round(float(b[0]) + x0, 1),
                        round(float(b[1]) + y0, 1),
                        round(float(b[2]) + x0, 1),
                        round(float(b[3]) + y0, 1),
                    ],
                }
            )
    return merge(dets)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detector", choices=["thermosolar", "pvhsd"], required=True)
    ap.add_argument("--weights-run", type=Path, required=True, help="the detector's run")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--grid", type=int, default=2)
    args = ap.parse_args()
    from ultralytics import YOLO

    if args.detector == "thermosolar":
        from solar.thermosolar import NAMES, weights_path
    else:
        from solar.pvhsd import NAMES, weights_path
    weights = weights_path(args.weights_run)
    if weights is None:
        raise SystemExit(f"no weights under {args.weights_run}")
    model = YOLO(str(weights))
    out = {}
    for split, root in (("test", TEST_DIR), ("train", TRAIN_DIR)):
        for stem in list_stems(root, "IR"):
            path = root / "IR" / "image" / f"{stem}.jpg"
            out[f"{split}/IR/image/{stem}.jpg"] = detect_tiled(
                model, NAMES, to_grey(path), args.grid
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / f"detections_{args.detector}_tiled{args.grid}.json"
    dest.write_text(json.dumps(out), "utf-8")
    print(dest, sum(len(v) for v in out.values()), "detections")


if __name__ == "__main__":
    main()

"""Deterministic 4-way flip TTA (orig, hflip, vflip, hvflip) for YOLO-seg panel models.

Stores raw unflipped predictions using the canonical edge-mirror convention (x -> W - x,
y -> H - y) so downstream calibration/fusion can audit exact sub-pixel alignment (dx, dy)
and apply an explicit pixel-center shift without re-running GPU inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from solar.data import TEST_DIR, TRAIN_DIR, list_stems
from solar.folds import load_folds
from solar.yolo_baseline import NAMES, _quiet_ultralytics, _to_input

VARIANTS = ("orig", "hflip", "vflip", "hvflip")


def _flip_image(src: np.ndarray, variant: str) -> np.ndarray:
    if variant == "orig":
        return src
    if variant == "hflip":
        return np.ascontiguousarray(src[:, ::-1])
    if variant == "vflip":
        return np.ascontiguousarray(src[::-1, :])
    if variant == "hvflip":
        return np.ascontiguousarray(src[::-1, ::-1])
    raise ValueError(f"unknown variant: {variant}")


def _unflip_poly_box(
    poly: list[list[float]],
    box: list[float],
    width: int,
    height: int,
    variant: str,
    shift: float = 0.0,
) -> tuple[list[list[float]], list[float]]:
    x0, y0, x1, y1 = box
    wx, hy = width - shift, height - shift
    if variant == "orig":
        return poly, box
    if variant == "hflip":
        return [[wx - x, y] for x, y in poly][::-1], [wx - x1, y0, wx - x0, y1]
    if variant == "vflip":
        return [[x, hy - y] for x, y in poly][::-1], [x0, hy - y1, x1, hy - y0]
    if variant == "hvflip":
        return [[wx - x, hy - y] for x, y in poly], [wx - x1, hy - y1, wx - x0, hy - y0]
    raise ValueError(f"unknown variant: {variant}")


def shift_predictions(preds: dict[str, list[dict]], variant: str, shift: float) -> dict[str, list[dict]]:
    """Apply an additive -shift adjustment to already (W-x, H-y)-unflipped predictions."""
    if shift == 0.0 or variant == "orig":
        return preds
    dx = -shift if variant in ("hflip", "hvflip") else 0.0
    dy = -shift if variant in ("vflip", "hvflip") else 0.0
    out: dict[str, list[dict]] = {}
    for k, objs in preds.items():
        new_objs = []
        for o in objs:
            pts = [[x + dx, y + dy] for x, y in o["points"]]
            bx = o.get("box")
            new_o = {**o, "points": pts}
            if bx is not None:
                new_o["box"] = [bx[0] + dx, bx[1] + dy, bx[2] + dx, bx[3] + dy]
            new_objs.append(new_o)
        out[k] = new_objs
    return out


def predict_variants(
    weights: Path,
    modality: str,
    fold: str,
    imgsz: int,
    out_dir: Path,
    *,
    stress: str | None = None,
    conf: float = 0.01,
    iou: float = 0.7,
    max_det: int = 300,
    folds_path: str = "configs/folds/v2.json",
    variants: tuple[str, ...] = VARIANTS,
    keys_file: Path | None = None,
    shift: float = 0.0,
) -> dict[str, Path]:
    """Run YOLO-seg prediction across flip variants and write one JSON per variant."""
    _quiet_ultralytics()
    from ultralytics import YOLO

    if stress is not None and fold == "all":
        raise ValueError("stress exam is for train folds only")

    model = YOLO(str(weights))
    if fold == "all":
        split, root = "test", TEST_DIR
        stems = list_stems(TEST_DIR, modality)
    else:
        split, root = "train", TRAIN_DIR
        folds = load_folds(folds_path)
        stems = [s for s in list_stems(TRAIN_DIR, modality) if folds[s] == int(fold)]

    if keys_file is not None:
        allow = set(json.loads(keys_file.read_text("utf-8")))
        stems = [s for s in stems if f"{split}/{modality}/image/{s}.jpg" in allow]

    out_dir.mkdir(parents=True, exist_ok=True)
    # Preload images once so stress/disk IO is paid once across all 4 variants.
    imgs: list[tuple[str, np.ndarray]] = []
    for stem in stems:
        key = f"{split}/{modality}/image/{stem}.jpg"
        src = _to_input(root / modality / "image" / f"{stem}.jpg", modality, stress)
        imgs.append((key, src))

    written: dict[str, Path] = {}
    for variant in variants:
        t0 = time.time()
        out: dict[str, list[dict]] = {}
        for key, src in imgs:
            h, w = src.shape[:2]
            inp = _flip_image(src, variant)
            res = model.predict(
                source=inp,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=max_det,
                retina_masks=True,
                verbose=False,
            )[0]
            objs = []
            if res.masks is not None:
                for poly, c, sc, box in zip(
                    res.masks.xy,
                    res.boxes.cls.tolist(),
                    res.boxes.conf.tolist(),
                    res.boxes.xyxy.tolist(),
                    strict=True,
                ):
                    pts, bx = _unflip_poly_box(poly.tolist(), box, w, h, variant, shift=shift)
                    objs.append(
                        {
                            "label": NAMES[modality][int(c)],
                            "conf": round(float(sc), 5),
                            "box": [round(float(x), 2) for x in bx],
                            "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                        }
                    )
            out[key] = objs
        p = out_dir / f"{variant}.json"
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        written[variant] = p
        print(
            f"[tta4] {modality} fold={fold} imgsz={imgsz} stress={stress} "
            f"{variant}: {len(out)} imgs in {time.time() - t0:.1f}s -> {p}",
            flush=True,
        )
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--modality", choices=("IR", "EO"), required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stress", default=None)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--folds", default="configs/folds/v2.json")
    ap.add_argument("--variants", default="orig,hflip,vflip,hvflip")
    ap.add_argument("--keys-file", type=Path, default=None)
    ap.add_argument("--shift", type=float, default=0.0)
    args = ap.parse_args()
    predict_variants(
        weights=args.weights,
        modality=args.modality,
        fold=args.fold,
        imgsz=args.imgsz,
        out_dir=args.out_dir,
        stress=args.stress,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        folds_path=args.folds,
        variants=tuple(args.variants.split(",")),
        keys_file=args.keys_file,
        shift=args.shift,
    )


if __name__ == "__main__":
    main()

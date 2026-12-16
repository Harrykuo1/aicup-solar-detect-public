"""ThermoSolar-PV anomaly detector.

ThermoSolar-PV (Kaggle pkdarabi/solarpanel, CC BY-NC 4.0) holds 2,723 whole
aerial grey thermal images (640 x 640, three Roboflow augmentations each) with boxes on the
anomaly itself in 8 classes: single / multi hot spot, single / multi diode, single / multi
bypassed substring, string open circuit and string reversed polarity. It is the external set
closest to our task, and its diode and bypass classes are the bypass-diode family, which our heat scores miss. A YOLO11m detector (COCO start, as the baseline) is trained on it and run on our IR images;
`solar.thermosolar` only detects, the mapping to our panels and any batch are made locally.

Our images are fed as ThermoSolar looks: one grey channel repeated three times; a grey IR image
as its luminance, a false-colour one as the arc length along its own palette
(`solar.hotblob2.intensity`), stretched over the foreground's 1st to 99.5th percentile.

Steps:
    python -m solar.thermosolar train --run-dir R      # YOLO11m on ThermoSolar-PV
    python -m solar.thermosolar predict --run-dir R    # our test and training IR images
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from solar.data import DATA, TEST_DIR, TRAIN_DIR, list_stems

ROOT = DATA / "external/thermosolar_pv/ImageSet"
NAMES = [
    "MultiByPassed",
    "MultiDiode",
    "MultiHotSpot",
    "SingleByPassed",
    "SingleDiode",
    "SingleHotSpot",
    "StringOpenCircuit",
    "StringReversedPolarity",
]
CONF_MIN = 0.05  # detections kept for the local mapping; thresholds are chosen there


def write_yaml(run_dir: Path) -> Path:
    """A data file with absolute paths (the Roboflow export's relative ones break)."""
    lines = [
        f"path: {ROOT.resolve()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        f"nc: {len(NAMES)}",
        "names: [" + ", ".join(f"'{n}'" for n in NAMES) + "]",
    ]
    out = run_dir / "thermosolar.yaml"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def to_grey(path: Path) -> np.ndarray:
    """(h, w, 3) uint8: one grey channel three times, as ThermoSolar images look."""
    from solar.hotblob2 import intensity

    arr, colour = intensity(path)
    if colour:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        fg = rgb.max(axis=2) > 12
        vals = arr[fg] if fg.any() else arr.ravel()
        lo, hi = np.percentile(vals, [1, 99.5])
        g = np.clip((arr - lo) / max(hi - lo, 1e-3), 0, 1) * 255
    else:
        g = arr
    g = np.clip(np.round(g), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights_path(run_dir: Path) -> Path | None:
    """The trained best.pt: in the run directory, or where Ultralytics put it when `project`
    was given as a relative path (it prefixes runs/detect/; the first run)."""
    rel = Path("train") / "thermosolar" / "weights" / "best.pt"
    for p in (run_dir / rel, Path("runs/detect") / run_dir / rel):
        if p.exists():
            return p
    return None


def train(run_dir: Path, epochs: int, imgsz: int = 640, batch: int = 16, seed: int = 0) -> Path:
    from ultralytics import YOLO

    yaml = write_yaml(run_dir)
    weights = weights_path(run_dir)
    if weights is None:  # a finished training is not repeated (resumable step)
        model = YOLO("yolo11m.pt")
        model.train(
            data=str(yaml),
            imgsz=imgsz,
            epochs=epochs,
            batch=batch,
            seed=seed,
            deterministic=True,
            workers=8,
            project=str((run_dir / "train").resolve()),  # absolute: Ultralytics prefixes others
            name="thermosolar",
            exist_ok=True,
            plots=False,
        )
        weights = weights_path(run_dir)
    (run_dir / "best.sha256").write_text(f"{sha256(weights)}  {weights}\n", "utf-8")
    model = YOLO(str(weights))
    metrics = model.val(data=str(yaml), split="test", imgsz=imgsz, plots=False)
    res = {
        "weights": str(weights),
        "epochs": epochs,
        "test_map50": float(metrics.box.map50),
        "test_map50_95": float(metrics.box.map),
        "test_map50_per_class": {
            NAMES[int(c)]: float(m)
            for c, m in zip(metrics.box.ap_class_index, metrics.box.ap50, strict=True)
        },
    }
    (run_dir / "train.json").write_text(json.dumps(res, indent=1), "utf-8")
    return weights


def predict(run_dir: Path, imgsz: int = 640) -> Path:
    """Detections (class, confidence, box in image pixels) on every IR image of our test and
    training sets, confidence >= CONF_MIN."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path(run_dir)))
    out = {}
    for split, root in (("test", TEST_DIR), ("train", TRAIN_DIR)):
        for stem in list_stems(root, "IR"):
            path = root / "IR" / "image" / f"{stem}.jpg"
            img = to_grey(path)[..., ::-1]  # BGR for Ultralytics
            r = model.predict(img, imgsz=imgsz, conf=CONF_MIN, verbose=False)[0]
            out[f"{split}/IR/image/{stem}.jpg"] = [
                {
                    "cls": NAMES[int(c)],
                    "conf": round(float(p), 4),
                    "xyxy": [round(float(v), 1) for v in b],
                }
                for b, p, c in zip(
                    r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True
                )
            ]
    dest = run_dir / "detections.json"
    dest.write_text(json.dumps(out), "utf-8")
    return dest


FAMILY = {
    "SingleByPassed": "bypass",
    "MultiByPassed": "bypass",
    "SingleDiode": "diode",
    "MultiDiode": "diode",
    "SingleHotSpot": "hotspot",
    "MultiHotSpot": "hotspot",
    "StringOpenCircuit": "string",
    "StringReversedPolarity": "string",
}
PANEL_SHARE, DET_SHARE = 0.3, 0.5


def panel_conf(points, dets: list, families=("bypass", "diode")) -> float:
    """Highest confidence of the detections of `families` that go to this panel: their overlap
    covers at least PANEL_SHARE of the panel or DET_SHARE of the detection."""
    from shapely.geometry import Polygon, box

    try:
        poly = Polygon(points).buffer(0)
    except ValueError:
        return 0.0
    if poly.is_empty or poly.area <= 0:
        return 0.0
    best = 0.0
    for d in dets:
        if FAMILY.get(d["cls"], d["cls"]) not in families:  # other detectors: their class name
            continue
        b = box(*d["xyxy"])
        inter = poly.intersection(b).area
        if inter > 0 and (inter >= PANEL_SHARE * poly.area or inter >= DET_SHARE * b.area):
            best = max(best, float(d["conf"]))
    return best


def add_by_detections(
    pred: dict,
    root,
    detections: dict,
    t: float,
    reason: str,
    families=("bypass", "diode"),
    min_panels: int | None = None,
    max_panels: int | None = None,
    eligible: set | None = None,
) -> dict:
    """In grey IR images that already send a hotspot (`eligible` below), normal panels where the ThermoSolar detector sees a bypassed substring or a
    diode at confidence >= `t` become hotspots. `families` takes other classes (another
    detector's own class names, e.g. PV-HSD's `hot_spot`); `min_panels` / `max_panels` keep the
    images with that many panels (far shots: 50 or more). `eligible`, when given, names
    the images that count as sending a hotspot: the builder passes those from before
    `--hot-cover-all`, so the cover's one panel per image does not open an image to the detector. Run on the final
    outlines. Counts."""
    from solar.masksnap import load_mask

    if not t > 0:  # a threshold of 0 would add every panel, detection or not
        raise ValueError(f"detection threshold must be positive, got {t}")
    added, images = 0, set()
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or load_mask(root / key)[1]:
            continue
        if (
            (key not in eligible)
            if eligible is not None
            else not any(o["label"] == "hotspot" for o in objs)
        ):
            continue
        if (min_panels is not None and len(objs) < min_panels) or (
            max_panels is not None and len(objs) > max_panels
        ):
            continue
        dets = detections.get(key, [])
        for o in objs:
            if o["label"] == "solar_panel" and panel_conf(o["points"], dets, families) >= t:
                o["label"], o["reason"] = "hotspot", reason
                added += 1
                images.add(key)
    return {"added": added, "images": len(images)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["train", "predict"])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "train":
        print(train(args.run_dir, args.epochs))
    else:
        print(predict(args.run_dir))


if __name__ == "__main__":
    main()

"""PV-HSD-2025 hot-spot detector.

PV-HSD-2025 (Hugging Face MisakaMikoto128/PV-HSD-2025; "academic research
only"): 4,025 DJI Mavic 3T thermal images (640 x 512,
R-JPEG) of solar plants with 25,181 boxes of one class, hot_spot (train 2,808, valid 1,217).
PV-HSD marks local hot spots, the kind false-colour IR shows; the ThermoSolar detector covers the
grey site's bypass and diode faults. The images come rendered with the camera's palette; every
training image and every one of ours goes through `solar.thermosolar.to_grey` (grey: luminance;
false colour: the arc length along its own palette), so the detector sees one grey channel
whatever the palette.

Steps:
    python -m solar.pvhsd prepare --run-dir R    # grey copies of the images, labels copied
    python -m solar.pvhsd train --run-dir R      # YOLO11m (COCO start), 60 epochs
    python -m solar.pvhsd predict --run-dir R    # our test and training IR images
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from solar.data import DATA, TEST_DIR, TRAIN_DIR, list_stems
from solar.thermosolar import CONF_MIN, sha256, to_grey

ROOT = DATA / "external/pv_hsd"
NAMES = ["hot_spot"]
SPLITS = ("train", "valid")


def _convert(task):
    src, dst = task
    Image.fromarray(to_grey(Path(src))).save(dst, quality=95)
    return dst


def prepare(run_dir: Path) -> Path:
    """Grey copies of every image (JPEG, quality 95) with its label file, and a data file."""
    tasks = []
    for split in SPLITS:
        di, dl = run_dir / "dataset" / split / "images", run_dir / "dataset" / split / "labels"
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        for f in sorted((ROOT / split / "images").iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            tasks.append((str(f), str(di / f"{f.stem}.jpg")))
            lab = ROOT / split / "labels" / f"{f.stem}.txt"
            if lab.exists():
                shutil.copyfile(lab, dl / lab.name)
    with ProcessPoolExecutor(8) as pool:
        n = sum(1 for _ in pool.map(_convert, tasks, chunksize=16))
    lines = [
        f"path: {(run_dir / 'dataset').resolve()}",
        "train: train/images",
        "val: valid/images",
        f"nc: {len(NAMES)}",
        "names: [" + ", ".join(f"'{x}'" for x in NAMES) + "]",
    ]
    out = run_dir / "pvhsd.yaml"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "prepare.json").write_text(json.dumps({"images": n}), "utf-8")
    return out


def weights_path(run_dir: Path) -> Path | None:
    p = run_dir / "train" / "pvhsd" / "weights" / "best.pt"
    return p if p.exists() else None


def train(run_dir: Path, epochs: int, imgsz: int = 640, batch: int = 16, seed: int = 0) -> Path:
    from ultralytics import YOLO

    yaml = run_dir / "pvhsd.yaml"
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
            name="pvhsd",
            exist_ok=True,
            plots=False,
        )
        weights = weights_path(run_dir)
    (run_dir / "best.sha256").write_text(f"{sha256(weights)}  {weights}\n", "utf-8")
    metrics = YOLO(str(weights)).val(data=str(yaml), split="val", imgsz=imgsz, plots=False)
    res = {
        "weights": str(weights),
        "epochs": epochs,
        "val_map50": float(metrics.box.map50),
        "val_map50_95": float(metrics.box.map),
    }
    (run_dir / "train.json").write_text(json.dumps(res, indent=1), "utf-8")
    return weights


def predict(run_dir: Path, imgsz: int = 640) -> Path:
    """Detections (class, confidence, box in image pixels) on every IR image of our test and
    training sets, confidence >= CONF_MIN, as `solar.thermosolar.predict`."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path(run_dir)))
    out = {}
    for split, root in (("test", TEST_DIR), ("train", TRAIN_DIR)):
        for stem in list_stems(root, "IR"):
            path = root / "IR" / "image" / f"{stem}.jpg"
            r = model.predict(to_grey(path)[..., ::-1], imgsz=imgsz, conf=CONF_MIN, verbose=False)[
                0
            ]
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prepare", "train", "predict"])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "prepare":
        print(prepare(args.run_dir))
    elif args.step == "train":
        print(train(args.run_dir, args.epochs))
    else:
        print(predict(args.run_dir))


if __name__ == "__main__":
    main()

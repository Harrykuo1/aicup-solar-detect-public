"""The baseline: one Ultralytics YOLO segmentation model per modality, three classes in total.

EO learns solar_panel / crack, IR learns solar_panel / hotspot. Every fold model predicts its
held-out fold (out-of-fold predictions for threshold tuning and local scores); a model on all
training images predicts the test set. Predictions are stored raw (low confidence threshold,
mask contours) so post-processing is decided later on CPU (`solar.postprocess`).

IR images are fed as grayscale: training IR is all grayscale, 28.7% of test IR uses a
false-colour palette; converting with PIL luminance is the baseline
choice, not a tuned one.

Black-edge guard: with `background_aug` in the config, a share of the
training images get a synthetic background instead of black (`solar.background`, family
`smooth`); `predict --stress blocks` scores fold images whose background is replaced by the other
family, and `--weights` scores another run's model on them. `--stress smock_<kind>` scores fold
images made S-like (`solar.smock`: false colour, closed seams, or both).

Usage:
    uv run python -m solar.yolo_baseline train --config C --run-dir R --modality EO --fold 0
    uv run python -m solar.yolo_baseline train --config C --run-dir R --modality EO --fold all
    uv run python -m solar.yolo_baseline predict --config C --run-dir R --modality EO --fold 0
    uv run python -m solar.yolo_baseline predict --config C --run-dir R --modality EO --fold all
    uv run python -m solar.yolo_baseline predict ... --fold 2 --stress blocks [--weights W --out NAME]
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from solar.background import replace_background, rng_for
from solar.data import DATA, REPO, TEST_DIR, TRAIN_DIR, image_key, list_stems, load_labelme
from solar.folds import load_folds
from solar.repro import provenance
from solar.smock import KINDS as SMOCK_KINDS
from solar.smock import (
    close_seams,
    fill_seams,
    grow_answers,
    random_fill,
    random_palette,
    seam_mask,
    smock,
)
from solar.smock import palette as smock_palette

NAMES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}


def _quiet_ultralytics():
    os.environ.setdefault("YOLO_VERBOSE", "False")
    from ultralytics.utils import SETTINGS

    if SETTINGS.get("sync"):
        SETTINGS.update({"sync": False})  # no usage analytics from competition runs


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset(
    modality: str, root: Path, bg: dict | None = None, sm: dict | None = None
) -> Path:
    """YOLO-seg layout under `root/<modality>`: images/ (symlinks) and labels/ (polygons).
    With `bg` ({"p", "kind", "seed"}), a share `p` of the images (fixed by stem and seed) is
    written with a synthetic background instead of a symlink. With `sm` ({"p_palette",
    "p_seams", "seed"}), shares of the images are made S-like first (`solar.smock`: IR in
    false colour, then saved as its luminance like every IR input; black seams between panels
    closed, the answers grown into them); the background replacement then sees the grown answers.
    Further keys of `sm`: "random" (the palette is `random_palette`, a jittered public colour map),
    "fills" ({"dark", "bright", "plain": share}: seams filled by `random_fill`) and "grow" (false
    keeps the answers as they are, the filled seam belonging to no panel)."""
    out = root / modality
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    cls = {n: i for i, n in enumerate(NAMES[modality])}
    for stem in list_stems(TRAIN_DIR, modality):
        img = out / "images" / f"{stem}.jpg"
        src = TRAIN_DIR / modality / "image" / f"{stem}.jpg"
        objs = load_labelme(TRAIN_DIR / modality / "label" / f"{stem}.json")
        use_palette = use_seams = False
        if sm:
            r = rng_for(stem, sm["seed"], "smock")
            use_palette = modality == "IR" and r.random() < sm["p_palette"]
            use_seams = r.random() < sm["p_seams"]
        rng = rng_for(stem, bg["seed"], bg["kind"]) if bg else None
        use_bg = rng is not None and rng.random() < bg["p"]
        if use_palette or use_seams or use_bg:
            with Image.open(src) as im:
                rgb = np.asarray(im.convert("RGB"))
            fills = sm.get("fills") if sm else None
            gap = seam_mask(rgb) if use_seams and fills else None  # before the palette's JPEG
            if use_palette:
                rgb = random_palette(rgb, r) if sm.get("random") else smock_palette(rgb)
            if use_seams:
                gap = seam_mask(rgb) if gap is None else gap
                if sm.get("grow", True):
                    objs = grow_answers(objs, gap)
                rgb = fill_seams(rgb, random_fill(r, fills), gap=gap) if fills else close_seams(rgb)
            if not img.exists():
                if use_bg:
                    polys = [o["points"] for o in objs]
                    rgb = replace_background(rgb, polys, bg["kind"], modality, rng)
                if modality == "IR" and use_palette:
                    rgb = np.repeat(np.asarray(Image.fromarray(rgb).convert("L"))[..., None], 3, 2)
                Image.fromarray(rgb).save(img, quality=95)
        elif not img.exists():
            img.symlink_to(src.resolve())
        with Image.open(img) as im:
            w, h = im.size
        lines = []
        for o in objs:
            pts = np.clip(np.asarray(o["points"], dtype=float) / [w, h], 0.0, 1.0)
            if len(pts) < 3:
                continue
            lines.append(" ".join([str(cls[o["label"]]), *(f"{v:.6f}" for v in pts.ravel())]))
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def add_pseudo(ds: Path, modality: str, spec_path: Path) -> list[str]:
    """Pseudo-labelled images (`solar.selftrain`) written into the dataset as `ps_<stem>.jpg`, the
    way the model sees them at prediction time; their stems, to be added to a fold's training list."""
    spec = json.loads((REPO / spec_path).read_text(encoding="utf-8"))
    root = DATA / f"{spec['root']}_set"
    cls = {n: i for i, n in enumerate(NAMES[modality])}
    stems = []
    for key, objs in sorted(spec["labels"].items()):
        stem = f"ps_{Path(key).stem}"
        img = ds / "images" / f"{stem}.jpg"
        if not img.exists():
            Image.fromarray(_to_input(root / key, modality)[:, :, ::-1]).save(img, quality=95)
        with Image.open(img) as im:
            w, h = im.size
        lines = []
        for o in objs:
            pts = np.clip(np.asarray(o["points"], dtype=float) / [w, h], 0.0, 1.0)
            if len(pts) >= 3:
                lines.append(" ".join([str(cls[o["label"]]), *(f"{v:.6f}" for v in pts.ravel())]))
        (ds / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stems.append(stem)
    return stems


def write_split(
    ds: Path, run_dir: Path, modality: str, fold: str, folds_file=None, extra=()
) -> Path:
    """Dataset YAML for one fold ("all" trains on every image and validates on fold 0); `extra`
    stems (pseudo-labelled images) are added to the training list."""
    folds = load_folds(folds_file) if folds_file else load_folds()
    stems = list_stems(TRAIN_DIR, modality)
    if fold == "all":
        train, val = stems, [s for s in stems if folds[s] == 0]
    else:
        k = int(fold)
        train = [s for s in stems if folds[s] != k]
        val = [s for s in stems if folds[s] == k]
    train = [*train, *extra]
    d = run_dir / "splits"
    d.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", train), ("val", val)):
        (d / f"{modality}_{fold}_{name}.txt").write_text(
            "\n".join(str(ds / "images" / f"{s}.jpg") for s in items) + "\n", encoding="utf-8"
        )
    yaml = d / f"{modality}_{fold}.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES[modality]))
    yaml.write_text(
        f"path: {d}\ntrain: {d / f'{modality}_{fold}_train.txt'}\n"
        f"val: {d / f'{modality}_{fold}_val.txt'}\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return yaml


def batch_guard(expected: int):
    """Training callback that stops when the batch is not the configured one. Ultralytics halves
    the batch when the first epoch runs out of GPU memory and only logs a warning (hidden by
    _quiet_ultralytics): the 3090 trained the background-augmented model's full-data EO model at batch 4 although the config
    says 8 (found 2026-10-11). A config must state the batch that was used."""

    def check(trainer):
        if trainer.batch_size != expected:
            raise RuntimeError(
                f"batch {trainer.batch_size} instead of the configured {expected} "
                "(halved for lack of GPU memory): lower the batch in the config"
            )

    return check


def train(cfg: dict, run_dir: Path, modality: str, fold: str):
    _quiet_ultralytics()
    from ultralytics import YOLO

    ds = build_dataset(
        modality, run_dir / "dataset", cfg.get("background_aug"), cfg.get("smock_aug")
    )
    spec = cfg.get("pseudo", {}).get(fold)
    extra = add_pseudo(ds, modality, Path(spec)) if spec else []
    yaml = write_split(ds, run_dir, modality, fold, cfg.get("folds"), extra)
    m = cfg["modalities"][modality]
    model = YOLO(cfg["model"])
    model.add_callback("on_train_batch_end", batch_guard(m["batch"]))
    model.train(
        data=str(yaml),
        imgsz=m["imgsz"],
        epochs=m["epochs"],
        batch=m["batch"],
        seed=cfg["seed"],
        deterministic=True,
        workers=cfg["workers"],
        project=str(run_dir / "train"),
        name=f"{modality}_{fold}",
        exist_ok=True,
        val=False,
        plots=False,
        **cfg.get("train_overrides", {}),
    )
    weights = run_dir / "train" / f"{modality}_{fold}" / "weights" / "last.pt"
    (run_dir / "train" / f"{modality}_{fold}" / "weights.sha256").write_text(
        f"{sha256(weights)}  last.pt\n", encoding="utf-8"
    )


def _to_input(path: Path, modality: str, stress: str | None = None) -> np.ndarray:
    """BGR uint8 array; IR goes through luminance so palette images look like training IR.
    With `stress`, the black background is first replaced by that texture family (fold images
    only: the answer polygons say which pixels are background)."""
    with Image.open(path) as im:
        if stress is None:
            if modality == "IR":
                g = np.asarray(im.convert("L"))
                return np.repeat(g[:, :, None], 3, axis=2)
            return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
        rgb = np.asarray(im.convert("RGB"))
    if stress.startswith("smock_"):  # S-like images: no answer polygons needed
        rgb = smock(rgb, stress.removeprefix("smock_"), modality)
        if modality == "IR":
            g = np.asarray(Image.fromarray(rgb).convert("L"))
            return np.repeat(g[:, :, None], 3, axis=2)
        return rgb[:, :, ::-1].copy()
    stem = path.stem
    polys = [o["points"] for o in load_labelme(path.parent.parent / "label" / f"{stem}.json")]
    rgb = replace_background(rgb, polys, stress, modality, rng_for(stem, 1, stress))
    if modality == "IR":
        g = np.asarray(Image.fromarray(rgb).convert("L"))
        return np.repeat(g[:, :, None], 3, axis=2)
    return rgb[:, :, ::-1].copy()


def mirror_back(poly: list, box: list, width: int) -> tuple[list, list]:
    """An outline and box predicted on the left-right mirrored image, in the image's own frame:
    x -> width - x for both (with width - 1 - x for the outlines, the flipped panels came
    out one pixel left of the primary's, median -1.0 px in every fold of both modalities)."""
    x0, y0, x1, y1 = box
    return [(width - x, y) for x, y in poly][::-1], [width - x1, y0, width - x0, y1]


def predict(
    cfg: dict,
    run_dir: Path,
    modality: str,
    fold: str,
    stress: str | None = None,
    weights: Path | None = None,
    out_name: str | None = None,
    hflip: bool = False,
):
    """Raw predictions: out-of-fold for a fold model, test images for the "all" model. With
    `hflip` the model sees the mirrored image and its outlines are mirrored back (flip TTA, a
    fusion member of its own)."""
    _quiet_ultralytics()
    from ultralytics import YOLO

    if stress is not None and fold == "all":
        raise ValueError("the stress exam needs answer polygons: fold images only")
    weights = weights or run_dir / "train" / f"{modality}_{fold}" / "weights" / "last.pt"
    model = YOLO(str(weights))
    if fold == "all":
        split, root = "test", TEST_DIR
        stems = list_stems(TEST_DIR, modality)
    else:
        split, root = "train", TRAIN_DIR
        folds = load_folds(cfg["folds"]) if cfg.get("folds") else load_folds()
        stems = [s for s in list_stems(TRAIN_DIR, modality) if folds[s] == int(fold)]
    p = cfg["predict"]
    stems = stems[: p["limit"]] if p.get("limit") else stems  # smoke tests only
    out = {}
    for stem in stems:
        src = _to_input(root / modality / "image" / f"{stem}.jpg", modality, stress)
        width = src.shape[1]
        if hflip:
            src = np.ascontiguousarray(src[:, ::-1])
        res = model.predict(
            source=src,
            imgsz=cfg["modalities"][modality]["imgsz"],
            conf=p["conf"],
            iou=p["iou"],
            max_det=p["max_det"],
            retina_masks=True,
            verbose=False,
        )[0]
        objs = []
        if res.masks is not None:
            for poly, c, conf, box in zip(
                res.masks.xy,
                res.boxes.cls.tolist(),
                res.boxes.conf.tolist(),
                res.boxes.xyxy.tolist(),
                strict=True,
            ):
                if hflip:
                    poly, box = mirror_back(poly.tolist(), box, width)
                objs.append(
                    {
                        "label": NAMES[modality][int(c)],
                        "conf": round(float(conf), 5),
                        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
                        "box": [round(float(v), 1) for v in box],
                    }
                )
        out[image_key(split, modality, stem)] = objs
    name = out_name or (
        f"{modality}_{fold}" + (f"_{stress}" if stress else "") + ("_hflip" if hflip else "")
    )
    path = run_dir / "predictions" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--modality", choices=["EO", "IR"], required=True)
    ap.add_argument("--fold", required=True, help="0..k-1 or 'all'")
    ap.add_argument(
        "--stress",
        choices=["blocks", "smooth", *(f"smock_{k}" for k in SMOCK_KINDS)],
        default=None,
    )
    ap.add_argument("--weights", type=Path, default=None, help="another run's weights")
    ap.add_argument("--out", default=None, help="predictions file name (without .json)")
    ap.add_argument("--hflip", action="store_true", help="mirrored input, outlines mirrored back")
    args = ap.parse_args()
    cfg = load_config(args.config)
    args.run_dir = args.run_dir.resolve()  # Ultralytics resolves relative paths against the YAML
    args.run_dir.mkdir(parents=True, exist_ok=True)
    prov = args.run_dir / "provenance.json"
    if not prov.exists():
        prov.write_text(json.dumps({**provenance(), "config": cfg}, indent=1), encoding="utf-8")
    if args.cmd == "train":
        train(cfg, args.run_dir, args.modality, args.fold)
    else:
        predict(
            cfg,
            args.run_dir,
            args.modality,
            args.fold,
            args.stress,
            args.weights,
            args.out,
            args.hflip,
        )


if __name__ == "__main__":
    main()

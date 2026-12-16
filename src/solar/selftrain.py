"""Self-training of the IR panel model on images it does not see with answers.

Fully automatic, no manual labels. Pseudo labels are the panel outlines the build would
draw from a model's raw IR predictions, before any hot rule: selection at the build's thresholds,
the model's labels kept for cracks only, snapping to the image's black background (offset 0 for
IR), 4 points with the edge fit, same-class dedupe and the IR normal NMS 0.3. Every outline is
written as a normal panel: the build never uses the IR model's own hotspot class (keep_labels), so
the pseudo labels only teach where the panels are. The images are written the way the model sees
them at prediction time (luminance, `yolo_baseline._to_input`).

A training config names the pseudo-labelled images per fold under "pseudo": {"<fold>": path of a
JSON file written by `make` ({"root": "train" | "test", "labels": {key: [objects]}})}.

Run (repo root): uv run --locked python -m solar.selftrain make --raw <IR predictions JSON>
  --root train|test --keys <JSON list of keys> --out <pseudo JSON>
"""

import argparse
import json
from pathlib import Path

from solar.data import DATA, REPO
from solar.masksnap import snap_image
from solar.postprocess import dedupe_same_class, keep_labels, nms_normals, sample_style, select_all

THRESHOLDS = REPO / "configs/thresholds/e0013_bgaug_as_e0001.json"
FIRST = {"crack": "c", "hotspot": "h"}


def pseudo_labels(raw: dict, root: Path, keys: list[str]) -> dict[str, list[dict]]:
    """Normal-panel outlines the build would draw on `keys` from raw IR predictions."""
    th = json.loads(THRESHOLDS.read_text("utf-8"))["IR"]
    sub = {k: raw.get(k, []) for k in keys}
    pred = select_all(
        sub,
        thresholds={"solar_panel": th["normal_t"], "hotspot": th["anomaly_t"]},
        mode=th["mode"],
        reasons=FIRST,
    )
    keep_labels(pred, FIRST, ("crack",))
    for k in sorted(pred):
        pred[k], _ = snap_image(
            root / k,
            pred[k],
            reach=6.0,
            min_iou=0.7,
            offset=0.0,
            skip_colour=False,
            labels=["solar_panel", "crack", "hotspot"],
        )
        pred[k] = dedupe_same_class(sample_style(pred[k], fit_edges=True))
    nms_normals(pred, sub, 0.3, prefer="size")
    return {
        k: [{"label": "solar_panel", "points": o["points"]} for o in pred[k]] for k in sorted(pred)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make"])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--root", choices=["train", "test"], required=True)
    ap.add_argument("--keys", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    raw = json.loads(a.raw.read_text("utf-8"))
    keys = json.loads(a.keys.read_text("utf-8"))
    labels = pseudo_labels(raw, DATA / f"{a.root}_set", keys)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"root": a.root, "labels": labels}), "utf-8")
    print(f"{len(labels)} images, {sum(len(v) for v in labels.values())} outlines -> {a.out}")


if __name__ == "__main__":
    main()

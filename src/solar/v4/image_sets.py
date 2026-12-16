"""The two groups of test images that get extra inference, found from the images alone.

  far    grey infrared shots in which the base infrared model finds 50 panels or more
         -> configs/selftrain/keys_test_far.json
  dense  the visible-light partners (same scene) of those and of every false-colour infrared image
         -> configs/selftrain/keys_test_dense_eo.json

Both follow from the picture (its colour and how many panels are found in it); file names, numbers
and their order play no part.

Run: python -m solar.v4.image_sets [--out-far FILE] [--out-dense FILE]
"""

import argparse
import json
from pathlib import Path

from solar.data import DATA, REPO
from solar.masksnap import load_mask
from solar.postprocess import select_all
from solar.selftrain import FIRST, THRESHOLDS

BASE_IR = REPO / "runs/20261025-184009_v2_panels/yolo_bg/predictions/IR_all.json"
MIN_PANELS = 50


def image_sets(raw: dict[str, list[dict]]) -> tuple[list[str], list[str]]:
    th = json.loads(THRESHOLDS.read_text("utf-8"))["IR"]
    chosen = select_all(
        raw,
        thresholds={"solar_panel": th["normal_t"], "hotspot": th["anomaly_t"]},
        mode=th["mode"],
        reasons=FIRST,
    )
    far, colour = [], []
    for k in sorted(raw):
        if load_mask(DATA / "test_set" / k)[1]:
            colour.append(k)
        elif len(chosen[k]) >= MIN_PANELS:
            far.append(k)
    return far, sorted(k.replace("/IR/", "/EO/") for k in far + colour)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=BASE_IR)
    ap.add_argument("--out-far", type=Path, default=REPO / "configs/selftrain/keys_test_far.json")
    ap.add_argument("--out-dense", type=Path, default=REPO / "configs/selftrain/keys_test_dense_eo.json")
    a = ap.parse_args()
    far, dense = image_sets(json.loads(a.raw.read_text("utf-8")))
    for keys, out in ((far, a.out_far), (dense, a.out_dense)):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(keys, indent=1), "utf-8")
        print(f"{len(keys)} images -> {out}")


if __name__ == "__main__":
    main()

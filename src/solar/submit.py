"""Write submission files and check them with the organiser's own checker.

The format check runs the evaluation kit's `make_submission.py` on the image list
`data/test_images.csv`. `write_test_list` writes that list from the test folder: the 1,392 keys in
the order every version is written, so two versions can be compared image by image.

Usage:
    uv run python -m solar.submit test-list          # writes data/test_images.csv
    uv run python -m solar.submit check FILE.json    # official format check
    uv run python -m solar.submit diff v1.0.16 v1.0.20   # what changed between two versions
"""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from solar.data import DATA, REPO, TEST_DIR, split_keys

OFFICIAL_CHECKER = (
    REPO / "docs" / "official" / "evaluation_kit" / "author-kit_1012" / "make_submission.py"
)
TEST_LIST = DATA / "test_images.csv"


def write_test_list(path: Path = TEST_LIST, test_dir: Path = TEST_DIR) -> list[str]:
    keys = split_keys(test_dir, "test")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename"])
        w.writerows([k] for k in keys)
    return keys


def dump_submission(
    pred: dict[str, list[dict]],
    path: Path,
    keys: list[str],
    ndigits: int = 2,
    text_fields: tuple[str, ...] = ("reason",),
    null_for_normal: bool = False,
    point_fields: tuple[str, ...] = ("points",),
    ascii_only: bool = False,
):
    """Write every key in `keys` order (missing ones as []), with rounded coordinates.

    Normal panels carry no reason; an anomaly's reason is written under every name in
    `text_fields` (the release says `reason`, the competition page `root_cause`). The layout
    has one object per line, like the official sample, so it is easy to read. With
    `ascii_only`, non-ASCII text is written as \\u escapes: the same JSON value, but immune to
    a reader that decodes the file with the wrong encoding. The output is
    byte-identical for identical inputs, so its SHA-256 can be compared across runs.
    """
    extra = sorted(set(pred) - set(keys))
    if extra:
        raise KeyError(f"{len(extra)} keys are not test images: {extra[:3]}")
    lines = ["{"]
    for i, k in enumerate(keys):
        objs = []
        for o in pred.get(k, []):
            pts = [[round(float(x), ndigits), round(float(y), ndigits)] for x, y in o["points"]]
            obj = {"label": o["label"]}
            for name in point_fields:  # the release says points, the competition page polygon
                obj[name] = pts
            if o["label"] != "solar_panel":
                for name in text_fields:
                    obj[name] = o.get("reason")
            elif null_for_normal:  # competition page: Normal's root_cause is null
                for name in text_fields:
                    obj[name] = None
            objs.append(obj)
        tail = "," if i < len(keys) - 1 else ""
        name = json.dumps(k, ensure_ascii=ascii_only)
        if not objs:
            lines.append(f"  {name}: []{tail}")
            continue
        lines.append(f"  {name}: [")
        for j, obj in enumerate(objs):
            sep = "," if j < len(objs) - 1 else ""
            lines.append(f"    {json.dumps(obj, ensure_ascii=ascii_only)}{sep}")
        lines.append(f"  ]{tail}")
    lines.append("}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


WEB_LABELS = {"solar_panel": "Normal", "crack": "Crack", "hotspot": "Hot Spot"}
WEB_MODALITY = {"EO": "RGB", "IR": "IR"}


def dump_submission_web(pred: dict[str, list[dict]], path: Path, keys: list[str], ndigits: int = 2):
    """Write the format described on the competition page (not the one the release checks).

    A list with one record per test image: `image_id` (the file name, e.g. test_001.jpg),
    `modality` (RGB or IR), `predictions` with `label` (Normal, Crack, Hot Spot), `polygon`
    and `root_cause` (null for Normal). One prediction per line, in `keys` order.
    """
    extra = sorted(set(pred) - set(keys))
    if extra:
        raise KeyError(f"{len(extra)} keys are not test images: {extra[:3]}")
    lines = ["["]
    for i, k in enumerate(keys):
        _, modality, _, name = k.split("/")
        head = json.dumps(
            {"image_id": name, "modality": WEB_MODALITY[modality]}, ensure_ascii=False
        )[:-1]
        objs = []
        for o in pred.get(k, []):
            objs.append(
                {
                    "label": WEB_LABELS[o["label"]],
                    "polygon": [
                        [round(float(x), ndigits), round(float(y), ndigits)] for x, y in o["points"]
                    ],
                    "root_cause": None if o["label"] == "solar_panel" else o.get("reason"),
                }
            )
        tail = "," if i < len(keys) - 1 else ""
        if not objs:
            lines.append(f'  {head}, "predictions": []}}{tail}')
            continue
        lines.append(f'  {head}, "predictions": [')
        for j, obj in enumerate(objs):
            sep = "," if j < len(objs) - 1 else ""
            lines.append(f"    {json.dumps(obj, ensure_ascii=False)}{sep}")
        lines.append(f"  ]}}{tail}")
    lines.append("]")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def check_web(path: Path, keys: list[str]) -> list[str]:
    """Structure checks for the competition-page format (the release checker cannot read it)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    errs = []
    want = {(k.split("/")[3], WEB_MODALITY[k.split("/")[1]]) for k in keys}
    got = [(r.get("image_id"), r.get("modality")) for r in data]
    if len(got) != len(set(got)) or set(got) != want:
        errs.append("image_id/modality records do not match the test images one to one")
    for r in data:
        for o in r.get("predictions", []):
            if o.get("label") not in WEB_LABELS.values():
                errs.append(f"bad label {o.get('label')!r}")
            if not 3 <= len(o.get("polygon", [])) <= 100:
                errs.append("polygon must have 3-100 points")
            if (o.get("label") == "Normal") != (o.get("root_cause") is None):
                errs.append("root_cause must be null exactly for Normal")
            if len(errs) > 20:
                return errs
    return errs


def official_check(path: Path, test_list: Path = TEST_LIST) -> tuple[bool, str]:
    """Run the organiser's checker; returns (passed, its printed output)."""
    proc = subprocess.run(
        [
            sys.executable,
            str(OFFICIAL_CHECKER),
            "--check",
            str(Path(path).resolve()),
            "--test-images",
            str(Path(test_list).resolve()),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0, proc.stdout + proc.stderr


def diff_versions(a: dict, b: dict, min_iou: float = 0.5) -> tuple[Counter, dict[str, float]]:
    """What changed from submission `a` to `b`. Within an image, objects pair up by the same points, then by the best
    overlap (IoU >= min_iou). Counts per label: same, moved (corners changed), relabelled
    (`panel->hotspot`), added, removed, reason changed; and checks on `b`: images with a repeated
    sentence, sentences over 30 characters or with half-width characters, polygons without 4
    points. Also the largest corner move per label among the moved."""
    from solar.evaluate import to_polygon

    if list(a) != list(b):
        raise ValueError("the two files do not have the same images in the same order")
    c, worst = Counter(), {}
    for k, objs_a in a.items():
        left, right = list(objs_a), list(b[k])
        pairs = []
        for o in list(right):  # the same points (and label) first
            same = next(
                (x for x in left if x["points"] == o["points"] and x["label"] == o["label"]), None
            )
            if same is not None:
                left.remove(same)
                right.remove(o)
                pairs.append((same, o))
        cand = []
        for i, x in enumerate(left):
            gx = to_polygon(x["points"])
            for j, o in enumerate(right):
                go = to_polygon(o["points"])
                if gx is None or go is None or not gx.intersects(go):
                    continue
                inter = gx.intersection(go).area
                iou = inter / (gx.area + go.area - inter)
                if iou >= min_iou:
                    cand.append((iou, i, j))
        used_i, used_j = set(), set()
        for _, i, j in sorted(cand, reverse=True):
            if i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
                pairs.append((left[i], right[j]))
        for x, o in pairs:
            if x["label"] != o["label"]:
                c[(f"{x['label']}->{o['label']}", "relabelled")] += 1
                continue
            if x["points"] == o["points"]:
                c[(o["label"], "same")] += 1
            else:
                c[(o["label"], "moved")] += 1
                if len(x["points"]) == len(o["points"]):
                    d = np.subtract(o["points"], x["points"], dtype=float)
                    move = float(np.linalg.norm(d, axis=1).max())
                    worst[o["label"]] = max(worst.get(o["label"], 0.0), move)
            if x.get("reason") != o.get("reason"):
                c[(o["label"], "reason changed")] += 1
        for i, x in enumerate(left):
            if i not in used_i:
                c[(x["label"], "removed")] += 1
        for j, o in enumerate(right):
            if j not in used_j:
                c[(o["label"], "added")] += 1
        reasons = [o.get("reason") for o in b[k] if o["label"] != "solar_panel"]
        if len(reasons) != len(set(reasons)):
            c[("check", "images with a repeated sentence")] += 1
        for r in reasons:
            if r is None or len(r) > 30 or any(ord(ch) < 128 for ch in r):
                c[("check", "sentences missing, over 30 or half-width")] += 1
        c[("check", "polygons without 4 points")] += sum(len(o["points"]) != 4 for o in b[k])
    return c, worst


def _version_file(v: str) -> Path:
    p = Path(v)
    return p if p.suffix == ".json" else REPO / "submissions" / v / f"{v}_submission.json"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test-list")
    c = sub.add_parser("check")
    c.add_argument("file")
    d = sub.add_parser("diff")
    d.add_argument("a", help="version (v1.0.16) or file")
    d.add_argument("b", help="version or file")
    args = ap.parse_args()
    if args.cmd == "test-list":
        keys = write_test_list()
        print(f"wrote {TEST_LIST} ({len(keys)} images)")
    elif args.cmd == "diff":
        loads = [json.loads(_version_file(v).read_text("utf-8")) for v in (args.a, args.b)]
        counts, worst = diff_versions(*loads)
        for (what, kind), n in sorted(counts.items()):
            if n:
                print(f"{what:24s} {kind:42s} {n}")
        for label, move in sorted(worst.items()):
            print(f"{label:24s} {'largest corner move (px)':42s} {move:.2f}")
    else:
        ok, out = official_check(Path(args.file))
        print(out, end="")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

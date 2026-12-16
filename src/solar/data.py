"""Dataset paths, image keys, and label loading.

Image keys follow the official submission format: ``{split}/{modality}/image/{stem}.jpg``,
for example ``test/EO/image/test_001.jpg``.
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
TRAIN_DIR = DATA / "train_set" / "train"
TEST_DIR = DATA / "test_set" / "test"

MODALITIES = ("EO", "IR")
CLASSES = ("solar_panel", "crack", "hotspot")
ANOMALY = ("crack", "hotspot")


def image_key(split: str, modality: str, stem: str) -> str:
    return f"{split}/{modality}/image/{stem}.jpg"


def list_stems(split_dir: Path, modality: str) -> list[str]:
    return sorted(p.stem for p in (split_dir / modality / "image").glob("*.jpg"))


def split_keys(split_dir: Path, split: str) -> list[str]:
    """All image keys of a split, ordered by stem with EO before IR (as in the sample file)."""
    stems = sorted(set(list_stems(split_dir, "EO")) | set(list_stems(split_dir, "IR")))
    return [image_key(split, m, s) for s in stems for m in MODALITIES]


def load_labelme(path: Path) -> list[dict]:
    """Shapes of one Labelme file as submission-style objects: label, points, reason."""
    with open(path, encoding="utf-8") as f:
        shapes = json.load(f)["shapes"]
    return [
        {"label": s["label"], "points": [list(p) for p in s["points"]], "reason": s.get("reason")}
        for s in shapes
    ]


def load_ground_truth(split_dir: Path = TRAIN_DIR, split: str = "train") -> dict[str, list[dict]]:
    """Ground truth of a labelled split keyed like a submission."""
    gt = {}
    for modality in MODALITIES:
        for stem in list_stems(split_dir, modality):
            gt[image_key(split, modality, stem)] = load_labelme(
                split_dir / modality / "label" / f"{stem}.json"
            )
    return gt

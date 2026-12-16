"""External thermal module crops: readers, families, folds, patches.

Sources (each crop is one module, labelled by experts):
- Raptor Maps InfraredSolarModules: 20,000 grey crops of 24 x 40, 12 classes;
- UL Lafayette sUAS IR PV module faults: 3,675 grey crops, 8 classes (folders 1-8);
- PVF-10 (8 plants, false colour): 5,579 crops, 10 classes, the original-size version. PVF-10's
  own train / test split shares source photos (526 of 554 test crops come from photos that also
  give train crops), and neighbouring photos of one flight show the same panels, so its folds
  here follow the capture date (`photo_date`); the date and the photo id only split the data and
  never enter a model.
ThermoSolar-PV (whole aerial images, boxes on the anomaly only) needs panel boxes first and is
left for later.

Families (the classifier's targets): normal, spot (one or a few hot cells), strip (a
bypass-diode substring, about a third of the module), whole (the whole module warm), external
(soiling, shadow, vegetation, debris), junction (a hot junction box, PVF-10 only) and crack.

Patches: every crop and every one of our panels goes through the same steps, so the classifier
never sees a difference that only one side has: a scalar intensity (grey: luminance; false
colour: the arc length along the palette, as `solar.hotblob2.intensity_rgb`), then the module
rectified to 40 x 64 with its long side horizontal by `solar.supergroups._rectify`, the function
our panels go through. PVF-10 and UL crops are upright boxes around tilted modules, padded with
black (PVF-10 exactly 0, UL near 0 after JPEG): the module is the largest non-black region and
its minimum-area rectangle is the quadrilateral (`module_quad`), so no black corner tells the
classifier where a crop came from. Raptor crops are rectified already and only resized. Then
`normalise` stretches each patch on its own (1st to 99th percentile -> 0 to 1). The external
crops come stretched on their own already, so the stretch also removes how warm a panel is
against its neighbours: the classifier reads the pattern only, and the warmth stays with the
other scores (v2, context).
"""

import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, label

from solar.data import DATA
from solar.hotblob2 import intensity
from solar.postprocess import reduce_to_quad
from solar.supergroups import _order_quad, _rectify

RAPTOR = DATA / "external/raptor_ism/InfraredSolarModules"
UL = DATA / "external/ul_lafayette/PV_Fault_Classification_Dataset"
PVF = DATA / "external/pvf10/PVF-10/PVF_10_Ori"

FAMILIES = ("normal", "spot", "strip", "whole", "external", "junction", "crack")
FAMILY = {
    "raptor": {
        "No-Anomaly": "normal",
        "Cell": "spot",
        "Cell-Multi": "spot",
        "Hot-Spot": "spot",
        "Hot-Spot-Multi": "spot",
        "Diode": "strip",
        "Diode-Multi": "strip",
        "Offline-Module": "whole",
        "Shadowing": "external",
        "Soiling": "external",
        "Vegetation": "external",
        "Cracking": "crack",
    },
    "ul": {
        "Cell": "spot",
        "Multi-Cell": "spot",
        "Open-Circuit Substring": "strip",
        "Open-Circuit Multi-Substring": "strip",
        "Short-Circuit Substring": "strip",
        "Open-Circuit": "whole",
        "Short Circuit": "whole",
        "Normal": "normal",
    },
    "pvf10": {
        "bottom dirt": "external",
        "break": "crack",
        "debris cover": "external",
        "junction box heat": "junction",
        "hot cell": "spot",
        "shadow": "external",
        "short circuit panel": "whole",
        "string short circuit": "whole",
        "substring open circuit": "strip",
        "healthy panel": "normal",
    },
}
UL_NAMES = {
    "1": "Cell",
    "2": "Multi-Cell",
    "3": "Open-Circuit Substring",
    "4": "Open-Circuit",
    "5": "Open-Circuit Multi-Substring",
    "6": "Short-Circuit Substring",
    "7": "Short Circuit",
    "8": "Normal",
}
PATCH_HW = (40, 64)
BINS = 64
PAD_MAX = {"pvf10": 0, "ul": 30}  # a pixel whose R + G + B is at most this is padding
FULL = 0.97  # a module covering this share of its crop is taken as upright already
PVF_NAME = re.compile(r"^(DJI_(\d{8})\d{6}_\d{4}_T)_\d+\.tif$")


def photo_date(name: str) -> str:
    """Capture date (YYYYMMDD) of a PVF-10 crop from its file name."""
    m = PVF_NAME.match(name)
    if m is None:
        raise ValueError(f"not a PVF-10 crop name: {name}")
    return m.group(2)


def pvf_class(folder: str) -> str:
    """'05hot cell' -> 'hot cell' (PVF-10 numbers its class folders differently per split)."""
    return folder.lstrip("0123456789").strip().lower()


def records() -> list[dict]:
    """Every crop of the three sources: source, path (relative to DATA), cls, family, palette."""
    out = []
    meta = json.loads((RAPTOR / "module_metadata.json").read_text("utf-8"))
    for k in sorted(meta, key=int):
        v = meta[k]
        out.append(("raptor", RAPTOR / v["image_filepath"], v["anomaly_class"], "grey"))
    for d in sorted(p for p in UL.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")):
            out.append(("ul", f, UL_NAMES[d.name], "grey"))
    for split in ("train", "test"):
        for d in sorted(p for p in (PVF / split).iterdir() if p.is_dir()):
            for f in sorted(d.glob("*.tif")):
                out.append(("pvf10", f, pvf_class(d.name), "colour"))
    return [
        {
            "source": s,
            "path": str(p.relative_to(DATA)),
            "cls": c,
            "family": FAMILY[s][c],
            "palette": pal,
        }
        for s, p, c, pal in out
    ]


def palette_intensity(rgb_u8: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """False colour to a monotonic scalar: luminance re-spaced by the colour change along the
    crop's own palette (median RGB per luminance bin, cumulative colour distance), the steps of
    `solar.hotblob2.intensity_rgb` on the module pixels of a crop (`keep`, default all) instead
    of an image's foreground."""
    rgb = rgb_u8.astype(np.float32)
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sel = np.ones(y.shape, bool) if keep is None else keep
    ys, cols = y[sel], rgb[sel]
    edges = np.unique(np.quantile(ys, np.linspace(0, 1, BINS + 1)))
    if len(edges) < 4:
        return y
    idx = np.clip(np.searchsorted(edges, ys, side="right") - 1, 0, len(edges) - 2)
    centres, curve = [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.any():
            centres.append(float(np.median(ys[sel])))
            curve.append(np.median(cols[sel], axis=0))
    curve = np.asarray(curve)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    centres = np.maximum.accumulate(np.asarray(centres))
    return np.interp(y, centres, arc).astype(np.float32)


def to_patch(a: np.ndarray) -> np.ndarray:
    """A scalar crop with its long side horizontal, resized to 40 x 64 (float32)."""
    if a.shape[0] > a.shape[1]:
        a = np.rot90(a)
    im = Image.fromarray(np.ascontiguousarray(a, dtype=np.float32))
    return np.asarray(im.resize(PATCH_HW[::-1], Image.BILINEAR), np.float32)


def module_quad(module: np.ndarray) -> np.ndarray | None:
    """Corners (4 x 2, x y) of the minimum-area rectangle around the largest region of a module
    mask, or None when the module fills the crop (already upright) or no region is found."""
    if module.mean() >= FULL:
        return None
    m = binary_opening(module, iterations=1)
    lab, n = label(m)
    if n == 0:
        return None
    big = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    if big.sum() < 0.3 * module.size:
        return None
    ys, xs = np.nonzero(big)
    rect = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.float32))
    return cv2.boxPoints(rect).astype(float)


def crop_patch(path: Path, palette: str, source: str = "raptor") -> np.ndarray:
    """Raw (not normalised) 40 x 64 patch of one external crop."""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    module = (
        rgb.astype(int).sum(axis=2) > PAD_MAX[source]
        if source in PAD_MAX
        else np.ones(rgb.shape[:2], bool)
    )
    if palette == "colour":
        a = palette_intensity(rgb, module)
    else:
        a = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    quad = module_quad(module)
    if quad is None:
        return to_patch(a)
    return _rectify(Image.fromarray(a), _order_quad(quad))


def normalise(p: np.ndarray) -> np.ndarray:
    """Stretch a patch on its own: 1st to 99th percentile -> 0 to 1, clipped to [-0.25, 1.25]."""
    lo, hi = np.percentile(p, [1, 99])
    return np.clip((p - lo) / max(hi - lo, 1e-3), -0.25, 1.25).astype(np.float32)


def pixel_hash(p: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(p).tobytes()).hexdigest()


def assign_folds(recs: list[dict], groups: list[str], k: int = 5, seed: int = 0) -> list[int]:
    """Fold of each record: per source, whole groups go to the fold with the fewest crops so
    far, the largest groups first (ties in a seeded random order)."""
    folds = [0] * len(recs)
    rng = np.random.default_rng(seed)
    for source in sorted({r["source"] for r in recs}):
        members = {}
        for i, r in enumerate(recs):
            if r["source"] == source:
                members.setdefault(groups[i], []).append(i)
        names = sorted(members)
        order = rng.permutation(len(names))
        names = [names[j] for j in order]
        names.sort(key=lambda g: -len(members[g]))  # stable: random among equal sizes
        size = [0] * k
        for g in names:
            f = int(np.argmin(size))
            for i in members[g]:
                folds[i] = f
            size[f] += len(members[g])
    return folds


def group_of(rec: dict, digest: str) -> str:
    """Splitting group: PVF-10 by capture date (one flight's photos overlap), the others by
    identical pixels (Raptor has 22 exact repeats, 6 of them across classes)."""
    if rec["source"] == "pvf10":
        return "pvf10:" + photo_date(Path(rec["path"]).name)
    return f"{rec['source']}:{digest}"


def build(k: int = 5, seed: int = 0) -> tuple[list[dict], np.ndarray]:
    """All records with their group and fold, and the raw patches (n, 40, 64) float32."""
    recs = records()
    patches = np.stack([crop_patch(DATA / r["path"], r["palette"], r["source"]) for r in recs])
    digests = []
    for r in recs:
        with Image.open(DATA / r["path"]) as im:
            digests.append(pixel_hash(np.asarray(im.convert("RGB"))))
    groups = [group_of(r, d) for r, d in zip(recs, digests, strict=True)]
    folds = assign_folds(recs, groups, k, seed)
    for r, g, f, d in zip(recs, groups, folds, digests, strict=True):
        r["group"], r["fold"], r["digest"] = g, f, d
    return recs, patches


def panel_patches(path, polygons: list) -> tuple[list, bool]:
    """Raw 40 x 64 patch of each of our panels (None where the polygon cannot be rectified), cut
    as `solar.hotblob2.panel_residuals` cuts them before any template or plane, and whether the
    image is false colour."""
    arr, colour = intensity(path)
    img = Image.fromarray(arr.astype(np.float32))
    out = []
    for poly in polygons:
        q = reduce_to_quad(poly) if len(poly) >= 4 else None
        out.append(None if q is None else _rectify(img, _order_quad(q)))
    return out, colour


def image_path(key: str) -> Path:
    """File of a submission-style key ('train/IR/image/x.jpg' or 'test/IR/image/x.jpg')."""
    return DATA / ("train_set" if key.startswith("train/") else "test_set") / key


def _our_image(task):
    key, polys = task
    patches, colour = panel_patches(image_path(key), polys)
    return key, patches, colour


def our_panels(pred: dict, workers: int = 6) -> tuple[list[dict], np.ndarray]:
    """Every IR object of a submission-style dict (ground truth or a version): key, idx (its place
    in the image's list), label, reason, colour; and the raw patches (n, 40, 64), NaN where a
    polygon cannot be rectified."""
    keys = sorted(k for k in pred if "/IR/" in k)
    tasks = [(k, [o["points"] for o in pred[k]]) for k in keys]
    recs, patches = [], []
    with ProcessPoolExecutor(workers) as pool:
        for key, ps, colour in pool.map(_our_image, tasks, chunksize=4):
            for i, (o, p) in enumerate(zip(pred[key], ps, strict=True)):
                recs.append(
                    {
                        "key": key,
                        "idx": i,
                        "label": o["label"],
                        "reason": o.get("reason"),
                        "colour": bool(colour),
                    }
                )
                patches.append(np.full(PATCH_HW, np.nan, np.float32) if p is None else p)
    return recs, np.stack(patches)

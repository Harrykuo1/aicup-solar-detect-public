"""Hot-panel classifier taught by external real labels only.

No official heat label enters: the official labels mark one chosen panel per image. Our IR panel detector (background
augmented) finds the panels on two external sets of whole aerial thermal images where every
visible anomaly is boxed: PV-HSD-2025 (hot spots, palette images) and ThermoSolar-PV (8 classes,
grey). A panel is positive when an anomaly box goes to it (the rule of
`solar.thermosolar.panel_conf`: the overlap covers 30% of the panel or half the box), negative
when no box touches it, and left out in between. Patches and channels are those of
`solar.hotcnn` (`image_stats`, `channels`): the panel against the image template and against the
image's level, in the image's intensity (false colour along its own palette), so the classifier
reads our panels the way it was taught. Grey images enter twice, as given and through an ironbow
palette and a JPEG round trip (as in `solar.hotcnn`), since many test images are in false colour. The cache has `solar.hotcnn.Cache`'s layout, so `solar.hotcnn.train` (`--synth none`)
trains on it unchanged.

Folds: 5, by source photo. ThermoSolar's Roboflow copies of one photo share the name before
".rf."; frames of either set whose thumbnails correlate 0.9 or more are joined. Names only split
the data, they never enter a model.

Commands:
    python -m solar.extreal detect --run-dir R --weights W   # panels on the external images
    python -m solar.extreal cache --run-dir R                # patches, labels, folds
    python -m solar.extreal train --run-dir R --fold K|all   # solar.hotcnn.train on the cache
    python -m solar.extreal exam --run-dir R [--official C]  # out of fold; official health check
"""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from solar.data import DATA
from solar.hotblob2 import MIN_PANELS, _robust_z, panel_parts
from solar.hotcnn import (
    Cache,
    H,
    W,
    colourize,
    image_stats,
    jpeg_roundtrip,
    load_model,
    predict,
    quads_of,
    score_image,
    train,
)
from solar.masksnap import DARK
from solar.postprocess import select
from solar.repro import provenance
from solar.thermosolar import DET_SHARE, FAMILY, PANEL_SHARE
from solar.thermosolar import NAMES as TS_NAMES

PVHSD = DATA / "external/pv_hsd"
THERMO = DATA / "external/thermosolar_pv/ImageSet"
SOURCES = {  # name: (root, splits, class names)
    "pvhsd": (PVHSD, ("train", "valid"), ["hot_spot"]),
    "thermosolar": (THERMO, ("train", "valid", "test"), TS_NAMES),
    # two Roboflow Universe sets, exported as YOLOv8
    "rf_panel_hotspot": (
        DATA / "external/rf_panel_hotspot",
        ("train", "valid", "test"),
        ["Hotspot"],
    ),
    "rf_fault_seg": (DATA / "external/rf_fault_seg", ("train", "valid", "test"), ["anomaly"]),
    # Tunghai University "Drone" v7, its one class `fault`
    # (cell-sized hot spots) taken as the hot-spot family. Opt-in: only when named in `sources`.
    "rf_tunghai_drone": (
        DATA / "external/rf_tunghai_drone",
        ("train", "valid", "test"),
        ["fault"],
    ),
}
OPT_IN = {"rf_tunghai_drone"}  # left out of `images()` unless named, so older defaults stay as run
POLYGON_SOURCES = {"rf_fault_seg"}  # their label rows are polygons; the box is their bounds
CLASS_FAMILY = {"anomaly": "anomaly"}  # a class of no known heat type keeps its own family
GREY_CHROMA = 12  # 95th percentile of max - min over RGB below this: a grey image (as ThermoSolar)
PANEL_T = {"solar_panel": 0.5, "hotspot": 0.03}  # as our test images (pooled)
PANEL_MODE = "quad"  # our written panels are quadrilaterals (sample_style)
NEG_PER_IMAGE = 16  # negatives kept per image and variant (all positives are kept)
DUP_CORR = 0.9
K = 5


def images(sources=None) -> list[dict]:
    """Every external image with its label file: source, split, path, labels (only `sources` when
    given)."""
    out = []
    for source, (root, splits, _) in SOURCES.items():
        if (sources and source not in sources) or (not sources and source in OPT_IN):
            continue
        for split in splits:
            for f in sorted((root / split / "images").iterdir()):
                if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                out.append(
                    {
                        "source": source,
                        "split": split,
                        "path": str(f),
                        "labels": str(root / split / "labels" / f"{f.stem}.txt"),
                    }
                )
    return out


def boxes(rec: dict, size: tuple[int, int]) -> list[dict]:
    """Anomaly boxes (YOLO text: class, centre and size relative to the image) in pixels."""
    p = Path(rec["labels"])
    if not p.exists():
        return []
    w, h = size
    names = SOURCES[rec["source"]][2]
    out = []
    poly = rec["source"] in POLYGON_SOURCES
    for line in p.read_text("utf-8").split("\n"):
        v = line.split()
        if poly and len(v) >= 7 and len(v) % 2 == 1:  # class, then x y pairs: the bounds
            xs, ys = np.array(v[1::2], float), np.array(v[2::2], float)
            v = [v[0], (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
                 xs.max() - xs.min(), ys.max() - ys.min()]  # fmt: skip
        elif len(v) != 5:
            continue  # polygon rows (of the box sources) or blank lines
        c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
        cls = names[c] if c < len(names) else str(c)
        family = CLASS_FAMILY.get(cls, FAMILY.get(cls, "hotspot"))
        out.append(
            {
                "family": family,
                "xyxy": [
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                ],
            }
        )
    return out


def panel_labels(polygons: list, anomalies: list[dict]) -> tuple[np.ndarray, list, list]:
    """Per panel: 1 when an anomaly box goes to it, 0 when no box touches it, -1 in between;
    the families of the boxes that go to it; and per box, how many panels it goes to."""
    from shapely.geometry import Polygon, box

    lab = np.zeros(len(polygons), np.int8)
    fams = [[] for _ in polygons]
    per_box = [0] * len(anomalies)
    for i, pts in enumerate(polygons):
        try:
            poly = Polygon(pts).buffer(0)
        except ValueError:
            lab[i] = -1
            continue
        if poly.is_empty or poly.area <= 0:
            lab[i] = -1
            continue
        for j, a in enumerate(anomalies):
            b = box(*a["xyxy"])
            inter = poly.intersection(b).area
            if inter <= 0:
                continue
            if inter >= PANEL_SHARE * poly.area or inter >= DET_SHARE * b.area:
                lab[i] = 1
                fams[i].append(a["family"])
                per_box[j] += 1
            elif lab[i] == 0:
                lab[i] = -1
    return lab, fams, per_box


def detect(run_dir: Path, weights: Path, imgsz: int = 640, sources=None) -> Path:
    """Our IR panel detector on every external image, selected as for our test images; the
    image goes in as its luminance, as our IR images do (`solar.yolo_baseline._to_input`)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = {}
    for rec in images(sources):
        with Image.open(rec["path"]) as im:
            g = np.asarray(im.convert("L"))
        res = model.predict(
            source=np.repeat(g[:, :, None], 3, axis=2),
            imgsz=imgsz,
            conf=0.01,
            iou=0.7,
            max_det=300,
            retina_masks=True,
            verbose=False,
        )[0]
        raw = []
        if res.masks is not None:
            for poly, c, conf in zip(
                res.masks.xy, res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True
            ):
                raw.append(
                    {
                        "label": ("solar_panel", "hotspot")[int(c)],
                        "conf": float(conf),
                        "points": [[float(x), float(y)] for x, y in poly],
                    }
                )
        out[rec["path"]] = [
            [[round(x, 1), round(y, 1)] for x, y in o["points"]]
            for o in select(raw, PANEL_T, mode=PANEL_MODE)
            if len(o["points"]) == 4
        ]
    run_dir.mkdir(parents=True, exist_ok=True)
    dest = run_dir / "panels.json"
    dest.write_text(json.dumps({"weights": str(weights), "panels": out}), "utf-8")
    return dest


def _thumb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((48, 40)), np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    return (a.ravel() / np.sqrt(a.size)).astype(np.float32)


def groups(recs: list[dict]) -> list[str]:
    """Source-photo groups: ThermoSolar's Roboflow copies share the name before '.rf.'; frames
    of one source whose thumbnails correlate DUP_CORR or more are joined (union-find)."""
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first = {}
    for i, r in enumerate(recs):
        name = Path(r["path"]).name
        stem = name.split(".rf.")[0] if ".rf." in name else name
        key = (r["source"], stem)
        if key in first:
            join(first[key], i)
        else:
            first[key] = i
    with ProcessPoolExecutor() as ex:
        t = np.stack(list(ex.map(_thumb, [r["path"] for r in recs], chunksize=32)))
    src = np.array([r["source"] for r in recs])
    for s in np.unique(src):
        idx = np.flatnonzero(src == s)
        for a in range(0, len(idx), 512):
            c = t[idx[a : a + 512]] @ t[idx].T
            for u, v in zip(*np.nonzero(c >= DUP_CORR), strict=True):
                if idx[a + u] != idx[v]:
                    join(int(idx[a + u]), int(idx[v]))
    return [f"{recs[find(i)]['source']}:{find(i)}" for i in range(len(recs))]


def fold_of(group: str) -> int:
    return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % K


def _cache_image(task):
    rec, polys, seed = task
    if len(polys) < MIN_PANELS:
        return None
    path = Path(rec["path"])
    rgb0 = np.asarray(Image.open(path).convert("RGB"))
    lab, fams, per_box = panel_labels(polys, boxes(rec, (rgb0.shape[1], rgb0.shape[0])))
    quads = quads_of(polys)
    variants = [("orig", rgb0, path)]
    spread = np.percentile(rgb0.max(axis=2).astype(int) - rgb0.min(axis=2), 95)
    grey_new = rec["source"] not in ("pvhsd", "thermosolar") and spread < GREY_CHROMA
    if rec["source"] == "thermosolar" or grey_new:  # grey: also as false colour, as the answers
        g = rgb0.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        variants.append(("ironbow", jpeg_roundtrip(colourize(g, rgb0.max(axis=2) > DARK)), None))
    rng = np.random.default_rng(seed)
    out = []
    for name, rgb, file in variants:
        st = image_stats(rgb, quads, extra=True)  # the palette and column inputs too
        with tempfile.TemporaryDirectory() as d:
            if file is None:
                file = Path(d) / "v.png"
                Image.fromarray(rgb).save(file)
            parts = panel_parts(file, polys)
        v2 = np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))
        ok = [i for i, p in enumerate(st["patches"]) if p is not None and lab[i] >= 0]
        neg = [i for i in ok if lab[i] == 0]
        keep_neg = set(rng.permutation(neg)[:NEG_PER_IMAGE].tolist()) if neg else set()
        rows = [i for i in ok if lab[i] == 1 or i in keep_neg]
        out.append((name, st, v2, rows))
    return rec, lab, fams, per_box, out


def _rel(path: str) -> str:
    """An external image's path below data/external/: batches run from their own snapshot
    folders, so the absolute paths in an older panels.json differ above it."""
    p = str(path)
    return p.split("/data/external/", 1)[1] if "/data/external/" in p else p


def build_cache(run_dir: Path, limit: int | None = None, sources=None) -> Path:
    det = {
        _rel(k): v
        for k, v in json.loads((run_dir / "panels.json").read_text("utf-8"))["panels"].items()
    }
    recs = [r for r in images(sources) if _rel(r["path"]) in det][:limit]
    if not recs:
        raise ValueError("no image of panels.json is among the external images")
    grp = groups(recs)
    tasks = [(r, det[_rel(r["path"])], i) for i, r in enumerate(recs)]
    keys = [
        "patches",
        "img_idx",
        "panel_idx",
        "label",
        "v2",
        "family",
        "tmpl",
        "sigma",
        "lev_m",
        "lev_s",
        "img_stem",
        "img_variant",
        "img_fold",
        "img_source",
        "img_group",
        "top",
        "nbr",
        "nbr_n",
    ]
    acc = {k: [] for k in keys}
    stats = {"images": len(recs), "too_few_panels": 0, "panels": 0, "positive": 0, "between": 0}
    per_box = {s: [] for s in SOURCES}  # how many panels each anomaly box goes to
    with ProcessPoolExecutor() as ex:
        for i, res in enumerate(ex.map(_cache_image, tasks, chunksize=4)):
            if res is None:
                stats["too_few_panels"] += 1
                continue
            rec, lab, fams, pb, variants = res
            per_box[rec["source"]] += pb
            stats["panels"] += len(lab)
            stats["positive"] += int((lab == 1).sum())
            stats["between"] += int((lab == -1).sum())
            for name, st, v2, rows in variants:
                m = len(acc["tmpl"])
                acc["tmpl"].append(st["tmpl"].astype(np.float16))
                for k in ("sigma", "lev_m", "lev_s"):
                    acc[k].append(st[k])
                acc["img_stem"].append(rec["path"])
                acc["img_variant"].append(name)
                acc["img_fold"].append(fold_of(grp[i]))
                acc["img_source"].append(rec["source"])
                acc["img_group"].append(grp[i])
                acc["top"].append(st["top"])
                for r in rows:
                    nb = st["nbr"][r]
                    acc["nbr"].append(
                        np.zeros((H, W), np.float16) if nb is None else nb.astype(np.float16)
                    )
                    acc["nbr_n"].append(st["nbr_n"][r])
                    acc["patches"].append(st["patches"][r].astype(np.float16))
                    acc["img_idx"].append(m)
                    acc["panel_idx"].append(r)
                    acc["label"].append(int(lab[r]))
                    acc["v2"].append(v2[r])
                    acc["family"].append(",".join(sorted(set(fams[r]))))
    out = run_dir / "cache.npz"
    np.savez_compressed(
        out,
        patches=np.stack(acc["patches"]),
        img_idx=np.array(acc["img_idx"], np.int32),
        panel_idx=np.array(acc["panel_idx"], np.int32),
        label=np.array(acc["label"], np.int8),
        v2=np.array(acc["v2"], np.float32),
        family=np.array(acc["family"]),
        tmpl=np.stack(acc["tmpl"]),
        sigma=np.array(acc["sigma"], np.float32),
        lev_m=np.array(acc["lev_m"], np.float32),
        lev_s=np.array(acc["lev_s"], np.float32),
        img_stem=np.array(acc["img_stem"]),
        img_variant=np.array(acc["img_variant"]),
        img_fold=np.array(acc["img_fold"], np.int8),
        img_source=np.array(acc["img_source"]),
        img_group=np.array(acc["img_group"]),
        top=np.array(acc["top"], np.float32),
        nbr=np.stack(acc["nbr"]),
        nbr_n=np.array(acc["nbr_n"], np.int8),
    )
    stats["boxes"] = {
        s: {
            "boxes": len(v),
            "no_panel": round(float(np.mean(np.array(v) == 0)), 3) if v else None,
            "one_panel": round(float(np.mean(np.array(v) == 1)), 3) if v else None,
            "panels_p90": float(np.percentile(v, 90)) if v else None,
        }
        for s, v in per_box.items()
    }
    (run_dir / "cache.json").write_text(
        json.dumps({**stats, "provenance": provenance()}, indent=1), "utf-8"
    )
    return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _at_fp(pos: np.ndarray, neg: np.ndarray, fp: float = 0.02) -> float:
    """Recall at the threshold that lets `fp` of the negatives through."""
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos > np.quantile(neg, 1 - fp)).mean())


def _scores(model, cache: Cache, rows: np.ndarray, dev: str) -> np.ndarray:
    out = np.empty(len(rows), np.float32)
    for a in range(0, len(rows), 4096):
        x = cache.x(rows[a : a + 4096], inputs=getattr(model, "inputs", "base"))
        out[a : a + 4096] = predict(model, x, dev)
    return out


def keep_families(cache: Cache, families) -> int:
    """Positives none of whose boxes is of `families` leave training and the exam (label -1):
    they are anomalies, so they are not negatives either (ThermoSolar's string faults are 73% colder than the template). Returns how many left."""
    if not families:
        return 0
    keep = set(families)
    drop = (cache.label == 1) & np.array([not (set(x.split(",")) & keep) for x in cache.family])
    cache.label = cache.label.copy()
    cache.label[drop] = -1
    return int(drop.sum())


def families_as_negatives(cache: Cache, families) -> int:
    """Positives all of whose boxes are of `families`
    become negatives (label 0), so the CNN is taught that such heat is not an answer (S's labels
    are local hot spots: alone those families teach nothing). Run before `keep_families`;
    returns how many changed."""
    if not families:
        return 0
    neg = set(families)
    turn = (cache.label == 1) & np.array(
        [bool(x) and set(x.split(",")) <= neg for x in cache.family]
    )
    cache.label = cache.label.copy()
    cache.label[turn] = 0
    return int(turn.sum())


CROP_HEAT = ("spot", "strip", "whole", "junction")  # solar.external families that are heat


def build_crop_cache(run_dir: Path) -> Path:
    """The single-module crops of `solar.external` (Raptor Maps, UL Lafayette,
    PVF-10; its patches and folds) in `solar.hotcnn.Cache`'s layout, one image per crop, to
    train with `--inputs crop`. A heat family (spot, strip, whole, junction) is a positive, normal
    a negative, the rest (external causes, cracks) left out; `--pos-families` and `--sources`
    pick one teacher and one heat type."""
    from solar import external

    recs, patches = external.build()
    fam = [external.FAMILY[r["source"]][r["cls"]] for r in recs]
    label = np.array([1 if f in CROP_HEAT else 0 if f == "normal" else -1 for f in fam], np.int8)
    n = len(recs)
    out = run_dir / "cache.npz"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        patches=patches.astype(np.float16),
        img_idx=np.arange(n, dtype=np.int32),
        panel_idx=np.zeros(n, np.int32),
        label=label,
        v2=np.full(n, np.nan, np.float32),
        family=np.array([f if f in CROP_HEAT else "" for f in fam]),
        tmpl=np.zeros((n, H, W), np.float16),
        sigma=np.ones(n, np.float32),
        lev_m=np.zeros(n, np.float32),
        lev_s=np.ones(n, np.float32),
        img_stem=np.array([r["path"] for r in recs]),
        img_variant=np.array(["crop"] * n),
        img_fold=np.array([r["fold"] for r in recs], np.int8),
        img_source=np.array([r["source"] for r in recs]),
        img_group=np.array([r["group"] for r in recs]),
    )
    counts = {}
    for r, f in zip(recs, fam, strict=True):
        counts.setdefault(r["source"], {}).setdefault(f, 0)
        counts[r["source"]][f] += 1
    (run_dir / "cache.json").write_text(
        json.dumps({"crops": n, "families": counts, "provenance": provenance()}, indent=1),
        "utf-8",
    )
    return out


def keep_sources(cache: Cache, sources) -> int:
    """Rows of images from any other source leave training and the exam (label -1), positives
    and negatives alike: to compare what each source teaches. Returns how many rows left."""
    if not sources:
        return 0
    drop = (cache.label >= 0) & ~np.isin(cache.img_source[cache.img_idx], list(sources))
    cache.label = cache.label.copy()
    cache.label[drop] = -1
    return int(drop.sum())


def export_outlines(submission: Path, out: Path) -> dict:
    """The IR outlines of a submission file, {key: [points, ...]} in its object order (`(key, i)` ids), so a server without the submission file can score the same
    panels (`score`)."""
    ref = json.loads(submission.read_text("utf-8"))
    ir = {k: [o["points"] for o in v] for k, v in sorted(ref.items()) if "/IR/" in k}
    out.write_text(json.dumps(ir, separators=(",", ":")), "utf-8")
    return {"images": len(ir), "panels": sum(len(v) for v in ir.values())}


def score_test(run_dir: Path, tag: str, outlines: Path) -> dict:
    """Every test IR panel of `outlines` scored by `<tag>/hotcnn_all.pt` on its own image
    (`solar.hotcnn.score_image`); writes `<tag>/test_scores.npz` (key, i, score)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(run_dir / tag / "hotcnn_all.pt", dev)
    polys = json.loads(outlines.read_text("utf-8"))
    keys, idx, score = [], [], []
    for k in sorted(polys):
        rgb = np.asarray(Image.open(DATA / "test_set" / k).convert("RGB"))
        s = score_image(model, rgb, polys[k], dev)
        keys += [k] * len(s)
        idx += list(range(len(s)))
        score.append(np.asarray(s, np.float32))
    np.savez_compressed(
        run_dir / tag / "test_scores.npz",
        key=np.array(keys),
        i=np.array(idx),
        score=np.concatenate(score),
    )
    sha = hashlib.sha256(outlines.read_bytes()).hexdigest()
    return {"tag": tag, "panels": len(keys), "outlines_sha256": sha}


def official_check(model, official: Path, dev: str, save: Path | None = None) -> dict:
    """The health check on the official training cache (a `solar.hotcnn` cache): per variant, recall of
    the labelled hotspots at 2% of the official negatives, by site (the v1 folds: 0 large-area
    heat, 1 spot heat, 2-4 the rest), and how many of the negatives above that threshold are
    colder than the template. With `save`, the per-row scores are written there."""
    oc = Cache(official)
    rows = np.flatnonzero(oc.label >= 0)
    s = _scores(model, oc, rows, dev)
    ol, of, ov = oc.label[rows], oc.img_fold[oc.img_idx[rows]], oc.img_variant[oc.img_idx[rows]]
    if save is not None:
        np.savez_compressed(save, rows=rows, score=s, label=ol, fold=of, variant=ov)
    out = {}
    for v in np.unique(ov):
        neg = s[(ov == v) & (ol == 0)]
        t = float(np.quantile(neg, 0.98))
        top = rows[(ov == v) & (ol == 0) & (s > t)]
        cold = 0
        for a in range(0, len(top), 2048):
            c0 = oc.x(top[a : a + 2048])[:, 0]
            pos_n = np.sqrt((np.clip(c0, 0, None) ** 2).sum(axis=(1, 2)))
            neg_n = np.sqrt((np.clip(-c0, 0, None) ** 2).sum(axis=(1, 2)))
            cold += int((neg_n > pos_n).sum())
        entry = {"neg": len(neg), "cold_share_above_t": round(cold / max(len(top), 1), 3)}
        for site, fm in (("fold0", of == 0), ("fold1", of == 1), ("fold2-4", of >= 2)):
            pos = s[(ov == v) & (ol == 1) & fm]
            entry[site] = {
                "pos": len(pos),
                "recall_at_2pct": round(float((pos > t).mean()), 4) if len(pos) else None,
            }
        out[str(v)] = entry
    return out


def exam(run_dir: Path, tag: str, official: Path | None, families=None, sources=None) -> dict:
    """Out of fold on the external cache, by source, variant and family (each fold's model on its
    own held-out fold), and the all-image model on the official training cache as a health
    check only: recall of the labelled hotspots at 2% of the official negatives, by site (the
    v1 folds: 0 large-area heat, 1 spot heat, 2-4 the rest), and how many of the official
    negatives it puts above that threshold are colder than the template."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = Cache(run_dir / "cache.npz")
    orig = cache.label.copy()
    dropped = keep_families(cache, families)
    keep_sources(cache, sources)
    lab = cache.label
    src = cache.img_source[cache.img_idx]
    var = cache.img_variant[cache.img_idx]
    fold = cache.img_fold[cache.img_idx]
    oof = np.full(len(lab), np.nan, np.float32)
    for k in range(K):
        rows = np.flatnonzero(fold == k)
        oof[rows] = _scores(load_model(run_dir / tag / f"hotcnn_{k}.pt", dev), cache, rows, dev)
    res = {
        "tag": tag,
        "positive_families": list(families) if families else None,
        "positives_left_out": dropped,
        "external_oof": {},
        "families": {},
    }
    for s in np.unique(src):
        for v in np.unique(var[src == s]):
            m = (src == s) & (var == v)
            pos, neg = oof[m & (lab == 1)], oof[m & (lab == 0)]
            res["external_oof"][f"{s}/{v}"] = {
                "pos": len(pos),
                "neg": len(neg),
                "auc": round(_auc(pos, neg), 4),
                "recall_at_2pct": round(_at_fp(pos, neg), 4),
                "v2_auc": round(
                    _auc(
                        np.nan_to_num(cache.v2[m & (lab == 1)]),
                        np.nan_to_num(cache.v2[m & (lab == 0)]),
                    ),
                    4,
                ),
            }
            fams = {f for x in cache.family[m & (orig == 1)] for f in x.split(",") if f}
            for fam in sorted(fams):  # left-out families too: does it still see them?
                fm = m & (orig == 1) & np.array([fam in x.split(",") for x in cache.family])
                res["families"][f"{s}/{v}/{fam}"] = {
                    "pos": int(fm.sum()),
                    "recall_at_2pct": round(_at_fp(oof[fm], neg), 4),
                }
    if official is not None:
        res["official"] = official_check(
            load_model(run_dir / tag / "hotcnn_all.pt", dev), official, dev
        )
    (run_dir / tag / "exam.json").write_text(
        json.dumps({**res, "provenance": provenance()}, indent=1), "utf-8"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd", choices=["detect", "cache", "cropcache", "train", "exam", "score", "outlines"]
    )
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=None, help="detect: our IR panel model")
    ap.add_argument("--fold", default="all")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0, help="train: the training seed")
    ap.add_argument(
        "--inputs",
        default="base",
        choices=("base", "palette", "column", "both", "crop"),
        help="train: input channels (solar.hotcnn.INPUTS; palette, column, both need a cache built "
        "newer caches; crop reads the panel alone)",
    )
    ap.add_argument("--arch", choices=("hotnet", "wide"), default="wide")
    ap.add_argument("--tag", default="extreal")
    ap.add_argument("--official", type=Path, default=None, help="exam: a solar.hotcnn cache.npz")
    ap.add_argument("--limit", type=int, default=None, help="cache: first N images (smoke)")
    ap.add_argument(
        "--neg-families",
        default=None,
        help="train: comma-separated families whose positives become negatives (e.g. bypass,string)",
    )
    ap.add_argument(
        "--pos-families",
        default=None,
        help="train, exam: comma-separated families kept as positives (e.g. hotspot,diode,bypass)",
    )
    ap.add_argument(
        "--sources",
        default=None,
        help="detect, cache: only these sources; train, exam: sources kept (the rest leave)",
    )
    ap.add_argument(
        "--outlines",
        type=Path,
        default=None,
        help="score: IR outlines JSON ({key: [points]}); outlines: the file to write",
    )
    ap.add_argument(
        "--submission", type=Path, default=None, help="outlines: the submission file to read"
    )
    ap.add_argument(
        "--labels",
        choices=("e0030",),
        default="e0030",
        help="train: label selection mode (default: external positive/negative families).",
    )
    args = ap.parse_args()
    if args.cmd == "outlines":
        print(export_outlines(args.submission, args.outlines))
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    fams = tuple(args.pos_families.split(",")) if args.pos_families else None
    srcs = tuple(args.sources.split(",")) if args.sources else None
    if args.cmd == "detect":
        print(detect(args.run_dir, args.weights, sources=srcs))
    elif args.cmd == "cache":
        print(build_cache(args.run_dir, args.limit, sources=srcs))
    elif args.cmd == "cropcache":
        print(build_crop_cache(args.run_dir))
    elif args.cmd == "score":
        print(score_test(args.run_dir, args.tag, args.outlines))
    elif args.cmd == "train":
        cache = Cache(args.run_dir / "cache.npz")
        negs = tuple(args.neg_families.split(",")) if args.neg_families else None
        print("positives made negatives:", families_as_negatives(cache, negs))
        print("positives left out:", keep_families(cache, fams))
        print("rows of other sources left out:", keep_sources(cache, srcs))
        print(
            train(
                cache,
                args.fold,
                args.run_dir,
                steps=args.steps,
                seed=args.seed,
                inputs=args.inputs,
                synth="none",
                arch=args.arch,
                tag=args.tag,
            )
        )
    else:
        print(json.dumps(exam(args.run_dir, args.tag, args.official, fams, srcs), indent=1))


if __name__ == "__main__":
    main()

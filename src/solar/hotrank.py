"""RankNet: the external ranker.

HotCNN taught a single-panel CNN with external real labels; this module adds what it did not have:
  - a ranking loss inside one image (RankNet; the image is the query): a hot-spot positive should
    score above a negative of the same image, so how many hot panels an image has is not learnt;
  - one output head per source (Zhou et al. 2022), so annotation standards do not fight in one
    head; the score is the mean of the heads;
  - the image read as within-image percentiles (grey, our ironbow and an S-like palette
    give the same ranks, rank correlation >= 0.99) instead of palette length.
Arms (`ARMS`): `ref` is HotCNN's hot-spot-only teacher (random positives and negatives); the other
eight cross loss (BCE, BCE + 0.5 x pair), heads (one, per source) and input (L palette length,
P percentile) with one sampler that draws half the negatives from the images of the positives,
so the pair loss has pairs and the BCE arms see the same rows.
Exam (source hold-out, three sources now): trained on two, scored on every row of the
third; AUC, recall at 2% of the held-out negatives and the mean within-image AUC, by variant. The
third source is Kaggle "Photovoltaic system thermography" (137 images, every module outlined and
flagged; 90 flagged, any defect type): small, so it is reported, not gated on.
Experts without training, on the same rows: v2, the panel level, and a robust PCA residual after
the method of the Kaggle set's own paper (Wang, Paynabar & Pacella 2022, J. Quality Technology
54(5)): the image's panels as rows of a matrix, split into a low-rank part (what many panels share,
such as the bright marks at their ends) and a sparse part; the panel's score is the 99th
percentile of its sparse part inside the frame, in the image's residual scale.
E-1 prior audit: per source, hot panels per image, how often hot panels sit next to hot
panels against the image's own rate (`local_neighbours`), and what family their neighbours are.
Scores (`score`): every full model on the S test panels and on the official training
panels.

Cache: one folder of .npy files (patches memory-mapped, shared by parallel workers), kept apart from
the results run because `server.sh fetch` brings a whole run back.

Usage: uv run --locked python -m solar.hotrank {cache,work,experts,score,summary} ...
"""

import argparse
import json
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from solar import extreal
from solar.data import DATA, TRAIN_DIR, list_stems, load_labelme
from solar.hotblob2 import MIN_PANELS, _robust_z, intensity_rgb, panel_parts
from solar.hotcnn import SCALE, colourize, jpeg_roundtrip, make_model, quads_of, stats_of
from solar.hotctx import base_channels, local_neighbours
from solar.masksnap import DARK
from solar.repro import provenance

KAGGLE = DATA / "external/kaggle_pvt"
SOURCES = ("pvhsd", "thermosolar", "kaggle_pvt")
BIG = ("pvhsd", "thermosolar")  # the gate; kaggle_pvt is reported only (90 positives)
TARGET = "hotspot"  # positives of the best HotCNN teacher; every Kaggle flag counts
KINDS = ("L", "P")  # palette length, within-image percentile
N_POS, N_NEG, N_PAIR = 152, 104, 76  # HotCNN's 152 + 104 a step; 76 negatives from pos images
PAIR_W = 0.5  # fixed before the run
RPCA_MIN = 8  # panels an image needs for the low-rank part to mean anything
SEEDS = (0, 1, 2)
ARMS = {
    "ref": {"sampler": "random", "pair": 0.0, "heads": False, "kind": "L"},
    **{
        f"{name}_{kind}": {"sampler": "image", "pair": pair, "heads": heads, "kind": kind}
        for kind in KINDS
        for name, pair, heads in (
            ("bce", 0.0, False),
            ("pair", PAIR_W, False),
            ("head", 0.0, True),
            ("both", PAIR_W, True),
        )
    },
}
ROW_KEYS = ("patches_L", "patches_P", "img_idx", "panel_idx", "label", "family", "v2", "rpca")
ROW_KEYS += ("level",)
IMG_KEYS = tuple(f"{k}_{kind}" for kind in KINDS for k in ("tmpl", "sigma", "lev_m", "lev_s"))
IMG_KEYS += ("img_stem", "img_variant", "img_source", "img_group", "img_fold")


def percentile_image(arr: np.ndarray, lit: np.ndarray) -> np.ndarray:
    """Each lit pixel replaced by its mid-rank among the image's lit pixels, on 0-255; 0 elsewhere.
    Any increasing map of the intensity gives the same image."""
    from scipy.stats import rankdata

    u = np.zeros(arr.shape, np.float32)
    v = arr[lit]
    if v.size:
        u[lit] = ((rankdata(v) - 0.5) / v.size * 255).astype(np.float32)
    return u


def rpca(m: np.ndarray, lam: float | None = None, tol: float = 1e-6, iters: int = 300):
    """Robust PCA, m = low rank + sparse, by the inexact augmented Lagrange multiplier method
    (Lin, Chen & Ma 2010; lambda 1 / sqrt(max(m.shape)) as Candes et al. 2011)."""
    m = np.asarray(m, np.float64)
    lam = 1 / np.sqrt(max(m.shape)) if lam is None else lam
    norm_f = np.linalg.norm(m) or 1.0
    two = np.linalg.norm(m, 2)
    y = m / max(two, np.abs(m).max() / lam, 1e-12)
    mu = 1.25 / max(two, 1e-12)
    mu_max, rho = mu * 1e7, 1.5
    s = np.zeros_like(m)
    low = np.zeros_like(m)
    for _ in range(iters):
        u, sig, vt = np.linalg.svd(m - s + y / mu, full_matrices=False)
        low = (u * np.maximum(sig - 1 / mu, 0)) @ vt
        t = m - low + y / mu
        s = np.sign(t) * np.maximum(np.abs(t) - lam / mu, 0)
        z = m - low - s
        y += mu * z
        mu = min(mu * rho, mu_max)
        if np.linalg.norm(z) / norm_f < tol:
            break
    return low, s


def rpca_scores(patches: list, sigma: float) -> np.ndarray:
    """Per panel the 99th percentile of the sparse part inside the frame (3 px off), each panel
    minus its median first and all over the image's residual scale; NaN without a patch or when
    the image has fewer than RPCA_MIN patches."""
    out = np.full(len(patches), np.nan, np.float32)
    rows = [i for i, p in enumerate(patches) if p is not None]
    if len(rows) < RPCA_MIN:
        return out
    m = np.stack([(patches[i] - np.median(patches[i])) / sigma for i in rows])
    _, s = rpca(m.reshape(len(rows), -1))
    s = s.reshape(m.shape)[:, 3:-3, 3:-3]
    out[rows] = np.percentile(s.reshape(len(rows), -1), 99, axis=1)
    return out


def level_scores(st: dict) -> np.ndarray:
    """The panel's median against the image's panels (whole-panel warmth)."""
    return np.array(
        [
            np.nan if p is None else (float(np.median(p)) - st["lev_m"]) / st["lev_s"]
            for p in st["patches"]
        ],
        np.float32,
    )


def _quads(polys: list) -> list:
    """`quads_of`, with outlines whose hull has fewer than four corners left out (a few Kaggle
    modules have two corners on one point)."""
    return [q if q is not None and len(q) == 4 else None for q in quads_of(polys)]


def _variants(rgb0: np.ndarray, grey: bool) -> list:
    """As `solar.extreal._cache_image`: grey images also through our ironbow and a JPEG."""
    out = [("orig", rgb0)]
    if grey:
        g = rgb0.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        out.append(("ironbow", jpeg_roundtrip(colourize(g, rgb0.max(axis=2) > DARK))))
    return out


def _both_stats(rgb: np.ndarray, quads: list, kinds=KINDS) -> tuple[dict, dict | None]:
    """The L and P statistics of one image (P None when `kinds` leaves it out)."""
    arr, _ = intensity_rgb(rgb)
    lit = rgb.max(axis=2) > DARK
    st_p = stats_of(percentile_image(arr, lit), lit, quads) if "P" in kinds else None
    return stats_of(arr, lit, quads), st_p


def audit_image(quads: list, lab: np.ndarray, fams: list) -> dict:
    """E-1 counts of one image : the target positives (`hot`), their
    present neighbours, how many are hot, the expectation if the image's hot panels were spread
    at its own rate, and how many neighbours are positives of other families only."""
    hot = (lab == 1) & np.array([TARGET in f or "defect" in f for f in fams])
    other = (lab == 1) & ~hot
    n, k = len(quads), int(hot.sum())
    rec = {"panels": n, "hot": k, "any": int((lab == 1).sum()), "slots": 0, "hot_nb": 0}
    rec |= {"exp": 0.0, "with_hot_nb": 0, "other_nb": 0, "with_other_nb": 0, "empty": 0}
    if k == 0 or n < 2:
        return rec
    nb = local_neighbours(quads)
    rate = (k - 1) / (n - 1)
    for i in np.flatnonzero(hot):
        js = [j for j in nb[i] if j >= 0]
        rec["empty"] += int((nb[i] < 0).sum())
        rec["slots"] += len(js)
        h = sum(bool(hot[j]) for j in js)
        o = sum(bool(other[j]) for j in js)
        rec["hot_nb"] += h
        rec["other_nb"] += o
        rec["with_hot_nb"] += h > 0
        rec["with_other_nb"] += o > 0
        rec["exp"] += len(js) * rate
    return rec


def audit_summary(recs: list[dict]) -> dict:
    per = np.array([r["hot"] for r in recs])
    pan = np.array([r["panels"] for r in recs])
    tot = {k: sum(r[k] for r in recs) for k in ("slots", "hot_nb", "exp", "with_hot_nb")}
    tot |= {k: sum(r[k] for r in recs) for k in ("other_nb", "with_other_nb", "empty")}
    w = per > 0
    rate = tot["hot_nb"] / max(tot["slots"], 1)
    spread = tot["exp"] / max(tot["slots"], 1)
    return {
        "images": len(recs),
        "panels_per_image_median": float(np.median(pan)) if len(pan) else None,
        "hot_total": int(per.sum()),
        "images_with_hot": int(w.sum()),
        "hot_per_image_given_any_median": float(np.median(per[w])) if w.any() else None,
        "hot_per_image_given_any_p90": float(np.percentile(per[w], 90)) if w.any() else None,
        "share_images_ge3": round(float((per >= 3).mean()), 3) if len(per) else None,
        "prevalence": round(float(per.sum() / max(pan.sum(), 1)), 4),
        "share_hot_with_hot_neighbour": round(tot["with_hot_nb"] / max(per.sum(), 1), 3),
        "hot_neighbour_rate": round(rate, 3),
        "hot_neighbour_rate_if_spread": round(spread, 3),
        "neighbour_lift": round(rate / max(spread, 1e-9), 2),
        "other_family_neighbour_share": round(tot["other_nb"] / max(tot["slots"], 1), 3),
        "share_hot_with_other_family_neighbour": round(tot["with_other_nb"] / max(per.sum(), 1), 3),
        "empty_slot_share": round(tot["empty"] / max(4 * per.sum(), 1), 3),
    }


def kaggle_images() -> list[dict]:
    out = []
    for ann in sorted(KAGGLE.glob("dataset_*/annotations/*.json")):
        img = next(iter(sorted(ann.parent.parent.glob(f"images/{ann.stem}.*"))), None)
        if img is not None:
            out.append({"source": "kaggle_pvt", "split": ann.parent.parent.name,
                        "path": str(img), "labels": str(ann)})  # fmt: skip
    return out


def kaggle_panels(rec: dict) -> tuple[list, np.ndarray, list]:
    inst = json.loads(Path(rec["labels"]).read_text("utf-8"))["instances"]
    polys = [[[c["x"], c["y"]] for c in i["corners"]] for i in inst]
    flag = [bool(i.get("defected_module", i.get("defected_modules", False))) for i in inst]
    return polys, np.array(flag, np.int8), [["defect"] if f else [] for f in flag]


def _v2(file: Path | None, rgb: np.ndarray, polys: list, quads: list) -> np.ndarray:
    """v2 of the polygons that have a quad (NaN for the others)."""
    ok = [i for i, q in enumerate(quads) if q is not None]
    out = np.full(len(polys), np.nan, np.float32)
    with tempfile.TemporaryDirectory() as d:
        if file is None:
            file = Path(d) / "v.png"
            Image.fromarray(rgb).save(file)
        parts = panel_parts(file, [polys[i] for i in ok])
    out[ok] = np.fmax(_robust_z(parts[:, 0]), _robust_z(parts[:, 1]))
    return out


def _cache_image(task):
    """One external image: (rec, audit, [(variant, stats L, stats P, v2, rpca, level, rows)],
    labels, families). PV-HSD and ThermoSolar keep HotCNN's rows (all positives, 16 negatives);
    Kaggle keeps every panel."""
    rec, polys, _, kinds = task
    if rec["source"] == "kaggle_pvt":
        polys, lab, fams = kaggle_panels(rec)
        if len(polys) < MIN_PANELS:
            return None
        rgb0 = np.asarray(Image.open(rec["path"]).convert("RGB"))
        spread = np.percentile(rgb0.max(axis=2).astype(int) - rgb0.min(axis=2), 95)
        quads = _quads(polys)
        variants = []
        for name, rgb in _variants(rgb0, spread < extreal.GREY_CHROMA):
            st_l, st_p = _both_stats(rgb, quads, kinds)
            v2 = _v2(Path(rec["path"]) if name == "orig" else None, rgb, polys, quads)
            rows = [i for i, p in enumerate(st_l["patches"]) if p is not None]
            variants.append((name, st_l, st_p, v2, rows))
    else:
        res = extreal._cache_image(task[:3])
        if res is None:
            return None
        rec, lab, fams, _, ext = res
        quads = _quads(polys)
        rgb0 = np.asarray(Image.open(rec["path"]).convert("RGB"))
        rgbs = dict(_variants(rgb0, rec["source"] == "thermosolar"))
        variants = []
        for name, st, v2, rows in ext:
            st_l, st_p = _both_stats(rgbs[name], quads, kinds)
            variants.append((name, st_l, st_p, v2, rows))
    out = []
    for name, st_l, st_p, v2, rows in variants:
        out.append((name, st_l, st_p, v2, rpca_scores(st_l["patches"], st_l["sigma"]),
                    level_scores(st_l), rows))  # fmt: skip
    return rec, audit_image(quads, lab, fams), out, lab, fams


def build_cache(cache_dir: Path, panels_from: Path, limit: int | None = None,
                kinds=KINDS) -> dict:  # fmt: skip
    """The RankNet cache in `cache_dir` from HotCNN's `panels.json` and the Kaggle outlines; writes
    `cache.json` and `e1_audit.json` there too. `kinds` ("L",) leaves the percentile input out
    (four times the patch size)."""
    det = {
        extreal._rel(k): v
        for k, v in json.loads((panels_from / "panels.json").read_text("utf-8"))["panels"].items()
    }
    have = tuple(s for s in BIG if extreal.SOURCES[s][0].exists())  # a local smoke: Kaggle only
    # the order of HotCNN's cache, so each image keeps its negatives (seed = its index)
    recs = [r for r in extreal.images(have) if extreal._rel(r["path"]) in det] if have else []
    recs += kaggle_images()
    if limit is not None:  # a smoke cache: the first few of each source
        per = max(limit // len(SOURCES), 1)
        recs = [r for s in SOURCES for r in [x for x in recs if x["source"] == s][:per]]
    grp = extreal.groups(recs)
    tasks = [(r, det.get(extreal._rel(r["path"])), i, kinds) for i, r in enumerate(recs)]
    drop = {f"_{k}" for k in KINDS if k not in kinds}
    acc = {k: [] for k in ROW_KEYS + IMG_KEYS if k[-2:] not in drop}
    audits = {s: [] for s in SOURCES}
    with ProcessPoolExecutor() as ex:
        for i, res in enumerate(ex.map(_cache_image, tasks, chunksize=4)):
            if res is None:
                continue
            rec, audit, variants, lab, fams = res
            audits[rec["source"]].append(audit)
            for name, st_l, st_p, v2, rp, lv, rows in variants:
                m = len(acc["img_stem"])
                for kind, st in (("L", st_l), ("P", st_p)):
                    if kind not in kinds:
                        continue
                    acc[f"tmpl_{kind}"].append(st["tmpl"].astype(np.float16))
                    for k in ("sigma", "lev_m", "lev_s"):
                        acc[f"{k}_{kind}"].append(st[k])
                acc["img_stem"].append(extreal._rel(rec["path"]))
                acc["img_variant"].append(name)
                acc["img_source"].append(rec["source"])
                acc["img_group"].append(grp[i])
                acc["img_fold"].append(extreal.fold_of(grp[i]))
                for r in rows:
                    target = TARGET in fams[r] or "defect" in fams[r]
                    for kind, st in (("L", st_l), ("P", st_p)):
                        if kind in kinds:
                            acc[f"patches_{kind}"].append(st["patches"][r].astype(np.float16))
                    acc["img_idx"].append(m)
                    acc["panel_idx"].append(r)
                    acc["label"].append(0 if lab[r] == 0 else (1 if target else 2))
                    acc["family"].append(",".join(sorted(set(fams[r]))))
                    acc["v2"].append(v2[r])
                    acc["rpca"].append(rp[r])
                    acc["level"].append(lv[r])
    cache_dir.mkdir(parents=True, exist_ok=True)
    dtypes = {"img_idx": np.int32, "panel_idx": np.int32, "label": np.int8, "img_fold": np.int8}
    for k, v in acc.items():
        if k.startswith(("patches", "tmpl")):
            a = np.stack(v)
        elif k in dtypes:
            a = np.array(v, dtypes[k])
        elif k in ("family", "img_stem", "img_variant", "img_source", "img_group"):
            a = np.array(v)
        else:
            a = np.array(v, np.float32)
        np.save(cache_dir / f"{k}.npy", a)
    lab = np.array(acc["label"])
    src = np.array(acc["img_source"])[np.array(acc["img_idx"])]
    var = np.array(acc["img_variant"])[np.array(acc["img_idx"])]
    stats = {
        "images": len(recs),
        "rows": len(lab),
        "by_source_variant": {
            f"{s}/{v}": {
                str(c): int(((src == s) & (var == v) & (lab == c)).sum()) for c in (0, 1, 2)
            }
            for s in SOURCES
            for v in ("orig", "ironbow")
            if ((src == s) & (var == v)).any()
        },
        "provenance": provenance(),
    }
    (cache_dir / "cache.json").write_text(json.dumps(stats, indent=1), "utf-8")
    e1 = {s: audit_summary(a) for s, a in audits.items() if a}
    (cache_dir / "e1_audit.json").write_text(json.dumps(e1, indent=1), "utf-8")
    return stats


class RankCache:
    def __init__(self, cache_dir: Path):
        for f in sorted(cache_dir.glob("*.npy")):
            mmap = "r" if f.stem.startswith("patches") else None
            setattr(self, f.stem, np.load(f, mmap_mode=mmap))
        self.row_source = self.img_source[self.img_idx]
        self.row_variant = self.img_variant[self.img_idx]

    def x(self, rows, kind: str, flip_rng=None) -> np.ndarray:
        """Base channels (`solar.hotcnn.channels`) of `rows` read in `kind` (L or P)."""
        rows = np.asarray(rows)
        m = self.img_idx[rows]
        p = np.asarray(getattr(self, f"patches_{kind}")[rows], np.float32)
        tmpl = getattr(self, f"tmpl_{kind}")[m].astype(np.float32)
        st = [getattr(self, f"{k}_{kind}")[m][:, None, None] for k in ("sigma", "lev_m", "lev_s")]
        x = base_channels(p, tmpl, *st)
        if flip_rng is not None:
            for axis in (-2, -1):
                f = flip_rng.random(len(rows)) < 0.5
                x[f] = np.flip(x[f], axis=axis)
        return np.ascontiguousarray(x)


def make_net(heads: int = 1):
    import torch
    from torch import nn

    class RankNet(nn.Module):
        """HotCNN's WideNet trunk with `heads` heads of its own head's shape; (n, heads) logits."""

        def __init__(self):
            super().__init__()
            self.f = make_model("wide", 2).f
            self.heads = nn.ModuleList(
                nn.Sequential(nn.Linear(384, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
                for _ in range(heads)
            )

        def forward(self, x):
            h = self.f(x)
            h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
            return torch.cat([hd(h) for hd in self.heads], dim=1)

    return RankNet()


def _negatives_by_image(cache: RankCache, neg: np.ndarray):
    img = cache.img_idx[neg]
    order = np.argsort(img, kind="stable")
    return order, img[order]


def train(cache: RankCache, run_dir: Path, tag: str, arm: str, sources, steps: int = 6000,
          seed: int = 0) -> Path:  # fmt: skip
    """One model of `arm` on the rows of `sources`; `run_dir/<tag>/model.pt` and `train.json`."""
    import torch

    cfg = ARMS[arm]
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sources = tuple(sources)
    use = np.isin(cache.row_source, sources)
    pos = np.flatnonzero(use & (cache.label == 1))
    neg = np.flatnonzero(use & (cache.label == 0))
    heads = len(sources) if cfg["heads"] else 1
    head_of = np.zeros(len(cache.label), np.int64)
    if cfg["heads"]:
        for h, s in enumerate(sources):
            head_of[cache.row_source == s] = h
    order, sorted_img = _negatives_by_image(cache, neg)
    pos_img = cache.img_idx[pos]
    lo = np.searchsorted(sorted_img, pos_img, "left")
    hi = np.searchsorted(sorted_img, pos_img, "right")
    rng = np.random.default_rng([seed, zlib.crc32(tag.encode())])
    net = make_net(heads).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=max(steps, 1))
    bce = torch.nn.BCEWithLogitsLoss()
    y = torch.from_numpy(np.r_[np.ones(N_POS), np.zeros(N_NEG)].astype(np.float32)).to(dev)
    log, paired_share = [], []
    net.train()
    for step in range(steps):
        pi = rng.integers(len(pos), size=N_POS)
        if cfg["sampler"] == "image":
            a, b = lo[pi[:N_PAIR]], hi[pi[:N_PAIR]]
            has = b > a
            k = np.minimum(a + np.floor(rng.random(N_PAIR) * np.maximum(b - a, 1)), len(order) - 1)
            spare = neg[rng.integers(len(neg), size=N_PAIR)]
            near = np.where(has, neg[order[k.astype(np.int64)]], spare)
            n_rows = np.r_[near, neg[rng.integers(len(neg), size=N_NEG - N_PAIR)]]
        else:
            has = np.zeros(N_PAIR, bool)
            n_rows = neg[rng.integers(len(neg), size=N_NEG)]
        rows = np.r_[pos[pi], n_rows]
        x = torch.from_numpy(cache.x(rows, cfg["kind"], flip_rng=rng)).to(dev)
        idx = torch.from_numpy(head_of[rows])[:, None].to(dev)
        logit = net(x).gather(1, idx).squeeze(1)
        loss = bce(logit, y)
        gap = None
        if cfg["pair"] > 0 and has.any():
            m = torch.from_numpy(has).to(dev)
            gap = (logit[:N_PAIR] - logit[N_POS : N_POS + N_PAIR])[m]
            loss = loss + cfg["pair"] * torch.nn.functional.softplus(-gap).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        paired_share.append(float(has.mean()))
        if step % 200 == 0 or step == steps - 1:
            e = {"step": step, "loss": round(loss.item(), 4)}
            if gap is not None:
                e["pair_gap"] = round(gap.mean().item(), 3)
            log.append(e)
            print(tag, step, e, flush=True)
    d = run_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save({"arm": arm, "cfg": cfg, "sources": sources, "heads": heads, "state": state,
                "scale": SCALE}, d / "model.pt")  # fmt: skip
    meta = {"tag": tag, "arm": arm, "cfg": cfg, "sources": sources, "steps": steps, "seed": seed}
    meta["scale"] = SCALE
    meta |= {
        "pos": len(pos),
        "neg": len(neg),
        "paired_share": round(float(np.mean(paired_share or [0])), 3),
    }
    meta |= {"log": log, "provenance": provenance()}
    (d / "train.json").write_text(json.dumps(meta), "utf-8")
    return d / "model.pt"


def load(path: Path, device: str = "cpu"):
    import torch

    obj = torch.load(path, map_location=device)
    if obj.get("scale", 1) != SCALE:  # the net takes any size: a wrong scale fails silently
        raise ValueError(f"{path} was trained at SOLAR_PATCH_SCALE={obj.get('scale', 1)}")
    net = make_net(obj["heads"])
    net.load_state_dict(obj["state"])
    net.kind = obj["cfg"]["kind"]
    return net.to(device).eval()


def predict(net, x: np.ndarray, device: str, batch: int = 2048) -> np.ndarray:
    """The mean of the heads' logits (fixed before the run)."""
    import torch

    out = np.empty(len(x), np.float32)
    with torch.no_grad():
        for a in range(0, len(x), batch):
            t = torch.from_numpy(x[a : a + batch]).to(device)
            out[a : a + batch] = net(t).mean(1).float().cpu().numpy()
    return out


def predict_heads(net, x: np.ndarray, device: str, batch: int = 2048) -> np.ndarray:
    """Every head's logits, (n, heads); `predict` is their mean."""
    import torch

    out = np.empty((len(x), len(net.heads)), np.float32)
    with torch.no_grad():
        for a in range(0, len(x), batch):
            t = torch.from_numpy(x[a : a + batch]).to(device)
            out[a : a + batch] = net(t).float().cpu().numpy()
    return out


def score_rows(net, cache: RankCache, rows: np.ndarray, device: str) -> np.ndarray:
    return np.concatenate(
        [predict(net, cache.x(rows[a : a + 8192], net.kind), device)
         for a in range(0, len(rows), 8192)] or [np.zeros(0, np.float32)]
    )  # fmt: skip


def _in_image_auc(score, lab, img) -> float | None:
    vals = []
    for m in np.unique(img):
        s = img == m
        p, n = score[s & (lab == 1)], score[s & (lab == 0)]
        if len(p) and len(n):
            vals.append(extreal._auc(p, n))
    return round(float(np.mean(vals)), 4) if vals else None


def exam_rows(cache: RankCache, rows: np.ndarray, score: np.ndarray) -> dict:
    """AUC, recall at 2% of the negatives and mean within-image AUC by source/variant (positives
    of other families, label 2, left out)."""
    lab = cache.label[rows]
    out = {}
    for s in SOURCES:
        for v in ("orig", "ironbow"):
            m = (cache.row_source[rows] == s) & (cache.row_variant[rows] == v) & (lab != 2)
            m &= np.isfinite(score)
            if not m.any():
                continue
            p, n = score[m & (lab == 1)], score[m & (lab == 0)]
            if not (len(p) and len(n)):
                continue
            out[f"{s}/{v}"] = {
                "pos": len(p),
                "neg": len(n),
                "auc": round(extreal._auc(p, n), 4),
                "recall_at_2pct": round(extreal._at_fp(p, n), 4),
                "in_image_auc": _in_image_auc(score[m], lab[m], cache.img_idx[rows][m]),
            }
    return out


def jobs(arms=tuple(ARMS), held_out=SOURCES, seeds=SEEDS) -> list[tuple]:
    """Seed by seed: every arm's hold-outs, then its model on all sources."""
    out = []
    for seed in seeds:
        out += [("loso", arm, held, seed) for arm in arms for held in held_out]
        out += [("full", arm, None, seed) for arm in arms]
    return out


def tag_of(job: tuple) -> str:
    kind, arm, held, seed = job
    return f"loso_{arm}_{held}_s{seed}" if kind == "loso" else f"full_{arm}_s{seed}"


def run_job(cache: RankCache, run_dir: Path, job: tuple, steps: int) -> None:
    import torch

    kind, arm, held, seed = job
    tag = tag_of(job)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_on = tuple(s for s in SOURCES if s != held)
    present = set(np.unique(cache.row_source))
    train_on = tuple(s for s in train_on if s in present)
    if not train_on:  # a smoke cache without the other sources
        (run_dir / tag).mkdir(parents=True, exist_ok=True)
        (run_dir / tag / "done").write_text("skipped: no training rows", "utf-8")
        return
    path = train(cache, run_dir, tag, arm, train_on, steps, seed)
    if kind == "loso":
        rows = np.flatnonzero((cache.row_source == held) & (cache.label != 2))
        net = load(path, dev)
        s = score_rows(net, cache, rows, dev)
        np.savez_compressed(run_dir / tag / "held_scores.npz", rows=rows, score=s)
        res = {
            "tag": tag,
            "arm": arm,
            "held": held,
            "seed": seed,
            "exam": exam_rows(cache, rows, s),
        }
        (run_dir / tag / "exam.json").write_text(json.dumps(res, indent=1), "utf-8")
    (run_dir / tag / "done").touch()


def work(cache_dir: Path, run_dir: Path, worker: int, workers: int, steps: int,
         only: int | None = None, arms=tuple(ARMS), held_out=SOURCES, seeds=SEEDS) -> int:  # fmt: skip
    """This worker's share of `jobs(arms, held_out, seeds)` (every `workers`-th), skipping
    finished ones."""
    import torch

    torch.set_num_threads(4)
    cache = RankCache(cache_dir)
    done = 0
    for j, job in enumerate(jobs(arms, held_out, seeds)[:only]):
        if j % workers != worker or (run_dir / tag_of(job) / "done").exists():
            continue
        run_job(cache, run_dir, job, steps)
        done += 1
    return done


def experts(cache_dir: Path, run_dir: Path) -> dict:
    """The experts without training on every row of each source (`experts_exam.json`), and the
    rows' table for local analysis (`rows.npz`: no patches)."""
    c = RankCache(cache_dir)
    rows = np.flatnonzero(c.label != 2)
    res = {}
    for name in ("v2", "rpca", "level"):
        res[name] = exam_rows(c, rows, np.asarray(getattr(c, name), np.float32)[rows])
    np.savez_compressed(
        run_dir / "rows.npz",
        source=c.row_source, variant=c.row_variant, img_idx=c.img_idx, panel_idx=c.panel_idx,
        label=c.label, family=c.family, v2=c.v2, rpca=c.rpca, level=c.level,
        img_stem=c.img_stem, img_group=c.img_group,
    )  # fmt: skip
    (run_dir / "experts_exam.json").write_text(json.dumps(res, indent=1), "utf-8")
    return res


def _image_inputs(rgb: np.ndarray, polys: list) -> tuple[dict, list, dict | None]:
    """One image's stats by kind, the polygons with a patch, and each kind's net input for them
    (None when fewer than MIN_PANELS have one)."""
    st = dict(zip(KINDS, _both_stats(rgb, _quads(polys)), strict=True))
    rows = [i for i, p in enumerate(st["L"]["patches"]) if p is not None]
    if len(rows) < MIN_PANELS:
        return st, rows, None
    x = {}
    for kind in KINDS:
        s = st[kind]
        p = np.stack([s["patches"][i] for i in rows]).astype(np.float32)
        x[kind] = base_channels(p, s["tmpl"], np.float32(s["sigma"]), np.float32(s["lev_m"]),
                                np.float32(s["lev_s"]))  # fmt: skip
    return st, rows, x


def _image_scores(nets: dict, rgb: np.ndarray, polys: list, dev: str) -> dict:
    """Every net's score, rpca and level for every polygon of one image (NaN where none)."""
    st, rows, x = _image_inputs(rgb, polys)
    out = {k: np.full(len(polys), np.nan, np.float32) for k in list(nets) + ["rpca", "level"]}
    if x is None:
        return out
    for tag, net in nets.items():
        out[tag][rows] = predict(net, x[net.kind], dev)
    out["rpca"] = rpca_scores(st["L"]["patches"], st["L"]["sigma"])
    out["level"] = level_scores(st["L"])
    return out


def score(run_dir: Path, outlines: Path, limit: int | None = None) -> dict:
    """Every finished full model on the S test panels (`<tag>/test_scores.npz`: key, i, score, as
    `solar.extreal.score_test`; `test_experts.npz`) and on the official training IR panels, grey
    and ironbow as the `solar.hotcnn` cache (`official_scores.npz`: stem, variant, panel_idx, label, one
    column per model, rpca, level)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tags = sorted(d.name for d in run_dir.glob("full_*") if (d / "done").exists())
    nets = {t: load(run_dir / t / "model.pt", dev) for t in tags}
    polys = json.loads(outlines.read_text("utf-8"))
    cols = {k: [] for k in tags + ["rpca", "level"]}
    keys, idx = [], []
    for k in sorted(polys)[:limit]:
        rgb = np.asarray(Image.open(DATA / "test_set" / k).convert("RGB"))
        s = _image_scores(nets, rgb, polys[k], dev)
        keys += [k] * len(polys[k])
        idx += list(range(len(polys[k])))
        for c, v in cols.items():
            v.append(s[c])
    for t in tags:
        np.savez_compressed(run_dir / t / "test_scores.npz", key=np.array(keys), i=np.array(idx),
                            score=np.concatenate(cols[t]))  # fmt: skip
    np.savez_compressed(run_dir / "test_experts.npz", key=np.array(keys), i=np.array(idx),
                        rpca=np.concatenate(cols["rpca"]), level=np.concatenate(cols["level"]))  # fmt: skip
    off = {k: [] for k in ["stem", "variant", "panel_idx", "label"] + tags + ["rpca", "level"]}
    for stem in list_stems(TRAIN_DIR, "IR")[:limit]:
        objs = load_labelme(TRAIN_DIR / "IR" / "label" / f"{stem}.json")
        if len(objs) < MIN_PANELS:
            continue
        pl = [o["points"] for o in objs]
        rgb0 = np.asarray(Image.open(TRAIN_DIR / "IR" / "image" / f"{stem}.jpg").convert("RGB"))
        for variant, rgb in (("grey", rgb0), ("ironbow", _variants(rgb0, True)[1][1])):
            s = _image_scores(nets, rgb, pl, dev)
            off["stem"] += [stem] * len(pl)
            off["variant"] += [variant] * len(pl)
            off["panel_idx"] += list(range(len(pl)))
            off["label"] += [int(o["label"] == "hotspot") for o in objs]
            for c in tags + ["rpca", "level"]:
                off[c].append(s[c])
    np.savez_compressed(
        run_dir / "official_scores.npz",
        **{k: (np.concatenate(v) if k in tags + ["rpca", "level"] else np.array(v))
           for k, v in off.items()},
    )  # fmt: skip
    return {"models": len(tags), "test_panels": len(keys), "official_panels": len(off["stem"])}


def _flips(x: np.ndarray) -> list[np.ndarray]:
    """x and its flips along each patch axis and both, as `RankCache.x` draws them in training."""
    return [x, *(np.ascontiguousarray(np.flip(x, axis=a)) for a in (-1, -2, (-2, -1)))]


def score_heads(run_dir: Path, outlines: Path, tags: list[str], limit: int | None = None,
                out: str = "test_heads.npz", shift: tuple = (0, 0), tta: bool = False) -> dict:  # fmt: skip
    """Each head of the models `tags` on the S test panels, not averaged (one score per source): `<tag>/<out>` with key, i, logits (n, heads; NaN where the image has
    no score) and the model's sources in head order. `score`'s files stay as they are. A tag may be a
    path below `run_dir`. Item 3's fixed-weight re-inference: `shift` moves every outline by (dx, dy)
    pixels; `tta` averages the logits over the four flips training drew from (`RankCache.x`)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {t: load(run_dir / t / "model.pt", dev) for t in tags}
    polys = json.loads(outlines.read_text("utf-8"))
    dx, dy = shift
    res = {t: [] for t in tags}
    keys, idx = [], []
    for k in sorted(polys)[:limit]:
        rgb = np.asarray(Image.open(DATA / "test_set" / k).convert("RGB"))
        pl = [[[x + dx, y + dy] for x, y in p] for p in polys[k]]
        _, rows, x = _image_inputs(rgb, pl)
        n = len(pl)
        keys += [k] * n
        idx += list(range(n))
        for t, net in nets.items():
            v = np.full((n, len(net.heads)), np.nan, np.float32)
            if x is not None:
                xs = _flips(x[net.kind]) if tta else [x[net.kind]]
                v[rows] = np.mean([predict_heads(net, a, dev) for a in xs], axis=0)
            res[t].append(v)
    for t in tags:
        sources = json.loads((run_dir / t / "train.json").read_text("utf-8"))["sources"]
        np.savez_compressed(run_dir / t / out, key=np.array(keys), i=np.array(idx),
                            logits=np.concatenate(res[t]), sources=np.array(sources))  # fmt: skip
    return {"models": len(tags), "test_panels": len(keys)}


def summary(run_dir: Path) -> dict:
    """Seed means of every arm's hold-out cells and the paired gains over `ref` (same seed)."""
    ex = {}
    for f in sorted(run_dir.glob("loso_*/exam.json")):
        r = json.loads(f.read_text("utf-8"))
        for cell, v in r["exam"].items():
            if cell.split("/")[0] == r["held"]:
                ex.setdefault(r["arm"], {}).setdefault(cell, {})[r["seed"]] = v
    out = {}
    for arm, cells in ex.items():
        out[arm] = {}
        for cell, by_seed in cells.items():
            rec = {}
            for metric in ("auc", "recall_at_2pct", "in_image_auc"):
                vals = [v[metric] for v in by_seed.values() if v.get(metric) is not None]
                ref = ex.get("ref", {}).get(cell, {})
                gains = [v[metric] - ref[s][metric] for s, v in by_seed.items()
                         if s in ref and v.get(metric) is not None and ref[s].get(metric) is not None]  # fmt: skip
                rec[metric] = round(float(np.mean(vals)), 4) if vals else None
                rec[f"{metric}_seeds"] = len(vals)
                rec[f"{metric}_gain"] = round(float(np.mean(gains)), 4) if gains else None
                rec[f"{metric}_gain_sd"] = (
                    round(float(np.std(gains, ddof=1)), 4) if len(gains) > 1 else None
                )
            out[arm][cell] = rec
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1), "utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "work", "experts", "score", "score-heads", "summary"])
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--panels-from", type=Path, help="cache: HotCNN's run with panels.json")
    ap.add_argument("--limit", type=int, default=None, help="cache, score: first N images (smoke)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--only", type=int, default=None, help="work: the first N jobs (smoke)")
    ap.add_argument("--outlines", type=Path, help="score: test IR outlines JSON")
    ap.add_argument("--kinds", default="L,P", help="cache: the inputs kept")
    ap.add_argument("--arms", default=",".join(ARMS), help="work: the arms trained")
    ap.add_argument("--held", default=",".join(SOURCES), help="work: the sources held out ('': only the models on every source)")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="work: the seeds")
    ap.add_argument("--tags", default="", help="score-heads: the models, comma-separated")
    ap.add_argument("--out", default="test_heads.npz", help="score-heads: the file in each model")
    ap.add_argument("--shift", default="0,0", help="score-heads: dx,dy pixels for every outline")
    ap.add_argument("--tta", action="store_true", help="score-heads: mean over the four flips")
    a = ap.parse_args()
    if a.run_dir is not None:
        a.run_dir.mkdir(parents=True, exist_ok=True)
    if a.cmd == "cache":
        kinds = tuple(a.kinds.split(","))
        print(json.dumps(build_cache(a.cache_dir, a.panels_from, a.limit, kinds), indent=1))
    elif a.cmd == "work":
        arms, held = tuple(a.arms.split(",")), tuple(h for h in a.held.split(",") if h)
        seeds = tuple(int(x) for x in a.seeds.split(","))
        print(work(a.cache_dir, a.run_dir, a.worker, a.workers, a.steps, a.only, arms, held, seeds))
    elif a.cmd == "experts":
        print(json.dumps(experts(a.cache_dir, a.run_dir), indent=1))
    elif a.cmd == "score":
        print(score(a.run_dir, a.outlines, a.limit))
    elif a.cmd == "score-heads":
        shift = tuple(float(v) for v in a.shift.split(","))
        print(score_heads(a.run_dir, a.outlines, a.tags.split(","), a.limit, a.out, shift, a.tta))
    else:
        print(json.dumps(summary(a.run_dir), indent=1))


if __name__ == "__main__":
    main()

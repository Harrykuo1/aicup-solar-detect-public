"""Context model: a panel read
together with its own neighbours, each kept apart (the column
input is only a pixel median of up to four neighbours).

Neighbours (`local_neighbours`, the image's own outline geometry only): the nearest
panel on each side along the panel's long axis and on each side across it, centres 0.5-1.5 panel
lengths (widths) away and under half a width (length) off the axis; four slots, -1 when empty.
Cache (`build_cache`): the rows of HotCNN's cache (the same images, outlines, variants and kept
negatives, through `solar.extreal._cache_image`), restricted to negatives and positives with a
hot-spot box (the teacher of the best HotCNN model), each with its four neighbours' rectified
patches, the column median `nbr` and image top, so the base, column and context arms
train on one table.
Model (`make_net`): one WideNet trunk (`solar.hotcnn.make_model("wide", 2)`, base channels)
embeds the panel and every present neighbour; the panel's embedding attends over its neighbours'
(plus an along/across embedding); a small head reads [panel, context, panel - context, has any].
Training as HotCNN's real-positive run (152 positives and 104 negatives a step, AdamW, one cycle).
Exam (`loso`, source hold-out): each arm trained on one source, scored on the other's
rows (AUC, recall at 2% of the negatives, by variant). Test scores (`score_test`) in the layout
the exam reads.

Usage: uv run --locked python -m solar.hotctx {cache,train,score,loso} --run-dir RUN ...
"""

import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from solar import extreal
from solar.data import DATA
from solar.hotblob2 import MIN_PANELS
from solar.hotcnn import (
    CLIP,
    INPUTS,
    Cache,
    H,
    W,
    image_stats,
    load_model,
    make_model,
    predict,
    quads_of,
)
from solar.hotcnn import train as train_cnn
from solar.repro import provenance

SLOTS = 4  # along -, along +, across -, across +
KIND = (0, 0, 1, 1)
D = 128
N_POS, N_NEG = 152, 104  # as HotCNN (solar.hotcnn.train, synth none)
SOURCES = ("pvhsd", "thermosolar")
ARMS = ("base", "column", "ctx")


def _axes(q):
    q = np.asarray(q, float)
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    i = int(np.argmin(sides))
    a = (q[(i + 2) % 4] + q[(i + 3) % 4]) / 2 - (q[i] + q[(i + 1) % 4]) / 2
    length = float(np.linalg.norm(a))
    return q.mean(axis=0), a / (length + 1e-9), length, float(min(sides))


def local_neighbours(quads: list) -> np.ndarray:
    """(n, 4) indices of each panel's nearest neighbour along its long axis (below, above) and
    across it (below, above in the perpendicular), -1 where there is none."""
    n = len(quads)
    out = np.full((n, SLOTS), -1, np.int64)
    geo = [None if q is None else _axes(q) for q in quads]
    cen = np.array([g[0] if g else (np.nan, np.nan) for g in geo])
    for i, g in enumerate(geo):
        if g is None:
            continue
        c, a, length, width = g
        b = np.array([-a[1], a[0]])
        d = cen - c
        t, s = d @ a, d @ b
        along = (np.abs(t) > 0.5 * length) & (np.abs(t) < 1.5 * length) & (np.abs(s) < 0.5 * width)
        across = (np.abs(s) > 0.5 * width) & (np.abs(s) < 1.5 * width) & (np.abs(t) < 0.5 * length)
        for slot, (m, v) in enumerate(
            (
                (along & (t < 0), -t),
                (along & (t > 0), t),
                (across & (s < 0), -s),
                (across & (s > 0), s),
            )
        ):
            m = m.copy()
            m[i] = False
            if m.any():
                cand = np.flatnonzero(m)
                out[i, slot] = int(cand[np.argmin(v[cand])])
    return out


def base_channels(p, tmpl, sigma, lev_m, lev_s) -> np.ndarray:
    """`solar.hotcnn.channels` (base inputs) for a stack of patches of one image each:
    p (..., H, W) and per-row image stats broadcast over the leading axes."""
    med = np.median(p, axis=(-2, -1), keepdims=True)
    c0 = (p - med - tmpl) / sigma
    c1 = (p - lev_m) / lev_s
    return np.clip(np.stack([c0, c1], axis=-3), -CLIP, CLIP).astype(np.float32)


def _ctx_image(task):
    res = extreal._cache_image(task)
    if res is None:
        return None
    rec, lab, fams, _, variants = res
    nb = local_neighbours(quads_of(task[1]))
    out = []
    for name, st, v2, rows in variants:
        keep = [r for r in rows if lab[r] == 0 or "hotspot" in fams[r]]
        patches = st["patches"]
        nbp = np.zeros((len(keep), SLOTS, H, W), np.float16)
        mask = np.zeros((len(keep), SLOTS), bool)
        for n, r in enumerate(keep):
            for s, j in enumerate(nb[r]):
                if j >= 0 and patches[j] is not None:
                    nbp[n, s] = patches[j]
                    mask[n, s] = True
        out.append((name, st, v2, keep, nbp, mask))
    return rec, lab, fams, out


def build_cache(run_dir: Path, panels_from: Path, limit: int | None = None) -> Path:
    """The context cache in `run_dir/cache.npz` from `panels_from/panels.json` (HotCNN's)."""
    det = {
        extreal._rel(k): v
        for k, v in json.loads((panels_from / "panels.json").read_text("utf-8"))["panels"].items()
    }
    recs = [r for r in extreal.images() if extreal._rel(r["path"]) in det][:limit]
    grp = extreal.groups(recs)
    tasks = [(r, det[extreal._rel(r["path"])], i) for i, r in enumerate(recs)]
    per_row = ("patches", "img_idx", "label", "v2", "family", "nbr", "nbr_n", "nb", "nb_mask")
    per_img = ("tmpl", "sigma", "lev_m", "lev_s", "top", "stem", "variant", "fold", "source")
    acc = {k: [] for k in per_row + per_img}
    with ProcessPoolExecutor() as ex:
        for i, res in enumerate(ex.map(_ctx_image, tasks, chunksize=4)):
            if res is None:
                continue
            rec, lab, fams, variants = res
            for name, st, v2, keep, nbp, mask in variants:
                m = len(acc["tmpl"])
                acc["tmpl"].append(st["tmpl"].astype(np.float16))
                for k in ("sigma", "lev_m", "lev_s", "top"):
                    acc[k].append(st[k])
                acc["stem"].append(rec["path"])
                acc["variant"].append(name)
                acc["fold"].append(extreal.fold_of(grp[i]))
                acc["source"].append(rec["source"])
                for n, r in enumerate(keep):
                    nb = st["nbr"][r]
                    acc["patches"].append(st["patches"][r].astype(np.float16))
                    acc["nbr"].append(
                        np.zeros((H, W), np.float16) if nb is None else nb.astype(np.float16)
                    )
                    acc["nbr_n"].append(st["nbr_n"][r])
                    acc["img_idx"].append(m)
                    acc["label"].append(int(lab[r]))
                    acc["v2"].append(v2[r])
                    acc["family"].append(",".join(sorted(set(fams[r]))))
                    acc["nb"].append(nbp[n])
                    acc["nb_mask"].append(mask[n])
    out = run_dir / "cache.npz"
    np.savez_compressed(
        out,
        patches=np.stack(acc["patches"]),
        img_idx=np.array(acc["img_idx"], np.int32),
        label=np.array(acc["label"], np.int8),
        v2=np.array(acc["v2"], np.float32),
        family=np.array(acc["family"]),
        nbr=np.stack(acc["nbr"]),
        nbr_n=np.array(acc["nbr_n"], np.int8),
        nb=np.stack(acc["nb"]),
        nb_mask=np.stack(acc["nb_mask"]),
        tmpl=np.stack(acc["tmpl"]),
        sigma=np.array(acc["sigma"], np.float32),
        lev_m=np.array(acc["lev_m"], np.float32),
        lev_s=np.array(acc["lev_s"], np.float32),
        top=np.array(acc["top"], np.float32),
        img_stem=np.array(acc["stem"]),
        img_variant=np.array(acc["variant"]),
        img_fold=np.array(acc["fold"], np.int8),
        img_source=np.array(acc["source"]),
    )
    lab = np.array(acc["label"])
    mask = np.stack(acc["nb_mask"])
    stats = {
        "images": len(recs),
        "rows": len(lab),
        "positive": int((lab == 1).sum()),
        "negative": int((lab == 0).sum()),
        "neighbours_per_row": round(float(mask.sum(1).mean()), 2),
        "rows_without_neighbours": int((~mask.any(1)).sum()),
        "provenance": provenance(),
    }
    (run_dir / "cache.json").write_text(json.dumps(stats, indent=1), "utf-8")
    return out


class CtxCache(Cache):
    def x_ctx(self, rows, flip_rng=None):
        """(panel channels (n, 2, H, W), neighbour channels (n, 4, 2, H, W), mask (n, 4))."""
        rows = np.asarray(rows)
        m = self.img_idx[rows]
        stats = [a[m][:, None, None] for a in (self.sigma, self.lev_m, self.lev_s)]
        tmpl = self.tmpl[m].astype(np.float32)
        own = base_channels(self.patches[rows].astype(np.float32), tmpl, *stats)
        s5 = [a[:, None] for a in stats]
        nb = base_channels(self.nb[rows].astype(np.float32), tmpl[:, None], *s5)
        mask = self.nb_mask[rows].copy()
        nb[~mask] = 0
        if flip_rng is not None:  # one flip for the panel and its neighbours together
            for n in range(len(rows)):
                if flip_rng.random() < 0.5:
                    own[n], nb[n] = own[n][:, ::-1].copy(), nb[n][:, :, ::-1].copy()
                if flip_rng.random() < 0.5:
                    own[n], nb[n] = own[n][:, :, ::-1].copy(), nb[n][:, :, :, ::-1].copy()
        return np.ascontiguousarray(own), np.ascontiguousarray(nb), mask


def make_net():
    import torch
    from torch import nn

    class CtxNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = make_model("wide", INPUTS["base"]).f
            self.emb = nn.Linear(384, D)
            self.kind = nn.Embedding(2, D)
            self.register_buffer("kinds", torch.tensor(KIND))
            self.q, self.k, self.v = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
            self.head = nn.Sequential(
                nn.Linear(3 * D + 1, 64), nn.ReLU(inplace=True), nn.Linear(64, 1)
            )

        def encode(self, x):
            h = self.f(x)
            return self.emb(torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1))

        def forward(self, own, nb, mask):
            b = own.shape[0]
            flat = mask.reshape(-1)
            e = self.encode(torch.cat([own, nb.reshape(-1, *nb.shape[2:])[flat]]))
            e0 = e[:b]
            en = torch.zeros(b * SLOTS, e.shape[1], device=e.device, dtype=e.dtype)
            en[flat] = e[b:]
            en = en.view(b, SLOTS, -1) + self.kind(self.kinds)
            att = (self.q(e0)[:, None] * self.k(en)).sum(-1) / D**0.5
            w = torch.softmax(att.masked_fill(~mask, -1e9), dim=1) * mask
            ctx = (w[..., None] * self.v(en)).sum(1)
            has = mask.any(1, keepdim=True).to(e.dtype)
            return self.head(torch.cat([e0, ctx, e0 - ctx, has], dim=1)).squeeze(1)

    return CtxNet()


def _rows(cache: CtxCache, sources=None) -> tuple[np.ndarray, np.ndarray]:
    use = np.ones(len(cache.label), bool)
    if sources:
        use &= np.isin(cache.img_source[cache.img_idx], list(sources))
    return np.flatnonzero(use & (cache.label == 1)), np.flatnonzero(use & (cache.label == 0))


def train(cache: CtxCache, run_dir: Path, tag: str, steps: int = 6000, seed: int = 0, sources=None):
    """One context model on the rows of `sources` (all when None); `run_dir/<tag>/hotcnn_all.pt`."""
    import torch

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pos, neg = _rows(cache, sources)
    rng = np.random.default_rng([seed, zlib.crc32(tag.encode())])
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=max(steps, 1))
    lossf = torch.nn.BCEWithLogitsLoss()
    y = torch.from_numpy(np.r_[np.ones(N_POS), np.zeros(N_NEG)].astype(np.float32)).to(dev)
    log = []
    net.train()
    for step in range(steps):
        rows = np.concatenate([rng.choice(pos, N_POS), rng.choice(neg, N_NEG)])
        own, nb, mask = (torch.from_numpy(a).to(dev) for a in cache.x_ctx(rows, flip_rng=rng))
        loss = lossf(net(own, nb, mask), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(loss.item(), 4)})
            print(tag, step, log[-1]["loss"], flush=True)
    d = run_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save({"arch": "ctx", "state": state}, d / "hotcnn_all.pt")
    meta = {"tag": tag, "steps": steps, "seed": seed, "sources": sources, "pos": len(pos)}
    meta |= {"neg": len(neg), "log": log, "provenance": provenance()}
    (d / "train_all.json").write_text(json.dumps(meta), "utf-8")
    return d / "hotcnn_all.pt"


def load(path: Path, device: str = "cpu"):
    import torch

    net = make_net()
    net.load_state_dict(torch.load(path, map_location=device)["state"])
    return net.to(device).eval()


def score_rows(net, cache: CtxCache, rows: np.ndarray, device: str, batch: int = 1024):
    import torch

    out = np.empty(len(rows), np.float32)
    with torch.no_grad():
        for a in range(0, len(rows), batch):
            t = (torch.from_numpy(v).to(device) for v in cache.x_ctx(rows[a : a + batch]))
            out[a : a + batch] = net(*t).float().cpu().numpy()
    return out


def score_image(net, rgb: np.ndarray, polygons: list, device: str = "cpu") -> np.ndarray:
    """Logit of every polygon of one image (NaN where it cannot be rectified or the image has
    too few panels for a template), as `solar.hotcnn.score_image`."""
    import torch

    quads = quads_of(polygons)
    st = image_stats(rgb, quads)
    out = np.full(len(polygons), np.nan, np.float32)
    rows = [i for i, p in enumerate(st["patches"]) if p is not None]
    if len(rows) < MIN_PANELS:
        return out
    nb = local_neighbours(quads)
    own = np.stack([st["patches"][i] for i in rows]).astype(np.float32)
    nbp = np.zeros((len(rows), SLOTS, H, W), np.float32)
    mask = np.zeros((len(rows), SLOTS), bool)
    for n, i in enumerate(rows):
        for s, j in enumerate(nb[i]):
            if j >= 0 and st["patches"][j] is not None:
                nbp[n, s], mask[n, s] = st["patches"][j], True
    stats = [np.float32(st[k]) for k in ("sigma", "lev_m", "lev_s")]
    a = base_channels(own, st["tmpl"], *stats)
    b = base_channels(nbp, st["tmpl"], *stats)
    b[~mask] = 0
    with torch.no_grad():
        for c in range(0, len(rows), 512):
            t = [torch.from_numpy(v[c : c + 512]).to(device) for v in (a, b, mask)]
            out[rows[c : c + 512]] = net(*t).float().cpu().numpy()
    return out


def score_test(run_dir: Path, tag: str, outlines: Path, limit: int | None = None) -> dict:
    """`solar.extreal.score_test` for a context model: `<tag>/test_scores.npz` (key, i, score)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(run_dir / tag / "hotcnn_all.pt", dev)
    polys = json.loads(outlines.read_text("utf-8"))
    keys, idx, score = [], [], []
    for k in sorted(polys)[:limit]:
        rgb = np.asarray(Image.open(DATA / "test_set" / k).convert("RGB"))
        s = score_image(net, rgb, polys[k], dev)
        keys += [k] * len(s)
        idx += list(range(len(s)))
        score.append(s)
    np.savez_compressed(
        run_dir / tag / "test_scores.npz",
        key=np.array(keys),
        i=np.array(idx),
        score=np.concatenate(score),
    )
    return {"tag": tag, "panels": len(keys)}


def loso(run_dir: Path, arm: str, seed: int = 0, steps: int = 6000) -> dict:
    """Source hold-out for one arm: trained on one source, scored on every row of the
    other; AUC and recall at 2% of the held-out negatives, by held-out source and variant.
    Writes `loso_<arm>_s<seed>.json`."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = CtxCache(run_dir / "cache.npz")
    src = cache.img_source[cache.img_idx]
    var = cache.img_variant[cache.img_idx]
    res = {"arm": arm, "seed": seed, "steps": steps, "held_out": {}}
    for held in SOURCES:
        train_on = tuple(s for s in SOURCES if s != held)
        tag = f"loso_{arm}_{held}_s{seed}"
        pos, neg = _rows(cache, train_on)
        rows = np.flatnonzero((src == held) & (cache.label >= 0))
        if not (len(pos) and len(neg) and len(rows)):  # a smoke cache of one source
            res["held_out"][held] = "skipped: no rows"
            continue
        if arm == "ctx":
            net = load(train(cache, run_dir, tag, steps, seed, train_on), dev)
        else:  # HotCNN on the same rows
            full = cache.label
            cache.label = np.where(np.isin(src, train_on), full, -1).astype(np.int8)
            try:
                path = train_cnn(cache, "all", run_dir, steps=steps, seed=seed, synth="none",
                                 arch="wide", tag=tag, inputs=arm)  # fmt: skip
            finally:
                cache.label = full
            net = load_model(path, dev)
        if arm == "ctx":
            s = score_rows(net, cache, rows, dev)
        else:
            s = np.concatenate(
                [
                    predict(net, cache.x(rows[a : a + 4096], inputs=arm), dev)
                    for a in range(0, len(rows), 4096)
                ]
            )
        lab = cache.label[rows]
        for v in np.unique(var[rows]):
            m = var[rows] == v
            pos, neg = s[m & (lab == 1)], s[m & (lab == 0)]
            res["held_out"][f"{held}/{v}"] = {
                "pos": len(pos),
                "neg": len(neg),
                "auc": round(extreal._auc(pos, neg), 4),
                "recall_at_2pct": round(extreal._at_fp(pos, neg), 4),
            }
    res["provenance"] = provenance()
    (run_dir / f"loso_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), "utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train", "score", "loso"])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--panels-from", type=Path, help="cache: the run with panels.json")
    ap.add_argument("--limit", type=int, default=None, help="cache, score: first N images (smoke)")
    ap.add_argument("--tag", default="ctx")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", choices=ARMS, default="ctx")
    ap.add_argument("--outlines", type=Path, help="score: IR outlines JSON ({key: [points]})")
    a = ap.parse_args()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    if a.cmd == "cache":
        print(build_cache(a.run_dir, a.panels_from, a.limit))
    elif a.cmd == "train":
        print(train(CtxCache(a.run_dir / "cache.npz"), a.run_dir, a.tag, a.steps, a.seed))
    elif a.cmd == "score":
        print(score_test(a.run_dir, a.tag, a.outlines, a.limit))
    else:
        print(json.dumps(loso(a.run_dir, a.arm, a.seed, a.steps), indent=1))


if __name__ == "__main__":
    main()

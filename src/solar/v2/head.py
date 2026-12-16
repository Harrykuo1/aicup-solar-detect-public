"""The linear heads of the colour hotspots: the ones a head scores lowest go back to normal panels
(the drop head), and normal panels another head scores highest become hotspots (the add head).

A head is an ensemble of eight logistic members (`solar.v2.head_fit`) on the hot-panel score v2,
RankNet's score and the first 8 / 16 / 32 / 64 principal components of RankNet's pooled trunk,
fitted so that tau x the mean probability over each group of panels meets the group's weak label
(learning from label proportions). RankNet is the `full_ref` arm (three seeds, taught by external
real labels only): its score is `mean_ref` (each seed's logit z-scored with constants in the head
file, then averaged) and its trunk, pooled by mean and by max, is the embedding. Every constant is
in the head file (the z-scores, the embedding's centring and components, each member's scaling and
weights); nothing is fitted here.

What the drop picks, as far as measured features tell: panels RankNet does not call a local fault,
of low v2, with no dark-framed white square or ring; part of them look like the others on every
measured feature and only RankNet's trunk tells them apart.

The drop (`hot.head_drop` of the build), on the final colour outlines as the submission writes them:
every colour hotspot is scored, and the `n` lowest go back to normal panels; an image's last colour
hotspot stays. A tie at the cut leaves the tied group out; a box that cannot be scored (no rectified
patch) stays.

With `panel`: a physical panel (`solar.v2.tracks`, from the image content only) the head drops a
frame of goes back to normal on every colour frame, an image's last hotspot included.

The add (`hot.head_add`): the same kind of head, refitted on more groups, scores every normal panel
of the colour frames on the final outlines whose share of black background is at most `black_max`
(`solar.hotcnn.black_share`), and the `n` it scores highest become hotspots; a tie at the cut leaves
the tied group out.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from solar.hotblob2 import head_whole_ties, hot_scores_v2
from solar.hotcnn import black_share
from solar.masksnap import load_mask
from solar.v2.common_unit import NDIGITS

_NETS = {}


def load_head(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def head_prob(v2: np.ndarray, cnn: np.ndarray, emb: np.ndarray, head: dict) -> np.ndarray:
    """The ensemble's probability per row: v2 floored at 0 and
    log1p'd, the cnn's NaN filled, the embedding centred and projected (a row without a full
    embedding gets zero components), each member's own scaling and weights."""
    v2f = np.log1p(np.clip(np.nan_to_num(v2, nan=0.0), 0, None))
    cnn = np.nan_to_num(cnn, nan=float(head["cnn_fill"]))
    ok = np.isfinite(emb).all(1)
    e = np.where(ok[:, None], emb, 0.0)
    e = (e - head["emb_mu"]) / head["emb_sd"]
    out = np.zeros(len(v2))
    for j in range(int(head["members"])):
        pc = e @ head["vt"][: int(head[f"n{j}"])].T
        pc[~ok] = 0.0
        x = np.stack([v2f, cnn, *pc.T], axis=1)
        x = ((x - head[f"m{j}"]) / head[f"s{j}"]).astype(np.float64)
        th = head[f"theta{j}"]
        out += 1 / (1 + np.exp(-(x @ th[:-1] + th[-1])))
    return out / int(head["members"])


def choose(scored: list, n: int) -> list:
    """The drop list from `scored` [(p, key, i)] of the hotspots (p NaN: not scored): the `n`
    lowest, an image's last hotspot kept; the group tied at the cut left out."""
    left = {}
    for _, k, _ in scored:
        left[k] = left.get(k, 0) + 1
    cands = sorted((s for s in scored if np.isfinite(s[0])), key=lambda s: s[0])
    chosen = []
    for p, k, i in cands:
        if len(chosen) == n:
            break
        if left[k] > 1:
            chosen.append((p, k, i))
            left[k] -= 1
    if chosen and len(chosen) == n:
        cut = chosen[-1][0]
        rest = {(k, i) for _, k, i in chosen}
        if any(p == cut and (k, i) not in rest for p, k, i in cands):
            chosen = [c for c in chosen if c[0] != cut]
    return [(k, i) for _, k, i in chosen]


def _image(task):
    """v2, RankNet's mean_ref score and the pooled trunks of every outline of one image (NaN where
    a panel cannot be rectified; no score when the image has too few panels, as RankNet's)."""
    import torch

    from solar.hotctx import base_channels
    from solar.hotrank import MIN_PANELS, _both_stats, _quads
    from solar.hotrank import load as load_net

    path, polys, nets, net_mu, net_sd = task
    if tuple(nets) not in _NETS:  # once per worker
        torch.set_num_threads(1)
        _NETS[tuple(nets)] = [load_net(p) for p in nets]
    loaded = _NETS[tuple(nets)]
    n = len(polys)
    v2 = hot_scores_v2(path, polys)
    rgb = np.asarray(Image.open(path).convert("RGB"))
    st, _ = _both_stats(rgb, _quads(polys), kinds=("L",))
    rows = [i for i, p in enumerate(st["patches"]) if p is not None]
    cnn = np.full(n, np.nan)
    emb = np.full((n, 384 * len(loaded)), np.nan, np.float32)
    if rows:
        p = np.stack([st["patches"][i] for i in rows]).astype(np.float32)
        x = base_channels(p, st["tmpl"], np.float32(st["sigma"]), np.float32(st["lev_m"]),
                          np.float32(st["lev_s"]))  # fmt: skip
        logits, pooled = [], []
        with torch.no_grad():
            t = torch.from_numpy(x)
            for net in loaded:
                h = net.f(t)
                h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
                pooled.append(h.numpy())
                logits.append(torch.cat([hd(h) for hd in net.heads], dim=1).mean(1).numpy())
        emb[rows] = np.concatenate(pooled, axis=1)
        if len(rows) >= MIN_PANELS:
            z = [
                (lg.astype(float) - m) / s for lg, m, s in zip(logits, net_mu, net_sd, strict=True)
            ]
            cnn[rows] = np.mean(z, axis=0)
    return v2, cnn, emb


def score(view: dict, keys: list, root, head: dict, nets: list, workers=None) -> dict:
    """{key: head probability per outline} for the images `keys` of `view` ({key: outlines})."""
    tasks = [(root / k, view[k], nets, head["net_mu"], head["net_sd"]) for k in keys]
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        return {
            k: head_prob(*inp, head) for k, inp in zip(keys, ex.map(_image, tasks), strict=True)
        }


def panel_mates(track: dict, dropped: list, hot: set) -> list:
    """The hotspots `hot` {(key, index)} on the physical panels (`track` {(key, index): id}) of
    `dropped`, besides `dropped`, sorted."""
    gone = {track[x] for x in dropped if x in track}
    done = set(dropped)
    return sorted(x for x in hot if x not in done and track.get(x) in gone)


def _view(pred: dict) -> dict:
    """The IR outlines as the submission writes them."""
    return {
        k: [[[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]] for o in v]
        for k, v in pred.items()
        if k.split("/")[1] == "IR" and v
    }  # fmt: skip


def _black(task):
    path, polys = task
    return black_share(np.asarray(Image.open(path).convert("RGB")), polys)


def add_head(pred: dict, root, model, nets: list, n: int, black_max: float, reason: str,
             workers=None) -> dict:  # fmt: skip
    """The add head on the colour IR frames of `pred` (in place); returns the counts."""
    head = load_head(model)
    view = _view(pred)
    keys = [k for k in sorted(view) if load_mask(root / k)[1]]
    prob = score(view, keys, root, head, [str(p) for p in nets], workers)
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        black = dict(zip(keys, ex.map(_black, [(root / k, view[k]) for k in keys]), strict=True))
    normal = [(k, i) for k in keys for i, o in enumerate(pred[k]) if o["label"] == "solar_panel"]
    cands = [(float(prob[k][i]), k, i) for k, i in normal
             if np.isfinite(prob[k][i]) and black[k][i] <= black_max]  # fmt: skip
    chosen = head_whole_ties(cands, n, key=lambda t: -t[0])
    for _, k, i in chosen:
        pred[k][i]["label"], pred[k][i]["reason"] = "hotspot", reason
    tau = float(head["tau"])
    ps = np.array([p for p, _, _ in chosen]) if chosen else np.zeros(0)
    return {
        "frames": len(keys),
        "normal": len(normal),
        "pool": len(cands),
        "added": len(chosen),
        "images": len({k for _, k, _ in chosen}),
        "soft_added": round(float(tau * ps.mean()), 4) if len(ps) else None,
        "soft_at_cut": round(float(tau * ps.min()), 4) if len(ps) else None,
    }


def drop_head(pred: dict, root, model, nets: list, n: int, panel=False, workers=None) -> dict:
    """The drop head on the colour IR frames of `pred` (in place); returns the counts."""
    head = load_head(model)
    view = _view(pred)
    keys = [k for k in sorted(view) if load_mask(root / k)[1]]
    prob = score(view, keys, root, head, [str(p) for p in nets], workers)
    scored = [(float(prob[k][i]), k, i) for k in keys for i, o in enumerate(pred[k])
              if o["label"] == "hotspot"]  # fmt: skip
    dropped = choose(scored, n)
    for k, i in dropped:
        pred[k][i]["label"] = "solar_panel"
        pred[k][i].pop("reason", None)
    tau = float(head["tau"])
    ps = np.array([prob[k][i] for k, i in dropped]) if dropped else np.zeros(0)
    out = {
        "frames": len(keys),
        "hotspots": len(scored),
        "not_scored": sum(not np.isfinite(p) for p, _, _ in scored),
        "dropped": len(dropped),
        "images": len({k for k, _ in dropped}),
        "soft_dropped": round(float(tau * ps.mean()), 4) if len(ps) else None,
        "soft_at_cut": round(float(tau * ps.max()), 4) if len(ps) else None,
    }
    if panel:  # the tracks on the outlines as written, every IR frame offered
        from solar.v2.tracks import physical_panels

        pp = physical_panels({k: [{"points": p} for p in v] for k, v in view.items()}, root,
                             workers=workers)  # fmt: skip
        hot = {(k, i) for k in pp["keys"] for i, o in enumerate(pred[k]) if o["label"] == "hotspot"}
        mates = panel_mates(pp["track"], dropped, hot)
        for k, i in mates:
            pred[k][i]["label"] = "solar_panel"
            pred[k][i].pop("reason", None)
        out |= {
            "panels": len({pp["track"][x] for x in dropped if x in pp["track"]}),
            "mate_panels": len({pp["track"][x] for x in mates}),
            "mates_dropped": len(mates),
            "mate_images": len({k for k, _ in mates}),
            "images_left_without_hotspot": sum(
                not any(o["label"] == "hotspot" for o in pred[k]) for k in {k for k, _ in mates}
            ),
        }
    return out

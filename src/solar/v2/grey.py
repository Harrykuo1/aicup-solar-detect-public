"""The grey close-shot rule: in a grey IR close shot (fewer than `far_min` objects), a hotspot whose
version-2 score is above `v2_max` goes back to normal, even when it is the image's last; with
`keep_crack_scenes`, not when the EO image of the same scene has a crack.

What it picks: the panel far hotter than the typical panel of its own image (robust z of the
3x3 peak above the image template and the panel's own plane, above 7.5, the gate's coarse value),
in a scene whose EO shows no broken panel.

Source, with `keep_crack_scenes`: the official training set. Of its 810 grey close shots, 70% carry
no hotspot; where the hottest panel is above 7.5, it is labelled in 154 of 159 EO crack scenes (97%)
and in 26 of 111 scenes without a crack (23%), under the break-even share of about 0.35 (half the
hotspot F1). So send it in crack scenes, not elsewhere. Without it, the cap holds in every grey
close shot. The panels at or under `v2_max` stay as they are.

`pick_grey_close` changes which panel a sent grey close shot sends: RankNet's top one under the cap
instead of the v2 hottest.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from solar.hotblob2 import hot_scores_v2
from solar.masksnap import load_mask
from solar.v2.common_unit import NDIGITS


def drop_grey_close_hot(
    pred: dict, root, v2_max: float, far_min: int = 50, keep_crack_scenes: bool = False
) -> dict:
    """Relabel the grey close shots' hotspots above `v2_max` to normal, in place. Counts."""
    images = removed = left_empty = crack_scenes = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or len(objs) >= far_min:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hot or load_mask(root / key)[1]:
            continue
        eo = pred.get(key.replace("/IR/", "/EO/"), [])
        if keep_crack_scenes and any(o["label"] == "crack" for o in eo):
            crack_scenes += 1
            continue
        images += 1
        v2 = hot_scores_v2(root / key, [o["points"] for o in objs])
        for i in hot:
            if np.isfinite(v2[i]) and v2[i] > v2_max:
                objs[i]["label"] = "solar_panel"
                objs[i].pop("reason", None)
                removed += 1
        left_empty += not any(o["label"] == "hotspot" for o in objs)
    out = {"images": images, "removed": removed, "images_left_without_hot": left_empty}
    if keep_crack_scenes:
        out["crack_scenes_kept"] = crack_scenes
    return out


def cover_grey_close(
    pred: dict,
    root,
    v2_max: float,
    reason: str,
    far_min: int = 50,
    v2_min: float | None = None,
    top_only: bool = False,
) -> dict:
    """The grey close shots' text cover: on the final outlines, every grey close shot that sends no
    hotspot sends its hottest panel at or under `v2_max`. Relabels in place.

    Why: the scorer zeroes the whole text when one cause category has no matched answer (kit 7.5), and
    one category's answers are moderate hottest panels of the grey close shots. Without `v2_min` there
    is no floor: every image whose answers may hold the category gets one panel; the cost is the extra
    panels that are not answers.

    `v2_min`: an image whose hottest panel under the cap is below it gets no cover. The category's
    answers have a v2 around the gate (4.178) that moves by 1-2 with the outlines; a coarse floor under
    the gate keeps them and leaves out the cool images. With it, a tie at the top also leaves the image
    out (no box order).

    `top_only`: an image whose hottest panel is over the cap (so the cover would fall back to its second
    hottest) gets no cover."""
    images = covered = no_candidate = below_floor = tied = not_top = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or len(objs) >= far_min:
            continue
        if any(o["label"] == "hotspot" for o in objs) or load_mask(root / key)[1]:
            continue
        images += 1
        v2 = hot_scores_v2(root / key, [o["points"] for o in objs])
        ok = [i for i in range(len(objs)) if np.isfinite(v2[i]) and v2[i] <= v2_max]
        if not ok:
            no_candidate += 1
            continue
        if top_only and any(np.isfinite(x) and x > v2_max for x in v2):
            not_top += 1
            continue
        i = max(ok, key=lambda j: v2[j])  # without a floor, ties go to the first box
        if v2_min is not None and v2[i] < v2_min:
            below_floor += 1
            continue
        if v2_min is not None and sum(v2[j] == v2[i] for j in ok) > 1:
            tied += 1
            continue
        objs[i]["label"], objs[i]["reason"] = "hotspot", reason
        covered += 1
    out = {"images": images, "covered": covered, "no_candidate": no_candidate}
    out |= {"not_top": not_top} if top_only else {}
    return out if v2_min is None else out | {"below_floor": below_floor, "tied": tied}


def standout_grey_close(
    pred: dict,
    root,
    gate: float,
    gap: float,
    skip: set,
    far_min: int = 50,
    min_gap: float | None = None,
    keep: set = frozenset(),
) -> dict:
    """A grey close hotspot over the `gate` that does not stand out from its shot's second hottest panel
    by `gap` goes back to a normal panel. The cover's and the strip rule's own hotspots (`skip`,
    {(key, index)}) stay. v2 is read on the outlines as the file writes them (two decimals). With
    `min_gap`, every grey close hotspot but the strip rule's (`keep`) must also stand out by `min_gap`,
    the cover's included. In place; counts."""
    images = dropped = dropped_min = 0
    for key, objs in pred.items():
        if (
            key.split("/")[1] != "IR"
            or not objs
            or len(objs) >= far_min
            or load_mask(root / key)[1]
        ):
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot" and (key, i) not in keep]
        if not hot:
            continue
        polys = [
            [[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]]
            for o in objs
        ]
        v2 = hot_scores_v2(root / key, polys)
        images += 1
        for i in hot:
            others = [v2[j] for j in range(len(objs)) if j != i and np.isfinite(v2[j])]
            if not others or not np.isfinite(v2[i]):
                continue
            g = v2[i] - max(others)
            if (key, i) not in skip and v2[i] > gate and g < gap:
                dropped += 1
            elif min_gap is not None and g < min_gap:
                dropped_min += 1
            else:
                continue
            objs[i]["label"] = "solar_panel"
            objs[i].pop("reason", None)
    out = {"images": images, "dropped": dropped}
    return out | ({"dropped_min_gap": dropped_min} if min_gap is not None else {})


def pair_grey_close(
    pred: dict, root, v2_max: float, gap: float, v2_min: float, reason: str, far_min: int = 50
) -> dict:
    """A grey close shot that sends its hottest panel under `v2_max` (on the
    final outlines) also sends the second hottest when it is within `gap` of it and at least
    `v2_min`: the outlines move the v2 of two near panels by 1-2, so which is the hotter one is a
    coin toss. A second place tied with the third leaves the image as it is."""
    images = added = 0
    for key, objs in pred.items():
        if key.split("/")[1] != "IR" or not objs or len(objs) >= far_min:
            continue
        if not any(o["label"] == "hotspot" for o in objs) or load_mask(root / key)[1]:
            continue
        images += 1
        v2 = hot_scores_v2(root / key, [o["points"] for o in objs])
        ok = sorted((i for i in range(len(objs)) if np.isfinite(v2[i]) and v2[i] <= v2_max),
                    key=lambda j: -v2[j])  # fmt: skip
        if len(ok) < 2:
            continue
        a, b = ok[0], ok[1]
        if len(ok) > 2 and v2[ok[2]] == v2[b]:
            continue
        if objs[a]["label"] != "hotspot" or objs[b]["label"] == "hotspot":
            continue
        if v2[a] - v2[b] <= gap and v2[b] >= v2_min:
            objs[b]["label"], objs[b]["reason"] = "hotspot", reason
            added += 1
    return {"images": images, "added": added}


_NETS = {}  # per scoring worker


def _ref_logits(task):
    """Every net's logit for every outline of one image, NaN where none (one row per net): the
    scoring of `solar.v3.pu._s_image`, here so v2 imports only its allowed modules."""
    import torch
    from PIL import Image

    from solar.hotctx import base_channels
    from solar.hotrank import MIN_PANELS, _both_stats, _quads, predict
    from solar.hotrank import load as load_net

    path, polys, nets = task
    if tuple(nets) not in _NETS:  # once per worker
        torch.set_num_threads(1)
        _NETS[tuple(nets)] = [load_net(p) for p in nets]
    out = np.full((len(nets), len(polys)), np.nan, np.float32)
    rgb = np.asarray(Image.open(path).convert("RGB"))
    st, _ = _both_stats(rgb, _quads(polys), kinds=("L",))
    rows = [i for i, p in enumerate(st["patches"]) if p is not None]
    if len(rows) < MIN_PANELS:
        return out
    p = np.stack([st["patches"][i] for i in rows]).astype(np.float32)
    x = base_channels(p, st["tmpl"], np.float32(st["sigma"]), np.float32(st["lev_m"]),
                      np.float32(st["lev_s"]))  # fmt: skip
    for j, net in enumerate(_NETS[tuple(nets)]):
        out[j, rows] = predict(net, x, "cpu")
    return out


def pick_grey_close(
    pred: dict, root, nets: list, v2_max: float, far_min: int = 50, workers=None
) -> dict:
    """A grey close shot that sends one hotspot sends instead the panel RankNet's
    `ref` (external data only) scores highest among those with v2 at or under `v2_max` (the cap is kept);
    the number of hotspots does not change. On the final outlines, as the submission writes them.

    What it picks: the panel the external hot spot model sees as the most hot-spot-like, not the
    one with the highest peak. Source: the official training set, where ref's top-1 is the labelled
    panel in 244 of 245 grey close shots (v2's hottest: 152). Each net's logit is standardised
    over every grey close panel, then the nets are averaged; a tie at the top, or no
    candidate, leaves the image as it is."""
    view = {  # the IR outlines as the submission writes them
        k: [[[round(float(x), NDIGITS), round(float(y), NDIGITS)] for x, y in o["points"]] for o in v]
        for k, v in pred.items()
        if k.split("/")[1] == "IR" and v and len(v) < far_min
    }  # fmt: skip
    keys = [k for k in sorted(view) if not load_mask(root / k)[1]]
    tasks = [(root / k, view[k], [str(p) for p in nets]) for k in keys]
    with ProcessPoolExecutor(workers or min(6, os.cpu_count() or 1)) as ex:
        logits = list(ex.map(_ref_logits, tasks, chunksize=4))
    allv = np.concatenate(logits, axis=1)
    mu, sd = np.nanmean(allv, axis=1, keepdims=True), np.nanstd(allv, axis=1, keepdims=True)
    images = changed = kept = left = 0
    for k, lg in zip(keys, logits, strict=True):
        hot = [i for i, o in enumerate(pred[k]) if o["label"] == "hotspot"]
        if len(hot) != 1:
            continue
        images += 1
        z = np.mean((lg - mu) / sd, axis=0)
        v2 = hot_scores_v2(root / k, view[k])
        idx = np.flatnonzero(np.isfinite(v2) & (v2 <= v2_max) & np.isfinite(z))
        win = idx[z[idx] == z[idx].max()] if len(idx) else idx
        if len(win) != 1:
            left += 1
            continue
        t, h = int(win[0]), hot[0]
        if t == h:
            kept += 1
            continue
        pred[k][t]["label"] = "hotspot"
        if "reason" in pred[k][h]:
            pred[k][t]["reason"] = pred[k][h]["reason"]
        pred[k][h]["label"] = "solar_panel"
        pred[k][h].pop("reason", None)
        changed += 1
    return {"frames": len(keys), "images": images, "kept": kept, "changed": changed,
            "no_candidate_or_tie": left}  # fmt: skip

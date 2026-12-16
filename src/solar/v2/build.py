"""The base build: a submission from raw test predictions, with no frozen list of panels.

The steps: selection at fixed thresholds, the version-2 hot rules (`solar.hotblob2`),
snapping to the black background, 4 points with the edge fit, the anomaly dedupe, corner fusion,
the IR normal NMS, the colour IR seams and the reason sentences. `hot.white_add` (`solar.v2.white`) comes after the overlap removals; `hot.grey_close_max` (`solar.v2.grey`) after the
grey keep-top; `eo_crack_vote` (`solar.v2.crack`) right after the selection;
`hot.common_unit_drop` (`solar.v2.common_unit`) after the end dedupe, on the final outlines; `hot.grey_close_pick` (`solar.v2.grey`)
last, before the reasons.
`STEPS` holds the order; the JSON config (`configs/v2/build_*.json`, checked by `check_config`)
turns each step on and sets it, so the same program builds from the v2 models by swapping the
config. Paths in the config are relative to the repo.

Writes <out>/submission.json (the official checker runs on it) and <out>/manifest.json; never
writes under submissions/ and never touches the ledger: an upload is made from <out> by hand.

Usage: uv run --locked python -m solar.v2.build --config configs/v2/build_v1equiv.json --out DIR
"""

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import Polygon

from solar.data import DATA, REPO, TEST_DIR, split_keys
from solar.fusion import fuse_modality
from solar.hotblob2 import (
    add_edge_hot_panels,
    add_hot_by,
    cell_scores,
    drop_hot_panels,
    hot_scores_v2,
    keep_top_hot,
    relabel_hot_panels_v2,
    spot_own_scores,
)
from solar.masksnap import load_mask, snap_image
from solar.postprocess import (
    dedupe_same_class,
    distinct_reasons,
    keep_labels,
    nms_normals,
    same_reason,
    sample_style,
    select_all,
)
from solar.repro import provenance
from solar.seams import PUSH_SIDES, close_seams, push_to_black, trim_to_black
from solar.submit import OFFICIAL_CHECKER, TEST_LIST, dump_submission, official_check
from solar.v2.common_unit import drop_common_unit
from solar.v2.consensus import consensus_drop, head_scores
from solar.v2.crack import member_cracks, vote_cracks
from solar.v2.final_clean import dedupe_exact, drop_normals_on_anomalies
from solar.v2.grey import (
    cover_grey_close,
    drop_grey_close_hot,
    pair_grey_close,
    pick_grey_close,
    standout_grey_close,
)
from solar.v2.head import add_head, drop_head
from solar.v2.owner import drop_owner
from solar.v2.strip import add_grey_close_strips
from solar.v2.white import add_white

ROOT = DATA / "test_set"
ANOM = {"EO": "crack", "IR": "hotspot"}
SNAP = {"labels": ["solar_panel", "crack", "hotspot"], "reach": 6.0, "min_iou": 0.7}
STEPS = (  # the order of `solar.build_submission.main`
    "select",  # always
    "eo_crack_vote",  # which EO panels are cracks: 2 of 3 plain seeds
    "keep_labels",
    "hot_relabel",
    "hot_spot_drop",
    "hot_edge_add",
    "hot_cell_add",
    "hot_grey_keep_top",
    "hot_grey_close_max",  # after the keep-top, so it sees each image's one panel
    "snap",
    "sample_style",  # always: 4 points from the top-left, clockwise, normal panels first
    "dedupe_anomalies",
    "eo_corner_median",
    "eo_owner_drop",  # on the final EO outlines, only normal boxes
    "ir_normal_nms",
    "hot_white_add",  # after the overlap removals
    "ir_corner_median",
    "hot_grey_close_max_final",  # the grey close cap on the final outlines, as the cover reads them
    "hot_grey_close_cover",  # the grey close text cover, on the final outlines
    "hot_grey_close_pair",  # the near second panel of a grey close shot
    "hot_grey_close_strip",  # the bypass strip panels, after the cover, only adds
    "hot_grey_close_standout",  # a grey send over the gate that does not stand out goes
    "ir_colour_close_seams",
    "dedupe_anomalies_end",  # after every relabel
    "hot_common_unit_drop",  # on the final colour outlines
    "hot_head_drop",  # the drop head, on the final colour outlines
    "hot_head_add",  # the add head, after the drop
    "hot_consensus_scores",  # both heads on these outlines, for the drop after the reasons
    "hot_head_add2",  # a later refit adds the next ones, after the first add
    "hot_head_drop2",  # a later refit drops the next lowest colour hotspots, after the adds
    "hot_grey_close_pick",  # which panel a sent grey close shot sends, on the final outlines
    "dedupe_anomalies_last",  # after the head steps too (test_096: cell add + head add)
    "ir_colour_trim",  # after every relabel, so the labels are those of the untrimmed outlines
    "ir_colour_push",  # colour sides on the last non-black line, out onto the black one
    "ir_colour_sides",  # those sides to the fractional PIL convention, side by side
    "exact_dedupe",  # a polygon given twice with the same label is kept once
    "page40_drop",  # slides p40, a normal box on an anomaly box (IoU >= iou) is dropped
    "hot_far_from_primary",  # the far hotspots where the primary's build put them
    "hot_far_gap",  # a grey far shot sends its hotspot only when the top v2 clears the second
    "eo_border",  # EO normal vertices on the photo border onto its frame line, last
    "reasons",  # always
    "hot_consensus_drop",  # one colour hotspot per photo back, on the file's outlines
)
KEYS = {  # config key -> its own keys (None: a plain value)
    "note": None,
    "predictions": {"EO", "IR"},
    # the grey far shots' IR from another model; their hotspots from the primary
    "ir_far": {"predictions", "min_panels", "hot_from_primary"},
    "eo_far": {"predictions", "min_panels"},  # the far shots' EO from another inference
    "eo_crack_vote": {"members", "min_votes", "min_iou"},
    "thresholds": None,
    "keep_labels": None,
    "hot": {
        "z",
        "colour_z",
        "top1_min",
        "spot_drop",
        "edge_add",
        "cell_add",
        "grey_keep_top",
        "grey_close_max",
        "grey_close_max_final",
        "grey_close_crack_keep",
        "grey_close_cover",
        "grey_close_cover_min",
        "grey_close_cover_top_only",
        "white_add",
        "common_unit_drop",
        "head_drop",
        "head_add",
        "head_add2",
        "head_drop2",
        "grey_close_pair",
        "grey_close_strip",
        "grey_close_standout",
        "grey_close_pick",
        "far_gap",
        "consensus_drop",
    },
    "snap": {"labels", "reach", "min_iou"},
    "fit_edges": None,
    "dedupe_anomalies": None,
    "eo_corner_median": None,
    "eo_owner_drop": {"ratio", "inside", "iou", "cover"},
    "ir_normal_nms": None,
    "ir_corner_median": None,
    "ir_colour_close_seams": None,
    "ir_colour_trim": None,
    "ir_colour_push": None,
    "ir_colour_sides": {"left", "right", "top", "bottom"},
    "dedupe_anomalies_end": None,
    "dedupe_anomalies_last": None,
    "exact_dedupe": None,
    "page40_drop": {"iou"},
    "eo_border": None,
    # far_like_colour: grey IR shots with this many final outlines or more keep the
    # `ranked` hotspot sentence (every training far hotspot is of that family), not `grey_hotspot`
    "reasons": {"ranked", "grey_hotspot", "same", "far_like_colour"},
}
HOT_KEYS = {  # hot rule -> (its keys, the required ones)
    "spot_drop": ({"min", "keep_above"}, {"min", "keep_above"}),
    "cell_add": ({"min", "v2_min"}, {"min"}),
    "white_add": (
        {"model", "n", "logit_min", "white_min", "black_max"},
        {"model", "white_min", "black_max"},
    ),
    "common_unit_drop": ({"n", "per_panel"}, {"n", "per_panel"}),
    "head_drop": ({"model", "nets", "n", "panel"}, {"model", "nets", "n"}),
    "head_add": ({"model", "nets", "n", "black_max"},) * 2,
    "head_add2": ({"model", "nets", "n", "black_max"},) * 2,
    "head_drop2": ({"model", "nets", "n"},) * 2,
    "grey_close_pair": ({"v2_max", "gap", "v2_min"},) * 2,
    "grey_close_strip": (
        {"d_min", "step_min", "uni_min", "edge_tol"},
        {"d_min", "step_min", "uni_min"},
    ),
    "grey_close_pick": ({"nets", "v2_max"},) * 2,
    "grey_close_standout": ({"gate", "gap", "min_gap"}, {"gate", "gap"}),
    # drop_appended: a hotspot `hot_far_from_primary` appended (no outline to take)
    # is deleted, not turned normal, when the gap sends the image back (test_272)
    "far_gap": ({"min_gap", "min_panels", "drop_appended"}, {"min_gap", "min_panels"}),
    # the add / drop heads, the P1 weights (path, SHA-256, box floor), the peak cap,
    # the break-even probability and the add head's black-share gate (`solar.v2.consensus`);
    # trim_adds: the add head's own hotspots below that probability go back too;
    # trim_both_heads: every colour hotspot both heads score below it goes back
    "consensus_drop": (
        {
            "add_model",
            "drop_model",
            "nets",
            "p1",
            "p1_sha256",
            "p1_min_conf",
            "peak_max",
            "p_max",
            "black_max",
            "trim_adds",
            "trim_both_heads",
        },
        {
            "add_model",
            "drop_model",
            "nets",
            "p1",
            "p1_sha256",
            "p1_min_conf",
            "peak_max",
            "p_max",
            "black_max",
        },
    ),
}


def check_config(cfg: dict) -> None:
    """Raise ValueError on an unknown or missing key, or on options that need another one."""

    def keys(d, allowed, where):
        extra = sorted(set(d) - set(allowed))
        if extra:
            raise ValueError(f"{where}: unknown keys {extra}")

    keys(cfg, KEYS, "config")
    for k in ("predictions", "thresholds", "reasons"):
        if cfg.get(k) is None:
            raise ValueError(f"config: {k} is required")
    for k, sub in KEYS.items():
        if sub is not None and cfg.get(k) is not None:
            keys(cfg[k], sub, k)
    if set(cfg["predictions"]) != {"EO", "IR"}:
        raise ValueError("predictions: needs EO and IR")
    if "ranked" not in cfg["reasons"]:
        raise ValueError("reasons: ranked is required")
    hot = cfg.get("hot") or {}
    for k, (sub, required) in HOT_KEYS.items():
        if hot.get(k) is not None:
            keys(hot[k], sub, f"hot.{k}")
            missing = sorted(required - set(hot[k]))
            if missing:
                raise ValueError(f"hot.{k}: {', '.join(missing)} is required")
    if hot and hot.get("z") is None:
        raise ValueError("hot: z is required")
    w = hot.get("white_add")
    if w is not None and (w.get("n") is None) == (w.get("logit_min") is None):
        raise ValueError("hot.white_add: one of n and logit_min is required")
    vote = cfg.get("eo_crack_vote")
    if vote is not None and not vote.get("members"):
        raise ValueError("eo_crack_vote: members is required")
    if hot.get("edge_add") is not None and hot.get("colour_z") is None:
        raise ValueError("hot.edge_add needs hot.colour_z (its upper end)")
    if hot.get("grey_close_cover_top_only") and hot.get("grey_close_cover") is None:
        raise ValueError("hot.grey_close_cover_top_only needs hot.grey_close_cover")
    if hot.get("grey_close_cover_min") is not None and hot.get("grey_close_cover") is None:
        raise ValueError("hot.grey_close_cover_min needs hot.grey_close_cover (its cap)")
    if hot.get("grey_close_max_final") and hot.get("grey_close_max") is None:
        raise ValueError("hot.grey_close_max_final needs hot.grey_close_max (the cap it moves)")
    flc = cfg["reasons"].get("far_like_colour")
    if flc is not None and (not isinstance(flc, int) or cfg["reasons"].get("grey_hotspot") is None):
        raise ValueError("reasons.far_like_colour: an int, and needs reasons.grey_hotspot")
    if hot.get("common_unit_drop") is not None and hot.get("colour_z") is None:
        raise ValueError("hot.common_unit_drop needs hot.colour_z (its pool's gate)")
    if (cfg.get("eo_corner_median") or cfg.get("ir_corner_median")) and not cfg.get("fit_edges"):
        raise ValueError("eo_corner_median and ir_corner_median need fit_edges")
    sides = cfg.get("ir_colour_sides")
    if sides is not None and set(sides) != KEYS["ir_colour_sides"]:
        raise ValueError("ir_colour_sides: left, right, top and bottom are required")
    p40 = cfg.get("page40_drop")
    if p40 is not None and set(p40) != KEYS["page40_drop"]:
        raise ValueError("page40_drop: iou is required")
    far = cfg.get("ir_far")
    if far is not None and not {"predictions", "min_panels"} <= set(far):
        raise ValueError("ir_far: predictions and min_panels are required")
    eo_far = cfg.get("eo_far")
    if eo_far is not None and set(eo_far) != KEYS["eo_far"]:
        raise ValueError("eo_far: predictions and min_panels are required")
    own = cfg.get("eo_owner_drop")
    if own is not None and set(own) != KEYS["eo_owner_drop"]:
        raise ValueError("eo_owner_drop: ratio, inside, iou and cover are required")


def plan(cfg: dict) -> list[str]:
    """The steps the config turns on, in `STEPS` order."""
    check_config(cfg)
    hot = cfg.get("hot") or {}
    on = {
        "select": True,
        "eo_crack_vote": cfg.get("eo_crack_vote") is not None,
        "keep_labels": cfg.get("keep_labels") is not None,
        "hot_relabel": bool(hot),
        "hot_spot_drop": hot.get("spot_drop") is not None,
        "hot_edge_add": hot.get("edge_add") is not None,
        "hot_cell_add": hot.get("cell_add") is not None,
        "hot_grey_keep_top": bool(hot.get("grey_keep_top")),
        "hot_grey_close_max": hot.get("grey_close_max") is not None
        and not hot.get("grey_close_max_final"),
        "hot_grey_close_max_final": hot.get("grey_close_max") is not None
        and bool(hot.get("grey_close_max_final")),
        "snap": cfg.get("snap") is not None,
        "sample_style": True,
        "dedupe_anomalies": bool(cfg.get("dedupe_anomalies")),
        "eo_corner_median": cfg.get("eo_corner_median") is not None,
        "eo_owner_drop": cfg.get("eo_owner_drop") is not None,
        "ir_normal_nms": cfg.get("ir_normal_nms") is not None,
        "hot_white_add": hot.get("white_add") is not None,
        "ir_corner_median": cfg.get("ir_corner_median") is not None,
        "hot_grey_close_cover": hot.get("grey_close_cover") is not None,
        "hot_grey_close_pair": hot.get("grey_close_pair") is not None,
        "hot_grey_close_strip": hot.get("grey_close_strip") is not None,
        "hot_grey_close_standout": hot.get("grey_close_standout") is not None,
        "ir_colour_close_seams": bool(cfg.get("ir_colour_close_seams")),
        "ir_colour_trim": bool(cfg.get("ir_colour_trim")),
        "ir_colour_push": bool(cfg.get("ir_colour_push")),
        "ir_colour_sides": cfg.get("ir_colour_sides") is not None,
        "dedupe_anomalies_end": bool(cfg.get("dedupe_anomalies_end")),
        "dedupe_anomalies_last": bool(cfg.get("dedupe_anomalies_last")),
        "exact_dedupe": bool(cfg.get("exact_dedupe")),
        "page40_drop": cfg.get("page40_drop") is not None,
        "hot_common_unit_drop": hot.get("common_unit_drop") is not None,
        "hot_head_drop": hot.get("head_drop") is not None,
        "hot_head_add": hot.get("head_add") is not None,
        "hot_head_add2": hot.get("head_add2") is not None,
        "hot_head_drop2": hot.get("head_drop2") is not None,
        "hot_grey_close_pick": hot.get("grey_close_pick") is not None,
        "hot_consensus_scores": hot.get("consensus_drop") is not None,
        "hot_consensus_drop": hot.get("consensus_drop") is not None,
        "hot_far_from_primary": bool((cfg.get("ir_far") or {}).get("hot_from_primary")),
        "hot_far_gap": hot.get("far_gap") is not None,
        "eo_border": bool(cfg.get("eo_border")),
        "reasons": True,
    }
    return [s for s in STEPS if on[s]]


def _load(path: str):
    return json.loads((REPO / path).read_text("utf-8"))


def _modality(key: str) -> str:
    return key.split("/")[1]


def _snap(task):
    key, objs, reach, min_iou, labels = task
    new, stats = snap_image(
        ROOT / key,
        objs,
        reach=reach,
        min_iou=min_iou,
        offset=0.5 if _modality(key) == "EO" else 0.0,  # pixel convention
        skip_colour=False,  # colour IR masks are clean
        labels=labels,
    )
    return key, new, stats


class _Build:
    """One build: the config, what it loads, and one method per step of `STEPS`."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.hot = cfg.get("hot") or {}
        self.snap_cfg = {**SNAP, **(cfg.get("snap") or {})}
        self.thresholds = _load(cfg["thresholds"])
        self.ranked = _load(cfg["reasons"]["ranked"])
        grey = cfg["reasons"].get("grey_hotspot")
        self.grey = None if grey is None else _load(grey)["hotspot"]
        # each anomaly is written with its label's first sentence until the reason step re-chooses
        self.first = {label: s[0] for label, s in self.ranked.items()}
        self.raw_ir = None
        self.changes = {}  # each hot step's `label_changes`, filled by `build`
        self.far_keys = []  # the grey far shots `_ir_far` took from `ir_far.predictions`
        self.primary = None  # the primary's own build (no ir_far, no far_gap), set by `build`
        self.far_appended = set()  # id() of the hotspots `hot_far_from_primary` appended

    def select(self, pred):
        counts = {}
        for m in ("EO", "IR"):
            raw = _load(self.cfg["predictions"][m])
            th = self.thresholds[m]
            sel = select_all(
                raw,
                thresholds={"solar_panel": th["normal_t"], ANOM[m]: th["anomaly_t"]},
                mode=th["mode"],
                reasons=self.first,
            )
            if m == "EO" and self.cfg.get("eo_far"):
                raw, sel, counts["EO_far_images"] = self._eo_far(raw, sel, th)
            if m == "IR" and self.cfg.get("ir_far"):
                raw, sel, counts["IR_far_images"] = self._ir_far(raw, sel, th)
            pred.update(sel)
            counts[m] = sum(len(v) for v in sel.values())
            if m == "IR":
                self.raw_ir = raw  # for the IR normal NMS
        return counts

    def _ir_far(self, raw, sel, th):
        """In the grey far shots the raw IR predictions and their
        selection come from `ir_far.predictions` (another model) at the same thresholds; colour
        and close shots keep the primary's. Returns the merged raw, the selection, the far count."""
        far_cfg = self.cfg["ir_far"]
        far = sorted(
            k
            for k, v in sel.items()
            if len(v) >= far_cfg["min_panels"] and not load_mask(ROOT / k)[1]
        )
        other = _load(far_cfg["predictions"])
        sub = {k: other.get(k, []) for k in far}
        sel_far = select_all(
            sub,
            thresholds={"solar_panel": th["normal_t"], ANOM["IR"]: th["anomaly_t"]},
            mode=th["mode"],
            reasons=self.first,
        )
        self.far_keys = far
        return {**raw, **sub}, {**sel, **sel_far}, len(far)

    def _eo_far(self, raw, sel, th):
        """The EO image of a grey far shot (its same-id IR image is grey
        and the primary's IR selection holds `min_panels` objects or more; same-id
        pairing, 25 far/close) takes its raw predictions and selection from `eo_far.predictions`
        (the same EO model inferred at 1920 px) at the same thresholds. V19: far EO panel F1
        +0.011 on the training folds, close shots -0.024, so only the far ones."""
        far_cfg = self.cfg["eo_far"]
        thi = self.thresholds["IR"]
        ir_sel = select_all(
            _load(self.cfg["predictions"]["IR"]),
            thresholds={"solar_panel": thi["normal_t"], ANOM["IR"]: thi["anomaly_t"]},
            mode=thi["mode"],
            reasons=self.first,
        )
        far = sorted(
            k.replace("/IR/", "/EO/")
            for k, v in ir_sel.items()
            if len(v) >= far_cfg["min_panels"] and not load_mask(ROOT / k)[1]
        )
        far = [k for k in far if k in sel]
        other = _load(far_cfg["predictions"])
        sub = {k: other.get(k, []) for k in far}
        sel_far = select_all(
            sub,
            thresholds={"solar_panel": th["normal_t"], ANOM["EO"]: th["anomaly_t"]},
            mode=th["mode"],
            reasons=self.first,
        )
        return {**raw, **sub}, {**sel, **sel_far}, len(far)

    def eo_crack_vote(self, pred):
        v = self.cfg["eo_crack_vote"]
        members = member_cracks(v["members"], self.thresholds["EO"])
        return vote_cracks(
            pred, members, self.first["crack"], v.get("min_votes", 2), v.get("min_iou", 0.5)
        )

    def keep_labels(self, pred):
        return keep_labels(pred, self.first, tuple(self.cfg["keep_labels"]))

    def hot_relabel(self, pred):
        return relabel_hot_panels_v2(
            pred,
            ROOT,
            self.hot["z"],
            self.first["hotspot"],
            top1_min=self.hot.get("top1_min"),
            colour_z_min=self.hot.get("colour_z"),
        )

    def hot_spot_drop(self, pred):  # colour IR, on the polygons of the v2 relabel
        d = self.hot["spot_drop"]
        return drop_hot_panels(
            pred,
            ROOT,
            lambda key, path, polys: spot_own_scores(path, polys),
            d["min"],
            keep_above=d["keep_above"],
            colour=True,
        )

    def hot_edge_add(self, pred):  # colour IR, v2 in (edge_add, colour_z], peak on the top side
        return add_edge_hot_panels(
            pred, ROOT, self.hot["edge_add"], self.hot["colour_z"], self.first["hotspot"]
        )

    def hot_cell_add(self, pred):  # colour IR
        c = self.hot["cell_add"]
        added = add_hot_by(
            pred,
            ROOT,
            cell_scores,
            c["min"],
            self.first["hotspot"],
            colour=True,
            v2_min=c.get("v2_min"),
        )
        return {"added": added}

    def hot_grey_keep_top(self, pred):
        return keep_top_hot(pred, ROOT, colour=False)

    def hot_grey_close_max(self, pred):
        return drop_grey_close_hot(
            pred,
            ROOT,
            self.hot["grey_close_max"],
            keep_crack_scenes=self.hot.get("grey_close_crack_keep", False),
        )

    def hot_grey_close_max_final(self, pred):
        """The same cap, moved onto the final IR outlines just before the cover, so the
        cap and the cover read one outline set (otherwise the cap runs on the model's outlines and
        the cover on the final ones, whose scores differ by 1-2: 24 grey close shots changed)."""
        return self.hot_grey_close_max(pred)

    def snap(self, pred):
        s = self.snap_cfg
        tasks = [(k, v, s["reach"], s["min_iou"], s["labels"]) for k, v in pred.items()]
        with ProcessPoolExecutor() as ex:
            done = list(ex.map(_snap, tasks, chunksize=8))
        stats = {}
        for k, objs, st in done:
            pred[k] = objs
            for x, n in st.items():
                stats[x] = stats.get(x, 0) + n
        return stats

    def sample_style(self, pred):
        fit = bool(self.cfg.get("fit_edges"))
        for k, v in pred.items():
            pred[k] = sample_style(v, fit_edges=fit)
        return {"fit_edges": fit}

    def dedupe_anomalies(self, pred):
        dropped = 0
        for k, v in pred.items():
            pred[k] = dedupe_same_class(v)
            dropped += len(v) - len(pred[k])
        return {"dropped": dropped}

    def dedupe_anomalies_end(self, pred):
        return self.dedupe_anomalies(pred)

    def dedupe_anomalies_last(self, pred):  # after the head steps
        return self.dedupe_anomalies(pred)

    def _fuse(self, pred, modality):
        cfg = _load(self.cfg[f"{modality.lower()}_corner_median"])
        s = self.snap_cfg
        th = self.thresholds[modality]
        return fuse_modality(pred, cfg, th, modality, reach=s["reach"], min_iou=s["min_iou"])

    def eo_corner_median(self, pred):  # after the dedupe: counts never change
        return self._fuse(pred, "EO")

    def eo_owner_drop(self, pred):  # after the EO corner median: the final EO outlines
        return drop_owner(pred, self.cfg["eo_owner_drop"])

    def ir_normal_nms(self, pred):
        return nms_normals(pred, self.raw_ir, self.cfg["ir_normal_nms"], prefer="size")

    def hot_white_add(self, pred):  # colour IR; on the outlines after the IR normal NMS
        w = self.hot["white_add"]
        return add_white(
            pred,
            ROOT,
            REPO / w["model"],
            w.get("n"),
            w["white_min"],
            w["black_max"],
            self.first["hotspot"],
            logit_min=w.get("logit_min"),
        )

    def ir_corner_median(self, pred):
        return self._fuse(pred, "IR")

    def hot_grey_close_cover(self, pred):  # on the final IR outlines
        return cover_grey_close(
            pred,
            ROOT,
            self.hot["grey_close_cover"],
            self.first["hotspot"],
            v2_min=self.hot.get("grey_close_cover_min"),
            top_only=bool(self.hot.get("grey_close_cover_top_only")),
        )

    def hot_grey_close_pair(self, pred):  # on the final IR outlines, after the cover
        c = self.hot["grey_close_pair"]
        return pair_grey_close(
            pred, ROOT, c["v2_max"], c["gap"], c["v2_min"], self.first["hotspot"]
        )

    def hot_grey_close_strip(self, pred):  # on the final IR outlines, after the cover and the pair
        c = self.hot["grey_close_strip"]
        return add_grey_close_strips(
            pred,
            ROOT,
            self.first["hotspot"],
            c["d_min"],
            c["step_min"],
            c["uni_min"],
            edge_tol=c.get("edge_tol", 2.0),
        )

    def ir_colour_close_seams(self, pred):  # the last move of the IR outlines
        stats = {"images": 0, "boxes": 0, "edges": 0, "kept_invalid": 0}
        for k in sorted(pred):
            if _modality(k) != "IR" or not pred[k]:
                continue
            nonblack, colour = load_mask(ROOT / k)
            if not colour:
                continue
            pred[k], counts = close_seams(pred[k], nonblack)
            stats["images"] += 1
            for name, n in counts.items():
                stats[name] += n
        return stats

    def hot_common_unit_drop(self, pred):  # colour IR; leaves out the spot drop's conflicts
        c = self.hot["common_unit_drop"]
        d3a = (self.changes.get("hot_spot_drop") or {}).get("changed", {})
        return drop_common_unit(pred, ROOT, self.hot["colour_z"], c["n"], c["per_panel"], d3a)

    def hot_head_drop(self, pred):  # colour IR; the drop head's head on the final colour outlines
        c = self.hot["head_drop"]
        return drop_head(pred, ROOT, REPO / c["model"], [REPO / p for p in c["nets"]], c["n"],
                         bool(c.get("panel")))  # fmt: skip

    def hot_head_add(self, pred):  # colour IR; the add head's refitted head on the final colour outlines
        c = self.hot["head_add"]
        return add_head(pred, ROOT, REPO / c["model"], [REPO / p for p in c["nets"]], c["n"],
                        c["black_max"], self.first["hotspot"])  # fmt: skip

    def hot_head_add2(self, pred):  # colour IR; a later head adds among the panels still normal
        c = self.hot["head_add2"]
        return add_head(pred, ROOT, REPO / c["model"], [REPO / p for p in c["nets"]], c["n"],
                        c["black_max"], self.first["hotspot"])  # fmt: skip

    def hot_head_drop2(self, pred):  # colour IR; a later head drops among the hotspots left
        c = self.hot["head_drop2"]
        return drop_head(pred, ROOT, REPO / c["model"], [REPO / p for p in c["nets"]], c["n"])

    def hot_consensus_scores(self, pred):  # colour IR; both heads on the head steps' outlines
        c = self.hot["consensus_drop"]
        ch = (self.changes.get("hot_head_add") or {}).get("changed", {})
        added = {k: [x["i"] for x in v if x["to"] == "hotspot"] for k, v in ch.items()}
        return head_scores(pred, ROOT, REPO / c["add_model"], REPO / c["drop_model"],
                           [REPO / p for p in c["nets"]], added)  # fmt: skip

    def hot_consensus_drop(self, pred):  # colour IR; after the reasons, on the outlines as written
        c = self.hot["consensus_drop"]
        return consensus_drop(pred, ROOT, REPO / c["p1"], c["p1_sha256"], c["p1_min_conf"],
                              c["peak_max"], c["p_max"], c["black_max"],
                              bool(c.get("trim_adds")), bool(c.get("trim_both_heads")))  # fmt: skip

    def hot_grey_close_standout(self, pred):  # grey close IR; after the cover and the strip panels
        c = self.hot["grey_close_standout"]
        made = {}
        for step in ("hot_grey_close_cover", "hot_grey_close_strip"):
            ch = (self.changes.get(step) or {}).get("changed", {})
            made[step] = {(k, x["i"]) for k, v in ch.items() for x in v if x["to"] == "hotspot"}
        skip = (
            made["hot_grey_close_cover"] | made["hot_grey_close_strip"]
        )  # the gate rule leaves both
        return standout_grey_close(pred, ROOT, c["gate"], c["gap"], skip, min_gap=c.get("min_gap"),
                                   keep=made["hot_grey_close_strip"])  # fmt: skip

    def hot_grey_close_pick(self, pred):  # grey close IR; the grey close pick on the final outlines
        c = self.hot["grey_close_pick"]
        return pick_grey_close(pred, ROOT, [REPO / p for p in c["nets"]], c["v2_max"])

    def ir_colour_trim(self, pred):  # colour IR sides on a black line, back to non-black
        stats = {"images": 0, "boxes": 0, "sides": 0, "kept_invalid": 0}
        for k in sorted(pred):
            if _modality(k) != "IR" or not pred[k]:
                continue
            nonblack, colour = load_mask(ROOT / k)
            if not colour:
                continue
            pred[k], counts = trim_to_black(pred[k], nonblack)
            stats["images"] += 1
            for name, n in counts.items():
                stats[name] += n
        return stats

    def ir_colour_push(self, pred):  # colour IR sides on the last non-black line, out onto black
        stats = {"images": 0, "boxes": 0, "sides": 0, "kept_invalid": 0}
        c = self.cfg["ir_colour_push"]  # true: every side; a list: those sides only
        sides = PUSH_SIDES if c is True else tuple(c)
        for k in sorted(pred):
            if _modality(k) != "IR" or not pred[k]:
                continue
            nonblack, colour = load_mask(ROOT / k)
            if not colour:
                continue
            pred[k], counts = push_to_black(pred[k], nonblack, sides=sides)
            stats["images"] += 1
            for name, n in counts.items():
                stats[name] += n
        return stats

    def ir_colour_sides(self, pred):  # colour IR boundary sides to the fractional PIL convention
        stats = {"images": 0, "boxes": 0, "sides": 0, "kept_invalid": 0}
        targets = self.cfg["ir_colour_sides"]
        for k in sorted(pred):
            if _modality(k) != "IR" or not pred[k]:
                continue
            nonblack, colour = load_mask(ROOT / k)
            if not colour:
                continue
            pred[k], counts = push_to_black(pred[k], nonblack, targets=targets)
            stats["images"] += 1
            for name, n in counts.items():
                stats[name] += n
        return stats

    def exact_dedupe(self, pred):  # after every geometry step
        return dedupe_exact(pred)

    def page40_drop(self, pred):  # the official post-processing (slides p40)
        return drop_normals_on_anomalies(pred, float(self.cfg["page40_drop"]["iou"]))

    def hot_far_from_primary(self, pred):
        """The far shots keep `ir_far`'s outlines, but
        which panels are hotspots is the primary's: every hotspot there goes back to normal, then
        each hotspot of the primary's own build (the same config without `ir_far` and `far_gap`)
        takes the normal outline it overlaps most at IoU >= 0.5, or is added as it is when none
        does. Self-training changed the outlines and with them the brightness ranking: on training
        folds 2 and 3 this keeps the far hotspot F1 (0.6932 -> 0.7479, old 0.7449) and, with the gap
        rule after it, gives 0.8186."""
        n = {"images": 0, "reset": 0, "matched": 0, "added": 0}
        for key in self.far_keys:
            out, c = transfer_hotspots(pred.get(key, []), self.primary.get(key, []), MIN_IOU_FAR)
            pred[key] = out
            if c["added"]:
                self.far_appended |= {id(o) for o in out[-c["added"] :]}
            n["images"] += 1
            for k in ("reset", "matched", "added"):
                n[k] += c[k]
        return n

    def hot_far_gap(self, pred):
        """In a grey far shot (`min_panels` final outlines or
        more) the hotspots stay only when the highest version-2 score of the image's final outlines
        clears the second highest by `min_gap`; otherwise they go back to normal. On the training
        far shots the gap of 5 kept 179 of the 184 labelled group's top panels (177 right) and 6 of
        52 in the four groups with no far hotspot."""
        g = self.hot["far_gap"]
        images = removed = kept = deleted = 0
        for key, objs in list(pred.items()):
            if key.split("/")[1] != "IR" or len(objs) < g["min_panels"]:
                continue
            hot = [o for o in objs if o["label"] == "hotspot"]
            if not hot or load_mask(ROOT / key)[1]:
                continue
            images += 1
            z = hot_scores_v2(ROOT / key, [o["points"] for o in objs])
            z = sorted((float(v) for v in z if math.isfinite(v)), reverse=True)
            if len(z) >= 2 and z[0] - z[1] >= g["min_gap"]:
                kept += len(hot)
                continue
            for o in hot:
                o["label"] = "solar_panel"
                o.pop("reason", None)
                removed += 1
            if g.get("drop_appended"):
                gone = {id(o) for o in hot} & self.far_appended
                if gone:
                    pred[key] = [o for o in objs if id(o) not in gone]
                    deleted += len(gone)
        out = {"images": images, "kept": kept, "removed": removed}
        if g.get("drop_appended"):
            out["appended_deleted"] = deleted
        return out

    def eo_border(self, pred):
        return eo_border_snap(pred)

    def reasons(self, pred):
        """Every anomaly gets its label's first ranked sentence (`same`) or the k-th of an image
        the k-th; the hotspots of grey IR images take the `grey_hotspot` family."""
        same = bool(self.cfg["reasons"].get("same"))
        far_like = self.cfg["reasons"].get("far_like_colour")
        grey_hot = far_hot = 0
        for k, v in pred.items():
            ranked = self.ranked
            if self.grey is not None and _modality(k) == "IR" and not load_mask(ROOT / k)[1]:
                if far_like is not None and len(v) >= far_like:
                    far_hot += sum(o["label"] == "hotspot" for o in v)
                else:
                    ranked = {**ranked, "hotspot": self.grey}
                    grey_hot += sum(o["label"] == "hotspot" for o in v)
            pred[k] = same_reason(v, ranked) if same else distinct_reasons(v, ranked)
        out = {"same": same, "grey_hotspots": grey_hot}
        if far_like is not None:
            out["far_hotspots_ranked"] = far_hot
        return out


MIN_IOU_FAR = 0.5
EO_W, EO_H = 1920.0, 1080.0


def eo_border_snap(pred: dict) -> dict:
    """(`border`): training EO answers that reach
    the photo border put their vertices on 0 (left, top), 1920 (right) and mostly 1080 (bottom);
    the black-edge snap leaves ours half a pixel inside. In EO normal boxes only, a vertex
    coordinate exactly 0.5 goes to 0, x exactly 1919.5 to 1920 and y exactly 1079.5 to 1080 (only
    sides the snap already put on the border move). The test is on the coordinate as the file
    writes it (two decimals, `solar.submit`): 0.4999 inside the build is 0.5 in the file. In
    place; counts."""
    boxes = 0
    sides = {"left": 0, "right": 0, "top": 0, "bottom": 0}
    for key, objs in pred.items():
        if _modality(key) != "EO":
            continue
        for o in objs:
            if o["label"] != "solar_panel":
                continue
            moved = False
            pts = []
            for x, y in o["points"]:
                rx, ry = round(float(x), 2), round(float(y), 2)
                if rx == 0.5:
                    x, moved = 0.0, True
                    sides["left"] += 1
                elif rx == EO_W - 0.5:
                    x, moved = EO_W, True
                    sides["right"] += 1
                if ry == 0.5:
                    y, moved = 0.0, True
                    sides["top"] += 1
                elif ry == EO_H - 0.5:
                    y, moved = EO_H, True
                    sides["bottom"] += 1
                pts.append([x, y])
            if moved:
                o["points"] = pts
                boxes += 1
    return {"boxes": boxes, **sides}


def transfer_hotspots(objs: list, primary: list, min_iou: float) -> tuple[list, dict]:
    """`objs` with every hotspot back to normal, then each hotspot of `primary` written onto the
    normal outline of `objs` it overlaps most (IoU >= `min_iou`, each outline once), or appended
    as it is when none does. Returns the objects and the counts."""
    out = []
    reset = 0
    for o in objs:
        o = dict(o)
        if o["label"] == "hotspot":
            o["label"] = "solar_panel"
            o.pop("reason", None)
            reset += 1
        out.append(o)
    polys = [_poly(o["points"]) for o in out]
    matched = added = 0
    for h in (o for o in primary if o["label"] == "hotspot"):
        ph = _poly(h["points"])
        best, j = 0.0, None
        for i, (o, q) in enumerate(zip(out, polys, strict=True)):
            if o["label"] != "solar_panel":
                continue
            u = ph.union(q).area
            v = ph.intersection(q).area / u if u else 0.0
            if v > best:
                best, j = v, i
        if j is not None and best >= min_iou:
            out[j]["label"] = "hotspot"
            out[j]["reason"] = h.get("reason")
            matched += 1
        else:
            out.append(dict(h))
            polys.append(ph)
            added += 1
    return out, {"reset": reset, "matched": matched, "added": added}


def _poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def label_changes(before: dict, pred: dict) -> dict:
    """What one relabel step did, from `before` ({key: labels} just before it): per image the boxes
    whose label changed (`changed`: index, old and new label, outline) and, where the number of
    boxes changed, the two counts (`count`)."""
    changed, count = {}, {}
    for k, objs in pred.items():
        old = before.get(k, [])
        if len(old) != len(objs):
            count[k] = [len(old), len(objs)]
            continue
        ch = [
            {"i": i, "from": a, "to": o["label"], "points": [list(q) for q in o["points"]]}
            for i, (a, o) in enumerate(zip(old, objs, strict=True))
            if a != o["label"]
        ]
        if ch:
            changed[k] = ch
    return {"changed": changed, "count": count}


def build(cfg: dict, changes: dict | None = None) -> tuple[dict, dict]:
    """The submission ({image key: objects}) and each step's counts, in `plan(cfg)` order.
    Every hot step's `label_changes` is kept under the step's name, in `changes` when it is given
    (a record: the common-unit and isolated drops read the spot drop's; the rest only report)."""
    b = _Build(cfg)
    b.changes = {} if changes is None else changes
    if "hot_far_from_primary" in plan(cfg):
        base = {k: v for k, v in cfg.items() if k != "ir_far"}
        if cfg.get("hot"):  # the primary only lends the far hotspots: no colour consensus drop
            base["hot"] = {
                k: v for k, v in cfg["hot"].items() if k not in ("far_gap", "consensus_drop")
            }
        print("primary build (for hot_far_from_primary):", flush=True)
        b.primary, _ = build(base)
        print("main build:", flush=True)
    pred, stats = {}, {}
    for step in plan(cfg):
        record = step.startswith("hot_")
        before = {k: [o["label"] for o in v] for k, v in pred.items()} if record else None
        stats[step] = getattr(b, step)(pred)
        if record:
            b.changes[step] = label_changes(before, pred)
        print(f"{step}: {json.dumps(stats[step])}", flush=True)
    return pred, stats


def named_files(cfg: dict) -> list[str]:
    """Every input file the config names, with the fusion members' predictions and thresholds."""
    out = [cfg["predictions"]["EO"], cfg["predictions"]["IR"], cfg["thresholds"]]
    if cfg.get("ir_far"):
        out.append(cfg["ir_far"]["predictions"])
    if cfg.get("eo_far"):
        out.append(cfg["eo_far"]["predictions"])
    out += [p for p in (cfg["reasons"]["ranked"], cfg["reasons"].get("grey_hotspot")) if p]
    if (cfg.get("hot") or {}).get("white_add"):
        out.append(cfg["hot"]["white_add"]["model"])
    for k in ("head_drop", "head_add", "head_add2", "head_drop2"):
        if (cfg.get("hot") or {}).get(k):
            out += [cfg["hot"][k]["model"], *cfg["hot"][k]["nets"]]
    c = (cfg.get("hot") or {}).get("consensus_drop")
    if c:
        out += [c["add_model"], c["drop_model"], *c["nets"], c["p1"]]
    out += ((cfg.get("hot") or {}).get("grey_close_pick") or {}).get("nets", [])
    out += (cfg.get("eo_crack_vote") or {}).get("members", [])
    for k in ("eo_corner_median", "ir_corner_median"):
        if cfg.get(k):
            out.append(cfg[k])
            for c in _load(cfg[k])["models"].values():
                out += [p for p in (c["predictions"], c.get("thresholds")) if p]
    return list(dict.fromkeys(out))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO / "submissions"):
        sys.exit("--out: uploads are made from the output by hand, never written by the build")
    if (out / "submission.json").exists():
        sys.exit(f"{out / 'submission.json'} already exists")
    prov = provenance()
    if prov["dirty"]:
        sys.exit("refusing to build: tracked files have uncommitted changes")
    cfg = json.loads(args.config.read_text("utf-8"))
    check_config(cfg)
    inputs = {p: sha256(REPO / p) for p in named_files(cfg)}
    changes = {}
    pred, stats = build(cfg, changes)
    out.mkdir(parents=True, exist_ok=True)
    (out / "label_changes.json").write_text(json.dumps(changes) + "\n", encoding="utf-8")
    sub = out / "submission.json"
    dump_submission(pred, sub, split_keys(TEST_DIR, "test"))
    ok, check = official_check(sub)
    labels = {}
    for objs in pred.values():
        for o in objs:
            labels[o["label"]] = labels.get(o["label"], 0) + 1
    manifest = {
        "config_path": str(args.config),
        "config_sha256": sha256(args.config),
        "config": cfg,
        "steps": list(stats),
        "stats": stats,
        "inputs_sha256": inputs,
        "objects": sum(labels.values()),
        "labels": dict(sorted(labels.items())),
        "submission_sha256": sha256(sub),
        "test_list_sha256": sha256(TEST_LIST),
        "official_checker_sha256": sha256(OFFICIAL_CHECKER),
        "official_check_passed": ok,
        "official_check_output": check,
        "provenance": prov,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(check, end="")
    print(f"{sub}: {manifest['objects']} objects {manifest['labels']}")
    print(f"sha256 {manifest['submission_sha256']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""Deterministic two-parent builder for the final locked v3.2.2 submission.

Transfers the ``v3.2.0_plus`` colour-IR hotspot labels
(``A35_CLEAN``, ``K=318`` drops + ``28`` track completions = ``1,160`` colour
hotspots) 1-to-1 by polygon IoU (>= 0.40) onto the ``v3.2.1_slot5_geo``
high-resolution multi-architecture TTA4 geometry base, leaving all other five
domains (``EO_close``, ``Col_EO``, ``Far_EO``, ``IR_grey_close``,
``IR_grey_far``) identical to ``v3.2.1_slot5_geo``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import shapely

from solar.repro import provenance
from solar.submit import official_check
from solar.v4.v31_build import classify_test_keys


def transfer_ir_colour_hotspots(
    geo_sub: dict[str, list[dict[str, Any]]],
    colour_hs_sub: dict[str, list[dict[str, Any]]],
    *,
    min_iou: float = 0.40,
    dense_eo_min: int = 40,
    require_all_matched: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Transfer ``IR_colour`` hotspot labels 1-to-1 onto ``geo_sub`` polygons."""
    groups = classify_test_keys(geo_sub, dense_eo_min=dense_eo_min)
    ir_col = set(groups["ir_colour"])

    out: dict[str, list[dict[str, Any]]] = {}
    matched_hs = 0
    unmatched_src_hs = 0

    for key in sorted(geo_sub):
        if key in ir_col:
            src_objs = colour_hs_sub[key]
            src_hs_polys = [
                shapely.Polygon(o["points"]).buffer(0)
                for o in src_objs
                if o["label"] == "hotspot"
            ]
            src_hs_reason = next(
                (o["reason"] for o in src_objs if o["label"] == "hotspot"),
                None,
            )
            new_objs: list[dict[str, Any]] = []
            used_src: set[int] = set()
            for obj in geo_sub[key]:
                poly = shapely.Polygon(obj["points"]).buffer(0)
                best_j = -1
                best_iou = 0.0
                for j, hpoly in enumerate(src_hs_polys):
                    if j in used_src or not poly.intersects(hpoly):
                        continue
                    iou = poly.intersection(hpoly).area / max(
                        poly.union(hpoly).area, 1e-9
                    )
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0 and best_iou >= min_iou:
                    used_src.add(best_j)
                    matched_hs += 1
                    new_objs.append(
                        {
                            "label": "hotspot",
                            "points": obj["points"],
                            "reason": src_hs_reason,
                        }
                    )
                else:
                    new_objs.append(
                        {"label": "solar_panel", "points": obj["points"]}
                    )
            unmatched_src_hs += len(src_hs_polys) - len(used_src)
            normals = [o for o in new_objs if o["label"] == "solar_panel"]
            anoms = [o for o in new_objs if o["label"] != "solar_panel"]
            out[key] = normals + anoms
        else:
            out[key] = geo_sub[key]

    if require_all_matched and unmatched_src_hs != 0:
        raise ValueError(
            f"Unmatched source colour hotspots: {unmatched_src_hs} "
            f"(matched={matched_hs})"
        )

    counts = {"solar_panel": 0, "hotspot": 0, "crack": 0}
    for objs in out.values():
        for obj in objs:
            counts[obj["label"]] = counts.get(obj["label"], 0) + 1

    stats = {
        "matched_colour_hotspots": matched_hs,
        "unmatched_source_colour_hotspots": unmatched_src_hs,
        "objects": sum(counts.values()),
        **counts,
    }
    return out, stats


def build_v322_file(
    geo_path: Path,
    colour_hs_path: Path,
    out_path: Path,
    *,
    min_iou: float = 0.40,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Build ``v3.2.2`` JSON from ``geo_path`` and ``colour_hs_path``."""
    geo_bytes = geo_path.read_bytes()
    src_bytes = colour_hs_path.read_bytes()
    geo_sub = json.loads(geo_bytes.decode("utf-8"))
    src_sub = json.loads(src_bytes.decode("utf-8"))

    merged, stats = transfer_ir_colour_hotspots(
        geo_sub, src_sub, min_iou=min_iou, require_all_matched=True
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(merged, ensure_ascii=False), encoding="utf-8"
    )
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    ok, msg = official_check(out_path)

    manifest: dict[str, Any] = {
        "version": "v3.2.2",
        "geo_base_sub": str(geo_path),
        "geo_base_sha256": hashlib.sha256(geo_bytes).hexdigest(),
        "colour_hs_source_sub": str(colour_hs_path),
        "colour_hs_source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "transfer_rule": (
            f"IR_colour exact 1-to-1 IoU>={min_iou:.2f} label transfer from "
            f"v3.2.0_plus onto v3.2.1_slot5_geo "
            f"({stats['matched_colour_hotspots']}/"
            f"{stats['matched_colour_hotspots']} matched, "
            f"{stats['unmatched_source_colour_hotspots']} unmatched); "
            "all other 5 domains unchanged from v3.2.1_slot5_geo."
        ),
        "objects": stats["objects"],
        "labels": {
            "solar_panel": stats["solar_panel"],
            "crack": stats["crack"],
            "hotspot": stats["hotspot"],
        },
        "submission_sha256": out_sha,
        "official_check_passed": ok,
        "official_check_output": msg,
        "provenance": provenance(),
    }
    if write_manifest:
        man_path = out_path.parent / "manifest.json"
        man_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build deterministic v3.2.2 submission JSON."
    )
    parser.add_argument(
        "--geo-sub",
        type=Path,
        default=Path(
            "submissions/v3.2.1_slot5_geo/v3.2.1_slot5_geo_submission.json"
        ),
        help="Path to v3.2.1_slot5_geo submission JSON.",
    )
    parser.add_argument(
        "--colour-hs-sub",
        type=Path,
        default=Path("submissions/v3.2.0_plus/v3.2.0_plus_submission.json"),
        help="Path to v3.2.0_plus submission JSON.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("submissions/v3.2.2/v3.2.2_submission.json"),
        help="Output submission JSON path.",
    )
    parser.add_argument(
        "--min-iou",
        type=float,
        default=0.40,
        help="Minimum polygon IoU for 1-to-1 hotspot transfer.",
    )
    parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Skip writing manifest.json next to --out.",
    )
    args = parser.parse_args()
    manifest = build_v322_file(
        args.geo_sub,
        args.colour_hs_sub,
        args.out,
        min_iou=args.min_iou,
        write_manifest=not args.no_manifest,
    )
    print(
        f"sha256={manifest['submission_sha256']} "
        f"objects={manifest['objects']} "
        f"labels={manifest['labels']} "
        f"official_ok={manifest['official_check_passed']}"
    )


if __name__ == "__main__":
    main()

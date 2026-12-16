"""Generate deterministic, audited self-training pseudo-labels from routed multi-model TTA4 fusion.

Properties:
- 100% automatic pseudo-labels from trained model predictions; zero manual labels.
- Only writes `solar_panel` outlines (never anomaly classes): teaches panel geometry in target
  domains (200 test Colour IR, 75 test Grey Far IR, 275 test Dense/Far EO).
- For Colour IR, pseudo-labels are generated BEFORE `close_seams` / `push_to_black` so the
  self-trained student matches the base masksnap+fit_edges convention without double-shifting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from solar.data import DATA
from solar.masksnap import load_mask
from solar.v4.tta4_fusion import (
    build_routed_eo_geometry,
    build_routed_ir_geometry,
    clip_submission_bounds,
    resolve_repo_path,
)
from solar.v4.v3_build import apply_eo_normal_nms

TEST_ROOT = DATA / "test_set"


def classify_test_keys(ref_sub: dict[str, list[dict]], dense_eo_min: int = 40) -> dict[str, list[str]]:
    """Split test IR and EO keys into Colour, Grey-Close, and Grey-Far / Dense groups."""
    ir_colour, ir_grey_close, ir_grey_far = [], [], []
    eo_close, eo_dense = [], []
    for k in sorted(ref_sub):
        mod = k.split("/")[1]
        if mod == "IR":
            im = np.asarray(Image.open(TEST_ROOT / k))
            is_col = (im.ndim == 3) and (
                np.abs(im[:, :, 0].astype(int) - im[:, :, 1].astype(int)).max() > 5
            )
            if is_col:
                ir_colour.append(k)
            elif len(ref_sub[k]) >= 50:
                ir_grey_far.append(k)
            else:
                ir_grey_close.append(k)
        elif mod == "EO":
            if len(ref_sub[k]) >= dense_eo_min:
                eo_dense.append(k)
            else:
                eo_close.append(k)
    return {
        "ir_colour": ir_colour,
        "ir_grey_close": ir_grey_close,
        "ir_grey_far": ir_grey_far,
        "eo_close": eo_close,
        "eo_dense": eo_dense,
    }


def _nonblack_coverage(pred: dict[str, list[dict]], keys: list[str]) -> float:
    import cv2

    covs = []
    for k in keys:
        nonblack, _ = load_mask(TEST_ROOT / k)
        nb_px = int(nonblack.sum())
        if nb_px == 0:
            continue
        m = np.zeros(nonblack.shape, dtype=np.uint8)
        for o in pred[k]:
            pts = np.rint(np.asarray(o["points"], float)).astype(np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(m, [pts], 1)
        covs.append(float((m & nonblack.astype(np.uint8)).sum()) / nb_px)
    return float(np.mean(covs)) if covs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["IR", "EO"], required=True)
    ap.add_argument("--ref-sub", type=Path, default=Path("submissions/v3.0.0/v3.0.0_submission.json"))
    ap.add_argument("--primary-dir", type=Path, required=True)
    ap.add_argument("--member-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--grey-primary-dir", type=Path, default=None)
    ap.add_argument("--grey-member-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--far-primary-dir", type=Path, default=None)
    ap.add_argument("--far-extra-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--include-far", action="store_true", help="Also include 75 Grey Far IR images")
    ap.add_argument("--no-tta4", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ref_sub = json.loads(resolve_repo_path(args.ref_sub).read_text("utf-8"))
    groups = classify_test_keys(ref_sub)
    use_tta4 = not args.no_tta4

    if args.modality == "IR":
        keys_col = groups["ir_colour"]
        keys_far = groups["ir_grey_far"] if args.include_far else []
        grey_prim = resolve_repo_path(args.grey_primary_dir or args.primary_dir)
        fused, stats = build_routed_ir_geometry(
            keys_col,
            [],
            keys_far,
            colour_primary_dir=resolve_repo_path(args.primary_dir),
            colour_member_dirs=[resolve_repo_path(p) for p in args.member_dirs],
            grey_primary_dir=grey_prim,
            grey_member_dirs=[resolve_repo_path(p) for p in args.grey_member_dirs],
            far_extra_dirs=[resolve_repo_path(p) for p in args.far_extra_dirs],
            far_primary_dir=resolve_repo_path(args.far_primary_dir) if args.far_primary_dir else None,
            ir_colour_sides=None,
            apply_close_seams=False,
            use_tta4=use_tta4,
            shift_xy=(0.5, 0.5),
            root=TEST_ROOT,
        )
        # Note: build_routed_ir_geometry applies close_seams on colour IR, which is fine and clean,
        # and does NOT apply push_to_black when ir_colour_sides=None (zero double-shift!).
        clip_submission_bounds(fused, TEST_ROOT)
        target_keys = sorted(keys_col + keys_far)
        col_cov = _nonblack_coverage(fused, keys_col)
        col_ref_cov = _nonblack_coverage(ref_sub, keys_col)
        print(
            f"[IR Colour] {len(keys_col)} imgs, boxes={sum(len(fused[k]) for k in keys_col)} "
            f"(ref={sum(len(ref_sub[k]) for k in keys_col)}), nonblack_cov={col_cov:.5f} (ref={col_ref_cov:.5f})"
        )
        if keys_far:
            far_cov = _nonblack_coverage(fused, keys_far)
            far_ref_cov = _nonblack_coverage(ref_sub, keys_far)
            print(
                f"[IR Far]    {len(keys_far)} imgs, boxes={sum(len(fused[k]) for k in keys_far)} "
                f"(ref={sum(len(ref_sub[k]) for k in keys_far)}), nonblack_cov={far_cov:.5f} (ref={far_ref_cov:.5f})"
            )
    else:
        keys_dense = groups["eo_dense"]
        fused, stats = build_routed_eo_geometry(
            [],
            keys_dense,
            close_primary_dir=resolve_repo_path(args.primary_dir),
            close_member_dirs=[],
            dense_primary_dir=resolve_repo_path(args.primary_dir),
            dense_member_dirs=[resolve_repo_path(p) for p in args.member_dirs],
            eo_owner_drop_cfg={"ratio": 1.35, "inside": 0.45, "iou": 0.2, "cover": 0.75},
            use_tta4=use_tta4,
            shift_xy=(0.5, 0.5),
            root=TEST_ROOT,
        )
        apply_eo_normal_nms(fused, iou_min=0.50, cover_min=0.85)
        clip_submission_bounds(fused, TEST_ROOT)
        target_keys = sorted(keys_dense)
        eo_cov = _nonblack_coverage(fused, keys_dense)
        eo_ref_cov = _nonblack_coverage(ref_sub, keys_dense)
        print(
            f"[EO Dense]  {len(keys_dense)} imgs, boxes={sum(len(fused[k]) for k in keys_dense)} "
            f"(ref={sum(len(ref_sub[k]) for k in keys_dense)}), nonblack_cov={eo_cov:.5f} (ref={eo_ref_cov:.5f})"
        )

    labels = {
        k: [
            {
                "label": "solar_panel",
                "points": [[round(float(x), 2), round(float(y), 2)] for x, y in o["points"]],
            }
            for o in fused[k]
            if len(o["points"]) >= 3
        ]
        for k in target_keys
    }
    out_path = resolve_repo_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"root": "test", "labels": labels}), encoding="utf-8")
    total_boxes = sum(len(v) for v in labels.values())
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {len(labels)} images, {total_boxes} outlines ({size_mb:.2f} MB) -> {out_path}")
    print("Fusion stats:", json.dumps(stats))


if __name__ == "__main__":
    main()

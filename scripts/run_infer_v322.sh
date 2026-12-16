#!/usr/bin/env bash
# Build the final submission from the model outputs (CPU only, no training and no GPU): consensus
# geometry, infrared hotspot decisions, the colour hotspot classifier, cause sentences, format check.
# With the released package it gives the final file byte for byte:
#   SHA-256 23df1ae1b577b0ca1523f530b7238e7941a65d27a9294ebbc33fdf5220290757
# Needs: data/test_set, the weights and artifacts.tar.gz (README section 4).
# Usage: bash scripts/run_infer_v322.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
BASE=submissions/v3_base/submission.json # shared by steps 1 and 3

[ -f data/test_images.csv ] || uv run --locked python -m solar.submit test-list

echo "=== Step 1: base version, then the geometry of the colour-label parent ==="
[ -f "$BASE" ] || uv run --locked python -m solar.v4.v3_build \
  --config configs/v3/build_v3.0.0.json \
  --out submissions/v3_base --allow-dirty

uv run --locked python -m solar.v4.v31_build \
  --base-sub "$BASE" \
  --config configs/v3/build_v3.2.0.json \
  --out submissions/v3.2.0_geo/v3.2.0_geo_submission.json

uv run --locked python -m solar.v4.v31_build \
  --base-sub submissions/v3.2.0_geo/v3.2.0_geo_submission.json \
  --config configs/v3/build_v3.2.0_plus_geo_delta.json \
  --out submissions/v3.2.0_plus_geo/v3.2.0_plus_geo_submission.json

echo "=== Step 2: colour hotspot classifier (36 physical features, six embeddings) ==="
uv run --locked python -m solar.v4.comb514 \
  --base-sub submissions/v3.2.0_plus_geo/v3.2.0_plus_geo_submission.json \
  --out submissions/v3.2.0_plus/v3.2.0_plus_submission.json \
  --mode v13 --loss-mode mhc \
  --max-drop 318 --q-max 0.376 --min-per-img 1 \
  --include-failed-v3 --include-v311 --include-v312 \
  --dino-large-3d-weight 0.125 \
  --extra-emb "__CNX__:0.10:id" \
  --extra-emb "runs/20261203-232356_v4_a6000_emb/emb_siglip400m_ir_panel.npz:0.10:2d+p16" \
  --extra-emb "runs/20261204-005700_v4_a6000_emb_b2_siglip2/emb_siglip2_giant_384_ir_panel.npz:0.10:2d+p16+half2" \
  --extra-emb "runs/20261202-001000_v3_models/emb_col_diff.npz:0.125:3d" \
  --zca-gls-lam 2.0 --zca-gls-rho 1.0 --zca-blend 1.0 \
  --track-complete-min-frac 0.5 --track-complete-min-q 0.5 \
  --track-complete-t2-min-frac 0.15 --track-complete-t2-min-q 0.5 \
  --track-complete-t2-min-cnn 0.8 --track-complete-t2-max-cfr 0.22

echo "=== Step 3: final geometry ==="
uv run --locked python -m solar.v4.v31_build \
  --base-sub "$BASE" \
  --config configs/v3/build_v3.2.1_slot5_geo.json \
  --out submissions/v3.2.1_slot5_geo/v3.2.1_slot5_geo_submission.json

echo "=== Step 4: final geometry + colour labels -> v3.2.2_submission.json ==="
uv run --locked python -m solar.v4.v322_build \
  --geo-sub submissions/v3.2.1_slot5_geo/v3.2.1_slot5_geo_submission.json \
  --colour-hs-sub submissions/v3.2.0_plus/v3.2.0_plus_submission.json \
  --out submissions/v3.2.2/v3.2.2_submission.json

echo "=== Step 5: official format check and SHA-256 ==="
bash scripts/verify_submission.sh submissions/v3.2.2/v3.2.2_submission.json

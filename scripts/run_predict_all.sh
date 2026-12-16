#!/usr/bin/env bash
# GPU inference on the 1,392 test images with the trained weights: the base models' single-view
# predictions, the four-flip predictions of every localisation model, and the panel embeddings the
# colour hotspot classifier reads. Outputs that are there already are kept, so with the released
# package unpacked this script has nothing left to do: delete a folder to make it again.
#
# Needs: data/, the weights under runs/ and artifacts/ (README sections 2 and 4). About 3.4 GPU
# hours of localisation on 12 GB cards and 18 minutes of SigLIP embeddings on a 48 GB card.
# Usage: bash scripts/run_predict_all.sh [GPU_ID]
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-0}
source scripts/common.sh

say "base models, single view"
base configs/v2/panels_y11m_bg_e150.json $EO_BASE EO
base configs/v2/panels_y11m_bg.json $IR_BASE IR
base configs/e0001_yolo11m_seg.json runs/20261009-023233_e0001_yolo11m_seg EO
base configs/v2/members_y11m_plain.json $MEMBERS/y11m_plain EO
base configs/v2/members_y11m_plain.json $MEMBERS/y11m_plain IR
base configs/v2/members_y11m_plain_s1.json $CRACK/y11m_plain_s1 EO
base configs/v2/members_y11m_plain_s2.json $CRACK/y11m_plain_s2 EO
base configs/v2/members_y26m.json $MEMBERS/y26m EO
base configs/v2/members_y26m.json $MEMBERS/y26m IR
base configs/v2/members_smock_b.json $MEMBERS/smock_b IR
base configs/v2/panels_y11m_bg_selftrain_all.json $FAR640 IR
FAR_EO=runs/20261127-100507_far_eo1920 # the base visible-light model again, at 1920 px
if [ ! -f $FAR_EO/predictions/EO_all_1920_e150.json ]; then
    py solar.yolo_baseline predict --config configs/v2/panels_y11m_bg_eo1920_infer.json \
        --run-dir $FAR_EO --modality EO --fold all --weights "$(weights_of $EO_BASE EO)" \
        --out EO_all_1920_e150
fi

say "four flips: infrared"
tta runs/20261202-124100_v3_y11m_ir150_all/yolo_bg IR 640 $T/y11m150/IR_all
tta runs/20261202-095200_v3_y11l_ir150/yolo_bg IR 640 $T/y11l150/IR_all
tta runs/20261202-095202_v3_y11x_ir150/yolo_bg IR 640 $T/y11x150/IR_all
tta runs/20261202-111502_v3_y26m_ir150/yolo_bg IR 640 $T/y26m150/IR_all
tta runs/20261202-150000_v3_smockm_ir150_s1/yolo_bg IR 640 $T/smockm150/IR_all
tta runs/20261202-111500_v3_smockl_ir150/yolo_bg IR 640 $T/smockl150/IR_all
tta runs/20261202-194000_v3_smockl_ir150_s1/yolo_bg IR 640 $T/smockl150_s1/IR_all
tta runs/20261202-141404_v3_smockl_ir1280/yolo_bg IR 1280 $T/smockl_ir1280/IR_all
tta runs/20261202-141400_v3_smock26m_ir150/yolo_bg IR 640 $T/smock26m150/IR_all
tta runs/20261202-141402_v3_smockx_ir150/yolo_bg IR 640 $T/smockx150/IR_all
tta $FAR1280 IR 1280 $T/irfar1280/IR_all_far $FAR
tta runs/20261202-235401_v3_colfar_st640_y11l/yolo_bg IR 640 $T/colfar_st640_y11l/IR_all
tta runs/20261202-235500_v3_colfar_st640_y26m/yolo_bg IR 640 $T/colfar_st640_y26m/IR_all
tta runs/20261203-023100_v3_colfar_st640_y11x/yolo_bg IR 640 $T/colfar_st640_y11x/IR_all
tta runs/20261203-000100_v3_colfar_st960_y11m/yolo_bg IR 960 $T/colfar_st960_y11m/IR_all
tta runs/20261203-124601_v3_colfar_st960_y11l/yolo_bg IR 960 $T/colfar_st960_y11l/IR_all
tta runs/20261203-063500_v3_colfar_st960_y26m/yolo_bg IR 960 $T/colfar_st960_y26m/IR_all
tta runs/20261203-205800_v3_colfar_st960_y26l/yolo_bg IR 960 $T/colfar_st960_y26l/IR_all
tta runs/20261203-000101_v3_colfar_st1280_y11l/yolo_bg IR 1280 $T/colfar_st1280_y11l/IR_all
HI=runs/20261204-150731_v4_y1_hires_s4 # the 960 px models again, at 1280 px
tta runs/20261203-124601_v3_colfar_st960_y11l/yolo_bg IR 1280 $HI/colfar_st960_y11l_1280/IR_all
tta runs/20261203-000100_v3_colfar_st960_y11m/yolo_bg IR 1280 $HI/colfar_st960_y11m_1280/IR_all
tta runs/20261203-205800_v3_colfar_st960_y26l/yolo_bg IR 1280 $HI/colfar_st960_y26l_1280/IR_all
tta runs/20261203-063500_v3_colfar_st960_y26m/yolo_bg IR 1280 $HI/colfar_st960_y26m_1280/IR_all

say "four flips: visible light"
tta $EO_BASE EO 1280 $T/y11m150/EO_all_1280
tta $EO_BASE EO 1920 $T/y11m150/EO_all_1920_dense $DENSE
for spec in "y11l150 runs/20261202-095201_v3_y11l_eo150" \
    "y11x150 runs/20261202-141403_v3_y11x_eo150" "y26m150 runs/20261202-141401_v3_y26m_eo150"; do
    read -r name run <<< "$spec"
    tta "$run/yolo_bg" EO 1280 "$T/$name/EO_all_1280"
    tta "$run/yolo_bg" EO 1920 "$T/$name/EO_all_1920_dense" $DENSE
    tta "$run/yolo_bg" EO 2560 "$T/$name/EO_all_2560_dense" $DENSE
done
for spec in "coleo_st960_y11m runs/20261203-081002_v3_coleo_st960_y11m" \
    "coleo_st960_y11l runs/20261203-124600_v3_coleo_st960_y11l" \
    "coleo_st960_y26l runs/20261203-205801_v3_coleo_st960_y26l" \
    "coleo_st1280_y11l runs/20261203-081001_v3_coleo_st1280_y11l"; do
    read -r name run <<< "$spec"
    tta "$run/yolo_bg" EO 1920 "$T/$name/EO_all_1920_dense" $DENSE
    tta "$run/yolo_bg" EO 2560 "$T/$name/EO_all_2560_dense" $DENSE
done
tta runs/20261203-205801_v3_coleo_st960_y26l/yolo_bg EO 3200 \
    $HI/coleo_st960_y26l_3200/EO_all_3200_dense $DENSE
tta runs/20261203-081001_v3_coleo_st1280_y11l/yolo_bg EO 3200 \
    runs/20261204-162114_v4_y1_hires_s3/coleo_st1280_y11l_3200/EO_all_3200_dense $DENSE
X=runs/20261204-161707_v4_y3_coleo_st960_y11x
for size in 1920 2560 3200; do
    tta $X/yolo_bg EO $size $X/tta4/EO_all_${size}_dense $DENSE
done

say "panel embeddings of the colour infrared images"
[ -f artifacts/emb_hotrank.npz ] || py solar.v4.panel_embed ranknet
[ -f runs/20261202-001000_v3_models/emb_col_diff.npz ] || py solar.v4.panel_embed coldiff
[ -f runs/20261024-201219_e0056_vit/emb_large_panel.npz ] || py solar.v4.panel_embed dinov2l
SIG=runs/20261203-232356_v4_a6000_emb
[ -f $SIG/emb_siglip400m_ir_panel.npz ] ||
    py solar.v4.foundation_embed --out $SIG --only siglip400m
SIG2=runs/20261204-005700_v4_a6000_emb_b2_siglip2
[ -f $SIG2/emb_siglip2_giant_384_ir_panel.npz ] ||
    py solar.v4.foundation_embed --out $SIG2 --only siglip2_giant_384
say "inference done; next: bash scripts/run_infer_v322.sh"

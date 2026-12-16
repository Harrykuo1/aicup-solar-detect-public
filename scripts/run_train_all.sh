#!/usr/bin/env bash
# Train every model of the final version, in the order the final version was built:
#   1 supervised models          9 at 60 epochs, 14 at 150 epochs
#   2 far-shot self-training     two infrared models, each taught by the previous model's outlines
#   3 consensus self-training    13 models taught by several models' agreed outlines
#   4 hotspot classifiers        external thermal images and the official training set
# Pseudo-labels are panel outlines only, made by program; no test image is labelled by hand.
# The pseudo-label files used are in configs/selftrain/; REGEN=1 makes them again from this run's
# own models instead. Finished models are skipped, so the script can be stopped and restarted.
#
# Needs: data/ (README section 2), bash scripts/fetch_external.sh for stage 4. 24 GB GPU; the
# total was 75.6 GPU hours on the mix of cards listed in the README.
# Usage: bash scripts/run_train_all.sh [GPU_ID]
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
source scripts/common.sh
REGEN=${REGEN:-0}

say "stage 1a: 60-epoch models and the 150-epoch visible-light base model"
fit configs/v2/panels_y11m_bg_e150.json $EO_BASE EO
fit configs/v2/panels_y11m_bg.json $IR_BASE IR
fit configs/e0001_yolo11m_seg.json runs/20261009-023233_e0001_yolo11m_seg EO
fit configs/v2/members_y11m_plain.json $MEMBERS/y11m_plain EO
fit configs/v2/members_y11m_plain.json $MEMBERS/y11m_plain IR
fit configs/v2/members_y11m_plain_s1.json $CRACK/y11m_plain_s1 EO
fit configs/v2/members_y11m_plain_s2.json $CRACK/y11m_plain_s2 EO
fit configs/v2/members_y26m.json $MEMBERS/y26m EO
fit configs/v2/members_y26m.json $MEMBERS/y26m IR
fit configs/v2/members_smock_b.json $MEMBERS/smock_b IR

say "stage 1b: the other 150-epoch models"
fit configs/v3/panels_y11m_bg_e150_12g.json runs/20261202-124100_v3_y11m_ir150_all/yolo_bg IR
fit configs/v3/panels_y11l_bg_e150.json runs/20261202-095200_v3_y11l_ir150/yolo_bg IR
fit configs/v3/panels_y11x_bg_e150.json runs/20261202-095202_v3_y11x_ir150/yolo_bg IR
fit configs/v3/members_y26m_e150_12g.json runs/20261202-111502_v3_y26m_ir150/yolo_bg IR
fit configs/v3/panels_y11l_bg_e150.json runs/20261202-095201_v3_y11l_eo150/yolo_bg EO
fit configs/v3/panels_y11x_bg_e150.json runs/20261202-141403_v3_y11x_eo150/yolo_bg EO
fit configs/v3/members_y26m_e150_24g.json runs/20261202-141401_v3_y26m_eo150/yolo_bg EO
fit configs/v3/members_smock_b_y11m_e150_s1_12g.json runs/20261202-150000_v3_smockm_ir150_s1/yolo_bg IR
fit configs/v3/members_smock_b_y11l_e150_12g.json runs/20261202-111500_v3_smockl_ir150/yolo_bg IR
fit configs/v3/members_smock_b_y11l_e150_s1_12g.json runs/20261202-194000_v3_smockl_ir150_s1/yolo_bg IR
fit configs/v3/members_smock_b_y11l_ir1280_e150_24g.json runs/20261202-141404_v3_smockl_ir1280/yolo_bg IR
fit configs/v3/members_smock_b_y26m_e150_12g.json runs/20261202-141400_v3_smock26m_ir150/yolo_bg IR
fit configs/v3/members_smock_b_y11x_e150_12g.json runs/20261202-141402_v3_smockx_ir150/yolo_bg IR

say "stage 2: far-shot self-training (infrared, two rounds)"
if [ "$REGEN" = 1 ]; then
    base configs/v2/panels_y11m_bg.json $IR_BASE IR
    py solar.v4.image_sets --raw $IR_BASE/predictions/IR_all.json
    py solar.selftrain make --raw $IR_BASE/predictions/IR_all.json --root test --keys $FAR \
        --out configs/selftrain/pseudo_test_far.json
fi
fit configs/v2/panels_y11m_bg_selftrain_all.json $FAR640 IR
if [ "$REGEN" = 1 ]; then
    base configs/v2/panels_y11m_bg_selftrain_all.json $FAR640 IR
    py solar.selftrain make --raw $FAR640/predictions/IR_all.json --root test --keys $FAR \
        --out configs/selftrain/pseudo_test_far_st640.json
fi
fit configs/v2/panels_y11m_bg_ir1280_selftrain_all.json $FAR1280 IR

say "stage 3: consensus self-training"
if [ "$REGEN" = 1 ]; then
    # the images are grouped by what a reference prediction shows in them (README section 4)
    tta runs/20261202-095201_v3_y11l_eo150/yolo_bg EO 1920 $T/y11l150/EO_all_1920_dense $DENSE
    tta runs/20261202-095201_v3_y11l_eo150/yolo_bg EO 2560 $T/y11l150/EO_all_2560_dense $DENSE
    tta $EO_BASE EO 1920 $T/y11m150/EO_all_1920_dense $DENSE
    tta runs/20261202-141401_v3_y26m_eo150/yolo_bg EO 2560 $T/y26m150/EO_all_2560_dense $DENSE
    tta runs/20261202-111500_v3_smockl_ir150/yolo_bg IR 640 $T/smockl150/IR_all
    tta runs/20261202-194000_v3_smockl_ir150_s1/yolo_bg IR 640 $T/smockl150_s1/IR_all
    tta runs/20261202-141402_v3_smockx_ir150/yolo_bg IR 640 $T/smockx150/IR_all
    tta runs/20261202-150000_v3_smockm_ir150_s1/yolo_bg IR 640 $T/smockm150/IR_all
    tta runs/20261202-141400_v3_smock26m_ir150/yolo_bg IR 640 $T/smock26m150/IR_all
    tta runs/20261202-095202_v3_y11x_ir150/yolo_bg IR 640 $T/y11x150/IR_all
    tta runs/20261202-095200_v3_y11l_ir150/yolo_bg IR 640 $T/y11l150/IR_all
    tta runs/20261202-124100_v3_y11m_ir150_all/yolo_bg IR 640 $T/y11m150/IR_all
    tta runs/20261202-111502_v3_y26m_ir150/yolo_bg IR 640 $T/y26m150/IR_all
    tta $FAR1280 IR 1280 $T/irfar1280/IR_all_far $FAR
    tta $FAR640 IR 640 $T/st640/IR_all_far $FAR
    py solar.v4.make_selftrain_pseudo --modality EO --primary-dir $T/y11l150/EO_all_2560_dense \
        --member-dirs $T/y11l150/EO_all_1920_dense $T/y11m150/EO_all_1920_dense \
        $T/y26m150/EO_all_2560_dense --out configs/selftrain/pseudo_test_dense_eo_v3.json
    COLOUR="$T/smockx150/IR_all $T/smockl150_s1/IR_all $T/smockm150/IR_all $T/smock26m150/IR_all"
    # shellcheck disable=SC2086
    py solar.v4.make_selftrain_pseudo --modality IR --include-far \
        --primary-dir $T/smockl150/IR_all --member-dirs $COLOUR \
        --grey-primary-dir $T/smockl150/IR_all --grey-member-dirs $COLOUR \
        $T/y11x150/IR_all $T/y11l150/IR_all $T/y11m150/IR_all $T/y26m150/IR_all \
        --far-primary-dir $T/irfar1280/IR_all_far --far-extra-dirs $T/st640/IR_all_far \
        --out configs/selftrain/pseudo_test_colfar_ir_v3.json
fi
C=configs/v3/selftrain_colfar
fit ${C}_y11l_ir640_e150_12g.json runs/20261202-235401_v3_colfar_st640_y11l/yolo_bg IR
fit ${C}_y26m_ir640_e150_12g.json runs/20261202-235500_v3_colfar_st640_y26m/yolo_bg IR
fit ${C}_y11x_ir640_e150_12g.json runs/20261203-023100_v3_colfar_st640_y11x/yolo_bg IR
fit ${C}_y11m_ir960_e150_12g.json runs/20261203-000100_v3_colfar_st960_y11m/yolo_bg IR
fit ${C}_y11l_ir960_e150_12g.json runs/20261203-124601_v3_colfar_st960_y11l/yolo_bg IR
fit ${C}_y26m_ir960_e150_12g.json runs/20261203-063500_v3_colfar_st960_y26m/yolo_bg IR
fit ${C}_y26l_ir960_e150_12g.json runs/20261203-205800_v3_colfar_st960_y26l/yolo_bg IR
fit ${C}_y11l_ir1280_e150_24g.json runs/20261203-000101_v3_colfar_st1280_y11l/yolo_bg IR
C=configs/v3/selftrain_coleo
fit ${C}_y11m_eo960_e150_12g.json runs/20261203-081002_v3_coleo_st960_y11m/yolo_bg EO
fit ${C}_y11l_eo960_e150_12g.json runs/20261203-124600_v3_coleo_st960_y11l/yolo_bg EO
fit ${C}_y26l_eo960_e150_12g.json runs/20261203-205801_v3_coleo_st960_y26l/yolo_bg EO
fit ${C}_y11l_eo1280_e150_24g.json runs/20261203-081001_v3_coleo_st1280_y11l/yolo_bg EO
# 832 px and 100 epochs (the settings in the file), not what the file name says
fit ${C}_y11x_eo960_e120_12g.json runs/20261204-161707_v4_y3_coleo_st960_y11x/yolo_bg EO

say "stage 4: hotspot classifiers"
HOT=runs/20261015-052341_e0030_extreal
if [ ! -f $HOT/extreal_spot/hotcnn_all.pt ]; then
    py solar.extreal detect --run-dir $HOT --weights "$(weights_of $IR_BASE IR)" \
        --sources pvhsd,thermosolar
    py solar.extreal cache --run-dir $HOT --sources pvhsd,thermosolar
    py solar.extreal train --run-dir $HOT --fold all --steps 6000 --tag extreal_spot \
        --pos-families hotspot,diode,bypass
fi
RANK=runs/20261020-140000_e0038_rank
if [ ! -f $RANK/full_ref_s2/model.pt ]; then
    py solar.hotrank cache --cache-dir ${RANK}_cache/cache --panels-from $HOT
    py solar.hotrank work --cache-dir ${RANK}_cache/cache --run-dir $RANK --steps 6000 \
        --arms ref --held "" --seeds 0,1,2
fi
V3=runs/20261202-001000_v3_models
if [ ! -f $V3/col_diff_best.pt ]; then
    py solar.v4.rgb_ctx_cls train --out $V3/rgb_ctx --epochs 16 --batch 64 --samples 16000 \
        --size 128 --lr 2e-4 --seed 0
    py solar.v4.col_diff_cls train --out $V3/col_diff --epochs 14 --batch 64 \
        --steps-per-epoch 200 --init-ckpt $V3/rgb_ctx/best.pt
    cp $V3/col_diff/best.pt $V3/col_diff_best.pt
fi
say "training done; next: bash scripts/run_predict_all.sh"

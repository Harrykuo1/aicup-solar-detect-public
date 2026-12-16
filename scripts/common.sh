# Shared by the pipeline scripts: deterministic settings and the three commands they repeat.
# Source it from the repository root.
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS

py() { uv run --locked python -m "$@"; }

say() { echo "[$(date '+%F %T')] $*"; }

weights_of() { echo "$1/train/$2_all/weights/best.pt"; } # run folder, modality

# fit CONFIG RUN MODALITY: train on every training image (skipped when the weights are there).
fit() {
    local best
    best=$(weights_of "$2" "$3")
    if [ -f "$best" ]; then
        say "have $best"
        return
    fi
    say "train $3 $1 -> $2"
    py solar.yolo_baseline train --config "$1" --run-dir "$2" --modality "$3" --fold all
}

# base CONFIG RUN MODALITY: single-view predictions on the test images -> RUN/predictions/
base() {
    local out="$2/predictions/$3_all.json"
    if [ -f "$out" ]; then
        say "have $out"
        return
    fi
    say "predict $3 -> $out"
    py solar.yolo_baseline predict --config "$1" --run-dir "$2" --modality "$3" --fold all \
        --weights "$(weights_of "$2" "$3")"
}

# tta RUN MODALITY IMAGE_SIZE OUT_DIR [KEYS_FILE]: the four flips on the test images -> OUT_DIR/
tta() {
    if compgen -G "$4/*hvflip*.json" > /dev/null; then
        say "have $4"
        return
    fi
    say "tta $2 at $3 px -> $4"
    py solar.v4.tta4 --weights "$(weights_of "$1" "$2")" --modality "$2" --fold all \
        --imgsz "$3" --out-dir "$4" ${5:+--keys-file "$5"}
}

FAR=configs/selftrain/keys_test_far.json        # 75 grey far infrared images
DENSE=configs/selftrain/keys_test_dense_eo.json # 275 visible-light images of dense scenes
T=runs/v3_tta4

# Run folders used by more than one script.
EO_BASE=runs/20261126-155933_v2_panels/yolo_bg
IR_BASE=runs/20261025-184009_v2_panels/yolo_bg
MEMBERS=runs/20261026-010205_v2_members
CRACK=runs/20261026-062924_v2_crack_seeds
FAR640=runs/20261126-212504_v2_panels/yolo_bg
FAR1280=runs/20261129-100149_v2_panels/yolo_bg

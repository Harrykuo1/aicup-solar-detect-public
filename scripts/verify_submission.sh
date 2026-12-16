#!/usr/bin/env bash
# Official format check, object counts and SHA-256 of a submission file.
# Usage: bash scripts/verify_submission.sh [FILE]
set -euo pipefail
cd "$(dirname "$0")/.."
SUB="${1:-submissions/v3.2.2/v3.2.2_submission.json}"
FINAL=23df1ae1b577b0ca1523f530b7238e7941a65d27a9294ebbc33fdf5220290757
echo "Checking ${SUB} ..."
[ -f data/test_images.csv ] || uv run --locked python -m solar.submit test-list
uv run --locked python -m solar.submit check "${SUB}"
python3 -I - "${SUB}" <<'PY'
import collections, json, sys

pred = json.load(open(sys.argv[1], encoding="utf-8"))
counts = collections.Counter(o["label"] for objs in pred.values() for o in objs)
print(f"{len(pred)} images, {sum(counts.values())} objects: {dict(counts)}")
PY
got=$(sha256sum "${SUB}" | cut -d' ' -f1)
echo "SHA-256 ${got}"
if [ "${got}" = "${FINAL}" ]; then
    echo "identical to the final submission"
else
    echo "not byte-identical to the final submission (expected after new inference or training)"
fi

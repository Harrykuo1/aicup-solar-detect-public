#!/usr/bin/env bash
# Download the four external thermal datasets the hotspot classifiers are trained on, check each
# archive against its size and SHA-256, unpack it under data/external/<name>/ and delete the archive.
# A finished dataset (data/external/<name>/.done) is skipped; a failed one does not stop the others.
#
#   thermosolar_pv    ThermoSolar-PV (Kaggle pkdarabi/solarpanel)
#   pv_hsd            PV-HSD-2025 (Hugging Face MisakaMikoto128/PV-HSD-2025), 3.7 GB
#   kaggle_pvt        Photovoltaic system thermography (Kaggle marcosgabriel)
#   rf_tunghai_drone  Tunghai University "Drone" version 7 (Roboflow Universe)
#
# The Roboflow export link needs a free API key: put ROBOFLOW_API_KEY=... in a file outside Git and
# name it in SECRETS (default ./secrets.env). The key reaches curl through a private temporary
# file, never a command line or a log.
#
# Usage: bash scripts/fetch_external.sh
#        ONLY="thermosolar_pv kaggle_pvt" SECRETS=/path/to/keys bash scripts/fetch_external.sh
set -uo pipefail
cd "$(dirname "$0")/.."

ONLY=${ONLY:-"thermosolar_pv pv_hsd kaggle_pvt rf_tunghai_drone"}
SECRETS=${SECRETS:-./secrets.env}
mkdir -p data/external
say() { echo "$(date '+%F %T') $*"; }

# name|url|bytes|sha256
SOURCES=(
    "thermosolar_pv|https://www.kaggle.com/api/v1/datasets/download/pkdarabi/solarpanel|383505596|ba57ccb55f52986c96dea094b7dcdfd8848471aba4e98d333134ac72137f21f1"
    "pv_hsd|https://huggingface.co/datasets/MisakaMikoto128/PV-HSD-2025/resolve/main/PV-HSD-2025.zip|3740409982|3fac0ae8e3e345e9f3d1c45afb4251530f79bfda8d772aacd708799a32416c32"
    "kaggle_pvt|https://www.kaggle.com/api/v1/datasets/download/marcosgabriel/photovoltaic-system-thermography|90758963|c5b387ed3fa2b7d17ea2d91993d858c6efb2411e41c83cc4eb109e6f898be251"
    "rf_tunghai_drone|roboflow:tunghai-university-cqfqx/drone-du48e/7/yolov8|274543621|54bfb8b12530d901f87f3c4e4c08f1d1d17796c2b96f457b73391f4bffd1af92"
)

roboflow_link() { # roboflow:<workspace>/<project>/<version>/<format> -> its export link on stdout
    local spec=${1#roboflow:} tmp link
    [ -f "$SECRETS" ] || return 1
    tmp=$(mktemp) # mode 600; the key reaches curl only through this file
    sed -n 's/^ROBOFLOW_API_KEY=//p' "$SECRETS" | tr -d '\r\n' > "$tmp"
    link=$(curl -sG --fail "https://api.roboflow.com/$spec" --data-urlencode "api_key@$tmp" 2> /dev/null |
        python3 -I -c 'import json, sys; print(json.load(sys.stdin)["export"]["link"])' 2> /dev/null)
    rm -f "$tmp"
    [ -n "$link" ] && echo "$link"
}

failed=()
for entry in "${SOURCES[@]}"; do
    IFS='|' read -r name url bytes sha <<< "$entry"
    [[ " $ONLY " == *" $name "* ]] || continue
    dir=data/external/$name
    if [ -f "$dir/.done" ]; then
        say "$name: already there, skipped"
        continue
    fi
    mkdir -p "$dir"
    zip=$dir/download.zip
    src=$url
    if [[ "$url" == roboflow:* ]] && ! src=$(roboflow_link "$url"); then
        say "$name: no Roboflow export link (ROBOFLOW_API_KEY in $SECRETS?)"
        failed+=("$name")
        continue
    fi
    say "$name: downloading $bytes bytes"
    if ! curl -sSL --fail --retry 3 --retry-delay 10 -o "$zip" "$src" > /dev/null 2>&1; then
        say "$name: download FAILED"
        rm -f "$zip"
        failed+=("$name")
        continue
    fi
    got=$(stat -c '%s' "$zip")
    if [ "$got" != "$bytes" ] || ! echo "$sha  $zip" | sha256sum --quiet -c - > /dev/null 2>&1; then
        say "$name: size $got or SHA-256 does not match, removed"
        rm -f "$zip"
        failed+=("$name")
        continue
    fi
    # zipfile drops absolute paths and '..' parts of member names; -I keeps the archive's folder
    # off the module path
    if ! python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
        "$zip" "$dir"; then
        say "$name: unpacking FAILED"
        failed+=("$name")
        continue
    fi
    rm -f "$zip"
    printf '%s\n%s  %s\n' "$url" "$sha" "$bytes" > "$dir/.done"
    say "$name: ok, $(find "$dir" -type f | wc -l) files"
done
if [ ${#failed[@]} -gt 0 ]; then
    say "FAILED: ${failed[*]}"
    exit 1
fi
say "all done"

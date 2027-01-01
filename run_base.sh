#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
if [[ -f BASE_SHA256SUMS ]]; then
    sha256sum --quiet -c BASE_SHA256SUMS
    # Standalone update inside the original portable-stop directory.
    mkdir -p json_demands/whisper
    for item in audio json_demands/whisper/demands.json; do
        if [[ ! -e "$item" ]]; then
            [[ -e "../$item" ]] || { echo "Missing ../$item in portable-stop"; exit 1; }
            ln -s "$PWD/../$item" "$item"
        fi
    done
    py=${PYTHON:-../.venv/bin/python}
else
    py=${PYTHON:-python}
fi
case "${1:-pilot}" in
    check) exec "$py" -m src.measure_energy --check ;;
    pilot) args=(--limit 2 --output-dir results-base-pilot) ;;
    full) args=() ;;
    *) echo "Usage: bash run_base.sh check|pilot|full"; exit 2 ;;
esac
exec "$py" -u -m src.measure_energy --base-only "${args[@]}"

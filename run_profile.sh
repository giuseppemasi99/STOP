#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
case "${1:-pilot}" in
  setup)
    sha256sum --quiet -c SHA256SUMS
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements-profile.txt
    ;;
  pilot|full|check) ;;
  *) echo "Usage: bash run_profile.sh setup|check|pilot|full"; exit 2 ;;
esac
py=${PYTHON:-.venv/bin/python}
"$py" -m src.measure_energy --check
case "${1:-pilot}" in
  pilot) "$py" -m src.measure_energy --local-profile --limit 2 --output-dir pilot ;;
  full) "$py" -m src.measure_energy --local-profile ;;
esac

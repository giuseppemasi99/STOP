#!/usr/bin/env bash
# Launch from the STOP checkout on desktop-n. Passwords stay in the terminal.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rmdir "$tmp" 2>/dev/null || true' EXIT

launch() (
    set -euo pipefail
    local host="$1" expected="$2" gpu="$3"
    local socket="$tmp/$gpu"
    echo "Checking $expected ($host)"
    ssh -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -M -S "$socket" -fN "$host"
    trap 'ssh -S "$socket" -O exit "$host" 2>/dev/null || true' EXIT
    ssh -S "$socket" "$host" bash -s -- "$expected" "$gpu" <<'REMOTE'
set -euo pipefail
[[ $(hostname) == "$1" ]] || { echo "Unexpected host"; exit 1; }
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader) == "$2" ]] || { echo "Unexpected GPU"; exit 1; }
cd ~/Projects/portable-stop
test -x .venv/bin/python && test -d audio || { echo "Portable inputs or environment missing"; exit 1; }
echo '84625fcda33330b90902e57705b09cf4f570cec35b6c99ae789a3f589041fed8  json_demands/whisper/demands.json' | sha256sum --quiet -c -
command -v screen
command -v unzip
if screen -ls | grep -q '[.]stop-base[[:space:]]'; then echo 'stop-base is already running'; exit 1; fi
if [[ -f whisper-base/json_demands/base/$2/whisper/demands.json ]]; then echo 'Base already complete'; exit 1; fi
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then echo 'GPU busy. Check nvidia-smi before running.'; exit 1; fi
REMOTE
    local hash
    hash=$(sha256sum whisper-base.zip | cut -d' ' -f1)
    if ! ssh -S "$socket" "$host" "cd ~/Projects/portable-stop && echo '$hash  whisper-base.zip' | sha256sum --quiet -c -" 2>/dev/null; then
        scp -o ControlPath="$socket" whisper-base.zip "$host:Projects/portable-stop/whisper-base.zip"
    fi
    ssh -S "$socket" "$host" "cd ~/Projects/portable-stop && echo '$hash  whisper-base.zip' | sha256sum --quiet -c - && unzip -qn whisper-base.zip && cd whisper-base && sha256sum --quiet -c BASE_SHA256SUMS"
    ssh -t -S "$socket" "$host" 'set -e
        cd ~/Projects/portable-stop/whisper-base
        for f in /sys/class/powercap/intel-rapl:*/energy_uj; do
            if [[ -f $f && ! -r $f ]]; then sudo chown "$USER" "$f"; fi
        done
        bash run_base.sh check
        screen -dmS stop-base bash -c "(bash run_base.sh pilot && bash run_base.sh full) >>base.log 2>&1"
        screen -ls'
)
case "${1:-both}" in
    desktop|alienware|both) ;;
    *) echo 'Usage: bash run_base_remote.sh [desktop|alienware|both]'; exit 2 ;;
esac
failed=0
set +e
if [[ ${1:-both} != alienware ]]; then
    launch "${STOP_2060_HOST:-Desktop-JPM}" novella-pc GPU-c8e94412-07c5-77cb-1a2d-a411dd8a9f9c
    if (( $? )); then echo 'Desktop launch failed or skipped'; failed=1; fi
fi
if [[ ${1:-both} != desktop ]]; then
    launch "${STOP_3070_HOST:-Alien-1}" novella-Alienware-h2 GPU-038480d9-4bc7-45ad-b575-04d3fb9fb56f
    if (( $? )); then echo 'Alienware launch failed or skipped'; failed=1; fi
fi
exit "$failed"

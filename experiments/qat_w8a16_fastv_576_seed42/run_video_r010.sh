#!/usr/bin/env bash
# Run from the activated GRACE environment. All evidence remains under outputs/.
set -euo pipefail
set +m  # Keep setsid from forking away from the PID supervised below.
script=$(realpath "${BASH_SOURCE[0]}")
exp=$(dirname "$script")
cd "$exp/../.."
runner=evaluation/runners/run_postquant_images.py
out="$exp/outputs/postquant_videos_bf16_w8_r010_videommmu50"
opts=(--video-only --videommmu-50 --retention 0.10 --output "$out")
export BASE_MODEL_DIR="${BASE_MODEL_DIR:-$PWD/models/Qwen3-VL-2B-GRACE-BF16}"
export QAT_W8_MODEL_DIR="${QAT_W8_MODEL_DIR:-$PWD/models/Qwen3-VL-2B-LoRA-QAT-W8A16}"

usage() {
    cat >&2 <<EOF
Usage: bash $script {plan|status}
       bash $script export [--defer-dynamic]
       bash $script reuse [--apply]
       bash $script {start|run|resume} HOURS --gpus ID[,ID...] [--defer-dynamic] [--retry-failed]
All launches stay in the foreground. Press Ctrl+C once and wait for shutdown.
Use --retry-failed only after reviewing the failed attempts' run.log files.
EOF
    exit 2
}
case ${1:-} in
    reuse)
        shift
        exec python -B -u evaluation/runners/reuse_video_r010.py "$@"
        ;;
    plan|status|export)
        if [[ $1 == export && $# == 2 && $2 == --defer-dynamic ]]; then
            export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            exec python -B -u -m evaluation.audits.snapshot_video_r010
        fi
        [[ $# == 1 ]] || usage
        if [[ $1 == status && ! -f $out/full/protocol.json && ! -f $out/preflight/protocol.json ]]; then
            echo "No prepared queue at $out. Check the startup log if the gate was interrupted." >&2
            exit 1
        fi
        exec python -u "$runner" "$1" "${opts[@]}"
        ;;
    start|run|resume) (( $# >= 4 )) || usage ;;
    *) usage ;;
esac

action=$1
hours=$2
shift 2
gpus=
flags=()
while (( $# )); do
    case $1 in
        --gpus)
            [[ -z $gpus && -n ${2:-} ]] || usage
            gpus=$2
            shift 2 ;;
        --defer-dynamic|--retry-failed) flags+=("$1"); shift ;;
        *) usage ;;
    esac
done
[[ -n $gpus ]] || usage
# Check the entire allocation before even the single-GPU startup gate.
gpus=$(python - "$hours" "$gpus" <<'PY'
import math, sys
from evaluation.protocols.gpu_job_queue import gpu_indices

try:
    hours = float(sys.argv[1])
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Expected positive finite hours")
    print(",".join(gpu_indices(sys.argv[2])))
except ValueError as error:
    sys.exit(str(error))
PY
)

if [[ $action == resume && ! -d $out ]]; then
    echo "No previous run at $out. Use start for a new run." >&2
    exit 2
fi
if [[ -f $out/full/protocol.json && ! -f $out/video_gate/report.json ]]; then
    echo "Existing queue requires its original video_gate/report.json. Check $out before resuming." >&2
    exit 1
fi
# A previous controller or an orphaned worker may still hold the runner's lock.
# This is an early diagnostic only. The runner takes the authoritative lock.
lock="$out/full/.matrix.lock"
if [[ -f $lock ]] && ! flock -n "$lock" true; then
    echo "Cannot lock $lock. Check for a live controller or worker. Do not delete the lock." >&2
    exit 1
fi

mkdir -p "$out"
log=$(mktemp "$out/controller_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")
exec > >(trap '' INT TERM HUP; tee -a "$log") 2>&1
echo "Controller log $log"
echo "Video-only output $out"
echo "GPUs $gpus. Press Ctrl+C once to pause, then wait for shutdown."

# Keep terminal signals away from GPU reservation helpers. Signal only the
# timeout supervisor or controller, which owns shutdown of its child groups.
child=
stopped=0
stop() {
    trap '' INT TERM HUP
    stopped=$1
    if [[ -n $child ]]; then
        echo "Stopping PID $child. Waiting for cleanup..."
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
        echo "Controller stopped. Check status before resuming."
        exit "$stopped"
    fi
}
trap 'stop 130' INT
trap 'stop 143' TERM
trap 'stop 129' HUP

supervise() {
    local phase=$1 rc=0
    shift
    (( stopped == 0 )) || exit "$stopped"
    setsid "$@" &
    child=$!
    # Also handle a signal between starting the child and recording its PID.
    (( stopped == 0 )) || stop "$stopped"
    echo "$phase PID $child"
    wait "$child" || rc=$?
    child=
    (( stopped == 0 )) || exit "$stopped"
    return "$rc"
}

if [[ ! -f "$out/video_gate/report.json" ]]; then
    supervise "Startup gate" timeout --signal=TERM --kill-after=30s 45m \
        python -u "$runner" gate "${opts[@]}" --gpus "${gpus%%,*}"
fi
supervise "Dispatch controller" python -u "$runner" run "${opts[@]}" \
    --gpus "$gpus" --budget-hours "$hours" "${flags[@]}"

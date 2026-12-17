#!/usr/bin/env bash
# Run from the activated GRACE environment. All evidence remains under outputs/.
set -euo pipefail
script=$(realpath "${BASH_SOURCE[0]}")
exp=$(dirname "$script")
cd "$exp/../.."
runner=evaluation/runners/run_postquant_images.py
out="$exp/outputs/postquant_videos_bf16_w8_r010"
opts=(--video-only --retention 0.10 --output "$out")
export BASE_MODEL_DIR="${BASE_MODEL_DIR:-$PWD/models/Qwen3-VL-2B-GRACE-BF16}"
export QAT_W8_MODEL_DIR="${QAT_W8_MODEL_DIR:-$PWD/models/Qwen3-VL-2B-LoRA-QAT-W8A16}"
usage() {
    echo "Usage: bash $script {plan|status|export|start HOURS [--defer-dynamic]|run HOURS [--defer-dynamic]}" >&2
    exit 2
}
case ${1:-} in
    plan|status|export)
        [[ $# == 1 ]] || usage
        exec python -u "$runner" "$1" "${opts[@]}"
        ;;
    start|run)
        [[ $# == 2 || ( $# == 3 && $3 == --defer-dynamic ) ]] || usage
        python -c 'import math,sys; h=float(sys.argv[1]); sys.exit(0 if math.isfinite(h) and h>0 else "Invalid hour budget")' "$2"
        ;;
    *) usage ;;
esac

if [[ $1 == start ]]; then
    command -v setsid >/dev/null
    command -v nohup >/dev/null
    mkdir -p "$out"
    log=$(mktemp "$out/controller_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")
    nohup setsid bash "$script" run "${@:2}" </dev/null >"$log" 2>&1 &
    echo "Submitted startup. Follow progress with tail -f '$log'"
    exit 0
fi

echo "Video-only output $out"
# The built-in gate prepares the frozen protocol. The run validates it again on resume.
if [[ ! -f "$out/video_gate/report.json" ]]; then
    timeout --signal=TERM --kill-after=30s 45m python -u "$runner" gate "${opts[@]}" --gpus 0
fi
echo "Dispatch controller PID $$"
exec python -u "$runner" run "${opts[@]}" --gpus 0,1,2,4 --budget-hours "$2" "${@:3}"

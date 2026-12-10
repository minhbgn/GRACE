#!/usr/bin/env bash
# User-operated step 3 packet. Never submits jobs or synchronizes repositories.
set -euo pipefail
pilot_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
grace_dir=$(cd -- "$pilot_dir/../.." && pwd)
cd -- "$grace_dir"
action=${1:-plan}
if (( $# > 1 )); then
    echo 'Usage: bash experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh [plan|check|run|summarize|export]' >&2
    exit 2
fi
pilot_python=${PYTHON:-python}
pilot_samples=${PILOT_SAMPLES:-32}
pilot_output=${PILOT_OUTPUT:-$pilot_dir/outputs/static_pilot_sdpa_bf16_001}
if [[ ! $pilot_samples =~ ^[0-9]+$ ]] || (( 10#$pilot_samples < 1 || 10#$pilot_samples > 128 )); then
    echo 'PILOT_SAMPLES must be 1..128 (default 32)' >&2
    exit 2
fi
pilot_samples=$((10#$pilot_samples))
case "$action" in
    export)
        exec "$pilot_python" evaluation/audits/export_run_audit.py "$pilot_output/pilot_$pilot_samples"
        ;;
    plan|check|run|summarize) ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
if [[ $action == run || $action == summarize ]] && [[ -z ${W8_GATE:-} ]]; then
    echo 'Set W8_GATE to the passed exact-source BF16 v3 report.json; see evaluation/docs/README_static_fastv_pilot.md' >&2
    exit 2
fi
pilot_command=("$pilot_python" evaluation/runners/run_token_reduction_matrix.py "$action"
    --experiment "$pilot_dir/experiment.json" --output "$pilot_output"
    --models qat_w8 --suites hallusionbench,mmbench,scienceqa,ai2d,mmmu,seedbench_img,mmstar
    --methods fastv --retentions 1,.5 --fastv-score-layer 1 --w8-runtime packed --attn sdpa
    --image-pilot-samples "$pilot_samples" --gpu "${GPU:-0}")
if [[ -n ${W8_GATE:-} ]]; then
    pilot_command+=(--w8-gate "$W8_GATE")
fi
if [[ $action == run ]]; then
    # GNU timeout signals the process group, including workers and VRAM holder.
    exec timeout --signal=TERM --kill-after=30s 2h "${pilot_command[@]}"
fi
exec "${pilot_command[@]}"

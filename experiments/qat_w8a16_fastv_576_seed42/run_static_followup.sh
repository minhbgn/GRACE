#!/usr/bin/env bash
set -euo pipefail
followup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
grace_dir=$(cd -- "$followup_dir/../.." && pwd)
cd -- "$grace_dir"
action=${1:-plan}
if (( $# > 1 )); then
    echo 'Usage: run_static_followup.sh [plan|check|run|export]' >&2
    exit 2
fi
followup_command=("${PYTHON:-python}" evaluation/runners/continue_static_fastv_pilot.py
    "$action" --gpu "${GPU:-0}" --spec "$followup_dir/pilot_followup.json")
if [[ $action == run ]]; then
    exec timeout --signal=TERM --kill-after=30s 2h "${followup_command[@]}"
fi
exec "${followup_command[@]}"

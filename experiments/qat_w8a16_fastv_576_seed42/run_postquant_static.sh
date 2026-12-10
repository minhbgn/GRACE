#!/usr/bin/env bash
set -euo pipefail
packet_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
grace_dir=$(cd -- "$packet_dir/../.." && pwd)
cd -- "$grace_dir"
action=${1:-plan}
if (( $# )); then shift; fi
# The user selected the predetermined larger subsets on 10 December.
# A run still requires an explicit --budget-hours; plan/check never infer.
exec "${PYTHON:-python}" evaluation/runners/run_postquant_static.py "$action" \
    --spec "$packet_dir/postquant_static.json" --gpu "${GPU:-0}" \
    --video-subsets revised "$@"

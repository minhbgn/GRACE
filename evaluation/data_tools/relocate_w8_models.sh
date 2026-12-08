#!/usr/bin/env bash
# Run manually on the machine holding the exports; no GPU or network access.
set -euo pipefail

GRACE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
EXPERIMENT="$GRACE_ROOT/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42"
qat_source="$EXPERIMENT/w8g128/runs/qat"
grace_source="$EXPERIMENT/w8g128/runs/grace"
apply=false

usage() {
    cat <<'EOF'
Usage: bash evaluation/data_tools/relocate_w8_models.sh [--apply]
       [--qat-source DIR] [--grace-source DIR]

Preview by default. --apply moves the complete W8 run/export directories into
GRACE/models/Qwen3-VL-2B-LoRA-{QAT,GRACE}-W8A16, preserving all files.
Defaults select the completed 576-cap / 4096-token control, not older runs.
Relative source overrides start at your current working directory.
Run only after training/evaluation processes using these exports have stopped.
Requires Bash, Python 3 and GNU mv/realpath/stat; performs no GPU work.
EOF
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --apply) apply=true; shift ;;
        --qat-source|--grace-source)
            (($# >= 2)) || die "Missing directory after $1"
            [[ -n "$2" && "$2" != --* ]] || die "Missing directory after $1"
            if [[ "$1" == --qat-source ]]; then qat_source="$2"; else grace_source="$2"; fi
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1" ;;
    esac
done

[[ ! -L "$qat_source" && ! -L "$grace_source" ]] ||
    die 'Source overrides must name real directories, not directory symlinks'
sources=("$(realpath -m -- "$qat_source")" "$(realpath -m -- "$grace_source")")
destinations=("$GRACE_ROOT/models/Qwen3-VL-2B-LoRA-QAT-W8A16"
              "$GRACE_ROOT/models/Qwen3-VL-2B-LoRA-GRACE-W8A16")
methods=(qat grace)
pending=()

# Check both models before changing anything. Validate a destination on rerun too.
for i in 0 1; do
    src="${sources[i]}"; dst="${destinations[i]}"
    [[ "$src" != "$dst" && "$dst/" != "$src/"* && "$src/" != "$dst/"* ]] ||
        die "Source and destination must be separate directories: $src -> $dst"
    if [[ -e "$dst" || -L "$dst" ]]; then
        [[ ! -e "$src" && ! -L "$src" && -d "$dst" && ! -L "$dst" ]] ||
            die "Destination already exists; refusing to overwrite or merge: $dst"
        candidate="$dst"
        printf 'Already relocated: %s\n' "$dst"
    else
        [[ -d "$src" ]] || die "Source directory is missing: $src"
        candidate="$src"
        pending+=("$i")
        printf 'Move: %s\n  -> %s\n' "$src" "$dst"
    fi
    python3 - "$candidate" "${methods[i]}" <<'PY'
import json
import sys
from pathlib import Path

path, method = Path(sys.argv[1]), sys.argv[2]
def read(name):
    return json.loads((path / name).read_text())
config, summary, recipe = read('config.json'), read('run_summary.json'), read('launch_recipe.json')
if (config.get('model_type') != 'qwen3_vl'
        or config.get('qat', {}).get('bits') != 8
        or not config.get('qat_lora', {}).get('merged')
        or summary.get('complete') is not True or summary.get('profile') is not False
        or summary.get('global_step') != 256 or recipe.get('method') != method
        or not (path / 'EXPORT_COMPLETE').is_file()):
    sys.exit(f'Not a completed merged {method} W8 control export: {path}')
index = path / 'model.safetensors.index.json'
weights = set(read(index.name)['weight_map'].values()) if index.exists() else {'model.safetensors'}
if not weights or any(not (path / name).is_file() for name in weights):
    sys.exit(f'Missing model weight shards: {path}')
if (any(not (path / name).is_file() for name in ('tokenizer.json', 'tokenizer_config.json'))
        or not any((path / name).is_file() for name in ('processor_config.json', 'preprocessor_config.json'))):
    sys.exit(f'Missing tokenizer/processor assets: {path}')
PY
done

[[ "${sources[0]}/" != "${sources[1]}/"* && "${sources[1]}/" != "${sources[0]}/"* ]] ||
    die 'QAT and GRACE sources must be separate directories'

if ! "$apply"; then
    printf 'Preview only; no files changed. Re-run with --apply to move.\n'
    exit 0
fi
((${#pending[@]})) || { printf 'Both models are already relocated.\n'; exit 0; }

# A same-filesystem rename avoids copying/deleting a multi-GB export mid-failure.
asset_parent="$GRACE_ROOT/models"
while [[ ! -e "$asset_parent" ]]; do asset_parent="$(dirname -- "$asset_parent")"; done
for i in "${pending[@]}"; do
    [[ "$(stat -Lc %d -- "${sources[i]}")" == "$(stat -Lc %d -- "$asset_parent")" ]] ||
        die 'Cross-filesystem move refused; choose sources on the GRACE/models filesystem'
done
mkdir -p -- "$GRACE_ROOT/models"
for i in "${pending[@]}"; do
    # -T prevents nesting; -n prevents overwrites if a destination appeared meanwhile.
    mv -T -n -- "${sources[i]}" "${destinations[i]}"
    [[ ! -e "${sources[i]}" && -d "${destinations[i]}" ]] ||
        die "Move did not complete; inspect both paths before retrying: ${sources[i]}"
    printf 'Relocated: %s\n' "${destinations[i]}"
done

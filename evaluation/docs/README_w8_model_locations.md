# Stable LoRA W8 model locations

The completed **576-cap / 4,096-token** CE-only LoRA-QAT and LoRA-GRACE W8
exports now have stable evaluation locations under `GRACE/models`.

| Evaluation ID | Original directory relative to the experiment | New directory relative to GRACE |
| --- | --- | --- |
| `qat_w8` | `w8g128/runs/qat` | `models/Qwen3-VL-2B-LoRA-QAT-W8A16` |
| `grace_w8` | `w8g128/runs/grace` | `models/Qwen3-VL-2B-LoRA-GRACE-W8A16` |

The experiment is `experiments/released_bf16_init_32k_b128_p589824_t4096_seed42`.
QAT uses CE without distillation; GRACE adds GDKD/RCKA. Both start from the
released BF16 SFT checkpoint. W8A16 describes the intended quantization setting;
these remain the existing merged floating-point research exports loaded by
Transformers, without a new packed INT8 kernel or storage/speed claim.

## Move the exports manually

Run on the machine holding the weights, after stopping processes using these
directories. From the Distillation root:

```bash
# Read-only preview; validates both exports before any move.
bash reproduction/GRACE/evaluation/data_tools/relocate_w8_models.sh

# Move both complete directories, including processors, metadata and checkpoints.
bash reproduction/GRACE/evaluation/data_tools/relocate_w8_models.sh --apply
```

The script finds GRACE from its own location, so invocation works from any
working directory. If these same exports are currently elsewhere, pass
`--qat-source /path/to/qat --grace-source /path/to/grace` to both commands.
Relative overrides start at the invoking working directory. It requires Bash,
Python 3 and GNU coreutils. It checks completion, method, W8 configuration,
merged LoRA status, 256 updates, weight-shard presence and processor assets;
this is a structural check, not a fresh weight-hash or inference audit.

Both exports are checked before moving either. Existing destinations are never
merged or overwritten. Moves must stay on the same filesystem, allowing a
directory rename without a bulk copy/delete. If interrupted after one move,
rerun the same command: a valid destination whose source is absent is recognized
as already relocated. No source aliases are created. The two new asset
directories are ignored by Git, including their small metadata files.

## Evaluation lookup and verification

`EvaluationExperiment` in `evaluation/paths.py` supplies these locations to the
image, lmms-eval and video runners when loading this experiment's
`experiment.json` or `evaluation.json`. It preserves W4 paths, other experiments,
explicit `EXPERIMENT_DIR` roots and the original training configuration files.
Missing relocated weights fail normal preflight rather than selecting an older
checkpoint. `QAT_W8_MODEL_DIR` and `GRACE_W8_MODEL_DIR` override the respective
locations for this control when external asset storage is needed.

Inspect the generated image commands without loading models or allocating GPUs
(from `reproduction/GRACE`):

```bash
python3 evaluation/runners/run_local_development.py plan \
  --experiment experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/evaluation.json \
  --methods qat_w8,grace_w8 --suites mmstar \
  --output outputs/w8_model_locations
```

Both `--model_path` and `--processor_path` must name the new directories.
Standalone benchmark workers also accept these directories explicitly through
their existing `--model_path` / `--processor_path` arguments. Older default
experiment selections continue to identify their original controls; select the
576-cap config explicitly as above.

Historical results, manifests, training recipes and hashes retain their original
paths. Source and resolved-path identities have changed: use a **fresh output
directory** for future evaluations. Existing provenance/resume checks remain
enabled; do not edit saved artifacts or repin old outputs to resume them. The
training launchers still describe their original run directories, so do not
rerun them in the vacated locations as part of this relocation.

## Local validation, 2026-12-08

CPU fixture checks cover read-only preview, byte-preserving directory moves,
repeat invocation, destination conflicts, missing sources, wrong bit width,
source overrides and paths containing spaces. Mapping checks cover both current
configs, older controls, W4 paths, explicit experiment roots and asset overrides.
All 15 targeted relocation/mapping and lmms-matrix tests passed, as did Bash
syntax, Git whitespace checks and generated-command checks for both configs.
The broader 25-test layout/paper run had 22 passes, one skipped unavailable
historical artifact, and two errors because the pre-existing
`evaluation/provenance/upstream_20260925/manifest.json` is absent locally.
No real model export was moved locally; no remote or GPU validation was run.

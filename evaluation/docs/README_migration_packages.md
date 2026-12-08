# Repair package registrations after migration

Run manually on the server in the **same activated grace environment** used
for the W8 gate. From GRACE:

```bash
bash evaluation/data_tools/repair_migrated_packages.sh \
  --gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_bf16_v3_001/report.json
```

This command **installs missing packages automatically**. It scans every
package whose metadata the matrix runner records, plus core evaluator imports,
before starting repairs. It then retries imports and repairs recognized missing
transitive modules. Each package is attempted at most once; unrelated failures
do not hide the rest of the report. It installs into the interpreter printed at
startup. `MIGRATION_REPAIR_PYTHON=/path/to/python` is an explicit alternative to
the active `python`; legacy `GRACE_PYTHON` paths are not inherited by default.

For a read-only preview, append `--check`. To also restore missing metadata for
**every entry** in GRACE's `requirements.txt`, append `--all-requirements`.
That broader option includes training and optional tooling; it is unnecessary
for the initial static image smoke and may involve native builds. It does not
upgrade existing registered packages. No extras are assumed to be required by
the current experiment just because they occur in the upstream snapshot.

## Repair policy

- Missing `lmms-eval` and `qwen-vl-utils` use editable installation of the
  existing local source directories. The harness must be clean at commit
  `88b23e2bfa16a1edbc16e9e238ed82130b3a4f56`; source versions must match the
  known 0.7.1 / 0.0.14 pins. Missing source is reported, not cloned or silently
  replaced. Editable metadata pointing at the previous account is repaired
  when its version agrees with the expected local version.
- Other missing distributions use the exact version from the supplied passed
  gate where available, otherwise a recoverable import version, otherwise the
  repository requirements pin (decord uses the existing setup's 0.6.0 pin).
  The chosen origin and exact command are printed and recorded. Requirements
  are an upstream environment snapshot, **not proof of the migrated server's
  previous version**. The script never invents a version or selects latest.
- Every pip install uses `--no-deps`. Registered packages are preserved even
  if they differ from requirements. Editable builds may fetch isolated build
  tooling; runtime dependency upgrades are disabled. Missing dependencies
  discovered during imports are installed separately only when a known pin
  exists. Existing versions are snapshotted before/after; any unexpected change
  or gate runtime-version mismatch makes the final report fail.
- Torch/torchvision repairs require a recoverable `+cuNNN` or `+cpu` build
  identity and use the corresponding official PyTorch wheel index. The passed
  gate provides Torch's exact build. Missing native tools without a safe known
  build identity, binary/ABI errors, unrecognized import names, incompatible
  registered packages and installation failures remain unresolved in the same
  report; no force-reinstall or dependency upgrade is attempted to conceal them.

## Results

The command prints a fresh directory under ignored
`outputs/migration_package_repair/`. It contains:

- `report.json`: interpreter, package versions before/after, all missing
  metadata/imports, proposed/executed commands and unresolved errors.
- `install.log`: pip output for attempted repairs.

Exit 0 means the checked metadata/import scope passed. Exit 1 means unresolved
items remain; inspect/share this one report instead of relaunching the GPU job
to discover packages one at a time. Re-running creates a new report and skips
packages already repaired. `--output NEW_DIRECTORY` chooses an explicit report
location; an existing directory is refused.

Import checks run in separate offline subprocesses with CUDA hidden and bounded
timeouts. The Transformers check also imports `AutoProcessor` and
`Qwen3VLForConditionalGeneration`; qwen-vl-utils checks `process_vision_info`.
No models, datasets or checkpoints are downloaded or loaded and no inference is
launched. This is a package/environment repair, **not an inventory of missing
model/dataset files, an entire optional dependency closure, or a GPU gate**.
The server environment is not inspected by the local agent.

After a pass, retry the bounded static smoke in a fresh output directory. Keep
the existing numerical gate only while its enforced code/model/runtime/
precision identities still match. This helper changes none of its critical
sources. Do not run package repairs in an environment used by an active job.

# Return a completed run for local audit

Coding agents stay on the local machine. After reviewed code has been committed
and synchronized, the user runs this collector manually on the server holding
the outputs. It reads saved evidence with the Python standard library; no GPU,
model loading, package installation, inference, Git staging or network access is
performed. Existing results and their source hashes are not rewritten. This
collector currently supports **completed `run_token_reduction_matrix.py`
matrices**, including their `smoke_N` and `full` directories. Incomplete runs and
other runner layouts fail explicitly; use the existing progress/health workflow
for those diagnostics.

## Current command: export the passed static FastV smoke

From `reproduction/GRACE` on the server, after the original job has finished:

```bash
python evaluation/audits/export_run_audit.py export \
  --run experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_bf16_v3_001/smoke_3 \
  --gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_bf16_v3_001/report.json \
  --name static_fastv_sdpa_bf16_smoke3_20261210

python evaluation/audits/export_run_audit.py verify \
  reports/run_audits/static_fastv_sdpa_bf16_smoke3_20261210
```

Use the actual output path if the passed run used a different name. `--run`
must contain `protocol.json` and `comparison.json`: the runner appends
`smoke_3`/`full` to its `--output`. `--gate` must be the exact original report
whose bytes match `protocol.policy.w8_gate_sha256`; omit it for a run without a
W8 gate reference. Every export requires a fresh `--name`. Exporting this
finished smoke requires no rerun or GPU allocation. The collector is a separate
tool and changes none of the gate-critical sources.

## What to transfer next time

Transfer **the entire generated `reports/run_audits/NAME/` directory**. It holds:

| Bundle file | Evidence and scope |
| --- | --- |
| `README.md`, `audit.json` | Entry point, verification scope, source-file matches at export time, export checkout HEAD/branch/dirty flag, missing FastV telemetry fields and per-question packed-call checks |
| `manifest.json` | SHA256/size of every curated payload; original filenames/hashes/sizes checked on the server; exporter source hash; exact gate identity |
| `protocol.json`, `comparison.json` | Curated run policy, precision, seed, package versions, source hashes, paired sample identity, completion/scoring/token/time/memory summaries |
| `gate.json` | Curated full referenced gate: per-call arithmetic and weight-reconstruction metrics, tolerances, hardware/precision, module coverage and adapter/cache checks; prompt, generated IDs and top-logit payloads omitted |
| `MODEL/model_provenance.json` | Recorded checkpoint/config/sidecar hashes and export-validation receipt, with numeric configuration; private asset paths omitted |
| `datasets/*.json` | Recorded question identity, annotation hashes and image-inventory digest. Absolute annotation paths become opaque hashed path IDs. Image inventory is size/mtime based, not pixel hashing |
| `MODEL/SUITE/METHOD_rNNN/completion.json` | Original completion attempt ID and artifact hashes, plus validated summary |
| Same directory: `job.json`, `runtime.json`, `validated.json`, `exit.json` | Curated job/protocol binding, converted modules/dtypes/learned-scale identity, fused calls, validation and exit status |
| Same directory: `progress_summary.json` | Available pinned event timestamps, worker elapsed time, per-question request durations and warning/error counts. Request durations include fixed-output profiles; worker elapsed includes model loading and excludes controller preflight/queue. Hostnames, PIDs and log messages omitted; unavailable/partial coverage stays explicit |
| Same directory: `telemetry-*.jsonl` | All questions in original order, full numeric timing/repeat, selector/count/retained-position, per-layer token/KV/cache-history and fused-call telemetry available in the original schema; shards split near 1 MiB without truncation |

The collector verifies **all files named in every `COMPLETE.json.sha256`**, even
excluded prediction/log files. It also checks completion versus comparison and
validated summaries, successful exit, job-policy binding, telemetry coverage
and paired question identity. A mismatched/missing file or unrelated gate
aborts before publishing. Missing numerical telemetry is flagged, never invented.
Source edits after execution are reported as mismatches; source hashes in the
original run remain unchanged. Checkout identity is explicitly **at export time**.

This makes a detailed local **numerical/runtime audit** possible. It does not
transfer the raw bytes needed to independently repeat server-side raw hashes,
rescore predictions or rehash weights/data. `verify` checks the transferred
bundle against its manifest; it is not cryptographic attestation of the server
or a new scientific pass. Model/data identities are recorded metadata, not a
fresh asset rehash. A valid bundle can contain scientific failures or missing
kernel/cache evidence; inspect `audit.json` and the underlying metrics.

For a byte-for-byte raw audit, retain on the server: matrix `protocol.json`,
`comparison.json`, `MODEL/model_provenance.json`, `datasets/*.json`, each
configuration's `COMPLETE.json`, its selected attempt and **every artifact
listed in that marker**, and the referenced gate `report.json`. In particular,
`job.json`, `runtime.json`, `validated.json`, `telemetry.jsonl` and `exit.json`
are needed for runtime inspection; `results.json` and per-question results/
samples are needed for independent rescoring. Request additional targeted
evidence through the user under the existing confidentiality rules; do not put
these raw files in Git by default. Weights/datasets stay on the asset machine.

## Review, commit and synchronize manually

The export is capped at **5 MiB/file and 20 MiB total**, including its manifest.
It never silently samples/truncates. Oversized runs need a separately reviewed
collection scope; do not rerun an experiment merely to shrink a report. JSON
filtering excludes known content/path fields and arbitrary free text, but is
not a confidentiality guarantee. Review even small files before staging.
`reports/.gitattributes` keeps bundle text in LF form so Git checkout line-ending
conversion does not break the payload hashes.

From the GRACE root, inspect the generated files and stage only this bundle:

```bash
git status --short -- reports/run_audits/static_fastv_sdpa_bf16_smoke3_20261210
# Read the bundle and check confidentiality/redistribution first.
git add -- reports/run_audits/static_fastv_sdpa_bf16_smoke3_20261210
git diff --cached --stat
git diff --cached -- reports/run_audits/static_fastv_sdpa_bf16_smoke3_20261210
# After reviewing the complete staged set, user-approved commit in GRACE:
git commit -m "Record static FastV smoke audit bundle"
```

Do not use blanket staging or include unrelated staged changes. The user then
runs from **Distillation root on the exporting machine**, under normal explicit
synchronization approval:

```bash
bash scripts/sync_push.sh
bash scripts/sync_push.sh --apply
```

This pushes the child first and records its exact parent Gitlink. On the local
receiving machine, with no dependent jobs using the checkout:

```bash
bash scripts/sync_pull.sh
bash scripts/sync_pull.sh --apply
python3 reproduction/GRACE/evaluation/audits/export_run_audit.py verify \
  reproduction/GRACE/reports/run_audits/static_fastv_sdpa_bf16_smoke3_20261210
```

Stop on dirty-check/conflict/divergence/partial-sync failures and inspect them.
Neither the collector nor the coding agent commits, pushes, pulls or executes
anything on the server automatically. After transfer, give the local agent the
bundle path. Preserve original raw evidence server-side for targeted follow-up.

## Local validation

From GRACE: `python3 -m unittest evaluation.tests.test_export_run_audit -v`.
Fixtures check completion/gate/hash and population binding, full cache/selector
traces, progress timing, content filtering, no overwrite, bounded sharding, explicit missing
telemetry, source drift, traversal/symlinks and transfer tampering. These are CPU
checks, not validation of the current server artifacts or CUDA execution.

# Return a completed run for local audit

## Full static image and video results

For a completed `postquant_static_w8_v1` run, use the
[dedicated exporter](README_postquant_static.md#one-result-handoff) if the
48 MiB packet limit is reached. The 13 December user export of
`postquant_static_004_20261213T050159_935831Z` already succeeded with
`--max-total-mib 128`. Keep that bundle intact. No new export is needed.

Before staging, confirm that the exporting GRACE checkout has the binary
rule in `reports/.gitattributes`. From the GRACE root run

```bash
BUNDLE=reports/run_audits/postquant_static_004_20261213T050159_935831Z
python evaluation/audits/export_postquant_static.py verify "$BUNDLE"
git check-attr text eol -- "$BUNDLE/qat_w8/videommmu_perception/fastv_r050/telemetry-000.jsonl.gz"
sha256sum "$BUNDLE/manifest.json"
```

Expect `text: unset` and `eol: unspecified`. Stop if Git would normalize
gzip bytes. Retain the manifest digest for comparison on receipt.
Review all files for confidentiality and redistribution, including compressed
records. After approved staging of the exact bundle, check what Git will store
before any commit. This check compares the entire index subtree with the
verified working files, including the manifest.

```bash
python evaluation/audits/export_postquant_static.py verify "$BUNDLE" &&
python - "$BUNDLE" <<'PY'
from pathlib import Path
import subprocess, sys
root = Path(sys.argv[1])
files = {p.as_posix() for p in root.rglob('*') if p.is_file()}
entries = subprocess.check_output(['git', 'ls-files', '-s', '-z', '--', str(root)]).decode().split('\0')
for entry in filter(None, entries):
    metadata, name = entry.split('\t', 1)
    mode, oid, stage = metadata.split()
    raw = subprocess.check_output(['git', 'hash-object', '--no-filters', '--', name], text=True).strip()
    if stage != '0' or mode != '100644' or name not in files or raw != oid:
        raise SystemExit(f'Unexpected or changed staged file: {name}')
    files.remove(name)
if files:
    raise SystemExit(f'Missing {len(files)} staged files')
print('Every staged bundle file matches the verified bytes.')
PY
```

The [synchronization procedure below](#review-commit-and-synchronize-manually)
requires clean children and compatible history. Stop if either side has
uncommitted work or divergent commits. On receipt compare the manifest digest,
repeat the packet verification and run the
[bounded CPU review](README_cpu_review_and_reference.md#review-a-returned-audit-bundle).

Coding agents stay on the local machine. After reviewed code has been committed
and synchronized, the user runs this collector manually on the server holding
the outputs. It reads saved evidence with the Python standard library; no GPU,
model loading, package installation, inference, Git staging or network access is
performed. Existing results and their source hashes are not rewritten. This
collector currently supports **completed `run_token_reduction_matrix.py`
matrices**, including their `smoke_N`, `pilot_N` and `full` directories. Incomplete runs and
other runner layouts fail explicitly; use the existing progress/health workflow
for those diagnostics.

The [reviewed static continuation](README_static_fastv_followup.md) automatically
exports after all fourteen execution cells finish. Its single bundle also
includes `quality_review.json` and `video_cpu_preparation.json`, with explicit
quality/video review flags and imported-marker provenance. Recorded cutoffs do
not become a quality pass. The original partial pilot remains preserved and
cannot itself be exported as a completed matrix.

For the 10 December static pilot intentionally stopped at ScienceQA/FastV
cutoffs, use the [partial-pilot diagnostic handoff](README_static_fastv_pilot.md#pilot-stopped-for-cutoff-review).
The existing `export` command does not support that incomplete matrix; preserve
it and transfer the health snapshot plus comparison/protocol for review. Do not
change completion markers or drop pending rows to make an export pass.

## Current command: export the passed static FastV smoke

From `reproduction/GRACE` on the server, after the original job has finished:

```bash
python evaluation/audits/export_run_audit.py \
  experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_bf16_v3_001
```

Only the **run folder** is required. Use the actual path if the passed run used
a different name. You can supply the runner's output folder above, or its exact
`smoke_3`/`pilot_32`/`full` child containing `protocol.json` and `comparison.json`. If more
than one child matrix exists, specify the child explicitly; the collector will
not guess which run you want.

The command:

1. Reads the completed results and recorded settings from that run.
2. Finds its original W8 correctness-check report automatically by matching the
   hash recorded in the protocol, searching the surrounding `outputs/` tree.
3. Checks that the saved attempt files still match their completion hashes and
   that the summaries, question populations and telemetry agree.
4. Collects numerical evidence for local review, leaving prompts, predictions,
   model weights and datasets on the server.
5. Writes a fresh timestamped folder under `reports/run_audits/`, verifies the
   written bundle and prints its location for review and Git synchronization.

It needs no GPU and does not rerun the experiment or commit/push anything.
For example, the generated folder will look like
`reports/run_audits/paired_sdpa_bf16_v3_001_smoke_3_<UTC_TIMESTAMP>/`.

Optional overrides remain: `--name NAME` selects a specific fresh folder name;
`--gate PATH` supplies the original report when it was moved outside the
surrounding output tree. Automatic gate search is bounded and ignores caches,
assets, hidden/symlink directories and raw attempt directories. If the exact
gate cannot be found, collection stops with an actionable message. A run without
a gate reference needs no gate lookup. The earlier
`export --run PATH --gate PATH --name NAME` syntax still works. This separate
collector changes none of the gate-critical sources or historical artifacts.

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
# Replace this value with the reports/run_audits/... path printed by the collector.
audit_bundle='reports/run_audits/NAME_PRINTED_BY_EXPORTER'
git status --short -- "$audit_bundle"
# Read the bundle and check confidentiality/redistribution first.
git add -- "$audit_bundle"
git diff --cached --stat
git diff --cached -- "$audit_bundle"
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
  reproduction/GRACE/reports/run_audits/NAME_PRINTED_BY_EXPORTER
```

Stop on dirty-check/conflict/divergence/partial-sync failures and inspect them.
Neither the collector nor the coding agent commits, pushes, pulls or executes
anything on the server automatically. After transfer, give the local agent the
bundle path. Preserve original raw evidence server-side for targeted follow-up.

## Local validation

From GRACE: `python3 -m unittest evaluation.tests.test_export_run_audit -v`.
Fixtures check completion/gate/hash and population binding, full cache/selector
traces, progress timing, content filtering, no overwrite, bounded sharding, explicit missing
telemetry, source drift, traversal/symlinks and transfer tampering. CLI fixtures
also cover folder-only export, automatic gate matching/naming/verification,
ambiguous children, moved gates and backward-compatible flags. These are CPU
checks, not validation of the current server artifacts or CUDA execution.

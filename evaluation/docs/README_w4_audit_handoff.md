# Return the completed November QAT W4 results

Use the existing [120-cell results](../../experiments/qat_int4_token_reduction_576_seed42/REPORT.md)
for aggregate analysis. This procedure adds request-level timing, token counts,
profile observations and provenance for local checks. It reads saved files
with Python 3.10+ and requires no GPU, checkpoint loading or new inference.

The [catalog](../protocols/result_catalog.json) selects 73 original, 45 recovery
and 2 matched replacement completions. The separate 50-question VideoMME
sweep adds ten timing jobs. A single matrix directory misses part of the study.
Keep the complete outputs tree on the server in its November 25 layout.
Leave the original protocols and current W8 reports intact.

## 1. Prepare and synchronize the collector

Run from the laptop's Distillation root. Check all worktrees first.

```bash
git status -sb
git -C reproduction/GRACE status -sb
git -C reproduction/LLMC status -sb
git submodule status
cd reproduction/GRACE
python3 -B -m evaluation.audits.export_w4_audit plan
python3 -B -m unittest evaluation.tests.test_export_w4_audit evaluation.tests.test_export_run_audit -q
```

Expect 337,000 scored requests and 500 separate timing requests. The plan
checks the catalog and both dated summary hashes. It does not access raw data.
Review the following files and any other pending work separately. With explicit
commit approval and an otherwise empty index, from GRACE run

```bash
git add -- evaluation/audits/export_w4_audit.py evaluation/tests/test_export_w4_audit.py evaluation/docs/README_w4_audit_handoff.md
git diff --cached --stat
git diff --cached --check
git diff --cached
git commit -m "Export the frozen November W4 catalog and separate VideoMME timing evidence"
```

For both transfers, keep GRACE on `qat-int4-token-reduction`, LLMC on
`fyp-integration` and Distillation on `main`. Synchronization requires clean
children. Preserve other changes and review them separately before sync.
Stop on a dirty child, divergence, conflict, failed check or partial sync.
Avoid pulling while a dependent job is running. Run each preview separately,
inspect the plan and only apply with explicit sync approval.

On the **laptop** from Distillation root run

```bash
bash scripts/sync_push.sh
bash scripts/sync_push.sh --apply
```

On the **server** from Distillation root run manually

```bash
bash scripts/sync_pull.sh
bash scripts/sync_pull.sh --apply
```

## 2. Export on the server

From the server Distillation root run manually

```bash
cd reproduction/GRACE
python3 -B -m evaluation.audits.export_w4_audit plan
python3 -B -m evaluation.audits.export_w4_audit export --max-total-mib 96
```

The collector checks every pinned marker and completion-listed file, including
private files in place. It checks attempts, successful exits, validation records,
INT4 execution, trace coverage, layer counts, aggregate timing, fixed profiles
and timing-sample order and projections. It records current source drift without
requiring a historical checkout. Each export uses a fresh UTC directory under
`reports/run_audits/`. The per-file cap is 5 MiB. The explicit total cap above
allows for 337,500 requests. Failures leave no published partial bundle. If a
file is missing or a hash differs, keep the original and record the error and
relative path. Do not regenerate runs or modify evidence.

Set BUNDLE to the **exact directory printed by the exporter** and retain the
printed manifest SHA-256 separately for the laptop check.

```bash
BUNDLE='reports/run_audits/qat_w4_catalog_TIMESTAMP'
python3 -B -m evaluation.audits.export_run_audit verify "$BUNDLE"
sha256sum "$BUNDLE/manifest.json"
du -sh "$BUNDLE"
git status --short -- "$BUNDLE"
git check-attr text eol -- "$BUNDLE/qat_w4/ai2d/baseline_r100/telemetry-000.jsonl.gz"
```

Expect `text: unset` and `eol: unspecified` on gzip. Inspect all metadata,
relative filenames and compressed rows for confidentiality, redistribution
and scope. The collector retains numeric traces and curated receipts.
Keep prompts, answers, generated IDs, raw logs, predictions, weights, media,
credentials and datasets on the server. Filtering and file size limits alone
cannot establish that a bundle is safe to share.

## 3. Return only the reviewed directory

After review and explicit staging approval, with an empty GRACE index, run
from the same server shell. This checks every staged byte against the
verified working bundle and catches ignored files and newline conversion.

```bash
git add -- "$BUNDLE"
git diff --cached --stat
python3 -B -m evaluation.audits.export_run_audit verify "$BUNDLE" &&
python3 - "$BUNDLE" <<'PY'
from pathlib import Path
import subprocess, sys
root = Path(sys.argv[1])
files = {p.as_posix() for p in root.rglob('*') if p.is_file()}
entries = subprocess.check_output(['git', 'ls-files', '-s', '-z', '--', str(root)]).decode().split('\0')
for entry in filter(None, entries):
    meta, name = entry.split('\t', 1)
    mode, oid, stage = meta.split()
    raw = subprocess.check_output(['git', 'hash-object', '--no-filters', '--', name], text=True).strip()
    if stage != '0' or mode != '100644' or name not in files or raw != oid:
        raise SystemExit(f'Unexpected or changed staged file: {name}')
    files.remove(name)
if files:
    raise SystemExit(f'Missing {len(files)} staged files')
print('All staged bundle bytes match.')
PY
```

After confirming that only this complete bundle is staged and receiving
commit and sync approval, run from GRACE on the **server**. Review the
preview before applying.

```bash
git commit -m "Record the completed W4 catalog and timing audit"
cd ../..
bash scripts/sync_push.sh
bash scripts/sync_push.sh --apply
```

On the **laptop** from Distillation root run

```bash
bash scripts/sync_pull.sh
bash scripts/sync_pull.sh --apply
cd reproduction/GRACE
BUNDLE='reports/run_audits/qat_w4_catalog_TIMESTAMP'
sha256sum "$BUNDLE/manifest.json"
python3 -B -m evaluation.audits.export_run_audit verify "$BUNDLE"
python3 -B -m evaluation.audits.export_w4_audit review "$BUNDLE"
```

Compare the digest to the server copy. The review checks all 130 trace counts
and model totals, plus both timing projections, against the original summaries.
It prints image mean, median and nearest-rank p95 model latency for baseline
and r50 on the four shared suites. The `all` row includes every answer length.
The three size bands restrict each arm to two-token outputs independently.
Local verification covers transferred bytes only. It cannot
rehash omitted raw data, rescore predictions or validate the GPU kernels.

## 4. Interpret the returned evidence

- `comparison.json` and `qat_w4/SUITE/CONFIG/telemetry-*.jsonl.gz` cover scored
  requests. Keep the 32-token profiles separate. Use `single_worker_indices`
  and scheduling receipts for recovered video. Exclude the three unmatched
  Video-MMMU resolution-r10 cells from paired estimates.
- `timing_comparison.json` and `timing50/CONFIG/` cover the separate balanced
  VideoMME sweep. Each row represents 36 questions. Strata 1–5 are short
  duration quintiles and 6–10 are medium. Request timing includes preparation
  and staging. The full image runs provide model timing only.
- Start with [the four shared image populations](../../experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md).
  Check coverage, token lengths, output lengths, median and tail latency by
  original visual length. Population hashes alone cannot establish row order.
  Compare distributions when individual identities cannot be paired.

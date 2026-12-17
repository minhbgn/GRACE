# FastV / W8 implementation handoff

**17 December 2026 · Evaluation reported complete.** Start with the
[results-only handoff](#results-only-handoff). Save the
[A1 lessons, design choices, decision trees and supervisor preparation](a1_design_and_supervisor_review.md)
for a separate discussion after the results review.

## Results-only handoff

The final [Joint 003 bundle](../../reports/run_audits/postquant_joint_003_20261217T030621_946564Z/README.md)
includes the reused Joint 002 evidence. Pair it with the
[Static 004 controls](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/README.md).
Local manifest verification passed for 674 and 190 payloads respectively.
Scientific review remains open. The local check cannot rehash server-only
artifacts or independently rescore private predictions.

**Paste into a new chat at the Distillation root**

> Focus only on the completed A1 results. Read the results-only handoff in
> `reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md`.
> Use the final Joint 003 bundle and matched Static 004 controls. Check coverage,
> provenance, gates, scoring and whether the comparisons are fair. Report
> per-suite quality changes, actual token counts and decoder work, timing,
> memory, cutoffs, uncertainty and recovery sensitivity. Separate images from
> sampled video, and distinguish sample scores from weighted estimates. Show
> counterexamples, limitations and any missing evidence. Stop at the findings.
> Leave design notes, A2/B1 planning and supervisor preparation for later.

Use the [recovery record](joint_recovery_003.md#sensitivity-analysis) to interpret
002/003 origins and [flagged video questions](../../reports/run_audits/postquant_joint_003_20261217T030621_946564Z/sensitivity.json).
Check the planned 48 follow-up cells and 113,200 scored requests across both
origins separately from the 24 control cells. The interim snapshot and smoke
are historical diagnostics. The dated launch instructions below are archival.

**15 December 2026 · Recovery history** — [Joint 003](joint_recovery_003.md)
followed a Joint 002 SparseVLM request exceeding the 256 MiB priority guard.

**13 December 2026 · Historical sequence** — [Joint preflight, packed video gate and resumable image/video queue](joint_run_20261213.md#manual-server-sequence).

## Table of contents

1. [Dec 13 diary and next actions](#dec-13-diary-and-next-actions)
2. [Current design](#current-design)
3. [Image validation sequence](#image-validation-sequence)
4. [Next implementation work for video](#next-implementation-work-for-video)
5. [Evidence and troubleshooting](#evidence-and-troubleshooting)
6. [Historical decisions and fixes](#historical-decisions-and-fixes)

## Dec 13 diary and next actions

| Order | Task | Status and completion evidence |
|---|---|---|
| 1 | Review static FastV 004 | **Complete.** [All 24 cells and 12 comparison pairs reviewed](static_004_review_20261213.md). |
| 2 | Validate dynamic FastV, DART and both SparseVLM variants on images | **Complete.** Both gates passed, with 18 scored MMStar requests. |
| 3 | Review the image smoke | **Complete.** [Reviewed smoke and prepared the four-method full run](image_smoke_review_20261213.md). Full execution pending. |
| 4 | Implement global video selection for all four methods | **Local CPU checks passed.** [Adapter, contracts and joint queue](joint_run_20261213.md). |
| 5 | Check the packed video adapters and evaluate both modalities | **First vision comparison failed.** [Review the revised vision checks](joint_run_20261213.md#vision-checks-for-the-second-attempt) and rerun the bounded gate before launching 48 cells. |

Static r50 lowered every supported image score by 1.89–6.20 pp. The sampled
video runs achieved 1.25–1.99× model speedups. These results justify comparing
other selectors. They do not validate those selectors or establish video
quality equivalence. Keep [input-length-adaptive pruning](README.md#future-investigation-of-input-length-adaptive-pruning)
for after the planned comparisons.

## Current design

**Approach A1** applies one reducer at a time during inference on the frozen
CE-only LoRA-QAT W8A16 export initialized from released BF16 SFT. Keep the
trained group-128 scales, vision encoder, processor, prompts and scoring fixed.
Use signed packed INT8 weights, BF16 activations, FP32 accumulation and SDPA.
The v3 contract defaults to `--allow-fp16` off. Leave it off for this comparison.
The [runtime](../../evaluation/protocols/qat_w8_runtime.py) validates the
model, sidecar, precision, backend and source identities before dispatch.

### Single-image methods

The shared [matrix runner](../../evaluation/runners/run_token_reduction_matrix.py)
uses batch one, unpadded input, seed 42, 4,096–589,824 pixels and greedy
generation capped at 256 tokens. Layer indices are zero-based. Compact after
the scoring layer while retaining text, delimiters, original M-RoPE coordinates
and aligned pending DeepStack features. Physical cache lengths can differ by layer.

| Matrix method | Selection and decode | What to measure at nominal r = 0.5 |
|---|---|---|
| `baseline` | Full prompt and cached decode at r = 1 | Matched packed-W8 reference for every method |
| [`fastv`](../../evaluation/protocols/fastv_runtime.py) | Score once with the final prompt query at layer 1. Compact before layer 2 and cache that subset. | Retain `max(1, round(N × r))` visual tokens. Verify order and one selection. |
| [`dynamic_fastv`](../../evaluation/protocols/dynamic_fastv_runtime.py) | Encode vision once. Replay the full uncached prefix and rerank all original candidates for each output decision. | Same budget per step. Measure candidate re-entry, selector calls and recomputation across every prefix. |
| `dart` | Select from image/text pivots using cosine dissimilarity after layer 1. Cache the result. | Count pivot tokens and rounded per-pivot quotas. With 576 tokens and eight pivots the usual count is 292. |
| `sparsevlm_fixed` | Rank with visually relevant text raters after layer 1. No recycling. | Fixed-budget ablation with the same rounded count as static FastV. |
| `sparsevlm` | Apply rank-adaptive pruning and recycling after layers 1, 5 and 14. | The parameter controls deletion strength at each event. Record actual counts, ranks, anchors and recycled groups. |

Use [experiment.json](experiment.json) for the checkpoint and inference defaults
and [feature_reduction.json](feature_reduction.json) for pivots, rank tolerances
and recycling. The CLI sets the requested methods. Inspect the plan's
`configurations` and each job, since the inherited `policy.methods` field
still lists FastV alone. Consult the [dynamic design](../../evaluation/docs/README_dynamic_fastv.md)
and [DART and SparseVLM design](../../evaluation/docs/README_feature_reduction.md)
for method details.

## Image validation sequence

**Completed smoke.** The commands below document the original measurement. Keep both passed reports for the full run.

**[Open the single Bash block for both gates, the smoke and export](static_004_review_20261213.md#proposed-server-packet).**
Run manually from GRACE root on the reviewed server checkout after approval.
The proposed timeout budget is 85 minutes on one idle A100 plus shutdown.
Use a fresh output directory. No retraining or model export is planned.

| Stage | Limit | Advance only when |
|---|---:|---|
| [W8 and dynamic FastV](../../evaluation/tests/check_fastv_w8.py) | 20 min | The new report passes arithmetic, static adapter and `checks.dynamic_fastv`. The static 004 gate lacks the dynamic check. |
| [DART and SparseVLM](../../evaluation/tests/check_feature_reduction.py) | 20 min | The supplemental gate binds the first report's hash and passes all three configurations, including no-op parity, pruned replay, repeatability and physical reduction. |
| MMStar smoke | 45 min | All six cells finish on the same three image rows with positive packed calls and complete scoring and telemetry. Export the completed matrix for review. |

**Review before expanding.** Inspect the 18 scored requests separately from
fixed-32 profiles. Compare per-layer decoder work, output lengths, cutoffs,
selector time, model latency and peak allocated memory. Verify recycling was
exercised. For dynamic FastV check first-step agreement with static and later
candidate re-entry. Static generated exactly two tokens on 99.68% of image
rows, leaving little opportunity to change a one-token answer after prefill.
A later multi-token pilot can test reranking more directly.

## Next implementation work for video

The [joint guide](joint_run_20261213.md) supersedes the earlier image-first
deferral. The [adapter](../../evaluation/protocols/video_reducers.py) reuses
streamed vision, original coordinates and layer-specific physical cache offsets.
Dynamic FastV rebuilds each prefix with temporary KV. DART and both SparseVLM
variants select across the clip and reuse their compact caches. Adaptive events
record recycled groups and preserve pending DeepStack features. The shared
video worker now accepts optional measurement, validation and journal hooks.
The independent prefix reference accepts a per-layer transform. Historical
artifacts retain their original source hashes.

The [new gate](../../evaluation/tests/check_video_reducers.py) compares streamed
and native features, full retention and pruned replay. The local CPU regression
run after the vision revision passed 141 tests with one skipped pinned Video-MMMU parser test. The
[server preflight](joint_run_20261213.md#manual-server-sequence) checks the
actual harness and sample manifests. Inspect the bounded GPU gate and resource
requirements before starting the queue. Long-context performance is unknown.

## Evidence and troubleshooting

- **During a run**, inspect `progress.log`, `status.json`, `heartbeat.json` and
  worker `run.log`. A heartbeat indicates liveness. Check stage and request
  counts for progress. [Monitoring examples](IMPLEMENTATION_HISTORY.md#logging-and-health-checks-without-agent-server-access)
  use historical paths.
- **On failure**, preserve the attempt, report and logs. Stop on numerical,
  cache, source, scoring, OOM or timeout errors. Review cap hits before quality
  claims. For missing package registrations see the [migration guide](../../evaluation/docs/README_migration_packages.md).
- **On completion**, follow the [audit handoff](../../evaluation/docs/README_run_audit_handoff.md).
  Return the full curated bundle after review. If collection fails, retry
  collection from the saved matrix. Raw data, predictions and weights stay
  on the server.
- **For comparison**, see the [static 004 review](static_004_review_20261213.md),
  [measured work tables](../../reports/method_comparisons/static_004_20261213/comparison.md)
  and [research plan](README.md). Dense-versus-packed quality and the W8
  resolution, uniform and merge controls remain separate open comparisons.

## Historical decisions and fixes

The [8–11 December archive](IMPLEMENTATION_HISTORY.md) preserves the previous
handoff, including failed attempts and superseded commands. The links below
also keep older experiment journal references usable.

- <a id="full-model-sdpa-parity-failure--8-december-1335-sgt"></a>[Full-model SDPA mismatch](IMPLEMENTATION_HISTORY.md#full-model-sdpa-parity-failure--8-december-1335-sgt)
- <a id="diagnostic-review--8-december-1618-sgt"></a>[Dense and packed precision diagnostics](IMPLEMENTATION_HISTORY.md#diagnostic-review--8-december-1618-sgt)
- <a id="proposed-correction--reviewable-protocol-not-active-code"></a>[Proposed numerical checks](IMPLEMENTATION_HISTORY.md#proposed-correction--reviewable-protocol-not-active-code)
- <a id="approved-fp32-oracle-v2-implementation"></a>[Approved FP32 oracle v2](IMPLEMENTATION_HISTORY.md#approved-fp32-oracle-v2-implementation)
- <a id="v2-synthetic-kernel-failure-review--8-december-1724-sgt"></a>[FP16 synthetic failures](IMPLEMENTATION_HISTORY.md#v2-synthetic-kernel-failure-review--8-december-1724-sgt)
- <a id="current-bf16-default-v3-packet--8-december"></a>[BF16 default and v3 validation](IMPLEMENTATION_HISTORY.md#current-bf16-default-v3-packet--8-december)
- <a id="export-initialization-preflight-fix--8-december-1805-sgt"></a>[Migrated initialization path](IMPLEMENTATION_HISTORY.md#export-initialization-preflight-fix--8-december-1805-sgt)
- <a id="lmms-eval-metadata-repair-after-migration--8-december"></a>[Missing package metadata](IMPLEMENTATION_HISTORY.md#lmms-eval-metadata-repair-after-migration--8-december)
- <a id="logging-and-health-checks-without-agent-server-access"></a>[Logging and health checks](IMPLEMENTATION_HISTORY.md#logging-and-health-checks-without-agent-server-access)
- <a id="december-10--video-gate-failures-and-corrections"></a>[Video gate failures and shape-matched reference](IMPLEMENTATION_HISTORY.md#december-10--video-gate-failures-and-corrections)
- <a id="december-11--dart-and-sparsevlm-image-implementation"></a>[DART and SparseVLM CPU checks](IMPLEMENTATION_HISTORY.md#december-11--dart-and-sparsevlm-image-implementation)

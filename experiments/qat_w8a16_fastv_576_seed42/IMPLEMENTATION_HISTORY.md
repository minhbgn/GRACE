# Implementation history · 8–11 December 2026

**Archive only.** [Return to the current design and next steps](IMPLEMENTATION.md).
The commands, holds and status claims below describe earlier attempts.
Preserve their outputs. Use the current handoff to choose new work.

- [DART and SparseVLM image implementation](#december-11--dart-and-sparsevlm-image-implementation)
- [Video gate failures and corrections](#december-10--video-gate-failures-and-corrections)
- [Static packet and pilot](#december-10--static-packet-and-pilot)
- [Dynamic FastV and smoke review](#december-10--dynamic-fastv-and-smoke-review)
- [W8 validation and migration](#december-8--w8-validation-and-migration)
- [Original method contract](#changes-and-method-contract)
- [Original local checks](#local-environment-and-checks)
- [Monitoring examples](#logging-and-health-checks-without-agent-server-access)
- [Numerical diagnosis](#full-model-sdpa-parity-failure--8-december-1335-sgt)
- [FP32 oracle](#approved-fp32-oracle-v2-implementation)
- [Synthetic FP16 failures](#v2-synthetic-kernel-failure-review--8-december-1724-sgt)

## December 11 · DART and SparseVLM image implementation

**Latest status — 11 December 2026:** the user reports step 3 implemented and
the FastV evaluation in progress, awaiting results review. They explicitly
authorize local DART/SparseVLM implementation during that wait. Added separate
`dart`, `sparsevlm_fixed` (ranking-only ablation) and `sparsevlm` (rank-adaptive,
successive pruning and recycling) paths, method-specific source-bound gates,
matrix dispatch and curated numeric evidence export. See the
[current method guide and single CPU plan command](../../evaluation/docs/README_feature_reduction.md)
and [explicit configuration](feature_reduction.json). These are Qwen3-VL
adaptations; nominal r has different budget semantics across methods.

**Local verification:** 95 tests run, **94 passed / one existing pinned
Video-MMMU harness test skipped**, in 35.372 s. BF16/eager/SDPA random-model
checks cover native no-op and frozen-plan cached replay, repeated events,
recycling/DeepStack/M-RoPE alignment, actual budget accounting, reference
selector outputs, precision guards, supplemental gate binding and audit export.
All ten existing W8 gate-critical sources match HEAD. Matrix runner and audit
collector have new hashes, so do not rewrite old protocols or synchronize
into a dependent active server job. Existing CPU checks do not establish
pretrained CUDA correctness, quality or speedup. GPU validation of the new
methods remains pending; no extra GPU work, commits or synchronization occurred.
[Source-hashed local validation receipt](local_feature_reduction_cpu_validation_20261211.json).

## December 10 · Video gate failures and corrections

**Current correction — 10 December shape-matched independent reference v2:**
the returned `_003` report shows zero error for all six prepared feature tensors
and a passed native/r100 check. All 16 full-prefix replay comparisons fail, and
their global top-k reference differs. The old reference changes numerical
execution: its 1,167-token prefill versus runtime chunks 512/512/143, growing
full-prefix replay versus one-token decode, and uncached transposed K/V versus
contiguous cached K/V. These affect SDPA/GQA dispatch and BF16 rounding. See the
[preserved failed metrics](server_video_reference_failure_20261210_141157.json).

The new explicit `qwen3vl_video_shape_matched_prefix_reconstruction_v2` contract
requires independent prefix reconstruction with the same query shapes, K/V
layout, original positions and DeepStack alignment. It bypasses the production
decoder/layer forward, DynamicCache, adapter mask helper and selector; each
query reconstructs its full K/V prefix directly from independent projections.
Exact global selected IDs, all eight greedy outputs and `.03/.03` replay logits
remain blocking. Reader/export verify version, reference query-shape receipts,
selected-position bitsets and complete feature evidence. Old full-prefix scores
and `.03/.03` errors remain visible under `cross_shape_diagnostics` with
`blocking: false`; this is an explicit change of oracle design, **not a pass of
the old contract or an increase in tolerance**. All old failed reports stay failed.

**204 available CPU tests pass in 39.010 s**; two real pinned-harness tests remain
unavailable locally. Tests include both retentions at seven chunk boundaries,
the returned 1,080-visual/87-text geometry, actual SDPA shapes/strides/masks/GQA,
eight-step bitwise CPU replay, matched final normalization rows, independent FP32 full-prefix graph checks,
disabled production cache/layer forwards and deliberate evidence/replay failures.
[Source-hashed v2 validation receipt](local_postquant_reference_v2_cpu_validation_20261210.json).
CUDA agreement of this new reference still requires the user-run gate; the
precise GPU error contribution of each old execution difference is not isolated.

After reviewed synchronization, from **GRACE root**:

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_postquant_static.sh run --budget-hours 72
```

The updated spec selects **`outputs/postquant_static_004`**. Preserve `_001`,
`_002` and `_003`, their protocols, failed attempts and bundles. This command
runs one corrected video gate before any benchmark cells; correctness and the
existing consistent medium-video speedup rule must pass. No repeated image pilot
or parent W8 gate is needed: all ten parent-critical sources are unchanged.
Precision, deployed W8 arithmetic, runtime baseline, sampling and scoring stay
unchanged. No local agent GPU/server execution, commit or synchronization occurred.

**Historical hold — 10 December independent-reference failure:** the user-run log
at 14:12:47 UTC (22:12:47 SGT) reaches fixture 0's independent checks after
passing its full-retention comparison. The exception groups native/streamed
features, exact global selection and eight-step baseline/pruned replays. Their
saved numerical fields have been requested from the existing `_003` report;
the traceback alone cannot identify the failing component. **Do not rerun the
GPU packet yet or relax its checks.** The commands and retry advice below
describe the previous correction and are on hold pending this diagnosis.

The broader local review now exercises the actual independent-check function
with a real tiny BF16 video encoder and all three generation paths at 16, 513
and 1,025 prompt tokens. It also checks missing DeepStack evidence and injected
single-step replay failures. The checker uses the model's device instead of
hardcoding CUDA, verifies complete six-tensor feature coverage, and records
failed component indices, selection overlap and failing decode steps. Worker
errors now name those branches; readers/export reject incomplete feature proof.
These are local validation/reporting corrections, **not a demonstrated fix of
the current server numerical discrepancy**. Precision/tolerances and historical
reports remain unchanged. Source identity has changed, so the frozen `_003`
protocol must remain intact; a fresh output will be selected only after the
actual numerical cause is reviewed.

**Review validation:** 202 available CPU tests pass in 51.509 s; two tests
requiring the real pinned harness checkout are unavailable locally. See the
[source-hashed review receipt](local_postquant_independent_review_cpu_validation_20261210.json).
No pretrained/CUDA parity or remedy for the current server failure is claimed.

**Previous correction — 10 December video full-retention logits:** `_002` attempt
`attempt_20261210T132859_536017Z` fails on fixture 0. The supplied saved metrics
show all eight greedy tokens match, but **16.45–59.79% of logits fail** the
unchanged `.01/.01` comparison. Maximum absolute error is .125–.375. This is
numerical drift before any pruning effect, not a package or migration error.
[Preserved numerical excerpt](server_video_noop_failure_20261210_132859.json).

Local tracing identifies a concrete dispatch difference: native SDPA uses
implicit causality/GQA on the initial chunk and boolean masks on cached
multi-token chunks. The adapter used additive BF16 masks, changing SDPA/GQA
arithmetic. It now uses the pinned native SDPA mask helper with each layer's
physical cache offset. Independent full-prefix/scoring references also use
native unpadded SDPA dispatch. Eager causal masking, precision, token selection
and tolerances remain unchanged. **55 focused CPU tests pass**, including
regressions that first failed on the old dispatch across 511/512/513 and
1023/1024/1025-token boundaries. Additional random-model CPU BF16 traces have
bitwise-equal native/r100 logits after correction; this does not establish
pretrained A100 equivalence or isolate every contributor to the server drift.
[Source-hashed correction receipt](local_postquant_sdpa_dispatch_fix_cpu_validation_20261210.json).

That correction selected **`outputs/postquant_static_003`**; the v2 correction
above supersedes its retry advice. Preserve failed `_001` and
`_002` with their protocols, reports and diagnostic bundles. No repeated parent
W8 gate or image pilot is needed: its ten critical source files are unchanged.
The separate corrected video gate must pass afresh before any benchmark cells
dispatch. Matching eight tokens alone is insufficient. GPU correctness,
performance and quality remain pending; no server execution occurred locally.

**Previous correction — 10 December device/runtime comparison:** the supplied
child log identifies the initialization failure as the parent-environment check,
before any fixture generation. The live helper returns capability `(8, 0)`;
JSON stores it as `[8, 0]`. Direct equality rejects equivalent capabilities.
The worker, completion reader and exporter now share a comparison that normalizes
only this tuple/list representation, retains exact checks for all six fields,
and records expected/actual values and per-field matches. Genuine differences
still fail. **53 focused CPU tests pass**, including worker initialization and
reader/export rejection of actual capability drift.
[Correction receipt](local_postquant_environment_fix_cpu_validation_20261210.json).

That correction targeted **`outputs/postquant_static_002`** through its updated
spec; the newer dispatch correction above supersedes this target. Preserve
`_001`, its frozen protocol, failed attempt
and diagnostic bundle. Do not edit or relabel the failed gate. The original
ten W8 gate-critical sources remain unchanged; a repeated parent W8 gate is
unnecessary for this representation fix. See the
[read-only saved-environment check and retry guide](../../evaluation/docs/README_postquant_static.md#check-the-existing-environment-records-without-inference)
to test for additional real differences without allocating a model. Actual
GPU video correctness/performance remain pending the fresh video gate.

**Historical user-run status — 10 December video gate worker failed:** CPU
preparation now completes and freezes the protocol. The planned populations are
53,990 paired image requests and 2,610 paired video requests. The gate attempt
`attempt_20261210T102848_909244Z` exits unsuccessfully and the controller exports
`reports/run_audits/postquant_static_001_20261210T102927_810552Z`.
The supplied outer traceback does not contain the child exception. Read it
without rerunning inference, from GRACE root:

```bash
tail -n 120 experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_static_001/video_gate/attempt_20261210T102848_909244Z/run.log
```

Preserve this attempt, frozen protocol and diagnostic bundle. Do not delete or
edit them, bypass the gate, or retry the same failed attempt before diagnosis.
The earlier same-command retry advice below applied to failures before protocol
freezing. CUDA execution, arithmetic and the exact failure stage remain unknown
until the worker log/report is reviewed. No benchmark cells were dispatched by
this invocation. The tokenizer length warning precedes successful CPU preparation;
it is not sufficient evidence of the worker's failure cause.

**Latest correction — 10 December missing video policy:** the next user run
passed all five harness preflights, then stopped before protocol freezing with
`KeyError: 'video_fps'`. The inherited image-pilot policy does not define video
sampling. The current spec now explicitly declares 2 fps, and the policy builder
validates required settings before any harness/fixture probe. An integrated CPU
test exercises actual preparation, all six fixture geometries, frozen jobs and
the worker input adapter using simulated assets. **62 focused CPU tests pass.** See the
[policy correction receipt](local_postquant_video_policy_fix_cpu_validation_20261210.json).
After reviewed synchronization, use the same run command below and preserve the
output directory. No GPU work began in this attempt; the printed ~10% synthetic
Video-MMMU preflight scores are not model accuracy results.

**Previous correction — 10 December preflight failure:** fixed the synthetic
Video-MMMU probe's empty answers, which the pinned scorer treats as `API Error`
and excludes. Preflight now uses fixed nonempty `A` responses; real invalid
scores still fail. **30 focused CPU checks pass**, including actual pinned
parser/aggregate functions through a simulated harness interface.
[Correction receipt](local_postquant_preflight_fix_cpu_validation_20261210.json).
The supplied traceback is before protocol freezing and GPU dispatch. After
reviewed synchronization, retry the same command below; preserve the output
directory and original W8 gate. No package/kernel change or repeated smoke is
needed for this exception.

## December 10 · Static packet and pilot

**Current packet — static image/video implementation, 10 December:** use the
[full packet guide](../../evaluation/docs/README_postquant_static.md). The user
selected static FastV first and the predetermined larger video subsets. The
current combined command, from GRACE root, is:

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_postquant_static.sh run --budget-hours 72
```

The supplied user-run commands select a **72-hour ceiling**; it is not a W8
runtime forecast. Historical paired W4 video model time alone is
52.03 h. The launcher requires an explicit budget, checks the original BF16 v3
gate, runs the separate bounded video engineering gate once, and proceeds only
after correctness and consistent medium-video speedup pass. It then pairs
actual deployed W8 controls and static r50 across all seven supported
single-image populations and five frozen video subsets (1,305 questions/arm).
All five revised historical point backtests pass; the original failures and
two unchanged passing manifests are preserved. No repeated image pilot is required.

`plan` and `check` perform no CUDA inference. `gate` alone supports a two-hour
engineering packet when that is the chosen first GPU budget. Every run attempts
one curated evidence export on success, failure or budget stop; completed exact
cells/gates can be reused, failed attempts require review. Source/model/data,
BF16 guards, global chunked selection, M-RoPE/DeepStack, layer caches and weighted
accuracy/runtime receipts are bound explicitly. Local CPU validation is recorded
in [the current receipt](local_postquant_static_cpu_validation_20261210.json).
GPU adapter/numerical/runtime and scientific quality validation remain pending;
no server execution or dependency/kernel/training change was performed locally.

**Historical status below:** commands and results document earlier steps;
the current command above supersedes them for this packet.

**Current status — completed pilot reviewed, 10 December:** the returned
[114-payload audit bundle](../../reports/run_audits/static_pilot_continued_001_pilot_32_20261210T061732_997149Z/README.md)
verifies; 14/14 cells completed with six reused/eight new, and 40/40 source
hashes match. Image subset macro accuracy is 78.125% control versus 75.000%
static r50; median fixed-output speedup is only 1.017x. One ScienceQA cutoff
remains recorded. Only VideoMME and Video-MMMU Adaptation pass the historical
W4 accuracy/model-time subset backtests; no W8 video acceptance is inferred.

Read the [result analysis and proposed video GPU adapter validation design](static_pilot_review_and_video_design_20261210.md)
and [numeric review receipt](static_pilot_review_20261210.json). The design
includes inspected LLMC source/literature lessons, global selection across
chunks, explicit prefill/decode phases, six engineering fixtures and one
proposed bounded GPU packet. **At that review, no new GPU command was ready.**
Video adapter implementation was next; the commands
below are historical pilot/migration packets and should not trigger reruns.

**Historical continuation packet — now completed, 10 December:** all three returned
files have now been reviewed. There is one ScienceQA/FastV cutoff/unresolved
answer, with score changes of 0/−3.125/−9.375 pp on HallusionBench/MMBench/
ScienceQA respectively; all 35 recorded source hashes match. Use the
[current continuation packet](../../evaluation/docs/README_static_fastv_followup.md):

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_static_followup.sh run
```

After reviewed synchronization, this user-operated command verifies and reuses
the six completed cells in a separate output, runs only eight pending image
cells (256 scored requests + 96 profiling generations), records cutoffs without
changing generation/scoring, prepares five video subset/backtests on CPU and
exports one fresh complete audit bundle. The original gate is reused after CPU
identity checks; no repeated GPU gate/smoke or video inference is scheduled.
The original run and all 35 source files/ten gate-critical files remain unchanged.
Quality and video readiness remain explicitly pending human review. Earlier
initial-pilot/stop packets below retain their historical context.

**Followup local validation:** **159 CPU tests pass in 29.905 s** plus six
actual exact-pinned Video-MMMU scalar-helper cases; simulated dispatch proves
six reused/eight new jobs and no automatic retries. [Source-hashed receipt](local_static_followup_cpu_validation_20261210.json).
No gate-critical or original recorded worker/controller source changed, and no
server/GPU execution or benchmark acceptance is claimed.

**Latest user-run update — 10 December, 12:39 SGT:** ScienceQA/FastV exited 0,
then the pilot intentionally stopped for output-cutoff review. The matrix is
incomplete; cutoff count, quality impact and cause await returned diagnostics.
Use the [exact partial-pilot handoff and full/video prerequisites](../../evaluation/docs/README_static_fastv_pilot.md#pilot-stopped-for-cutoff-review).
The completed-run exporter cannot collect this partial matrix. No rerun or
completion/protocol edits are needed to return the existing evidence.

**Current step 3 — 10 December 2026:** the user authorized preparation of the
bounded **static** FastV pilot after step 2, including task performance and
runtime comparisons. Start with the [current pilot packet](../../evaluation/docs/README_static_fastv_pilot.md).
The single current launcher is:

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh plan
```

Default: fixed seeded single-image subsets of all seven image suites, 32 units
per suite with complete MMBench rotation groups, paired packed-W8 r100 controls
and static FastV r50/layer 1. Every scored request must execute the compact W8
kernel; control and pruned layer budgets are checked. Reports include per-suite
task-score deltas, actual-generation and fixed-32-token runtime ratios, token
counts and cutoffs. Proposed manual bounds: one A100, 640 scored requests at most,
168 extra profiling generations, two-hour matrix timeout and stop on the first
failed/cutoff cell. GPU execution and benchmark results remain pending.
The packet explains the matching BF16 v3 gate requirement and exact
`check`/`run`/`export` commands. No gate-critical source, kernel, training,
export or server dependency recipe changed in step 3. A post-step-2 matching
gate may be reused; the original smoke gate is historical. Return after this
step for review before DART/SparseVLM or broader GPU evaluation.

**Step 3 local validation:** **131 CPU tests pass in 26.145 s**, including
seven evaluator mains with frozen non-prefix subsets, complete circular scoring,
population/order and packed/pruning guards, cutoff/failure stopping, paired
accuracy/runtime reporting and existing W8/static/dynamic regressions.
[Source-hashed receipt and local test setup](local_static_pilot_cpu_validation_20261210.json).
The absent pinned scorer files were retrieved at the exact commit into `/tmp`
for tests, alongside temporary local dependencies; production harness guards
remain mandatory. Bash syntax, launcher plan/missing-gate rejection and
whitespace checks pass. No GPU quality/runtime claim follows.

## December 10 · Dynamic FastV and smoke review

**Step 2 checkpoint — 10 December 2026:** the user gave the continue signal for
dynamic FastV. Local implementation now provides separately selectable
`--methods dynamic_fastv`, uncached full-prefix reranking, candidate re-entry,
original M-RoPE/DeepStack preservation and per-decision recomputation telemetry.
The [step 2 guide and current proposed commands](../../evaluation/docs/README_dynamic_fastv.md)
are the entry point for this method; earlier commands below are historical
static/migration packets. Dynamic GPU validation is pending. The new shared
runtime source hashes require a **fresh** matching v3 gate, with
`--check-dynamic-fastv`; old results remain untouched and static-only gates
cannot authorize dynamic execution. BF16 remains the default with
`--allow-fp16` false. The requested step-2 stopping point was met; the user has
now given the step-3 signal recorded above. DART/SparseVLM remain a later step.

**Local validation:** 106 CPU checks pass in 23.151 s, including native 100%
parity, forced candidate re-entry, position/DeepStack preservation, no KV writes,
generation bookkeeping, gate rejection and audit export. See the
[source-hashed validation record](local_dynamic_fastv_cpu_validation_20261210.json).
CPU fixtures do not validate CUDA arithmetic, checkpoint quality or performance.

**Validation-file cleanup — 10 December:** current dynamic FastV and static-pilot
CPU receipts remain alongside this handoff. Ten superseded CPU receipts are now
consolidated in [one historical archive](archive/local_cpu_validation_history.json),
keyed by original filename and preserving all fields and original-file hashes.
Historical receipt links below point there. Server failure/diagnosis reports,
the experiment configuration and current validation receipt are unchanged.

**Latest status — 10 December 2026:** the user reports the paired static FastV
smoke passed. This satisfies the agreed server-start trigger for authorized
local dynamic FastV, DART and SparseVLM development. Dynamic FastV is first:
uncached prefix reranking with all original visual candidates available, with
independent parity/re-entry/position/DeepStack tests and recomputation telemetry.
**Step 1 review completed:** supplied `logs/comparison.json` and
`logs/protocol.json` report both three-question MMStar arms complete, zero
cutoffs and exactly 50% aggregate visual retention; all 32 listed source hashes
match locally. Fixed 32-token profiles are 1.129542/1.161887 seconds
(baseline/FastV), a 0.972162x ratio. See the
[review and audit limits](smoke_review_20261210.md). Raw attempt/gate artifacts
and the server output root remain unavailable; quality equivalence and useful
speedup are not established. Preserve that run and its environment.
**User's sequence (step 3 signal now received):** local dynamic FastV is complete;
prepare the bounded static r50 pilot with fresh W8 controls and return for review,
then implement DART and SparseVLM with separate checks. Further GPU work remains manual
and needs the existing approval/budget review. Earlier repair instructions and
failed attempts below are historical; no smoke rerun is requested by this update.

**Current result-return command — 10 December:** after this collector has been
reviewed and synchronized, manually export the existing finished smoke on the
server, from GRACE root:

```bash
python evaluation/audits/export_run_audit.py \
  experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_bf16_v3_001
```

Use the actual passed output path if different. The collector resolves a single
`smoke_N`/`full` child, finds the exact gate by its recorded hash, creates a fresh
timestamped report name and verifies the bundle. Specify the child if several
matrices exist. Return the entire printed `reports/run_audits/NAME/` through reviewed child
commit and parent synchronization; [exact verification/sync commands and file
inventory](../../evaluation/docs/README_run_audit_handoff.md). This reads saved
artifacts and needs no GPU or smoke rerun. The returned
`reports/run_audits/paired_sdpa_bf16_v3_002_smoke_3_20261210T030214_924645Z/`
bundle now verifies locally (22 transferred payloads). Both arms have positive
packed calls (392/control, 394/FastV per question) and no missing FastV fields.
Its passed historical gate records an A100-SXM4-40GB; absent raw assets/predictions
are not independently verified or rescored. The recorded small slowdown remains.

## December 8 · W8 validation and migration

**8 December 2026, Asia/Singapore.** Local implementation and CPU evidence;
the first user-run server diagnostic failed during packing (see the dtype-fix
follow-up below). The latest user-supplied smoke traceback has passed v3 gate
preflight and then failed export-initialization path validation; see the
[current preflight fix](#export-initialization-preflight-fix--8-december-1805-sgt).

**Current gate, user-approved 8 December:** The active contract is
`w8_fp32_oracle_v3_dtype_scope`, with **BF16 execution by default** and
`--allow-fp16` **false** unless supplied. Use the
[current manual packet](#current-bf16-default-v3-packet--8-december).
Earlier v2/all-logit contracts and attempts below are historical; their failed
statuses are preserved. No retraining, re-export or new dependencies are required.

**Historical repair for repeated missing-package errors:** run the
[automatic package sweep](../../evaluation/docs/README_migration_packages.md)
in the same activated server environment:

```bash
bash evaluation/data_tools/repair_migrated_packages.sh \
  --gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_bf16_v3_001/report.json
```

It automatically repairs missing registrations/packages, preserves registered
versions, and produces a single report of unresolved items. Add `--check` for
a preview. This supersedes the manual one-package-at-a-time commands below.
Keep the existing matching gate and preserve its output directory; the helper
changes no gate-critical source. No server repair was performed by the agent.

## Current BF16-default v3 packet — 8 December

The user approved restricting the current deployment validation to BF16 while
retaining an explicit FP16 permission flag. Both `check_fastv_w8.py` and
`run_token_reduction_matrix.py` accept `--allow-fp16` (`store_true`, default
false). Python loading/conversion/packed-linear APIs have the same false default.

- Without the flag, synthetic execution runs only BF16 (29 cases for the real
  checkpoint's four decoder shapes plus the original small shapes). FP16
  activations, FP16 autocast, FP16 converted exports and unexpected FP16 loader
  parameters are rejected. Dense reference linears also guard their inputs and
  weights; the direct packed-kernel entry cannot bypass the precision guard.
  Recovering codes from historical FP16 data on CPU remains permitted; that is
  data inspection, not FP16 model/kernel execution.
- With the flag, packed FP16 execution is permitted and **both** FP16 and BF16
  synthetic suites must pass (58 cases). The matrix requires a fresh gate with
  the same permission. The flag cannot waive failed FP16 cases. This is a
  permission flag, not a model dtype selector: this checkpoint still loads in
  BF16, and real-model arithmetic/adapter evidence is BF16. It does not certify
  a complete FP16 model conversion or FP16 benchmark quality.
- Reports/compact summaries/runtime audits persist `precision_policy`, including
  the boolean permission, BF16 model dtype and required synthetic dtypes. The
  matrix freezes it in the protocol and forwards it to every W8 worker.
  Missing/mismatched policies and all old contracts are rejected. Arithmetic
  requires actual BF16 model-call evidence. All applicable synthetic checks,
  real-linears/weight reconstruction, native/static parity, generation/cache/
  feature checks remain mandatory with the original tolerances.
- The earlier 17:24 SGT report stays **failed**. Its 29 passing BF16 cases and
  real-model/adapter passes support this scope decision, but cannot be relabeled
  into a v3 pass. A fresh run also covers the new runtime guards and source
  hashes. Skipping FP16 changes random-number consumption, so fresh BF16 random
  cases are not assumed identical to the old run. FP16 support remains unvalidated.

**Readiness:** local code is ready for a fresh user-operated BF16 gate. A passed
matching v3 gate is required before the static FastV paired smoke. Dynamic
FastV, DART and SparseVLM implementation follows shared correctness **and the
user reporting that the static smoke has started**, as already agreed in the
plan. Independent source review and CPU preparation may continue meanwhile.
Dynamic FastV starts with uncached-prefix reranking; a static pruned cache cannot
restore discarded candidates. Pin DART/SparseVLM source/license and validate
reference semantics before their GPU evaluation. These later methods are not
implemented by this precision change. Do not synchronize edits into a checkout
used by an active GPU job.

From the GRACE root, in the existing server environment and on a manually
confirmed available GPU, use a **new** attempt directory. Existing bound:
one A100, 20 minutes; stop on any gate failure, OOM or timeout.

```bash
timeout 20m python evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png --attn sdpa --score-layer 1 \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_bf16_v3_001
```

Omit `--allow-fp16` for this study. Return the fresh `diagnostic_summary.json`
and final `progress.log` lines. Only after it passes, inspect the paired smoke:

```bash
python evaluation/runners/run_token_reduction_matrix.py plan \
  --experiment experiments/qat_w8a16_fastv_576_seed42/experiment.json \
  --models qat_w8 --suites mmstar --methods fastv --retentions 1,.5 \
  --fastv-score-layer 1 --w8-runtime packed --attn sdpa --smoke 3 \
  --w8-gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_bf16_v3_001/report.json \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_bf16_v3_001
```

Then use that exact smoke command with `plan` replaced by `run --gpu 0`, prefixed
by `timeout 30m`. Existing bound: one A100, 30 minutes, three paired development
questions with no pruning and FastV r50. Stop at a correctness, completion,
scoring, OOM or timeout failure. It is a functional smoke, not quality acceptance
or a speedup estimate. The seven-suite W8 controls and bounded representative
video protocol remain separate work. No server execution, commit or push is
performed by the local agent. Earlier v2 manual commands below are superseded
by this packet.

**Local validation:** **73 CPU tests pass in 27.728 s**, covering default denial,
FP16/autocast/direct-entry guards, explicit opt-in, dtype coverage, gate/matrix
scope matching and the existing FastV/cache/scoring regressions. The tiny-model
and synthetic CPU fixtures mock CUDA execution; they are not GPU evidence. See
the [source-hashed validation record](archive/local_cpu_validation_history.json).
The known FP16 synthetic failures remain unexplained and unvalidated; no
threshold or GEMM arithmetic change was made.

## lmms-eval metadata repair after migration — 8 December

The latest user-supplied traceback reaches `environment()` while freezing the
matrix protocol, then raises `PackageNotFoundError: lmms-eval`. No worker or
paired inference result is shown. `source_check()` runs before that point and
has already verified the clean pinned checkout and its actual import path.
Importable source and installed distribution metadata are distinct: this runner
can import the checkout by adding it to `sys.path` while `importlib.metadata`
still cannot find its installation metadata in the active Python environment.
Lost/missing editable registration is consistent with migration; the precise
old environment state is not available from this traceback.

Run manually from the GRACE root, using the **same activated grace environment
and interpreter as the successful W8 gate**. This restores the existing pinned
package, not a new harness version or dependency set:

```bash
CUDA_VISIBLE_DEVICES='' python -c \
  'from evaluation.runners.run_lmms_matrix import source_check; print(source_check())'
python -m pip install --no-index --no-deps --no-build-isolation \
  -e ./third_party/lmms-eval-v0.7.1
```

The source-check command must succeed first and report
`88b23e2bfa16a1edbc16e9e238ed82130b3a4f56`. The editable install recreates the
registration for the current source location. `--no-deps` prevents dependency
installation; `--no-index` and `--no-build-isolation` use the existing environment
and local checkout. The pinned project declares `setuptools` and `wheel` as
build prerequisites. If those are unavailable/incompatible, retain the build
error for targeted repair rather than installing a broad new dependency set.
The historical setup script creates a separate venv and defaults to an old
`/home/air/...` interpreter; rerunning it wholesale is unnecessary for this
specific metadata error.

Then verify **all** package metadata required by this runner and the source
import in a CPU-only process:

```bash
CUDA_VISIBLE_DEVICES='' python - <<'PY'
import json, sys
from importlib.metadata import version
from evaluation.runners.run_lmms_matrix import source_check, environment
print('Python:', sys.executable)
print('Harness commit:', source_check())
assert version('lmms-eval') == '0.7.1'
print(json.dumps(environment(), indent=2))
PY
```

If another package's metadata is missing, retain its name/error; this check
does not establish that all task-specific imports are healthy. Existing runner
source, dependency and offline-scoring guards remain active. This repair was
not performed by the local agent: the harness checkout and migrated environment
are absent locally. No runtime code, gate rules, source pins or dependencies
were changed by this documentation update.

After the check passes, retry the same bounded smoke command with a fresh output
suffix, for example `outputs/paired_sdpa_bf16_v3_003` under this experiment.
Keep the existing matching `gate_sdpa_bf16_v3_001/report.json`; no gate-critical
source or numerical-runtime version changes are proposed. Preserve failed
outputs and do not install a different lmms-eval release to fill the metadata
field. The earlier export-path CPU check and retry packet below remain relevant
if that separate preflight has not yet passed.

References: [Python distribution metadata](https://docs.python.org/3.11/library/importlib.metadata.html),
[pip editable/dependency/build options](https://pip.pypa.io/en/stable/cli/pip_install/),
[pinned harness build configuration](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/88b23e2bfa16a1edbc16e9e238ed82130b3a4f56/pyproject.toml).

## Export initialization preflight fix — 8 December, 18:05 SGT

The user supplied a smoke traceback at 10:05:10 UTC / 18:05:10 SGT. It passed
the W8 gate/model preflight, dataset and image-fingerprint stages, then stopped
at `Wrong training initialization`. GPU reservation was released; no matrix
worker or paired inference result appears in this evidence. The full passed
v3 report has not been supplied, so its individual metrics are not inferred.

The shared export validator compared the saved recipe's absolute `model_path`
with the current resolved BF16 initialization path. The curated training
`w8g128/comparison_recipe.json` records the old account prefix
`/raid/lvchengtao/Minh/Distillation/`; the current server root is
`/raid/bgnminh/Distillation/`. This is strong evidence for migration-path drift,
but the actual server export recipe and current initialization contents still
need the CPU check below. The traceback alone does not establish their hashes.

**Local correction:** a changed initialization path is accepted only when the
recipe's `student_weights_sha256` equals the configured released-BF16 pin **and**
the actual current initialization's `model.safetensors` hashes to the same pin.
Missing/wrong hashes, unavailable initialization weights, unpinned path changes,
wrong bits/group/LoRA status and incomplete/profile/wrong-step exports still
fail. No recipe or model metadata is rewritten; no basename match, symlink or
guard-disabling workaround is used. The matrix saves recorded/current paths,
relocation status and the verified hash in `model_provenance.json` and returns
the same receipt from CPU `check` mode. Reading the pinned initialization for
SHA256 adds CPU/disk I/O, not a model load or GPU computation. This fallback
covers the existing unsharded initialization pin; a differently sharded asset
needs a separately specified identity, not a silent substitution.

After reviewing/transferring the local fix through the established workflow,
run this **CPU-only** check from the GRACE root first:

```bash
python - <<'PY'
import json, sys
sys.path.insert(0, 'qwen-vl-finetune/scripts')
from constrained_experiment import Experiment
experiment = Experiment('experiments/qat_w8a16_fastv_576_seed42/experiment.json')
print(json.dumps(experiment.validate_export('qat_w8'), indent=2))
PY
```

On a relocated initialization, require
`initialization.verified_current_weights_sha256` to equal
`4b522cda73d4ebd792e97a89cbca51091287b65c87e705be53f56c035715bfd3`.
If it fails, retain the detailed error and resolve the actual asset/provenance
discrepancy before inference. `BASE_MODEL_DIR` may locate the **same pinned**
initialization when stored externally; do not point it at the old pathname just
to satisfy a string comparison.

After it passes, retry the earlier paired smoke with a fresh output such as
`outputs/paired_sdpa_bf16_v3_002` under this experiment. Keep the same matching
`gate_sdpa_bf16_v3_001/report.json`: this fix changes the shared CPU export
validator and matrix provenance recording, **none of the eight gate-critical
sources**, model files, precision policy or attention settings. A gate rerun is
not needed for these changes alone; the existing source/model/environment
guards remain authoritative. Matrix source provenance changes, so preserve old
outputs rather than trying to resume them. Existing 30-minute one-A100 smoke
bound remains; no new compute scope or automatic retry is authorized here.

The exact retry command (GRACE root, available GPU 0) is:

```bash
timeout 30m python evaluation/runners/run_token_reduction_matrix.py run \
  --gpu 0 \
  --experiment experiments/qat_w8a16_fastv_576_seed42/experiment.json \
  --models qat_w8 --suites mmstar --methods fastv --retentions 1,.5 \
  --fastv-score-layer 1 --w8-runtime packed --attn sdpa --smoke 3 \
  --w8-gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_bf16_v3_001/report.json \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_bf16_v3_002
```

Choose another new suffix if `_002` already exists. Local validation: **81 CPU
tests pass in 25.285 s**, including eight new relocation/provenance regressions
with file-backed fixtures and the prior 73 regressions. No new model execution
or GPU check was performed. See the
[validation record](archive/local_cpu_validation_history.json).

The failed controller preflight is not evidence that the static smoke's model
worker started. Keep local dynamic FastV/DART/SparseVLM implementation behind
the previously agreed successful shared preflight and reported static start.

**Progress logging follow-up, 8 December:** New launches print readable stages
and question progress with periodic heartbeats; see
[logging and health checks](#logging-and-health-checks-without-agent-server-access).
The original 38-test validation record below is historical. Logging changes are
checked separately; they also change gate source identities, so use a fresh gate
for this version. Do not alter a checkout used by an active GPU job.

**Logging validation:** 49 CPU tests pass (11 progress/health checks plus the
38 earlier regression checks), 12.632 seconds; see
[the follow-up validation record](archive/local_cpu_validation_history.json).
No GPU/server execution was performed. The older CPU record is preserved rather
than changing its historical source hashes.

## Changes and method contract

- `evaluation/protocols/fastv_runtime.py`: independent static FastV adaptation,
  batch one, unpadded, one contiguous image span. Select using the final prompt
  query, average normalized attention across heads, rank only visual positions,
  restore original order, and preserve every nonvisual position. Q/K norm, GQA,
  M-RoPE and softmax over **all** prompt keys precede visual ranking.
- The initial diagnostic explicitly uses zero-based score layer **1** and
  compacts before layer **2**. Budget is `max(1, round(N * retention))`, matching
  the reference's rounding convention with a declared minimum-one safeguard.
  Ties favor lower original IDs. This differs from the older uniform/merge
  controls' per-group ceiling; report actual counts, especially for odd N.
- Early layers cache the complete prompt; later layers cache the fixed subset.
  Single-token decode appends once per layer. Original multimodal positions and
  the original logical generation offset survive compaction. Pending DeepStack
  features use the same selection. No model hooks or global state survive a
  request. The score probe adds Q/K projection work but never updates KV cache.
- `qat_w8_runtime.py` and `int8_gemm.py`: compact signed INT8 weights, input-axis
  group size 128, saved FP32 `exp(log_scale)`, unchanged BF16/FP16 activations,
  FP32 accumulation and tile-local weight reconstruction. Conversion checks
  **every** decoder linear, then replaces modules only after all checks pass.
  Rounded sidecar weights must equal the loaded export, and recovered codes
  must reconstruct them bitwise. Out-of-range/off-grid/missing evidence fails;
  scales are never recalibrated. Original pre-rounding codes were not saved by
  training: verification is against the available rounded-weight evidence.
- The W8 backend follows the existing Triton W4 tile approach, using the already
  recorded Triton dependency. The existing AWQ packer/kernel is four-bit only;
  reusing it as W8 is invalid. This small W8 kernel supports the learned group
  layout without introducing a new backend package. It is a correctness-first
  candidate, not an optimized GEMLite/Marlin performance claim. There is no CPU
  or full-dense-weight fallback. CUDA behavior must pass the manual gate.
- The existing matrix runner accepts `--methods fastv`, explicit
  `--fastv-score-layer`, `--w8-runtime reference|packed` and `--w8-gate`.
  `reference` means BF16-storage W8 numerical values with floating-point linears.
  FastV video, multiple images, padding, batching and training are rejected.
  Existing W4 defaults and training/export files remain unchanged.

Backend review: [GemLite's direct packing API](https://github.com/dropbox/gemlite#usage)
can accept supplied codes/scales and supports W8/groups/BF16, so it is a viable
future optimized backend candidate. Its inspected
[current package requirements](https://github.com/dropbox/gemlite/blob/master/setup.py)
require Triton >=3.6.0, versus this project's 3.1.0. An older compatible version
and its scale-rounding behavior have not been validated; none was installed.
[TorchAO's current Int8WeightOnlyConfig](https://github.com/pytorch/ao/blob/main/torchao/quantization/quant_api.py#L694)
supports group granularity, but its high-level transform builds quantized tensors
from floating weights, rather than importing this sidecar automatically. It
would need a verified trained-scale import path and version compatibility work.
The in-tree candidate keeps the recorded stack unchanged; revisit these library
options if GPU profiling justifies a backend change. This review does not claim
that a library implementation is impossible or slower.

Reference inspected: [FastV static-cache description](https://github.com/pkunlp-icler/FastV/tree/d1659729b5bf1be225e99ee15783deeea80f63b1#support-kv-cache)
and its [selection boundary](https://github.com/pkunlp-icler/FastV/blob/d1659729b5bf1be225e99ee15783deeea80f63b1/src/FastV/llava-hf/transformers/src/transformers/models/llama/modeling_llama.py#L929).
Reference HEAD read on 8 December: `d1659729b5bf1be225e99ee15783deeea80f63b1`.
No FastV source code is vendored; its repository has no visible top-level license
declaration, so do not copy its implementation without resolving permission.
The adapter calls the installed Apache-2.0
[Transformers 5.9.0 Qwen3-VL implementation](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py).
This is method transfer to Qwen3-VL, not numerical reproduction on FastV's model.

## Baseline correction and next methods

The previous reduction study ran **W4**. Run fresh **W8 accuracy/runtime baseline
ablations**, including no pruning and the simple controls needed for each
comparison. Its W4 scores/timings do not satisfy W8 control cells. Reuse the
existing processors, prompts, scorers and populations. Start with a paired
three-question image smoke, then schedule the seven image suites and accepted
representative video subsets in bounded packets. Do not automatically launch a
full video population or broad retention/layer matrix.

The saved W4 per-question outputs remain valid for representative-subset
selection and **within-W4** score/time backtesting. Freeze passing IDs before
fresh W8 comparisons. The requested 5% relative accuracy/time gates remain;
they do not promise W8 timing extrapolation from old W4 wall times. No subset
was selected here because raw per-question evidence is absent locally.

After the user reports static FastV running on the server, local development of
**dynamic FastV, DART and SparseVLM** is already authorized, with independent
self-checks. A launch status/log establishes that trigger; this local agent
cannot monitor the server or work after the chat turn ends.

1. Dynamic FastV: first implement uncached prefix reranking each generated step.
   Keep all original visual candidates available; compare with static at the
   same count/layer and measure recomputation cost. A later cached adaptation
   needs explicit active-key versus stored-KV semantics. Dropped static KV
   entries cannot be recovered by reranking the remaining cache.
2. DART: pin reference/version/license; implement pivot modality/features,
   cosine distance, quotas and reference rounding; test selected IDs on reference
   fixtures. Reuse ordered compaction and request-local decoder state.
3. SparseVLM: pin the intended version/license; first label fixed-budget
   multi-rater ranking as an ablation. Then implement/test rank budgeting,
   successive events and recycling/provenance before claiming the full method.

Local implementation does not require another routine approval. Shared-path
failures must be fixed before method evaluation. GPU execution and synchronization
remain user-operated, and the documented commit/push boundaries still apply.

## Local environment and checks

An isolated `/tmp/grace-fastv-cpu` environment was used; existing environments
were not changed. It inherited packages from an existing local CPU environment,
then installed the versions below into `/tmp`. The directory is temporary.

| Component | Local check | Recorded server target |
| --- | --- | --- |
| Python | 3.12.13 | 3.11.0 in historical run; verify live |
| Torch | 2.5.1+cpu | 2.5.1+cu121 |
| Torchvision | 0.20.1+cpu | 0.20.1 CUDA build |
| Transformers | 5.9.0 | 5.9.0 |
| Triton | 3.1.0 | 3.1.0 |

Matching core versions is useful; CPU and CUDA environments cannot certify
identical kernel numerics. Prefer the existing validated GRACE server environment
if these versions match. Keep LLMC's environment separate. There are **no new
server packages** beyond the recorded GRACE inference/Triton stack. The complete
matrix also uses its existing datasets/scoring/harness dependencies; do not
replace that environment with a minimal smoke-test environment.

For a clean reproducible local environment, run manually outside the repository
(Python 3.11 can match the server if available):

```bash
python3.11 -m venv /tmp/grace-fastv-cpu-clean
source /tmp/grace-fastv-cpu-clean/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cpu
# From reproduction/GRACE:
python -m pip install -r requirements_inference.txt triton==3.1.0
```

If a separate **new** CUDA smoke environment is needed on the server, use
Python 3.11 and the same commands with the `cu121` index instead of `cpu`, then
the inference requirements and Triton. Reuse the existing full evaluator
environment for benchmark workers. FlashAttention is optional and unneeded for
the first SDPA gate. Reusing a known working FlashAttention 2 installation is
preferable to rebuilding it; validate it in a separate gate/output if selected.
Do not install packages into the validated environment just to force a match.

From `reproduction/GRACE`, CPU checks are:

```bash
OMP_NUM_THREADS=1 python -m unittest \
  evaluation.tests.test_fastv evaluation.tests.test_qat_w8_runtime \
  evaluation.tests.test_fastv_matrix evaluation.tests.test_token_reduction -v
python evaluation/tests/check_fastv_w8.py --compile-only
```

Observed checks at implementation time:

- Tiny random Qwen3-VL: native full-retention logits/greedy agreement on eager
  and SDPA; one-query scores versus full eager attention; ordered text/DeepStack
  gathering; cached decode versus four fixed-subset uncached replays at three
  boundaries; repeated requests, text-only inputs, rounding/ties and failures.
- W8 CPU tests cover all signed codes across learned scales and FP16/BF16/FP32
  export storage, exact reconstruction, full module coverage, sidecar/export
  disagreement, invalid scales and refusal of CPU fallback.
- Existing uniform/merge, image/video generation, W4 packing/cache and native
  processor resolution tests pass. The first processor check lacked Torchvision;
  installing matching 0.20.1 **only in `/tmp`** resolved it.
- Offline A100 SM80 PTX compilation passes for FP16 (42,469 bytes) and BF16
  (44,533 bytes). This compiles a kernel; it does not execute CUDA.
- Final combined run: **38 passed** (23 FastV/W8/matrix/existing-reduction checks
  and 15 completion/model-location checks), 10.568 seconds. See the compact
  [CPU validation record](archive/local_cpu_validation_history.json) for commands/source hashes.

No local model weights were downloaded, and no CUDA/server tests were executed.
The tiny model uses random weights, float32 CPU activations, seed 42 and short
synthetic image inputs; this cannot establish BF16 GPU behavior or quality.

## Manual server packet 1: conversion and static correctness

### Saved-scale dtype correction — user-reported failure, 8 December

The supplied log (PID 717672, 05:22:56 UTC / 13:22:56 SGT) reached `packing_w8`
at 0/196 modules and failed `Expected one FP32 learned log_scale per group`.
The log alone does not report the saved tensor's dtype or shape. A local fixture
using the actual `QuantizedLinear` and `materialize_quantized_state_dict`
reproduced this error for both BF16 and FP16 modules: module dtype casts also
cast `log_scale`, and the sidecar preserves that dtype.

`recover_codes` now accepts FP16/BF16/FP32 saved logs and computes
`exp(log_scale.float())`, matching the trainer's `_quantize_weight`. Promotion
preserves the saved values; it does not recover an earlier FP32 master copy or
recalibrate scales. Packed scales remain FP32. Group counts, integer bounds,
sidecar/export equality and bitwise weight reconstruction remain mandatory.
Audit rows include source log dtype/shape; failures identify the module and
metadata, so a true count mismatch remains diagnosable and fails safely.

**Local validation:** 52 CPU tests passed in 13.932 seconds, including actual
exporter fixtures for three saved dtypes, unchanged saved tensors, exact recovery,
invalid-grid rejection and module-context failures. See
[the new validation record](archive/local_cpu_validation_history.json).
Historical validation records remain intact. No dependencies, trainer, kernel,
model export or sidecar were modified. The server assets remain unavailable
locally; a successful real-checkpoint conversion is not yet established.

After synchronizing the reviewed fix through the normal workflow, retain the
failed attempt and rerun the gate with a fresh directory such as
`outputs/gate_sdpa_scale_dtype_fix_001` and the same model, image, SDPA/layer,
tolerances and 20-minute limit below. No retraining or environment reinstall is
needed for this fix. GPU selection and execution remain manual.

Proposed budget: **one idle A100 40GB**, at most **20 wall minutes / 0.34 GPU-h**,
one attempt, eight forced output tokens and three replay steps on one image.
Stop on occupied GPU, missing sidecar/export provenance, reconstruction mismatch,
kernel/logit/generation/cache failure, nonfinite output or OOM. Do not retry with
relaxed tolerances. Record failed reports and return them for diagnosis.

First review/commit/synchronize the exact intended files using the established
workflow when authorized. The agent has not committed or pushed these changes.
Do not pull into a checkout used by an active job. On the server, manually verify
all three source hashes/statuses, activate the existing GRACE environment and
run from `reproduction/GRACE`:

```bash
python -c 'import sys,torch,torchvision,transformers,triton; print(sys.version); print(torch.__version__,torchvision.__version__,transformers.__version__,triton.__version__)'
python -m unittest evaluation.tests.test_fastv evaluation.tests.test_qat_w8_runtime -v
python evaluation/tests/check_fastv_w8.py --compile-only
nvidia-smi

# Replace 0 with a GPU that you own and have confirmed is idle.
# Use a NEW output directory for every changed computation or failed attempt.
timeout 20m python -u evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png \
  --attn sdpa --score-layer 1 \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_fp32_oracle_v2_001
```

The v2 gate retains the original 18 synthetic CUDA kernel cases and adds each
unique real decoder matrix shape in both activation dtypes, at M=1/33/577 plus
zero/cancellation inputs. It checks every converted linear on actual prefill
and decode inputs against independent FP32 arithmetic, native/static no-pruning
logits, bitwise weight conversion, exact eight-token greedy agreement, three
cached-versus-uncached replay steps and repeat-request determinism. Dense/packed
whole-model logit differences remain recorded separately. It saves failed reports on exceptions
and does not alter the export. A timeout/OOM kill can leave `status=running`;
that is incomplete, never passed. Preserve the terminal log too.

Predeclared tolerances: kernel FP16 `rtol=atol=.002`, BF16 `.02`; native versus
static no-pruning logits `.01`; real-linear FP32-reference and cached/replay
logits `.03`. The original dense/packed whole-model `.03` comparison is recorded
with `blocking=false`, under the explicitly approved v2 contract.
Record maximum absolute/RMS errors. Generation comparison is exact; weight
reconstruction is bitwise in stored dtype. These are provisional correctness
tolerances, not acceptance of quality changes. Do not loosen them after seeing
results without a diagnosed, recorded decision.

The passed gate binds source hashes, all export/sidecar/processor hashes,
Torch/Transformers/Triton/CUDA versions, precision settings, attention backend,
scoring layer and the v2 contract. Arithmetic and adapter statuses must both pass.
Changes require a fresh report. Hashing large weights is CPU I/O on the server.
A pass is one-image correctness evidence, not benchmark validation or evidence
of useful acceleration. Longest-image memory and real benchmark behavior still
need inspection in the next bounded packet.

## Manual server packet 2: paired three-question image smoke

Only after a passed gate, inspect this plan, then manually run the same command
with `plan` replaced by `run --gpu 0`. Proposed bound: **one A100**, **30 wall
minutes / 0.5 GPU-h**, one attempt, MMStar's first three development questions,
baseline plus FastV r50, unchanged local scorer and greedy output policy. These
three questions are a functional smoke, not a representative accuracy estimate.
Stop at any failed correctness gate, parser/completion failure, OOM or cap hit.

```bash
python evaluation/runners/run_token_reduction_matrix.py plan \
  --experiment experiments/qat_w8a16_fastv_576_seed42/experiment.json \
  --models qat_w8 --suites mmstar --methods fastv --retentions 1,.5 \
  --fastv-score-layer 1 --w8-runtime packed --attn sdpa --smoke 3 \
  --w8-gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_fp32_oracle_v2_001/report.json \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_attempt_001
```

For execution wrap the command in `timeout 30m`. The runner retains the existing
GPU lock/idle and reservation workflow. A separate `--w8-runtime reference`
attempt is a floating-point W8 diagnostic, not packed deployment. The gate
includes both paths. An interrupted matrix must be inspected before any retry;
do not overwrite attempts or bypass provenance guards.

The runner persists events/status, errors, per-question token IDs and timing,
actual per-layer visual counts/token-layer workload, selection calls/IDs/cost,
per-layer cache lengths and bytes, peak allocated memory and fused W8 calls.
Scored answers remain in the existing result files, linked by telemetry order.
Fixed-output profiles and ordinary answers remain separate measurements.
Kernel counts show that the strict fused path ran; no measured speedup is claimed.

Return the compact gate `report.json`, matrix `comparison.md/json`,
`validated.json`, `runtime.json`, and relevant failed-stage log excerpts. Keep
raw predictions, large logs, weights, sidecars and caches on the server. Review
curated reports for confidentiality/redistribution before syncing. Report source
commits and dirty state, actual device, checkpoint/input identities and command.
Failure means diagnose the smallest failing stage; a correctness pass permits
planning the fresh W8 baseline accuracy/runtime ablations, not an automatic sweep.

## Logging and health checks without agent server access

New gate and matrix workers write **`progress.log`** inside their own attempt
directory under this experiment's `outputs/`. Progress is printed immediately
with UTC timestamps, PID, current stage, completed/total questions and warning/
error counts. Question completion also shows generated/visual token counts,
request wall time and a rough ETA based on completed request times. Initial
warmups/profiles appear separately; ETA excludes model loading and is unreliable
for a small or heterogeneous set. UTC is explicit; Singapore time is UTC+8.

Stages cover imports, model/processor loading, sidecar hashing/loading, W8 packing,
GPU handoff, profiling, generation and result validation. Python warnings and
propagating library warning/error logs are captured; uncaught failures include
the full traceback, even if model loading fails. Matrix `run.log` still captures
all child stdout/stderr, including libraries with their own logging handlers.
The controller prints preflight/launch/exit progress; save it with `tee` below.

Every **30 seconds**, a CPU thread writes a heartbeat to the text log and
`heartbeat.json`. It does not query CUDA, synchronize the GPU, or change selection
or generation. Request log writes occur outside measured model/profile intervals.
`status.json` tracks the most recent stage event; `events.jsonl` retains history.
**A heartbeat means the process is alive, not that computation is advancing or
numerically correct.** During one long generation it can remain at the same
stage. A missing heartbeat after SIGKILL/OOM/timeout is evidence to investigate;
normal Python exceptions save a failed terminal status and traceback.

Logs, events, status, snapshots, raw predictions and caches are Git-ignored under
`outputs/`, `logs/` and `health_snapshots/`. Ignore rules were checked with
`git check-ignore`; no logs are staged or committed. Commit source/docs and only
reviewed curated reports when authorized. Existing tracked historical evidence
is preserved. No monitoring service, remote access or new dependency is needed.

For the manual gate, preserve the full console output too. After approved
synchronization and activating the GRACE environment, from the GRACE root:

```bash
EVAL_EXP_DIR=experiments/qat_w8a16_fastv_576_seed42
EVAL_GATE_DIR="$EVAL_EXP_DIR/outputs/gate_sdpa_attempt_002"
mkdir -p "$EVAL_EXP_DIR/logs"
set -o pipefail
timeout 20m python -u evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png --attn sdpa --score-layer 1 \
  --output "$EVAL_GATE_DIR" 2>&1 | tee "$EVAL_EXP_DIR/logs/gate_sdpa_attempt_002.log"
```

Use an owned idle GPU and **new** attempt names. The original 20-minute bound and
stop criteria still apply. Do not precreate the gate output directory: the gate
requires a new destination. `pipefail` preserves failure through `tee`.

After a passed fresh gate, save controller progress for the approved paired
three-question smoke (the original 30-minute bound still applies):

```bash
EVAL_RUN_DIR="$EVAL_EXP_DIR/outputs/paired_sdpa_attempt_002"
mkdir -p "$EVAL_RUN_DIR"
set -o pipefail
timeout 30m python -u evaluation/runners/run_token_reduction_matrix.py run --gpu 0 \
  --experiment "$EVAL_EXP_DIR/experiment.json" --models qat_w8 --suites mmstar \
  --methods fastv --retentions 1,.5 --fastv-score-layer 1 --w8-runtime packed \
  --attn sdpa --smoke 3 --w8-gate "$EVAL_GATE_DIR/report.json" \
  --output "$EVAL_RUN_DIR" 2>&1 | tee "$EVAL_RUN_DIR/controller.log"
```

In a second server terminal, inspect the **current run**, rather than scanning
all historical attempts together:

```bash
# Set the same directory in this terminal; shell variables are not shared.
EVAL_RUN_DIR=experiments/qat_w8a16_fastv_576_seed42/outputs/paired_sdpa_attempt_002
python evaluation/runners/evaluation_health.py "$EVAL_RUN_DIR"
# Optional periodic display; no inference, mutation or automatic recovery:
watch -n 30 python evaluation/runners/evaluation_health.py "$EVAL_RUN_DIR"
```

The command lists the actual attempt/log directories. Use `tail -F` on the
reported attempt's `progress.log` for concise progress, or `run.log` for complete
matrix-worker output. For the gate, use its `progress.log` or the saved console
log under `logs/`.

The read-only health checker uses Linux PID/start-time evidence (detecting PID
reuse), heartbeat age, time since stage progress, warning/error counts, exit
codes and validation/report presence. Default attention thresholds are **90 s
without a heartbeat** and **300 s without a stage event**; long legitimate stages
can exceed the latter. Warnings are surfaced for review, not treated as automatic
failures. Missing/corrupt evidence returns unknown/investigate. A snapshot copied
to another host cannot certify live process state. Exit codes: 0 means no issue
detected in the observed workers, 1 means investigate, 2 means no worker status
available (for example, controller preflight before any worker starts).
This does not certify queue completion, valid numerics or benchmark accuracy.

To ask the local agent for a thorough evidence-based diagnosis, run manually on
the server and share these small outputs:

```bash
python evaluation/runners/evaluation_health.py "$EVAL_RUN_DIR" --json \
  --save "$EVAL_RUN_DIR/health_001.json"
nvidia-smi
# For the flagged/current attempt, copy its printed path and inspect:
# tail -n 80 /exact/attempt/path/run.log
```

Use a new snapshot filename each time; the tool refuses to overwrite worker
evidence names or an existing snapshot. Share the snapshot, GPU/process activity,
relevant log tail, exact command and source IDs. Keep full logs and raw artifacts
on the server. The agent can compare snapshots, diagnose stages/failures and
prepare local fixes/manual follow-ups. It cannot poll, inspect or control the
server directly, and no absence of visible errors is a guarantee of correctness.
Do not automatically retry or kill a job based solely on a stale-stage finding.

These changes apply to **newly launched processes**. Already-running workers
retain their original code and logging. For those, use their existing telemetry,
`ps`, logs and `nvidia-smi`, then share the evidence; do not pull or edit the
dependent checkout to retrofit logging mid-run. No new server run was performed
to validate this instrumentation; local checks are recorded separately.

## Source identity and evidence limits

At session start: Distillation `196114de1942a98cd0e0bb905e0fff1862c7ed8f`,
GRACE `055768665a3efa525acbf85f28053a2e555b3896`,
LLMC `b765ab119b8001699ab9cb78c6914ea139488833`; parent Gitlinks matched.
The parent plan was already modified and this experiment README was untracked.
These implementation changes are uncommitted local work. LLMC and Gitlinks were
not changed. No weights, datasets, GPU jobs, benchmark scores or latency gains
were produced by this session.

## Full-model SDPA parity failure — 8 December, 13:35 SGT

The user supplied a failed report from clean GRACE `8fcadd4` on one
A100-SXM4-40GB, Torch 2.5.1+cu121, Transformers 5.9.0 and Triton 3.1.0. See the
[curated record](server_sdpa_failure_20261208_053553.json); the agent did not
access the server. The first dtype problem is past the failing stage in this
attempt: conversion returned after validating all 196 modules.

The **18 synthetic kernel checks and 14 first/last-layer linear probes passed**.
Reference no-pruning logits also pass (RMS .000338, max absolute .0625). However,
the packed full-model no-pruning comparison fails on **25,660/151,936 logits**,
max absolute difference **.34375**, at the original `.03/.03` tolerances.
FastV selection is inactive at this stage. Packed generation agreement was not
checked because the old gate stopped first; it cannot be inferred from the log.

The completed W4 experiment does not contradict this failure. Its
[CUDA gate](../../evaluation/tests/check_int4_kernel.py) compares a small FP16
packed GEMM with a dequantized FP16 reference and verifies integer codes.
The [historical report](../qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_report_20261116.md)
explicitly limits that result to tested arithmetic, not identical model answers.
Its FP16 tiles/scales and test contract differ from the W8 BF16 full-model check.

Small linear errors can accumulate, but **this is a hypothesis, not a confirmed
diagnosis**. PyTorch documents both shape-dependent floating-point differences
and BF16 reduced-precision GEMM reductions in its
[2.5.1 numerical-accuracy notes](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst).
The existing report does not distinguish those effects from a kernel issue on
real activations, device-roundtrip feature changes or a packed adapter issue.

The local change fixes an evaluation-code defect: `compare()` previously raised
before saving failed-comparison metrics, and a later dictionary-comprehension
failure could also lose earlier linear results. Metrics are now recorded first.
The new failure diagnosis collects:

- Full-model RMS/normalized RMS, mismatch fraction, top-token logits/margins,
  and eight greedy tokens even when the numerical gate fails. Equal tokens
  alone never waive a failed gate.
- Native versus static decoder logits on **identical prepared image features**,
  with the same one-query head shape. Three positions per decoder layer are
  sampled transiently to show where differences emerge.
- All 196 packed linears versus native `F.linear` using the **same actual
  activations** and original saved sidecar weights, plus bitwise CUDA weight
  reconstruction. This is one extra unpruned forward after failure, not a new
  benchmark or a replacement inference backend.
- Default versus full-accumulation native controls. The diagnostic temporarily
  disables BF16/FP16 reduced-precision GEMM reductions, then restores the flags,
  including on exceptions. It does **not** change the accepted baseline.
- Feature/DeepStack changes after CPU/GPU roundtrip and re-encoding, precision
  settings and a compact next-action recommendation.

No kernel, training/export asset, scale, acceptance tolerance or default runtime
precision was changed. Diagnostic dense weights are transient, one module at a
time; the sidecar stays in CPU RAM for the failed-gate diagnosis. These extra
operations are excluded from deployment timing. The original failed comparison
is raised after the diagnostics and the attempt remains **failed**. A secondary
diagnostic error is saved without concealing the original gate failure. A
timeout remains incomplete. Do not run the accuracy/runtime matrix yet.

**Local validation:** 59 CPU tests pass in 13.822 seconds, including seven new
diagnostic regressions. They cover failed-metric persistence, same-feature
native/static parity, scoped hooks, precision-flag restoration, same-input shadow
comparisons and a complete synthetic failed-diagnosis path that remains failed.
This does not validate the real checkpoint or CUDA execution. The unchanged W8
kernel was not recompiled or executed locally in this follow-up.

After adding the compact failure summary, the final regression run passes the
same **59 tests in 13.101 seconds**; the earlier 13.822-second check is preserved.
See the [final CPU record](archive/local_cpu_validation_history.json)
for checked-source hashes and the exact command.

After reviewing/synchronizing the exact fix through the normal authorized
workflow, manually retry the same one-image diagnostic within the existing
**one idle A100 / 20-minute / one-attempt** bound. From `reproduction/GRACE`:

```bash
# Pick an owned idle GPU. Keep all earlier attempt directories unchanged.
timeout 20m python -u evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png --attn sdpa --score-layer 1 \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_attempt_003
```

Use another new name if `attempt_003` exists. Return the new compact
`diagnostic_summary.json` plus the final progress-log lines. It retains the
full-model/native/static/precision comparisons, decoder samples and five worst
shadow linears. Full details for all 196 linears stay in `report.json` on the
server. No repeated full-suite evaluation is needed for this diagnosis.

Interpretation: nonexact CUDA weights points to reconstruction; failed
same-input shadow linears points to arithmetic/local kernels; native/static
packed disagreement points to the adapter; small local errors with progressively
diverging decoder samples supports accumulated numerical differences. Agreement
only with the full-accumulation control identifies a precision-contract
dependency; adopting that as a new reference would require an explicit recorded
baseline decision and matched measurements. None of these branches permits
silently relaxing the original threshold.

## Diagnostic review — 8 December, 16:18 SGT

The user supplied `logs/diagnostic_summary.json` and `logs/progress.log` from
GRACE `e59a12737e65bc82fe3206d3232b4d614571710b`, PID 852927. All seven source
hashes match the local files. The attempt failed at 08:18:43 UTC / 16:18:43 SGT
on A100, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0. The
[curated diagnosis](server_sdpa_diagnosis_20261208_081843.json) preserves selected
metrics, source identities and SHA-256 hashes of both user-supplied artifacts.
Raw files remain untouched and ignored. Model/data hashes and dirty state are
absent from this compact summary; identities from the previous attempt are not
silently attributed to this one.

| Comparison | Max absolute error | RMS | Original threshold |
| --- | ---: | ---: | --- |
| Packed vs dense default logits | .34375 | .067270 | Fail: 25,660 / 151,936 |
| Dense default vs dense full-accumulation logits | .3984375 | .076689 | Fail: 31,535 / 151,936 |
| Packed vs dense full-accumulation logits | .328125 | .071093 | Fail: 27,427 / 151,936 |
| Packed static vs packed native, identical features | 0 | 0 | Bitwise exact |
| Packed re-encoded vs original prepared features, logits | 0 | 0 | Bitwise exact |

All **196 CUDA weight reconstructions are bitwise exact**. Embeddings, positions,
visual masks and all three DeepStack tensors also match exactly after device
roundtrip/re-encoding. The eight forced greedy tokens match exactly:
`[785, 2168, 18404, 264, 1555, 4771, 504, 279]`. The initial top-five token IDs
match and both top-one margins are 4.625. This is evidence for one diagnostic
image/prompt, not benchmark accuracy equivalence.

Nine same-input linears fail against default dense arithmetic: `mlp.down_proj`
in layers 19–27. All five real-activation probes retained in the compact summary
pass against dense arithmetic with reduced-precision reductions disabled. For
layer 27, packed/default RMS is **.0362007**, packed/full-accumulation RMS is
**.0017613**, and default/full-accumulation RMS is **.0362166**. Layer 2 has
packed/default max absolute error 64 and RMS .138046, versus
packed/full-accumulation max .00390625 and RMS .00006068. Its large absolute
difference passes the relative tolerance because the corresponding outputs are
large. Only five full-accumulation records are available locally: do not infer
that all 196 pass from this summary.

**Interpretation:** the evidence identifies default dense BF16 GEMM reduction
as a large local numerical contributor. The packed kernel accumulates in FP32;
the dense reference permits BF16 reduced-precision reductions. This is documented
in the [pinned PyTorch 2.5.1 accuracy notes](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst).
The same-backend adapter and reconstruction checks give no indication that FastV
or recovered codes caused this failure. However, residual full-model differences
persist against full accumulation. Different accumulation order and BF16 rounding
through the decoder are a plausible remaining explanation, not proof that every
kernel case is correct. This is not evidence that SDPA itself failed.

**Do not repeat the unchanged GPU gate.** The failed status is correct under its
current definition; the definition confounds implementation correctness with
cross-backend numerical drift. Neither a larger arbitrary all-logit tolerance,
eight matching tokens, nor disabling reduced-precision reductions alone is a
demonstrated fix. Pruned cached replay and request-state checks are after the
failing assertion and remain unexecuted in this attempt.

### Proposed correction — reviewable protocol, not active code

**Historical proposal:** the user subsequently approved implementation in chat;
the [v2 implementation below](#approved-fp32-oracle-v2-implementation) supersedes
this proposal's pending status. At the time of this review, no kernel,
precision default, tolerance, runtime guard or passed marker changes in this
review. The proposed implementation is:

1. Keep exact export/sidecar coverage, signed-code recovery and CPU/CUDA weight
   reconstruction mandatory. Compare all 196 packed linears on identical actual
   activations with an independent FP32 `F.linear` reference using the stored
   16-bit weights promoted to FP32, TF32 disabled, and output rounded back to the
   activation dtype. Retain the existing real-linear `.03/.03` tolerance; persist
   every failure. Extend synthetic coverage to actual decoder dimensions and
   include decode, prefill, cancellation and tail cases. This tests arithmetic
   against a specified computation rather than the default dense reduction mode.
2. Keep strict same-backend native/static no-pruning logits (`.01/.01`), exact
   eight-token greedy agreement, the three-step cached/uncached fixed-subset
   replay, finite-output checks and repeated-request state checks. Run structural
   diagnostics even when the legacy dense/packed comparison fails, while keeping
   the old report failed. Do not make a legacy failed report valid for the matrix.
3. Record dense-default, dense-full-accumulation and packed whole-model drift
   separately. Preserve their original `.03/.03` results as metrics; they would
   cease to be the arithmetic gate under the proposed contract. Add an explicit
   contract/version and separate arithmetic, adapter and quality statuses so an
   arithmetic pass cannot claim benchmark parity or deployment validation.
4. Before accepting quality or speed claims, review paired dense-export and
   packed no-pruning quality evidence on the agreed populations. Reducer effects
   use fresh matched packed W8 controls; historical W4 results remain ineligible.
   GPU packets and any extension beyond the existing bounded smoke require
   separate user-operated execution and the normal compute approval.

If exact dense-export behavior remains a hard scientific requirement, retain
the current failed gate and use the dense export for method diagnostics only;
do not describe those as packed deployment results. Emulating unspecified cuBLAS
reduction rounding inside Triton would not be a portable correctness contract.

The existing full server `report.json` already contains the missing 191
full-accumulation comparisons. They can be extracted without inference or GPU
allocation, replacing the placeholder with the actual existing attempt path:

```bash
python - /exact/existing/attempt/report.json <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
linears = r['parity_diagnostics']['linears']
print(json.dumps({
    'source_commit': r.get('source_commit'),
    'model_identity': r.get('model_identity'),
    'image_sha256': r.get('image_sha256'),
    'checked_linears': len(linears),
    'failed_full_accumulation': {
        name: value['packed_vs_full_accumulation']
        for name, value in linears.items()
        if not value['packed_vs_full_accumulation']['passed']
    },
}, indent=2))
PY
```

**Local validation of this review:** JSON parses with finite metrics; all seven
reported source hashes match; all 196 CUDA weight checks are represented and
none fail; the five retained full-accumulation probes pass; exact-path and greedy
claims were checked against the supplied summary. Only documentation and a
curated evidence record changed. No CPU inference suite or GPU work was rerun,
and the earlier 59-test CPU result remains the latest implementation validation.

## Approved FP32-oracle v2 implementation

The user approved the proposed numerical contract revision. This requires
**no retraining or re-export**: the checkpoint, quantized numerical values,
recovered codes, learned scales, activation precision and Triton kernel are
unchanged. No package changes are required. Fresh validation and matched W8
measurements are needed because validation evidence cannot be transferred from
the old contract or from historical W4 evaluations.

The active `check_fastv_w8.py` report declares `contract=w8_fp32_oracle_v2`:

- `checks.arithmetic` requires complete converted-module coverage (196 for this
  checkpoint), bitwise CUDA weight reconstruction, all synthetic kernel cases,
  and independent FP32 references on **every invocation** during a native
  packed prefill and eight-token cached generation. Both prefill and decode
  must be present for every module. Dense reference weights are loaded one
  module at a time and never replace packed outputs. FP32 references disable
  TF32 and autocast locally, cast stored weights to FP32, compute `F.linear`,
  and round the output to the activation dtype. All precision settings and
  hooks are restored, including on exceptions. Every call's result is retained.
- `checks.adapter` requires reference and packed native/static no-pruning
  logits at `.01/.01`, exact eight greedy tokens for both paths and the dense
  reference, three pruned cached/uncached fixed-subset comparisons at `.03/.03`,
  finite logits and repeat-request determinism. It also verifies exact feature
  roundtrip and parity through re-encoded deployment features. A failed legacy
  dense/packed logit comparison no longer prevents these checks from executing.
- Whole-model dense-default/full-accumulation/packed comparisons retain their
  original `.03/.03` statistics. They are **nonblocking drift measurements**,
  explicitly distinct from the unchanged local arithmetic tolerances.
- `status=passed` means both arithmetic and adapter checks passed under v2.
  `quality_status=not_evaluated` and `deployment_validated=false` remain explicit.
  The matrix requires this contract, both passing check statuses, matching
  source/model/software/backend/layer/precision identities, and records the
  quality limitation in its policy and comparison output. Older reports,
  including all earlier failed attempts, are ineligible and remain untouched.

Dense-oracle work and its peak memory are diagnostic costs, excluded from
deployment timing claims. The uninstrumented adapter timings are also only one
diagnostic image, not a benchmark. Paired dense-export versus packed no-pruning
quality evidence remains necessary before accepting equivalence or deployment
claims. The existing bounded three-question matrix is a functional smoke only;
full quality/accuracy/runtime packets retain the current compute boundaries.

**CPU validation:** all **66 tests pass in 19.866 s**, including seven new
contract/precision/gate-integration regressions. The complete CPU fixture uses
a tiny randomly initialized Qwen3-VL, quantizes its decoder weights and mocks
CUDA placement/packed execution explicitly. It verifies that injected legacy
logit drift permits all structural checks, while an arithmetic failure still
runs cache/repeat checks and leaves final status failed. This is not execution
of the real CUDA kernel. See the [source-hashed validation record](archive/local_cpu_validation_history.json).
The previous 59-test and failed server records are preserved.

After the normal reviewed synchronization, use the existing one-owned-idle-A100,
20-minute, one-attempt bound for the revised gate. From the GRACE root:

```bash
timeout 20m python -u evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png --attn sdpa --score-layer 1 \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/gate_sdpa_fp32_oracle_v2_001
```

Choose another new name if it exists. Return `diagnostic_summary.json` and the
final progress lines whether the attempt passes or fails. This compact summary
includes **all failed FP32 module names**, both check statuses, separate drift
metrics and the five worst invocation details; all invocation records remain in
the server's `report.json`. A timeout/OOM is incomplete/failed, never accepted.
Only a passed matching v2 report can unlock the already bounded matrix smoke.
No GPU command, commit or push was executed by the local agent.

## V2 synthetic-kernel failure review — 8 December, 17:24 SGT

The user supplied updated summary/logs from GRACE
`7bbf1c05ef42fb025acfc7f0d0d0069f40421668`, PID 893274, failure at
09:24:24 UTC / 17:24:24 SGT. All eight source hashes match that commit. The
[curated record](server_v2_synthetic_failure_20261208_092424.json) retains model,
image, source and supplied-artifact identities. No agent server access occurred.

This failure is **only synthetic kernel acceptance**:

- All **196 modules / 1,764 actual prefill/decode linear invocations** pass the
  FP32-reference and exact reconstructed-weight checks.
- `checks.adapter.status=passed`: packed native/static logits match bitwise;
  all eight greedy tokens agree with the dense reference; all three pruned
  cached/uncached replay comparisons match bitwise; repeat requests and feature
  roundtrip pass. Static FastV actually retained 45 of 90 visual tokens after
  layer 1 (layers 0/1 retain 90). This is functional evidence for one image,
  not a passed deployment or quality evaluation.
- The sole arithmetic failure message is `Synthetic kernel checks missing or
  failed`. The supplied compact summary has **no synthetic case records**. It
  cannot identify the failing dtype, dimensions, pattern, error or count. The
  exact root cause therefore remains unclassified; do not assume cancellation,
  FP16-only failure or a kernel defect without those entries.

The final assertion aggregates mandatory checks; it is not the numerical
operation that failed. It prevents a synthetically incorrect or unexplained
packed backend being accepted just because one real image passes. A real kernel
error could change answers or visual-token rankings on other inputs and confound
the pruning comparison. Conversely, a demonstrably unsuitable stress-test
reference/tolerance should be corrected with evidence, rather than forcing a
model change. Existing successful checks remain evidence in either case.

**Disposition:** classify this failure before packed benchmark evaluation or
claims. Independent local method development, CPU tests and saved-output subset
analysis can continue; no blanket halt of preparation is needed. If the issue
is confined to an unused precision mode, a separately documented validation
scope may be possible after inspecting the cases. Do not disable the global
assertion, edit a failed report into a pass or silently change tolerances.
No retraining is indicated by this evidence.

**Reporting correction:** `gate_summary()` now retains every failed synthetic
case, including dtype, shape, pattern, tolerances and observed errors, plus total
and passing counts. Missing case evidence is explicitly distinguished from zero
cases. Failed reports also now say `accepted_for=none; correctness gate failed`,
instead of the misleading unconditional bounded-measurement description. This
does not change any acceptance rule, threshold or kernel. **25 targeted CPU tests
pass in 15.269 s**, including a new regression with seven synthetic failures
that must all survive compaction. The earlier 66-test full-suite record remains
historical. See the [reporting-fix validation record](archive/local_cpu_validation_history.json).

No new GPU run is required to get the missing evidence. On the machine holding
the existing full failed report, this reads JSON only and does not import Torch:

```bash
python - /exact/existing/failed/attempt/report.json <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
cases = r['kernel_checks']
print(json.dumps({
    'source_commit': r.get('source_commit'),
    'total_cases': len(cases),
    'failed_cases': [dict(case_index=i, **case) for i, case in enumerate(cases)
                     if case.get('passed') is not True],
}, indent=2))
PY
```

Return those entries before deciding on a kernel/test fix or another GPU
attempt. The current user-supplied failed report and raw logs remain unchanged.

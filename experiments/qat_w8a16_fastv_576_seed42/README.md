# Approach A1: post-quantization visual token reduction on LoRA-QAT W8A16

See the separate [video inference optimization experiment](../video_inference_optimization/README.md) for the lookahead pilot and combined GPU validation.

**13 December 2026 · [Joint image and video run guide](joint_run_20261213.md).**
The [returned image smoke](image_smoke_review_20261213.md) passed. Dynamic FastV,
DART and both SparseVLM variants now have video adapters and a shared resumable
queue. The new packed video gate and full measurements await manual execution.
Reuse [Static 004](static_004_review_20261213.md) controls on matching populations.

[Current implementation and Dec 13 diary](IMPLEMENTATION.md) ·
[Future investigation](#future-investigation-of-input-length-adaptive-pruning) ·
[Historical fixes](IMPLEMENTATION_HISTORY.md)

<details>
<summary>Historical status and commands from 8–10 December 2026</summary>

**Historical implementation packet — 10 December:** start at
[IMPLEMENTATION.md](IMPLEMENTATION.md) and the
[static image/video run guide](../../evaluation/docs/README_postquant_static.md).
Static FastV is prepared with deployed W8 controls, all supported single-image
rows and the user-approved larger video subsets. A separate bounded video gate,
explicit wall budget and one curated return bundle precede result review.
Local CPU success does not establish GPU correctness or quality/runtime benefit.
The dated entries below preserve historical status and commands.

**Current review, 10 December:** the static image pilot is complete and its
returned bundle verifies. Start with the [image/video result analysis and
LLMC-informed video adapter validation proposal](static_pilot_review_and_video_design_20261210.md).
Accuracy/speed benefits are not established; two of five original historical
video backtests pass. The review preceded the implementation above. The
[continuation packet](../../evaluation/docs/README_static_fastv_followup.md)
and dated commands below are retained as completed/historical instructions.

**Navigation — 10 December:** start with [IMPLEMENTATION.md](IMPLEMENTATION.md)
for current status and the [dynamic FastV guide](../../evaluation/docs/README_dynamic_fastv.md)
for step 2 commands. **Step 3 is now authorized:** use the
[bounded static pilot packet](../../evaluation/docs/README_static_fastv_pilot.md)
for the current launcher and paired accuracy/runtime protocol. The step 2
[CPU validation receipt](local_dynamic_fastv_cpu_validation_20261210.json) remains
here. Ten superseded CPU receipts have been consolidated into
[one historical archive](archive/local_cpu_validation_history.json), keyed by
their original filenames with original-file hashes. Server failure/diagnosis
reports remain separate evidence. The dated updates below retain their
historical context.

**Created:** 2026-12-08 (Asia/Singapore).  
**Updated:** 2026-12-08 — static implementation, W4/W8 correction and manual handoff.  
**Status:** Static FastV and experimental packed W8 implemented locally; BF16-default v3 validation with opt-in `--allow-fp16` is implemented. Fresh GPU validation pending; use the [current manual packet](IMPLEMENTATION_HISTORY.md#current-bf16-default-v3-packet--8-december).
**Target:** `Qwen3-VL-2B-LoRA-QAT-W8A16`, frozen CE-only LoRA-QAT checkpoint.  
**Method order:** fresh W8 controls → static FastV → dynamic FastV, DART and SparseVLM local development after user-reported server start.

**Latest user-run evidence, 8 December 16:18 SGT:** The diagnostic still fails
full-model packed/dense logit parity, before FastV selection. All 196 CUDA weight
reconstructions and same-feature packed native/static outputs are bitwise exact;
eight greedy tokens match. Retained real-activation probes identify default dense
BF16 reduction as a large contributor, but disabling it alone does not make the
full-model comparison pass. See the [diagnosis and proposed gate correction](IMPLEMENTATION_HISTORY.md#diagnostic-review--8-december-1618-sgt).
The original failed status remains. The user approved the numerical contract
revision; [FP32-oracle v2 is implemented](IMPLEMENTATION_HISTORY.md#approved-fp32-oracle-v2-implementation)
and **66 CPU tests pass**. Fresh real-checkpoint GPU validation remains pending.
This validation change requires **no retraining, re-export or new dependencies**.

**Update, 17:24 SGT:** The user-run v2 gate passes all 196 real modules / 1,764
linear invocations and the complete static FastV adapter/cache checks. Only
synthetic kernel checks block acceptance. The old compact summary omitted the
failed cases; this reporting defect is fixed locally (25 targeted CPU tests
pass). Read the [new diagnosis and JSON-only extraction](IMPLEMENTATION_HISTORY.md#v2-synthetic-kernel-failure-review--8-december-1724-sgt)
before requesting any further GPU run. The synthetic root cause remains unknown
until those existing report entries are inspected; acceptance remains failed.

**Monitoring:** New launches print readable progress, warnings/errors and 30-second
heartbeats to per-attempt `progress.log` under this experiment's ignored
`outputs/`. See the [manual health workflow](IMPLEMENTATION_HISTORY.md#logging-and-health-checks-without-agent-server-access)
for live viewing, saved controller logs and compact diagnostics to share with the
local agent. A heartbeat establishes liveness, not correctness or progress.

This experiment investigates the quality and deployment costs of applying visual
token reduction after completing weight quantization-aware training. The primary
evaluation path will use a validated packed W8A16 runtime. The current W8 export,
stored in floating-point tensors, remains the numerical reference for conversion.
The [implementation handoff](IMPLEMENTATION.md) describes the opt-in runtime,
checks, environment setup and bounded manual commands. The first user-run GPU
diagnostic reached W8 packing and failed the loader's FP32 saved-scale assertion.
Subsequent user-run attempts passed conversion and reached full-model numerical
comparison; see the latest evidence above. These are not passed FastV GPU gates.

</details>

## Research scope and A1 reference

The governing research reference is
[Entry 004, Approach A1](../../../../plans/token_reduction_research_notebook_updated.md#2-approach-a1--immediate-task-post-quantization-visual-token-reduction).
The team's subsequent decision on **8 December 2026** makes **LoRA-QAT W8A16 the
first target**, superseding the notebook's W4-first checkpoint choice for this
experiment. Its inference-only scope and correctness requirements still apply.

The intended sequence is:

```text
Completed CE-only LoRA-QAT W8 training
  → verify the existing merged W8 export and learned scales
  → establish and validate packed W8A16 execution
  → rerun accuracy/runtime baseline ablations on W8 (previous matrix was W4)
  → apply FastV, DART or SparseVLM during inference
  → compare quality, actual token workload, latency and memory
```

Each method is first evaluated separately on the same frozen model. Combining
the reducers is not part of the initial study. Weights, learned scales and the
training recipe remain fixed; no new calibration, QAT or selector training is
planned. LoRA-GRACE/distillation is a possible later branch after LoRA-QAT
integration is established. NSA, pruning-aware QAT and learned dynamic layer-wise
compression remain future research context.

The question is whether each policy offers a useful quality/resource trade-off
over the same model without pruning. Reduced token counts do not establish a
latency benefit: selection overhead, early full-token layers and generation
length can offset savings. Retain negative and inconclusive results.

## Model identity and current storage

Paths in this section are relative to the GRACE root.

| Item | Identity / policy |
| --- | --- |
| Evaluation model ID | `qat_w8` |
| Model and processor location | `models/Qwen3-VL-2B-LoRA-QAT-W8A16` |
| External model override | `QAT_W8_MODEL_DIR`, where supported by the existing evaluation loader |
| Original training experiment | `experiments/released_bf16_init_32k_b128_p589824_t4096_seed42` |
| Original export location | `w8g128/runs/qat` under that training experiment; historical provenance only |
| Training initialization | Authors' released BF16 SFT checkpoint, without inherited GDKD/RCKA |
| Training branch | CE-only LoRA-QAT; 32,768 examples, 256 updates, seed 42 |
| Weight quantization | Symmetric signed W8, group size 128; verify actual module coverage and saved metadata |
| Image policy | 4,096 minimum / 589,824 maximum pixels; at most 576 merged visual tokens per image |
| Training sequence cap | 4,096 total tokens; not an inference truncation rule |

See the [training report](../released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md)
and [W8 location guide](../../evaluation/docs/README_w8_model_locations.md).
The model name does not prove compact INT8 storage or kernel execution. The
current exporter merges LoRA and bakes W8-quantized values into floating-point
weights; ordinary Transformers loading uses floating-point linears. The source
supports this interpretation, but the protected-server assets and actual loader
must be checked before claiming their current format. The weights and sidecar
are unavailable in the local development checkout.

## Stage 1: verify the export and establish W8A16 execution

Distinguish three properties: quantized numerical values, compact weight storage,
and the execution path used during inference. Checkpoint metadata alone cannot
certify all three.

1. **Inventory the existing export.** Verify checkpoint identity, completion,
   merged LoRA state, W8/group-size metadata, processor files, tensor dtypes and
   the availability of `qat_quantized_weights.bin` with learned `log_scale`
   tensors. Record hashes and preserve the original export.
2. **Preserve the trained quantization.** Recover and verify signed INT8 codes
   using the saved group scales. The reference computation is approximately
   `W_export = BF16(q * exp(log_scale.float()))`, with `q` in `[-128, 127]`.
   Saved `log_scale` may be BF16/FP16 after a module dtype cast: promote the saved
   values before exponentiation, matching the trainer. Account for
   floating-point storage rounding. Check reconstruction and code preservation;
   do not assume recovery is exact or replace scales with newly calibrated ones.
   If required scale/code evidence is unavailable, stop conversion and report it.
3. **Select a compatible backend.** It must support the trained group layout,
   16-bit activations and Qwen3-VL decoder modules. Prefer compact weights consumed
   directly by a fused operation, with tile-local dequantization where applicable,
   rather than persistent reconstruction of full floating-point weight matrices.
   Record scale dtype, accumulation dtype, casts, module coverage and fallbacks.
4. **Validate conversion before pruning.** Compare reconstructed weights, layer
   outputs, model logits and deterministic generation with the existing export.
   Declare numerical tolerances before accepting the comparison. Verify the
   loaded representation and actual kernels, then measure memory and timing.

W8A16 denotes 8-bit weight storage and FP16/BF16 activations. It does not require
INT8 arithmetic: a kernel may dequantize tiles and multiply in floating point.
Quantizing activations or KV caches would change the agreed scope. Do not infer
acceleration from the storage format.

The existing [AWQ linear](../../qwen-vl-finetune/qwenvl/quantize/awq_linear.py)
and [Triton W4 runtime](../../evaluation/protocols/int4_gemm.py) support W4, not
an established W8 deployment path. The experimental W8 implementation reuses
the existing Triton dependency and tile-local dequantization approach with
signed byte codes and FP32 trained scales. CUDA/model validation remains pending;
see the handoff for backend constraints and predeclared tolerances. Save
any converted assets separately on the server. If this gate fails, document the
blocker; floating-point reference diagnostics must not be labelled packed W8A16
deployment results.

## Stage 2: no-pruning reference and shared integration

The baseline study in
[`qat_int4_token_reduction_576_seed42`](../qat_int4_token_reduction_576_seed42/REPORT.md)
is already complete **on W4**, including the full evaluated video populations.
**User correction, 8 December: W8 baseline accuracy/runtime ablations must be run
again.** Historical W4 rows cannot fill W8 no-pruning or resolution/uniform/merge
control cells. Reuse saved W4 per-question outputs for representative-subset
selection/backtesting within that same W4 computation, then freeze accepted IDs
for fresh W8 controls and methods. Full evaluated coverage retains the existing
exclusions, including VideoMME long questions, audio and subtitles.

That study uses QAT W4 and cannot be relabelled as packed W8A16 results. Reuse
unchanged code and protocols where appropriate. After conversion/no-pruning
correctness checks, measure fresh matched W8 accuracy/runtime controls, including
no pruning and the baseline ablations used in each comparison. Use the seven
image suites and accepted representative video subsets. Subset construction
can proceed as CPU analysis of saved W4 evidence.
Verify bypass and 100% retention against the corresponding unpruned computation;
keep conversion error separate from pruning effects. W8 baseline reruns are
required; actual GPU packets remain user-operated and bounded. Whole video
populations and broad Cartesian sweeps remain separate compute decisions.

Reuse GRACE's existing inference, processor, benchmark and scoring infrastructure.
The starting points are:

| Existing component | Intended reuse / extension |
| --- | --- |
| [Token runtime](../../evaluation/protocols/token_reduction_runtime.py) | Visual feature preparation, original positions, generation, compaction and telemetry |
| [Matrix runner](../../evaluation/runners/run_token_reduction_matrix.py) | Existing prompts, populations, scoring, provenance and isolated attempts |
| [Reduction tests](../../evaluation/tests/test_token_reduction.py) | Existing identity, text, DeepStack, cache and packing checks |
| [Video memory runtime](../../evaluation/protocols/video_memory_runtime.py) | Reference for streamed vision and chunked prefill; later compatibility work |
| [Evaluation documentation](../../evaluation/docs/README.md) | Existing workflows and protocol boundaries |

Keep three responsibilities distinct: selection decides which visual tokens to
retain; compaction gathers sequence state and maintains identity mappings; the
Qwen3-VL adapter applies the intervention at the decoder boundary and handles
masks, DeepStack and caches. These can be small functions or focused adapters,
not a new general framework. Reuse existing helpers where their contracts fit;
avoid refactoring validated paths simply to unify them.

Pruning is opt-in. Preserve all text and multimodal delimiters, token order,
original visual IDs, media membership and original multimodal position
coordinates. Track original-to-current mappings across pruning events. Physical
cache offsets and logical generation positions must remain distinct. Gather
pending DeepStack features when selection precedes their injection.

This is a GRACE-owned method-integration experiment. LLMC and original method
repositories are references, not initial runtime dependencies. Pin reference
commits/licenses before porting code, test selectors against reference inputs
and record each Qwen3-VL adaptation. Do not copy architecture-specific hooks
unchanged or merge the LLMC and GRACE environments.

## Stage 3: integrate the methods in order

**10 December, step 2:** dynamic FastV is implemented locally as a separately
selectable uncached full-prefix adaptation. See the
[execution contract, telemetry and proposed validation packet](../../evaluation/docs/README_dynamic_fastv.md).
Pretrained-model CUDA validation is pending; the historical static smoke does
not certify this path. The user's step-by-step sequence requires returning
after local step 2 before pilot preparation or DART/SparseVLM implementation.

| Order | Method | Planned implementation and fidelity checks |
| --- | --- | --- |
| 0 | No pruning and simple controls | Establish bypass/100% parity. Reuse uniform selection where compatible and compare at matched placement/counts; add seeded random selection only as a declared control. |
| 1 | Static FastV | Rank visual tokens by final-prompt-query attention averaged across heads. Select once during prefill, restore original order and keep the subset fixed in later-layer caches throughout decoding. |
| 2a | Dynamic FastV | First implement uncached full-prefix reranking at each generation step, so discarded visual candidates can return. Match static layer/count and report recomputation cost. Any later cached adaptation must distinguish active keys from stored KV; an irreversibly pruned cache cannot restore removed candidates. |
| 2b | DART | Port reference pivot selection and cosine-based duplication reduction. Record pivot modality, feature source, quotas, rounding, actual retained IDs/counts and selection time. |
| 2c | SparseVLM | Start with multi-rater fixed-budget ranking as an explicitly labelled ablation, then verify rank-based adaptive budgeting and token recycling. Support successive pruning events; track recycled-feature provenance if implemented. |

The user authorizes local development of all three follow-ons once static FastV
is reported running on the server. The trigger is a user-supplied launch log or
status; the local agent cannot observe the server or continue in the background
after the conversation ends. Develop and self-check within this scope without
another routine implementation approval. Keep methods independently selectable
and validate each before GPU evaluation. Starting a run does not establish
correctness or authorize automatic GPU dispatch.

For FastV, pin the authors' static-cache variant rather than silently implementing
uncached reranking. Compare selected-query scoring with an eager reference,
including Q/K normalization, GQA, RoPE, scaling and normalization over all allowed
keys before extracting visual scores. Avoid full attention collection at every
layer or an extra forward that writes to the live cache twice. Keep the dense
optimized attention backend where validated and measure selection overhead.

DART's nominal budget need not produce FastV's exact retained count; retain and
report reference rounding/pivot semantics before considering separately named
exact-count adaptations. For SparseVLM, verify the chosen reference version,
rank tolerance, schedule, reconstruction and positions. A partial adaptation is
SparseVLM-inspired, not a full reproduction. Compare actual per-layer workload
and recycled counts, not final retention alone.

Initial support is batch-one, unpadded image inference. Specify the scoring layer
and pruning boundary with explicit zero-based indices. The first diagnostic
uses score layer **1**, pruning before layer **2**, as a provisional K=2 setting,
not a tuned optimum. The CLI requires an explicit layer. Multiple images,
variable-length batches and video require their
own tests or explicit rejection. In particular, global final-query selection
cannot be inserted unchanged into the existing 512-token video-prefill loop.

## Correctness gates and evaluation plan

Before quality or speed claims, require:

- Conversion checks and a separately verified no-pruning packed runtime.
- Dense/bypass and 100% retention parity in logits and/or deterministic outputs
  under declared backend-specific tolerances; test identity compaction directly.
- Preserved nonvisual tokens, ordered visual IDs, original M-RoPE coordinates,
  media membership and correct pending DeepStack injection.
- Prefill plus several cached decode steps, checking every layer's cache length.
  Compare with suitable uncached recomputation using the same fixed subset at
  the same decoder boundary, rather than pruning the raw input or reranking.
- Prompt-only selection and request-state reset. Static FastV must not select
  using padding, target answers or future generated tokens.
- Edge cases: no visual tokens, small visual counts, rounding, ties, seed
  reproducibility and invalid/unsupported configurations.
- Actual compact execution and packed-kernel evidence. Dense masking or eager
  diagnostics alone do not establish deployment acceleration.

Start with a fixed image development subset and 50% target retention, paired
with the full-token baseline. Candidate later budgets are 75%, 50% and 25%;
100% is a shared no-pruning control. These are retained fractions. Freeze budget
rounding and the layer setting before evaluation; do not launch a full Cartesian
matrix by default. For adaptive policies, report realized budget distributions.

Reuse the seven image suites already supported: HallusionBench, MMBench,
ScienceQA, AI2D, MMMU, SEED-Bench image and MMStar. Preserve their populations,
prompts, parsing/scoring, processor policy and greedy generation settings. Match
all settings within a comparison, including output caps and attention backend;
use development samples for tuning and disjoint samples for confirmation. Treat
short-answer versus multi-step reasoning as a declared analysis, not a proxy
based solely on response length. Video follows image correctness and a reviewed
execution design, preserving existing sampling and population exclusions.

Report per-suite quality and baseline deltas, actual visual counts per layer,
token-layer workload, cache size, selector overhead, TTFT/prefill, decode rate,
end-to-end latency and peak GPU memory. State timing boundaries, preprocessing
inclusion, warmup, synchronization and generated lengths. Match device and
execution conditions; report uncertainty where feasible. The historical W8
77.37% mean is historical context; the completed reduction matrix was W4.
Fresh W8 baseline-ablation accuracy/runtime measurements are required. W4
within-run subset backtests remain useful without asserting that old W4 timing
predicts future W8 wall time within 5%.

## Future investigation of input-length-adaptive pruning

**Defer until the planned method comparisons are complete.** Could the
original visual-token count help decide when to prune and how much to retain?
In [static FastV 004](static_004_review_20261213.md#image-results), model-time
speedups at 50% retention were 0.914×, 0.957×, 1.058× and 1.210× across the
0–128, 129–256, 257–384 and 385–576 visual-token bins. The pattern persisted
when paired answers had equal lengths. All seven image suite scores fell.
The audit lacks per-bin image quality, and the mix of tasks varies by bin.
Treat 256 tokens as a bin boundary, not a validated cutoff.

A later experiment could bypass pruning on short visual inputs and test
higher retention on intermediate inputs. Choose the mapping on development
data, freeze it, then compare against unpruned W8 and the same selector at
fixed retention on disjoint examples. Choose once from the original visual
count before pruning. Dynamic FastV separately changes which tokens survive
at each generation step.

Report per-suite and within-suite bin quality, cutoffs, actual decoder work,
selector overhead, peak memory and both actual and fixed-output latency.
Check whether savings persist beyond SEED-Bench image and whether the policy
reduces the worst task-specific accuracy loss. Keep video thresholds separate.

## Fixed video subsets for ongoing integration research

**13 December revision.** Use the [Static 004 samples and sizes](joint_run_20261213.md#coverage)
for this comparison. The December 8 targets below are historical.

Full video evaluation can take days. After image correctness, use one frozen,
validated subset per video suite/split for routine integration, tuning and
research comparisons. The user confirmed the sizes and acceptance rule below on
8 December 2026. These are question counts; record distinct-video counts too.

| Evaluation ID | Existing evaluated population | Target subset |
| --- | ---: | ---: |
| `tempcompass` | 1,580 MC questions | About 50 questions |
| `videomme` | 1,800 questions: 900 short + 900 medium | 100 questions: 50 short + 50 medium |
| `videommmu_perception` | 300 questions | About 50 questions |
| `videommmu_comprehension` | 300 questions | About 50 questions |
| `videommmu_adaptation` | 300 questions | About 50 questions |

Video-MMMU therefore has **150 selected questions across three splits**; validate
each split separately. Preserve the existing populations, sampling/preprocessing,
prompts, TempCompass local scoring and Video-MMMU MC/open-answer scoring. After
passing, these subsets become the default for subsequent video integration
research. Label results as subset observations or extrapolations, rather than
full-suite measurements. Full-suite confirmation remains a separate decision.

### Selection and historical backtesting

1. **Inventory saved per-question evidence without new inference.** Resolve
   accepted baseline predictions, scores and timing telemetry through the
   [result catalog](../../evaluation/protocols/result_catalog.json). Require exact
   IDs, full-population totals and source/protocol identities. Curated aggregates
   alone cannot validate selected questions. Raw outputs are absent locally;
   prepare analysis tools locally and obtain required compact evidence through
   user-operated server analysis/export. Do not regenerate predictions just
   because their files are absent from the laptop.
2. **Predeclare a reproducible design.** Start with seed 42. Stratify by available
   task/category, duration and original visual-token workload metadata; preserve
   MC/open-answer coverage where applicable. Prefer distinct videos and account
   for repeated questions from the same video as clusters. For VideoMME, target
   ten distinct videos per workload quintile within each duration, one question
   per video: 50 short + 50 medium. For other suites use proportional or explicitly
   weighted sampling, avoiding excessive crossed strata for a 50-question budget.
   Record inclusion probabilities and expansion weights for the chosen design.
3. **Freeze candidate IDs before inspecting their correctness or measured time.**
   Save seed, algorithm version, strata, probabilities, weights, question/video
   IDs and population/source/protocol hashes in a versioned manifest. Use the
   same accepted IDs for dense W8, FastV, DART and SparseVLM. Do not search seeds
   or cherry-pick questions until the historical scores look representative.
4. **Backtest against completed evaluations.** Apply the exact existing scorer
   to selected saved answers. Estimate full-population accuracy with sampling
   weights and full model/request time with corresponding expansion weights.
   Compare each estimate with its matching full historical result. Report
   category/duration coverage, score deltas, timing errors and video-cluster
   uncertainty. Check available protocol-matched historical reduction settings
   as additional diagnostics of score changes/rankings; exclude the three
   policy-unmatched Video-MMMU resolution-r10 rows from paired comparisons.
5. **Require both gates for every suite/split.** Accept only when
   `abs(estimated_accuracy - full_accuracy) / abs(full_accuracy) <= 0.05` and
   `abs(estimated_model_seconds - full_model_seconds) / full_model_seconds <= 0.05`.
   These are **5% relative errors**, not five percentage points. Also report
   absolute percentage-point score error. Relative accuracy error at a zero
   reference score is undefined and cannot silently pass. Apply the same 5%
   rule to request-time extrapolation when reporting it. Missing, incomplete or
   incomparable references are "not validated." Preserve signed errors and
   duration/split diagnostics rather than averaging away failures.
6. **Promote only passing subsets.** Freeze each accepted manifest and acceptance
   report for ongoing video evaluation. Retain failed candidates; diagnose
   coverage or timing comparability, then propose a justified design revision
   or sample-size change. Repeated fitting to the same saved outcomes must be
   disclosed and independently checked. Do not silently relax 5%, expand compute
   or fall back to an entire full-suite rerun.

Reuse the [VideoMME timing methodology](../../evaluation/docs/README_videomme_timing_subset.md)
and [sampling/extrapolation helpers](../../evaluation/protocols/video_timing_subset.py)
where suitable. Preserve the historical 25-short/25-medium timing manifest: it
is not the new 50-short/50-medium subset and did not validate accuracy. Generalize
helpers explicitly without overwriting old IDs, weights or thresholds.

Historical same-run agreement does not guarantee future-run accuracy. The old
report records fresh resolution-r25/r10 timing errors of about 15–17%, despite
same-run backtesting within 1%. Match timing boundaries and execution policies,
flag shared/mixed-GPU evidence, and do not promise new W8/FastV runtime prediction
within 5% from an old W4 fit. Small subsets have substantial uncertainty and may
miss new method-specific failures. Passing is an empirical development gate;
report intervals and paired effects, and reopen validation if the protocol or
population changes or new evidence contradicts representativeness. **No subset
has been selected or validated in this documentation update.**

## Logs that inform next actions

Implementation must produce persistent progress/error logs, per-question JSONL
and compact JSON/Markdown summaries through the existing attempt/provenance
layout. Keep raw logs server-side and return curated evidence sufficient for
local analysis. Record:

- Run, checkpoint, sidecar, source, environment, resolved config and subset
  manifest identities; backend/dtypes, seed and resume/completion state.
- Correctness gates, numerical deviations/tolerances, actual kernel coverage
  and fallbacks, per-layer token/cache counts and selection provenance where
  practical; selector/vision/prefill/decode timings and peak memory.
- Question/video/split/stratum IDs, predictions, scores and paired baseline
  changes; generated lengths, cap hits, parser failures, nonfinite outputs,
  OOMs and exceptions with the failing stage and retained evidence paths.
- Subset estimates, full references, weights, signed/absolute relative errors,
  uncertainty, gate status and missing evidence.
- An evidence-linked recommendation: continue to the next approved stage,
  investigate a correctness failure, inspect lost detail, profile selector
  overhead, revise an unsupported estimate or stop the branch. State the
  smallest useful next check, expected artifacts and any required user-run GPU
  action or scope decision. Separate observed facts from hypotheses.

Cache/mRoPE failures should stop quality evaluation. Valid token reduction
without speedup should trigger bottleneck profiling. Output-cap hits should flag
inconclusive comparisons; a failed subset gate should trigger sampling/evidence
diagnosis, not a full-suite run. Preserve negative results and separate attempts
when source/configuration changes. Logs inform local analysis and recommendations;
they do not authorize automatic server execution or unbounded job dispatch.

## Execution, evidence and next-session handoff

All coding-agent development and review occur locally. GPU experiments are
performed manually by the user on the protected research server. No remote
shell, remote agent or other agent-operated server execution is permitted.
Model weights, converted assets, datasets, caches and raw outputs remain on the
server and outside Git. Use fresh attempt directories, preserve existing
checkpoints/results and retain provenance guards.

The user grants greater autonomy for implementation and result analysis within
the agreed A1 scope: choose routine local implementation details, run appropriate
CPU checks, inspect supplied results, diagnose failures, maintain evidence and
prepare bounded recommendations/manual job packets without repeatedly asking
about routine steps. Static code and CPU validation now exist locally.
Server execution stays user-operated.
The root approval boundaries remain for new GPU work, scientific scope/baseline
changes, substantial dependency/infrastructure changes, commits/pushes and
destructive actions.

For each run, record source commits/dirty state, model/sidecar hashes, resolved
configuration, reference revision, dependencies, hardware, dtypes, seeds,
dataset/sample identities, scorer, measurements and failures. Prepare reviewed
manual commands with runtime/GPU-hour limits and stopping criteria before GPU
work. The handoff supplies bounded proposed diagnostic commands; their presence
does not imply allocated compute or GPU execution.

The server handoff begins by rechecking instructions, all three repositories,
relevant source and available evidence. The implementation handoff records the
provisional backend, conversion tolerances, layer/budget semantics and bounded
diagnostic. Keep shared framework
code in GRACE, experiment configuration/results here, and project planning in
Distillation. Commit/synchronize only with authorization through the established
workflow.

| Milestone | Historical planning status from 8 December |
| --- | --- |
| W8-first A1 plan | Static implementation exists; no server inference performed |
| Completed W4 baseline and full evaluated video populations | Historical reference and within-W4 subset backtesting; rerun baseline ablations on W8 |
| Fixed video subsets and 5% accuracy/runtime backtests | Pending saved per-question evidence and implementation; 50 TempCompass, 100 VideoMME, 50 per Video-MMMU split |
| Export/sidecar inventory | Pending user-run server evidence |
| Packed W8A16 backend and conversion parity | CPU recovery tests and offline A100 compilation pass; CUDA/model gates pending |
| No-pruning reference and static FastV | Tiny-model CPU logits/generation/cache replay pass; real-model GPU gate pending |
| Fresh W8 baseline accuracy/runtime ablations | Required; previous reduction matrix was W4 |
| Dynamic FastV, DART and SparseVLM | Authorized local follow-ons after user-reported static server start; independent correctness gates required |
| Evidence-driven logs and next-action summaries | Events/errors/per-question telemetry implemented; existing compact comparison summaries reused; method-result interpretation pending GPU evidence |
| Supervisor report | Pending matched quality/resource results and limitations |

The supervisor report should compare completed methods and controls, explicitly
mark missing cells, show quality versus retention/latency, explain failures and
recommend the next research step. Implementation, tests, performance gains and
server validation must not be reported as complete based on this plan alone.

## Method references

- [FastV paper](https://arxiv.org/abs/2403.06764) and
  [authors' implementation, including static KV-cache behavior](https://github.com/pkunlp-icler/FastV#support-kv-cache).
- [DART paper](https://arxiv.org/abs/2502.11494) and
  [authors' implementation](https://github.com/ZichenWen1/DART).
- [SparseVLM paper](https://arxiv.org/abs/2410.04417) and
  [authors' implementation](https://github.com/Gumpest/SparseVLMs);
  select the intended version explicitly before porting.
- [Existing W4 inference-only reduction report](../qat_int4_token_reduction_576_seed42/REPORT.md):
  reusable infrastructure and historical evidence for resolution/uniform/merge,
  not evidence of this W8 experiment or these three methods.

# Completed static FastV pilot review and proposed video validation

Reviewed locally on 10 December 2026. **The image pilot is complete and its
transferred execution evidence is consistent. It does not establish a useful
quality/speed tradeoff. Proceed with local video-adapter development only after
reviewing this design; broader image/video GPU evaluation is premature.**
The video design below is proposed, with no adapter implementation or GPU
dispatch in this review. Existing results, gates and subset candidates remain
unchanged. There is no new GPU command to run yet.

## Returned evidence and independent local checks

Bundle: [static_pilot_continued_001_pilot_32_20261210T061732_997149Z](../../reports/run_audits/static_pilot_continued_001_pilot_32_20261210T061732_997149Z/README.md).
Its [manifest](../../reports/run_audits/static_pilot_continued_001_pilot_32_20261210T061732_997149Z/manifest.json)
SHA256 is `81e89c82cb8ccaa1a7a6481c2e07976cac08c61fd018f9abedf851dafd241114`.
[Machine-readable local analysis](static_pilot_review_20261210.json) records the
derived numbers, proposed fixture identities and checks.

- Local `export_run_audit.py verify` verifies all **114 payload files**.
  All **40/40** recorded source hashes match both the export receipt and current
  local bytes. Export checkout was clean GRACE `7fa502bafee126fcd535d303885bd9a11583b6eb`;
  review checkout is `113b5c2924c09fb6fa1713a0fd6e866bf119c30c`.
- All **14 cells / 614 scored requests** completed: six cells reused with their
  recorded markers and eight newly evaluated. Each arm has 307 requests:
  192 questions across six suites plus 115 MMBench rotations in 32 groups.
- Independently checked all transferred request rows for positive packed-W8
  calls, zero INT4 calls and exact layer budgets. Every FastV row retains the
  original visual count in layers 0–1 and `max(1, round(N*.5))` thereafter.
  Ordered unique retained positions/visual IDs and **876 pruned cache-step
  records** have the expected lengths and growth. No required FastV fields are
  missing. This supports actual compact execution rather than floating-storage
  fake W8 execution.
- The referenced gate reports passed `w8_fp32_oracle_v3_dtype_scope`, BF16,
  `allow_fp16=false`, arithmetic and adapter checks passed. Its original hash is
  `a6368c213b3cf50c892505a9c644804747c56753fd37b35a7a87bfd8f06720c9`.
  Recorded environment: A100-SXM4-40GB, Torch 2.5.1+cu121, Transformers 5.9.0,
  Triton 3.1.0 and Python 3.11.18. Vision/LM head remain BF16; packed W8 uses
  tile-local dequantization, not a native INT8 tensor-core claim.
- Recomputed all five video weighted totals, errors, checks and 1,000-draw
  conditional bootstrap intervals from the transferred numeric populations.
  Decisions match. Python 3.14.6 local versus the saved Python 3.11 computation
  produces only floating-point summation differences, within `1e-12` relative
  and absolute tolerance; no source result was rewritten.

The exporter records that completion-listed raw hashes were verified on the
asset machine. Local verification checks transferred bytes and numeric
consistency. Raw predictions, weights and dataset bytes are absent locally:
this is not independent raw rescoring, model/data rehashing, or a new scientific
gate. `quality_pass=false` and `deployment_validated=false` remain appropriate.

## Image task performance and runtime

Each suite contributes 32 scoring units per arm. MMBench uses complete supplied
circular groups, not 115 independent scoring units. Ratios are baseline/FastV
model time; values above one indicate faster execution. Fixed-output profiles
use three questions, one warmup and three measured 32-token generations each.

| Suite | W8 control % | Static FastV r50 % | Delta pp | Actual-answer speedup | Fixed-32 speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| HallusionBench | 65.625 | 65.625 | 0 | 1.162x | 1.019x |
| MMBench circular | 87.500 | 84.375 | −3.125 | 0.942x | 0.965x |
| ScienceQA image | 87.500 | 78.125 | −9.375 | 0.590x | 1.005x |
| AI2D | 90.625 | 90.625 | 0 | 1.048x | 1.047x |
| MMMU single-image | 56.250 | 53.125 | −3.125 | 1.157x | 1.017x |
| SEEDBench image | 75.000 | 71.875 | −3.125 | 1.219x | 1.023x |
| MMStar | 84.375 | 81.250 | −3.125 | 0.940x | 0.977x |
| Descriptive equal-suite mean | 78.125 | 75.000 | −3.125 | — | — |

Scores fall on five subsets, tie on two and improve on none. These are small
development subsets; the result does not establish population-level significance
or quality equivalence. The macro mean describes these subsets, not full-suite
accuracy. The three reused pairs and four new pairs retain their own measurement
sessions; their cells are not one continuous wall-time experiment.

Fixed-output speedups range **0.965–1.047x**, with median **1.017x**. There is
no consistent speedup across suites. Actual-answer latency remains useful, but
depends on output length: ScienceQA grows from 155 to 318 generated tokens,
including one capped answer. Cell maximum allocated GPU memory falls only about
4–24 MiB from roughly 2.8 GiB; these cell maxima do not measure long-video KV
savings or necessarily the same question in each arm.

**Cutoff diagnosis:** the only truncated/unresolved answer is ScienceQA/FastV
request ordinal 19. It reaches 256 tokens, is scored incorrect, has 51 unique
token IDs and longest identical-token run 1. Its paired control already emits
93 tokens. The FastV row has one selection, correct 138→69 visual budgets,
50 text tokens and cache lengths growing from `[188,188,119,...]` to
`[443,443,374,...]` over 256 steps. The returned evidence does not show a cache
length fault or establish a particular repetition loop. A repeated multi-token
pattern remains possible; the numeric summary cannot identify its content.
One capped answer cannot alone explain the net three-answer ScienceQA deficit.
Keep its original score and cap; do not repair the answer or rerun the pilot.

**Decision:** retain this as a completed negative/mixed image pilot. Image
execution correctness allows engineering to continue; quality loss remains a
real measurement, not a reason to waive a later quality gate. A broad image
sweep or retention/layer tuning is a separate scientific decision.

## Video representative-subset backtests

All five source populations and asset inventories were reported ready, with
verified catalog reference artifacts and reconstructed per-question totals.
The bundle contains **4,280 numeric population records** and 300 selected
questions. These references are historical **W4** no-pruning runs. They cannot
fill W8 controls or certify new W8/FastV timing extrapolation.

| Suite | Selected / population | Full W4 accuracy % | Weighted estimate % | Accuracy error pp | Relative accuracy error | Relative model-time error | Both within 5%? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| TempCompass | 50 / 1,580 | 61.329 | 68.639 | +7.310 | +11.920% | −3.412% | No |
| VideoMME short+medium | 100 / 1,800 | 61.500 | 62.000 | +0.500 | +0.813% | +0.401% | Yes |
| Video-MMMU Perception | 50 / 300 | 44.000 | 36.481 | −7.519 | −17.088% | −0.442% | No |
| Video-MMMU Comprehension | 50 / 300 | 23.667 | 14.028 | −9.639 | −40.728% | −2.604% | No |
| Video-MMMU Adaptation | 50 / 300 | 27.000 | 27.800 | +0.800 | +2.963% | +1.627% | Yes |

The 5% rule concerns **relative error**, not five percentage points. In
Comprehension, 5% of the 23.667% reference score is only about **1.183 pp**.
Fifty questions need not reproduce a low full-population accuracy that closely.
Metadata/workload stratification can predict cost without predicting correctness.

No reference includes request time, so request-time representativeness is
**unassessed**. Existing intervals are conditional within-stratum resamples of
selected videos; they are not a guarantee of ±5% accuracy. In particular,
TempCompass has 26 of 36 strata with only one selected video, and its one-question
within-video sampling contributes uncertainty the conditional bootstrap cannot
fully recover. Perception has five singleton sample strata. Do not present these
intervals as calibrated design-based coverage.

VideoMME (exactly 50 short + 50 medium) and Adaptation pass the historical
point-estimate backtest and are candidates for a future frozen W8 evaluation.
Human acceptance and video adapter validation remain pending; preserve every
`accepted_for_w8=false` and `video_gpu_ready=false` in the source bundle.
TempCompass, Perception and Comprehension cannot become routine representative
quality populations under the existing rule yet.

The returned full numeric populations allow further **CPU-only** analysis of
sample size, clustering and uncertainty, without another transfer or inference.
Before revising a sample, agree on one metadata-only design/budget change and
record the failed seed-42 attempt. Preserve seed 42 and the 5% threshold; do not
search seeds or choose questions using correctness. For TempCompass, consider
fewer thin strata and multiple questions per selected video with correct
two-stage weights. For the 300-question Video-MMMU splits, a substantially larger
sample may be needed. Repeated budget/stratum selection against known outcomes
is development tuning and needs separate validation; it is not independent
evidence of representativeness. No revised manifest is selected in this review.

Cost matters: evaluating the exact 300 selected questions took **29,815.95 s
(8.28 h) of historical W4 model time for one arm**, excluding extra profiles and
overheads. Two arms at the same cost would be 16.56 h. This is a historical cost
anchor, not a W8 forecast or request for that run. A six-fixture adapter check
answers correctness and feasibility much more cheaply.

## LLMC literature and implementation lessons

Following the user's additional direction, inspected the clean local LLMC fork
at `b765ab119b8001699ab9cb78c6914ea139488833`, retaining upstream base
`86f564ddb1d6548b228c67a10509a4ed7264345c`. Its historical FastV non-caching
probe, processor and evaluator patches are already present; no patch replay,
LLMC source change, dependency installation or submodule initialization occurred.
The analysis JSON records the inspected source hashes.

The [LLMC+ paper, sections 2.3/3.4 and Tables 6–7](https://arxiv.org/html/2508.09981v2#S3.SS4)
separates temporal segmentation from within-segment reduction, evaluates video
methods on LLaVA-OneVision, and distinguishes merge rate from realized retention.
It reports segmentation and prefill costs separately. Its video benchmark set
is MVBench, LongVideoBench, MLVU and VideoMME; that does not establish our
TempCompass/Video-MMMU or Qwen3-VL contract. The
[FastVID paper](https://arxiv.org/abs/2503.11187v3) describes temporal segmentation
and density-based reduction. **FastVID and FastV are distinct methods**;
borrowing temporal bookkeeping does not add FastVID to this experiment.

| Inspected local source | Useful lesson | Boundary for our adapter |
| --- | --- | --- |
| [TokenReductionModule](../../../LLMC/llmc/compression/token_reduction/token_reduction_module.py) and [VideoLLaVA](../../../LLMC/llmc/models/videollava.py) | A model wrapper supplies modality/token metadata while reducers share an interface. VideoLLaVA exposes video token ID/length. | Qwen3-VL needs actual token masks, temporal groups and timestamp spans. A fixed length/start or a single `is_video_model` flag cannot describe them. |
| [FastV](../../../LLMC/llmc/compression/token_reduction/fastv.py) | Score at the previous attention block, prune at a stated boundary, sort retained IDs, preserve text and gather position embeddings. The local probe disables live-cache writes. | It assumes a contiguous visual slice and materializes attention scores. Preserve its method boundary as reference, but use our linear-size selected-query probe, original M-RoPE and DeepStack gathering. LLMC `rate` is fraction **pruned**; GRACE `retention` is fraction **kept**. |
| [prefill_wrapper](../../../LLMC/llmc/compression/token_reduction/utils.py) | Restrict selection to prefill, leaving decode unchanged. | It identifies single-token inputs as decode. A final **one-token prefill chunk** must still execute prefill logic, while other chunks must not trigger repeated selection. Use an explicit request phase. |
| [DART](../../../LLMC/llmc/compression/token_reduction/dart.py) | Read cached key features separately from the selection boundary. | It uses the legacy `past_key_value.key_cache` API. New cache access must be explicit for Transformers 5.9 and must not append keys. DART remains a distinct selector requiring its own method checks. |
| [FastVID](../../../LLMC/llmc/compression/token_reduction/fastvid.py) | Track frame features, temporal segments, salient/context tokens, aggregate features, and restored token order. | This implementation asserts LLaVA-OneVision, relies on SigLIP/spatial pooling, assumes equal frame token counts and loads an FP16 vision abstractor. Those assumptions cannot be copied into BF16 Qwen3-VL. Its hook runs before decoder block 0; it is not the proposed layer-1 FastV algorithm. |
| [HoliTom](../../../LLMC/llmc/compression/token_reduction/holitom.py) | Keep segmentation, merging and multimodal assembly as identifiable operations. | Its LLaVA-OneVision path replaces model/vision preparation methods. Do not import those global patches into a packed-W8 worker; any future merge must also define how pending DeepStack features are aggregated. |
| [Qwen2.5-VL wrapper](../../../LLMC/llmc/models/qwen2_5vl.py) | Architecture wrappers let a common evaluator reuse the transformed model. | Its pruning metadata selects image tokens, sets `is_video_model=false` and start index 15. The presence of video-related evaluator options is not evidence of Qwen video pruning support. |
| [VQAEval](../../../LLMC/llmc/eval/eval_vqa.py) and method configs | Evaluation delegates to lmms-eval and can compare pretrain/transformed models. | Preserve GRACE's pinned scorer/task/preprocessing and separate measured phases. LLMC's Qwen wrapper targets Transformers 4.51.3/lmms-eval v0.3.5; importing that environment into 5.9.0/v0.7.1 is not part of this design. |

This is source inspection plus targeted paper reading, not a newly executed
LLMC video benchmark or a claim that every model/reducer combination works.
The checked FastV/FastVID example YAMLs target MME image evaluation; their
existence alone is not a complete video launch recipe. LLMC's Wan `video_gen`
workflows concern video generation and do not validate video question answering.

For future toolkit integration, keep four conceptual boundaries in the proposed
adapter, without building a new general framework now:

1. **Input description:** original sequence IDs/positions, visual masks, span and
   temporal-group mappings, frame/grid identities and pending DeepStack levels.
2. **Selector request/result:** explicit stage/phase, original candidate IDs,
   available attention/key/feature views, normalized retention semantics and
   ordered retained IDs. A future merger must return aggregation assignments,
   weights and its feature/position policy, not masquerade as a prune-only ID list.
3. **Architecture executor:** owns BF16/packed-W8 modules, boundary scheduling,
   original M-RoPE, DeepStack, physical KV/masks, CPU staging and request state.
   Selector code cannot replace these implicitly with toolkit hooks.
4. **Evaluation/provenance:** frozen manifests/scorers, numeric telemetry and exact
   LLMC base/fork/file hashes. A future LLMC bridge translates into this contract
   and must reproduce its selector results on fixed fixtures before GPU use.

Keep independent runtime work in GRACE; any eventual cross-framework bridge
belongs to parent-owned integration planning. LLMC stays an independent pinned
submodule. A future source port must preserve the Apache-2.0 notices and inspect
any borrowed algorithm's own provenance/license. No toolkit dependency, copied
implementation, additional method, frame policy or GPU run is introduced here.

## Proposed video adapter execution contract

The current [static adapter](../../evaluation/protocols/fastv_runtime.py)
explicitly rejects videos and noncontiguous visual spans. The existing
[video memory runtime](../../evaluation/protocols/video_memory_runtime.py)
supports streamed vision and chunked prefill for other methods; the
[recovery runner](../../evaluation/runners/run_token_reduction_video_retry.py)
is tied to a historical W4 recovery matrix. Reuse reviewed helpers, not that
runner's model/output/scheduling assumptions.

Use a separate opt-in video adapter, with batch one, one video, no padding,
BF16 packed W8, SDPA, score layer 1, static global r50. Keep the current
`--allow-fp16` default false and runtime guards; this proposed packet grants no
FP16 execution. Any later FP16 opt-in must have matching precision evidence.
Video-MMMU Adaptation's question image is already part of the video; the existing
prompt says it is at the end. Separate image-plus-video inputs remain outside
this first contract.

Preserve full-duration 2 fps sampling, timestamp/text tokens, prompts/scorers,
VideoMME long exclusion, vision temporal-group chunk 1, decoder chunk 512,
full GPU KV without eviction, and the existing shared duration-aware spatial
baseline with **131,072 total decoder tokens including output reserve**.
That adaptive baseline must be computed with the benchmark's 256-token reserve
even when gate generation uses only eight tokens, and be identical across all
paths. Record both original-policy and adapted visual counts. No retention-aware
resolution increase, frame dropping, text truncation or silent OOM fallback.

The required prefill is split at the selection boundary:

1. Encode temporal groups in original order; retain aligned merged embeddings,
   M-RoPE coordinates and every DeepStack level. Stage features on CPU and bound
   GPU transfers. Audit the existing helper's temporary full-feature GPU assembly
   too; calling `host_features` later does not erase its peak allocation.
2. Process every prompt chunk through layers **0–1 only**. Their caches contain
   the complete prompt. Stage the layer-1 output, including its DeepStack
   injection, on CPU. Retain the normalized final query input from layer 1.
   No layer 2+ chunk runs before the complete selection is known.
3. Obtain the final prompt query and every prompt key from the same score-layer
   activations. Prefer a read-only view of already normalized/rotated cached
   keys, after proving equivalence with the existing independent Q/K probe on
   small cases. Preserve Q/K norm, GQA head mapping, M-RoPE, scaling, FP32
   softmax followed by the existing BF16/head-mean rounding. Normalize each
   head over **all prompt keys, including text**, then rank all visual IDs
   globally. A one-query score array is linear in context; no full attention
   matrix or duplicate live-cache forward is necessary. Reading keys in blocks
   must retain the global denominator, not normalize each block independently.
4. Keep `max(1, round(N*.5))` adapted-baseline visual IDs with stable original-ID
   ties; retain every nonvisual token, and restore original sequence order.
   Gather pending DeepStack features and original M-RoPE coordinates using the
   same IDs. Multiple visual spans around timestamps are expected. Report
   retained IDs/counts per temporal group, including the last group: a global
   selector may retain zero tokens in a frame. Adding per-frame floors or
   protecting the question frame would be a separate algorithm change.
5. Prefill layers **2–27** from selected boundary states in physical chunks,
   then decode one token per layer. Lower-layer caches retain the full prompt;
   upper caches retain the compact prompt. Generated-token logical positions
   continue from the original prompt. Cache lengths and causal masks use each
   layer's actual physical prefix length; they must not inherit layer 0's
   length for every layer.

For a chunk with `p` cached keys and `q` new queries, allow key `j` for query
`i` exactly when `j <= p+i`. Bare SDPA `is_causal=True` is insufficient to
express the required offset for nonsquare query/key lengths; test the explicit
offset mask and the single-token decode case against the pinned implementation.
The [PyTorch 2.5.1 source](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/functional.py)
constructs the causal reference with a top-left triangular mask; current
[official SDPA documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
also explains nonsquare alignment. Newer documentation does not authorize a
Torch upgrade; the target remains the recorded 2.5.1 environment.

With this checkpoint's 28 layers, eight KV heads, head dimension 128 and BF16
KV, storage is **4,096 bytes per token per layer**. A 131,072-token full cache
is about **14 GiB**; an idealized visual-only half-retention cache with two full
and 26 half-length layers is **7.5 GiB**. Text/output retention adds overhead.
These are cache payload calculations, not peak-memory predictions. Original
visual workloads reach **1,169,280** tokens before adaptation; bypassing the
shared baseline would make even the full KV payload about **124.9 GiB**.
Neither chunked prefill nor pruning late layers removes the early full context.

## Local checks before requesting GPU work

Implement new video-specific runtime, validator and collector files where
possible, preserving image execution and its gate-critical hashes. Require the
saved image arithmetic gate as a parent and a separately versioned video adapter
receipt. The parent gate alone cannot authorize video. If a shared critical
source changes, its arithmetic evidence must be refreshed in the same bounded
packet rather than silently reusing a stale gate.

CPU tests should establish full-retention native parity on tiny models;
multiple video spans/timestamps; temporal/DeepStack ordering; odd visual counts
and stable ties; lengths around 511/512/513 and 1023/1024/1025; per-layer offset
causality; global scores versus a full reference; retained positions and final
query survival; no duplicate cache writes; and cached versus full-prefix replay
with the **same boundary and frozen subset**. Include LLMC-inspired checks for
one-token prefill tails versus one-token decode, exactly one global selection,
prune-rate/keep-rate conversion and selector/executor state isolation. Also test
CPU staging, precision rejection, repeated-request isolation and malformed grids. Input pruning or
reranking the replay prefix would not be an equivalent reference.

On the asset machine, a single CPU preflight should bind source/model/sidecar,
environment, precision/backend, task/scorer and annotation identities, exact
question/video hashes, sampled frame IDs, adapted grids/text counts/output
reserve, predicted cache/staging sizes and available host/device memory. It
should produce the complete six-case manifest once and stop if a fixture cannot
be resolved. Do not substitute another case or extract/download bulk assets.

## Proposed single GPU validation packet

These are **engineering fixtures**, selected without correctness/time outcomes.
They need not be representative accuracy subsets and can include suites whose
representativeness backtest failed. Indices refer to the exact returned source
population. Their hashed identities are in the analysis JSON.

| Fixture | Index | Original visual tokens | Purpose |
| --- | ---: | ---: | --- |
| TempCompass | 125 | 1,080 | Smallest workload ≥1,025; multichunk reference/parity |
| VideoMME short | 285 | 4,620 | Smallest short workload, timestamps and spans |
| VideoMME medium | 1722 | 55,660 | Smallest medium workload, longer prefix |
| Video-MMMU Perception | 65 | 27,342 | Split/prompt/scorer input coverage |
| Video-MMMU Comprehension | 65 | 27,342 | Distinct question contract on the same video |
| Video-MMMU Adaptation | 178 | 1,169,280 | Maximum original workload and end-question-frame semantics |

Ties use the smallest source index. Exact adapted counts and chunk tails must
be obtained in CPU preflight; the table does not treat original counts as the
actual decoder input. Identical video IDs across splits do not permit reusing a
question-dependent geometry without checking the complete input contract.

For each fixture run **A**: packed-W8 canonical streamed-vision/chunked-prefill
no-pruning baseline; **B**: video FastV r100; **C**: video FastV r50/layer 1.
All three consume byte-identical prepared inputs and the same adaptive geometry.
Load the model once, isolate request state, and use fixed eight-token generation
without EOS stopping: **18 generation passes / 144 generated tokens**.

On the small TempCompass fixture, compare streamed versus unstreamed vision
features/DeepStack once and perform eight teacher-forced full-prefix reference
forwards for each of the unpruned and frozen-pruned graphs (**16 extra small
decoder forwards**). This checks that A/B do not merely share the same chunk
mask bug, and that C's cache agrees with its own specified computation.

Require full-retention logits within the existing `.01/.01` no-pruning
tolerance, and **exact eight greedy tokens** for A/B. Use the existing `.03/.03`
fixed-subset replay tolerance; require exact position/subset/budget/cache
invariants and finite logits. Do not require r50 to match unpruned output tokens.
For feature parity use a predeclared `.01/.01` limit and record maximum/RMS
error; this is a proposed additional video check, not a changed historical gate.
Compare the small-case selector with the full reference and require the same
selected IDs, including ties; investigate any ranking difference before
expansion. Keep all failed records and thresholds.

Reuse unchanged signed-code/scale reconstruction and existing arithmetic
evidence. Add FP32 oracle coverage for actual 512-row, ragged-tail and decode
shapes across all 196 linears on one fixture, retaining every invocation's
results. These hooks must be disabled for timings. If an implementation changes
the kernel, packing or precision policy, the complete matching arithmetic gate
becomes necessary; it must fit the reviewed packet or return a failure for review.

Only after correctness passes, profile **TempCompass 125 and VideoMME medium
1722**, baseline versus r50: one warmup and three measured 32-token generations
per arm, with alternating recorded arm order. This adds **16 generation passes /
512 tokens**. Total proposed generation budget: **34 passes / 656 tokens**, plus
the 16 small replay forwards, one small unstreamed vision check and bounded
arithmetic diagnostics. Recompute vision for measured passes; feature reuse may
serve correctness checks but cannot disappear from end-to-end latency.

Record preprocessing/decode-I/O time, vision/embedding time, prefix and suffix
prefill, selector, CPU↔GPU staging, decode, total model and complete request time
separately. Keep profiling overhead distinct from scored-request latency and
report uninstrumented timings. Retain each repeat, not only its mean; report
median/range for paired speedups, prefill cost, exact KV bytes/lengths and
allocated/reserved GPU peaks plus host-memory peak. Six fixed-eight-token
outputs do not constitute a task-accuracy evaluation.

Proposed bounds: **one idle A100 40GB, one user-run packet, two hours wall time**.
Preflight/reject projected requirements exceeding
`min(36 GiB, 0.9 * reported device memory)`; monitor phase peaks and available
host RAM. This ceiling includes model/cache/working memory and is not a proof
that all SDPA workspace or transient allocation fits. OOM, timeout, FP16 guard,
parity, identity, packed-call or invariant failure stops dispatch and exports
available diagnostic evidence. There is no automatic retry, resolution/cap
change, backend fallback or subsequent benchmark dispatch.

Export one curated, hash-verified bundle containing the fixture manifest,
parent/new gate bindings, exact sources/assets/environment identities, failures,
shape-oracle summaries, all numeric timing/cache/staging/memory records and
progress/exit receipts. Raw prompts, answers, token IDs and assets remain on the
server. Source IDs may be represented by approved hashes and source indices.
Extend the collector explicitly for this gate format; do not force it into a
completed benchmark matrix schema or label a partial gate complete.

## Decision after that packet

An adapter pass establishes correctness/feasibility for the recorded contract;
it does not pass quality or representative W8 timing. Inspect the observed
prefill/request speedup and memory before spending benchmark hours. If the
medium-workload median speedup is ≤1 or unstable across repeats, review the
selector/staging cost before expansion. A short-input slowdown is consistent
with the image pilot and should be reported. Neither speedup nor a memory
calculation waives a failed correctness check.

Conditional next evaluation would pair fresh packed-W8 controls and static r50
on **human-accepted** representative manifests, with the original 256-token
answer policy and complete scoring. VideoMME and Adaptation have historical
backtest support; the other three need a revised/validated CPU design first.
Freeze the quality non-inferiority criterion and measured compute budget before
that run. Do not infer full-population W8 equivalence from historical W4 fit or
from six adapter fixtures. Dynamic FastV video, DART/SparseVLM, new retention or
score-layer choices remain separate work.

The working mechanism hypothesis is that long prefixes make savings in 26
later layers exceed selector/staging overhead. An alternative is that host
staging and the unpruned prefix dominate. The null is no useful end-to-end
speedup or an unacceptable quality loss; per-phase timings and the later paired
quality evaluation distinguish them. A chunk-local selector is an implementation
error, not support for either hypothesis.

Human review questions before implementation:

1. Why must the entire layer-1 prompt be available before running layer 2?
2. Why do original M-RoPE coordinates and physical KV lengths serve different roles?
3. Why do the two passing W4 backtests fail to certify W8 accuracy or timing?
4. Why can global r50 selection remove every token from the final question frame,
   and what would adding a protection rule change scientifically?
5. Which measured cost or quality outcome would make us stop expanding FastV?

This report and numeric analysis are AI-assisted local review. The user supplied
the GPU-produced evidence; no agent-operated server execution, new inference,
dependency change, commit, push, pull or source-result rewrite occurred.

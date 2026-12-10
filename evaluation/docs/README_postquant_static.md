# Static FastV after W8 quantization: current GPU packet

Prepared locally on 10 December 2026. The user selected **static FastV first**
and authorized one predetermined larger video-subset revision. Dynamic FastV,
DART and SparseVLM are outside this packet. No GPU execution is claimed here.

**Current correction — 10 December independent reference v2:** the returned
`_003` report has zero prepared-feature error and passed native/r100 parity,
but all baseline/pruned full-prefix replays and global selection disagree.
The reference changes query shapes (1,167 versus 512/512/143 below pruning;
627 versus 512/115 above), growing prefixes versus one-token decode and K/V
layout. Those change SDPA/GQA numerical execution. The new independent reference
reconstructs every query's entire K/V prefix directly, without production
decoder/layer forwards, DynamicCache, adapter masks or selector, while preserving
the actual numerical shapes, contiguous K/V, final normalization rows and original M-RoPE/DeepStack.

The explicit `qwen3vl_video_shape_matched_prefix_reconstruction_v2` proof requires
exact global selected IDs, all eight greedy tokens and unchanged `.03/.03`
replay tolerances. Full-prefix comparisons remain saved as nonblocking
`cross_shape_diagnostics`, including their original failures. This changes the
oracle design explicitly; it does not relabel an old report or raise tolerances.
Reader/export require the new proof, full query-shape receipts and matching
reference/runtime selection bitsets. **204 available CPU tests pass**; two tests
require the real pinned harness checkout. CUDA/pretrained correctness and the
individual GPU numerical contributions remain unverified.
[Preserved failure](../../experiments/qat_w8a16_fastv_576_seed42/server_video_reference_failure_20261210_141157.json),
[v2 CPU validation](../../experiments/qat_w8a16_fastv_576_seed42/local_postquant_reference_v2_cpu_validation_20261210.json).

After reviewed synchronization, use the combined command below. It now targets
**`outputs/postquant_static_004`**, preserves all three failed packets, and runs
the corrected video gate before any benchmark dispatch. The parent W8 gate and
image pilot need no repetition. The two-hour video-gate ceiling and selected
72-hour combined ceiling remain; there is no extra diagnostic GPU invocation.

**Historical hold — 10 December, 22:12 SGT user-run failure:** the next gate passes
its first full-retention comparison, then fails the grouped independent
feature/selection/replay check. Its saved numerical results are needed to
distinguish those branches. Do not rerun inference or relax thresholds based
on that grouped exception. The previous retry command below is on hold.
Preserve `_003` and its frozen sources/report; the current local review adds
actual gate-function CPU coverage, explicit six-tensor feature completeness and
branch/step diagnostics. Those improvements alone do not resolve an unidentified
server numerical failure. A fresh source-bound retry target will be prepared
after the existing numerical evidence is reviewed.

**Previous correction — 10 December native SDPA dispatch:** the `_002` gate
reaches fixture 0 with matching eight greedy tokens, but every BF16 logit
comparison fails at the unchanged `.01/.01` tolerance (16.45–59.79% mismatch;
max absolute error .125–.375). See the
[saved numeric excerpt](../../experiments/qat_w8a16_fastv_576_seed42/server_video_noop_failure_20261210_132859.json).
Do not ignore this discrepancy or treat matching tokens as a gate pass.

The adapter's additive causal masks changed SDPA/GQA dispatch relative to the
native decoder. It now uses the pinned Transformers SDPA mask helper at each
layer's physical cache offset: implicit causality on the initial chunk,
boolean offset masks for cached multi-token chunks, and unrestricted past/current
keys for single queries. Independent cache-free/scoring references also match
native unpadded SDPA dispatch. There is no tolerance, precision, packed-linear,
baseline or sampling change. **55 focused CPU tests pass**, including actual
native SDPA dispatch comparisons across real chunk boundaries; additional BF16
random-model CPU traces have bitwise-equal eight-step logits after correction.
[Correction receipt](../../experiments/qat_w8a16_fastv_576_seed42/local_postquant_sdpa_dispatch_fix_cpu_validation_20261210.json).
This confirms a local dispatch bug, not complete causal isolation of the server
drift. A fresh A100 video gate must still establish correctness/performance.

That correction selected **`outputs/postquant_static_003`**; the v2 correction
above supersedes its retry advice. Preserve failed `_001` and `_002`, including
their frozen protocols and diagnostic bundles. The original parent W8 gate and
image pilot are reused after existing identity checks; no repeated image pilot
or separate diagnostic GPU invocation is required. The video gate still blocks
benchmark dispatch on any correctness/performance failure.

**Previous correction — 10 December environment identity:** the child log shows
that `_001` stopped at its initialization environment check before any fixture
generation. Live capability `(8, 0)` was compared directly with the parent's
JSON `[8, 0]`, so matching GPUs were falsely rejected. Shared validation now
normalizes only capability tuple/list representation; GPU name, capability
values and Torch/CUDA/Transformers/Triton versions remain strict. Expected/actual
values and per-field matches are saved, with informative errors for real drift.
**53 focused CPU checks pass**, including worker initialization and actual-drift
rejection by completion reading/export.
[Correction receipt](../../experiments/qat_w8a16_fastv_576_seed42/local_postquant_environment_fix_cpu_validation_20261210.json).
That correction targeted **`outputs/postquant_static_002`** so new source
identities did not overwrite the frozen failed `_001` packet. Synchronize the
updated spec together with the code, preserve `_001` and its diagnostic bundle,
then use the same combined command below. The original parent W8 gate is reused
after its existing checks; the new video gate must pass afresh. Additional live
environment differences cannot be excluded from the pasted exception alone;
the read-only check below compares all saved fields without inference.

**10 December video-policy correction:** the subsequent user run passed all five
harness preflights, then raised `KeyError: 'video_fps'` while preparing its first
fixture. The image-only historical policy has no video sampling field. The new
spec explicitly freezes `video_fps: 2`; policy composition validates the required
image/video settings instead of depending on fields absent from the image pilot.
An integrated CPU regression reaches all six fixture geometries and immutable
protocol/job writes, then checks the actual worker input adapter against those
fixtures using simulated assets. [Correction receipt](../../experiments/qat_w8a16_fastv_576_seed42/local_postquant_video_policy_fix_cpu_validation_20261210.json).
This traceback is still before protocol freezing/GPU dispatch: preserve the
output directory and retry the same launcher after reviewed synchronization.
Synthetic preflight scores printed by the harness are not model accuracy.

**10 December CPU-preflight correction:** the initial user run reached
Video-MMMU Perception and stopped before GPU dispatch. The synthetic empty
answers were parsed as `API Error` and excluded by the exact pinned scorer;
the scalar check correctly refused those missing scores. Preflight now supplies
fixed nonempty `A` responses, independent of targets, and discards their scores.
Real missing/invalid scores remain errors. Thirty focused CPU checks pass,
including the pinned parser/aggregate regression with a simulated harness API.
See [the correction receipt](../../experiments/qat_w8a16_fastv_576_seed42/local_postquant_preflight_fix_cpu_validation_20261210.json).
After synchronizing the correction, retry the same combined command below.
The reported failure precedes protocol freezing, gate creation and CUDA inference;
do not delete the output folder, bypass guards or reinstall packages for it.

From `reproduction/GRACE`, after reviewing/synchronizing the implementation,
the combined gate and benchmark command is:

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_postquant_static.sh run --budget-hours 72
```

The supplied user-run commands select a **72-hour wall ceiling**. This is not
a measured W8 runtime estimate. Historical W4 model time for the paired revised video sample is
52.03 hours, excluding profiles, I/O and all images. Packed W8 may differ
substantially. A smaller explicit budget is supported: the controller stops
before a cell whose planning allowance exceeds the time left, exports evidence,
and verifies/reuses completed cells on a later manual invocation. A timeout
inside a cell leaves a failed/incomplete attempt requiring review, without an
automatic rerun. Do not delete markers or edit old protocols to resume.

The launcher defaults to GPU 0 and `--video-subsets revised`; `GPU=2` selects a
different physical GPU. It inherits the active Conda environment and its working
`LD_PRELOAD` activation hook. No install, checkpoint conversion or dependency
upgrade is needed. Keep the pinned `grace` environment, exact reviewed packed-W8
checkpoint and original BF16 v3 report on the server. The report is found by
its exact SHA256 in the experiment's `outputs/` tree; if moved, append
`--gate /path/to/original/report.json`.

## Check the existing environment records without inference

After synchronizing the correction, the existing failed report can confirm
whether its six saved device/runtime values match the parent. From GRACE root:

```bash
python - <<'PY'
import json
from pathlib import Path
from evaluation.protocols.video_fastv_contract import require_environment
attempt = Path('experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_static_001/video_gate/attempt_20261210T102848_909244Z')
job = json.loads((attempt / 'job.json').read_text())
failed = json.loads((attempt / 'report.json').read_text())
parent = json.loads(Path(job['parent_gate']).read_text())
print(json.dumps(require_environment(failed['environment'], parent['environment']), indent=2))
PY
```

`status: passed` here means only that the saved environment fields agree. It
does not change the failed report or pass the video gate. A real difference
raises an error naming the field and expected/actual values; review it before
another GPU attempt. This command reads files only and imports no tensor library.

Two useful alternatives use the **same frozen packet**, without repeating a
pilot or consuming CUDA during preflight:

```bash
# Local numeric plan; no model/data assets or CUDA inference needed.
bash experiments/qat_w8a16_fastv_576_seed42/run_postquant_static.sh plan
# Server asset/environment/geometry preparation; no CUDA inference.
bash experiments/qat_w8a16_fastv_576_seed42/run_postquant_static.sh check
```

For a shorter first engineering run, use the launcher with `gate` in place of
`run --budget-hours 72`. That bounds the packet to two wall hours including CPU
setup, exports one diagnostic bundle, and schedules no benchmark cells. A later
`run` reuses this gate only when every source/model/precision/fixture binding
still matches. The combined `run` command is available to avoid an intermediate
transfer: it runs that same gate first, then dispatches the full paired matrix
only if correctness passes and the medium-video fixed-output probe has median
speedup >1 and every paired repeat >1. Otherwise it stops for result review and
exports the evidence. A correctness pass is distinct from this performance
rule and from scientific quality acceptance.

## Frozen comparisons

The checkpoint is frozen CE-only LoRA-QAT W8A16, using actual packed W8 LLM
linears, BF16 activations/vision/head, SDPA, seed 42, batch one and greedy
generation capped at 256 tokens. FP16 remains disabled. Original arithmetic
v3 validation is retained; none of the ten gate-critical files changed for
this packet. The image pilot's earlier results remain historical evidence.
The new adapter has a separate source-bound video gate.

There are 24 cells: seven image and five video suites, each with a deployed W8
no-pruning control and static FastV r50. FastV scores at zero-based layer 1,
preserves all text, retains `max(1, round(N * .5))` visual tokens, restores
original order, and prunes before layer 2. It selects **once globally across
the whole clip**, including disjoint timestamp/frame spans. It adds no temporal
floor or special protection for Adaptation's question frame.

Images cover all supported single-image rows, including complete MMBench
rotations. ScienceQA text-only rows, HallusionBench rows without images and
MMMU rows requiring multiple images are excluded under the existing adapter
contract. This is not an unrestricted native MMMU score. CPU preflight prints
the exact included/excluded counts before GPU work. Controls are freshly paired
with these populations; pilot controls or old W4 results cannot substitute.

Videos retain full duration at 2 fps, VideoMME short/medium only, and the
existing shared per-clip spatial adaptation to fit original prompt + 256 output
reserve within 131,072 tokens. Geometry is chosen before FastV and is independent
of retention. Pairing verifies prompt/question/geometry identities. It preserves
original three-axis M-RoPE and aligned DeepStack features, host-stages video
pixels and decoder features, uses 512-token prefill chunks, and keeps full GPU
KV with distinct per-layer physical lengths. It performs no KV eviction.

| Video suite | Questions per arm | Historical accuracy relative error | Historical model-time relative error |
| --- | ---: | ---: | ---: |
| TempCompass | 600 | −2.284% | −0.316% |
| VideoMME short/medium | 100 | +0.813% | +0.401% |
| Video-MMMU Perception | 270 | −1.943% | +0.072% |
| Video-MMMU Comprehension | 285 | +1.229% | +0.105% |
| Video-MMMU Adaptation | 50 | +2.963% | +1.627% |

All five point backtests meet the existing 5% rule. This is **1,305 questions
per arm / 2,610 scored video requests**. The original two passing manifests are
unchanged. The three revised samples use seed-42 metadata/workload strata and
question sampling without replacement; multiple questions per video are allowed,
with known inclusion weights. Counts/seed were fixed before evaluating the
revision, with no search over favorable outcomes. The failed original tests
remain preserved. [Revision receipt](../../experiments/qat_w8a16_fastv_576_seed42/postquant_video_subset_revision_20261210.json)
records manifests and conditional uncertainty estimates.

These are historical W4 backtests, not independent held-out validation or proof
that W8/FastV population accuracy or request time is within 5%. The original
video-cluster uncertainty estimates have thin-stratum limitations. Revised
question-design intervals use finite-population stratum variance; neither is
a confidence interval for model generalization. Returned W8 outcomes require
human review.

## What the engineering gate checks

Six fixtures from the reviewed design cover small TempCompass, VideoMME short
and medium, Perception/Comprehension sharing a video, and the largest Adaptation
clip. It checks canonical chunked no-pruning versus new r100 logits and eight
greedy tokens, exact global selection against independent shape-matched prefix
reconstruction, independent eight-step teacher-forced replay, streamed/native vision and all DeepStack
levels, all 196 real packed linears against FP32 oracles at 512/ragged/decode
shapes, exact layer budgets and multi-token cache growth. It checks the parent
gate's hardware/runtime contract and peak memory (at most 36 GiB allocated or
90% of device memory, whichever is smaller).

Uninstrumented runtime probes follow correctness: one warmup and three
alternating paired fixed-32 repeats on small and medium fixtures. The gate has
34 generation passes / 656 generated tokens, plus two small shape-matched
layer-major replays (one per path, eight logit evaluations each), 16 small
full-prefix diagnostic forwards and one small native-vision reference.
Reference work stays outside runtime profiles. Those checks run once; passed,
matching evidence is reused. Full benchmark profiles use the first three frozen
questions per cell, one warmup and three fixed-32 repeats per question. They are
separate from scored generation and excluded from request-latency estimates.

`comparison.md` and `comparison.json` report task-score deltas, actual model
time including encoding/staging/selection/prefill/decode, equal-output profile
speedup, output lengths/cutoffs and video inclusion-weighted population estimates
for accuracy/model/request time. Request time additionally includes I/O,
preprocessing and response decoding, excluding model load and profiling overhead.
Every video request records numeric correctness, packing calls, selected IDs as
lossless bitsets, per-temporal-group retention, cache lengths/bytes, peak GPU
memory and worker peak host RSS. Shorter answers can reduce actual latency;
fixed-output profiles help distinguish that effect. No automatic quality or
deployment pass is assigned.

Before any CUDA inference, server preflight also drives all selected video
questions through the actual pinned harness using fixed nonempty CPU answers. It checks
request order/prompt hashes and native/scalar scorer agreement. These synthetic
answers are discarded and never treated as model scores. This covers a local
validation limitation: the pinned lmms-eval checkout and server assets are absent
on the coding machine, so their two existing integration tests cannot run here.

## One result handoff

Each invocation preserves its raw attempts under
`experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_static_004/` and prints
`RETURN THIS ENTIRE BUNDLE: reports/run_audits/...`. Success, gate failure and
budget stop all attempt collection. Keep the GPU job in a persistent terminal;
the controller terminates only its own worker process group on timeout/interrupt.
Incomplete or failed attempts require review before any rerun. No other GPU
process is stopped and no failed scientific gate is relabeled.

If collection needs repeating, inference is unnecessary:

```bash
python evaluation/audits/export_run_audit.py experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_static_004
# On the receiving local machine, using the printed bundle path:
python evaluation/audits/export_run_audit.py verify reports/run_audits/PRINTED_BUNDLE_NAME
```

The collector verifies every completion-listed raw hash on the server and
retains all curated numeric telemetry in lossless gzip shards. It keeps a
failed gate/partial matrix diagnostic rather than inventing completion. Default
limits for this new packet are 5 MiB/file and 48 MiB total; oversized evidence fails without
truncation. If needed, review the size/confidentiality and explicitly use
`python evaluation/audits/export_postquant_static.py export OUTPUT_FOLDER --max-total-mib N`.
The dedicated exporter also accepts `--gate PATH` for an externally moved parent.
The larger total bound accommodates the revised sample's mandatory lossless
selection receipts (about 20.33 MiB of two uncompressed selection bitsets before
other telemetry, using historical workloads clipped at the decoder cap).
Historical collectors keep their existing 20 MiB limit; no evidence is omitted.
Verification checks transferred payload bytes; absent weights/data/raw predictions
are not independently verified or rescored locally.

Review the entire bundle for confidentiality/redistribution before staging exact
paths. Follow [the existing child-first synchronization handoff](README_run_audit_handoff.md)
with explicit commit/synchronization approval. No automatic Git operations,
server execution or extra GPU experiment is part of this implementation.

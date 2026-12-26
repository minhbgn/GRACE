# EXP-025 · W8A8 from released BF16 SFT

**Local implementation, 25 December 2026.** Start with direct RTN (A8). B8 consumes separately reviewed calibration statistics. Accuracy, calibration data access, GPU launch, synchronization and training remain separate decisions. The [original handoff](../../experiments/native_ptq/exp025_handoff_20261225.md) and earlier experiment sources remain unchanged.

## Scope and arithmetic

The [plan](../../experiments/native_ptq/study.py) verifies the 11-stage EXP-024 bundle and pins its optimized W8A16 settings, video defaults, preflight identities and probe geometry. BF16 and PTQ both load the released Qwen3-VL-2B-GRACE-BF16 SFT. The trained W8A16 control retains its original learned sidecar and gate. Only its runtime role transfers. New PTQ projections have separate arithmetic and dispatch checks.

[Arithmetic](../../experiments/native_ptq/arithmetic.py) uses symmetric ±127 signed bytes, FP32 absmax/127 per output weight row and per activation token, 1e−30 scale floor, unit scale for zero rows and nearest rounding with ties away from zero. The [kernel](../../experiments/native_ptq/kernels.py) takes contiguous [M,K] activations and [N,K] weights. Mask unused M rows. All K widths divide by 64 and every N divides by the selected tile. Compute the full dot in INT32, cast once, apply weight scale then token scale then optional bias in FP32 and write BF16. The largest possible magnitude is 99,096,576. The independent CPU reference uses INT64 and CUDA reference uses exact integer-valued FP64 products and sums. The latter is diagnostic only.

[PTQ installation](../../experiments/native_ptq/backend.py) packs once in memory per attempt and hashes the private buffers. Reuse only identical, unchanged inputs in Q/K/V or gate/up order. Release after the group and clear on interruption. The same signed integer kernel covers 512 rows, every tail and single-token decode. Each decoder invocation requires 196 projections and 112 conversions, checked by category. Reject alternate precision and missing dispatch. Full retention includes BF16 vision, merger, SDPA, KV and LM head. Keep 5% retention separate.

A4 has an independent numerical reference and signed low-nibble-first packing with zero padding. Native signed INT4 operand multiplication requires a separate backend review. Triton 3.1 ordinary dot products cannot admit that arm. The planner records this limitation. No INT8 expansion, AWQ or simulation is reported as native W4A4.

## Local validation

From GRACE root with a CPU Torch environment, use

```bash
python -B -m unittest evaluation.tests.test_native_ptq evaluation.tests.test_exp025 \
  evaluation.tests.test_exp024 evaluation.tests.test_packed_w8_speed evaluation.tests.test_video_pipeline
python -B -m experiments.native_ptq.run plan
```

Optional local Triton 3.7.1 checks use

```bash
python -B -m experiments.native_ptq.compile_sm80
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m evaluation.tests.check_exp025_tiles
```

Local tests passed on CPU with cached Triton 3.7.1. Offline compilation checked signed PTX and disassembled IMMA on 32 shape/tile/bias variants and compiled two activation widths. Interpreter checks covered 48 tile/row combinations using software arithmetic. The server uses Triton 3.1.0. No A100 execution is certified by these checks.

## Manual packet for later approval

Use the existing offline GRACE environment on the asset machine only after source review, authorized commits and synchronization, and separate GPU approval. Keep the checkout stable. Preserve the EXP-024 assets, environment and policy. Default paths under `models/` are `Qwen3-VL-2B-GRACE-BF16` and `Qwen3-VL-2B-LoRA-QAT-W8A16`. The existing `BASE_MODEL_DIR` and `QAT_W8_MODEL_DIR` overrides work. Pin Python 3.11.18, Torch 2.5.1+cu121, CUDA 12.1, Transformers 5.9.0, Triton 3.1.0 and one A100-SXM4-40GB. Plan with six assigned CPU cores and more than 52 GiB available host and cgroup memory.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
module=experiments.native_ptq.run
python -B -m "$module" plan
```

For A8 require `exp025_rtn_w8a8_v1`, no calibration, B+C2+D, four configurations per shape, no scoring, two reversed rounds and the reviewed digest below. Earlier method means printed by the shared preflight are historical. Stop on any mismatch. Set `GPU_INDEX` to the approved idle physical index before the manual command. The 90-minute limit is a proposed ceiling for this pilot. It includes approximately 10 minutes for setup, 15 for the screen, 10 for gates, 40 for rounds and 15 contingency. Re-estimate after the first measured stage.

```bash
run=exp025_a8_$(date -u +%Y%m%dT%H%M%SZ)
digest=190c29189a180aac93b0146f945ade24dcf1a6c43302d0ebb6950aedcebe7b83
python -B -u -m "$module" run --name "$run" --gpu "${GPU_INDEX:?select approved idle GPU}" \
  --minutes 90 --digest "$digest"
```

Use Ctrl+C in the foreground to stop. The supervisor cancels its worker, preserves partial evidence and attempts export. No resume or automatic retries. Stop on ownership changes, malformed inputs, arithmetic drift, unavailable native path, invalid cache history, nonfinite output or memory pressure. Allocation is capped at the lower of 36 GiB and 90% of device capacity. Preserve the existing 90% device and 48 GiB host guards. A hard kill may leave private evidence only.

## What the run measures

1. Capture four real BF16 projection inputs from the first layer of TempCompass 0. On identical inputs time all seven calls for one decoder layer and multiply the group median by 28. Five warmups, seven batches of 20 calls per timing. Include dynamic conversion, dot, scales, bias and BF16 writes. Keep component medians separate. Compare independent and shared conversion. Test the ten recorded tails and decode separately. Select the lowest valid full-call median per shape from the four configurations. Require signed SM80 PTX and record binary hashes. Verify four conversion and seven GEMM launches with an untimed CUDA profile. Full input/weight scales, packing, matched controls and profiler work stay outside natural timing except for the required dynamic operations.
2. Stop video timing if any shape lacks a valid configuration or the shared 512-row estimate is at least the optimized W8A16 control. Failed arithmetic or kernel proof aborts. A recorded screen stop still requires EXP-025V.
3. If eligible, verify two generated steps against the independent FP64 projection reference on TempCompass 0 across the full decoder, and against independent conversion on VideoMME 14. Require equal feature tensors, positions, masks, emitted IDs, cache history and logits. BF16 disagreement is a quality question. Do not score the timing probes.
4. Run fresh BF16, optimized W8A16 and PTQ, then reverse. Batch one, seed 42, 2 fps, adaptive 576 visual tokens per group, one vision group, two Decord threads, GPU features, within-suite lookahead, 512-position chunks and greedy output with 256 positions reserved. Natural cases are TempCompass 0/1/4/10/13/15, VideoMME 14/23/39 and Video-MMMU comprehension 172. Include preparation, waits, generation, text decode and drain. Separate fixed-32 probes on TempCompass 0 and VideoMME 14. Exclude setup, loading, calibration, tuning and profiling. The PTQ adapter uses the frozen dense generation and queue primitives with its own worker contract. The historical video adapter still requires its original control identities.
5. Report projection cost, each suite's decoder prefill ratio, request throughput, timing components, peak allocated and reserved memory and output lengths. Require ≥1.02× throughput over both controls and ≥1 GiB lower allocation than BF16 on 172 in each order. Changed lengths are inconclusive. This is a pilot on ten requests.

## B8 after separate calibration review

The [B8 module](../../experiments/native_ptq/calibration.py) exposes a hook context for a future approved, unpadded batch-one calibration driver. It has no dataset loader. The proposed private JSON contains `bf16` (the frozen model identity), `preprocessing` (digest), `seed` 42, `images` and `videos` (64 unique SHA-256 media identities each), `excluded` (complete development and held-out media hashes) and `maxima` (56 × 2,048 numeric channel maxima, input then post-attention norm for each layer). The collector returns maxima tensors in this order. Verify the sampling ledger, processed count, source identities and exclusion list against the approved manifests on the asset machine. Validation checks supplied identities and overlap, and cannot authenticate missing source data. No media or statistics are included with this implementation.

The transform uses alpha 0.5, clamps the channel weight maximum and final factor to at least 1e−5, divides each RMSNorm weight by the shared factor and multiplies every matching Q/K/V or gate/up input column by it. Check FP32 inverse equivalence before BF16 casting. O and down projections remain RTN. These choices adapt the LightCompress design. Review BF16 transform error separately before scoring. Preview with `python -B -m experiments.native_ptq.run plan --calibration "$APPROVED_STATS"`. This produces a separate SQ contract and digest. A B8 run needs its own reviewed digest, budget, fresh name and the same statistics argument. Never reuse the A8 digest or infer that offline smoothing will fix slow execution.

## Evidence

A fresh private folder under `experiments/native_ptq/outputs/` holds attempt metadata and local caches. The controller exports one timestamped bundle per attempt under `reports/native_ptq/` and verifies it. Expect one screen stage on a normal early stop or nine stages on complete timing. Recompute the decisions and summary locally using the actual bundle path printed by the controller.

```bash
python -B -m experiments.native_ptq.run verify "$BUNDLE"
# Only if export was interrupted and result.json exists
python -B -m experiments.native_ptq.run export "$run"
```

Preserve incomplete attempts. Never stage private outputs, prompts, predictions, logs, models, calibration data or caches. Review every generated file for confidentiality before authorized transfer. Verification checks transferred numeric payloads, source bindings and deterministic decisions. It cannot rehash absent model or video files. See the [joint decision protocol](../../../../plans/exp025_comparison_20261225.md) before any accuracy or training recommendation.

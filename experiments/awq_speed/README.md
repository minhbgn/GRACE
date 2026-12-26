# EXP-023B and EXP-024B · Does the GRACE deployment path beat BF16?

**25 December 2026 · [A100 results and local review](review_20261225.md).** All eight stages verified. The fused release saved 1.94 GiB and trailed BF16 throughput by 11.29% on natural generation. Continue to EXP-025 design review. These are independent follow-ups to [EXP-023](../packed_w8_speed/review_20261224.md) and [EXP-024](../../reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md). Existing evidence stays unchanged.

## What the upstream comparison established

**Our local W4 already uses GRACE’s AWQ packing. Our W8 uses a separate representation.** The [release card](https://huggingface.co/ForeverBlue/Qwen3-VL-2B-GRACE-W4G128-AWQ) identifies a weight-only INT4 deployment checkpoint. The [GRACE deployment guide](https://github.com/ForeverBlue816/GRACE#-deployment--int4--awq-inference) describes packing the trained QAT weights and group scales. There is no new activation-aware calibration in this conversion.

| Path | Weight representation | Inference |
|---|---|---|
| [Local W8A16](../../evaluation/protocols/qat_w8_runtime.py) | Signed INT8, FP32 scales per 128 inputs and output channel | [Optimized prefill](../packed_w8_speed/kernel.py) restores BF16 weights in each tile. |
| [Local W4A16](../../evaluation/protocols/token_reduction_runtime.py) | GRACE AWQ, eight 4-bit codes per INT32 word, FP16 group scales, zero point 8 | [Triton](../../evaluation/protocols/int4_gemm.py) unpacks in tiles, uses FP16 multiplies and FP32 accumulation. |
| [Released W4G128-AWQ](https://huggingface.co/ForeverBlue/Qwen3-VL-2B-GRACE-W4G128-AWQ) | The same layout, different trained checkpoint | The GRACE loader rebuilds the packed layers. The official forward uses fused CUDA on the tested row counts if available. |

The local files matched the upstream GitHub blobs checked on 25 December. The [converter](https://github.com/ForeverBlue816/GRACE/blob/main/qwen-vl-finetune/qwenvl/quantize/qat_to_awq.py) (`bdcc1502`) shifts signed codes by 8 and packs columns in order 0, 2, 4, 6, 1, 3, 5, 7. Scales can round when stored in FP16. The [linear layer](https://github.com/ForeverBlue816/GRACE/blob/main/qwen-vl-finetune/qwenvl/quantize/awq_linear.py) (`b45c0b38`) accepts only 4 bits. The [loader](https://github.com/ForeverBlue816/GRACE/blob/main/qwen-vl-finetune/scripts/deploy_awq_qwen.py) (`f8539406`) reads the module manifest and packed tensors. Plain Transformers loading alone is insufficient. Applying this INT4 converter to W8 would change the quantizer and discard weight information.

Half as many code bytes as W8 may benefit bandwidth-limited work. Unpacking, scale loads, activation conversion and kernel launch costs still matter. Long prefill can favor dense BF16. Vision and preprocessing also limit end-to-end gains. The earlier 0.96× result concerned W8A16 with masked tails. The W8A8 screen stopped before video timing. Neither supplies a speed for the released W4.

## What the single launch measures

| Arm | Checkpoint | Projection backend | Comparison |
|---|---|---|---|
| `bf16` | Released GRACE BF16 SFT | Dense BF16 | Fresh control |
| `local_triton` | Our step-256 CE-only LoRA-QAT W4G128 from released SFT | Existing local Triton | Current local deployment |
| `release_cuda` | Authors’ packed W4 | Authors’ original forward with `awq_ext` | Deployment decision versus BF16 |
| `release_triton` | Same authors’ packed W4 | Local Triton | Isolate the kernel using identical packed buffers |

**EXP-023B checks the packing and times the projections.** Before each W4 timing arm, validate all 196 decoder projections. Check exact recovered codes on local conversion, hash the complete packed buffers before and after timing and compare them across orders and across release backends. The local private cache is unique to the attempt. Both release arms call `load_packed_awq_qwen`. The fused arm counts successful `gemm_forward_cuda` calls and rejects runtime fallback, including PyTorch dequantization. The original implementation switches to dense multiplication at 1,024 rows. Our chunks never exceed 512.

Use identical seeded synthetic BF16 inputs, one real layer per projection shape, M of 1, 67 and 512, five warmups and seven CUDA event batches of 20 calls. Compare the BF16 output to independently unpacked FP16 weights multiplied in FP32. Require relative L2 error at most 0.02 as a gross arithmetic check. Weight medians by the actual 56, 56, 56 and 28 calls. The screen cannot certify accuracy or predict a video speedup on its own.

**EXP-024B times the three models.** Run the four arms in forward and reverse order, reloading and warming each arm. Hold B+C2+D, seed 42, batch one, BF16 SDPA, 2 fps, adaptive 576 visual tokens per group, 512-position chunks, full retention, common released BF16 processor, greedy generation and cache policy fixed. Run TempCompass 0, 1, 4, 10, 13, 15 then VideoMME 14. Reset the queue per suite. Repeat the seven requests separately with exactly 32 generated tokens. Natural generation ends at EOS or 256 tokens. Neither answers nor KV caches are reused.

Time each suite from fresh preparation through queue drain, including transfer, inference and text decoding. Exclude loading, conversion, compilation, witnesses, diagnostics and warmup. Record per-request input witnesses outside timing, sampling and token checks, output lengths, hashed generation/cache traces, vision, prefill, decode, model, CPU and wait time, final KV bytes, dispatch counts and allocated/reserved peaks. These seven requests are a short pilot. The memory peak and wall times are not interchangeable with the earlier ten-request windows including Video-MMMU 172. No W8 arm, scoring, training, pruning or r5.

## Manual A100 handoff

Use the approved asset machine after review and synchronization. The runner never contacts the Hub. It uses the existing EXP-024 environment and private assets including the original W8 and feature gates for frozen fixture validation. The default local W4 directory is [the original experiment mapping](../qat_int4_token_reduction_576_seed42/experiment.json). Set `QAT_W4_MODEL_DIR` only for a relocated copy of that complete export. Existing `BASE_MODEL_DIR` and `QAT_W8_MODEL_DIR` overrides remain available.

The release pin comes from the [previous Hub inventory](../constrained_32k_b128_p100352_t2048_seed42/implementation_and_next_steps.md#bf16-provenance-correction-and-saved-quantization-scales). It is a historical revision, without a claim that it is the latest. If absent, stage it once in the approved server HF cache where network access is permitted. Keep that same cache for the offline check and launch. Skip this download for a complete cached revision.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
HF_HUB_OFFLINE=0 python -B -c 'from huggingface_hub import snapshot_download
from experiments.awq_speed.study import REPO, REV
print(snapshot_download(REPO, revision=REV))'
```

Stage the whole pinned snapshot, including `.gitattributes` and `README.md`. An earlier filter omitted both files and blocked offline validation. For a previously reported digest mismatch, verify the cache against the Hub on the approved network before retrying. Stop if verification reports mismatched files.

```bash
HF_HUB_OFFLINE=0 hf cache verify ForeverBlue/Qwen3-VL-2B-GRACE-W4G128-AWQ \
  --revision 2a4cde13a84962f0fe17861057a86746652524e0
```

The offline check hashes the actual weight bytes. For symlinked snapshots it compares the hash to the repository blob name in the first link. The [shared Hub cache](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/utils/_shared_blobs.py) can add a second link to a file named by its Xet hash. The previous check followed both links and could reject valid weights. The updated worker changes both plan digests below.

Preview and check the assets with CUDA hidden. The [previous W4 environment](../qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_README.md) lacked the optional extension. The fused check requires importable `awq_ext` with its GEMM entry point. Only actual kernel launches validate CUDA compatibility. Do not change the pinned Torch environment in place.

```bash
module=experiments.awq_speed.run
backend=fused
digest=391a5c21d9f5cdc1f90b0af041e1c0b8bfc3e2504026c7ebe9ce22689153e573
python -B -m "$module" check --backend "$backend"
```

If the extension is missing, the **optional Triton-only comparison** runs all three checkpoints, leaving the fused decision open. Use this block instead of the fused settings only for that narrower question. Other check failures need diagnosis.

```bash
backend=triton
digest=7e3622395ea52e692158e62f72db871830865e15d8f5c572271ca3e77c097fa0
python -B -m "$module" check --backend "$backend"
```

Launch **one** selected variant after a successful check, a matching digest and approval for the manual run. Expect `grace_awq_w4_video_v1`, B+C2+D and two reversed orders. Any means printed before the plan are historical controls. Use one idle A100-SXM4-40GB by physical index, six available CPU cores and over 52 GiB available host and cgroup memory. GPU 2 is an example. The supervisor enforces a 90-minute maximum, 48 GiB worker host peak, at most 36 GiB or 90% device allocation, GPU ownership and device pressure checks. No resume or automatic retry.

```bash
gpu=2
run=awq_w4_$(date -u +%Y%m%dT%H%M%SZ)
python -B -u -m "$module" run --backend "$backend" --digest "$digest" \
  --name "$run" --gpu "$gpu" --minutes 90
```

The final line identifies a fresh `reports/awq_speed/NAME_TIMESTAMP/` bundle. Read `summary.md` first. Verify the printed folder on both machines. Expect eight stages for fused or six for Triton only. If export alone failed and the private result exists, use `python -B -m "$module" export "$run"` to create a fresh bundle.

```bash
python -B -m "$module" verify reports/awq_speed/NAME_TIMESTAMP
```

Keep `experiments/awq_speed/outputs/`, checkpoints, cache, media and raw logs private. Review the manifest, summary and numbered stages for confidentiality before any separately approved synchronization. Verification recomputes decisions and checks payloads against the sources. It cannot verify absent server assets independently.

## Decision before EXP-025

Use BF16 seconds divided by candidate seconds for equal request counts in each order. Above one means the candidate is faster. Require repeatable within-arm generation/cache hashes, equal natural output lengths per request against BF16 and consistent directions across natural and fixed-32 runs.

- **Fused release below 1.00× in both orders and both modes** — continue to [EXP-025](../native_ptq/exp025_handoff_20261225.md). This conclusion applies to the measured workload.
- **Fused release at or above 1.00× throughout** — review the runtime first. If CUDA beats Triton on identical release weights, prioritize testing that backend on our local W4. If both release arms perform alike, examine checkpoint, timing and generation differences. The common layout already rules out a different packing format as the explanation.
- **Mixed results, changed lengths, failed gates or no fused timing** — keep the decision open. A small two-order difference warrants confirmation before changing deployment. The report flags the separate engineering target of ≥1.02× natural throughput with lower peak allocation and equal lengths in both orders.

## Local validation

From GRACE root, the CPU tests use tiny synthetic tensors and simulated timing records. Both plan commands require the existing evidence bundles. Neither command runs a model.

```bash
TRITON_INTERPRET=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest -v \
  evaluation.tests.test_awq_speed evaluation.tests.test_video_pipeline
python -B -m experiments.awq_speed.run plan --backend fused
python -B -m experiments.awq_speed.run plan --backend triton
```

15 tests passed on Python 3.12, Torch 2.14.1+cpu and Triton 3.7.1. The official converter, local loader and cache reload produced identical weights, scales and zero points on a synthetic two-group layer covering all 16 codes. The interpreted Triton kernel matched the reference exactly at all three row counts on a synthetic 256×64 projection. The CPU tests also cover fallback rejection, ordered requests, replay, tampering and incomplete attempts. No released weights, GPU kernels or real throughput were tested locally.

After the cache fix, both plan previews and all 16 CPU tests passed. The added test checks direct and shared blob storage and rejects modified weight bytes.

On 25 December the user ran `hf cache verify` with huggingface_hub 1.33.0 on the server. All 10 files at the pinned revision matched the Hub checksums. The user subsequently reported a successful offline asset check before the completed fused run.

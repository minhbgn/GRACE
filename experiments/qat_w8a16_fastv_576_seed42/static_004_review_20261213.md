# Static FastV 004 review and decision for the next GPU checks

13 December 2026 · Frozen CE-only LoRA-QAT W8A16 · Approach A1

**Advance to bounded single-image GPU correctness checks and a matched smoke after budget approval.** Keep the completed static comparison as evidence. Static r50 is a poor general image default. All seven scores fell, and the aggregate timing benefit depends on one large suite. Long video shows an encouraging speed and memory result with uncertain quality. Hold broad sweeps, deployment claims and video runs of the new methods.

[Current proposed commands](#proposed-server-packet) · [Returned audit](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/README.md) · [Per-layer tables](../../reports/method_comparisons/static_004_20261213/comparison.md) · [Detailed comparison and per-suite bins](../../reports/method_comparisons/static_004_20261213/comparison.json)

## Execution and evidence

- Local verification passed for 190 payloads. Manifest SHA-256 is `47b3b891325159c63d71376630a89986eafbbe1d92907af86722d667302f6520`. The [audit](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/audit.json) reports 24/24 complete, with original completion hashes checked on export. All 12 pairs match on recorded sample identity or ordered question hashes, geometry and policy. The bundle omits raw predictions and original model/data bytes. Local checks cannot independently rescore or rehash those assets.
- All 49 frozen source hashes match the export receipt and GRACE tree `9d9d6b9`. This is a source match, with no claim about run-time Git dirt. Review at Distillation `be8af7a`, GRACE `eb2482f`, LLMC `b765ab1` found one later change among the 49 files, the matrix runner adding DART/SparseVLM support. All ten parent gate sources still match. Keep old protocols immutable and use fresh outputs.
- Recorded model SHA-256 `c92254b89cc5100be253dd9d40a5aa7e307dc8d19f143576e1866e72ed5fe366`, sidecar `8299e8becf7999ac30c827265c58d63b1af357620a374c64023f63487d757819`. The relocated SFT initialization hashes agree at step 256. See [model provenance](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/model_provenance.json) and [protocol with sample identities](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/protocol.json).
- GPU 0, gate hardware NVIDIA A100-SXM4-40GB, Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0. Seed 42, packed signed INT8, BF16 only, SDPA, greedy generation capped at 256. Image pixels 4,096–589,824. Video uses 2 fps, adaptive spatial sizing and 512-token prefill chunks. Baseline and method use the same weights. Static scores at zero-based layer 1 and compacts before layer 2.
- The [v3 parent gate](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/parent_gate.json) passed arithmetic and adapter checks, with 196 modules and 1,764 real calls. All 24 runtimes report exact export reconstruction. Packed versus dense full-model logits still exceed the diagnostic tolerance (RMS 0.06727). This does not block comparisons within packed W8 under v3. Dense-versus-packed quality remains unmeasured.
- The [video gate](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/video_gate/attempt_20261210T145052_405119Z/report.json) passed six native/full-retention fixtures. The independent shape-matched v2 reference passed six feature comparisons, exact selection and both eight-step replays on the small fixture. The medium fixed-output probe gave 1.512×, 1.540× and 1.507×. The cross-shape selection still differs under the documented nonblocking diagnostic. Earlier failed packets remain failed.
- The CPU comparison read 173,480,956 decompressed bytes under an explicit 192 MiB limit. The two readers and proposed plan came from a temporary copy of saved GRACE work `3ad5952` without applying the stash. See [source hashes](../../reports/method_comparisons/static_004_20261213/snapshot.json). All 56,600 scored requests showed positive packed W8 calls and zero INT4 calls. Independent checks found the full visual count in layers 0–1 and the rounded half-count in layers 2–27 for every FastV request, one selection, ordered unique image selections, valid video bitset hashes/counts, matching temporal totals and expected lengths for all 64,927 recorded cache steps. Baseline image KV bytes are absent. Cached video work is derived from layer counts, text length and generated length, including all but the last generated token. Decoder rows exclude vision and selector computation.
- The exporter leaves `quality_pass` and `deployment_validated` false by design. The [two comparison screens](../../reports/method_comparisons/static_004_20261213/plan.json) were proposals made during the run. Both would reject this image setting. Even the proposed 1 pp loss allowance is exceeded on every suite. Neither proposal is an approved acceptance rule.

## Image results

All supported single-image rows, 26,995 requests per arm. Scores are the recorded local task metrics in percent. Δ is FastV minus control in percentage points. Ratios divide control time by FastV time. Actual model time includes vision, selection, prefill and decode, excluding preprocessing and model load. Fixed-32 uses only the first three questions per cell, one warmup and three timed repeats per question. The profiles are diagnostics with limited coverage. Peak is the maximum allocated GPU memory during scored requests in GiB.

| Suite | Rows | W8 | FastV | Δ pp | Actual | Fixed-32 | Peak W8 → FastV | Cap hits W8 → FastV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HallusionBench | 951 | 66.77 | 64.88 | −1.89 | 1.119× | 1.043× | 2.82 → 2.81 | 0 → 0 |
| MMBench | 4,329 | 90.64 | 87.03 | −3.61 | 0.955× | 1.058× | 2.79 → 2.79 | 0 → 0 |
| ScienceQA | 2,017 | 87.65 | 85.03 | −2.63 | 0.904× | 1.004× | 2.80 → 2.79 | 1 → 3 |
| AI2D | 3,088 | 81.74 | 78.69 | −3.04 | 1.063× | 1.104× | 2.83 → 2.81 | 0 → 0 |
| MMMU | 877 | 72.18 | 70.24 | −1.94 | 1.043× | 0.991× | 2.89 → 2.86 | 0 → 0 |
| SEED-Bench image | 14,233 | 75.54 | 72.68 | −2.87 | 1.212× | 1.078× | 2.83 → 2.81 | 0 → 0 |
| MMStar | 1,500 | 69.60 | 63.40 | −6.20 | 1.021× | 1.023× | 2.85 → 2.81 | 0 → 0 |

MMBench uses 1,164 circular groups. Of those, 65 changed from correct to incorrect and 23 improved. ScienceQA recorded one versus three unresolved parses and the same numbers of cap hits. Flag it as inconclusive under the experiment rule. Even a four-row sensitivity bound is only 0.20 pp there. The other six suite losses stand independently. No pooled score or per-bin quality inference is warranted.

**What drove latency?** Across the observed image mix, summed model time fell from 4,895.6 to 4,422.9 s (1.107×) while decoder rows fell 39.8%. SEED-Bench image alone saved 494.4 s. The other six together took 2,067.2 → 2,088.8 s (0.990×). Mean prefill fell 103.0 → 83.9 ms, decode rose 51.4 → 52.6 ms and vision stayed near 26.5 ms. Selection averaged 1.67 ms inside prefill. Subtracting that timer would still leave negative decoder savings on MMBench and ScienceQA. Profile short prefill shapes and compaction before optimizing selection alone. ScienceQA also produced longer answers.

| Original visual tokens | Paired rows | Actual model speedup | Same output length only |
|---|---:|---:|---:|
| 0–128 | 4,043 | 0.914× | 0.918× |
| 129–256 | 5,483 | 0.957× | 0.982× |
| 257–384 | 1,318 | 1.058× | 1.058× |
| 385–576 | 16,151 | 1.210× | 1.210× |

These ratios use sums within each bin. Restricting to equal lengths keeps 26,942 pairs. Larger inputs show more benefit in this mix. Suite composition varies across bins, so 256 is not an established switching threshold.

## Sampled video results

1,305 questions per arm. Scores below are unweighted sample scores. W/L counts questions gained/lost by FastV. Weighted Δ uses the saved inclusion weights and known population sizes. Actual model and request speedups use sample totals. Request time includes preprocessing, I/O and response decoding and excludes separate profiling.

| Suite | Sample / eligible | W8 → FastV % | W/L | Weighted Δ pp | Model | Request | Fixed-32 | Peak GiB W8 → FastV | Cap hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TempCompass | 600 / 1,580 | 60.50 → 59.00 | 4/13 | −1.50 | 1.248× | 1.168× | 1.123× | 3.91 → 3.36 | 0 → 0 |
| VideoMME short/medium | 100 / 1,800 | 61.00 → 62.00 | 4/3 | +1.00 | 1.823× | 1.532× | 1.995× | 17.61 → 10.92 | 0 → 0 |
| Video-MMMU perception | 270 / 300 | 49.26 → 50.37 | 9/6 | +1.10 | 1.984× | 1.452× | 1.930× | 17.85 → 11.41 | 0 → 0 |
| Video-MMMU comprehension | 285 / 300 | 27.37 → 28.07 | 7/5 | +0.69 | 1.983× | 1.450× | 1.716× | 17.85 → 11.22 | 2 → 6 |
| Video-MMMU adaptation | 50 / 300 | 34.00 → 34.00 | 1/1 | +0.27 | 1.991× | 1.470× | 2.019× | 17.80 → 11.22 | 2 → 2 |

The five frozen subset backtests passed the 5% relative accuracy/time limits on historical W4. That does not validate full W8 population estimates. A descriptive paired bootstrap of weighted differences (seed 42 per suite, 10,000 within-stratum resamples with replacement, fixed population denominator) gives central 95% ranges in table order of −2.84 to −0.17, −4.00 to +6.00, −1.46 to +4.03, −1.76 to +3.15 and −3.73 to +4.53 pp. These are sensitivity ranges. They omit finite-population corrections and do not model within-video dependence for repeated TempCompass questions. The positive point estimates rest on few changed outcomes. Treat both capped Video-MMMU splits as inconclusive. Inspect those cases on the server before making quality claims.

Video-MMMU perception prefill averaged 74.15 → 30.76 s while vision took 11.67 → 11.45 s. This explains much of the nearly twofold model gain and why including preprocessing shrinks the benefit. Long-context static FastV merits further study. New methods need separate streamed vision, global selection, chunked-prefill and memory checks before video evaluation.

## Proposed server packet

**First test correctness on one idle A100.** This is a proposed budget for manual approval. Allow 20 minutes for the dynamic-inclusive W8 gate, 20 for the feature gate and 45 for the six-cell smoke (85 minutes total timeout budget, about 1.42 GPU-hours plus shutdown). These are ceilings, not runtime predictions. No extra training, export, environment changes, FP16 opt-in or repeat of the full static packet is needed.

The returned parent gate covers arithmetic and the static adapter only. The new W8 gate must also pass `checks.dynamic_fastv`. Use its original report for the supplemental DART, fixed SparseVLM and adaptive SparseVLM checks and for the matrix. Both gate programs exit unsuccessfully on failure and the runner revalidates both reports. A different W8 gate file would break the supplemental hash binding.

After approval, run this Bash block from the current **GRACE root** in the existing server environment with the reviewed source and an available device. Choose the physical GPU index at the top. The output parent is new and exclusive. Retain any failed attempt. Do not retry automatically.

```bash
(
  set -euo pipefail
  gpu=0
  exp=experiments/qat_w8a16_fastv_576_seed42
  model=${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}
  image=qwen-vl-finetune/demo/images/10149.png
  config=$exp/feature_reduction.json
  out=$exp/outputs/postquant_image_smoke_$(date -u +%Y%m%dT%H%M%SZ)
  methods=dart,sparsevlm_fixed,sparsevlm
  matrix=(--experiment "$exp/experiment.json" --models qat_w8 --suites mmstar
    --methods "fastv,dynamic_fastv,$methods" --retentions 1,.5
    --reduction-config "$config" --fastv-score-layer 1
    --w8-runtime packed --attn sdpa --smoke 3 --output "$out/matrix")
  python evaluation/runners/run_token_reduction_matrix.py plan "${matrix[@]}"
  mkdir "$out"
  echo "Saving this attempt under $out"
  timeout 20m python evaluation/tests/check_fastv_w8.py \
    --gpu "$gpu" --model "$model" --image "$image" --attn sdpa \
    --score-layer 1 --check-dynamic-fastv --output "$out/w8"
  timeout 20m python evaluation/tests/check_feature_reduction.py \
    --gpu "$gpu" --model "$model" --image "$image" --attn sdpa \
    --w8-runtime packed --w8-gate "$out/w8/report.json" \
    --methods "$methods" --retentions .5 --reduction-config "$config" \
    --output "$out/features"
  timeout 45m python evaluation/runners/run_token_reduction_matrix.py run \
    --gpu "$gpu" "${matrix[@]}" --w8-gate "$out/w8/report.json" \
    --reduction-gate "$out/features/report.json"
  python evaluation/audits/export_run_audit.py "$out/matrix/smoke_3" \
    --gate "$out/w8/report.json" --reduction-gate "$out/features/report.json"
)
```

The local CPU plan produced six configurations. The inherited design field `policy.methods` still lists only FastV. The runner constructs jobs from CLI methods and retentions. Verify the actual `configurations` list and per-cell jobs. The plan uses one fresh cached control and five independent methods on the same three MMStar rows (18 scored requests plus separate profiles). Repeating three static requests provides the direct comparison with dynamic FastV in the new matrix. This small check cannot estimate benchmark quality.

Stop on gate failure, timeout, OOM, nonfinite values, wrong inputs, missing packed calls, incomplete scoring or invalid selection/cache traces. Keep the original reports and logs for diagnosis. A completed matrix with cap hits still needs review before expansion. Follow the [handoff](../../evaluation/docs/README_run_audit_handoff.md) for the full curated bundle after checking confidentiality. If collection alone fails, preserve the matrix and diagnose collection separately.

## How to decide after the smoke

1. Check actual layer budgets, repeatability, fused calls, no-op parity, replay and cache histories. The supplemental pruned replays share production logic. Review numerical failures before changing any tolerance. Check that adaptive recycling actually occurs before claiming coverage.
2. **Prioritize DART and the two SparseVLM variants for image quality.** Their prefill selectors can change the first answer token. Fixed SparseVLM is a ranking ablation. DART adds image pivots to a rounded quota. Adaptive SparseVLM uses per-event deletion strength at layers 1, 5 and 14 with recycling. Compare realized counts, lineage, selector cost and full decoder work. A nominal 0.5 does not equalize work.
3. **Treat dynamic FastV as a recomputation experiment.** Static produced exactly two tokens on 26,908 of 26,995 image rows (99.68%). For an answer followed by EOS, the first selection already determined the answer. Later reranking can affect termination or continuation. The first selector uses the same prompt and budget, but cached and uncached execution may differ numerically. Check first-step selection agreement, re-entry, output lengths and full-prefix work. Use the fixed-32 profiles to expose replay cost. A later bounded multi-token pilot would be more informative than scaling MMStar alone.
4. Only after smoke review, scope a separate fixed development pilot covering short and long images, including MMStar sensitivity and longer responses. Keep matched controls and separately address the missing W8 resolution/uniform/merge ablations and dense-versus-packed quality comparison before broader claims. No new method has a validated video path. No full matrix is authorized here.

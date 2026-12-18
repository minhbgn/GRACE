# Video-MMMU development sample and time budget

18 December 2026 · [150 source indices](videommmu50_indices.json) · [Launcher guide](video_r010_run.md) · [Historical A1 results](a1_results_20261217.md)

Use this sample for integration, cost checks and early method comparisons. The questions cover the historical question types and visual workloads, but **accuracy on this sample differs substantially from the larger runs**. Keep the sample fixed between methods. Reserve broad evaluation for shortlisted methods.

## Why a question is expensive

Historical unpruned QAT W8A16 on Qwen3-VL-2B, A100-SXM4-40GB, SDPA, greedy batch one. Means below come from the three Video-MMMU baseline rows in the [A1 CSV](a1_results_20261217.csv). Times are seconds per scored request. Total includes staging and other overhead. The separate fixed-length profiles, model loading, retries and scoring are excluded.

| Suite | Mean visual tokens | Input preparation | Vision and embeddings | Decoder prefill | Subsequent decoding | Request total |
|---|---:|---:|---:|---:|---:|---:|
| Perception | 111,854 | 52.99 | 11.67 | 74.15 | 0.13 | 139.97 |
| Comprehension | 111,793 | 53.90 | 11.77 | 74.05 | 0.49 | 141.29 |
| Adaptation | 114,176 | 48.22 | 11.44 | 76.06 | 1.21 | 138.03 |

The [input pipeline](../../evaluation/protocols/video_protocol.py) samples throughout the clip at 2 fps. Ten minutes normally yields 1,200 frames, grouped in pairs. The [adaptive spatial policy](../../evaluation/protocols/video_memory_runtime.py) starts at up to 576 merged tokens per temporal group, or up to 345,600 before resizing in this example. It then fits the full duration, timestamps, question and 256 reserved output positions into **131,072 positions**. The GPU can process the sampled content faster or slower than playback.

For example, [Static 004](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/qat_w8/videommmu_comprehension/baseline_r100/) comprehension source index 220 had 602 temporal groups, roughly ten minutes. Spatial resizing from 576 × 1,024 to 320 × 608 cut 346,752 visual tokens to 114,380. With 6,159 text and timestamp positions, prefill processed 120,539 positions in 236 chunks. The scored request took **133.37 seconds**, including 42.02 s preparation, 13.45 s vision and embeddings, 76.76 s prefill and 0.074 s after the first prediction.

- The [worker](../../evaluation/protocols/postquant_video_worker.py) prepares each request separately. File access, possible archive extraction, frame decoding, resizing, processor work and transfer contribute to preparation. The traces lack a separate timer for each operation.
- Prefill computes the prompt representation and first prediction. Splitting it into 512-position chunks limits working memory. Later chunks still attend to earlier keys and values, so attention work grows roughly quadratically with sequence length. Even 10% retention in the decoder leaves input preparation, vision and the first two decoder blocks at full input size.
- Cached decoding is usually short. [Dynamic FastV](video_r010_run.md#dynamic-fastv-revalidation) reruns the decoder prefix for every token. One historical adaptation response took 9,652 model seconds. The first three questions per job also have one warmup and three measured 32-token generations each. Those extra runs alone took about **11.52 hours** summed across the three historical 50%-retention Dynamic FastV Video-MMMU cells. The first three selected questions may change, so this is only a warning about the scale of profiling costs.

## What changes in the runner

The [selector](../../evaluation/protocols/postquant_videos.py) takes a nested sample from Static 004 so every selected row has historical W8 controls. For perception and comprehension it keeps all ten existing strata per suite, formed from QA type and five original visual-token workload bins within type. The existing allocation rule guarantees one question per stratum and allocates remaining slots by population size. Within each stratum, sort by SHA-256 of the design name, seed 42, stratum hash and question hash, take the quota, then restore source order. Selection reads no predictions, correctness or measured runtime. Adaptation retains its existing 50 rows and weights. Each suite has 50 distinct video IDs. The same clip can occur across suites.

For a stratum of size N, the parent drew m questions and this sample keeps n. The combined inclusion probability is (m/N)(n/m) = n/N and the expansion weight is N/n. The new weights sum to 300 per suite. The [exporter](../../evaluation/audits/export_postquant_images.py) recomputes historical scores, weighted scores, cutoffs and total model time for the same question identities. The new BF16 and W8 jobs also share the same prompt hashes and preflight document/target identity. Earlier results and their acceptance flags remain attached to the original samples.

| Suite | Prior → current questions | Prior → current W8 accuracy | Prior → current summed W8 request hours |
|---|---:|---:|---:|
| Perception | 270 → 50 | 49.26% → 36% | 10.50 → 2.04 |
| Comprehension | 285 → 50 | 27.37% → 14% | 11.19 → 1.93 |
| Adaptation | 50 → 50 | 34% → 34% | 1.92 → 1.92 |

These are retrospective raw scores and sums of recorded request times on the selected IDs. Total time falls from **23.60 to 5.88 hours** for this one historical control. The new 10% run uses released BF16 plus five packed W8 reducers. Its elapsed time depends on GPU allocation, host load, output lengths and profiling. Across all five suites, keeping VideoMME at 100 and TempCompass at 600 gives 850 questions per arm and 5,100 scored requests, down from 7,830.

**Limits.** A single answer moves raw accuracy by two percentage points. The existing full [W4 numerical reference](../../reports/run_audits/static_pilot_continued_001_pilot_32_20261210T061732_997149Z/video_cpu_preparation.json) provides a second check. Weighted model-time errors for perception, comprehension and adaptation are −3.50%, +2.62% and +1.63%. Weighted accuracy estimates are 31.67%, 13.56% and 27.80% versus full W4 scores of 44.00%, 23.67% and 27.00%. The first two fail the earlier 5% relative accuracy criterion. No alternate seed was chosen to fit known scores. Even a method ranking can change. Static FastV at 50% went from 0.70 points above W8 on the 285 comprehension questions to 2 points below on these 50. The larger comparison had cutoffs. Keep reporting cutoffs and avoid interpreting small differences as robust gains.

## Local verification

Distillation `7179366` with pre-existing edits, GRACE `e769d5f` plus these changes, LLMC `b765ab1` unchanged. The wrapper plan checked the historical receipts and all 30 jobs. All 12 affected historical cells could be reduced to the selected IDs using the Static 004 and Joint 003 numeric shards. The direct Python video-only plan without the screening option still reports 7,830 requests. Existing output protocols remain source-bound.

Python 3.12 with CPU Torch 2.14.1 and Transformers 5.9.0 from a temporary local cache setup ran 66 tests, with 65 passed and one skipped for the absent pinned Video-MMMU parser. The default Python lacked Torch. Reproduce from GRACE in a suitable CPU environment with the following command.

```bash
OMP_NUM_THREADS=1 python -B -m unittest evaluation.tests.test_videommmu_screen \
  evaluation.tests.test_video_r010_launcher evaluation.tests.test_postquant_images \
  evaluation.tests.test_postquant_static evaluation.tests.test_video_representative \
  evaluation.tests.test_video_reducers
```

Real data preflight, gate, GPU execution and end-to-end export of the new sample remain unverified. No new inference or server activity was performed.

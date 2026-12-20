# EXP-019 · Video accuracy and model speedup before inference optimization

20 December 2026 · [One-page supervisor report](video_r010_results_20261220.pdf) · [Measurements by suite](video_r010_results_20261220.csv)

**Adaptive SparseVLM was fastest overall on the 850 matched video questions.** It achieved 2.53× model speedup over released BF16 and 3.15× over unpruned QAT W8A16. Its accuracy was 2.82 and 1.76 percentage points lower, respectively. Static FastV led the pruned models in four of the five suites.

## Results on the development sample

Accuracy is shown in percent. Overall accuracy counts each question once. VideoMME covers short and medium clips. The last three suites are Video-MMMU tasks. Model speedup divides total baseline model time by total method model time on the same questions. It includes vision encoding, token selection, prefill and generation. It excludes video preparation, model loading, separate profiling, retries and scoring. Values below 1× indicate slower execution than the baseline.

| Qwen3-VL-2B configuration | TempCompass MC (600) | VideoMME (100) | Video-MMMU perception (50) | Comprehension (50) | Adaptation (50) | Overall (850) | Model speedup vs BF16 | Model speedup vs unpruned W8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Released BF16 SFT | 60.67 | 61 | 38 | 20 | 42 | 55.88 | 1.00× | 1.24× |
| QAT W8A16, unpruned | 60.50 | 61 | 36 | 14 | 34† | 54.82 | 0.80× | 1.00× |
| W8 + static FastV | 57.67 | 53 | 52 | 14 | 32† | 52.71 | 2.14× | 2.66× |
| W8 + DART | 53.50 | 51 | 36 | 14† | 28† | 48.35 | 2.04× | 2.54× |
| W8 + fixed SparseVLM | 57.50 | 51 | 50 | 18 | 28† | 52.24 | 1.97× | 2.45× |
| W8 + adaptive SparseVLM | 57.17 | 56 | 44 | 18 | 42† | 53.06 | 2.53× | 3.15× |

† At least one answer reached the 256-token limit. Comparisons involving these scores are inconclusive. Overall accuracy includes these answers.

**The ranking is provisional.** Adaptive SparseVLM answered three more questions correctly than static FastV. At the nominal 10% setting, the single-stage methods retained about 10% of visual slots. Adaptive SparseVLM applied the setting three times and retained 0.315% at the final layer. The methods ran in different sessions with varying host load. BF16 also uses a different checkpoint and backend.

## Model speedup by suite vs BF16

| Suite | Unpruned W8 | Static FastV | DART | Fixed SparseVLM | Adaptive SparseVLM |
|---|---:|---:|---:|---:|---:|
| TempCompass | 0.51× | 0.94× | 0.87× | 0.84× | 0.79× |
| VideoMME | 0.70× | 2.67× | 2.39× | 2.32× | 2.12× |
| Video-MMMU perception | 0.78× | 2.70× | 2.51× | 2.47× | 2.61× |
| Video-MMMU comprehension | 1.03× | 1.56× | 1.60× | 1.47× | 3.68× |
| Video-MMMU adaptation | 0.78× | 2.67× | 2.48× | 2.57× | 2.57× |

**Timing check.** Video-MMMU comprehension was the only suite where adaptive SparseVLM ran faster than static FastV. It also contained all 184 reused answers with their original timings, including 34 for BF16 and 50 each for static FastV, DART and fixed SparseVLM. Excluding these 50 questions across all methods leaves 800 questions. Static FastV then led at 2.52× versus BF16 and 3.42× versus unpruned W8. Adaptive SparseVLM achieved 2.24× and 3.04× respectively. This check changes the question mix as well as removing reused timings.

**Check on suites without cutoffs.** On the three suites without any cutoffs (750 questions), BF16 scored 59.20%, W8 58.93% and static FastV 56.67%. Static FastV led the pruned methods on this subset at 2.46× model speedup over BF16 and 3.42× over unpruned W8. It was slightly slower than BF16 on TempCompass (0.94×) and faster on VideoMME (2.67×), where it lost eight correct answers. The [small Video-MMMU samples](videommmu50_review.md) can shift substantially from larger evaluations.

### Evidence

The [interim export](../../reports/run_audits/INTERIM_postquant_videos_bf16_w8_r010_videommmu50_20261220T035829_977840Z/README.md) covers 25 jobs and 4,250 scored requests. Dynamic FastV remains deferred. Local integrity checks passed for the export, [Static 004](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/README.md) and [Joint 003](../../reports/run_audits/postquant_joint_003_20261217T030621_946564Z/README.md). Historical W8 model receipts, source indices, question identities, prompt hashes and input lengths matched. Numeric correctness flags reproduce all 25 reported scores. Private predictions were unavailable for independent rescoring.

The CSV includes matched historical 50% settings for context, separate imported and remaining time totals, and peak GPU allocations. Historical controls retain their original times in the remaining totals. All estimates describe the sampled requests. No optimized video measurements are included.

## Visual retention check · 20 December 2026

**Static FastV, DART and fixed SparseVLM reached the intended final budgets. Adaptive SparseVLM used the requested setting at each of three stages.** Its final token counts are much lower, so its accuracy and speed cannot be interpreted as an equal-budget comparison with the single-stage methods.

The denominator is **26,388,977 visual tokens** over the same 850 questions per method. These are the tokens entering the unpruned decoder after [shared video resizing](../../evaluation/protocols/video_memory_runtime.py#L26). Text and timestamps are excluded. Percentages divide summed final visual slots by summed original visual tokens. A merged cluster counts as one final slot.

| Method | r10 final slots | r10 retained | r50 final slots | r50 retained |
|---|---:|---:|---:|---:|
| Static FastV | 2,638,890 | 10.0000% | 13,194,488 | 50.0000% |
| DART | 2,639,360 | 10.0018% | 13,195,408 | 50.0035% |
| Fixed SparseVLM | 2,638,890 | 10.0000% | 13,194,488 | 50.0000% |
| Adaptive SparseVLM | 83,097 | 0.3149% | 3,630,074 | 13.7560% |
| Dynamic FastV | Deferred | — | 13,194,488 | 50.0000% |

[FastV](../../evaluation/protocols/fastv_runtime.py#L41) and [fixed SparseVLM](../../evaluation/protocols/video_reducers.py#L113) round the requested count for each video. [DART](../../evaluation/protocols/feature_selectors.py#L68) rounds each pivot quota down and includes the visual pivots. At r10 the individual fractions range from 9.88% to 10.02% for FastV and fixed SparseVLM and 9.47% to 11.11% for DART.

### How adaptive pruning compounds

At each [configured layer](feature_reduction.json), the [adaptive selector](../../evaluation/protocols/video_reducers.py#L113) uses the current visual count and attention matrix rank to decide how many tokens to drop, then adds merged representatives from some dropped tokens. Each stage operates on the previous stage’s output. The percentages below use the original count throughout.

| Setting | After block 2 | After block 6 | After block 15 (final) | Median final fraction per question |
|---|---:|---:|---:|---:|
| r10 | 12.7965% | 1.7216% | 0.3149% | 0.83% |
| r50 | 51.5544% | 26.6049% | 13.7560% | 14.22% |

For example, one matched VideoMME input started with 64,512 tokens. At r10 it went through 8,226 → 1,078 → 171 slots. At r50 the same input went through 33,243 → 17,139 → 8,845. A comparison targeting 10% **final** retention for adaptive SparseVLM would need a different schedule.

All methods process the full visual input for the first two blocks. Across all 28 decoder blocks during initial prefill, the share of unpruned visual positions processed was 16.43% / 53.57% for static FastV and 9.67% / 29.45% for adaptive SparseVLM (r10 / r50). These counts exclude vision encoding, selection, text and generation.

**Local verification.** Matched the historical controls by source index and question identity. Checked the job and request ratios, original input lengths, temporal groups and recorded retention. The [generation validators](../../evaluation/protocols/postquant_videos.py#L201) checked selection counts and IDs, stage budgets, per-layer counts and cache lengths, including temporary caches for dynamic FastV. All 7,650 scored pruning traces passed (3,400 at r10 and 4,250 at r50). The checks use exported telemetry and do not independently recompute attention scores or rerun inference.

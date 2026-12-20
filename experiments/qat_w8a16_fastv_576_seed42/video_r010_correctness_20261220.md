# EXP-019 · Why accuracy survives aggressive video pruning

20 December 2026 · [Results and retention counts](video_r010_results_20261220.md) · [Suite measurements](video_r010_results_20261220.csv)

**The recorded model really did prune. The 0.315% figure describes visual slots at the final layer.** Every video went through the vision encoder and the first two decoder blocks at full input size. The experiment supports a speed and accuracy trade-off on this sample. It cannot isolate how much accuracy comes from learned features, the selection rule, merging, or information already in the question.

## What the model could still use

1. [Feature preparation](../../evaluation/protocols/token_reduction_runtime.py#L83) encodes the sampled frames and inserts the resulting vectors at the visual placeholders. [Decoder segments](../../evaluation/protocols/video_fastv_runtime.py#L155) process all chunks in a segment before the next selection. Later question positions can attend to earlier video positions. Their hidden states can carry visual information through subsequent pruning.
2. [Adaptive SparseVLM](../../evaluation/protocols/video_reducers.py#L185) uses question-side attention, the rank of the attention matrix and a three-stage schedule. Across 850 inputs the share of original visual slots fell from 100% to 12.80%, 1.72% and 0.315% after blocks 2, 6 and 15. The 28 blocks together processed 9.67% of the unpruned visual positions during prefill. That fraction excludes vision computation and is not a FLOP estimate.
3. [Compaction](../../evaluation/protocols/video_reducers.py#L142) keeps all nonvisual positions, including timestamps, and sums grouped features into selected positions. Of the 83,097 final visual slots, 11,999 were cluster representatives created at the last stage alone. Some remaining features already reflect earlier merges.
4. [Generation](../../evaluation/protocols/video_reducers.py#L290) uses the compacted decoder output for the first decision. [Later decoding](../../evaluation/protocols/video_fastv_runtime.py#L237) uses each layer's own cache, so the first two layers retain full visual context. This cannot explain the first decision by itself. In 840 of 850 adaptive runs the entire output was only two tokens.

## The pooled score masks changes on individual questions

Losses are questions unpruned W8 got right and adaptive r10 got wrong. Gains are the reverse. Slot counts are medians over questions. Percentages in the retention report instead divide total retained slots by total input slots.

| Suite | Questions | Median original slots | Median final slots | W8 correct | Adaptive correct | Losses | Gains |
|---|---:|---:|---:|---:|---:|---:|---:|
| TempCompass MC | 600 | 2,280 | 25 | 363 | 343 | 55 | 35 |
| VideoMME short and medium | 100 | 66,528 | 169.5 | 61 | 56 | 13 | 8 |
| Video-MMMU perception | 50 | 115,700.5 | 319.5 | 18 | 22 | 3 | 7 |
| Video-MMMU comprehension | 50 | 116,964 | 329.5 | 7 | 9 | 1 | 3 |
| Video-MMMU adaptation | 50 | 116,486 | 304.5 | 17 | 21 | 4 | 8 |
| **All** | **850** | **3,240** | **28** | **466** | **451** | **76** | **61** |

Both models got 390 questions right. Correctness changed on 137 questions (16.12%), even though the pooled difference was only −1.76 percentage points. Adaptive r10 also lost 65 and gained 59 against adaptive r50 (457 correct). Against static FastV it lost 52 and gained 55. These compare correctness flags, not the identity of generated answers.

TempCompass contributes 70.59% of questions but only 6.17% of original visual slots. Its aggregate retention was 0.965%. Across all suites the median per-question retention was 0.83%. Long videos have more influence on the pooled token ratio than on pooled accuracy.

The three suites with no cutoffs across any method give 421/750 for adaptive, 425/750 for static FastV and 442/750 for unpruned W8. Five adaptive answers reached 256 tokens, all in adaptation and all scored wrong. That comparison is inconclusive. A single answer moves each 50-question suite by two points. See the [historical sampling check](videommmu50_review.md).

## Implementation and evidence checks

- **Inputs and controls.** Verified the [interim](../../reports/run_audits/INTERIM_postquant_videos_bf16_w8_r010_videommmu50_20261220T035829_977840Z/README.md), [Static 004](../../reports/run_audits/postquant_static_004_20261213T050159_935831Z/README.md) and [Joint 003](../../reports/run_audits/postquant_joint_003_20261217T030621_946564Z/README.md) payloads locally (214, 190 and 674 files). All 70 interim source hashes matched GRACE `44c43b6` at parent `37a369a`. The [nested selection](../../evaluation/protocols/postquant_videos.py#L18) reconstructed the same prompts and manifests from both historical protocols. W8 model receipts matched. Row identities, sampling metadata and visual and text lengths agreed on all matched rows. The historical worker predates journal and BF16 support. The reference is from a separate session.
- **Model path.** The [worker](../../evaluation/workers/postquant_videos.py#L64) dispatches the job ratio to the actual reducer. Every pruned row recorded fused W8 calls. For adaptive r10 and r50 the three output counts reconstructed all 28 recorded layer lengths and the physical cache lengths at every step. Each matched the ranked count plus the number of merged clusters. The [earlier retention check](video_r010_results_20261220.md#visual-retention-check--20-december-2026) also checked selection receipts and budgets.
- **Answer isolation.** The [adapter](../../evaluation/protocols/postquant_video_worker.py#L237) checks prompt hashes and order. Gold labels exist in the evaluation records. The [processor input](../../evaluation/protocols/video_protocol.py#L163) uses the video and rendered prompt. I found no path feeding the target field into generation. The [importer](../../evaluation/runners/reuse_video_r010.py#L57) checks suite, method and question identity. All 184 imported rows were comprehension answers for BF16, static FastV, DART or fixed SparseVLM. Adaptive r10 had zero imported or restored rows.
- **Scoring.** All 25 interim cells matched the preflight document/target identities. Recounting the exported binary flags reproduced their scores. [TempCompass](../../evaluation/runners/run_lmms_matrix.py#L333) uses local deterministic option extraction with unresolved answers marked wrong. I reviewed the pinned [TempCompass prompt](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/88b23e2bfa16a1edbc16e9e238ed82130b3a4f56/lmms_eval/tasks/tempcompass/utils.py#L54-L65), [VideoMME](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/88b23e2bfa16a1edbc16e9e238ed82130b3a4f56/lmms_eval/tasks/videomme/utils.py#L256-L317) and [Video-MMMU](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/88b23e2bfa16a1edbc16e9e238ed82130b3a4f56/lmms_eval/tasks/videommmu/utils.py#L280-L302) sources. VideoMME can accept a capital A–D inside longer text. Video-MMMU allows normalized substring matches for open responses. The export omits private answers, so individual parses and dataset content could not be independently checked. Agreement with the aggregate score uses the same parsing conventions.
- **Numerical limits.** In the returned [A100 gate](../../reports/run_audits/INTERIM_postquant_videos_bf16_w8_r010_videommmu50_20261220T035829_977840Z/video_gate.json), adaptive r10 matched the [reference reconstruction](../../evaluation/tests/check_video_reducers.py#L60) and repeated exactly for three decisions on one 1,134-slot clip. Both same-shape BF16 vision checks and the cross-shape FP32 check passed. The diagnostic comparison of whole versus grouped BF16 vision failed tolerance on all four tensors. This limits extrapolation to different vision batching. BF16 and W8 also have different processor and tokenizer configuration file hashes despite matching tokenizer and chat-template hashes. Equal input lengths do not certify identical input tensors. W8 versus W8 is the stronger pruning comparison.

### Local CPU checks

Python 3.12, Torch 2.14.1+cpu, Transformers 5.9.0. An initial missing `requests` dependency was supplied from the local wheel cache in a temporary environment. All 55 tests then passed. Reproduction from GRACE in an equivalent CPU environment uses

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -B -m unittest \
  evaluation.tests.test_video_reducers evaluation.tests.test_video_fastv \
  evaluation.tests.test_video_representative evaluation.tests.test_reuse_video_r010 \
  evaluation.tests.test_snapshot_video_r010 evaluation.tests.test_videommmu_screen \
  evaluation.tests.test_lmms_video
```

An additional synthetic check used the 28-layer BF16 [tiny model setup](../../evaluation/tests/test_video_reducers.py#L25) and [513-position fixture](../../evaluation/tests/test_video_fastv.py#L21). DART and both SparseVLM variants matched reference selections and logits for three decisions at r10. Layer hooks saw 513 → 247 → 213 → 209 positions for adaptive pruning, including 206 nonvisual positions throughout. With all three selection and merge plans frozen, replay was exact. Zeroing only the 192 visual positions discarded without recycling at the first stage, before decoder processing, changed the first decision's logits (maximum absolute difference 0.0009765625). This demonstrates a route for early visual information to survive. It does not measure its contribution to benchmark accuracy.

## What would isolate the cause

The existing results establish performance for the combined system. To isolate the effect of the selector, compare against seeded random selection at the same layers and per-example counts, holding merge rules fixed. To measure dependence on the correct video, compare against mismatched videos with matched geometry and unchanged questions. A separate merge ablation would distinguish recycling from selection. These controls require separate scope approval. No new inference on project models was run.

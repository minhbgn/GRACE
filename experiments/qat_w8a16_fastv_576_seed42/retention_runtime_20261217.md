# W4 trace review and optimized W8 integration

17 December 2026 · [10% launch guide](retention_followup.md) · [Earlier aggregate review](w4_w8_runtime_review_20261217.md) · [A1 reference results](a1_results_20261217.md)

## Returned W4 evidence

The [returned manifest](../../reports/run_audits/qat_w4_catalog_20261217T094054_125056Z/manifest.json) has SHA-256 `1aca78469c0b34aeb1141ec8eee8f4c4af8a3a129ff0a024edeaf35d69588697`.
All 833 payloads verified. The [review command](../../evaluation/docs/README_w4_audit_handoff.md)
reconciled counts and model time across 120 scored cells (337,000 requests) and 10 independent VideoMME timing cells (500 requests), plus the timing sweep's request totals.
The export recorded GRACE `dd6de0a` and completion-listed raw hashes checked on the exporting machine.
Local verification covers transferred bytes. The laptop cannot independently rescore private predictions or verify the original weights and media.

I compared MMBench, AI2D, SEED-Bench image and MMStar. For every baseline, W4 r50/r10 and W8 r50 method, the request indices, original visual lengths and text lengths matched the W8 control in order on all 23,150 rows. These checks strengthen population matching while leaving prompt bytes and individual identities unverified. Means include all scored requests. Each speedup uses its own unpruned model time. The score ranges cover individual suite differences in percentage points.

| W4 setting | Visual tokens retained | Model ms | Prefill ms | Speedup | Score change (pp) |
|---|---:|---:|---:|---:|---:|
| Unpruned | 100% | 538.5 | 434.4 | 1.00× | — |
| Resolution r10 | 9.0% | 243.0 | 141.9 | 2.22× | −10.65 to −5.44 |
| Uniform r10 | 10.1% | 252.4 | 148.5 | 2.13× | −14.00 to −9.03 |
| Merge r10 | 10.1% | 253.2 | 148.7 | 2.13× | −19.42 to −8.29 |

At 10%, W4 uniform and merge averaged 0.53 and 1.14 ms for reduction. Resolution also reduces vision work and performs resizing outside the model timer. The historical speedups came with substantial quality losses. Even the 141.9 ms W4 resolution prefill took longer than the 106.6 ms unpruned W8 prefill. The weight format, kernels, attention implementations, timing sessions and reduction boundaries differ.

The strongest implementation evidence comes from the 15,217 large images (385–576 visual tokens) with two generated tokens per arm. At r50 the W4 median model time fell from 633.3 to 442.5 ms with merge. W8 went from 199.4 to 165.8 ms with static FastV, 249.2 ms with fixed SparseVLM and 257.3 ms with DART. Fixed SparseVLM and static FastV had identical layer sizes. The earlier A1 selector clocks have different boundaries. On TempCompass the adaptive selector alone averaged 1.96 s against 1.23 s for the entire unpruned W8 model. The two video studies use different samples and scheduling.

## Changes and safeguards

- The [follow-up image path](../../evaluation/protocols/retention_images.py) gathers sorted anchors, original rotary embeddings and pending DeepStack features in bulk. It constructs lineage on the host once per event. It performs FP32 sums only for genuine merges, preserving membership and summation order. It counts visual rows from the plan, avoiding a scalar device read per layer.
- Static FastV, DART and both SparseVLM variants read the current layer's rotated keys after its regular cache update. The query probes preserve their original shapes and precision. There is no second key projection or cache write. Dynamic FastV deliberately recomputes the full prefix without KV reuse, so previously discarded tokens can return.
- [Image and video sparse selection](../../evaluation/protocols/video_reducers.py) share the fixed-budget and adaptive paths. Fixed records `priority_rank_computed=false` and avoids a diagnostic matrix decomposition. Adaptive still computes rank at each stage. Density estimation takes the nearest sorted distances and preserves stable center ranking. The image path no longer calculates a second discarded cluster sum. Video retains bounded distance tiles, original rater coverage and the direct-write priority guard.
- The archived FastV, feature and arithmetic gate files remain unchanged. The new implementation is included in the follow-up source map. The [new comparison](../../evaluation/tests/check_video_reducers.py) requires agreement on four logits tensors, generated tokens, layer counts, selected IDs, cache history and cluster lineage for every method at the requested ratio. Timing fields and the deliberately omitted fixed rank are excluded. The existing video replay and memory checks remain in force.
- The synchronized decoder fixture times both paths four times each in alternating order after warmup. It includes telemetry and excludes vision and logit capture. This separates integration overhead from the retention change on one prompt. For the full runs, compare 10% to earlier 50% scores and report the runtime change as a combined effect. The new image selector timer includes gathering and lineage. Use total model time for cross-run comparisons.

## Verification scope

Local base Distillation `0246d71`, GRACE `6071cb3`, LLMC `b765ab1`. The parent contained unrelated edits. Both children initially matched their recorded pins. CPU checks used Python 3.12.14, PyTorch 2.14.1+cpu, Transformers 5.9.0, one CPU thread and random BF16 weights. A 28-layer synthetic model checked the old and new paths at 10% and 50%, including 576-token images and small spans. For 576 tokens at 10%, FastV and fixed SparseVLM kept 58 and DART kept 60. Adaptive retention depends on the input. The tests also check fixed-rank omission, projection calls, EOS, context limits, invalid merges and gate failures. CPU timings varied by method. No GPU speedup follows from these checks.

The joint plan verified 72 jobs and 169,800 scored requests. The real packed W8 gate, GPU latency, long-clip memory and benchmark outcomes remain pending. Stop if any gate fails and preserve the diagnostics. See the [manual run instructions](retention_followup.md).

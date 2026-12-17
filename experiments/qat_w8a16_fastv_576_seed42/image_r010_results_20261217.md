# EXP-018 · Optimized W8 image evaluation at 10% nominal retention

17 December 2026 · [42 measurements](image_r010_results_20261217.csv) · [Returned audit](../../reports/run_audits/postquant_images_bf16_w8_r010_opt01_20261217T141930_023609Z/README.md) · [Earlier W8 results](a1_results_20261217.md) · [W4 comparison and implementation](retention_runtime_20261217.md)

**Recommendation — hold the full video queue.** The image implementation physically removes tokens. Another round of image selector tuning has little room to improve static FastV. A bounded video timing check is worthwhile because earlier long clips benefited from pruning. The principal cost risks are dynamic prefix replay and adaptive clustering.

## Seven image suites

Each arm processed 26,995 requests. Times are total scored model seconds divided by requests. Speedup divides the historical unpruned W8 total by the arm total. The score range shows the smallest and largest suite changes against W8 in percentage points across six suites without cutoffs. The metrics differ, so the range preserves their individual scales. All seven suites contribute to time and work.

| Arm | Final visual slots | Decoder work vs W8 | Prefill ms | Selector ms | Model ms | Speedup | Score change (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| W8 unpruned, Static 004 | 100% | 100% | 103.0 | — | 181.4 | 1.000× | 0 |
| Released BF16 unpruned | 100% | 100% | 52.5 | — | 136.8 | 1.325× | −2.07 to +1.05 |
| Static FastV | 10.00% | 28.2% | 78.9 | 2.05 | 178.5 | 1.016× | −32.22 to −5.93 |
| Dynamic FastV | 10.00% | 60.6% | 74.4 | 4.7 | 181.3 | 1.000× | −32.22 to −5.93 |
| DART | 9.85% | 28.1% | 82.7 | 5.4 | 177.2 | 1.023× | −21.77 to −5.47 |
| Fixed SparseVLM | 10.00% | 28.2% | 81.9 | 3.2 | 179.2 | 1.012× | −20.19 to −5.68 |
| Adaptive SparseVLM | 6.34% | 27.1% | 96.3 | 19.8 | 193.9 | 0.935× | −15.00 to −3.31 |

Final slots are summed final visual counts divided by summed original counts. Adaptive uses rank-dependent selection and recycling three times. Its suite ratios span 4.1–19.4%. Work counts token positions across decoder layers including text, decode and replay. Selector time includes gathering and is already inside the model clock. Dynamic selection also occurs during decode. The separate reduction field is zero by construction for these reducers.

- All 35 reduced scores fell below both unpruned W8 and the corresponding 50% result. Adaptive led the reduced arms in five of seven suites. On MMBench, W8 scored 90.64%, static FastV 58.42% and adaptive 85.31% using circular accuracy. Even adaptive lost 15.00 points on SEED-Bench image.
- ScienceQA comparisons with W8 are inconclusive under the 256-token rule. W8 had one cutoff. In table order after W8 the counts were 0, 1, 1, 2, 0 and 2. The six new cutoffs each had an unresolved parse. All other suites were clear. Excluding ScienceQA leaves all five speedups between 0.950× and 1.018×.
- Static and dynamic picked identical first-step IDs on all 26,995 rows. Tokens re-entered on 26,226 dynamic requests. Six suite scores tied and ScienceQA differed by 0.05 points. There is little measured return on the extra replay.
- Released BF16 was faster and scored higher than every reduced arm on every suite. Its peak allocated memory reached 4.17 GiB versus 2.81–2.84 GiB for reduced W8 and 2.89 GiB for full W8. BF16 changes checkpoint and backend. The historical W8 reference holds the checkpoint fixed across pruning comparisons.

## Where the time went

Across SEED-Bench image, MMBench, AI2D and MMStar, 23,148 requests had matching input lengths and exactly two output tokens across eight arms (the seven in the table plus historical 50% static FastV). Splitting by the earlier W4 review's size boundary gives the following mean model times.

| Original visual slots | Rows | W8 full | Static 50% | Static 10% | DART 10% | Fixed 10% | Adaptive 10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Up to 384 | 7,931 | 134.8 | 138.5 | 169.2 | 168.1 | 163.3 | 184.1 |
| 385–576 | 15,217 | 198.8 | 164.1 | 176.2 | 181.9 | 184.3 | 189.8 |

On large images static FastV saved 47.9 ms in prefill versus W8 (129.2 → 81.3). Vision and embedding rose by 14.6 ms and decode by 10.7 ms. On small images even prefill rose (63.3 → 75.5). Across seven suites, eliminating the entire measured 2.05 ms static selector would save only about 1.1% at unchanged surrounding costs. The earlier W4 uniform run had 434.4 ms of unpruned prefill on the four shared suites versus 106.6 ms for W8. Its 2.13× speedup is a poor target for this W8 implementation.

Static 004 measured W8 on GPU 0. The new session used GPUs 0, 1, 2 and 4 concurrently. The shifts outside selection, including vision before pruning, prevent attributing the timing difference to the reducer alone. Relative to 50%, the observed speedups for DART, fixed and adaptive were 1.40×, 1.34× and 1.53×. Static slowed from 163.8 to 178.5 ms. Both retention and implementation changed. The same-ratio optimized decoder gate on one 90-slot image gave 1.03–1.13× across methods using four alternating timing pairs. For a causal image timing claim, interleave the same W8 full, 50% and 10% inputs on one device, holding output length fixed.

## Video decision

The image gate recorded zero BF16 video steps. The [50% video measurements](a1_results_20261217.md) cover 1,305 sampled questions per arm. Static FastV achieved 1.95× model and 1.46× request speedup on summed times. DART and fixed reached 1.27× and 1.26× request speedup. This supports checking longer contexts separately.

1. Start with a bounded comparison on identical short and long clips including a multi-token answer. Include unpruned W8 timing, static FastV, DART and fixed SparseVLM. Measure whole-request time, prefill, selector, decode, actual retention, peak memory and cutoffs. Keep the released BF16 arm separate for absolute speed. Advance methods that finish reliably and improve representative request time. A timing pilot cannot establish accuracy.
2. Profile adaptive on the same clips before scaling. At 50% it gained ten correct answers on Video-MMMU perception with 1.63× request speedup but took 3.46 times the W8 request time on TempCompass. Applying the [current recycling formula](../../evaluation/protocols/video_reducers.py) to each archived first-stage input size and rank reproduced all 1,305 old pool sizes. At 10%, holding ranks fixed, the largest pool grows from 19,174 to 34,513. The sum of squared pool sizes rises from 191.2 to 619.6 billion, **3.24×** per first-stage distance pass. Tiling bounds workspace. The estimate measures distance calculations. Elapsed time remains unknown.
3. Defer full dynamic replay. At 50% it tied static on all five video scores and cost 42.20 versus 8.45 summed model hours. Just 25 outputs longer than two tokens accounted for 65.6% of dynamic model time. Those hours are accumulated request measurements, distinct from elapsed queue time.
4. The [current launcher](../../evaluation/runners/run_postquant_images.py) rejects a changed scope on the image output. With a fresh output, [the queue](../../evaluation/protocols/postquant_images.py) expands to 42 image plus 30 video jobs. A separate video-only scope with its own gate and output is needed to avoid repeating the images. No new workload was launched.

## Verification and limits

- The image manifest SHA-256 is `eb35dc45c7f9fc7e91ef556e20c9ccf678cb59b32024e0585071fafac3bab410`. Local verification covered 422 image payloads, 190 Static 004 and 674 Joint 003. The export recorded a dirty GRACE checkout at `82974c2`. All 70 source receipts matched the export checks and local files at `cf25f3e`.
- The protocol records seed 42, 576 visual slots maximum, SDPA, BF16 activations, packed W8, Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0 and Triton 3.1.0 on A100-SXM4-40GB. The W8 identities and suite definitions agree across runs. All 35 W8 runtime records report 196 converted modules, exact export reconstruction and fused calls.
- Rechecked all 161,970 numeric traces with the image protocol validator. Matched ordered visual and text lengths to Static 004, sample identities and metric names to controls, and reconciled timing totals, generated counts, fixed profiles and comparison ratios. No restored rows or scorer errors. The CSV reports fixed-32 ratios separately from scored timings.
- The exporter checked the original gate binding and completion-listed hashes on the server. Locally, feature and optimized-prefill checks passed with exact four-step logits, tokens and traces on the fixture. The full binding check returns `Follow-up gate mismatch` on the curated copy because the [exporter](../../evaluation/audits/export_postquant_images.py) removes model paths and filters the original protocol. Private predictions, original weights and media are unavailable for independent rescoring or rehashing. These results confer no deployment or quality approval.

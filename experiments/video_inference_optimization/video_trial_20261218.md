# Video inference pilot · 18 December 2026

For the remaining comparisons, use the [combined validation guide](README.md). The single-candidate instructions and private paths below describe the original pilot.

## EXP-020 · Lookahead GPU result · 20 December 2026

The recovered user-supplied summary supersedes the incomplete console excerpt below. The worker exited with status 0 after 1,744.10 s of a 3,600 s budget. **Keep one-request lookahead as a candidate.** Both orders improved throughput. The four questions cross suite boundaries, so the gain for a production queue remains open.

| Method | Serial → lookahead questions per GPU-hour | Paired speedup range | Mean four-question window | Peak allocated / reserved GiB on both sides |
|---|---:|---:|---:|---:|
| Released BF16 SFT | 88.75 → 105.29 | 1.1843–1.1884× | 162.25 → 136.76 s | 19.06 / 22.08 |
| Packed W8A16 static FastV, 10% | 141.61 → 160.20 | 1.1283–1.1343× | 101.69 → 89.89 s | 5.99 / 6.47 |

Each method had two paired, unscored windows per side, four fresh answers per window. Rates are medians. For each side I recovered both window times as 14,400 divided by the reported extreme hourly rates. Mean elapsed time fell 15.7% and 11.6%, respectively. Measured model time summed across the four questions increased slightly, from 115.78 to 116.19 s and 55.88 to 56.59 s. The benefit came from overlapping CPU work with inference.

| Source index in processing order | BF16 mean request seconds, serial → lookahead | FastV mean request seconds, serial → lookahead |
|---|---:|---:|
| TempCompass 0 | 0.575 → 0.599 | 0.543 → 0.572 |
| TempCompass 21 | 1.516 → 1.250 | 1.557 → 1.289 |
| VideoMME 14 | 32.965 → 32.241 | 19.547 → 19.312 |
| Video-MMMU comprehension 172 | 127.032 → 102.517 | 79.879 → 68.517 |

Request timing starts when the consumer asks for the prepared clip. The last request accounts for about 96% of each window's time saving. VideoMME 14 gave the CPU about 24.72 s of BF16 model time or 11.89 s of FastV model time to prepare the last clip. The first request had no prior inference to overlap. Test consecutive clips within a suite before projecting to the 850-question screen. The model outputs here were checked for agreement, with no accuracy scoring.

**Evidence scope.** The supplied file lists 24 files and contains the exit record and output of the [validated summary](../../evaluation/audits/export_video_trial.py). Its SHA-256 is `5c6ac66c021b4cc306b4918c9e8859c8e622e211f51da9a192517acdad3e07b9`. The exit record reports clean GRACE `a0ec0ac`, six CPU cores, 17.01 GiB peak host RSS against 48 GiB and 22.60 GiB sampled whole-device peak. RSS is cumulative. The A100 and runtime requirements are in the original protocol below. Device details, actual kernel timings and individual parity records are absent from the pasted summary.

Local review at Distillation `37a369a` with existing edits, GRACE `44c43b6` and LLMC `b765ab1` matched all 76 trial source hashes to the reported GRACE revision. The per-question distributions, paired ratios and peak deltas reconcile. The summary command requires successful server-side validation including generated IDs, selection, KV and packed arithmetic. Local review has not verified the private receipts or the curated bundle. Export the existing attempt `lookahead_gpu_20261220T082603Z` before changing source. No rerun is needed for collection.

## 20 December 2026 · User-provided terminal output

The plan's source digest `9a1f968145b4bf3e499cbf034c71b73cfb37d1092a4dc7130f702fabddfe4228` matches the local trial sources at GRACE `44c43b6`. The console for `lookahead_inputs_20261220T082603Z` ended with `input_pairs = 8`. This supports matching real CPU inputs on the four fixtures for both model paths. The private receipt has not been independently inspected here.

The supplied `lookahead_gpu_20261220T082603Z` excerpt ends mid-line during the Video-MMMU adaptation preflight. The harness returns a fixed A for every request at that stage. GPU execution, parity, memory and speedup remain unconfirmed. Inspect the existing attempt before considering a retry. The separate [pre-optimization report](../qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) covers the completed non-dynamic screen.

## Original pilot scope

**The 10% queue and answer import stay on hold.** This is a diagnostic for choosing the next experiment. It cannot dispatch a benchmark, create a scoring gate, import an answer or resume an interrupted attempt. Preserve both old queues. Review the failed BF16 attempt privately using the [recovery notes](../qat_w8a16_fastv_576_seed42/video_r010_run.md#historical-recovery-for-the-larger-queue--18-december-2026).

The [runner](../../evaluation/runners/run_video_trial.py) implements `grace_video_execution_trial_v1` separately from the frozen evaluator. Start with **lookahead**. It keeps the original input builder, arithmetic and decoder. It gives a single background thread its own processor and at most one future request. The consumer owns CUDA, ordering and output. A completed producer exception is raised when its request comes due. A consumer failure cancels pending work. Frozen journal decisions have synthetic coverage only. The pilot always generates fresh answers.

## Candidate menu

Choose one per approved comparison. Each changes one setting from the serial reference. [Input options](../../evaluation/protocols/video_trial_inputs.py) and [model paths](../../evaluation/protocols/video_trial_runtime.py) are bound into the receipts.

| Candidate | Change | Interpretation |
|---|---|---|
| `lookahead` | Prepare one next clip during the current generation | Compare complete four-request windows, including the first wait and final answer |
| `reader`, `threads-2`, `threads-4` | Use one reader or vary Decord threads from one | Each thread test keeps both readers |
| `indexed-2`, `indexed-4`, `resize-2`, `resize-4` | Group sampled indices or bicubic resize calls | Preserve full-duration sampling and exact pixels |
| `vision-buffers` | Write pooled output and three DeepStack levels into device buffers | First W8 transfer test, still one group, 512-position chunks and host decoder staging |
| `features`, `boundary` | Keep wide prompt features or selector boundaries on device | Positions, masks and stable selector indices remain on CPU. Boundary applies only to reducers |
| `prefill-1024`, `prefill-2048` | Increase decoder chunk length | Start with the unpruned BF16 path. Check offset masks and ragged tails |
| `vision-2`, `vision-4`, `vision-8` | Increase temporal groups per call | Eight requires reviewed headroom. Stop on cross-shape drift |
| `append-kv`, `mask` | Allocate per-layer KV after selection with 256 slots reserved, or reuse one matching offset mask within a reducer chunk | Consider only after measuring copy or mask costs. Mask reuse leaves BF16 unchanged |

The first pilot covers released BF16 SFT at full retention and packed CE-only LoRA-QAT W8A16 static FastV at 10%, seed 42, BF16 activations, SDPA, batch one. Keep 2 fps, the shared adaptive 576-token-per-group policy, 131,072 positions including 256 output positions, the frozen prompts and source order within a suite. The four source indices are TempCompass 0 and 21, VideoMME 14 and Video-MMMU comprehension 172. Their historical prompt lengths are 1,234, 3,455, 65,603 and 129,952. TempCompass 21 exercises full and partial chunks even at 2,048. This mixed window is a diagnostic workload. A full queue processes suites independently.

## Manual handoff

No server actions have been performed. After authorized synchronization while idle, use the activated GRACE environment and the original smoke reports, offline harness, models and media. Run from GRACE. Model directories default to the same paths as the existing video wrapper. Use the existing `BASE_MODEL_DIR` and `QAT_W8_MODEL_DIR` overrides if needed.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
trial=evaluation.runners.run_video_trial
python -B -m "$trial" plan lookahead
```

First review the allocation for a **CPU-only** input check. The example uses a 48 GiB worker RSS limit. Choose the approved limit for this host. The supervisor also requires 4 GiB available headroom and checks Linux memory availability, cgroup limits where available, RSS and wall time. Only one trial per account and host is allowed. The child can use up to six assigned CPUs, with one Torch intra-op and inter-op thread. Keep the original evaluation idle.

```bash
stamp=$(date -u +%Y%m%dT%H%M%SZ)
cpu=lookahead_inputs_$stamp
python -B -u -m "$trial" inputs lookahead --name "$cpu" --host-gib 48 --minutes 60
```

Require eight input pairs. Check the private `inputs.json` and `exit.json` under `experiments/qat_w8a16_fastv_576_seed42/outputs/video_trials/$cpu/`. The CPU check repeats the frozen offline preflight, checks control sampling and compares media hashes, frame indices, timestamps, rendered chat, resized uint8 pixels, processor sizes, tensors, grid and exact counts. Witness hashing adds work to CPU-stage timings. Use those for diagnosis only. The GPU phase rechecks these identities and the model, environment, policy and source bindings.

**Only after separate GPU approval**, choose one idle A100-SXM4-40GB using the lab ownership workflow. GPU 2 below is an example. The 60-minute maximum includes preflight, model loading, fixed checks and timing. There is no extension, retry or automatic next candidate. Do not launch on a shared device.

```bash
run=lookahead_gpu_$stamp
python -B -u -m "$trial" pilot lookahead --inputs "$cpu" --name "$run" --gpu 2 --host-gib 48 --minutes 60
```

Press Ctrl+C once to stop. Wait for cleanup and verify the worker is gone. Stop on contention, OOM, host pressure, nonfinite values, any failed check, mismatched modalities or budget expiry. The worker checks peak allocation against the smaller of 36 GiB and 90% of device capacity. The allocator also has a conservative fraction limit. A separate monitor checks other compute PIDs and sampled whole-device use below 90%. Sampling can miss brief spikes. Host RSS high-water marks are cumulative within the process. An incomplete attempt is inconclusive. Preserve its files and terminal diagnostics and use a fresh name after review.

## Read the evidence

- [Fixed checks](../../evaluation/tests/check_video_trial.py) warm each side on each question with two forced tokens. Compare exact generated IDs, selections and all layer lengths. Mask and original M-RoPE positions must match exactly. Embeddings and all DeepStack levels must match exactly at unchanged vision shape. Cross-shape vision uses the existing 0.01 absolute and relative tolerance. Logit tolerances are 0.01 for dense and 0.03 for pruned. TempCompass 21 also exercises all 196 packed linears against the sidecar and FP32 reference on full, tail and single-row shapes using unpruned decoder features.
- The short instrumented check reports SDPA operators, mask construction, KV update, concatenation and packed linear scopes. Overlapping inclusive CPU and device times cannot be summed. Transfer counts and source bytes cover explicit Torch tensor copies, including diagnostic captures. They do not measure bus traffic. CUDA profiling must be available. The kernel check cannot certify long-context dispatch.
- Natural EOS windows run reference then candidate, followed by candidate then reference. The worker checks finite logits, times the first synchronized greedy decision and checks exact generation and trace identities. The extra first argmax and finite checks affect both sides. Throughput includes input waits, generation, output decoding and trace checks. It excludes loading, diagnostic profiling, harness scoring and journal writes. The separate method wall times include setup and diagnostics. The original benchmark's 32-token profiles remain unchanged.
- Compare fresh **unscored** questions per GPU-hour, paired ratios, wait, first-token and request time, model stages, per-fixture variation, peak allocated and reserved memory and their changes in GiB. Serial service sums CPU preparation and consumer service. Overlapped request time begins at consumer demand. Two repeats give a range and sample standard deviation. Treat noisy or conflicting changes as inconclusive. Inspect per-fixture results because short and long requests differ substantially.
- No scored throughput, quality, speedup or deployment decision follows automatically. Only consider a repeatable gain beyond timing noise. Real long-input checks on all affected reducers and review of the interrupted job, answer reuse, startup gate, new namespace and scoring contract are required before promotion. Dynamic FastV always replays the prefix. Device cache reuse across its selections is prohibited.

For a completed pilot, run the [diagnostic exporter](../../evaluation/audits/export_video_trial.py) from GRACE. It validates source bindings, CPU receipts, arithmetic, fixed and natural coverage, memory and paired results. It creates a fresh directory under `reports/video_trials/`. Keep the original files private. Review the two exported files for confidentiality and redistribution before any authorized staging or synchronization.

```bash
python -B -m evaluation.audits.export_video_trial export "$run"
# On the receiving machine, substitute the returned directory.
python -B -m evaluation.audits.export_video_trial verify reports/video_trials/RETURNED_DIRECTORY
```

Local verification checks transferred bytes and recomputes the summary. It cannot verify absent media, model files, raw generation or scoring. This bundle has no benchmark completion marker.

## Local evidence and remaining decisions

Starting revisions were Distillation `8c80092` with existing edits, GRACE `be4b952` and LLMC `b765ab1` at their pins. Tests use Python 3.12.14, Torch 2.14.1+cpu, Transformers 5.9.0 and a randomly initialized tiny Qwen3-VL with 28 decoder layers. The CPU tests simulate media with a deterministic reader interface and synthetic processor. They exercise actual PyTorch resize, video encoding and decoder layers. They cannot verify real Decord, packed Triton execution, device placement or GPU memory. The reference plan still verifies 30 jobs and 5,100 scored requests.

The local checks covered 121 distinct tests across the trial, video adapters, launcher, reuse, screening, postquant workers, retention and W8 guards. **118 passed across runs**, including ten new trial tests. The initial temporary environment lacked pandas and Triton. The affected tests passed on rerun with cached packages, including Triton 3.7.1 for CPU guard tests only. Two existing TempCompass task tests errored at the missing pinned `third_party/lmms-eval-v0.7.1` checkout. The Video-MMMU parser test skipped. Leave all three pending in the pinned environment. No checkpoints, real clips or GPU kernels were used locally.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest -v evaluation.tests.test_video_trial
python -B -m evaluation.runners.run_video_trial plan lookahead
bash experiments/qat_w8a16_fastv_576_seed42/run_video_r010.sh plan
```

Keep storage staging, sharing cached media across arms and hardware decoding conditional on measured bottlenecks and approval of destinations or dependencies. Do not admit concurrent clips until measurements establish aggregate host, token, reserved and device budgets. The next concurrency review should distinguish two independent copies from a true shared-model batch with per-request positions, selectors, KV, EOS and journals. Four requests, changes to fixed profiles, Triton tuning, job ordering and any benchmark adoption need a later decision.

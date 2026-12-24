# Video inference optimization

**24 December 2026 · [EXP-022 result and decision](review_20261224.md)**

All 13 stages verified. Carry B+C2+D into the next unscored W8 comparison. The frozen scoring queue remains unchanged. See the [new default, overrides and packed W8 initialization](../packed_w8_speed/README.md).

**Current experiment · [EXP-022 adaptive A–D validation](adaptive_20261223.md)** uses a single GPU launch and one verified review bundle. The independent sweep commands below belong to EXP-020 and EXP-021.

The [comparison review](review_20261223.md) covers 12 completed changes and the separate lookahead pilot. Prioritize GPU-resident features and Decord threads for isolated tests. Pair 7 failed both parity checks and pair 8 was blocked. The pair 6 recovery is complete. No changes have been promoted to scoring.

The [pair 6 recovery guide](recovery_20261221.md) documents the historical stop at 10/16. Its continuation only applies to the original admission failure. The commands below start a fresh comparison.

**Profiler update, 23 December.** Both v3 launchers preserve [separate CPU and CUDA rows](#reading-operator-times-in-v3). No rerun of EXP-020 or EXP-021 is needed for this change.

The [EXP-020 lookahead pilot](video_trial_20261218.md) passed according to the supplied GPU summary. The last clip explained about 96% of the saving. Keep lookahead as a candidate until we test consecutive clips within a suite. The new [launcher](run_validation.py) can return that existing pilot alongside the remaining comparisons without rerunning it.

One launch can test **16 single changes**. Each gets a fresh serial control, even after a faster candidate. No speed result selects the next configuration. Correctness, measured costs and resource limits govern whether work can continue. The [10% evaluation](../qat_w8a16_fastv_576_seed42/video_r010_run.md), answer import and Dynamic FastV remain on hold.

## Two-GPU run on the asset machine

Use the reviewed, synchronized GRACE checkout while the evaluator is idle. Use the same activated environment, offline lmms-eval v0.7.1 checkout, original smoke gate reports, media and model paths as EXP-020. The existing `BASE_MODEL_DIR` and `QAT_W8_MODEL_DIR` overrides work. Keep the original private trial in place. The ordinary plan reads only tracked controls and sources. The recovery plan also reads the previous private receipts.

The [parallel launcher](run_parallel.py) schedules **eight pairs**. Each worker runs one full comparison, including both methods and its own reference, on one GPU. Both input checks must pass before either pilot starts. Both pilots must verify before the next pair. This is independent work on two devices. Each model still handles one clip at a time.

**After synchronization**, from the activated GRACE environment, preview the schedule. Replace 2 and 4 with the two allocated physical indices from `nvidia-smi` in both commands. The plan reads local files and does not check live availability.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
python -B -m experiments.video_inference_optimization.run_parallel plan --gpus 2,4 --host-gib 48
```

**After a successful plan**, use the following command once both devices are idle and the full allocation is approved. This example sets a shared six-hour ceiling.

```bash
run=video_opt_2gpu_$(date -u +%Y%m%dT%H%M%SZ)
python -B -u -m experiments.video_inference_optimization.run_parallel run \
  --name "$run" --gpus 2,4 --host-gib 48 --minutes 360 \
  --include-lookahead lookahead_gpu_20261220T082603Z
```

- Use two distinct idle A100-SXM4-40GB GPUs on one host. The [supervisor](parallel_workers.py) holds the account lock and both cooperative device locks. Keep both devices allocated through the CPU phases. Other users can still access them. A foreign compute process stops the run.
- `--host-gib` is **per worker**. At 48 GiB each, the supervisor requires **more than 100 GiB available** under both host and detected cgroup limits before each phase. It checks both worker RSS peaks and 4 GiB free headroom during execution. Allow at least eight assigned CPUs, preferably twelve. Each worker receives a disjoint set of four to six CPUs, private scratch and a separate Triton cache.
- `--minutes` caps elapsed time for the entire run including input checks. The two workers share a 60-minute cap per phase, shortened by the remaining budget. The controller starts no phase with less than one minute left. Cleanup and export may finish later. At the EXP-020 rate, eight GPU phases would take **3 h 53 min** before CPU checks, contention and waiting for the slower worker. This is an ideal estimate. The six-hour ceiling allows up to 12 allocated GPU-hours.
- The optional `--include-lookahead` verifies the existing pilot before dispatch and includes it separately in the same bundle. Omit it if that evidence was already collected. No prior inference is rerun.

| Pair | First GPU | Second GPU |
|---|---|---|
| 1 | reader | threads-2 |
| 2 | threads-4 | indexed-2 |
| 3 | indexed-4 | resize-2 |
| 4 | resize-4 | vision-buffers |
| 5 | features | boundary |
| 6 | append-kv | mask |
| 7 | prefill-1024 | vision-2 |
| 8 | prefill-2048 | vision-4 |

The two columns keep dependent sizes and the prerequisite cost profiles on their own device. A smaller `--candidates` list filters this schedule without reassigning devices. For example, append `--candidates reader threads-2` to both commands for the first pair only. Each launch requires a fresh name.

### What to watch

1. Look for `Pair 1/8 inputs`, two worker PIDs and `Verified 8 input pairs per candidate`. During CPU input checks both devices can appear idle. The controller prints each private log location. Preflight answers are placeholders.
2. Look for `Pair 1/8 pilot` and two new PIDs. Check the assigned devices with `nvidia-smi`. Each verified pair prints how often both compute PIDs were observed in the same polling cycle. Zero warrants investigation. Check utilization separately.
3. In a second terminal, from GRACE, substitute the printed run name to inspect progress. If checks fail, inspect both affected logs and `exit.json` files. A failure or Ctrl+C cancels both workers and stops later dispatch. Wait for cleanup and confirm the PIDs are gone. Keep failed attempts private and intact.

```bash
tail -f experiments/video_inference_optimization/outputs/RUN_NAME/{reader,threads-2}-pilot/worker.log
```

4. Expect `Pair 8/8 verified`, then `complete 16 / 16 new comparisons` and one `Review bundle` path. An incomplete run exports only fully verified pairs and available failure metadata. Review that single folder for confidentiality before any authorized synchronization. The receiving machine uses the same module and matching sources.

```bash
python -B -m experiments.video_inference_optimization.run_parallel verify \
  reports/video_inference_optimization/RETURNED_DIRECTORY
```

To regenerate a fresh bundle from a finished attempt on the asset machine, use `python -B -m experiments.video_inference_optimization.run_parallel export "$run"`. Keep the raw outputs and worker logs server-side.

**Interpretation.** Compare ratios within each candidate on its assigned GPU. CPU decoding, file-system caching, host bandwidth and power limits can affect both workers. Treat these as concurrent measurements. Confirm promising or noisy changes in isolation before choosing an execution protocol. No twofold speedup is assumed.

## Single-GPU alternative

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
validation=experiments.video_inference_optimization.run_validation
python -B -m "$validation" plan
```

**Budget before launch.** EXP-020 took 1,744.10 seconds for its GPU phase. Multiplying that by 16 gives 7 h 45 min before the separate CPU checks. This is a planning estimate from one measurement. These candidates do not overlap CPU work, and some may take longer. Each input check and each pilot is capped at 60 minutes and the remaining overall budget, rounded down to whole minutes. The total includes startup and CPU checks. Cleanup and export can finish after compute stops.

After approval of the **whole** allocation, choose one idle A100-SXM4-40GB using the lab workflow. The following command illustrates GPU 2, a 48 GiB worker RSS cap and a 720-minute total ceiling. Substitute approved values. The earlier 60-minute pilot approval does not cover this run.

```bash
run=video_opt_$(date -u +%Y%m%dT%H%M%SZ)
python -B -u -m "$validation" run --name "$run" --gpu 2 --host-gib 48 --minutes 720 \
  --include-lookahead lookahead_gpu_20261220T082603Z
```

The optional `--include-lookahead` reads and validates the original private pilot under `experiments/qat_w8a16_fastv_576_seed42/outputs/video_trials/` before new execution. It remains a separate historical comparison. If already collected, omit the option. No new lookahead work is scheduled.

For a smaller allocation, append e.g. `--candidates vision-buffers features boundary` to both commands. Use the same selection for plan and run. The runner enforces the order below. Every run needs a fresh simple name. There is no automatic retry or resume.

## What runs and what can stop it

| Order | Candidates | Comparison against the serial control |
|---|---|---|
| 1–7 | `reader`, `threads-2`, `threads-4`, `indexed-2`, `indexed-4`, `resize-2`, `resize-4` | One reader, Decord thread count, indexed reads or batched bicubic resize. Each varies independently. |
| 8–10 | `vision-buffers`, `features`, `boundary` | Device buffers for pooled and DeepStack outputs, prompt features, or the selection boundary |
| 11–12 | `append-kv`, `mask` | Per-layer KV allocation with a 256-position reserve, or mask reuse within a single chunk |
| 13–14 | `prefill-1024`, `prefill-2048` | Larger decoder chunks against 512, with vision fixed |
| 15–16 | `vision-2`, `vision-4` | Multiple temporal groups per call against one, with 512-position prefill |

- The first completed FastV serial profile on each device must show calls and positive CPU or device time for `DynamicLayer.update` before append-KV and `chunk_attention_mask` before mask reuse. Include an earlier comparison when selecting either. This qualifies a diagnostic only. Inspect the CPU and device times separately before attributing a speedup. The boundary and mask switches affect FastV only. BF16 is an unchanged control for those rows.
- Include 1,024 before 2,048 and two groups before four. A smaller setting must pass before the next size runs. Shape changes are last because earlier BF16 cross-shape comparisons showed drift.
- **Eight groups require review.** Inspect four-group parity, allocation, reserved VRAM and sampled device usage first. Only after reviewing headroom and approving a new budget, use a fresh single-GPU run with `--candidates vision-8 --reviewed-vision-4 PREVIOUS_RUN_NAME`. The launcher verifies the prior CPU and GPU receipts. The operator judges the available margin.
- Multiple clips on one GPU, shared media caches, storage staging and hardware decoding still depend on measured bottlenecks, aggregate budgets or dependency approval. Testing all reducers, within-suite lookahead, combinations and adopting changes for scoring are separate decisions.

Both launchers use the [original worker](../../evaluation/runners/run_video_trial.py) in an isolated CPU process for each candidate. All eight real input comparisons must agree, including sampling, media, pixels, processor tensors, geometry, timestamps and prompts. A separate GPU worker verifies those receipts against the current preflight. It checks released BF16 SFT at full retention and packed CE-only LoRA-QAT W8A16 static FastV at 10%, seed 42, BF16 activations, SDPA, batch one, 2 fps, adaptive 576-token cap per group, 131,072 positions including 256 output positions. The ordered fixtures are TempCompass 0 and 21, VideoMME 14 and Video-MMMU comprehension 172.

The [fixed checks](../../evaluation/tests/check_video_trial.py) compare two forced steps, intermediate tensors, masks, positions, logits, selected IDs, cache history, SDPA and all 196 packed linears. Natural EOS timings alternate reference/candidate then candidate/reference. See [timing boundaries and tolerances](video_trial_20261218.md#read-the-evidence). Compare both paired ratios, per-question waits and time to first token, peak allocated and reserved memory, host RSS and CPU stages. A passing trial means validated unscored execution. It makes no quality or deployment claim.

The single-GPU supervisor limits each worker to six assigned CPUs at most, retains 4 GiB available host headroom and checks the GPU lock, idle state and other compute processes on each GPU phase. For both launchers the allocator ceiling is the smaller of 36 GiB and 90% of capacity. Sampled whole-device use must stay below 90%. Only the single-GPU launcher releases its GPU lock between phases. Keep the same device available throughout. Stop with Ctrl+C once and wait for cleanup. Any failed check, mismatch, pressure, contention, timeout or interruption stops further dispatch. Preserve private diagnostics. No resolution, retention or output limit changes automatically.

## Single-GPU return bundle

Private receipts stay under `experiments/video_inference_optimization/outputs/RUN_NAME/`. The command rechecks the private evidence and prints one fresh directory under `reports/video_inference_optimization/`. It contains a manifest and a curated JSON report per completed candidate, with the old lookahead report if requested. A handled failure exports the validated prefix with status `incomplete`, the affected candidate and phase, and available exit metrics. The failed comparison is excluded. A hard kill or source drift can prevent export.

If a finished run needs a fresh export, use `python -B -m "$validation" export "$run"` on the asset machine with the same sources. Preserve previous bundles. Review the whole new directory for confidentiality and redistribution before any authorized staging or synchronization. Return only that directory through the approved child-first sync workflow. Leave private files, terminal logs, prompts, answers and media on the server.

From GRACE on the receiving machine, use the same sources and substitute the printed directory.

```bash
python -B -m experiments.video_inference_optimization.run_validation verify \
  reports/video_inference_optimization/RETURNED_DIRECTORY
```

Verification checks inventory, hashes, source bindings, paired evidence and recomputed summaries, then prints the speedup range and memory changes. Check the final status and count. A valid partial transfer remains incomplete. Verification cannot inspect absent raw media, weights, predictions or private arithmetic records.

## Reading operator times in v3

The [collector](../../evaluation/protocols/video_trial_profile.py) keeps every matching PyTorch `key_averages()` entry under `operators[operation].rows.cpu` or `.rows.cuda`. Earlier versions overwrote same-name entries in iteration order. A CUDA entry could replace a CPU scope and leave `cpu_us=0`. The old summaries cannot establish which rows existed or recover discarded host timings.

| Field | Interpretation |
|---|---|
| `calls` | Host calls when CPU rows exist, otherwise the CUDA count. The two counts can differ. |
| `cpu_us` | Inclusive CPU scope time. Check `rows.cpu` for missing events. A zero cannot establish zero host cost. |
| `device_us` | Device time attributed to CPU scopes when positive, otherwise the CUDA rows' device time. The two views can cover the same work. |

Rows retain counts, both clocks and the annotation and legacy flags. The verifier recomputes the three summary fields from the rows. A missing or zero host time for a trial scope prints a warning in the private worker log. The measured-cost condition still requires calls and positive time on at least one clock. Keep nested scopes separate. Report speedups from the alternating natural-EOS windows, which run outside the profiler.

On the next approved pilot, check the existing TempCompass 21 receipt from GRACE. Set `run` and `candidate` to the new attempt and comparison names. This inspection uses no GPU.

```bash
python -B - "experiments/video_inference_optimization/outputs/$run/$candidate-pilot/fastv-fixed-1.json" <<'PY'
import json, pathlib, sys
ops = json.loads(pathlib.Path(sys.argv[1]).read_text())['reference']['kernels']['operators']
for key in ('trial.DynamicLayer.update', 'trial.QATW8Linear.forward', 'trial.chunk_attention_mask'):
    op = ops[key]
    print(key, op['calls'], op['cpu_us'], op['device_us'], op['rows'])
PY
```

Expect positive host times for captured CPU scopes. CUDA rows can be empty when PyTorch attributes GPU work to the CPU entry. If host times remain zero, check whether the CPU row exists before using those costs to prioritize optimization.

## Implementation and local checks

Both v3 launchers bind the [protocol](../../evaluation/protocols/video_trial.py) and the new collector to the trial source digest. The [validator](../../evaluation/audits/export_video_trial.py) checks v1/v2 reports against the historical file hashes and still accepts the separate EXP-020 lookahead control. Use the matching original checkout for private re-exports or the historical v1 recovery. A fresh comparison cannot resume across profiler versions. Historical reports, scoring and the shared Triton cache are unchanged.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest -v \
  experiments.video_inference_optimization.test_parallel \
  experiments.video_inference_optimization.test_validation \
  evaluation.tests.test_video_trial_profile evaluation.tests.test_video_trial
```

On 23 December, all 29 checks passed with Python 3.12.14, Torch 2.14.1+cpu and Transformers 5.9.0. The three profiler regressions also passed on Torch 2.5.1+cpu using synthetic CUDA events. A live CPU trace captured all 94 annotated calls with positive host time. Both v3 plans passed and the verified historical review reproduced the same CSV byte for byte. Live CUDA attribution remains unverified.

The two-GPU addition started at Distillation `df8820c`, GRACE `c6e2a86` and LLMC `b765ab1`. Seven additional CPU tests passed. They exercised two simultaneous spawned processes with simulated GPU status, separate CPU and CUDA visibility settings, peer cancellation, memory admission, deadlines, GPU identity changes and full and partial bundle verification. The dry run checked all eight pairs. Actual GPU overlap, timing, device mapping and host pressure remain to be measured.

On 20 December, 40 local tests passed across those two modules plus `test_video_r010_launcher`, `test_reuse_video_r010` and `test_video_reducers`. Starting revisions were Distillation `4ad2bf7` with existing edits, GRACE `e8b87c8` and LLMC `b765ab1`. Python 3.12.14, Torch 2.14.1+cpu and Transformers 5.9.0 ran the synthetic tests. Simulated receipts covered the 16 comparisons, the reviewed extension, old lookahead collection, interruption of dispatch on failure, time limits and tampering. A spawned Python process resolved the new CPU receipt path. Both plans passed and the original queue still has 30 jobs and 5,100 scored requests. Real media, server receipts, packed GPU execution and resource usage remain unverified locally.

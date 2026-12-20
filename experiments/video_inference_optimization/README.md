# Video inference optimization

**20 December 2026 · Unscored GPU validation**

The [EXP-020 lookahead pilot](video_trial_20261218.md) passed according to the supplied GPU summary. The last clip explained about 96% of the saving. Keep lookahead as a candidate until we test consecutive clips within a suite. The new [launcher](run_validation.py) can return that existing pilot alongside the remaining comparisons without rerunning it.

One launch can test **16 single changes**. Each gets a fresh serial control, even after a faster candidate. No speed result selects the next configuration. Correctness, measured costs and resource limits govern whether work can continue. The [10% evaluation](../qat_w8a16_fastv_576_seed42/video_r010_run.md), answer import and Dynamic FastV remain on hold.

## Manual run on the asset machine

Use the reviewed, synchronized GRACE checkout while the evaluator is idle. Use the same activated environment, offline lmms-eval v0.7.1 checkout, original smoke gate reports, media and model paths as EXP-020. The existing `BASE_MODEL_DIR` and `QAT_W8_MODEL_DIR` overrides work. Keep the original private trial in place. The plan reads only tracked controls and sources.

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

- The first completed FastV serial profile must show positive measured CPU time for `DynamicLayer.update` before append-KV and `chunk_attention_mask` before mask reuse. Include an earlier comparison when selecting either. This qualifies a diagnostic only. Inspect the operator times before attributing a speedup. The boundary and mask switches affect FastV only. BF16 is an unchanged control for those rows.
- Include 1,024 before 2,048 and two groups before four. A smaller setting must pass before the next size runs. Shape changes are last because earlier BF16 cross-shape comparisons showed drift.
- **Eight groups require review.** Inspect four-group parity, allocation, reserved VRAM and sampled device usage first. Only after reviewing headroom and approving a new budget, use a fresh run with `--candidates vision-8 --reviewed-vision-4 PREVIOUS_RUN_NAME`. The launcher verifies the prior CPU and GPU receipts. The operator judges the available margin.
- Concurrency, shared media caches, storage staging and hardware decoding still depend on measured bottlenecks, aggregate budgets or dependency approval. Testing all reducers, within-suite lookahead, combinations and adopting changes for scoring are separate decisions.

For each candidate the [original supervisor](../../evaluation/runners/run_video_trial.py) starts an isolated CPU worker. All eight real input comparisons must agree, including sampling, media, pixels, processor tensors, geometry, timestamps and prompts. A separate GPU worker verifies those receipts against the current preflight. It checks released BF16 SFT at full retention and packed CE-only LoRA-QAT W8A16 static FastV at 10%, seed 42, BF16 activations, SDPA, batch one, 2 fps, adaptive 576-token cap per group, 131,072 positions including 256 output positions. The ordered fixtures are TempCompass 0 and 21, VideoMME 14 and Video-MMMU comprehension 172.

The [fixed checks](../../evaluation/tests/check_video_trial.py) compare two forced steps, intermediate tensors, masks, positions, logits, selected IDs, cache history, SDPA and all 196 packed linears. Natural EOS timings alternate reference/candidate then candidate/reference. See [timing boundaries and tolerances](video_trial_20261218.md#read-the-evidence). Compare both paired ratios, per-question waits and time to first token, peak allocated and reserved memory, host RSS and CPU stages. A passing trial means validated unscored execution. It makes no quality or deployment claim.

The supervisor limits each worker to six assigned CPUs at most, retains 4 GiB available host headroom and checks the GPU lock, idle state and other compute processes on each GPU phase. The allocator ceiling is the smaller of 36 GiB and 90% of capacity. Sampled whole-device use must stay below 90%. The GPU lock is released between phases. Keep the same device available throughout. Stop with Ctrl+C once and wait for cleanup. Any failed check, mismatch, pressure, contention, timeout or interruption stops further dispatch. Preserve private diagnostics. No resolution, retention or output limit changes automatically.

## One return bundle

Private receipts stay under `experiments/video_inference_optimization/outputs/RUN_NAME/`. The command rechecks the private evidence and prints one fresh directory under `reports/video_inference_optimization/`. It contains a manifest and a curated JSON report per completed candidate, with the old lookahead report if requested. A handled failure exports the validated prefix with status `incomplete`, the affected candidate and phase, and available exit metrics. The failed comparison is excluded. A hard kill or source drift can prevent export.

If a finished run needs a fresh export, use `python -B -m "$validation" export "$run"` on the asset machine with the same sources. Preserve previous bundles. Review the whole new directory for confidentiality and redistribution before any authorized staging or synchronization. Return only that directory through the approved child-first sync workflow. Leave private files, terminal logs, prompts, answers and media on the server.

From GRACE on the receiving machine, use the same sources and substitute the printed directory.

```bash
python -B -m experiments.video_inference_optimization.run_validation verify \
  reports/video_inference_optimization/RETURNED_DIRECTORY
```

Verification checks inventory, hashes, source bindings, paired evidence and recomputed summaries, then prints the speedup range and memory changes. Check the final status and count. A valid partial transfer remains incomplete. Verification cannot inspect absent raw media, weights, predictions or private arithmetic records.

## Implementation and local checks

The experiment owns the launcher, documentation, tests and new attempts. The [protocol](../../evaluation/protocols/video_trial.py), [input builder](../../evaluation/protocols/video_trial_inputs.py), [runtime](../../evaluation/protocols/video_trial_runtime.py), [validator and exporter](../../evaluation/audits/export_video_trial.py) and frozen W8 configuration stay at their source-bound paths. This preserves the original 76-file digest and permits the EXP-020 export. Historical scoring reports, smoke inputs and the shared Triton cache remain in their original locations.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest -v \
  experiments.video_inference_optimization.test_validation evaluation.tests.test_video_trial
```

On 20 December, 40 local tests passed across those two modules plus `test_video_r010_launcher`, `test_reuse_video_r010` and `test_video_reducers`. Starting revisions were Distillation `4ad2bf7` with existing edits, GRACE `e8b87c8` and LLMC `b765ab1`. Python 3.12.14, Torch 2.14.1+cpu and Transformers 5.9.0 ran the synthetic tests. Simulated receipts covered the 16 comparisons, the reviewed extension, old lookahead collection, interruption of dispatch on failure, time limits and tampering. A spawned Python process resolved the new CPU receipt path. Both plans passed and the original queue still has 30 jobs and 5,100 scored requests. Real media, server receipts, packed GPU execution and resource usage remain unverified locally.

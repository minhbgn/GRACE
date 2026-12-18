# 10% W8 video run and Dynamic FastV check

17 December 2026 · [Launcher](run_video_r010.sh) · [Image results](image_r010_results_20261217.md) · [50% evidence](a1_results_20261217.md)

## Current 50-question screen · 18 December 2026

The [launcher](run_video_r010.sh) now selects [50 fixed questions per Video-MMMU suite](videommmu50_indices.json). See the [timing analysis and sample checks](videommmu50_review.md). This supersedes the larger queue for method development. Keep its interrupted attempts and logs. The new protocol requires its own startup gate and journals. Source hashes changed, so a historical resume requires the exact original evaluator checkout and environment.

After authorized synchronization while idle, use the activated GRACE environment with the pinned lmms-eval v0.7.1 checkout, original smoke reports, models and data. Run manually from GRACE on the server. Check for **50 each** on perception, comprehension and adaptation, **100** VideoMME and **600** TempCompass. Expect **30 jobs, 5,100 scored requests** across released BF16 and five packed W8 reducers, plus 360 separate fixed-output generations.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
video=experiments/qat_w8a16_fastv_576_seed42/run_video_r010.sh
out=${video%/*}/outputs/postquant_videos_bf16_w8_r010_videommmu50
bash "$video" plan
```

For an approved allocation, the example below uses two hours of dispatch on GPU 2 and defers the five expensive Dynamic FastV jobs. Substitute the actual idle GPU IDs and budget. Startup has a separate 45-minute timeout. Check the startup report, then monitor the foreground output. Stop on gate, sampling, memory, completion or worker errors. Review private logs before any retry.

```bash
bash "$video" start 2 --gpus 2 --defer-dynamic
bash "$video" status
```

Press Ctrl+C once and wait for cleanup. Use `bash "$video" resume 2 --gpus 2 --defer-dynamic` to continue with the same screen. Omitting `--defer-dynamic` allows the final five jobs after the other 25 verify. Use `bash "$video" export` only after all 30 jobs verify. Review the new bundle before transfer. Only the new output above is used by this wrapper. The underlying Python runner takes `--video-only --videommmu-50` for this selection.

## Historical recovery for the larger queue · 18 December 2026

**The commands in this section refer to the previous launcher and original checkout only.** The current wrapper cannot resume the old queue.

Use the activated GRACE environment with the pinned lmms-eval v0.7.1 checkout, original smoke reports, models, data and output directory. After the reviewed launcher is synchronized, run these commands manually on the server. Substitute your allocated idle physical GPU IDs and available dispatch hours. Startup and shutdown take additional time.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
video=experiments/qat_w8a16_fastv_576_seed42/run_video_r010.sh
out=${video%/*}/outputs/postquant_videos_bf16_w8_r010
bash "$video" status
```

**Recovery for the reported 17 December attempt.** The traceback reaches the failed-job check for released BF16 Video-MMMU comprehension. The saved exit was nonzero without an interruption flag. This can happen if a worker was killed directly. The traceback does not establish the cause. Review the following files privately and check any other failed attempts in the status output.

```bash
attempt="$out/full/released_bf16/videommmu_comprehension/baseline_r100/attempt_20261217T150432_231520Z"
cat "$attempt/exit.json"
tail -n 60 "$attempt/run.log"
```

If the failures match your manual stop or you have resolved their cause, use the explicit retry below. It permits retrying **all** failed pending jobs. It leaves previous attempts intact and keeps protocol, gate, journal and completion validation enabled. If an error persists, stop and inspect the new log. Keep raw logs and predictions on the server.

```bash
bash "$video" resume 4 --gpus 2,4 --retry-failed
```

If the server still has the old wrapper, the already installed controller supports the same retry directly. Use this alternative only with the original environment and an existing passed gate, after the same log review. Run it in the foreground. Do not synchronize while it is running.

```bash
export BASE_MODEL_DIR="${BASE_MODEL_DIR:-$PWD/models/Qwen3-VL-2B-GRACE-BF16}"
export QAT_W8_MODEL_DIR="${QAT_W8_MODEL_DIR:-$PWD/models/Qwen3-VL-2B-LoRA-QAT-W8A16}"
python -u evaluation/runners/run_postquant_images.py run --video-only --retention 0.10 \
    --output "$out" --gpus 2,4 --budget-hours 4 --retry-failed
```

**To pause**, press **Ctrl+C once in the launching terminal**. Wait for shutdown and the shell prompt. The launcher signals the gate supervisor or dispatch controller and waits. During dispatch the controller stops issuing jobs, terminates its own worker groups and releases reservations. Exit 130 is expected for Ctrl+C or an exhausted dispatch budget. Confirm your worker PIDs have disappeared from `nvidia-smi` before handing back the devices.

**For an ordinary resume**, supply a new wall-time budget and any available matching GPUs, even just one. The runner rechecks completed jobs and skips them. Workers restore the ordered, checksummed rows in private journals. An unfinished question may run again. An interrupted startup with no saved report repeats the startup check. Status may have no prepared queue yet.

```bash
bash "$video" status
bash "$video" resume 2 --gpus 1
```

- `start`, `run` and `resume` all run in the foreground and reuse this same output. For first use, run e.g. `bash "$video" start 4 --gpus 4,2`. The startup check uses only the first listed GPU. Dispatch uses one independent job per listed GPU. The terminal output is also saved to a fresh private `controller_*.log`.
- To defer all five Dynamic FastV jobs, append `--defer-dynamic`. Omit it on a later resume to finish. Use `bash "$video" export` only after all 30 jobs verify. Review the exported bundle before transfer.
- For a still-running **old detached** launch, Ctrl+C in `tail -f` only stops viewing the log. Find the dispatch PID in that controller log, verify your own exact command and output with `ps -p PID -o user,pid,args`, then send `kill -TERM PID` to that controller. Wait for worker exit. A surviving worker can retain the matrix lock. Never remove the lock or attempt files to force a restart.
- Keep the original protocol, source-bound evaluator files, model paths and environment fixed. Synchronize only with no dependent jobs running. A protocol mismatch or corrupt journal requires investigation even with `--retry-failed`.

## Historical scope of the larger queue

The startup gate checks a small image fixture and one TempCompass clip with a 45-minute timeout. A failed check stops dispatch. A saved report is validated again before dispatch. No pilot or scored image jobs are scheduled. Check the logged BF16 cross-shape diagnostic separately from the required matched-shape checks.

The 30 jobs cover all five matched Static 004 subsets, with 1,305 questions per method, 7,830 scored requests and 360 additional fixed-length profile generations. These are the defined video samples. The original datasets are larger. The first 25 jobs evaluate released BF16 at full retention and packed W8 at nominal 10% with static FastV, DART, fixed and adaptive SparseVLM. All 25 must verify before the five Dynamic FastV jobs launch. No training. Unpruned W8 and 50% W8 controls come from Static 004 and Joint 003.

## Dynamic FastV revalidation

The authors’ [FastV forward pass](https://github.com/pkunlp-icler/FastV/blob/main/src/FastV/llava-hf/transformers/src/transformers/models/llama/modeling_llama.py#L929-L1008) takes the last query's head-averaged attention, keeps the highest-scoring visual positions and restores sequence order. The [authors’ explanation](https://github.com/pkunlp-icler/FastV/issues/14) describes per-decision pruning without cache. Their [cached variant](https://github.com/pkunlp-icler/FastV#support-kv-cache) fixes the first selection. The published latency example times the first token. It cannot predict the cost of 32 uncached decisions on a long clip.

Our [video adaptation](../../evaluation/protocols/video_reducers.py) uses K=2, so the second decoder block scores the visual slots and compaction precedes the third. Retaining 10% corresponds to dropping 90%. We aggregate disjoint video spans, preserve timestamps, M-RoPE and DeepStack, keep at least one slot and break ties by original ID. The original uses top-k on a contiguous image span. We compute only the final query's scores from rotated keys. Vision runs once per generation. Each decision uses fresh temporary KV for causal chunking and reranks every candidate. Reusing a pruned cache across decisions would freeze the visual subset.

Previously each generated token concatenated another copy of the original host embeddings. The new path allocates one append buffer after the first continuing decision and copies only subsequent additions. For a 32-token response this cuts full prompt copies for extension from 31 to one. A two-token answer still needs one copy. Full decoder replay, validation scans and temporary KV construction remain expensive. At 50%, 25 of 1,305 video answers exceeded two tokens and consumed 65.6% of dynamic scored model time. The dynamic arm accumulated 42.2 model hours versus 8.45 for static, with identical scores across all five suites. No new GPU timing is available.

## Local checks

On GRACE base `cf25f3e` plus these edits, 51 focused CPU tests passed with Python 3.12, Torch CPU and Transformers 5.9.0. The [new tests](../../evaluation/tests/test_video_reducers.py) compared 32 decisions at both ratios to full eager attention and a cache-free decoder on synthetic Qwen3-VL. Selected IDs and greedy tokens matched, with FP32 logits within tolerance. Across the 512-token boundary on a 28-layer BF16 fixture, logits and indices matched fresh prefix construction exactly. The [queue tests](../../evaluation/tests/test_postquant_images.py) checked phase separation under uneven completion, scope isolation and deferred resume. The wrapper plan verified all 30 jobs against historical receipts. Detached startup, gate failure, status, deferral, resume and export argument routing were tested using mock commands.

Of 47 additional tests, 44 passed, two TempCompass checks could not load the absent pinned lmms-eval checkout and one Video-MMMU parser check skipped for missing source. No server commands ran locally. GPU parity, runtime, peak memory and scoring await the server run.

### Foreground launcher checks · 18 December

On GRACE base `eec5486` with Python 3.14.6, four [launcher tests](../../evaluation/tests/test_video_r010_launcher.py) and seven queue tests passed. The launcher tests use a pseudo-terminal and CPU stand-ins for the gate, GPUs and inference. They exercise the real dispatch signal handlers, cancellation and failed-attempt checks. Run from GRACE with `python -B -m unittest evaluation.tests.test_video_r010_launcher evaluation.tests.test_postquant_images.QueueTests`. All 70 files in the evaluator source lists were unchanged. Server recovery remains unverified.

## Synchronization

Review the launcher, affected runner, protocols, worker, exporter, tests and experiment files in GRACE. After authorized commit, use the parent `bash scripts/sync_push.sh` preview and approved `--apply`. On the server, with no dependent jobs running, review `bash scripts/sync_pull.sh` from Distillation before `bash scripts/sync_pull.sh --apply`. Stop on conflicts or partial sync. Keep the original output in place.

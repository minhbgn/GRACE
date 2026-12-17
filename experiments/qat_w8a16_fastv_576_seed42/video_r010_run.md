# 10% W8 video run and Dynamic FastV check

17 December 2026 · [Launcher](run_video_r010.sh) · [Image results](image_r010_results_20261217.md) · [50% evidence](a1_results_20261217.md)

## Run on the server

After synchronization, use the existing GRACE environment with the pinned lmms-eval v0.7.1 checkout, original image smoke reports, models and datasets. Start from GRACE. The example allows 24 wall hours for dispatch on four allocated GPUs, with startup and shutdown time additional. Adjust to the available allocation. The prior 50% runs took several sessions.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
video=experiments/qat_w8a16_fastv_576_seed42/run_video_r010.sh
bash "$video" start 24
```

The launcher prints a private controller log path. Follow that log until startup succeeds and workers launch. It runs detached via `nohup` and `setsid`. The existing protocol requires a source-bound check on GPU 0 using a small image fixture and one TempCompass clip. This is part of startup with a 45-minute timeout. A failed check stops dispatch. A valid saved check is reused on resume. No pilot or scored image jobs are scheduled. Check the logged BF16 cross-shape diagnostic separately from the required matched-shape checks.

The [runner](../../evaluation/runners/run_postquant_images.py) assigns one independent job per GPU on 0, 1, 2 and 4. The 30 jobs cover all five matched Static 004 subsets, with 1,305 questions per method, 7,830 scored requests and 360 additional fixed-length profile generations. These are the defined video samples. The original datasets are larger. The first 25 jobs evaluate released BF16 at full retention and packed W8 at nominal 10% with static FastV, DART, fixed and adaptive SparseVLM. All 25 must verify before the five Dynamic FastV jobs launch. No training. Unpruned W8 and 50% W8 controls come from Static 004 and Joint 003.

```bash
# In a new GRACE shell, restore the variable first.
video=experiments/qat_w8a16_fastv_576_seed42/run_video_r010.sh
bash "$video" status
# After every job has verified
bash "$video" export
```

- To leave all dynamic jobs for later, use `bash "$video" start 24 --defer-dynamic` in place of the original start. The full export still requires all 30 cells.
- To pause during dispatch, verify the logged dispatch PID with `ps -p PID -o pid,args` and send `kill -TERM PID` to that controller only. Budget expiry also stops workers. Wait for shutdown. To resume, use the ordinary start command with remaining hours. Verified jobs are skipped and interrupted jobs recover journaled rows. Repeated work on the current unfinished question is possible.
- Keep the checkout, output and protocol fixed. If a worker fails, inspect its run log before any explicit retry. The wrapper intentionally leaves automatic failure retries disabled. For a diagnosed worker failure only, use the original runner's `run --video-only --retention 0.10 --gpus 0,1,2,4 --budget-hours HOURS --retry-failed` with the same model environment and output. Avoid syncing during a run.
- The output is `outputs/postquant_videos_bf16_w8_r010` under this experiment. Keep raw logs, private journals and predictions there. Review the exported bundle before any return transfer.

## Dynamic FastV revalidation

The authors’ [FastV forward pass](https://github.com/pkunlp-icler/FastV/blob/main/src/FastV/llava-hf/transformers/src/transformers/models/llama/modeling_llama.py#L929-L1008) takes the last query's head-averaged attention, keeps the highest-scoring visual positions and restores sequence order. The [authors’ explanation](https://github.com/pkunlp-icler/FastV/issues/14) describes per-decision pruning without cache. Their [cached variant](https://github.com/pkunlp-icler/FastV#support-kv-cache) fixes the first selection. The published latency example times the first token. It cannot predict the cost of 32 uncached decisions on a long clip.

Our [video adaptation](../../evaluation/protocols/video_reducers.py) uses K=2, so the second decoder block scores the visual slots and compaction precedes the third. Retaining 10% corresponds to dropping 90%. We aggregate disjoint video spans, preserve timestamps, M-RoPE and DeepStack, keep at least one slot and break ties by original ID. The original uses top-k on a contiguous image span. We compute only the final query's scores from rotated keys. Vision runs once per generation. Each decision uses fresh temporary KV for causal chunking and reranks every candidate. Reusing a pruned cache across decisions would freeze the visual subset.

Previously each generated token concatenated another copy of the original host embeddings. The new path allocates one append buffer after the first continuing decision and copies only subsequent additions. For a 32-token response this cuts full prompt copies for extension from 31 to one. A two-token answer still needs one copy. Full decoder replay, validation scans and temporary KV construction remain expensive. At 50%, 25 of 1,305 video answers exceeded two tokens and consumed 65.6% of dynamic scored model time. The dynamic arm accumulated 42.2 model hours versus 8.45 for static, with identical scores across all five suites. No new GPU timing is available.

## Local checks

On GRACE base `cf25f3e` plus these edits, 51 focused CPU tests passed with Python 3.12, Torch CPU and Transformers 5.9.0. The [new tests](../../evaluation/tests/test_video_reducers.py) compared 32 decisions at both ratios to full eager attention and a cache-free decoder on synthetic Qwen3-VL. Selected IDs and greedy tokens matched, with FP32 logits within tolerance. Across the 512-token boundary on a 28-layer BF16 fixture, logits and indices matched fresh prefix construction exactly. The [queue tests](../../evaluation/tests/test_postquant_images.py) checked phase separation under uneven completion, scope isolation and deferred resume. The wrapper plan verified all 30 jobs against historical receipts. Detached startup, gate failure, status, deferral, resume and export argument routing were tested using mock commands.

Of 47 additional tests, 44 passed, two TempCompass checks could not load the absent pinned lmms-eval checkout and one Video-MMMU parser check skipped for missing source. No server commands ran locally. GPU parity, runtime, peak memory and scoring await the server run.

## Manual synchronization before launch

From the local Distillation root, review the child diff and the new files, including the two previously untracked image summaries. The child must be clean for the normal sync. If approving these exact files, use the following commands.

```bash
g=reproduction/GRACE
e=experiments/qat_w8a16_fastv_576_seed42
files=(evaluation/protocols/{postquant_images,video_reducers}.py
       evaluation/runners/run_postquant_images.py
       evaluation/tests/{test_postquant_images,test_video_reducers}.py
       "$e"/{run_video_r010.sh,video_r010_run.md,image_r010_results_20261217.md,image_r010_results_20261217.csv})
git -C "$g" status -sb
git -C "$g" add -- "${files[@]}"
git -C "$g" diff --cached --check
git -C "$g" diff --cached --stat
git -C "$g" diff --cached -- "${files[@]}"
```

After review, commit those paths and preview synchronization. Apply after reviewing the preview.

```bash
git -C "$g" commit -m "Review 10% images and queue video-only evaluation with dynamic replay last" -- "${files[@]}"
bash scripts/sync_push.sh
bash scripts/sync_push.sh --apply
```

On the server, from the Distillation root and with no dependent jobs running, use `bash scripts/sync_pull.sh` followed by `bash scripts/sync_pull.sh --apply` after reviewing the preview. Stop on any conflict or partial sync. Then use the launch commands above.

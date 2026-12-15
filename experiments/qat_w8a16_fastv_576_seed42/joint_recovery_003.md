# Joint 003 recovery · 15 December 2026

Joint 002 stopped during SparseVLM video prefill. The supplied traceback identifies the old 256 MiB guard. It does not identify the exact question, matrix dimensions or free GPU memory. Preserve the entire 002 output, original image smoke gates and Static 004 controls. Use the same GRACE environment, model, assets, scoring, 2 fps and approved device and wall budgets as [the joint evaluation](joint_run_20261213.md).

## Manual server procedure

Use these commands only after review, authorized synchronization and shutdown of dependent processes. From the server's Distillation root, preview `bash scripts/sync_pull.sh` and apply with `bash scripts/sync_pull.sh --apply` after review. Stop on divergence or partial sync. No local agent operates the server.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
git status -sb
runner=evaluation/runners/run_postquant_images.py
opts=(--with-video --recover-002)
python "$runner" check "${opts[@]}"
python "$runner" status "${opts[@]}"
```

Check is CPU-only. It reads the 002 journals and may take time. Verify the completed cells, question counts, partially saved prefixes and printed failure indices before proceeding. Stop on unexpected counts, a missing failure, source drift or any validation error. The 48 cells and 113,200 requests in `plan` describe the combined scope. The new inference count at first launch is 113,200 minus the saved count. A failed generation without an intact journal entry starts from the beginning of that question.

The following steps require GPU approval. Use one idle matching A100 for the new gate. Substitute the approved index for 0. This bounded fixture checks the new code, including both SparseVLM storage paths, outside benchmark scoring.

```bash
nvidia-smi
free -h
df -h .
timeout --signal=TERM --kill-after=30s 30m python "$runner" gate "${opts[@]}" --gpus 0
```

Require a pass, `priority_storage_checked=true`, and review the vision diagnostics under `experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_joint_003/video_gate/`. The short fixture cannot establish memory requirements for the failed clip. For the approved run, set `GPUS` to the available matching indices and `BUDGET_HOURS` to this invocation's positive wall allowance.

```bash
python "$runner" run "${opts[@]}" --gpus "${GPUS:?Set approved idle indices}" \
  --budget-hours "${BUDGET_HOURS:?Set approved hours}"
```

Use the same run command after a budget stop or Ctrl-C, with remaining devices and hours. Use `status` above from another shell with the same variables. The historical parent watcher assumes 002 and counts local completion markers only. Use the runner's 003 status for this recovery. Leave 002 untouched. No `--retry-failed` is needed for its diagnosed failure. If a 003 worker fails, inspect its specific attempt before any retry. Keep private logs and predictions on the server.

After all cells verify, export and follow the [review and transfer rules](../../evaluation/docs/README_run_audit_handoff.md).

```bash
python "$runner" export "${opts[@]}"
```

The fresh `reports/run_audits/postquant_joint_003_*` bundle includes both protocols and video gates, origin counts per cell, original 002 file hashes, merged numeric shards and `sensitivity.json`. Verify the reviewed transfer with `python evaluation/audits/export_run_audit.py verify BUNDLE`. This verifies payload bytes only.

## What changes

- [Recovery](../../evaluation/protocols/joint_recovery.py) requires the original GRACE 9f3650a source maps, matched scientific fields and valid original gate. It checks completion hashes and journal checksums, order, identity and coverage while holding a shared lock on 002. Completed cells stay in place. Partial journals retain their original binding and precede new 003 records. Workers restore the saved responses and timings, then score the merged stream. Only an incomplete trailing write may be ignored.
- [SparseVLM](../../evaluation/protocols/video_reducers.py) keeps the original concatenation through 256 MiB. Above that size it preallocates one contiguous FP32 output and writes identical eight-rater blocks in order, including a short final block. Global softmax, rater selection, matrix rank and tolerances, ranking, pruning, recycling, decoding and scoring stay unchanged. The first selector still sees the full visual sequence.
- The dense table and rank workspace still scale with input size. Admission estimates four matrix sizes plus 1 GiB against remaining allocation budget. The measured peak limit remains the lower of 36 GiB and 90% of device memory. The estimate cannot guarantee CUDA feasibility. Stop on insufficient headroom, OOM, gate mismatch or changed inputs. Preserve the failed attempt.
- Latency includes selector work. Allocator behavior, device and host load may differ. The existing 002 gate did not exercise this storage path. The new gate forces it on the small comparison clip and requires identical ranks, membership, recycling and agreement with the dense reference and greedy checks.

## Sensitivity analysis

The primary result includes every frozen question. The export identifies observed 002 video question failures from worker status and active request events, isolates the matrix-limit failures, and separately identifies questions whose recorded SparseVLM table exceeds 256 MiB in either arm. An interrupted peer or unstarted question alone supplies no evidence of failure. Multiple failing arms count once per suite and question. Per-attempt evidence stays in the protocol.

For each flag, compare all questions, the flagged subset and the complement on identical IDs across all four methods and both Static 004 controls. The report gives each video suite and pooled video, with raw and expansion-weighted results. The pooled sample weights each question equally before weighting. Subset estimates normalize by included weight. Model time excludes retries, profiling, preprocessing and scoring. Speedup divides summed control seconds by summed method seconds. Time saved is one minus the reciprocal speedup, expressed as a percentage.

The inclusion effect subtracts the result excluding flagged questions from the full result. Inspect the change in accuracy gap and time saved in percentage points, and the change in speedup. A sign reversal matters even with few failures. Exploratory paired 95% normal intervals use a delete-one-video jackknife, keeping all questions for one video together. They are omitted with fewer than two distinct videos in either group. Small groups, post hoc selection, cross-run timing, sample design and multiple comparisons limit inference. These intervals cannot establish causal or confirmatory significance.

## Local evidence

The CPU environment used Torch 2.14.1+cpu and Transformers 5.9.0 with cached packages isolated under /tmp. [Regression tests](../../evaluation/tests/test_joint_recovery.py) use synthetic journals and a tiny randomly initialized Qwen3-VL. Seed 42 produced a 525 × 127,872 FP32 table of 268,531,200 bytes, numerical rank 525 and 63,936 fixed survivors. First and final blocks matched the old computation exactly. The two 28-layer selector fixtures checked both storage paths. A separate dry analysis exercised all 1,305 Static 004 questions with control values standing in for unmeasured arms. These checks establish no GPU or quality result.

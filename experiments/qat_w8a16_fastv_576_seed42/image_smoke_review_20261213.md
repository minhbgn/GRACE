# Image smoke review and resumable full run · 13 December 2026

For the subsequent combined evaluation use the [joint run guide](joint_run_20261213.md).
The commands below without `--with-video` remain image-only.

**Both correctness gates and the six-cell smoke passed.** The user chose the four new methods on all supported single-image questions with matched [static 004](static_004_review_20261213.md) controls. The full run awaits synchronization, asset checks and a manual GPU launch. No video, training, calibration, FP16 or new control inference is included.

## Returned evidence

The [smoke bundle](../../reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/audit.json) verified all 51 payloads. Manifest SHA-256 is `7c54a101c9956a1f4c15f7a321de1cf082888ca814f364a04183f59c28a8375c`. GRACE at gate and export was `ce0fe7e`. Local review started at parent `3ae7610`, GRACE `cc3f5d0`, LLMC `b765ab1`. The 42 matrix sources, 10 W8 sources and 9 supplemental sources match. Static 004 and this smoke have identical recorded checkpoint, sidecar and image asset receipts. The exporter verified raw completion hashes on the server. Local verification cannot independently rescore private predictions or rehash the model and data. External image inventory uses path, size and mtime.

- The [W8 gate](../../reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/gate.json) passed 196 packed modules and 1,764 audited calls. All eight dynamic native and fixed-subset checks recorded zero maximum logit differences. Re-entry counts after the first decision were 11, 6, 6, 5, 8, 5 and 3. Dense-versus-packed logit RMS remains 0.06727 under the v3 nonblocking diagnostic. Pruned replay shares production logic.
- The [feature gate](../../reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/feature_reduction_gate.json) binds the original W8 report. Each method passed four native and four pruned checks with zero recorded maximum differences and exact repeats. From 90 tokens, DART kept 44 and fixed SparseVLM kept 45. Adaptive SparseVLM produced 49, 28 and 17 with 2, 1 and 1 recycled clusters.
- GPU 0 was an NVIDIA A100-SXM4-40GB. Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0, SDPA, seed 42, packed W8 group 128, BF16 activations, greedy generation up to 256 tokens, 4,096–589,824 pixels. See the [protocol](../../reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/protocol.json) and [comparison](../../reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/comparison.json).

Each arm scored **1/3** under deterministic local MMStar scoring. All 18 requests generated two tokens with positive fused W8 calls, zero INT4 calls and no cutoffs. Original visual lengths were 192, 176 and 176. All three dynamic first selections matched static FastV and the corresponding 004 selections. Later re-entry was 15, 16 and 14. The fixed-32 column uses one warmup and three measured repeats per question. Model time includes vision, selection, prefill and decoding. The smoke is too small to estimate benchmark quality or establish a speedup.

| Arm | Final visual tokens | Mean decoder token-layers | Mean selector ms | Mean model ms | Fixed-32 s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 192 / 176 / 176 | 7,075 | — | 115.67 | 1.113 | 2.748 |
| FastV | 96 / 88 / 88 | 4,717 | 1.25 | 110.45 | 1.095 | 2.738 |
| Dynamic FastV | 96 / 88 / 88 | 9,407 | 2.40 | 134.02 | 1.912 | 2.738 |
| DART | 100 / 92 / 92 | 4,821 | 20.67 | 133.41 | 1.118 | 2.738 |
| Fixed SparseVLM | 96 / 88 / 88 | 4,717 | 18.39 | 133.29 | 1.122 | 2.738 |
| Adaptive SparseVLM | 49 / 53 / 44 | 4,042 | 53.72 | 167.22 | 1.157 | 2.738 |

Dynamic replay increased decoder work. Adaptive selection used fewer token-layers and had the highest selector time. Retain those costs. Nominal 0.5 means a per-pivot quota plus image pivots for DART and a per-event deletion strength for adaptive SparseVLM. Inspect actual budgets. Static 004 ScienceQA had one baseline and three FastV cutoffs. Review cutoffs before interpreting scores.

## Full image policy and controls

Use [the dedicated runner](../../evaluation/runners/run_postquant_images.py). The ordinary matrix lacks the full single-image filter, the old pilot validator assumes static budgets, and the general queue retries whole cells. The new controller keeps the gated sources unchanged and reuses the existing evaluator and scorer. The reviewed static runner difference adds feature dispatch and gate handling. Its baseline and static generation paths are unchanged. All 26,995 static pairs have matching visual/text counts and expected per-layer FastV budgets.

There are 28 cells, 107,980 scored requests, and 336 extra fixed-profile generations including warmups. Suite order is SEED-Bench image (14,233), MMBench (4,329 rows in 1,164 circular groups), AI2D (3,088), ScienceQA (2,017), MMStar (1,500), HallusionBench (951), MMMU (877). Within each suite the order is dynamic FastV, DART, fixed SparseVLM and adaptive SparseVLM. All use the smoke settings. Match the exact eligible indices, source and sample identities, scoring, input geometry and policy to static 004. The export reports score deltas against both archived controls. Treat times as cross-run observations. Device, host contention and restart warmup effects can differ.

## Get the launcher onto the server

If the changes are still local, review these exact GRACE paths from the Distillation root. Only commit and synchronize with authorization. Keep unrelated parent edits and the saved stash untouched. Stop at any unexpected staging, conflict or partial sync.

```bash
d=experiments/qat_w8a16_fastv_576_seed42
git -C reproduction/GRACE status -sb
git -C reproduction/GRACE add -- \
  evaluation/audits/export_postquant_images.py \
  evaluation/protocols/postquant_images.py \
  evaluation/runners/run_postquant_images.py \
  evaluation/workers/postquant_images.py \
  evaluation/tests/test_postquant_images.py \
  evaluation/protocols/postquant_videos.py \
  evaluation/protocols/postquant_video_worker.py \
  evaluation/protocols/video_reducers.py \
  evaluation/workers/postquant_videos.py \
  evaluation/tests/video_fastv_checks.py \
  evaluation/tests/check_video_reducers.py \
  evaluation/tests/test_video_reducers.py \
  "$d/joint_run_20261213.md" \
  "$d/IMPLEMENTATION.md" "$d/README.md" "$d/image_smoke_review_20261213.md"
git -C reproduction/GRACE diff --cached --check
git -C reproduction/GRACE diff --cached
```

After reviewing the staged changes, commit and preview. Review the preview before applying.

```bash
git -C reproduction/GRACE commit -m "Review image smoke and add resumable image and video evaluation for four methods"
bash scripts/sync_push.sh
```

```bash
bash scripts/sync_push.sh --apply
```

On the server, after all dependent jobs have exited, preview from the parent and review before applying.

```bash
cd /raid/bgnminh/Distillation
bash scripts/sync_pull.sh
```

```bash
bash scripts/sync_pull.sh --apply
git submodule status
git -C reproduction/GRACE status -sb
```

## Manual server commands

After reviewed commit and synchronization, use the same GRACE environment and the original server smoke reports. Do not pull during an active dependent run. The runner expects the original `outputs/postquant_image_smoke_20261213T065659Z_2FzJyq/{w8,features}/report.json` under this experiment. For a moved attempt use `--original PATH` on check, run and export. A curated gate cannot be substituted.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
runner=evaluation/runners/run_postquant_images.py
git status -sb
nvidia-smi
python "$runner" plan
python "$runner" check
```

Check validates the original gates, assets, code, harness, population and existing completions without inference. Run repeats the checks and acquires only specified idle matching A100 devices. The default run directory is `experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_images_001/full`. Keep it unchanged across restarts. A new experiment would require a new `--output` parent. Inspect host RAM and disk availability for four simultaneous model loads and uncompressed private checkpoints.

Static 004 used 4,896 model seconds for its baseline image arm. Scaling that by the four smoke model-time ratios suggests about 6.7 aggregate GPU-hours of model execution. These three short requests do not capture the full length distribution, load, scoring, I/O or contention. The example below proposes a four-hour wall ceiling on four GPUs (up to 16 GPU-hours plus shutdown). Choose the approved allowance before launch.

```bash
python "$runner" run --gpus 0,1,2,4 --budget-hours 4
```

From another terminal, check status with the following command. The display uses live worker progress. The last request can still be awaiting scoring and checkpointing.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
python evaluation/runners/run_postquant_images.py status
```

### Stop and resume with a different device list

1. Press **Ctrl-C once** in the controller terminal. Wait for shutdown and confirm the devices are free with `nvidia-smi`. The controller handles SIGINT, SIGTERM and SIGHUP, stops dispatch and terminates only its own active worker groups. Exit 130 is expected for operator or budget stops. Avoid forced termination. A surviving worker retains the output lock.
2. Keep the same checkout, assets, environment and output. Use any remaining idle matching GPUs. The next example assumes 0 and 1 remain available. Budget hours apply per invocation. Set the remaining authorized wall allowance explicitly and account for earlier GPU time.
3. Resume using the same run command. Each free device takes the next unfinished cell in the original order. The controller verifies completion hashes. A new attempt restores the contiguous checksummed scored prefix, skips those inputs, continues profiling by original index, and merges all rows for full scoring. A torn final write can replay one question per active worker. Earlier attempts remain intact. Each question keeps its actual GPU and hashed device ID in the exported telemetry. No live hot removal or question-level parallelism within a cell is implemented.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
runner=evaluation/runners/run_postquant_images.py
nvidia-smi
python "$runner" status
python "$runner" run --gpus 0,1 --budget-hours "${REMAINING_HOURS:?Set the remaining approved wall hours}"
```

A failed worker stops the queue. Inspect its private `run.log`, `status.json` and `exit.json`. A diagnosed, resolved transient failure requires an explicit `--retry-failed` on run. Never override changed evidence or a failed gate. Preserve source changes for a fresh run. A completed cell without a marker after interruption can be revalidated from its saved rows. The final runtime report counts calls in the latest process. Use the individual question records for all-device totals.

### Export after all 28 cells pass

```bash
python "$runner" export
```

The [dedicated collector](../../evaluation/audits/export_postquant_images.py) verifies the original completion artifacts, reconciles checkpoint rows with telemetry and checks both passed gates. It writes a new verified bundle under `reports/run_audits/` with gzipped numeric shards, a 5 MiB file bound and 512 MiB total bound. Review size, confidentiality, redistribution and Git attributes using the [handoff guide](../../evaluation/docs/README_run_audit_handoff.md). Keep private journals, predictions and logs on the server. Collection failures require diagnosis of the saved run only. On receipt verify with `python evaluation/audits/export_run_audit.py verify BUNDLE`.

## Local validation limits

The CPU tests use a temporary environment, Torch 2.14.1 CPU, Transformers 5.9.0 and Triton 3.7.1. Four real CPU subprocesses were interrupted and the unfinished queue resumed with two device labels. A synthetic MMStar test drives the native script, scorer and completion/export path with model and CUDA calls replaced. It restores one question and completes two on a new device. Tests also reject corrupted evidence and stop on failure and budget expiry. Actual CUDA interruption, server preflight, sustained memory and disk usage and full benchmark results remain unverified.

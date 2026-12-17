# A1 follow-up at 10% nominal visual retention

17 December 2026 · [Joint launcher](../../evaluation/runners/run_postquant_images.py) · [50% results](a1_results_20261217.md)

The supervisor suggested testing a lower retention point to measure the accuracy and speed trade-off. Keep the five reduced arms on the same packed QAT W8A16 checkpoint as the 50% run. Run the authors' released BF16 SFT checkpoint as a separate unpruned reference. Static 004 provides the unpruned packed W8 control.

| Model | Methods | Nominal retention |
|---|---|---:|
| Released BF16 SFT | Baseline | 100% |
| Packed QAT W8A16 | Static FastV, dynamic FastV, DART, fixed SparseVLM, adaptive SparseVLM | 10% by default |

All six arms use the same 26,995 supported single-image rows across seven suites and the same 1,305 sampled questions across five video suites. The joint plan covers 72 cells and 169,800 scored requests, plus 864 fixed-length profile generations including warmups. The image cap is 576 merged tokens. The video protocol retains 2 fps, single-group vision streaming, the shared spatial budget, 512-token decoder chunks and 256 reserved output tokens. Use the previous A100-SXM4-40GB environment, pinned lmms-eval v0.7.1, SDPA, BF16 activations, seed 42 and greedy decoding.

## Optimized follow-up

[Returned W4 trace analysis and optimization checks](retention_runtime_20261217.md).
Use a fresh output directory. The explicit `_opt01` suffix below separates
this run from any earlier preflight with the same ratio. Keep the same options
for every action. If this directory already contains another protocol, stop
and preserve it.

After approved review and commit of the GRACE changes, use
`bash scripts/sync_push.sh` at the laptop Distillation root. Review the
preview before `bash scripts/sync_push.sh --apply`. At the server Distillation
root use `bash scripts/sync_pull.sh`, review the pins, then
`bash scripts/sync_pull.sh --apply`. Stop on a dirty child, divergent history,
conflicts or any partial sync. Keep other GPU jobs off this checkout during sync.

## Server commands

Use the reviewed, synchronized revision in the existing GRACE environment. Keep the original image smoke reports under the experiment's outputs directory and the tracked Static 004, Joint 003 and image smoke bundles. For relocated raw smoke reports, add `--original PATH` to the options array. Avoid checkout changes during the run.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
export BASE_MODEL_DIR="$PWD/models/Qwen3-VL-2B-GRACE-BF16"
export QAT_W8_MODEL_DIR="$PWD/models/Qwen3-VL-2B-LoRA-QAT-W8A16"
runner=evaluation/runners/run_postquant_images.py
out=experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_joint_bf16_w8_r010_opt01
opts=(--with-video --retention 0.10 --output "$out")
git status -sb
git rev-parse HEAD
nvidia-smi
free -h
df -h .
python "$runner" plan "${opts[@]}" &&
python "$runner" check "${opts[@]}"
```

Choose an idle, allocated device. Stop on any failed check. The example below uses GPU 0 with a 45-minute gate ceiling.

```bash
timeout --signal=TERM --kill-after=30s 45m python "$runner" gate "${opts[@]}" --gpus 0
```

Review the gate output before running the queue. The original W8 arithmetic and 50% smoke receipts establish provenance. The new gate exercises BF16 generation, W8 image checks at the requested ratio, streamed vision and video replay on the first matched TempCompass clip. Inspect the native BF16 cross-shape diagnostic separately from the matched-shape checks. A short fixture cannot establish long-clip feasibility or benchmark speed.

The image gate also checks all five optimized paths against the previous
implementation at the requested retention. Stop on any disagreement. Inspect
the per-method median decoder times in milliseconds using the same shell.

```bash
python - "$out/video_gate/report.json" <<'PYTIME'
import json, statistics, sys
with open(sys.argv[1]) as stream:
    report = json.load(stream)
assert report['status'] == 'passed' and report['retention'] == 0.10
for method, result in report['images']['optimized_prefill'].items():
    old, new = [1000 * statistics.median(result[k]) for k in ('reference_seconds','optimized_seconds')]
    print(f"{method:18} kept={result['retained_visual_tokens']:4}  old={old:8.2f} ms  new={new:8.2f} ms  {old/new:.3f}x")
PYTIME
```

Each timing covers four forced output steps on one shared image feature
tensor. The gate alternates execution order over four pairs per method.
Review regressions before a long run. The ratios exclude vision, media
preparation and scoring. They do not estimate full benchmark speed.

Set GPUS to the assigned idle indices and BUDGET_HOURS to the approved positive wall hours for this invocation. Maximum aggregate GPU-hours during dispatch equal the number of devices times this allowance, plus shutdown. Account separately for preflight, gate and export. The previous 50% timings cannot predict the new queue's runtime.

```bash
python "$runner" run "${opts[@]}" --gpus "${GPUS:?Set allocated GPU indices}" \
  --budget-hours "${BUDGET_HOURS:?Set approved wall hours}"
```

Run status in another GRACE shell. After all 72 cells verify, run export.

```bash
out=experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_joint_bf16_w8_r010_opt01
python evaluation/runners/run_postquant_images.py status --with-video --retention 0.10 --output "$out"
# After all cells complete
python evaluation/runners/run_postquant_images.py export --with-video --retention 0.10 --output "$out"
```

The default output is `experiments/qat_w8a16_fastv_576_seed42/outputs/postquant_joint_bf16_w8_r010`. Ctrl-C once or budget expiry stops owned workers. Resume using the same ratio, scope, checkout and paths with the remaining approved hours. The GPU list may change. Investigate failed workers before using `--retry-failed`. Preserve the gate, private journals, raw predictions and logs on the server.

For another nominal fraction, choose a different output directory or omit `--output` for the automatic name. Use the same `--retention` on every command, including status and export. For example, 0.25 selects a separate r025 output. Omitting the flag defaults to 0.10. The gate requires evidence of physical reduction, so a ratio so high that the fixture retains every token can fail. Omit `--with-video` throughout for images only. The historical flags `--legacy-r50` and `--recover-002` are for old four-method queues with frozen sources. They cannot select this follow-up.

## Review

The export writes a fresh verified bundle under `reports/run_audits/`. Review it under the [handoff procedure](../../evaluation/docs/README_run_audit_handoff.md) before any authorized transfer. Verify received files with `python evaluation/audits/export_run_audit.py verify BUNDLE`. Only the server exporter can check the original completion hashes.

In `comparison.json`, score changes are new minus reference in percentage points. Model speedup divides the reference's total model seconds by the new total. Compare each reducer against unpruned W8 and its own 50% result for pruning effects. The BF16 comparison also changes weights and execution. Timings can vary with session, device and host load. Inspect cutoffs, output lengths, peak memory, video request times and sample versus weighted scores separately.

FastV and fixed SparseVLM round the nominal visual count with a minimum of one. DART adds image pivots to its per-pivot quotas. Adaptive SparseVLM applies deletion strength 1 − r at each of three stages and recycles some dropped tokens. Report actual counts and per-layer work alongside nominal retention. Lower retention alone cannot establish speedup.

## Local validation of the optimized integration

On 17 December the joint `plan` with the explicit output above verified
72 jobs and 169,800 scored requests. The local CPU regression suite ran 100
tests with 99 passing. The exact pinned Video-MMMU parser was unavailable,
so its test was skipped. The synthetic tests cover 10% and 50% with full
576-token image parity and fractional video replay. Use the GPU gate above
before measuring production results.

## Earlier launcher validation on 17 December

The default joint plan and explicit `--retention 0.10` each produced 72 jobs and 169,800 scored requests. The 674-file Joint 003 manifest verified locally. Its W8 identity and all 48 follow-up sample identities, counts and metrics match the corresponding archived controls.

The local checkout used GRACE `4dc4374` plus the uncommitted follow-up changes, Python 3.12.14, Torch 2.14.1 CPU and Transformers 5.9.0. The final focused run passed 46 tests with one pinned Video-MMMU parser test skipped. It covered the launcher, image and video workers, static and joint protocols, recovery and export. The broader 152-test run passed 147 initially. Two additional tests passed on retry with the locally cached Triton package. Two TempCompass checks require the absent lmms-eval v0.7.1 checkout and the same Video-MMMU test was skipped.

A synthetic 28-layer BF16 model on the seven-group 1,134-visual-token fixture kept 113 tokens for both FastV variants and fixed SparseVLM, 116 for DART and four final anchors for adaptive SparseVLM at nominal 0.10. These counts test the implementation. Real checkpoint execution, long-clip memory, scores and speed remain unverified.

## Optional local commit checklist

For a laptop checkout where these changes are still uncommitted, review
the following paths from GRACE. Use this only with explicit commit approval
and an empty index. Stop on unrelated changes. Check every file including
the two new Python modules and the runtime report.

```bash
exp=experiments/qat_w8a16_fastv_576_seed42
files=(
  evaluation/protocols/{postquant_images,postquant_videos,retention_images,video_reducers}.py
  evaluation/runners/run_postquant_images.py
  evaluation/tests/{check_video_reducers,test_postquant_images,test_retention_images,test_video_reducers}.py
  evaluation/workers/{postquant_images,postquant_videos}.py
  "$exp/retention_followup.md" "$exp/retention_runtime_20261217.md"
)
git status -sb
git diff --cached --quiet && git add -- "${files[@]}"
git diff --cached --check
git diff --cached --stat
git diff --cached
# Only after reviewing the complete index
git commit -m "Optimize W8 image prefill and sparse selection for the retention follow-up"
```

The parent review notes are separate local files. Use the parent sync
procedure above for the exact GRACE Gitlink after approval.

# Static FastV pilot: step 3

**10 December 2026. Implemented locally; GPU results pending.** The user authorized
this bounded pilot after local dynamic FastV implementation, and requested both
task performance and runtime comparisons. DART/SparseVLM remain the next separate
step. No server execution, training, export or kernel changes are part of this work.

**Local validation:** 131 CPU checks pass in 26.145 s, including real tiny parquet
fixtures, all seven evaluator mains with fake generation, circular scoring,
population/packed-call/layer-budget guards, cutoff stopping, paired reporting,
export and existing W8/static/dynamic regressions. See the
[source-hashed receipt and test-only scorer setup](../../experiments/qat_w8a16_fastv_576_seed42/local_static_pilot_cpu_validation_20261210.json).
The two exact-commit scorer files and their import dependencies were provided in
the temporary local test environment; the complete server harness/assets remain
unverified here. No repository dependency initialization or runtime guard bypass
was used. Bash syntax, launcher plan and missing-gate rejection also pass.

## Current command

From GRACE root, inspect without model/data/GPU access:

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh plan
```

After reviewed synchronization, the user manually runs the following on an idle
A100 in the existing GRACE environment. This is a proposed execution packet for
budget review: **one GPU, at most 20 minutes for a needed gate, then two hours
total for the matrix**. The agent has not launched it.

First choose a **passed exact-source** BF16 v3 gate for SDPA/score layer 1.
Step 2 changed shared gate-critical sources, so the original smoke's gate cannot
authorize this checkout. If no matching gate has since passed, prepare a fresh
one in an unused directory (a dynamic gate is not required for this static pilot):

```bash
timeout --signal=TERM --kill-after=30s 20m python evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png --attn sdpa --score-layer 1 \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/gate_static_pilot_sdpa_bf16_001
```

Only after that report has `status: passed`, set its actual path and run:

```bash
export W8_GATE=experiments/qat_w8a16_fastv_576_seed42/outputs/gate_static_pilot_sdpa_bf16_001/report.json
export GPU=0
bash experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh check
bash experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh run
```

The runner validates the gate's exact source/model/precision/backend before any
matrix worker. This step 3 change leaves all ten gate-critical source bytes
unchanged from step 2; a matching gate obtained after step 2 may be reused.
`check` validates local populations/export/assets on CPU; it does not validate
CUDA execution or replace the gate. BF16 is enforced for this packet;
`--allow-fp16` defaults false in the general runner and is rejected in pilot mode.

Use `PILOT_OUTPUT=...` for a fresh output root if the default is occupied by
another protocol. `PILOT_SAMPLES` may select 1..128 units per suite; default 32
is the reviewed proposal. Changing the bounds needs the usual budget review.
The same environment settings must be retained for `summarize` and `export`.
Do not replace the gate, alter the frozen protocol, or restart a timed-out pilot
automatically. Incomplete/timeout/OOM/cutoff evidence must be reviewed first.

## Frozen population and controls

Fourteen cells: seven image suites × **packed W8 no pruning (r100)** and
**the same packed W8 with static FastV r50 after zero-based score layer 1**.
The control uses native cached decoder generation through the shared measured
runner, with no token selection. Both arms load the same learned-scale export,
native processor, pixel bounds 4,096..589,824, seed 42, greedy batch-one decoding,
and 256-token generation ceiling, including MMMU MC. No dense/fake-W8 control,
old W4 scores, resolution/uniform/merge or dynamic-method cells fill these rows.

`packed` means signed INT8 weight codes and learned FP32 scales with the existing
Triton W8A16 kernel and tile-local BF16 dequantization/FP32 accumulation. It is
actual compact-weight execution, not BF16-storage fake-quantized linear layers.
It does not imply native INT8 tensor-core arithmetic or a deployment-speed claim;
vision and the LM head retain the existing BF16 policy. Every scored request must
have positive fused W8 calls. Layer counts must show no pruning in the control
and the exact static half-budget after layer 1 in FastV.

The CPU preflight freezes source indices and label/ID hashes in
`protocol.policy.image_pilot` and `datasets/SUITE.json`. Selection ranks eligible
sampling units by SHA256(seed, suite, unit), takes 32, and restores original
dataset order. Every arm uses those exact indices. Existing prefix-smoke and
full-evaluation behavior remains available outside pilot mode.

| Suite | Sampling/scoring policy |
| --- | --- |
| HallusionBench | Single-image rows with image bytes; rule aAcc on this image subset |
| MMBench | 32 base questions, retaining every supplied circular rotation; strict all-rotation accuracy on selected complete groups |
| ScienceQA | Image-bearing test questions only; subset accuracy |
| AI2D | Single-image question rows; subset accuracy, original fallback IDs preserved |
| MMMU | Validation rows with exactly one image under the existing reference/fallback rules; native deterministic MC/open scoring |
| SEEDBench image | Existing image-only source population; subset accuracy |
| MMStar | Image questions; subset overall accuracy |

These are single-image development subsets, not full-suite scores or a
representative/stratified benchmark. Text-only controls and MMMU multi-image
questions are outside this pilot. No category balance or statistical equivalence
is asserted. Unresolved answers count against task performance.

Default bounds: **at most 640 scored requests** (32 × six suites plus at most
128 MMBench rotations, each with two arms). The first three requests per cell
also run one warmup and three measured 32-token generations: at most **168 extra
profile generations**. Actual counts and source identities are printed and
frozen before execution. No retention/layer sweep or video work is included.
Dispatch is serial on one GPU and stops after the first failed cell or output
cutoff. A cell with a cutoff can be execution-complete; its quality result needs
review and later cells remain pending. OOM, invalid population/scoring, missing
packed calls, incorrect token budgets and failed gate checks prevent acceptance.

## Accuracy and runtime comparison

Read `outputs/static_pilot_sdpa_bf16_001/pilot_32/comparison.md` and
`comparison.json`. Each suite reports its own metric, control/FastV scores,
**FastV minus control in percentage points**, mean actual model seconds,
**control / FastV actual-generation speedup**, and **control / FastV fixed-output
speedup**. A ratio above one is faster; a negative score delta is worse.
No average across unlike tasks is used.

Actual model time includes vision/embedding, selection, prefill and decode,
excluding model/data loading and processor work. It uses each answer's actual
length: shorter answers can lower latency, so output tokens and cutoffs accompany
the comparison. Fixed-output timing includes selector cost and uses exactly
32 output tokens for each measured repeat. Detailed telemetry retains component
times, per-question repeats, visual/text counts, layer/KV counts and peak CUDA
allocation. The audit also retains request/worker timings, whose scope includes
profiles/loading respectively; do not treat those as ordinary answer latency.

The prior three-question smoke had equal 33.33% scores and fixed-profile
1.129542/1.161887 s (control/FastV), **0.972162x**. It establishes no speedup and
does not predict long-answer costs. The pilot retains negative accuracy/runtime
results. Review paired quality loss, cutoffs, parsing, pruning and device/runtime
cost before approving a larger population or drawing efficiency conclusions.

After a fully completed matrix, export without rerunning inference:

```bash
bash experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh export
```

Return the entire generated curated bundle through the existing reviewed
[audit handoff/synchronization workflow](README_run_audit_handoff.md). Raw data,
weights, predictions and logs stay on the server. The exporter binds completions
to the frozen subset and retains numeric accuracy/runtime evidence; local
`verify` checks transferred bytes, not independent rescoring or a new gate pass.

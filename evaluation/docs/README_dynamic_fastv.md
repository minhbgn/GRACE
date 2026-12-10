# Dynamic FastV: step 2 implementation

**Current sequencing update:** the user has now authorized step 3 preparation;
see the [static pilot packet](README_static_fastv_pilot.md). The method and
step-2 validation evidence below remain unchanged; DART/SparseVLM are later work.

**10 December 2026. Local implementation; GPU validation pending.** The user
authorized step 2 after the static smoke review. This guide is the current
dynamic-method entry point. Historical static-gate/repair commands remain in
the experiment handoff. Stop after step 2; the bounded static pilot and
DART/SparseVLM are separate next steps.

Local validation: **106 CPU tests pass in 23.151 s**; the
[source-hashed record](../../experiments/qat_w8a16_fastv_576_seed42/local_dynamic_fastv_cpu_validation_20261210.json)
lists the test command, environment, coverage and limits. The initial broader
run found missing Torchvision in the temporary local environment; restoring
the matching CPU version fixed that existing processor test without project
or server dependency changes.

## Execution contract

Select `--methods dynamic_fastv`. The initial adaptation uses **uncached
full-prefix reranking**: encode vision once; for every output decision replay
all original prompt embeddings plus generated text, score with the current
prefix's final query, and compact after the chosen scoring layer. All original
visual candidates remain available on every replay. Discarded candidates can
return with their original M-RoPE coordinates and DeepStack features. No earlier
pruned hidden states or KV tensors are reused. This is an adaptation, not a
claim of reproducing an upstream cached dynamic implementation.

The default diagnostic matches static FastV: 50% retention, zero-based score
layer 1, compaction before layer 2, `max(1, round(N * retention))` with stable ID
ties, original sequence order and all text retained. Only batch-one, unpadded,
single-image inference is supported; video, multiple images and padding fail
explicitly. The checkpoint remains frozen CE-only LoRA-QAT W8A16. BF16 is the
default; `--allow-fp16` remains false unless explicitly supplied and cannot
waive arithmetic failures. No training, export, kernel or dependency recipe
changes are required on the server.

`retentions 1,.5` creates the shared **cached** W8 baseline and the uncached
dynamic r50 row. Dynamic 100% is tested directly in correctness checks against
native uncached logits and cached greedy generation. The matrix's r100 row is
not a dynamic reranking run.

## Cost and evidence

Per-question telemetry records every prefix length, selected original visual
IDs/positions, newly active candidates relative to the previous decision,
per-layer token counts, selector/assembly time and total decoder token-layer
work. `prefill_token_layer_workload` still describes only the first decision.
`decoder_token_layer_workload` covers the full request for cached and dynamic
methods; `decode_recompute_token_layer_workload` isolates dynamic replay work
after the first decision. These are token-layer counts, not FLOPs estimates.
The comparison aggregates recomputation and selector metrics when present.

Dynamic `decode_seconds` includes full-prefix recomputation. Fixed-output
profiles compare the complete method cost with the cached baseline, so any
slowdown is part of this implementation's cost. Zero final KV bytes means no
persistent decoder KV; original visual/text embeddings, generated embeddings,
DeepStack features and temporary activations still occupy memory. Peak CUDA
allocation is measured by the existing runner. No speedup or quality claim
follows from CPU correctness or retained-token counts.

The audit exporter retains all dynamic numerical traces and the execution-mode
label while filtering generated token IDs and sample content. Use the existing
[run audit handoff](README_run_audit_handoff.md) after a completed user-run matrix.

## Proposed manual validation packet — not launched

Inspect the plan locally or on the server from GRACE root; this requires no GPU:

```bash
python evaluation/runners/run_token_reduction_matrix.py plan \
  --experiment experiments/qat_w8a16_fastv_576_seed42/experiment.json \
  --models qat_w8 --suites mmstar --methods dynamic_fastv --retentions 1,.5 \
  --fastv-score-layer 1 --w8-runtime packed --attn sdpa --smoke 3 \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/paired_dynamic_sdpa_bf16_001
```

**GPU commands below require the normal execution/budget approval and reviewed
synchronization first.** Never synchronize into an active dependent job.
Shared runtime/gate sources changed, so the old passed static gate remains
historical evidence and will fail the exact-source guard for this checkout.
Do not edit its hashes or reuse its output directory. A fresh v3 gate must also
contain `checks.dynamic_fastv.status: passed` for this backend/layer/mode;
static-only evidence is rejected for dynamic execution. Any requested dynamic
failure or unrun check fails the overall gate. Original tolerances are unchanged.

After approval, manually confirm an available A100 and run from GRACE root in
the existing environment. Proposed bounds: one A100, 20 minutes for the gate,
then at most 30 minutes for a three-question paired smoke **only if the gate
passes**. Stop on correctness, scoring/completion, OOM or timeout failure:

```bash
timeout 20m python evaluation/tests/check_fastv_w8.py \
  --gpu 0 --model "${QAT_W8_MODEL_DIR:-models/Qwen3-VL-2B-LoRA-QAT-W8A16}" \
  --image qwen-vl-finetune/demo/images/10149.png --attn sdpa --score-layer 1 \
  --check-dynamic-fastv \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/gate_dynamic_sdpa_bf16_001
```

The supplemental gate checks eight full-retention prefixes against the native
uncached decoder, greedy decisions, each r50 decision against a fixed-subset
replay, exact per-step budgets, deterministic repeated requests and telemetry.
Pruned replay shares the static decoder implementation; it is a structural
check, not an independent quality oracle. CPU fixtures additionally force
candidate re-entry, inspect positions/pending DeepStack and reject KV writes.

Only after `report.json` reports overall `status: passed` **and** the dynamic
check passes, run the approved paired smoke:

```bash
timeout 30m python evaluation/runners/run_token_reduction_matrix.py run \
  --gpu 0 --experiment experiments/qat_w8a16_fastv_576_seed42/experiment.json \
  --models qat_w8 --suites mmstar --methods dynamic_fastv --retentions 1,.5 \
  --fastv-score-layer 1 --w8-runtime packed --attn sdpa --smoke 3 \
  --w8-gate experiments/qat_w8a16_fastv_576_seed42/outputs/gate_dynamic_sdpa_bf16_001/report.json \
  --output experiments/qat_w8a16_fastv_576_seed42/outputs/paired_dynamic_sdpa_bf16_001
```

Use a fresh numbered directory if either destination already exists. Return
the gate's diagnostic summary/progress on failure. For a completed matrix:

```bash
python evaluation/audits/export_run_audit.py \
  experiments/qat_w8a16_fastv_576_seed42/outputs/paired_dynamic_sdpa_bf16_001
```

Review and synchronize the entire curated bundle using the handoff guide.
No pretrained-model GPU check, benchmark, latency or memory result has been
obtained by the local agent. This packet does not authorize new GPU execution.

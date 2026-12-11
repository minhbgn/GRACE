# DART and SparseVLM on frozen QAT W8 — local implementation

11 December 2026. The user reports step 3 complete and the FastV server run in
progress, and explicitly authorizes DART/SparseVLM development while results
are pending. This is local implementation. No server execution, additional GPU
budget, synchronization, training, export or dependency change is implied.
Keep the active server checkout untouched until its dependent job finishes.

The implementations support Transformers **5.9.0**, eval/inference mode,
batch one, unpadded **single-image** prompts, original Qwen3-VL M-RoPE and
DeepStack. Video, multiple images and padded batches are rejected. BF16 is the
default; FP16 tensors, FP16 model parameters and FP16 autocast require the
existing explicit `--allow-fp16` opt-in and matching precision-scoped gates.

| Matrix method | Implemented behavior | Meaning of nominal `r` |
|---|---|---|
| `dart` | K-L1 image/text pivots, sequential least-cosine-duplicate selection, one prefill event | `floor(N*r/P)` candidates per pivot **plus image pivots**, capped by availability |
| `sparsevlm_fixed` | Visually relevant text raters and one attention-ranking event; no recycling | Exact `max(1, round(N*r))`; explicitly a fixed-budget ablation |
| `sparsevlm` | Frozen text raters, rank-adaptive pruning at successive layers, density-peak recycling | Per-event deletion strength `lambda=1-r`, **not final K/N** |

The full SparseVLM **adaptation includes all three mechanisms**, but is not an
authors' benchmark reproduction. Select events, rank tolerance and recycling
parameters explicitly in [feature_reduction.json](../../experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json).
Its proposed layers are zero-based score layers 1/5/14; compaction follows
their outputs, before layers 2/6/15. DART/fixed use score layer 1. These are
Qwen3-VL transfer settings, not a validated optimal configuration.

The paper/code differences and our choices matter:

- **DART** reference is the authors' Qwen2.5-VL implementation at
  [`0c888673198b0f2784053a5686f95a519ceef209`](https://github.com/ZichenWen1/DART/tree/0c888673198b0f2784053a5686f95a519ceef209).
  Preserve the reference `list(set(image_pivots + text_pivots))` pivot order;
  sorting pivots changes this sequential algorithm. Record the actual order.
  Break ranking ties by input ID, cap undersized pivot/candidate pools, and
  keep at least one visual token. These safeguards are explicit adaptations.
  Cosine features use final decoder normalization of the selected layer output;
  pivot keys come from that layer's input with Qwen3-VL K norm and M-RoPE,
  without repeating GQA heads. At N=576, r=.5 and four pivots per modality,
  the ordinary unclipped count is **292**, not 288.
- **SparseVLM** reference is original SparseVLM before the SparseVLM+ merge,
  [`b9619e61a6f840d7aa9817eadd68bb5e84ce7b95`](https://github.com/Gumpest/SparseVLMs/tree/b9619e61a6f840d7aa9817eadd68bb5e84ce7b95).
  The [paper](https://arxiv.org/html/2410.04417v2) describes rank adaptation;
  the pinned score helper uses preset budgets. `sparsevlm` implements the
  paper's rank rule with explicit FP32 rank tolerances and floor deletion
  rounding, retaining at least one token. It does not claim preset-budget
  equivalence. The separate fixed variant tests the ranking operation at a
  specified K and does not claim to reproduce the full staged reference.
- Raters use projected visual versus post-image text embeddings, softmax over
  text, then above-mean visual relevance as in author code. Flat relevance
  falls back to the first highest scorer. Keep these original rater IDs at
  every later event, remapping them to the compact physical sequence.
- Ranking probes use the selected layer's Q/K norm, original M-RoPE, GQA and
  causal **all-key** softmax, averaged over heads before selecting visual keys.
  FP32 probes differ from reduced-precision attention output rounding; the
  extra projections, rank/SVD and clustering cost are included in selector
  timing and model latency. No dense attention backend fallback is installed.
- Recycle the highest-scoring dropped pool with
  `min(dropped, floor(dropped*tau)+1)` sources and
  `min(sources, floor(sources*theta)+1)` centers. Density neighborhoods include
  self with k=center count, following the reference helper. Stable ID density
  ties replace its random noise. Nearest-center assignment uses Euclidean
  distance as in code; paper prose specifies cosine. Reconstruction uses the
  paper's **sum**, while pinned code averages. These differences are recorded
  explicitly; no numerical paper reproduction is claimed.
- Recycled tokens keep their center's original M-RoPE coordinates. Pending
  DeepStack levels are summed with exactly the same groups as hidden states.
  Earlier layer KV remains intact; later layers cache their own shorter input.
  Cache length invariants and frozen-plan uncached replay check decode behavior.
  Synthetic tokens represent groups: retained-position/visual-ID fields refer
  to **anchors**; `selection_events[].visual_lineage` contains represented IDs.

[Pinned provenance](../provenance/feature_reduction/references.json) records
source hashes and Apache-2.0 licenses. Small fixtures contain synthetic tensors
and outputs from the unmodified author DART selector and SparseVLM ranking
helper. No model, benchmark data, author model implementation or paper text is
vendored. New implementations are independent Qwen3-VL code.

## Current command: inspect the local plan

From GRACE root, in the existing evaluation environment:

```bash
python evaluation/runners/run_token_reduction_matrix.py plan \
  --experiment experiments/qat_w8a16_fastv_576_seed42/experiment.json \
  --models qat_w8 --suites mmstar \
  --methods dart,sparsevlm_fixed,sparsevlm --retentions 1,.5 \
  --reduction-config experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json \
  --w8-runtime packed --attn sdpa --smoke 3
```

This prints a plan and launches no GPU work. The four proposed cells share a
fresh no-pruning control. Compare **actual** per-layer visual counts,
token-layer workload, output lengths, selector cost, latency and memory;
equal nominal r does not establish equal workloads across methods.

Local CPU verification:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest \
  evaluation.tests.test_feature_reduction \
  evaluation.tests.test_fastv evaluation.tests.test_dynamic_fastv \
  evaluation.tests.test_fastv_matrix evaluation.tests.test_export_run_audit \
  evaluation.tests.test_postquant_static evaluation.tests.test_video_fastv
```

## Later manual GPU validation, after FastV review and packet approval

`evaluation/tests/check_feature_reduction.py` is the supplemental bounded gate:
one approved local image, seed 42, four teacher-forced/cached output decisions
per check, all requested method/config/r combinations. It loads actual packed
W8, checks native no-pruning parity and exact greedy choices, frozen-plan
pruned replay, repeat determinism, positive W8 calls and physical reduction.
Choose an image with enough visual tokens for pruning/recycling to occur.
The replay shares the new decoder loop; it is structural evidence, not an
independent pruning-quality oracle. CPU fixtures separately check selection,
attention probes, grouping, positions and DeepStack alignment.

The proposed command takes `--gpu N --model PATH --image FILE --output NEW_DIR
--w8-gate REPORT --reduction-config CONFIG --methods dart,sparsevlm_fixed,sparsevlm
--retentions .5 --attn sdpa --w8-runtime packed`. No GPU command has been run or
requested in this implementation step. Review ownership, image, timeout and
budget before the user runs that packet; stop if any gate fails and preserve
the new failed directory.

A future matrix `run` requires both the existing **unchanged** matching W8 gate
and `--reduction-gate` from this new check. The latter binds the exact W8 report
hash, method configurations, precision/backend/runtime and all new source
hashes. It does not replace arithmetic validation or certify quality. Failed
or stale gates are rejected before dispatch. New sources do not change any of
the ten W8 gate-critical files; the matrix runner and audit collector do change.
Old matrix protocols must remain unchanged and may reject resumption under
new runner hashes. Never synchronize into the active server job.

For a completed, manually approved future matrix, the existing handoff remains
`python evaluation/audits/export_run_audit.py RUN_FOLDER`. It also finds and
exports the supplemental gate by exact hash and retains numeric rank, pivot,
lineage, layer and KV traces. `--reduction-gate PATH` handles an externally moved
supplemental gate. Follow [the review/synchronization rules](README_run_audit_handoff.md);
prompts, generated token IDs and raw predictions remain server-side.

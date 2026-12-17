# After A1 · Design choices and supervisor discussion

17 December 2026 · Use **after** the separate [results review](IMPLEMENTATION.md#results-only-handoff). These are discussion notes. No follow-up experiment has been selected or authorized.

**Which visual information can the model discard at a useful cost, and when would training help?** A1 tests inference-time reduction on a frozen model. A2 asks whether later queries need access to different evidence. B1 asks whether the model can learn to work with a fixed reduction rule. Keep those questions separate when explaining the contribution.

## What had A1 already established before Joint 003?

The observations below come from [Static 004](static_004_review_20261213.md) and the [three-question MMStar smoke](image_smoke_review_20261213.md). Treat them as the starting point for discussion. The final Joint 003 findings belong in their own report.

| Earlier observation | Design implication | What would challenge it? |
|---|---|---|
| Static FastV at half retention lowered all seven observed image scores by 1.89–6.20 percentage points (pp). ScienceQA had cutoff and parsing issues. | A uniform half-budget needs a task-level justification. | A different ranking rule preserves quality at comparable work, or the loss concentrates in identifiable inputs. |
| Across the image mix, decoder token-layers fell 39.8%. Model speedup was 1.107× overall and 0.990× without SEED-Bench image. | Check who benefits from shorter sequences. Selection, compaction, vision and kernel efficiency affect the realized saving. | A within-suite gain persists for short inputs and equal output lengths across workloads. |
| Five frozen video samples showed roughly 1.25–1.99× model speedups. Several score differences relied on few changed answers, and two Video-MMMU splits had cap hits. | Long prefill merits a separate assessment. Quality equivalence remains open. | Request-level overhead erases the saving, or matched uncertainty and cutoff checks expose unacceptable harm. |
| Static FastV generated exactly two tokens on 99.68% of image rows. In the smoke, later dynamic decisions reintroduced visual tokens. | Check when the scored answer is determined. Reselection after an answer followed by EOS has little opportunity to help. | On genuinely multi-step answers, later access changes scored outcomes after matched first decisions. |

The [experiment design](IMPLEMENTATION.md#current-design) fixes the CE-only LoRA-QAT W8A16 export initialized from released BF16 SFT. Within that checkpoint we can compare inference policies. A precision interaction would require matched full and reduced evaluations at another precision. The [historical W4 study](../qat_int4_token_reduction_576_seed42/REPORT.md) and older training scores cannot fill that role by themselves.

## Which mechanism does each comparison test?

| Comparison | Most defensible question | Main alternative explanation |
|---|---|---|
| Packed full W8 vs each reducer | What quality and resource trade-off does the complete policy deliver? | Different output lengths, cutoffs, scoring or run conditions can affect the measured difference. |
| Static FastV vs fixed SparseVLM | Does changing the ranking signal help at the same layer and rounded token count? | The attention probes cost different amounts. Verify actual layer counts before calling budgets equal. |
| Static vs dynamic FastV | Can reconsidering the original candidates improve later decisions? | Dynamic replay also changes computation and caching. Check first-decision agreement, answer changes and output length. Re-entry alone establishes only that selection changed. |
| DART vs a single-stage ranker | Is diversity useful at comparable decoder work? | DART adds image pivots to rounded quotas. Equal nominal retention can give different counts. |
| Adaptive vs fixed SparseVLM | Does the complete multi-stage policy improve the trade-off? | Rank, schedule, survivor counts and recycling change together. Isolating recycling would require a matched ablation. |

Use observed per-layer counts, decode work, selector cost and peak memory alongside nominal retention. A token-layer counts one sequence position processed by one decoder layer. It omits vision and does not price attention or memory traffic. One operating point per method supports a scatter plot. A budget curve requires multiple measured points for the same method.

## Decision tree 1 · Is there a useful operating point?

Apply separately to each intended image and video workload. Write down the tolerated quality loss, minimum useful time saving **or** memory reduction, and any unacceptable suite regression. These are supervisor decisions. Label choices made after inspecting results as exploratory. Keep inconclusive cases visible.

1. **Can we trust the comparison?** If identities, populations, gates or scoring disagree, hold the affected claim. If cutoffs, GPU changes or [002 recovery sensitivity](joint_recovery_003.md#sensitivity-analysis) change its direction, show both estimates and explain the uncertainty. Otherwise continue.
2. **Does a resource saving matter for this workload?**
   - **No.** Locate the dominant cost in vision, selection, prefill, decode or request overhead. Keep a useful negative result. Stop that setting unless one specific change could plausibly remove the bottleneck. Extra training alone cannot remove prefix replay.
   - **Only for long inputs.** Check length bins within suites and with equal output lengths. Consider the [length-dependent bypass](README.md#future-investigation-of-input-length-adaptive-pruning) only if the pattern persists. Learn a cutoff on development data and test it on disjoint examples against full and fixed policies. The 256-token bin edge is a hypothesis. Video needs separate evidence.
   - **Yes.** Continue to quality.
3. **Is quality acceptable, including uncertainty and the worst affected suite?**
   - **Yes.** Prefer the simplest policy among comparable candidates. Retain alternatives if one saves memory and another saves time. Confirm any policy chosen from these results on held-out data before recommending deployment.
   - **Uncertain.** Identify the smallest missing measurement that would change the decision. A small or imprecise loss cannot establish equivalence.
   - **No.** Consider one milder budget, such as 75% retention for a fixed-count selector, **or** one later scoring layer. Hold the other factor fixed. If a useful operating point still loses quality, use the second tree.

## Decision tree 2 · Later access or training adaptation?

1. **Is there evidence that later queries need different tokens?** Compare immediate-answer and genuinely multi-step cases. Check truncation, answer timing, first-step agreement, positions and cache semantics. If only short answers are available, record that the hypothesis remains unresolved.
2. **Does dynamic selection recover the loss?** On the same cases define `L = score(full) − score(static)` and `G = score(dynamic) − score(static)` in pp. Report both. Use `G / L` only for a meaningful positive loss. The earlier discussion used `L ≥ 5 pp` and recovery of at least half as provisional screens for multi-step cases. They are neither acceptance criteria nor guarantees of a useful speedup. Check paired uncertainty and the additional cost.
3. **Choose the question for supervisor review.**
   - Credible later recovery with expensive replay motivates a bounded A2 feasibility check.
   - A persistent loss under a cheap, repeatable fixed rule motivates B1 after the A2 review. Weak evidence for later retrieval is a reason to keep that review short.
   - If the evidence supports neither mechanism, present the A1 trade-off and stop or narrow the question. Both follow-ups remain proposals for discussion.

### A2 · Can later queries regain evidence without replaying the prefix?

Limit the initial feasibility review to one proposed working day after supervisor feedback. At one candidate layer, hold prefill and full KV storage fixed and compare fixed versus query-dependent reads at the same active-key budget. Preserve causal masking, grouped-query attention, original multimodal positions and DeepStack alignment. Report active keys per query separately from stored KV bytes.

A dense masked reference can check semantics. A speed claim needs measured sparse execution on the target hardware. Check kernel availability, memory headroom and backward support for any trainable branch. A Native Sparse Attention (NSA) adaptation with learned compression, selected blocks and a local window would require separate training controls. Defer it if retrieval evidence, the execution path or the available budget is inadequate. Record the specific blocker.

### B1 · Can pruning-aware CE-QAT recover lost quality?

Choose one prompt-only, single-stage rule with a fixed budget. Static FastV is the fallback. Consider fixed SparseVLM or DART if the matched evidence justifies the extra complexity. Fix the rule while allowing the selected IDs to change with the model. Confirm a common trainable start and optimizer policy. The packed export alone cannot establish resumable training state.

| Training from the same start | Full-token evaluation | Same pruned evaluation |
|---|---|---|
| No additional training | E0 | E1 |
| Additional dense CE-QAT | E4 | E2 |
| Additional pruning-aware CE-QAT | E5 | E3 |

**E3 − E2** estimates the benefit of pruning exposure at equal additional training. **E3 − E1** includes the benefit of extra updates. **E5 − E4** tests the cost of specialization with full context restored. Match examples and order, updates, seed, trainable parameters, optimizer, quantization and export. Report GPU-hours separately. Reuse E0/E1 only for a matching start and protocol.

Before scaling, check that the selector cannot see supervised answers, shifted labels remain aligned, gathered states carry finite gradients, intended parameters update and full retention preserves outputs. Compare the [QAT-LoRA forward](../../qwen-vl-finetune/qwenvl/train/qat_modules.py#L289) with the [constrained trainer’s merge and bake](../../qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L290). Validate the packed evaluation path. Stop if the common start, training parity or physical savings cannot be established. Keep distillation, learned controllers and combined sparse/pruned training outside this first comparison.

## Supervisor preparation

Bring a one-page summary and a technical appendix. Fill these in **after** the independent analysis. Lead with the strongest supported finding and its strongest counterexample.

| One-page item | What to bring |
|---|---|
| Question and scope | One sentence on the frozen model, six arms, seven image suites and five sampled video workloads. Mark missing or unmatched comparisons explicitly. |
| Evidence | Separate image and video panels. For each policy show score change from full W8, actual retention or work, model speedup and peak allocated memory. Label sample scores, weighted estimates and request times distinctly. |
| Figure | Plot score change against measured model time per workload. Annotate the baseline, the best-supported trade-off and one failure. Put layer counts, selector and prefill/decode breakdowns in the appendix. |
| Robustness | Show the conclusion with and without SEED-Bench image, and with and without flagged video questions. Include uncertainty, cutoffs and how many answers changed where paired records permit. |
| Decision | Offer one next experiment or a reason to stop. Specify the hypothesis, matched control, smallest test, proposed GPU-hour ceiling and the result that would change the recommendation. |

**Rehearse three questions.** Why might halving tokens fail to halve latency? Which comparison best isolates the ranking rule? What evidence would distinguish missing later visual information from a model that needs training under pruning?

**Ask the supervisor to settle** the priority workload, acceptable task loss, resource target and whether one bounded follow-up is justified. Capture the decision, dissenting evidence and stopping condition before opening implementation work.

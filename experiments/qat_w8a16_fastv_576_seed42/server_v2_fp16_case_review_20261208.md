# V2 failure classified from the full report — 8 December 2026

The subsequently supplied `logs/report.json` identifies the synthetic cases
missing from the earlier compact summary. This is analysis of the existing
user-operated attempt, not a new run. Original logs, acceptance rules and failed
status remain unchanged.

## Evidence and provenance

- GRACE source: `7bbf1c05ef42fb025acfc7f0d0d0069f40421668`, clean in the
  supplied report. All eight reported critical-source hashes match that commit.
  Seven match the current local files; the local gate-contract file has the
  previously documented reporting-only changes, not an acceptance revision.
- Attempt: 09:23:28–09:24:24 UTC / 17:23:28–17:24:24 SGT, PID 893274.
  A100-SXM4-40GB, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0, SDPA,
  score layer 1, seed 42. Source/model/image/environment/check identities agree
  between the full report and compact summary. Model assets are unavailable
  locally; their recorded hashes were compared, not recomputed from assets.
- 58 synthetic cases: **56 pass**. BF16: **29/29**; FP16: **27/29**.
  Both failures use random inputs and the real MLP down-projection dimensions.

| Input rows M | Input K | Output N | Dtype | Failed elements | RMS error | Reference RMS | Max absolute error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | 6144 | 2048 | FP16 | 1 / 67,584 | 0.00754944 | 100.633736 | 0.5 |
| 577 | 6144 | 2048 | FP16 | 3 / 1,181,696 | 0.00794486 | 101.666420 | 0.5 |

The two normalized RMS errors are 0.000075019 and 0.000078146 (about
0.0075% and 0.0078%). Both use the original `rtol=atol=.002`. BF16 synthetic
tolerance is `.02`, and actual-linear tolerance is `.03`; their passing counts
do not establish greater BF16 accuracy under the stricter FP16 threshold.
All zero/cancellation cases and the M=1 synthetic cases pass.

All **196 real modules / 1,764 BF16 calls** pass independent FP32-reference
arithmetic and bitwise weight reconstruction: 392 prefill calls and 1,372 decode
calls. These are repeated invocations on one diagnostic input, not 1,764 samples.
The adapter passes bitwise packed native/static no-pruning logits, three bitwise
pruned cache replays, eight exact greedy tokens, request repeat and feature
roundtrip. Static FastV retains 45/90 visual tokens after layer 1.

## What failed and what remains unknown

`arithmetic_status()` requires **every synthetic case in both dtypes** to pass.
The final assertion aggregates that failed arithmetic result with a passed
adapter result. It is not an attention, cache, loading, OOM or training crash.
The runtime explicitly loads this checkpoint with `dtype=torch.bfloat16`.
The observed acceptance blocker is therefore FP16 synthetic coverage outside
the current checkpoint's observed activation precision.

Sparse long-reduction discrepancies are compatible with accumulation/rounding
differences, but this is a hypothesis. The report lacks the failing coordinates,
their actual/reference values, tolerance excess and pre-rounding accumulators.
The reported max error 0.5 is over **all** output elements; it need not occur at
a failed element. These statistics cannot prove that the four failures are
benign, locate a kernel defect, or justify increasing tolerances. Floating-point
order dependence is documented in the
[pinned PyTorch accuracy notes](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst).
This general fact does not diagnose the specific misses.

Whole-model dense/packed logit drift remains present (RMS .067270, 25,660
mismatches at `.03/.03`). Dense default versus dense full accumulation also
fails (RMS .076689); packed versus full accumulation fails at RMS .071093.
These are nonblocking drift measurements under the already approved v2
contract, not the cause of this final rejection. Their quality implications
remain unmeasured. Matching eight tokens on one image is insufficient.

The old report's `accepted_for=bounded measurement` is a reporting defect:
`status=failed` governs eligibility. The existing local reporting fix addresses
this without changing arithmetic acceptance.

## Disposition and concrete options

Continue independent local implementation/CPU preparation. Do not waive the
failed gate, relabel its report, loosen tolerances, claim benchmark equivalence,
or infer a need for retraining/re-export from this evidence.

For the current BF16 study, a **proposed, approval-required** alternative to
repairing unused FP16 support is a separately versioned BF16-only acceptance
contract. It must enforce BF16 at loading and packed-linear entry, bind the
validated dtype into matrix/report matching, require all applicable synthetic
and real-call/adapter checks, retain FP16 failures explicitly as unvalidated
support, and obtain a fresh matching gate. Historical failed reports stay
failed. Follow with the already planned small paired image smoke and fresh
matched W8 no-pruning controls; quality acceptance remains separate. This
proposal is not implemented or approved by this review.

If FP16 support is required, diagnose the exact two cases first: preserve
deterministic inputs, identify failed coordinates and `abs(error)/(atol +
rtol*abs(reference))`, verify synthetic device weight reconstruction, and compare
the affected dot products with FP64 accumulation on the same rounded weights.
This separates reference/reduction error from weight or indexing errors without
a benchmark sweep. Any GPU execution remains user-operated and requires the
existing approval/budget process; no new run is requested here.

No source, kernel, dependency, model, threshold or acceptance change was made.
Local verification parsed the complete reports, recomputed counts/coverage,
compared identities and checked reported hashes against committed source.
No new CPU model or GPU execution occurred.

# Paired static FastV smoke review — 10 December 2026

Reviewed supplied local copies `Distillation/logs/comparison.json` and
`Distillation/logs/protocol.json`. These remain ignored raw evidence; no server
access or new inference was performed. This is step 1 of the user's requested
sequence. Stop here until the user signals dynamic FastV implementation.

## Evidence identities

| Item | Identity |
| --- | --- |
| `comparison.json` SHA256 | `57aef36754407f1e5447519fcdb9b6d498710ef7baa3b04be42eea4ffce41410` |
| `protocol.json` SHA256 | `056d95516411a5216d59e45cc1cace23f2d3d334e1d6e3a278613d25ca1ce198` |
| Baseline attempt | `attempt_20261208T111351_992748Z` |
| Static FastV attempt | `attempt_20261208T111437_525441Z` |
| Shared sample identity | `9772a10d4bda216c5880717f7ac5e81a0ceba1a3216558e72c6bf8be83d5a40b` |
| Referenced W8 gate SHA256 | `2a6174e6889f1cc26a049f92f6d3fa72c555f59607529b4751e9ca2e4e6c64d8` |
| Local GRACE HEAD | `3d3fe7e0cd72ef2888a307322e71956e72085039` |

All **32/32** `protocol.code` file hashes match local source bytes. This checks
the listed files, not the complete server checkout, its commit/dirty state,
checkpoint bytes, installed libraries or GPU. The supplied attempt names date
the runs to 8 December, approximately 19:13/19:14 SGT; this review is on
10 December. Earlier failed attempts remain historical failures.

## Completion, pruning and outputs

Both rows report `complete`, covering the same three MMStar questions with
deterministic local scoring. Each scores **1/3 (33.33%)**, has three EOS finishes,
six generated tokens (two per question), zero output cutoffs, token-cap hits,
truncations, parse failures, unresolved answers, unknown generation states and
errors. The full-suite metric label `overall_accuracy_1500` does not turn this
`limit=3` smoke into a 1,500-question evaluation. Reported result-file and
per-question-result hashes are identical between the two arms; raw predictions
were not supplied for direct inspection.

Original visual-token totals are 544 in both arms, mean 181.33, maximum 192.
Baseline retains all 544; FastV reports 272, mean 90.67, maximum 96: **exactly
50% aggregate retention**. Input text is also matched (211 tokens total).
The matched source reports retained counts from the final decoder layer.
Score layer 1 is zero based: two early layers process the full prefix and
compaction occurs before layer 2. Thus 50% retention does not mean half the
vision work or half the total decoder workload.

## Timing and memory

| Measurement | W8 baseline | Static FastV r50 |
| --- | ---: | ---: |
| Scored-generation model time, mean | 0.116578 s | 0.132259 s |
| Scored-generation model time, total | 0.349733 s | 0.396778 s |
| Vision/embedding time, mean | 0.019242 s | 0.022316 s |
| Prefill time, mean | 0.063465 s | 0.065578 s |
| Decode time, mean | 0.033587 s | 0.043557 s |
| Fixed 32-token profile, mean | 1.129542 s | 1.161887 s |
| Maximum allocated GPU memory | 2.747808 GiB | 2.737625 GiB |

The fixed-output baseline/FastV ratio is **0.972162x**, or **2.86% greater
FastV elapsed time**. Actual two-token scored generations are **13.45% slower**.
Maximum allocated memory differs by only **10.43 MiB**. Three short inputs do
not establish a representative latency, memory, quality or speedup result.
No repeat dispersion or paired per-question timings are supplied.

Each of three profiled questions uses one 32-token warmup and three measured
32-token repeats, in addition to its scored generation. The displayed fixed
profile averages the measured repeats, then questions. `model_seconds` includes
vision/embedding, decoder and associated method bookkeeping after processed
inputs are available; it excludes asset loading/preprocessing, model loading,
packing and controller/queue overhead. Fixed profiles ignore EOS. Scored model
totals exclude the extra profiling runs and are not total job time.

The approximately 0.00006 s `reduction_seconds` field measures the interval
before decoder execution. FastV selection runs inside its decoder/prefill path;
this field **does not measure FastV selector overhead**. Separate
`selector_seconds` exists in per-question telemetry but is not aggregated here.
Dynamic full-prefix recomputation overhead has not been measured.

## Protocol and remaining audit limits

The supplied policy selects packed W8, BF16 activations, FP16 disallowed, SDPA,
score layer 1, seed 42, 4,096–589,824 image pixels and a 256-token answer cap.
The contract is `w8_fp32_oracle_v3_dtype_scope`. Recorded versions include
Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0,
lmms-eval 0.7.1 and qwen-vl-utils 0.0.14. The selected checkpoint path is
`models/Qwen3-VL-2B-LoRA-QAT-W8A16`; the protocol separately pins the released
BF16 initialization revision/hash, not the actual W8 checkpoint hash.

These summaries support paired smoke completion and reported actual pruning.
They do not independently reproduce the server's completion/hash validation.
The full referenced gate, attempt artifacts and output root are absent locally.
For a deeper audit, existing per-attempt `telemetry.jsonl`, `runtime.json` and
`job.json`/provenance would provide selection counts/IDs and time, layer token
workload, KV histories, fused W8 calls/module coverage, device identity and
checkpoint/sidecar/data identities. No smoke rerun is requested.

`deployment_validated=false` and separate dense/packed quality evidence remains
required. Equal scores on three questions establish neither quality equivalence
nor benchmark reproduction. Use measured timings as preliminary planning input;
step 3 must budget profiling, startup and a broader fixed input population.
Do not prepare or launch that pilot during this step. Next, on the user's
signal, implement uncached full-prefix dynamic FastV with preserved visual
candidates and independent correctness/recomputation checks.

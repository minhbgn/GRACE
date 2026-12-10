# Reviewed static FastV continuation — 10 December 2026

**Completed and reviewed:** the returned 14-cell bundle verifies (114 payloads).
See the [result analysis and LLMC-informed video adapter validation design](../../experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md).
Image quality/speed benefits remain unestablished; only two of five historical
video subset backtests pass. No new GPU run is requested. Everything below
describes the completed continuation packet; retain it for provenance/resume
reference, not as the next experiment to launch.

This was the execution packet after review of the three returned
pilot files. The original [pilot packet](README_static_fastv_pilot.md) remains
historical evidence. Local implementation only; no server/GPU work was executed
by the agent. The user requested fewer GPU runs and fewer evidence transfers.

**Local validation:** **159 CPU tests pass in 29.905 s**, including a simulated
eight-worker continuation, exact reuse/no-retry/source-hash guards, numeric
quality export, cluster sampling/backtests and the existing W8/static/dynamic
regressions. Six additional cases exercise the actual exact-pinned Video-MMMU
helpers. See the [source-hashed receipt and test setup](../../experiments/qat_w8a16_fastv_576_seed42/local_static_followup_cpu_validation_20261210.json).
Fixtures and pinned helper checks do not validate the absent server raw artifacts,
full reference populations or CUDA execution. Shell syntax/plan and unchanged
original source hashes also pass; the server preflight remains mandatory.

## One next command

After reviewing/synchronizing the code, run manually from GRACE root on the
original server, with physical GPU 0 idle and the existing `grace` environment:

```bash
conda activate grace
bash experiments/qat_w8a16_fastv_576_seed42/run_static_followup.sh run
```

This one command performs CPU provenance checks, imports the six completed
cells into a separate output, prepares video subsets/backtests on CPU, evaluates
the eight pending image cells, then exports and verifies one curated bundle.
The original passed gate is located by its exact saved hash; no separate GPU
gate or repeated smoke is scheduled. Your saved Conda `LD_PRELOAD` setting is
inherited by workers. No packages are installed or upgraded.

Optional inspection without local model/data/GPU assets:

```bash
PYTHON=python3 bash experiments/qat_w8a16_fastv_576_seed42/run_static_followup.sh plan
```

`check` is an optional CPU preflight on the asset machine; `run` already includes
it. `export` regenerates a fresh bundle from completed saved results without
inference. The exact original gate may be supplied with the Python runner's
`--gate` option if moved outside the neighboring outputs tree. `W8_GATE` is a
fallback only when its bytes match the original recorded hash.

## What the returned files establish

Reviewed `logs/comparison.json`, `logs/protocol.json` and
`logs/health_cutoff_20261210T051926Z.json`. All **35/35** recorded source hashes
match local bytes. Six cells completed, with zero worker errors and one warning
in ScienceQA/FastV. The remaining eight cells are pending. The full gate,
checkpoints, assets, raw predictions and per-question telemetry have not been
independently inspected locally; reuse verifies those saved artifact hashes on
the server before any new inference.

| Suite | Control → FastV score % | Delta pp | Actual generation speedup | Fixed-32-token speedup | Cutoffs control / FastV |
| --- | ---: | ---: | ---: | ---: | ---: |
| HallusionBench | 65.625 → 65.625 | 0 | 1.162x | 1.019x | 0 / 0 |
| MMBench | 87.500 → 84.375 | −3.125 | 0.942x | 0.965x | 0 / 0 |
| ScienceQA | 87.500 → 78.125 | −9.375 | 0.590x | 1.005x | 0 / 1 |

HallusionBench and ScienceQA contain 32 image questions per arm. MMBench contains
32 complete circular groups / 115 supplied rotations per arm. Ratios are control
seconds / FastV seconds, so above one is faster. The ScienceQA cutoff is one
unresolved answer with a length finish; the other 31 FastV answers finish at EOS.
It contributes to the quality/runtime concern, but one question cannot alone
explain the three-answer net accuracy deficit. These tiny subsets do not
establish a population-level quality loss or speedup.

The health snapshot's elapsed time grows with snapshot time even after worker
completion; it is not the worker's measured wall time. The table uses validated
model telemetry. Fixed-output profiles and actual-answer latency answer
different questions: the truncated output contributes to actual generation cost.

## Reuse and execution contract

The reviewed [followup specification](../../experiments/qat_w8a16_fastv_576_seed42/pilot_followup.json)
pins canonical identities of the returned protocol/comparison, the six completed
cells, eight pending cells and the compute bounds. The source is:

`experiments/qat_w8a16_fastv_576_seed42/outputs/static_pilot_sdpa_bf16_001/pilot_32`

The separate output is:

`experiments/qat_w8a16_fastv_576_seed42/outputs/static_pilot_continued_001/pilot_32`

The source protocol, comparison, completion markers and attempts stay unchanged.
Completed artifacts are verified and copied byte-for-byte on the server; no
model/data copies are made. The new protocol retains the exact original
numerical policy and source identities, adds the controller sources and an
explicit continuation receipt with original protocol/comparison/marker hashes.
Source and output locks prevent concurrent writers. Imported markers cannot be
silently replaced by a new inference if an imported artifact is missing.

Preflight requires unchanged source bytes, environment/package versions,
experiment/export provenance, model/processor/sidecar gate identity, source
population/eligibility/indices, image asset fingerprints and original host/GPU.
It revalidates the saved gate on CPU. All ten gate-critical sources and all 35
original recorded files remain unchanged by this continuation implementation.
The existing numerical worker and strict packed-W8/pruning checks are used.

The **scheduling** policy is now explicit `record_and_continue`: valid completed
cells with output cutoffs remain visible and later cells can run. Scores count
the unresolved/truncated outputs under the existing scorer. Generation remains
greedy with the same **256-token cap**, seed 42, r100 control, static r50/layer 1,
BF16/SDPA and the same frozen image subsets. No answer repair, cap increase,
method/layer sweep or quality-pass threshold change is performed. Worker errors,
OOM, hash/population/packing failures and invalid telemetry still stop execution.

Only AI2D, MMMU single-image, SEEDBench image and MMStar pairs need inference:
**256 scored requests + 96 warmup/profile generations at most**, under one
two-hour wall-time limit including preflight and export. No completed cell or
known ScienceQA cutoff is regenerated. Each individual pair retains a common
measurement session; the three old pairs and four new pairs are marked by
origin, not presented as one uninterrupted wall-time experiment. Failed or
unfinished attempts require review before a retry; the script never cleans
them up or automatically retries GPU work.

## CPU video preparation in the same handoff

No video inference is scheduled. The CPU pass uses the existing population and
explicit W4 result catalog, verifies each selected completion/artifact hash and
aligns raw saved sample/input/telemetry rows. It prepares candidates for:

- 50 TempCompass questions;
- 100 VideoMME questions, exactly 50 short + 50 medium;
- 50 questions per Video-MMMU split, 150 total.

Selection is seed 42, independent of correctness and measured times. Videos are
stratified by annotation-category composition and original visual-token workload
bins; sample one question from each selected video. The manifest records source
indices, hashed question/video identities, strata, question inclusion
probabilities and expansion weights. For a video with `m` questions in a
stratum containing `V` videos and `n` sampled videos, question probability is
`(n/V)/m`. VideoMME's fixed 50+50 quotas are applied first.

The pass computes weighted full-population accuracy and model-time estimates,
percentage-point/relative errors, 1,000 within-stratum video-bootstrap intervals
(seed 43; no finite-population correction), and the existing **5% relative
error checks**. Request-time checks apply when recorded; incomplete request-time
coverage cannot pass. No alternative seeds are searched. Failed backtests,
missing source artifacts and unsupported score fields are retained explicitly
for every suite, without blocking collection of the other suites.

TempCompass/VideoMME consume saved numerical per-question fields. Video-MMMU
evaluates saved parsed candidates using four deterministic helpers extracted
from the exact pinned
[Video-MMMU scorer](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/88b23e2bfa16a1edbc16e9e238ed82130b3a4f56/lmms_eval/tasks/videommmu/utils.py),
whose complete source SHA256 must match. Module imports/judge setup are not
executed; original predictions are not regenerated or reparsed. Per-question
totals must reproduce the recorded full reference score. Missing/API-error
cases cannot be turned into a representative-sample pass.

These are same-reference backtests of historical W4 evidence. They do not fill
W8 controls or guarantee new-run W8 runtime accuracy. All suites retain
`accepted_for_w8: false` and the report retains `video_gpu_ready: false` until
human review. Static FastV video/chunked-prefill support and multi-image support
remain separate implementation/gate requirements. The historical 25+25
VideoMME timing manifest and all old results are preserved.

## One returned bundle and the next human validation point

After complete execution, the command prints **RETURN THIS ENTIRE BUNDLE** with
one fresh `reports/run_audits/.../` directory. It contains the usual protocol,
comparison, exact gate, provenance, all numeric telemetry and progress receipts,
plus:

- `quality_review.json`: all per-suite scores/runtime ratios/cutoff counts, and
  numeric repetition/length hints for truncated outputs; no output text/token IDs;
- `video_cpu_preparation.json`: all-suite availability, reference verification,
  numeric full-population records, frozen subset candidates, weights, backtest
  metrics and explicit failed/missing checks;
- continuation receipts and per-cell reuse flags in protocol/audit records.

Completion means execution finished; `quality_pass` remains **false** and
`human_review_required` remains **true**. The exporter verifies imported marker
identities, completion/raw hashes, review counts and its written bundle. Local
verification checks transferred payloads; it does not rehash absent raw assets
or independently regenerate scoring.

Review confidentiality/redistribution and transfer this **single entire bundle**
using the [existing exact child-commit/parent-sync instructions](README_run_audit_handoff.md#review-commit-and-synchronize-manually).
Keep raw predictions, prompts, logs, weights and datasets server-side. No commits,
pushes, pulls or synchronization are performed by the launcher or agent.
Unexpected partial failures use the existing health/diagnostic workflow.

Return at this point to assess all seven image score/runtime pairs, the cutoff
diagnosis and video backtest evidence before committing to full image populations,
new retention/layer choices, video adaptation or further GPU evaluation.

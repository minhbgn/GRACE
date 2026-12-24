# Native packed W8 speed study

**EXP-024 · [Group-128 integer prefill and masked tails](exp024/pilot_20261224.md)** · [A100 result](../../reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md) · All 11 stages verified. Group-128 A8 failed the projection speed screen. The masked W8A16 tail arm reached 96.16% of BF16 throughput.

**24 December 2026 · [Native prefill pilot and manual validation](pilot_20261224.md)**

[EXP-022](../video_inference_optimization/review_20261224.md) measured 251.85 seconds for unpruned packed W8A16 versus 186.82 for released BF16 per ten requests. The prefill gap was 59.85 seconds. The methods ran separately and all natural outputs lasted two tokens. Start with a matched measurement before selecting a kernel change.

## Initialize from the GRACE root

```bash
python -B -m experiments.packed_w8_speed.initialize --name "native_w8_$(date -u +%Y%m%dT%H%M%SZ)"
```

Omit `--name` to print the full plan without writing anything. The [initializer](initialize.py) verifies the returned EXP-022 manifest and all 13 stages, then pins the two model identities, W8 gate identity, settings, source digests, fixtures and alternating order. A named run creates a new private `experiments/packed_w8_speed/outputs/NAME/init.json`. It refuses to overwrite a directory. This command is CPU-only and requires no model files. It does not run a profiler, dispatch inference or authorize scoring.

Both arms keep full visual retention. The candidate uses the existing CE-only LoRA-QAT W8A16 export with 196 packed decoder linears and learned scales. The [current Triton kernel](../../evaluation/protocols/int8_gemm.py) loads signed bytes, dequantizes tiles to activation precision and accumulates in FP32. “Native” here means running the project’s packed implementation directly. No claim of hardware INT8-by-INT8 arithmetic is implied. Pruning, answer import and the r5 screen stay separate.

## Change the video settings

Edit [evaluation/protocols/video_defaults.json](../../evaluation/protocols/video_defaults.json) for **future runs**. The entire default is

```json
{
  "features_device": true,
  "threads": 2,
  "ahead": true
}
```

| Field | Meaning | Allowed values |
|---|---|---|
| `features_device` | Keep prompt embeddings and DeepStack features on the GPU (B) | `true` or `false` |
| `threads` | Decord CPU threads per reader | `1`, `2` (C2), `4` (C4) |
| `ahead` | Prepare the next request on the CPU within the same suite (D) | `true` or `false` |

For **one run**, pass a preset. These examples preview the original serial control and the selected pipeline with lookahead disabled.

```bash
python -B -m experiments.packed_w8_speed.initialize --video-config A
python -B -m experiments.packed_w8_speed.initialize --video-config B+C2
```

Add a fresh `--name` to save either choice. Use `--help` to list all twelve presets. Each plan reports whether the setting matches EXP-022. A is host staging, one thread and no lookahead. Preserve 512-token prefill, one vision group, two readers, batch one, BF16 activations, SDPA, 2 fps and the 256-token reserve. Changing the defaults leaves prior receipts intact. Never edit a saved protocol to match a new run.

## Using the default in new experiments

New GRACE video entry points use [video_pipeline.resolve()](../../evaluation/protocols/video_pipeline.py) once before dispatch. Pass an explicit preset only for an override. Store `pipeline.receipt()` in the run protocol and use `video_pipeline.restore(receipt)` during replay. For this study use `protocol, pipeline = experiments.packed_w8_speed.initialize.load(path)` with the saved initialization file. Source or setting mismatches fail verification.

The shared `pipeline.run_suite(...)` accepts the worker from `video_trial.load(frozen, method)`, ordered pairs of frozen cases and rendered rows, the frozen policy, a result callback, memory limit and explicit retention. It applies the configured reader, feature location and one-ahead scheduling and checks packed execution and trace structure. Call it separately for each suite, including startup and drain in timings. The experiment launcher remains responsible for GPU admission, provenance, parity and timing. Full retention uses `baseline` or `unpruned_w8`. The validated reducer adapter supports `fastv`, `dart` and `sparsevlm` at 0.10. An unsupported fraction fails explicitly. Carry the same pipeline settings into the future versioned r5/r10 protocol after separate validation.

The default applies to new experiments using this interface. Frozen reproduction commands, EXP-022 replay, image evaluation and existing scored launchers retain their original settings. The scored path needs its own versioned gate, telemetry and resume checks.

## Original design handoff

Start with the [current plan](../../../../plans/todo_plan.md), the [EXP-022 review](../video_inference_optimization/review_20261224.md), [packed loader](../../evaluation/protocols/qat_w8_runtime.py) and kernel. Review an isolated, same-device BF16/W8 pilot on matched short and long clips with both arm orders after warmup. Separate natural EOS throughput and fixed-length decoding. Measure prefill, packed linear calls, attention, cache updates, TTFT, request latency and memory. Keep profiling outside timing windows. Agree on the implementation, budget and stop conditions before a user-operated GPU run. Choose one speed change only after locating the bottleneck, then compare it against the same W8 weights.

Local check from GRACE

```bash
python -B -m unittest -v evaluation.tests.test_video_pipeline
```

Six CPU tests passed on Python 3.14.6. They exercised the real scheduler with simulated media and model operations, all five supported methods, preset selection, invalid input rejection, fresh initialization, source/configuration checks and restoration. The new adapter still needs real GPU validation.

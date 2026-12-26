# EXP-025 · Native decoder PTQ on released BF16 SFT

RTN from released BF16 SFT. Full retention, B+C2+D, batch one, seed 42, 2 fps, BF16 SDPA, 512 rows. Fast is the trained EXP-023 W8A16 control. Accuracy pending. No answer import or training. Native W4A4 unavailable in this Triton path.

Supervised 0.571 h including setup, sampled peak 24.279 GiB, host peak 18.449 GiB. Exit 0.

**reject** · Projection screen faster.

## Projection screen

Packed 196 modules in 1.567 s. Signed INT8 operands, full-width INT32 accumulation, FP32 rescaling and BF16 output. One measured first-layer group × 28 estimates a decoder chunk. Component medians are diagnostic and do not sum to a request time.

| Path | Full chunk ms | All ten tails ms | One decode step ms |
|---|---:|---:|---:|
| bf16 | 13.505 | 70.985 | 5.488 |
| fast | 34.976 | 573.970 | 13.064 |
| independent | 19.159 | 182.309 | 18.174 |
| shared | 15.400 | 153.742 | 15.137 |

| K×N | Tile | Encode µs | Dot and rescale µs | Direct total µs |
|---|---|---:|---:|---:|
| 2048x1024 | [64, 64, 4] | 26.88 | 43.11 | 64.56 |
| 2048x2048 | [64, 64, 4] | 28.16 | 51.30 | 66.10 |
| 2048x6144 | [64, 128, 4] | 28.62 | 96.41 | 105.47 |
| 6144x2048 | [128, 64, 4] | 41.01 | 159.18 | 224.10 |

Untimed CUDA launch counts for one shared layer {'_encode': 4, '_w8a8': 7}.

Exact two-step tempcompass-0 check against fp64. Dispatch {'decode': 196, 'encode_decode': 112, 'encode_full': 224, 'encode_tail': 112, 'full': 392, 'tail': 196}. Verified 4 kernel binaries.

Exact two-step videomme-14 check against independent. Dispatch {'decode': 196, 'encode_decode': 112, 'encode_full': 14336, 'encode_tail': 112, 'full': 25088, 'tail': 196}. Verified 4 kernel binaries.

## Matched natural requests

Walls include preparation through drain. Loading, tuning, probes and fixed generation are separate. Short, medium and long columns give summed decoder prefill by suite in seconds.

| Order | Arm | Wall s | req/h | TempCompass | VideoMME | MMMU 172 | Vision s | Wait s | Decode s | Mean TTFT s | Tokens | Alloc / reserved GiB | Fixed tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | bf16 | 195.779 | 183.88 | 0.815 | 55.479 | 64.097 | 35.267 | 39.314 | 0.433 | 19.514 | 20 | 20.940 / 23.758 | 25.45 |
| 1 | fast | 202.555 | 177.73 | 1.039 | 58.840 | 66.407 | 36.407 | 38.990 | 0.501 | 20.186 | 20 | 19.668 / 23.057 | 20.64 |
| 1 | ptq | 198.787 | 181.10 | 1.008 | 56.825 | 64.890 | 36.166 | 39.012 | 0.520 | 19.807 | 20 | 19.629 / 23.232 | 20.18 |
| 2 | ptq | 196.880 | 182.85 | 1.020 | 56.782 | 64.866 | 34.513 | 38.846 | 0.522 | 19.618 | 20 | 19.629 / 23.232 | 20.27 |
| 2 | fast | 201.871 | 178.33 | 1.036 | 58.926 | 66.414 | 35.752 | 38.902 | 0.507 | 20.119 | 20 | 19.668 / 23.057 | 21.10 |
| 2 | bf16 | 195.309 | 184.32 | 0.799 | 55.441 | 64.179 | 34.887 | 39.240 | 0.425 | 19.473 | 20 | 20.940 / 23.758 | 24.79 |

Require ≥1.02× against both controls and ≥1 GiB lower allocation on 172 in each order with matching lengths. Ten requests give pilot evidence only.

- Order 1 prefill speedup over BF16 by suite, long 0.988×, tempcompass 0.808×, videomme 0.976×.
- Order 1 throughput 0.98487× BF16 and 1.01895× fast. Saved 1.3104 GiB (+0.0389 vs EXP-024). Matched lengths True.
- Order 2 prefill speedup over BF16 by suite, long 0.989×, tempcompass 0.784×, videomme 0.976×.
- Order 2 throughput 0.99202× BF16 and 1.02535× fast. Saved 1.3104 GiB (+0.0389 vs EXP-024). Matched lengths True.

## Provenance

[Manifest](manifest.json) binds the model and input receipts, pipeline, source files, arithmetic and stage hashes. Private assets remain on the asset machine.

- Distillation `f81c3e77e033cf9c0d024ed179e9a3fa179d6024` (dirty False)
- GRACE `e69ee2aa0b632d49aada112739edfb300b20a216` (dirty False)
- LLMC `28176c14569af5afe151de71a84149d8a3fd4f0a` (dirty False)
- NVIDIA A100-SXM4-40GB, Torch 2.5.1+cu121, CUDA 12.1, Triton 3.1.0

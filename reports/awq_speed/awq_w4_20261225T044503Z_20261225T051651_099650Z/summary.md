# EXP-023B and EXP-024B · AWQ video speed

Backend selection **fused**. Completed 8 stages in 31.8 supervised minutes.
One A100, B+C2+D, batch one, full retention, BF16 SDPA. Each window covers six TempCompass requests and VideoMME 14, including preparation, inference and drain. Natural output and fixed 32-token windows are separate. No quality measurement.

## EXP-024B · End-to-end

BF16 is the released SFT checkpoint. Local is our W4 QAT export. Release is the authors’ W4G128-AWQ snapshot. Only release_cuda uses the authors’ fused extension.

| Order | Checkpoint and kernel | Output | Seconds | Requests/s | Vision s | Prefill s | Decode s | Output tokens | Peak allocated GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | bf16 | natural | 30.278 | 0.23119 | 4.712 | 18.093 | 0.212 | 14 | 12.594 |
| 1 | bf16 | fixed32 | 36.545 | 0.19154 | 4.723 | 18.093 | 6.314 | 224 | 12.594 |
| 1 | local_triton | natural | 92.827 | 0.07541 | 4.399 | 80.480 | 0.556 | 14 | 10.651 |
| 1 | local_triton | fixed32 | 109.357 | 0.06401 | 4.369 | 80.460 | 17.209 | 224 | 10.651 |
| 1 | release_triton | natural | 92.958 | 0.07530 | 4.367 | 80.544 | 0.556 | 14 | 10.651 |
| 1 | release_triton | fixed32 | 109.570 | 0.06389 | 4.319 | 80.516 | 17.214 | 224 | 10.651 |
| 1 | release_cuda | natural | 33.899 | 0.20650 | 4.308 | 22.120 | 0.256 | 14 | 10.651 |
| 1 | release_cuda | fixed32 | 41.533 | 0.16854 | 4.317 | 22.129 | 7.832 | 224 | 10.651 |
| 2 | release_cuda | natural | 33.921 | 0.20636 | 4.311 | 22.104 | 0.254 | 14 | 10.651 |
| 2 | release_cuda | fixed32 | 41.443 | 0.16891 | 4.292 | 22.109 | 7.825 | 224 | 10.651 |
| 2 | release_triton | natural | 92.686 | 0.07552 | 4.330 | 80.537 | 0.556 | 14 | 10.651 |
| 2 | release_triton | fixed32 | 109.335 | 0.06402 | 4.380 | 80.507 | 17.198 | 224 | 10.651 |
| 2 | local_triton | natural | 92.601 | 0.07559 | 4.298 | 80.532 | 0.556 | 14 | 10.651 |
| 2 | local_triton | fixed32 | 109.517 | 0.06392 | 4.328 | 80.521 | 17.204 | 224 | 10.651 |
| 2 | bf16 | natural | 29.884 | 0.23424 | 4.272 | 18.096 | 0.204 | 14 | 12.594 |
| 2 | bf16 | fixed32 | 35.940 | 0.19477 | 4.328 | 18.086 | 6.285 | 224 | 12.594 |

## Throughput ratios

Ratios above one favor the named arm. Reference is BF16 except for cuda_vs_triton, which holds the release weights fixed. Target requires 1.02× natural throughput, equal per-request lengths and lower peak allocation in both orders.

| Arm | Natural × (1 / 2) | Fixed × (1 / 2) | Matched lengths | GiB saved (1 / 2) | Verdict | Target |
|---|---|---|---|---|---|---|
| cuda_vs_triton | 2.7422 / 2.7324 | 2.6381 / 2.6382 | True | 0.000 / 0.000 | at_least_parity | False |
| local_triton | 0.3262 / 0.3227 | 0.3342 / 0.3282 | True | 1.943 / 1.943 | slower | False |
| release_cuda | 0.8932 / 0.8810 | 0.8799 / 0.8672 | True | 1.943 / 1.943 | slower | False |
| release_triton | 0.3257 / 0.3224 | 0.3335 / 0.3287 | True | 1.943 / 1.943 | slower | False |

## EXP-023B · AWQ projection checks

Weighted sums of median CUDA event times on synthetic inputs, in ms per decoder pass. These estimates exclude vision, attention and cache work.

| Order | Arm | Decode M=1 | Partial M=67 | Full M=512 | Worst relative L2 |
|---|---|---:|---:|---:|---:|
| 1 | local_triton | 86.056 | 107.996 | 459.692 | 0.00179 |
| 1 | release_triton | 86.045 | 112.730 | 475.706 | 0.00171 |
| 1 | release_cuda | 13.079 | 19.216 | 70.199 | 0.00173 |
| 2 | release_cuda | 12.441 | 18.306 | 66.877 | 0.00173 |
| 2 | release_triton | 85.982 | 115.504 | 443.424 | 0.00171 |
| 2 | local_triton | 86.050 | 115.550 | 443.440 | 0.00179 |

## Output and cache checks

Repeated within each arm across orders — bf16 True, local_triton True, release_triton True, release_cuda True.
Release CUDA and Triton output and cache hashes matched on 13/14 and 13/14 requests. This check does not measure accuracy.

## Next step

The fused release was slower in both orders. Continue to EXP-025.
Both W4 paths use the same AWQ layout. These timings cannot establish a W8 packing effect.

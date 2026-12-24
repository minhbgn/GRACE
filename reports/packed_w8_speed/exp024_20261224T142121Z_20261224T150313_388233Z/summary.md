# EXP-024 · W8 video feasibility

Full retention, B+C2+D, seed 42, batch one, 2 fps, 512-position chunks, BF16 SDPA. The ten natural requests include preparation, waits, output decoding and drain. Fixed-32 diagnostics and profiles are separate. No scoring or training.

BF16 is released SFT. Fast is EXP-023 W8A16. Tail adds masked partial rows. A8 uses integer full chunks, masked W8A16 tails and the original single-row decoder.

Completed stages 11. Supervised time 2508.3 s (0.697 h). Sampled GPU peak 23.83 GiB. Host peak 17.18 GiB.

## Decision

Both orders must reach 1.02× throughput against BF16 and fast with ≥1 GiB lower peak allocation on Video-MMMU 172 and matching natural output lengths.

| Candidate | Decision | Round | vs BF16 | vs fast | vs tail | Seconds above target | GiB saved | Same lengths |
|---|---|---|---|---|---|---|---|---|
| tail | reject | 1 | 0.96115 | 1.00012 | 1.00000 | 11.493 | 1.2715 | True |
| tail | reject | 2 | 0.96206 | 1.00150 | 1.00000 | 11.291 | 1.2715 | True |

No demonstrated A8 case for retraining on this implementation.

## Natural windows and separate fixed decode rate

| Round | Arm | s | req/h | Wait s | Vision s | Prefill s | Decode s | Mean TTFT s | Tokens | Peak alloc/res GiB | Fixed tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | bf16 | 191.467 | 188.02 | 37.305 | 33.371 | 120.117 | 0.404 | 19.094 | 20 | 20.940/23.309 | 26.46 |
| 1 | fast | 199.229 | 180.70 | 37.380 | 34.746 | 126.341 | 0.502 | 19.861 | 20 | 19.668/22.881 | 20.82 |
| 1 | tail | 199.206 | 180.72 | 37.387 | 34.831 | 126.224 | 0.509 | 19.858 | 20 | 19.668/22.881 | 21.08 |
| 2 | tail | 198.782 | 181.10 | 37.285 | 34.546 | 126.180 | 0.504 | 19.816 | 20 | 19.668/22.881 | 20.85 |
| 2 | fast | 199.080 | 180.83 | 37.632 | 34.386 | 126.300 | 0.505 | 19.845 | 20 | 19.668/22.881 | 20.42 |
| 2 | bf16 | 191.241 | 188.24 | 37.247 | 33.306 | 120.022 | 0.407 | 19.071 | 20 | 20.940/23.309 | 26.26 |

Per-suite natural seconds in TempCompass / VideoMME / Video-MMMU order

- Round 1 bf16   2.186 / 73.938 / 115.343
- Round 1 fast   2.586 / 77.695 / 118.947
- Round 1 tail   2.485 / 77.828 / 118.893
- Round 2 tail   2.490 / 77.557 / 118.735
- Round 2 fast   2.625 / 77.449 / 119.006
- Round 2 bf16   2.210 / 73.935 / 115.096

Pooled throughput and natural digest agreement with fast across both rounds

- bf16   188.13 requests/h, 16/20 matching digests.
- fast   180.76 requests/h, 20/20 matching digests.
- tail   180.91 requests/h, 20/20 matching digests.
- tail   minimum allocation saving 1.2715 GiB (+0.0000 GiB relative to EXP-023).

## Diagnostics

CUDA projection, attention and KV samples are inclusive and may overlap. Stream spans include host dispatch gaps. Copy times cover one isolated temporal group.

- bf16 on 172, one group GPU 7.358 ms including 0.623 ms reported memcpy.
- bf16 as loaded, median wall 16.938 s, host thread 16.925 s, stream 16937.7 ms.
- bf16 with added guards, median wall 17.873 s, host thread 17.870 s, stream 17873.4 ms.
- bf16 VideoMME 14 chunk 1, projections 7.836 ms, SDPA 0.901 ms, KV update 0.481 ms.
- bf16 VideoMME 14 chunk 64, projections 7.870 ms, SDPA 82.106 ms, KV update 15.251 ms.
- bf16 VideoMME 14 chunk 128, projections 7.866 ms, SDPA 164.415 ms, KV update 30.372 ms.
- fast on 172, one group GPU 10.802 ms including 0.738 ms reported memcpy.
- fast as loaded, median wall 22.066 s, host thread 22.062 s, stream 22066.6 ms.
- fast VideoMME 14 chunk 1, projections 16.691 ms, SDPA 0.905 ms, KV update 0.473 ms.
- fast VideoMME 14 chunk 64, projections 16.726 ms, SDPA 82.143 ms, KV update 15.253 ms.
- fast VideoMME 14 chunk 128, projections 16.730 ms, SDPA 164.218 ms, KV update 30.372 ms.

## Projection screen

**no_speed_gain**. Weighted median costs per full chunk are 17.051 ms for fast and 22.898 ms for A8. The ten tail estimates sum to 701.800 ms before masking and 143.345 ms after. These synthetic activation estimates exclude shared attention and cache work. Scaling and BF16 store are fused into the dot.

- 2048x1024 INT8 MMA [64, 64, 4], activation 36.74 µs, scaled dot 41.77 µs, separately timed total 84.57 µs, scratch 1050624 bytes.
- 2048x2048 INT8 MMA [64, 128, 4], activation 36.27 µs, scaled dot 67.12 µs, separately timed total 86.67 µs, scratch 1050624 bytes.
- 2048x6144 INT8 MMA [64, 128, 4], activation 35.62 µs, scaled dot 128.06 µs, separately timed total 138.32 µs, scratch 1050624 bytes.
- 6144x2048 INT8 MMA [64, 64, 4], activation 36.35 µs, scaled dot 166.11 µs, separately timed total 198.66 µs, scratch 3147776 bytes.

## Fixed checks

Tail requires W8 output and cache identity. A8 differences are descriptive. Its arithmetic is checked against an independent grouped oracle.

- tail tempcompass-0, digest agreement True, maximum logit difference 0, integer calls 0, masked calls 196.
- tail videomme-14, digest agreement True, maximum logit difference 0, integer calls 0, masked calls 196.

## Provenance

Protocol `native_w8_group128_v2`. [Manifest](manifest.json) includes model, video, runtime, policy and source identities. Raw predictions and assets stay private.

- Distillation `c313a83858bd7b34d9670e55764ae90ef211c307` (dirty False)
- GRACE `c5df8b98b89d1c63190bfb47487ccf7f069359ea` (dirty False)
- LLMC `b765ab119b8001699ab9cb78c6914ea139488833` (dirty False)
- NVIDIA A100-SXM4-40GB, Torch 2.5.1+cu121, CUDA 12.1, Triton 3.1.0

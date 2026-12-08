"""Correctness-first W8A16 GEMM using the existing Triton dependency.

Signed byte weights and trained FP32 group scales are read directly. Only tiles
are dequantized, rounded to the activation dtype, then multiplied with FP32
accumulation. No throughput claim until measured on the protected server.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['M'])
def _w8_gemm(X, Q, S, Y, M, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        ks = block * BK + offsets
        x = tl.load(X + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < M) & (ks[None, :] < K), other=0)
        q = tl.load(Q + ks[:, None] * N + cols[None, :],
                    (ks[:, None] < K) & (cols[None, :] < N), other=0)
        s = tl.load(S + (ks[:, None] // G) * N + cols[None, :],
                    (ks[:, None] < K) & (cols[None, :] < N), other=0)
        weight = (q.to(tl.float32) * s).to(x.dtype)
        acc += tl.dot(x, weight)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def int8_matmul(x, module):
    from evaluation.protocols.qat_w8_runtime import check_activation_precision
    check_activation_precision(x, module.allow_fp16)
    if not x.is_cuda or not x.is_contiguous() or x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('W8 GEMM requires contiguous CUDA FP16/BF16 activations')
    m, k = x.shape
    n = module.out_features
    if k != module.in_features or k % module.group_size or module.qweight.dtype != torch.int8:
        raise ValueError('W8 shape/group/storage mismatch')
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _w8_gemm[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        x, module.qweight, module.scales, output, m, n, k, module.group_size,
        32, 64, 32, num_warps=4)
    return output

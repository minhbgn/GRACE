"""Signed SM80 W8A8. All M including decode use masked integer tiles."""
import triton
import triton.language as tl


@triton.jit
def _encode(X, A, R, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + k, k < K, other=0.).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=0)
    scale = tl.where(peak == 0., 1., tl.maximum(tl.div_rn(peak, 127.), 1.e-30))
    z = tl.div_rn(tl.abs(x), scale)
    base = tl.floor(z)
    q = tl.minimum(base + (z - base >= .5).to(tl.float32), 127.)
    tl.store(A + row * K + k, tl.where(x < 0., -q, q).to(tl.int8), k < K)
    tl.store(R + row, scale)


@triton.jit(do_not_specialize=['M'])
def _w8a8(A, R, W, S, B, Y, M, K: tl.constexpr, N: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, HAS_BIAS: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.int32)
    # N, K are aligned. Load contiguous K from [N,K] for each weight row.
    for step in range(K // 64):
        k = step * 64 + tl.arange(0, 64)
        a = tl.load(A + m[:, None] * K + k[None, :], m[:, None] < M, other=0)
        w = tl.load(W + n[:, None] * K + k[None, :])
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    r = tl.load(R + m, m < M, other=0.)
    y = (acc.to(tl.float32) * tl.load(S + n)[None, :]) * r[:, None]
    if HAS_BIAS:
        y += tl.load(B + n).to(tl.float32)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], y, m[:, None] < M)


def encode(x):
    import torch
    m, k = x.shape
    a = torch.empty_like(x, dtype=torch.int8)
    r = x.new_empty(m, dtype=torch.float32)
    _encode[(m,)](x, a, r, k, triton.next_power_of_2(k), num_warps=4)
    return a, r


def project(a, r, layer, config):
    import torch
    m, k = a.shape
    n = layer.out_features
    bm, bn, warps = config
    out = a.new_empty((m, n), dtype=torch.bfloat16)
    bias = layer.bias
    compiled = _w8a8[(triton.cdiv(m, bm), n//bn)](
        a, r, layer.qweight, layer.scales, bias if bias is not None else layer.scales,
        out, m, k, n, bm, bn, bias is not None, num_warps=warps, num_stages=2,
        enable_fp_fusion=False)
    return out, compiled

"""EXP-024. No persistent dense weights. All dimensions except tail M are aligned."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['M'])
def _tail(X, Q, S, Y, M, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(K // 128):
        scale = tl.load(S + g * N + n)
        for i in tl.static_range(4):
            k = g * 128 + i * 32 + tl.arange(0, 32)
            a = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, other=0.)
            w = tl.load(Q + k[:, None] * N + n[None, :])
            acc += tl.dot(a, (w.to(tl.float32) * scale[None, :]).to(tl.bfloat16))
    tl.store(Y + m[:, None] * N + n[None, :], acc, m[:, None] < M)


@triton.jit
def _quant(X, A, R, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + k, k < K, other=0.).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=0)
    scale = tl.where(peak == 0., 1., tl.maximum(tl.div_rn(peak, 127.), 1.e-30))
    mag = tl.minimum(tl.floor(tl.div_rn(tl.abs(x), scale) + .5), 127.)
    tl.store(A + row * K + k, tl.where(x < 0., -mag, mag).to(tl.int8), k < K)
    tl.store(R + row, scale)


@triton.jit
def _int8(A, R, Q, S, Y, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(K // 128):
        k = g * 128 + tl.arange(0, 128)
        a = tl.load(A + m[:, None] * K + k[None, :])
        w = tl.load(Q + k[:, None] * N + n[None, :])
        partial = tl.dot(a, w, out_dtype=tl.int32)
        scale = tl.load(S + g * N + n)
        acc += partial.to(tl.float32) * scale[None, :]
    row_scale = tl.load(R + m)
    tl.store(Y + m[:, None] * N + n[None, :], acc * row_scale[:, None])


def quantize(x):
    import torch
    k = x.shape[1]
    a = torch.empty_like(x, dtype=torch.int8)
    r = x.new_empty(512, dtype=torch.float32)
    _quant[(512,)](x, a, r, k, triton.next_power_of_2(k), num_warps=4)
    return a, r


def integer(a, r, module, config):
    import torch
    k, n = module.in_features, module.out_features
    bm, bn, warps = config
    y = a.new_empty((512, n), dtype=torch.bfloat16)
    compiled = _int8[(512//bm, n//bn)](a, r, module.qweight, module.scales, y, k, n, bm, bn,
                                     num_warps=warps, num_stages=2)
    return y, compiled


def tail(x, module, config):
    m, k = x.shape
    n = module.out_features
    bm, bn, _, _, warps, stages = config
    y = x.new_empty((m, n))
    compiled = _tail[(triton.cdiv(m, bm), n//bn)](x, module.qweight, module.scales, y, m,
                                                 k, n, bm, bn, num_warps=warps, num_stages=stages)
    return y, compiled

"""A100 full-chunk W8A16 only. All addresses are aligned by the dispatch contract."""
import triton
import triton.language as tl


@triton.jit
def _prefill(X, Q, S, Y, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    # GM divides 512/BM. Consecutive programs share weights across GM row tiles.
    pid = tl.program_id(0)
    row = (pid // (GM * (N // BN))) * GM + pid % GM
    col = (pid // GM) % (N // BN)
    m = row * BM + tl.arange(0, BM)
    n = col * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for group in range(K // 128):
        scale = tl.load(S + group * N + n)
        for part in tl.static_range(128 // BK):
            k = group * 128 + part * BK + tl.arange(0, BK)
            x = tl.load(X + m[:, None] * K + k[None, :])
            q = tl.load(Q + k[:, None] * N + n[None, :])
            # Scaling after the dot would change BF16 weight rounding.
            w = (q.to(tl.float32) * scale[None, :]).to(tl.bfloat16)
            acc += tl.dot(x, w)
    tl.store(Y + m[:, None] * N + n[None, :], acc)


def launch(x, module, config):
    from .backend import check_buffers
    check_buffers(x, module, config)
    bm, bn, bk, gm, warps, stages = config
    k, n = module.in_features, module.out_features
    y = x.new_empty((512, n))
    compiled = _prefill[(512 // bm * (n // bn),)](
        x, module.qweight, module.scales, y, k, n, bm, bn, bk, gm,
        num_warps=warps, num_stages=stages)
    return y, compiled

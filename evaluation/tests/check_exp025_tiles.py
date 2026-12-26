"""Optional local Triton interpreter. Synthetic CPU buffers only."""
import os


def main():
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise RuntimeError('Requires TRITON_INTERPRET=1')
    import torch
    import triton
    from experiments.native_ptq import arithmetic, kernels, study
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for k in (2048, 6144):
        x = torch.randn(4, k).bfloat16()
        x[0].zero_()
        x[1, :3] = torch.tensor([127., -.5, .5])
        a, r = kernels.encode(x)
        q, s = arithmetic.codes(x)
        assert torch.equal(a, q) and torch.equal(r, s)
    k, n = 192, 128
    w, s = arithmetic.codes(torch.randn(n, k).bfloat16())
    for m in [1, *study.plan()['tails'], 512]:
        x = torch.randn(m, k).bfloat16()
        a, r = kernels.encode(x)
        b = torch.randn(n).bfloat16()
        expected = arithmetic.reference(x, w, s, b)
        for bm, bn, _ in study.CONFIGS:
            out = torch.full((513, n), float('nan'))
            kernels._w8a8[(triton.cdiv(m, bm), n//bn)](a, r, w, s, b.float(), out, m, k, n, bm, bn, True)
            assert torch.isnan(out[m:]).all()
            torch.testing.assert_close(out[:m].bfloat16(), expected, atol=0, rtol=0)
    print('Two activation widths and 48 masked signed INT8 dot cases passed')


if __name__ == '__main__':
    main()

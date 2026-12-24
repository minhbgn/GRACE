"""Optional Triton 3.7 CPU interpreter coverage. No GPU execution."""
import os
from unittest.mock import patch


def main():
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise RuntimeError('Set TRITON_INTERPRET=1 for this local check')
    import numpy as np
    import torch
    import triton
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle
    from experiments.packed_w8_speed.exp024 import study, kernels, backend
    from types import SimpleNamespace
    assert triton.__version__ == '3.7.1'
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Test true K and its non-power-of-two masked read.
    for k in (2048, 6144):
        x = torch.randn(4, k).bfloat16()
        x[0].zero_()
        x[1,:3] = torch.tensor([127., -.5, .5])
        a = torch.empty_like(x, dtype=torch.int8)
        r = torch.empty(4)
        kernels._quant[(4,)](x, a, r, k, triton.next_power_of_2(k))
        codes, scales = backend.reference_codes(x)
        assert torch.equal(a, codes) and torch.equal(r, scales)
    k, n = 384, 128
    x = torch.randint(-6, 7, (128, k)).bfloat16()
    q = torch.randint(-128, 128, (k, n), dtype=torch.int8)
    s = 2.**torch.randint(-9, -4, (k//128, n), dtype=torch.float32)
    module = SimpleNamespace(qweight=q, scales=s, out_features=n)
    expected = backend.reference(x, module)
    codes, scales = backend.reference_codes(x)
    for bm, bn, _ in study.CONFIGS:
        out = torch.full((128, n), float('nan'))
        kernels._int8[(128//bm, n//bn)](codes, scales, q, s, out, k, n, bm, bn)
        torch.testing.assert_close(out.bfloat16(), expected, rtol=0, atol=0)
    # This interpreter represents BF16 dot inputs as uint16 bit patterns.
    def dot(builder, a, b, d, *args):
        def decode(t):
            return (t.data.astype(np.uint32) << 16).view(np.float32)
        return TensorHandle(decode(a) @ decode(b) + d.data, d.dtype.scalar)
    weight = (q.float()*s.repeat_interleave(128, dim=0)).bfloat16()
    with patch.object(InterpreterBuilder, 'create_dot', dot):
        for bm in (64,128):
            for size in study.plan()['tails']:
                x = torch.randint(-3, 4, (size, k)).bfloat16()
                out = torch.full((512, n), float('nan'))
                kernels._tail[(triton.cdiv(size, bm), 2)](x, q, s, out, size, k, n, bm, 64)
                assert torch.isnan(out[size:]).all()
                torch.testing.assert_close(out[:size], x.float() @ weight.float(), atol=0, rtol=0)
    print('Both activation widths, four integer layouts and 20 masked tails passed (software BF16 dot)')


if __name__ == '__main__':
    main()

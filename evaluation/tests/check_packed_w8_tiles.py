"""Optional address/scale test for the Triton 3.7.1 CPU interpreter, never a CUDA gate."""
import os
from unittest.mock import patch


def main():
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise RuntimeError('Use TRITON_INTERPRET=1 for this CPU-only check')
    import numpy as np
    import torch
    import triton
    import triton.language as tl
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle
    from experiments.packed_w8_speed.backend import CONFIGS
    from experiments.packed_w8_speed.kernel import _prefill
    if triton.__version__ != '3.7.1':
        raise RuntimeError('Interpreter adaptation tested only with local Triton 3.7.1')

    def dot(builder, a, b, d, *args):
        # This interpreter passes raw uint16 BF16 bits into NumPy matmul.
        # Decode the bits for a software dot, leaving pointer arithmetic intact.
        def decode(t):
            assert t.dtype == tl.bfloat16
            return (t.data.astype(np.uint32) << 16).view(np.float32)
        return TensorHandle(decode(a) @ decode(b) + d.data, d.dtype.scalar)

    torch.manual_seed(42)
    torch.set_num_threads(1)
    k, n = 384, 256
    x = torch.randint(-3, 4, (512, k)).bfloat16()
    q = torch.randint(-128, 128, (k, n), dtype=torch.int8)
    s = 2.**torch.randint(-9, -4, (k//128, n), dtype=torch.float32)
    w = (q.float()*s.repeat_interleave(128, dim=0)).bfloat16()
    expected = x.float() @ w.float()
    with patch.object(InterpreterBuilder, 'create_dot', dot):
        for bm, bn, bk, gm, *_ in CONFIGS:
            # Inspect the accumulator before the final BF16 store.
            y = torch.full((512, n), float('nan'))
            _prefill[(512//bm*(n//bn),)](x, q, s, y, k, n, bm, bn, bk, gm)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
    print(f'{len(CONFIGS)} layouts matched the CPU reference with a software dot')


if __name__ == '__main__':
    main()

"""Optional offline check using cached local Triton 3.7. No driver or GPU."""
import re
import subprocess
import tempfile
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from .kernels import _encode, _w8a8
from .study import CONFIGS, SHAPES


def check(fn, args, constants, warps):
    signature = dict(zip(fn.arg_names, args.split())) | dict.fromkeys(constants, 'constexpr')
    src = ASTSource(fn, signature=signature, constexprs=constants)
    obj = triton.compile(src, target=GPUTarget('cuda', 80, 32),
                         options=dict(num_warps=warps, num_stages=2, enable_fp_fusion=False))
    if fn is _w8a8:
        assert '.s32.s8.s8.s32' in obj.asm['ptx']
        tool = Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
        with tempfile.NamedTemporaryFile(suffix='.cubin') as file:
            file.write(obj.asm['cubin'])
            file.flush()
            sass = subprocess.check_output([str(tool), '--dump-sass', file.name], text=True)
            assert re.search(r'IMMA[^;\n]+S8', sass)
    print(fn.__name__, constants, obj.metadata.shared)


if __name__ == '__main__':
    for k in sorted({k for k, _ in SHAPES}):
        check(_encode, '*bf16 *i8 *fp32', dict(K=k, BLOCK=triton.next_power_of_2(k)), 4)
    for k, n in SHAPES:
        for bm, bn, warps in CONFIGS:
            for bias in (False, True):
                check(_w8a8, '*i8 *fp32 *i8 *fp32 ' + ('*bf16' if bias else '*fp32') + ' *bf16 i32',
                      dict(K=k, N=n, BM=bm, BN=bn, HAS_BIAS=bias), warps)

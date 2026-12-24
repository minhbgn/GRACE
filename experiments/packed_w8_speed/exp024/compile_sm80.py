"""Offline compiler sanity check only, using the cached local Triton toolchain."""
from triton import compile as compile_kernel
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from .kernels import _int8, _quant, _tail
from .study import CONFIGS, SHAPES, key, plan


def check(fn, types, constants, warps, mma=None):
    signature = dict(zip(fn.arg_names, types.split(), strict=False)) | dict.fromkeys(constants, 'constexpr')
    src = ASTSource(fn, signature=signature, constexprs=constants)
    result = compile_kernel(src, target=GPUTarget('cuda', 80, 32),
                            options=dict(num_warps=warps, num_stages=2))
    if mma:
        assert any('mma.sync' in line and mma in line for line in result.asm['ptx'].splitlines())
    print(fn.__name__, constants, result.metadata.shared, flush=True)


def main():
    choices = plan()['winners']
    for k in {s[0] for s in SHAPES}:
        check(_quant, '*bf16 *i8 *fp32', dict(K=k, BLOCK=1 << (k-1).bit_length()), 4)
    for k, n in SHAPES:
        bm, bn, _, _, warps, _ = choices[key((k, n))]
        check(_tail, '*bf16 *i8 *fp32 *bf16 i32', dict(K=k, N=n, BM=bm, BN=bn), warps, '.f32.bf16.bf16.f32')
        for bm, bn, warps in CONFIGS:
            check(_int8, '*i8 *fp32 *i8 *fp32 *bf16', dict(K=k, N=n, BM=bm, BN=bn), warps, '.s32.s8.s8.s32')


if __name__ == '__main__':
    main()

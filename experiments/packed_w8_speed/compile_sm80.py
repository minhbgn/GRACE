"""Optional offline SM80 codegen check. Does not require a GPU or any weights."""
from inspect import signature

from .backend import CONFIGS, SHAPES
from .kernel import _prefill


def main():
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    types = dict(X='*bf16', Q='*i8', S='*fp32', Y='*bf16')
    passed = 0
    for k, n in SHAPES:
        for bm, bn, bk, gm, warps, stages in CONFIGS:
            constants = dict(K=k, N=n, BM=bm, BN=bn, BK=bk, GM=gm)
            if 'constexprs' in signature(ASTSource).parameters:
                src = ASTSource(_prefill, signature=types | dict.fromkeys(constants, 'constexpr'),
                                constexprs=constants)
            else:
                src = ASTSource(_prefill, signature=types, constants=constants)
            kernel = triton.compile(src, target=GPUTarget('cuda', 80, 32),
                                    options=dict(num_warps=warps, num_stages=stages))
            ptx = kernel.asm['ptx']
            assert 'mma.sync' in ptx and '.f32.bf16.bf16.f32' in ptx
            print(k, n, bm, bn, bk, 'shared bytes', kernel.metadata.shared, flush=True)
            passed += 1
    print(f'Triton {triton.__version__}: {passed} SM80 compilations, no GPU execution')


if __name__ == '__main__':
    main()

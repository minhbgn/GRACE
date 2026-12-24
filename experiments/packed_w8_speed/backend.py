"""Isolated experiment dispatch. No edits to the source-bound W8 loader or gate."""
from collections import Counter
from contextlib import contextmanager
from types import MethodType

from evaluation.protocols.postquant_images import require

# Input width, output width -> expected number of projections in the decoder.
SHAPES = {(2048, 1024): 56, (2048, 2048): 56, (2048, 6144): 56, (6144, 2048): 28}
# BM, BN, BK, grouped rows, warps, stages. Each divides its respective axis.
CONFIGS = (
    (64, 64, 32, 4, 4, 2), (64, 128, 32, 4, 4, 2),
    (128, 64, 32, 4, 4, 2), (128, 128, 32, 4, 8, 2),
    (64, 64, 64, 4, 4, 3), (64, 128, 64, 4, 4, 2),
    (128, 64, 64, 4, 4, 2), (128, 128, 64, 4, 8, 2),
    (64, 64, 128, 4, 4, 3), (64, 128, 128, 4, 4, 2),
    (128, 64, 128, 4, 4, 2), (128, 128, 128, 4, 8, 2),
)
# A future A8 path requires its own activation scales, integer accumulator and gate.
PRECISION = dict(weights='signed_int8', group_size=128, scale='fp32', activation='bf16',
                 activation_quantizer=None, accumulator='fp32', output='bf16')


def key(shape):
    return '%dx%d' % shape


def shape_of(module):
    return module.in_features, module.out_features


def projections(model):
    modules = [getattr(getattr(layer, branch), name)
               for layer in model.model.language_model.layers
               for branch, names in [('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                                     ('mlp', ('gate_proj', 'up_proj', 'down_proj'))]
               for name in names]
    require(Counter(map(shape_of, modules)) == SHAPES and len(set(modules)) == 196,
            'Unexpected decoder projection layout')
    return modules


def check_buffers(x, module, config):
    import torch
    k, n = shape_of(module)
    q, s = module.qweight, module.scales
    require((k, n) in SHAPES and tuple(config) in CONFIGS and module.group_size == 128
            and x.is_cuda and x.device == q.device == s.device and not module.allow_fp16
            and x.dtype == torch.bfloat16 and q.dtype == torch.int8 and s.dtype == torch.float32
            and x.shape == (512, k) and q.shape == (k, n) and s.shape == (k//128, n)
            and x.is_contiguous() and q.is_contiguous() and s.is_contiguous(),
            'Unsafe aligned W8A16 launch')


def fast_forward(module, x):
    from evaluation.protocols.qat_w8_runtime import QATW8Linear, check_activation_precision
    from .kernel import launch
    check_activation_precision(x, False)
    if x.shape[-1] != module.in_features or x.numel() != 512 * module.in_features:
        return QATW8Linear.forward(module, x)
    y, _ = launch(x.reshape(512, module.in_features).contiguous(), module, module._speed_config)
    module.audit['fused_calls'] += 1
    module.audit['optimized_calls'] += 1
    if module.bias is not None:
        y = y + module.bias.to(y.dtype)
    return y.reshape(*x.shape[:-1], module.out_features)


@contextmanager
def optimized(model, audit, choices, precision):
    """Bind only this loaded instance, preserving packed buffers, hooks and tail dispatch."""
    from evaluation.protocols.qat_w8_runtime import QATW8Linear
    require(precision == PRECISION and set(choices) == set(map(key, SHAPES))
            and all(tuple(c) in CONFIGS for c in choices.values()), 'Invalid backend or tuning table')
    modules = projections(model)
    require(all(type(m) is QATW8Linear and m.audit is audit and 'forward' not in vars(m)
                and not hasattr(m, '_speed_config') and not m.allow_fp16 for m in modules)
            and 'optimized_calls' not in audit, 'Expected untouched packed W8 modules')
    audit['optimized_calls'] = 0
    try:
        for m in modules:
            m._speed_config = tuple(choices[key(shape_of(m))])
            m.forward = MethodType(fast_forward, m)
        yield
    finally:
        for m in modules:
            vars(m).pop('forward', None)
            vars(m).pop('_speed_config', None)
        del audit['optimized_calls']

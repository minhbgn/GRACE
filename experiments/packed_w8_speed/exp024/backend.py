"""Instance-scoped prefill kernels, independent group arithmetic oracle and cost screen."""
from contextlib import contextmanager
from types import MethodType

import torch

from evaluation.protocols.postquant_images import require
from evaluation.protocols.qat_w8_runtime import QATW8Linear, check_activation_precision
from evaluation.protocols.w8_parity_diagnostics import comparison_stats, fp32_reference_precision, fp32_linear_reference
from .. import backend as old
from . import study


def reference_codes(x):
    values = x.float()
    peak = values.abs().amax(dim=1)
    scale = torch.where(peak == 0, 1., (peak/torch.full_like(peak, 127.)).clamp_min(1.e-30))
    mag = (values.abs()/scale[:, None] + .5).floor().clamp_max(127)
    return (values.sign()*mag).to(torch.int8), scale


def reference(x, module):
    # Every 128-term integer dot fits exactly in FP32 (including any partial sum).
    with fp32_reference_precision(x.device.type):
        codes, scale = reference_codes(x)
        acc = scale.new_zeros((len(x), module.out_features))
        for g, weights in enumerate(module.qweight.split(128)):
            partial = codes[:, g*128:(g+1)*128].float() @ weights.float()
            acc += partial * module.scales[g]
        return (acc * scale[:, None]).bfloat16()


def masked(x, module, config):
    from .kernels import tail
    k, n = old.shape_of(module)
    q, s = module.qweight, module.scales
    require(x.is_cuda and x.device == q.device == s.device and x.dtype == torch.bfloat16
            and x.ndim == 2 and 1 < len(x) < 512 and x.shape[1] == k and x.is_contiguous()
            and q.shape == (k, n) and s.shape == (k//128, n) and module.group_size == 128
            and q.dtype == torch.int8 and s.dtype == torch.float32 and q.is_contiguous()
            and s.is_contiguous() and not module.allow_fp16 and (k, n) in old.SHAPES
            and tuple(config) in old.CONFIGS and config[2] == 32, 'Unsafe partial launch')
    return tail(x, module, config)


def full(x, module, config, choice):
    from .kernels import quantize, integer
    old.check_buffers(x, module, config)
    require(choice in study.CONFIGS, 'Unexpected integer tile')
    return integer(*quantize(x), module, choice)


@contextmanager
def dispatch(model, audit, plan, arm, choices=None):
    require(arm in study.ARMS, 'Unknown arm')
    if arm == 'bf16':
        yield
        return
    if arm == 'a8':
        require(choices and set(choices) == set(plan['winners'])
                and all(c in study.CONFIGS for c in choices.values()), 'Missing integer winner')
    with old.optimized(model, audit, plan['winners'], old.PRECISION):
        if arm == 'fast':
            yield
            return
        def forward(module, x):
            check_activation_precision(x, False)
            require(x.shape[-1] == module.in_features, 'Feature shape drift')
            matrix = x.reshape(-1, module.in_features).contiguous()
            if len(matrix) == 1:
                return QATW8Linear.forward(module, x)
            if len(matrix) == 512:
                if arm == 'tail':
                    return old.fast_forward(module, x)
                choice = choices[old.key(old.shape_of(module))]
                y, _ = full(matrix, module, module._speed_config, choice)
                audit['optimized_calls'] += 1
                audit['integer_calls'] += 1
            else:
                y, _ = masked(matrix, module, module._speed_config)
                audit['tail_calls'] += 1
            audit['fused_calls'] += 1
            if module.bias is not None:
                y = y + module.bias.to(y.dtype)
            return y.reshape(*x.shape[:-1], module.out_features)

        audit.update(tail_calls=0, integer_calls=0)
        try:
            for module in old.projections(model):
                module.forward = MethodType(forward, module)
            yield
        finally:
            del audit['tail_calls'], audit['integer_calls']


def tune(model, plan):
    from triton.runtime.errors import OutOfResources
    from evaluation.protocols.int8_gemm import int8_matmul
    from ..diagnostics import samples
    from ..kernel import launch
    from .kernels import quantize, integer
    modules = {old.shape_of(m): m for m in old.projections(model)}
    results = {}
    for k, n in old.SHAPES:
        module = modules[k, n]
        name = old.key((k, n))
        cfg = plan['winners'][name]
        x = torch.randn(512, k, device='cuda', dtype=torch.bfloat16)
        weight = (module.qweight.float().reshape(-1, 128, n) *
                  module.scales[:, None, :]).reshape(k, n).T.bfloat16()
        tails = []
        for size in plan['tails']:
            a = x[:size]
            y, compiled = masked(a, module, cfg)
            require('.f32.bf16.bf16.f32' in compiled.asm['ptx']
                    and torch.equal(y, int8_matmul(a, module)), 'Tail reconstruction or MMA drift')
            oracle = comparison_stats(y, fp32_linear_reference(a, weight), rtol=.03, atol=.03)
            require(oracle['passed'], 'Tail FP32 oracle failed')
            tails.append(dict(rows=size, exact=True, oracle=oracle,
                              old=samples(lambda: int8_matmul(a, module)),
                              new=samples(lambda: masked(a, module, cfg))))
        del weight
        # Include zero, signed ties and outlier rows in the random arithmetic screen.
        x[0].zero_()
        x[1, :3] = x.new_tensor([127., .5, -.5])
        x[2, 0] = 512.
        codes, scales = quantize(x)
        ref_codes, ref_scales = reference_codes(x)
        require(torch.equal(codes, ref_codes) and torch.equal(scales, ref_scales), 'A8 quantizer drift')
        ref = reference(x, module)
        trials = []
        results[name] = dict(tails=tails, fast=samples(lambda: launch(x, module, cfg)),
                             quant=samples(lambda: quantize(x)), codes_exact=True,
                             workspace=codes.numel()+scales.numel()*4, trials=trials)
        for choice in study.CONFIGS:
            row = dict(config=choice)
            trials.append(row)
            try:
                out, compiled = full(x, module, cfg, choice)
                row.update(int8_mma=any('mma.sync' in line and '.s32.s8.s8.s32' in line
                                       for line in compiled.asm['ptx'].splitlines()),
                           shared=compiled.metadata.shared,
                           oracle=comparison_stats(out, ref, rtol=.01, atol=.001))
                if row['int8_mma'] and row['oracle']['passed']:
                    row['total'] = samples(lambda: full(x, module, cfg, choice))
                    row['scaled_dot'] = samples(lambda: integer(codes, scales, module, choice))
            except OutOfResources:
                row.clear()
                row.update(config=choice, failure='resources')
    return results

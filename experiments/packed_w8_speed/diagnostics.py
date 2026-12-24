"""Short, untimed CUDA traces and frozen-shape tuning. No model or prediction export."""
from contextlib import ExitStack, contextmanager
from statistics import median
import sys

import torch

from evaluation.protocols.postquant_images import require
from evaluation.protocols.qat_w8_runtime import QATW8Linear
from evaluation.protocols.video_trial_profile import summarize
from evaluation.protocols.w8_parity_diagnostics import comparison_stats, fp32_linear_reference
from .backend import CONFIGS, SHAPES, key, projections, shape_of


@contextmanager
def trace_chunk(model, index, output, *, cuda=True):
    """Enter Kineto only inside one decoder forward. Keep CPU and CUDA rows separate."""
    from torch.profiler import profile, ProfilerActivity, record_function
    from transformers.cache_utils import DynamicLayer
    from transformers.masking_utils import create_causal_mask, sdpa_mask
    traced = {DynamicLayer.update.__code__: 'cache.update',
              create_causal_mask.__code__: 'mask.causal', sdpa_mask.__code__: 'mask.sdpa'}
    decoder = model.model.language_model
    calls = 0
    scopes = {}
    active = ExitStack()
    prof = None

    def start(module, args):
        scopes[module] = record_function('linear.' + key(shape_of(module)))
        scopes[module].__enter__()

    def finish(module, args, result):
        scopes.pop(module).__exit__(None, None, None)

    def cache(frame, event, arg):
        if frame.f_code in traced:
            if event == 'call':
                scopes[frame] = record_function(traced[frame.f_code])
                scopes[frame].__enter__()
            elif event == 'return':
                scopes.pop(frame).__exit__(None, None, None)

    def begin(module, args, kwargs):
        nonlocal calls, prof
        calls += 1
        if calls != index:
            return
        require(kwargs['inputs_embeds'].shape[1] == 512 and sys.getprofile() is None,
                'Expected uninstrumented full prefill chunk')
        activities = [ProfilerActivity.CPU]
        if cuda:
            torch.cuda.synchronize()
            activities.append(ProfilerActivity.CUDA)
        prof = active.enter_context(profile(activities=activities))
        for linear in projections(model):
            active.enter_context(linear.register_forward_pre_hook(start))
            active.enter_context(linear.register_forward_hook(finish))
        active.callback(sys.setprofile, None)
        sys.setprofile(cache)

    def end(module, args, result):
        if calls != index:
            return
        active.close()
        require(not scopes, 'Profiler scopes incomplete')
        rows = {}
        for item in prof.key_averages():
            if not item.key.startswith(('linear.', 'cache.update', 'mask.', 'aten::_scaled_dot_product',
                                        'aten::cat', 'aten::repeat_interleave', 'aten::copy_')):
                continue
            device = 'cpu' if item.device_type == torch.autograd.DeviceType.CPU else 'cuda'
            group = rows.setdefault(item.key, dict(cpu=[], cuda=[]))
            group[device].append(dict(calls=item.count, cpu_us=item.cpu_time_total,
                                      device_us=item.device_time_total,
                                      annotation=bool(item.is_user_annotation), legacy=bool(item.is_legacy)))
        output.update(chunk=index, operators={k: summarize(v) for k, v in rows.items()})

    with active, decoder.register_forward_pre_hook(begin, with_kwargs=True), decoder.register_forward_hook(end):
        yield
    require(output, 'Requested profiler chunk was never reached')


def samples(fn):
    """Per-call CUDA milliseconds, after compilation and warmup."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 20)
    return values


def synthetic(k, n, cfg):
    from .kernel import launch
    # Exact power-of-two scales. Alternating inputs cancel identical adjacent codes.
    q = torch.randint(-128, 128, (n, k//2), device='cuda', dtype=torch.int8).repeat_interleave(2, 1)
    scales = torch.full((n, k//128), 1/128, device='cuda')
    layer = QATW8Linear(q, scales, None, dict(fused_calls=0))
    weight = (q.float() / 128).bfloat16()
    x = torch.randn(512, k, device='cuda', dtype=torch.bfloat16)
    checks = {}
    for pattern in ('random', 'cancellation', 'zero'):
        if pattern == 'cancellation':
            x[:, 1::2] = -x[:, ::2]
        if pattern == 'zero':
            x.zero_()
        actual, _ = launch(x, layer, cfg)
        checks[pattern] = comparison_stats(actual, fp32_linear_reference(x, weight), rtol=.02, atol=.02)
    return checks


def tune(model, save):
    from triton.runtime.errors import OutOfResources
    from .kernel import launch
    from evaluation.protocols.int8_gemm import int8_matmul
    modules = {shape_of(m): m for m in projections(model)}
    choices = {}
    for shape in SHAPES:
        k, n = shape
        m = modules[shape]
        x = torch.randn(512, k, device='cuda', dtype=torch.bfloat16)
        w = (m.qweight.T.float().reshape(n, -1, 128) * m.scales.T[..., None]).reshape(n, k).bfloat16()
        expected = fp32_linear_reference(x, w)
        control = int8_matmul(x, m)
        result = dict(shape=key(shape), packed_ms=samples(lambda: int8_matmul(x, m)),
                      dense_ms=samples(lambda: torch.nn.functional.linear(x, w)), trials=[])
        for cfg in CONFIGS:
            row = dict(config=list(cfg))
            result['trials'].append(row)
            try:
                y, compiled = launch(x, m, cfg)
                row.update(shared_bytes=compiled.metadata.shared,
                           bf16_mma='.f32.bf16.bf16.f32' in compiled.asm['ptx'],
                           oracle=comparison_stats(y, expected, rtol=.03, atol=.03),
                           control_exact=torch.equal(y, control))
                if row['oracle']['passed'] and row['bf16_mma'] and row['control_exact']:
                    row['ms'] = samples(lambda: launch(x, m, cfg))
            except OutOfResources:
                row['failure'] = 'resources'
        ranked = sorted((row for row in result['trials'] if 'ms' in row), key=lambda row: median(row['ms']))
        result['winner'] = None
        for row in ranked:
            row['synthetic'] = synthetic(k, n, row['config'])
            if all(v['passed'] for v in row['synthetic'].values()):
                result['winner'] = row['config']
                break
        save('tune', result)
        require(result['winner'], 'No validated configuration for ' + key(shape))
        choices[key(shape)] = result['winner']
        del w, x, control, expected
    return choices

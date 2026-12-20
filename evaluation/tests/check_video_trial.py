"""Bounded comparisons and kernel diagnostics. Never issue a benchmark gate."""
from collections import Counter
from contextlib import contextmanager
import sys

import torch

from evaluation.protocols import postquant_videos as v
from evaluation.protocols.postquant_images import digest, require
from evaluation.protocols.video_trial_runtime import AppendLayer
from evaluation.protocols.w8_parity_diagnostics import audit_packed_linears


def trace_identity(method, trace, ids, execution, groups, *, kv_bytes=4096):
    n, text = trace['original_input_visual_tokens'], trace['input_text_tokens']
    steps = ids.numel()
    require(trace['trial_execution'] == execution.receipt() and trace['output_text_tokens'] == steps
            and trace['prefill_chunk_tokens'] == execution.chunk, 'Trial execution mismatch')
    if method in ('baseline', 'fastv'):
        v.validate_static(method, trace, n, text, steps, groups, 1. if method == 'baseline' else .1,
                          kv_bytes=kv_bytes)
        require(trace['cache_lengths_by_step'] ==
                [[text+x+i for x in trace['decoder_layer_visual_tokens']] for i in range(steps)],
                'Missing physical cache history')
    else:
        v.validate_generation(method, trace, n, text, steps, groups, retention=.1,
                              chunk=execution.chunk, kv_bytes=kv_bytes)
    keys = ('selected_positions', 'selected_visual_ids', 'decoder_layer_visual_tokens', 'cache_lengths_by_step',
            'selection_events', 'selected_visual_ids_by_step', 'reentered_visual_tokens_by_step',
            'temporary_kv_tokens_by_step', 'retained_visual_tokens_by_temporal_group')
    return digest([ids.tolist(), {k: trace[k] for k in keys if k in trace}])


def compare_tensors(expected, actual, method, *, same_vision):
    (h, positions, mask, deep), logits = expected
    (other, pos, visual, levels), observed = actual
    require(len(levels) == len(deep) == 3 and len(logits) == len(observed) > 0, 'Incomplete tensor capture')

    def compare(a, b, tol):
        require(a.dtype == b.dtype and a.shape == b.shape and a.numel(), 'Tensor layout changed')
        maximum = 0.
        for x, y in zip(a.reshape(-1).split(2**20), b.reshape(-1).split(2**20), strict=True):
            require(torch.isfinite(x).all() and torch.isfinite(y).all(), 'Nonfinite intermediate or logits')
            torch.testing.assert_close(x, y, atol=tol, rtol=tol)
            maximum = max(maximum, (x.float()-y.float()).abs().max().item())
        return maximum

    return dict(positions=compare(positions, pos, 0.), mask=compare(mask, visual, 0.),
                features=[compare(a, b, 0. if same_vision else .01)
                          for a, b in zip([h, *deep], [other, *levels], strict=True)],
                logits=[compare(a, b, .01 if method == 'baseline' else .03)
                        for a, b in zip(logits, observed, strict=True)])


def check_arithmetic(records, names, chunk, prompt):
    require(len(records) == len(names) == 196 and set(records) == set(names), 'W8 module coverage')
    expected = [chunk]*(prompt//chunk) + ([prompt % chunk] if prompt % chunk else []) + [1]
    require(chunk in expected and 1 < prompt % chunk < chunk, 'Need full, tail and decode shapes')
    for calls in records.values():
        require([x['input_shape'][-2] for x in calls] == expected and
                all(x['weight_reconstruction']['passed'] is True and x['packed_vs_fp32']['passed'] is True
                    for x in calls), 'W8 shape or arithmetic mismatch')
    return dict(modules=196, rows=expected, checks=digest(records))


def arithmetic(model, features, sidecar, execution):
    """Exercise the chosen full and ragged launch shapes on every real W8 module."""
    from evaluation.protocols.video_memory_runtime import decoder_greedy_chunked
    from evaluation.protocols.qat_w8_runtime import QATW8Linear
    names = [name for name, module in model.named_modules() if isinstance(module, QATW8Linear)]
    with audit_packed_linears(model, sidecar) as records:
        decoder_greedy_chunked(model, features, 2, set(), True, execution.chunk)
    summary = check_arithmetic(records, names, execution.chunk, features[0].shape[1])
    return summary, records


@contextmanager
def kernel_trace(*, cuda=True):
    """Only for a short, fixed diagnostic. No patches to the model or CUDA kernels."""
    from torch.profiler import profile, ProfilerActivity, record_function
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.cache_utils import DynamicLayer
    from transformers.masking_utils import create_causal_mask, sdpa_mask
    from evaluation.protocols.qat_w8_runtime import QATW8Linear
    from evaluation.protocols.video_fastv_runtime import chunk_attention_mask
    scopes = {fn.__code__: 'trial.' + fn.__qualname__ for fn in (
        DynamicLayer.update, AppendLayer.update, QATW8Linear.forward, chunk_attention_mask,
        create_causal_mask, sdpa_mask)}
    active, totals = {}, Counter()

    def events(frame, event, arg):
        if frame.f_code not in scopes:
            return
        if event == 'call':
            active[frame] = record_function(scopes[frame.f_code])
            active[frame].__enter__()
        elif event == 'return':
            active.pop(frame).__exit__(None, None, None)

    class Transfers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten._to_copy.default, torch.ops.aten.copy_.default):
                src = args[0] if func == torch.ops.aten._to_copy.default else args[1]
                if src.device.type != result.device.type:
                    direction = 'h2d' if result.is_cuda else 'd2h'
                    totals[direction+'_count'] += 1
                    totals[direction+'_source_bytes'] += src.numel()*src.element_size()
            return result

    output = {}
    require(sys.getprofile() is None, 'External profiler already active')
    activities = [ProfilerActivity.CPU]
    if cuda:
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof, Transfers():
        sys.setprofile(events)
        try:
            yield output
        finally:
            sys.setprofile(None)
    require(not active, 'Unclosed kernel timing scope')
    operators = {}
    for item in prof.key_averages():
        if item.key.startswith(('trial.', 'aten::_scaled_dot_product', 'aten::_flash_attention',
                                'aten::_efficient_attention', 'aten::cat', 'aten::repeat_interleave')):
            operators[item.key] = dict(calls=item.count, cpu_us=item.cpu_time_total,
                                       device_us=item.device_time_total)
    require(any(k.startswith('aten::_scaled_dot_product') for k in operators), 'No SDPA backend observed')
    if cuda:
        require(any(item.device_type == torch.autograd.DeviceType.CUDA for item in prof.events()),
                'CUDA kernel tracing unavailable')
    output.update(operators=operators, transfers=dict(totals))

"""Bounded W8 arithmetic references and diagnostics, never a runtime fallback.

Legacy dense shadow linears run after a failed full-model check. They compare the
packed kernel with the original sidecar on identical real activations. Dense
weights are transient, one module at a time, and are excluded from benchmarks.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def comparison_stats(actual, expected, *, rtol, atol):
    record = dict(actual_shape=list(actual.shape), expected_shape=list(expected.shape),
        actual_dtype=str(actual.dtype), expected_dtype=str(expected.dtype),
        rtol=rtol, atol=atol, passed=False)
    if actual.shape != expected.shape or actual.numel() == 0:
        record['reason'] = 'shape mismatch or empty tensors'
        return record
    a, b = actual.detach().float(), expected.detach().float().to(actual.device)
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    record['finite'] = finite
    if not finite:
        record['reason'] = 'nonfinite tensors'
        return record
    diff = a - b
    rms = float(diff.square().mean().sqrt())
    ref_rms = float(b.square().mean().sqrt())
    close = torch.isclose(actual, expected.to(actual.device), rtol=rtol, atol=atol)
    mismatch = int((~close).sum())
    record.update(max_abs=float(diff.abs().max()), rms=rms, reference_rms=ref_rms,
        normalized_rms=rms / ref_rms if ref_rms else (0. if rms == 0 else None),
        mismatched_elements=mismatch, elements=actual.numel(),
        mismatch_fraction=mismatch / actual.numel(),
        passed=actual.dtype == expected.dtype and mismatch == 0)
    return record


def logits_stats(actual, expected, *, rtol=.03, atol=.03):
    record = comparison_stats(actual, expected, rtol=rtol, atol=atol)
    if actual.shape != expected.shape or not record.get('finite') or actual.shape[-1] < 2:
        return record
    a, b = actual.detach().float().reshape(-1, actual.shape[-1])[-1], expected.detach().float().reshape(-1, expected.shape[-1])[-1]
    av, ai = a.topk(min(5, a.numel()))
    bv, bi = b.topk(min(5, b.numel()))
    record.update(actual_top_ids=ai.tolist(), reference_top_ids=bi.tolist(),
        actual_top_logits=av.tolist(), reference_top_logits=bv.tolist(),
        top1_agrees=int(ai[0]) == int(bi[0]),
        actual_top1_margin=float(av[0] - av[1]), reference_top1_margin=float(bv[0] - bv[1]))
    return record


def precision_settings():
    matmul = torch.backends.cuda.matmul
    return dict(allow_tf32=matmul.allow_tf32,
        allow_bf16_reduced_precision_reduction=matmul.allow_bf16_reduced_precision_reduction,
        allow_fp16_reduced_precision_reduction=matmul.allow_fp16_reduced_precision_reduction,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


@contextmanager
def full_precision_reduction():
    """Diagnostic comparison only; restore the caller's CUDA flags on failure."""
    matmul = torch.backends.cuda.matmul
    saved = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_fp16_reduced_precision_reduction)
    try:
        matmul.allow_bf16_reduced_precision_reduction = False
        matmul.allow_fp16_reduced_precision_reduction = False
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction, matmul.allow_fp16_reduced_precision_reduction = saved


@contextmanager
def fp32_reference_precision(device_type):
    """Disable autocast and TF32 only inside the independent arithmetic oracle."""
    matmul = torch.backends.cuda.matmul
    saved_tf32, saved_precision = matmul.allow_tf32, torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        matmul.allow_tf32 = False
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(saved_precision)
        matmul.allow_tf32 = saved_tf32


def fp32_linear_reference(inputs, weight, bias=None):
    """Independent dense FP32 arithmetic on stored weights; round output once.

    This is a validation oracle, not a replacement inference implementation.
    Casting weights to FP32 preserves their stored 16-bit values exactly.
    """
    with fp32_reference_precision(inputs.device.type):
        return F.linear(inputs.float(), weight.to(device=inputs.device, dtype=torch.float32),
            None if bias is None else bias.to(device=inputs.device, dtype=torch.float32)).to(inputs.dtype)


@contextmanager
def audit_packed_linears(model, sidecar, progress=None):
    """Check every invocation on real inputs, including prefill and decode.

    Keep records (not tensors) per invocation, so a passing later call cannot
    overwrite a failure. Load one original dense weight at a time; remove hooks
    on exceptions. No packed module is replaced and outputs are never altered.
    """
    from evaluation.protocols.qat_w8_runtime import QATW8Linear
    records, handles = {}, []
    def hook(name):
        def check(module, args, output):
            inputs = args[0]
            weight = sidecar[name + '.weight'].to(inputs.device)
            restored = (module.qweight.T.float().reshape(module.out_features, -1, module.group_size)
                * module.scales.T[..., None]).reshape_as(weight).to(weight.dtype)
            weight_check = comparison_stats(restored, weight, rtol=0, atol=0)
            del restored
            expected = fp32_linear_reference(inputs, weight, sidecar.get(name + '.bias'))
            record = dict(input_shape=list(inputs.shape),
                phase='decode' if inputs.numel() // inputs.shape[-1] == 1 else 'prefill',
                weight_reconstruction=weight_check,
                packed_vs_fp32=comparison_stats(output, expected, rtol=.03, atol=.03))
            records.setdefault(name, []).append(record)
            if progress and len(records[name]) == 1 and len(records) % 16 == 0:
                progress.event('arithmetic_real_linears', modules_done=len(records))
        return check
    try:
        for name, module in model.named_modules():
            if isinstance(module, QATW8Linear):
                handles.append(module.register_forward_hook(hook(name)))
        yield records
    finally:
        for handle in handles:
            handle.remove()


def native_logits_from_features(model, features):
    """Same prepared features and one-query LM-head shape as StaticFastV.

    Use the native text-model forward, with no FastV adapter and no pruning.
    This avoids conflating re-encoded vision features or LM-head GEMM shapes
    with the packed decoder's numerical effect.
    """
    embeds, positions, mask, deep = features
    physical = torch.arange(embeds.shape[1], device=embeds.device)[None, None]
    result = model.model.language_model(inputs_embeds=embeds,
        position_ids=torch.cat((physical, positions), dim=0),
        attention_mask=torch.ones(embeds.shape[:2], device=embeds.device, dtype=torch.long),
        use_cache=True, visual_pos_masks=mask,
        deepstack_visual_embeds=deep or None, return_dict=True)
    return model.lm_head(result.last_hidden_state[:, -1:])


@contextmanager
def capture_decoder_samples(model):
    """Small transient CPU snapshots at fixed sequence positions, before DeepStack."""
    samples, handles = {}, []
    def hook(index):
        def capture(module, args, output):
            output = output[0] if isinstance(output, tuple) else output
            indices = sorted({0, output.shape[1] // 2, output.shape[1] - 1})
            samples[str(index)] = output[:, indices].detach().cpu().clone()
        return capture
    try:
        for index, layer in enumerate(model.model.language_model.layers):
            handles.append(layer.register_forward_hook(hook(index)))
        yield samples
    finally:
        for handle in handles:
            handle.remove()


def shadow_linear_record(module, inputs, output, source_weight, source_bias):
    """Same-input packed versus native linear, using the actual saved weight."""
    weight = source_weight.to(device=inputs.device)
    bias = source_bias.to(device=inputs.device) if source_bias is not None else None
    # Check CUDA reconstruction too: the earlier guard reconstructed on CPU.
    restored = (module.qweight.T.float().reshape(module.out_features, -1, module.group_size)
        * module.scales.T[..., None]).reshape_as(weight).to(weight.dtype)
    weight_check = comparison_stats(restored, weight, rtol=0, atol=0)
    del restored
    native = F.linear(inputs, weight, bias)
    with full_precision_reduction():
        full_accumulation = F.linear(inputs, weight, bias)
    return dict(input_shape=list(inputs.shape), weight_reconstruction=weight_check,
        packed_vs_native=comparison_stats(output, native, rtol=.03, atol=.03),
        packed_vs_full_accumulation=comparison_stats(output, full_accumulation, rtol=.03, atol=.03),
        native_vs_full_accumulation=comparison_stats(native, full_accumulation, rtol=.03, atol=.03))


@contextmanager
def shadow_packed_linears(model, sidecar, progress=None):
    from evaluation.protocols.qat_w8_runtime import QATW8Linear
    records, handles = {}, []
    def hook(name):
        def compare(module, args, output):
            records[name] = shadow_linear_record(module, args[0], output,
                sidecar[name + '.weight'], sidecar.get(name + '.bias'))
            if progress and len(records) % 16 == 0:
                progress.event('parity_shadow_linears', modules_done=len(records))
        return compare
    try:
        for name, module in model.named_modules():
            if isinstance(module, QATW8Linear):
                handles.append(module.register_forward_hook(hook(name)))
        yield records
    finally:
        for handle in handles:
            handle.remove()


def diagnose_failure(model, sidecar, features, reencoded, reference_logits,
                     reference_full_accumulation, reference_samples, static_logits,
                     reference_tokens, config, progress):
    from evaluation.protocols.fastv_runtime import StaticFastV, fastv_greedy
    result = dict(kind='failed_gate_diagnosis', gate_remains_failed=True,
        limitation='Dense shadow operations and precision variants are diagnostics, never benchmark execution')
    progress.event('parity_native_and_shadow_checks')
    with capture_decoder_samples(model) as packed_samples, shadow_packed_linears(model, sidecar, progress) as linear_records:
        native = native_logits_from_features(model, features)
    fixed_static = StaticFastV(model, features, config).forward()
    result.update(linears=linear_records,
        packed_native_vs_reference=logits_stats(native, reference_logits),
        packed_static_vs_packed_native=logits_stats(fixed_static, native, rtol=.01, atol=.01),
        packed_reencoded_static_vs_fixed_static=logits_stats(static_logits, fixed_static),
        packed_native_vs_reference_full_accumulation=logits_stats(native, reference_full_accumulation),
        decoder_samples={name: comparison_stats(packed_samples[name], value, rtol=.03, atol=.03)
                         for name, value in reference_samples.items()})
    result['features_after_device_roundtrip'] = dict(
        embeddings=comparison_stats(reencoded[0], features[0], rtol=0, atol=0),
        positions_equal=bool(torch.equal(reencoded[1], features[1])),
        visual_mask_equal=bool(torch.equal(reencoded[2], features[2])),
        deepstack=[comparison_stats(a, b, rtol=0, atol=0) for a, b in zip(reencoded[3], features[3])])
    progress.event('parity_greedy_diagnostic')
    tokens, _ = fastv_greedy(model, features, 8, set(), config, fixed=True)
    result['greedy'] = dict(reference_tokens=reference_tokens[0].tolist(),
        packed_tokens=tokens[0].tolist(), exact_agreement=bool(torch.equal(tokens, reference_tokens)))
    result['first_failed_decoder_sample'] = next((name for name, value in result['decoder_samples'].items() if not value['passed']), None)
    result['failed_shadow_linears'] = [name for name, value in linear_records.items() if not value['packed_vs_native']['passed']]
    result['nonexact_cuda_weights'] = [name for name, value in linear_records.items() if not value['weight_reconstruction']['passed']]
    if result['nonexact_cuda_weights']:
        action = 'Investigate CUDA weight reconstruction before model evaluation.'
    elif result['failed_shadow_linears']:
        action = 'Investigate the first failing same-input packed linear; compare native/full-accumulation errors.'
    elif not result['packed_static_vs_packed_native']['passed']:
        action = 'Investigate the decoder adapter on packed weights; native and static paths differ on identical features.'
    else:
        action = 'Inspect accumulated decoder differences and precision-control comparisons; small local errors do not waive the failed full-model gate.'
    result['next_action'] = action
    return result


def compact_failure_summary(report):
    """Share compact evidence while keeping all 196 detailed probes server-side."""
    diagnosis = report.get('parity_diagnostics', {})
    linears = diagnosis.get('linears', {})
    ranked = sorted(linears, key=lambda name: linears[name]['packed_vs_native'].get('rms', 0.), reverse=True)[:5]
    return dict(kind='w8_parity_failure_summary', status='failed',
        source_commit=report.get('source_commit'), source_identity=report.get('source_identity'),
        environment=report.get('environment'), precision_settings=report.get('precision_settings'),
        packed_vs_reference_logits=report.get('packed_vs_reference_logits'),
        reference_default_vs_full_accumulation=report.get('reference_default_vs_full_accumulation'),
        packed_native_vs_reference=diagnosis.get('packed_native_vs_reference'),
        packed_native_vs_reference_full_accumulation=diagnosis.get('packed_native_vs_reference_full_accumulation'),
        packed_static_vs_packed_native=diagnosis.get('packed_static_vs_packed_native'),
        packed_reencoded_static_vs_fixed_static=diagnosis.get('packed_reencoded_static_vs_fixed_static'),
        first_failed_decoder_sample=diagnosis.get('first_failed_decoder_sample'),
        decoder_samples=diagnosis.get('decoder_samples'),
        checked_linears=len(linears), failed_shadow_linears=diagnosis.get('failed_shadow_linears'),
        nonexact_cuda_weights=diagnosis.get('nonexact_cuda_weights'),
        worst_shadow_linears={name: linears[name] for name in ranked},
        features_after_device_roundtrip=diagnosis.get('features_after_device_roundtrip'),
        greedy=diagnosis.get('greedy'), next_action=diagnosis.get('next_action'),
        diagnostic_error=diagnosis.get('error'), gate_remains_failed=True)

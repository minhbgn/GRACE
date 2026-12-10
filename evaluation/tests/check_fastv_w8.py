#!/usr/bin/env python3
"""Manual bounded CUDA gate, or offline A100 compilation; never a benchmark."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TRITON_CACHE_DIR', '/tmp/grace-fastv-triton')


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=str) + '\n')


def compile_only(allow_fp16=False):
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from evaluation.protocols.int8_gemm import _w8_gemm
    for dtype in (('fp16', 'bf16') if allow_fp16 else ('bf16',)):
        source = ASTSource(_w8_gemm, signature={'X': '*' + dtype, 'Q': '*i8',
            'S': '*fp32', 'Y': '*' + dtype, 'M': 'i32'}, constants={
            'N': 160, 'K': 256, 'G': 128, 'BM': 32, 'BN': 64, 'BK': 32})
        kernel = triton.compile(source, target=GPUTarget('cuda', 80, 32), options={'num_warps': 4})
        print(f'PASS offline A100 {dtype} PTX compilation: {len(kernel.asm["ptx"])} bytes; no CUDA execution')


def environment():
    import torch
    import transformers
    return dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
        triton=importlib.metadata.version('triton'), cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
        capability=torch.cuda.get_device_capability(0))


def compare(actual, expected, *, rtol, atol, records=None, name=None):
    import torch
    from evaluation.protocols.w8_parity_diagnostics import comparison_stats
    record = comparison_stats(actual, expected, rtol=rtol, atol=atol)
    if records is not None:
        records[name] = record  # Preserve statistics even when assert_close raises.
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return record


def kernel_check(shapes=((128, 64), (256, 160), (384, 65)), *, stress=False, records=None, progress=None, allow_fp16=False):
    import torch
    from evaluation.protocols.qat_w8_runtime import recover_codes, QATW8Linear
    from evaluation.protocols.w8_parity_diagnostics import comparison_stats, fp32_linear_reference
    records = [] if records is None else records
    cases = [(1, 'random'), (33, 'random'), (577, 'random')]
    if stress:
        cases += [(33, 'zero'), (33, 'cancellation')]
    for dtype in ((torch.float16, torch.bfloat16) if allow_fp16 else (torch.bfloat16,)):
        for k, n in shapes:
            log_scale = torch.linspace(-7., -3., n * k // 128)
            codes = torch.randint(-128, 128, (n, k))
            scale = log_scale.exp().reshape(n, -1).repeat_interleave(128, dim=1)
            audit = {'fused_calls': 0}
            for m, pattern in cases:
                if progress:
                    progress.event('kernel_checks', dtype=str(dtype), m=m, k=k, n=n, pattern=pattern)
                candidate = codes.clone() if pattern == 'cancellation' else codes
                if pattern == 'cancellation':
                    candidate[:, 1::2] = candidate[:, ::2]
                weight = (candidate * scale).to(dtype)
                recovered, scales = recover_codes(weight, log_scale)
                torch.testing.assert_close(recovered, candidate.to(torch.int8), rtol=0, atol=0)
                linear = QATW8Linear(recovered, scales, None, audit, allow_fp16=allow_fp16).cuda()
                x = torch.randn(m, k, device='cuda:0', dtype=dtype)
                if pattern == 'zero':
                    x.zero_()
                elif pattern == 'cancellation':
                    x[:, 1::2] = -x[:, ::2]
                expected = fp32_linear_reference(x, weight)
                actual = linear(x)
                # Preserve the original synthetic tolerances. All results are
                # retained, including failures, for the arithmetic decision.
                tolerance = .02 if dtype == torch.bfloat16 else .002
                error = comparison_stats(actual, expected, rtol=tolerance, atol=tolerance)
                records.append(dict(dtype=str(dtype), m=m, k=k, n=n, pattern=pattern, **error))
                del linear, expected, actual, x
            if audit['fused_calls'] != len(cases):
                raise ValueError('Missing fused W8 kernel calls')
    return records


def adapter_checks(model, features, native_logits, native_tokens, reference_tokens, score_layer, progress, result=None):
    """Same-backend full-retention, fixed-subset cache replay and request state."""
    import torch
    from evaluation.protocols.fastv_runtime import FastVConfig, StaticFastV, fastv_greedy
    from evaluation.protocols.w8_parity_diagnostics import comparison_stats
    result = {} if result is None else result
    failures = result.setdefault('failures', [])
    result['status'] = 'running'
    full = FastVConfig(1., score_layer)
    static = StaticFastV(model, features, full).forward()
    result['packed_native_vs_static'] = comparison_stats(static, native_logits, rtol=.01, atol=.01)
    if not result['packed_native_vs_static']['passed']:
        failures.append('Packed native/static no-pruning logits differ')
    tokens, timing = fastv_greedy(model, features, 8, set(), full, fixed=True)
    result['packed_native_vs_static_greedy'] = bool(torch.equal(tokens, native_tokens))
    result['dense_vs_packed_greedy'] = bool(torch.equal(tokens, reference_tokens))
    result['packed_tokens'] = tokens[0].tolist()
    result['reference_tokens'] = reference_tokens[0].tolist()
    result['packed_no_pruning'] = timing
    if not result['packed_native_vs_static_greedy'] or not result['dense_vs_packed_greedy']:
        failures.append('Exact eight-token greedy comparison failed')
    config = FastVConfig(.5, score_layer)
    state = StaticFastV(model, features, config)
    logits = state.forward()
    result['pruned_prefill_finite'] = bool(torch.isfinite(logits).all())
    if not result['pruned_prefill_finite']:
        failures.append('Nonfinite pruned prefill logits')
    keep = state.indices.clone()
    embeds, positions, mask, deep = features
    result['cached_replay_checks'] = []
    for step in range(3):
        progress.event('cached_replay_check', repeat=step + 1)
        embedding = model.model.get_input_embeddings()(logits.argmax(-1))
        embeds = torch.cat((embeds, embedding), dim=1)
        positions = torch.cat((positions, torch.full((3, 1, 1), state.next_position + step,
            device=positions.device, dtype=positions.dtype)), dim=-1)
        mask = torch.cat((mask, torch.zeros((1, 1), dtype=torch.bool, device=mask.device)), dim=1)
        keep = torch.cat((keep, torch.tensor([embeds.shape[1] - 1], device=keep.device)))
        replay = StaticFastV(model, (embeds, positions, mask, deep), config)
        expected = replay.forward(use_cache=False, fixed_indices=keep)
        logits = state.forward(embedding)
        record = comparison_stats(logits, expected, rtol=.03, atol=.03)
        result['cached_replay_checks'].append(record)
        if not record['passed']:
            failures.append(f'Cached/uncached replay step {step + 1} failed')
    del state, replay
    progress.event('repeat_request_checks')
    reduced_tokens, reduced_timing = fastv_greedy(model, features, 8, set(), config, fixed=True)
    repeated, _ = fastv_greedy(model, features, 8, set(), config, fixed=True)
    result['repeat_request_exact'] = bool(torch.equal(reduced_tokens, repeated))
    if not result['repeat_request_exact']:
        failures.append('Repeated request changed deterministic outputs')
    result.update(reduced_tokens=reduced_tokens[0].tolist(), static_fastv=reduced_timing,
        status='failed' if failures else 'passed', failures=failures)
    return result


def run(args, report, output, progress):
    progress.event('importing_libraries')
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from evaluation.protocols.fastv_runtime import FastVConfig, StaticFastV, fastv_greedy, validate_fastv_inputs
    from evaluation.protocols.token_reduction_runtime import prepare_features, decoder_greedy
    from evaluation.protocols.qat_w8_runtime import (load_w8, convert_w8, file_sha256,
        w8_source_identity, w8_model_identity)
    from evaluation.protocols.w8_parity_diagnostics import (audit_packed_linears,
        full_precision_reduction, logits_stats, native_logits_from_features, precision_settings)
    from evaluation.protocols.w8_gate_contract import arithmetic_status, finalize_gate, precision_policy
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    progress.event('inventory_and_hashes')
    report.update(precision_policy=precision_policy(args.allow_fp16),
        environment=environment(), precision_settings=precision_settings(), seed=42, attention=args.attn,
        score_layer=args.score_layer, runtime='packed', image_sha256=file_sha256(args.image),
        model_identity=w8_model_identity(args.model), source_identity=w8_source_identity(),
        prompt=args.prompt, max_new_tokens=8,
        tolerances=dict(no_pruning=dict(rtol=.01, atol=.01), real_linear=dict(rtol=.03, atol=.03),
                        cross_backend_logits=dict(rtol=.03, atol=.03, blocking=False),
                        synthetic_bf16=dict(rtol=.02, atol=.02), synthetic_fp16=dict(rtol=.002, atol=.002),
                        generation='exact eight greedy tokens; no EOS stopping',
                        weight_reconstruction='bitwise in export dtype'),
        arithmetic_reference='FP32 F.linear on stored 16-bit weights; TF32 and autocast disabled; output rounded to input dtype')
    report['kernel_checks'] = []
    report['checks']['arithmetic'] = dict(status='running')
    kernel_check(records=report['kernel_checks'], progress=progress, allow_fp16=args.allow_fp16)
    write(output / 'report.json', report)
    progress.event('loading_reference_model')
    model, _ = load_w8(args.model, args.attn, progress=progress, allow_fp16=args.allow_fp16)
    shapes = sorted({(module.in_features, module.out_features) for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name.startswith('model.language_model.layers.')})
    report['real_kernel_shapes'] = shapes
    kernel_check(shapes, stress=True, records=report['kernel_checks'], progress=progress, allow_fp16=args.allow_fp16)
    progress.event('preparing_diagnostic_image')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = dict(shortest_edge=4096, longest_edge=589824)
    processor.image_processor.min_pixels, processor.image_processor.max_pixels = 4096, 589824
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    text = processor.apply_chat_template([{'role': 'user', 'content': [
        {'type': 'image'}, {'type': 'text', 'text': args.prompt}]}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt').to('cuda:0')
    validate_fastv_inputs(model, inputs)
    features = prepare_features(model, inputs)
    report['input_ids'] = inputs['input_ids'][0].tolist()
    report['image_grid_thw'] = inputs['image_grid_thw'].tolist()
    progress.event('reference_parity_checks')
    original_logits = model(**inputs, use_cache=False).logits[:, -1:].clone()
    static_logits = StaticFastV(model, features, FastVConfig(1., args.score_layer)).forward()
    report['reference_no_pruning_logits'] = logits_stats(static_logits, original_logits, rtol=.01, atol=.01)
    reference_native_logits = native_logits_from_features(model, features)
    report['reference_native_same_features'] = logits_stats(reference_native_logits, original_logits, rtol=.01, atol=.01)
    with full_precision_reduction():
        reference_full_accumulation = native_logits_from_features(model, features)
    report['reference_default_vs_full_accumulation'] = logits_stats(reference_native_logits, reference_full_accumulation)
    reference_tokens, _ = decoder_greedy(model, features, 8, set(), fixed=True)
    reference_fastv, _ = fastv_greedy(model, features, 8, set(), FastVConfig(1., args.score_layer), fixed=True)
    reference_greedy_exact = bool(torch.equal(reference_tokens, reference_fastv))
    model.cpu()
    torch.cuda.empty_cache()
    progress.event('loading_sidecar')
    sidecar = torch.load(args.model / 'qat_quantized_weights.bin', map_location='cpu', weights_only=True)
    audit = convert_w8(model, sidecar, sidecar_sha256=file_sha256(args.model / 'qat_quantized_weights.bin'),
        progress=progress, allow_fp16=args.allow_fp16)
    report['runtime_audit'] = audit
    write(output / 'report.json', report)
    model.cuda()
    progress.event('packed_arithmetic_checks')
    # Same prepared features isolate decoder packing. Audit all calls without
    # changing outputs; later passing decode calls cannot overwrite a failure.
    with audit_packed_linears(model, sidecar, progress) as linear_records:
        report['real_linear_checks'] = linear_records
        packed_native_logits = native_logits_from_features(model, features)
        packed_native_tokens, _ = decoder_greedy(model, features, 8, set(), fixed=True)
    report['real_linear_checks'] = linear_records
    report['checks']['arithmetic'] = arithmetic_status(linear_records,
        [item['name'] for item in audit['modules']], report['kernel_checks'], allow_fp16=args.allow_fp16)
    del sidecar
    report['packed_vs_reference_logits'] = logits_stats(packed_native_logits, original_logits)
    report['packed_native_vs_reference_full_accumulation'] = logits_stats(packed_native_logits, reference_full_accumulation)
    write(output / 'report.json', report)
    progress.event('packed_adapter_checks')
    report['checks']['adapter'] = dict(status='running')
    adapter = adapter_checks(model, features, packed_native_logits,
        packed_native_tokens, reference_tokens, args.score_layer, progress,
        result=report['checks']['adapter'])
    adapter['reference_no_pruning_logits'] = report['reference_no_pruning_logits']
    adapter['reference_native_same_features'] = report['reference_native_same_features']
    adapter['reference_native_vs_static_greedy'] = reference_greedy_exact
    if not all((report['reference_no_pruning_logits']['passed'],
                report['reference_native_same_features']['passed'], reference_greedy_exact)):
        adapter['failures'].append('Dense reference native/static no-pruning mismatch')
    # Also check the actual deployment feature path after CPU/CUDA movement.
    reencoded = prepare_features(model, inputs)
    same_features = (len(reencoded[3]) == len(features[3]) and
        all(torch.equal(a, b) for a, b in zip(reencoded[:3], features[:3])) and
        all(torch.equal(a, b) for a, b in zip(reencoded[3], features[3])))
    adapter['features_after_device_roundtrip_exact'] = same_features
    reencoded_logits = StaticFastV(model, reencoded, FastVConfig(1., args.score_layer)).forward()
    adapter['reencoded_vs_fixed_logits'] = logits_stats(reencoded_logits, packed_native_logits, rtol=.01, atol=.01)
    if not same_features or not adapter['reencoded_vs_fixed_logits']['passed']:
        adapter['failures'].append('Deployment feature-path parity failed')
    if audit['fused_calls'] <= 0:
        adapter['failures'].append('No packed W8 execution')
    adapter['status'] = 'failed' if adapter['failures'] else 'passed'
    report['checks']['adapter'] = adapter
    if getattr(args, 'check_dynamic_fastv', False):
        from evaluation.tests.dynamic_fastv_checks import dynamic_adapter_checks
        progress.event('dynamic_fastv_adapter_checks')
        report['checks']['dynamic_fastv'] = dict(status='running')
        dynamic_adapter_checks(model, reencoded, args.score_layer, progress,
            result=report['checks']['dynamic_fastv'])
    report.update(runtime_audit=audit, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        limitation='One diagnostic image; arithmetic and adapter checks only, not benchmark quality, throughput or worst-case memory. Dense oracles are excluded from deployment measurements.')
    if not finalize_gate(report):
        write(output / 'report.json', report)
        raise AssertionError('W8 dtype-scoped FP32-oracle v3 failed: inspect checks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--allow-fp16', action='store_true', default=False,
        help='Opt in to FP16 execution and require FP16 synthetic checks; model loading remains BF16')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu', help='Physical GPU index; existing idle/ownership guard applies')
    parser.add_argument('--attn', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    parser.add_argument('--score-layer', type=int, default=1, help='Zero based; compact before the following layer')
    parser.add_argument('--check-dynamic-fastv', action='store_true',
        help='Also require uncached dynamic FastV parity, reranking/replay and repeat checks')
    parser.add_argument('--prompt', default='Describe the image briefly.')
    args = parser.parse_args()
    if args.compile_only:
        compile_only(args.allow_fp16)
        return
    if args.gpu is None or not args.gpu.isdecimal() or any(x is None for x in (args.model, args.image, args.output)):
        parser.error('CUDA gate requires --gpu N --model PATH --image FILE --output NEW_DIRECTORY')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=args.gpu,
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
    args.output.mkdir(parents=True, exist_ok=False)
    from evaluation.protocols.w8_gate_contract import W8_GATE_CONTRACT
    report = dict(status='running', kind='bounded_w8_fastv_correctness_gate',
        contract=W8_GATE_CONTRACT, quality_status='not_evaluated', deployment_validated=False,
        checks={name: dict(status='not_run') for name in ('arithmetic', 'adapter')},
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        dirty_state=subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True))
    if args.check_dynamic_fastv:
        report['checks']['dynamic_fastv'] = dict(status='not_run')
    write(args.output / 'report.json', report)
    from evaluation.protocols.evaluation_progress import ProgressLog
    with ProgressLog(args.output, kind='w8_fastv_gate') as progress:
        try:
            progress.event('checking_gpu_ownership')
            with gpu_lock(args.gpu):
                ensure_gpu_idle(args.gpu)
                run(args, report, args.output, progress)
        except BaseException as error:
            report.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            for check in report['checks'].values():
                if check.get('status') == 'running':
                    check.update(status='failed', error_type=type(error).__name__, error=str(error))
            raise
        finally:
            write(args.output / 'report.json', report)
            from evaluation.protocols.w8_gate_contract import gate_summary
            write(args.output / 'diagnostic_summary.json', gate_summary(report))
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()

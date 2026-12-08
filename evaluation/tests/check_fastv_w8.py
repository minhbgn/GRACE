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


def compile_only():
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from evaluation.protocols.int8_gemm import _w8_gemm
    for dtype in ('fp16', 'bf16'):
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


def kernel_check():
    import torch
    from evaluation.protocols.qat_w8_runtime import recover_codes, QATW8Linear
    records = []
    for dtype in (torch.float16, torch.bfloat16):
        for k, n in ((128, 64), (256, 160), (384, 65)):
            log_scale = torch.linspace(-7., -3., n * k // 128)
            codes = torch.randint(-128, 128, (n, k))
            weight = (codes * log_scale.exp().reshape(n, -1).repeat_interleave(128, dim=1)).to(dtype)
            recovered, scales = recover_codes(weight, log_scale)
            torch.testing.assert_close(recovered, codes.to(torch.int8), rtol=0, atol=0)
            audit = {'fused_calls': 0}
            linear = QATW8Linear(recovered, scales, None, audit).cuda()
            for m in (1, 33, 577):
                x = torch.randn(m, k, device='cuda:0', dtype=dtype)
                expected = (x.float() @ weight.cuda().float().T).to(dtype)
                actual = linear(x)
                # Fixed before execution; BF16 permits one/few output ulps near
                # a rounding boundary. Record deviations rather than hiding them.
                tolerance = .02 if dtype == torch.bfloat16 else .002
                error = compare(actual, expected, rtol=tolerance, atol=tolerance)
                records.append(dict(dtype=str(dtype), m=m, k=k, n=n, **error))
            if audit['fused_calls'] != 3:
                raise ValueError('Missing fused W8 kernel calls')
    return records


def run(args, report, output, progress):
    progress.event('importing_libraries')
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from evaluation.protocols.fastv_runtime import (FastVConfig, StaticFastV, fastv_greedy, validate_fastv_inputs)
    from evaluation.protocols.token_reduction_runtime import prepare_features, decoder_greedy
    from evaluation.protocols.qat_w8_runtime import (load_w8, convert_w8, file_sha256,
        w8_source_identity, w8_model_identity)
    from evaluation.protocols.w8_parity_diagnostics import (capture_decoder_samples,
        compact_failure_summary, diagnose_failure, full_precision_reduction, logits_stats,
        native_logits_from_features, precision_settings)
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    progress.event('inventory_and_hashes')
    report.update(environment=environment(), precision_settings=precision_settings(), seed=42, attention=args.attn,
        score_layer=args.score_layer, runtime='packed', image_sha256=file_sha256(args.image),
        model_identity=w8_model_identity(args.model), source_identity=w8_source_identity(),
        prompt=args.prompt, max_new_tokens=8,
        tolerances=dict(no_pruning=dict(rtol=.01, atol=.01), conversion=dict(rtol=.03, atol=.03),
                        generation='exact eight greedy tokens; no EOS stopping',
                        weight_reconstruction='bitwise in export dtype'))
    progress.event('kernel_checks')
    report['kernel_checks'] = kernel_check()
    write(output / 'report.json', report)
    progress.event('loading_reference_model')
    model, _ = load_w8(args.model, args.attn, progress=progress)
    probe_layers = (0, model.config.text_config.num_hidden_layers - 1)
    layer_probes = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(
                name.startswith(f'model.language_model.layers.{index}.') for index in probe_layers):
            x = torch.randn(3, module.in_features, device='cuda:0', dtype=torch.bfloat16)
            layer_probes[name] = (x, module(x))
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
    state = StaticFastV(model, features, FastVConfig(1., args.score_layer))
    compare(state.forward(), original_logits, rtol=.01, atol=.01,
        records=report, name='reference_no_pruning_logits')
    del state
    # Keep identical vision/position inputs and native decoder samples, so a
    # later failure can separate packing from adapter and image recomputation.
    reference_features = features
    with capture_decoder_samples(model) as reference_samples:
        reference_native_logits = native_logits_from_features(model, reference_features)
    report['reference_native_same_features'] = logits_stats(reference_native_logits, original_logits)
    with full_precision_reduction():
        reference_full_accumulation = native_logits_from_features(model, reference_features)
    report['reference_default_vs_full_accumulation'] = logits_stats(reference_native_logits, reference_full_accumulation)
    reference_tokens, _ = decoder_greedy(model, features, 8, set(), fixed=True)
    reference_fastv, _ = fastv_greedy(model, features, 8, set(), FastVConfig(1., args.score_layer), fixed=True)
    if not torch.equal(reference_tokens, reference_fastv):
        raise ValueError('Reference full-retention greedy mismatch')
    model.cpu()
    torch.cuda.empty_cache()
    progress.event('loading_sidecar')
    sidecar = torch.load(args.model / 'qat_quantized_weights.bin', map_location='cpu', weights_only=True)
    audit = convert_w8(model, sidecar, sidecar_sha256=file_sha256(args.model / 'qat_quantized_weights.bin'), progress=progress)
    report['runtime_audit'] = audit
    write(output / 'report.json', report)
    progress.event('packed_parity_checks')
    model.cuda()
    report['real_linear_checks'] = {}
    for name, (x, expected) in layer_probes.items():
        compare(model.get_submodule(name)(x), expected, rtol=.03, atol=.03,
            records=report['real_linear_checks'], name=name)
    del layer_probes
    features = prepare_features(model, inputs)
    packed_logits = StaticFastV(model, features, FastVConfig(1., args.score_layer)).forward()
    report['packed_vs_reference_logits'] = logits_stats(packed_logits, original_logits)
    write(output / 'report.json', report)
    if not report['packed_vs_reference_logits']['passed']:
        # Diagnose without promoting a failed attempt or modifying its threshold.
        # Preserve the original failure even if a secondary diagnostic fails.
        try:
            report['parity_diagnostics'] = diagnose_failure(model, sidecar,
                reference_features, features, reference_native_logits,
                reference_full_accumulation, reference_samples, packed_logits,
                reference_tokens, FastVConfig(1., args.score_layer), progress)
        except Exception as diagnostic_error:
            report['parity_diagnostics'] = dict(status='diagnostic_error',
                error_type=type(diagnostic_error).__name__, error=str(diagnostic_error),
                traceback=traceback.format_exc(), gate_remains_failed=True)
        write(output / 'report.json', report)
        write(output / 'diagnostic_summary.json', compact_failure_summary(report))
    compare(packed_logits, original_logits, rtol=.03, atol=.03,
        records=report, name='packed_vs_reference_logits_assertion')
    del sidecar
    packed_tokens, packed_timing = fastv_greedy(model, features, 8, set(), FastVConfig(1., args.score_layer), fixed=True)
    if not torch.equal(packed_tokens, reference_tokens):
        raise ValueError('Packed/reference full-retention greedy mismatch')
    # The same frozen subset must match full uncached replay for several decode
    # steps. This is stronger than finite-output and cache-length checks alone.
    config = FastVConfig(.5, args.score_layer)
    state = StaticFastV(model, features, config)
    logits = state.forward()
    keep = state.indices.clone()
    embeds, positions, mask, deep = features
    report['cached_replay_checks'] = []
    for step in range(3):
        progress.event('cached_replay_check', repeat=step + 1)
        token = logits.argmax(-1)
        embedding = model.model.get_input_embeddings()(token)
        embeds = torch.cat((embeds, embedding), dim=1)
        positions = torch.cat((positions, torch.full((3, 1, 1), state.next_position + step,
            device=positions.device, dtype=positions.dtype)), dim=-1)
        mask = torch.cat((mask, torch.zeros((1, 1), dtype=torch.bool, device=mask.device)), dim=1)
        keep = torch.cat((keep, torch.tensor([embeds.shape[1] - 1], device=keep.device)))
        replay = StaticFastV(model, (embeds, positions, mask, deep), config)
        expected = replay.forward(use_cache=False, fixed_indices=keep)
        logits = state.forward(embedding)
        report['cached_replay_checks'].append(compare(logits, expected, rtol=.03, atol=.03))
        del replay
    del state
    progress.event('repeat_request_checks')
    reduced_tokens, reduced_timing = fastv_greedy(model, features, 8, set(), config, fixed=True)
    repeated, _ = fastv_greedy(model, features, 8, set(), config, fixed=True)
    if not torch.equal(reduced_tokens, repeated):
        raise ValueError('Repeated request changed deterministic outputs')
    if audit['fused_calls'] <= 0:
        raise ValueError('No packed W8 execution')
    report.update(status='passed', reference_tokens=reference_tokens[0].tolist(),
        reduced_tokens=reduced_tokens[0].tolist(), packed_no_pruning=packed_timing,
        static_fastv=reduced_timing, runtime_audit=audit,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        limitation='One diagnostic image, not benchmark accuracy/latency or worst-case memory validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu', help='Physical GPU index; existing idle/ownership guard applies')
    parser.add_argument('--attn', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    parser.add_argument('--score-layer', type=int, default=1, help='Zero based; compact before the following layer')
    parser.add_argument('--prompt', default='Describe the image briefly.')
    args = parser.parse_args()
    if args.compile_only:
        compile_only()
        return
    if args.gpu is None or not args.gpu.isdecimal() or any(x is None for x in (args.model, args.image, args.output)):
        parser.error('CUDA gate requires --gpu N --model PATH --image FILE --output NEW_DIRECTORY')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=args.gpu,
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', kind='bounded_w8_fastv_correctness_gate',
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        dirty_state=subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True))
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
            raise
        finally:
            write(args.output / 'report.json', report)
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()

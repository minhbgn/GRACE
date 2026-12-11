#!/usr/bin/env python3
"""Manual supplemental GPU gate. Does not replace or modify the W8 gate."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'image', 'output', 'w8-gate', 'reduction-config'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--methods', default='dart,sparsevlm_fixed,sparsevlm')
    parser.add_argument('--retentions', default='.5')
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--attn', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    parser.add_argument('--w8-runtime', choices=['reference', 'packed'], default='packed')
    parser.add_argument('--allow-fp16', action='store_true', default=False)
    args = parser.parse_args()
    if not args.gpu.isdecimal():
        parser.error('--gpu must be one physical GPU index')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=args.gpu,
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    from transformers import AutoProcessor
    from PIL import Image
    from evaluation.protocols.feature_selectors import METHODS, config_from_policy
    from evaluation.protocols.feature_reduction_contract import CONTRACT, source_identity
    from evaluation.protocols.qat_w8_runtime import load_w8, validate_w8_gate, file_sha256
    from evaluation.protocols.token_reduction_runtime import prepare_features
    from evaluation.protocols.fastv_runtime import validate_fastv_inputs
    from evaluation.protocols.evaluation_progress import ProgressLog
    from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
    from evaluation.tests.feature_reduction_checks import adapter_checks
    from evaluation.tests.check_fastv_w8 import environment
    methods = args.methods.split(',')
    ratios = [float(r) for r in args.retentions.split(',')]
    if (not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods)
            or not ratios or len(set(ratios)) != len(ratios) or any(not 0 < r < 1 for r in ratios)):
        parser.error('Choose unique DART/SparseVLM methods and retentions in (0,1)')
    options = json.loads(args.reduction_config.read_text())
    report = dict(contract=CONTRACT, status='running', source_identity=source_identity(),
        w8_gate_sha256=file_sha256(args.w8_gate), attention=args.attn, runtime=args.w8_runtime,
        allow_fp16=args.allow_fp16, quality_status='not_evaluated', deployment_validated=False,
        image_sha256=file_sha256(args.image), checks=[])
    args.output.mkdir(parents=True, exist_ok=False)
    def save():
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        validate_w8_gate(json.loads(args.w8_gate.read_text()), args.model, args.attn,
                         args.w8_runtime, allow_fp16=args.allow_fp16)
        with gpu_lock(args.gpu), torch.inference_mode(), ProgressLog(args.output, kind=CONTRACT) as progress:
            ensure_gpu_idle(args.gpu)
            torch.manual_seed(42)
            model, audit = load_w8(args.model, args.attn, packed=args.w8_runtime == 'packed',
                                  progress=progress, allow_fp16=args.allow_fp16)
            report['environment'] = environment()
            processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
            processor.image_processor.size = dict(shortest_edge=4096, longest_edge=589824)
            processor.image_processor.min_pixels, processor.image_processor.max_pixels = 4096, 589824
            with Image.open(args.image) as source:
                image = source.convert('RGB')
            prompt = processor.apply_chat_template([dict(role='user', content=[
                dict(type='image'), dict(type='text', text='Describe the image briefly.')])],
                tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=[image], return_tensors='pt').to('cuda:0')
            validate_fastv_inputs(model, inputs)
            features = prepare_features(model, inputs)
            for method in methods:
                for ratio in ratios:
                    config = config_from_policy(method, ratio, options, args.allow_fp16)
                    progress.event('method_checks', method=method, retention=ratio)
                    before = audit['fused_calls']
                    check = dict(config=config.payload(), status='running')
                    report['checks'].append(check)
                    save()
                    adapter_checks(model, features, config, result=check)
                    check['fused_w8_calls'] = audit['fused_calls'] - before
                    if args.w8_runtime == 'packed' and check['fused_w8_calls'] <= 0:
                        check['failures'].append('No actual packed W8 execution')
                    if min(check['telemetry']['decoder_layer_visual_tokens']) >= int(features[2].sum()):
                        check['failures'].append('Fixture did not exercise physical visual reduction')
                    check['status'] = 'failed' if check['failures'] else 'passed'
                    save()
                    if check['status'] != 'passed':
                        raise RuntimeError(f'{method} adapter checks failed')
            report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        for check in report['checks']:
            if check['status'] == 'running':
                check.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        save()
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()

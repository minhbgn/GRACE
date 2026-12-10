"""Lossless BF16-export checks and compact signed W8 storage with learned scales.

No calibration, activation quantization, persistent dense dequantization or CPU
fallback. CUDA execution is isolated in int8_gemm.py and requires a manual gate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def w8_source_identity():
    """Exact gate-critical sources, relative to GRACE; independent of Git dirt."""
    root = Path(__file__).resolve().parents[2]
    files = ('evaluation/protocols/fastv_runtime.py', 'evaluation/protocols/dynamic_fastv_runtime.py',
             'evaluation/tests/dynamic_fastv_checks.py', 'evaluation/protocols/qat_w8_runtime.py',
             'evaluation/protocols/int8_gemm.py', 'evaluation/protocols/token_reduction_runtime.py',
             'evaluation/protocols/w8_parity_diagnostics.py',
             'evaluation/protocols/w8_gate_contract.py',
             'evaluation/protocols/evaluation_progress.py',
             'evaluation/tests/check_fastv_w8.py')
    return {name: file_sha256(root / name) for name in files}


def w8_model_identity(path):
    path = Path(path)
    names = sorted({p.name for pattern in ('*.safetensors', 'pytorch_model*.bin', '*index.json',
        '*config.json', '*token*', '*processor*', '*vocab*', '*merges*', '*chat_template*',
        'qat_quantized_weights.bin', 'EXPORT_COMPLETE', 'launch_recipe.json', 'run_summary.json')
        for p in path.glob(pattern) if p.is_file()})
    return {name: file_sha256(path / name) for name in names}


def validate_w8_gate(report, model_path, attention, runtime, score_layer=None, *, allow_fp16=False, dynamic_fastv=False):
    import importlib.metadata
    import transformers
    if report.get('status') != 'passed' or report.get('kind') != 'bounded_w8_fastv_correctness_gate':
        raise ValueError('A passed W8/FastV correctness gate is required')
    if runtime not in ('reference', 'packed') or report.get('runtime') != 'packed':
        raise ValueError('Gate must cover reference and packed conversion')
    if report.get('attention') != attention or (score_layer is not None and report.get('score_layer') != score_layer):
        raise ValueError('W8 gate attention/layer differs; run a fresh diagnostic gate')
    from evaluation.protocols.w8_gate_contract import W8_GATE_CONTRACT, precision_policy
    if report.get('contract') != W8_GATE_CONTRACT:
        raise ValueError('W8 gate contract missing/obsolete; run the dtype-scoped v3 gate')
    if report.get('precision_policy') != precision_policy(allow_fp16):
        raise ValueError('W8 gate precision scope differs; --allow-fp16 requires a matching fresh gate')
    if any(report.get('checks', {}).get(name, {}).get('status') != 'passed'
           for name in ('arithmetic', 'adapter')):
        raise ValueError('W8 arithmetic and adapter checks must both pass')
    if dynamic_fastv:
        from evaluation.protocols.dynamic_fastv_runtime import GENERATION_MODE
        check = report.get('checks', {}).get('dynamic_fastv', {})
        if (check.get('status') != 'passed' or check.get('generation_mode') != GENERATION_MODE
                or check.get('score_layer') != score_layer):
            raise ValueError('Dynamic FastV requires a matching gate with --check-dynamic-fastv')
    if report.get('quality_status') != 'not_evaluated' or report.get('deployment_validated') is not False:
        raise ValueError('A bounded arithmetic gate cannot certify quality or deployment')
    if report.get('source_identity') != w8_source_identity():
        raise ValueError('W8 gate-critical source changed')
    if report.get('model_identity') != w8_model_identity(model_path):
        raise ValueError('W8 model/sidecar/processor differs from passed gate')
    env = report.get('environment', {})
    if any(env.get(name) != value for name, value in dict(torch=torch.__version__,
        transformers=transformers.__version__, triton=importlib.metadata.version('triton'),
        cuda=torch.version.cuda).items()):
        raise ValueError('W8 runtime environment differs from passed gate')
    from evaluation.protocols.w8_parity_diagnostics import precision_settings
    if report.get('precision_settings') != precision_settings():
        raise ValueError('W8 matmul precision settings differ from passed gate')
    return report


def recover_codes(weight, log_scale, group_size=128):
    """Require bitwise reconstruction in the export dtype, with no clamping.

    Original pre-rounding codes are not stored by the trainer. This verifies a
    recovered grid representation against the available rounded-weight evidence.
    Saved log_scale can be FP16/BF16 after a module dtype cast. Match the
    trainer's _quantize_weight exactly: exp(log_scale.float()), not a low-
    precision exp followed by conversion. Never modify the saved tensor.
    """
    if weight.ndim != 2 or weight.shape[1] % group_size or group_size != 128:
        raise ValueError('Expected a W8/group-128 matrix with input-axis groups')
    expected_groups = weight.numel() // group_size
    if log_scale.numel() != expected_groups:
        raise ValueError(f'Expected one learned log_scale per group: expected {expected_groups}, '
                         f'got {log_scale.numel()} with shape {tuple(log_scale.shape)}')
    if log_scale.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f'Unsupported saved log_scale dtype: {log_scale.dtype}; expected FP16/BF16/FP32')
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError('Unsupported export weight dtype')
    scale = log_scale.detach().float().reshape(weight.shape[0], -1).exp()
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()) or not bool(torch.isfinite(weight).all()):
        raise ValueError('Nonfinite weights/scales or nonpositive scales')
    grouped = weight.float().reshape(*scale.shape, group_size)
    codes = (grouped / scale[..., None]).round()
    if not bool(((codes >= -128) & (codes <= 127)).all()):
        raise ValueError('Recovered signed W8 codes out of range')
    restored = (codes * scale[..., None]).reshape_as(weight).to(weight.dtype)
    if not torch.equal(restored, weight):
        raise ValueError('W8 learned-scale reconstruction differs from stored export')
    return codes.reshape_as(weight).to(torch.int8), scale


def check_activation_precision(x, allow_fp16=False):
    """Reject FP16 before dispatch, including an enclosing FP16 autocast."""
    if not allow_fp16 and (x.dtype == torch.float16 or
            (torch.is_autocast_enabled(x.device.type) and
             torch.get_autocast_dtype(x.device.type) == torch.float16)):
        raise RuntimeError('W8 FP16 execution disabled; explicitly pass --allow-fp16')


def _guard_linear_precision(module, args, kwargs):
    check_activation_precision(args[0] if args else kwargs['input'], module._w8_allow_fp16)
    if module.weight.dtype == torch.float16 and not module._w8_allow_fp16:
        raise RuntimeError('W8 FP16 execution disabled; explicitly pass --allow-fp16')


class QATW8Linear(nn.Module):
    def __init__(self, codes, scales, bias, audit, group_size=128, *, allow_fp16=False):
        super().__init__()
        from evaluation.protocols.w8_gate_contract import precision_policy
        precision_policy(allow_fp16)
        self.allow_fp16 = allow_fp16
        self.out_features, self.in_features = codes.shape
        self.group_size, self.audit = group_size, audit
        # K-major for coalesced output-channel tiles. No zero-point is needed.
        self.register_buffer('qweight', codes.T.contiguous())
        self.register_buffer('scales', scales.T.contiguous())
        self.register_buffer('bias', bias.detach().clone() if bias is not None else None)

    def forward(self, x):
        check_activation_precision(x, self.allow_fp16)
        if x.shape[-1] != self.in_features:
            raise ValueError('Packed W8 input feature dimension mismatch')
        if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError('Packed W8 requires CUDA FP16/BF16 activations; no fallback')
        from evaluation.protocols.int8_gemm import int8_matmul
        output = int8_matmul(x.reshape(-1, self.in_features).contiguous(), self)
        self.audit['fused_calls'] += 1
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output.reshape(*x.shape[:-1], self.out_features)


def convert_w8(model, sidecar, *, sidecar_sha256, progress=None, allow_fp16=False):
    """Validate every module before replacing any; original disk export is read-only."""
    from evaluation.protocols.w8_gate_contract import precision_policy
    policy = precision_policy(allow_fp16)
    config = getattr(model.config, 'qat', {})
    lora = getattr(model.config, 'qat_lora', {})
    if config.get('bits') != 8 or config.get('group_size') != 128:
        raise ValueError('Expected QAT W8/group-128 metadata')
    if lora.get('enabled') and not lora.get('merged'):
        raise ValueError('Unmerged LoRA export')
    names = sorted(key[:-len('.log_scale')] for key in sidecar if key.endswith('.log_scale'))
    expected = {f'model.language_model.layers.{i}.{part}'
        for i in range(model.config.text_config.num_hidden_layers)
        for part in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                     'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
    if set(names) != expected or len(names) != config.get('num_replaced'):
        raise ValueError('QAT sidecar must cover exactly the decoder attention/MLP linears')
    audit = dict(runtime='packed signed W8A16 Triton; tile-local dequantization',
        deployment_validated=False, fused_calls=0, converted_modules=0,
        integer_storage='int8', scale_storage='FP32 learned exp(saved log_scale.float())',
        activation_dtype='FP16/BF16 opt-in' if allow_fp16 else 'BF16 only',
        precision_policy=policy, accumulation_dtype='FP32',
        sidecar_sha256=sidecar_sha256, exact_export_reconstruction=True, modules=[])
    replacements = []
    for index, name in enumerate(names):
        if progress and (index % 16 == 0 or index == len(names) - 1):
            progress.event('packing_w8', modules_done=index, modules_total=len(names))
        original = model.get_submodule(name)
        if not isinstance(original, nn.Linear):
            raise ValueError(f'Expected ordinary merged linear: {name}')
        weight = sidecar[name + '.weight']
        if weight.dtype == torch.float16 and not allow_fp16:
            raise ValueError(f'{name}: FP16 export disabled; explicitly pass --allow-fp16')
        if weight.shape != original.weight.shape or weight.dtype != original.weight.dtype or not torch.equal(weight, original.weight.detach().cpu()):
            raise ValueError(f'Sidecar/export weight mismatch: {name}')
        bias = sidecar.get(name + '.bias')
        if (bias is None) != (original.bias is None) or (bias is not None and not torch.equal(bias, original.bias.detach().cpu())):
            raise ValueError(f'Sidecar/export bias mismatch: {name}')
        log_scale = sidecar[name + '.log_scale']
        try:
            codes, scales = recover_codes(weight, log_scale)
        except ValueError as error:
            raise ValueError(f'{name}: {error}; weight_shape={tuple(weight.shape)}, '
                             f'log_scale_dtype={log_scale.dtype}, log_scale_shape={tuple(log_scale.shape)}') from error
        packed = QATW8Linear(codes, scales, bias, audit, allow_fp16=allow_fp16)
        replacements.append((name, packed))
        audit['modules'].append(dict(name=name, shape=list(weight.shape),
            source_log_scale_dtype=str(log_scale.dtype), source_log_scale_shape=list(log_scale.shape),
            weight_bytes=packed.qweight.numel(), scale_bytes=packed.scales.numel() * 4))
    for name, packed in replacements:
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent), child, packed)
    audit['converted_modules'] = len(replacements)
    return audit


def load_w8(path, attention='sdpa', *, packed=False, before_device=None, progress=None, allow_fp16=False):
    from evaluation.protocols.w8_gate_contract import precision_policy
    policy = precision_policy(allow_fp16)
    from transformers import Qwen3VLForConditionalGeneration
    path = Path(path)
    if not (path / 'EXPORT_COMPLETE').is_file():
        raise ValueError('Missing EXPORT_COMPLETE marker')
    summary = json.loads((path / 'run_summary.json').read_text())
    if summary.get('method') != 'qat' or summary.get('complete') is not True or summary.get('profile') is not False or summary.get('global_step') != 256:
        raise ValueError('Expected completed CE-only QAT control with 256 updates')
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(path), local_files_only=True,
        dtype=torch.bfloat16, attn_implementation=attention).eval()
    if not allow_fp16 and any(p.dtype == torch.float16 for p in model.parameters()):
        raise ValueError('Loader returned FP16 parameters despite BF16 policy')
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module._w8_allow_fp16 = allow_fp16
            module.register_forward_pre_hook(_guard_linear_precision, with_kwargs=True)
    qat = getattr(model.config, 'qat', {})
    lora = getattr(model.config, 'qat_lora', {})
    if qat.get('bits') != 8 or qat.get('group_size') != 128 or not lora.get('enabled') or not lora.get('merged'):
        raise ValueError('Expected the completed W8 QAT export')
    audit = dict(runtime='BF16-storage W8 numerical reference; floating-point linears',
                 deployment_validated=False, fused_calls=0, converted_modules=0, precision_policy=policy)
    if packed:
        sidecar_path = path / 'qat_quantized_weights.bin'
        if progress:
            progress.event('hashing_sidecar')
        sidecar_hash = file_sha256(sidecar_path)
        if progress:
            progress.event('loading_sidecar')
        sidecar = torch.load(sidecar_path, map_location='cpu', weights_only=True)
        audit = convert_w8(model, sidecar, sidecar_sha256=sidecar_hash, progress=progress, allow_fp16=allow_fp16)
        del sidecar
    if before_device is not None:
        if progress:
            progress.event('waiting_for_gpu_handoff')
        before_device()
    if progress:
        progress.event('moving_model_to_gpu')
    return model.to('cuda:0'), audit

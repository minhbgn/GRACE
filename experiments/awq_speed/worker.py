"""Private asset-machine implementation. No downloads or changes to frozen loaders."""
from contextlib import contextmanager
import gc
import hashlib
from importlib import metadata
import os
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType

import torch

from evaluation.paths import EvaluationExperiment
from evaluation.protocols import postquant_images as p, video_pipeline as video, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.token_reduction_runtime import load_model
from evaluation.protocols.video_trial_inputs import ordered
from experiments.packed_w8_speed import backend, diagnostics
from experiments.video_inference_optimization import adaptive as a
from experiments.video_inference_optimization.adaptive_worker import Trial, log
from . import study

sys.path.insert(0, str(p.ROOT/'qwen-vl-finetune'))
from qwenvl.quantize import awq_linear as awq


def verify_lfs_blob(weights, sha256):
    # The snapshot points to the repo's blobs/<LFS SHA-256>. That entry may
    # itself point to a shared Xet blob whose filename uses a different hash.
    if weights.is_symlink():
        expected = weights.readlink().name
        require(expected == sha256,
                f'HF LFS digest mismatch: snapshot target {expected}, file SHA-256 {sha256}')


def assets(backend_name):
    from huggingface_hub import snapshot_download
    exp = EvaluationExperiment(study.LOCAL)
    exp.paths['released_bf16'] = Path(os.environ.get('BASE_MODEL_DIR', exp.paths['released_bf16']))
    local = Path(os.environ.get('QAT_W4_MODEL_DIR', exp.paths['qat_w4'])).resolve()
    exp.paths['qat_w4'] = local
    ext = None
    if backend_name == 'fused':
        require(awq._AWQ_EXT_OK and callable(getattr(awq.awq_ext, 'gemm_forward_cuda', None)),
                'Fused study requires a compatible awq_ext. No dense or Triton substitution.')
        try:
            version = metadata.version('autoawq-kernels')
        except metadata.PackageNotFoundError:
            version = 'unversioned'
        ext = dict(version=version, sha256=p.audit.sha(Path(awq.awq_ext.__file__)))
    exp.validate_export('qat_w4')
    release = Path(snapshot_download(study.REPO, revision=study.REV, local_files_only=True))
    require(release.name == study.REV, 'Wrong AWQ snapshot')
    meta = p.read(release/'awq_quantized_modules.json')
    names = meta['modules']
    require((meta['bits'], meta['group_size']) == (4, 128) and len(set(names)) == len(names) == 196,
            'Expected released W4G128 decoder')
    from safetensors import safe_open
    with safe_open(release/'model.safetensors', framework='pt') as file:
        keys = set(file.keys())
    require(all(f'{name}.{k}' in keys for name in names for k in ('qweight', 'qzeros', 'scales'))
            and {k.removesuffix('.qweight') for k in keys if k.endswith('.qweight')} == set(names)
            and len(list(release.glob('*.safetensors'))) == 1, 'Incomplete AWQ tensors')
    def hashes(path, filenames):
        return {k: p.audit.sha(path/k) for k in filenames}
    receipt = dict(extension=ext, local=hashes(local, ['config.json', 'qat_quantized_weights.bin',
                   'model.safetensors', 'launch_recipe.json', 'run_summary.json']),
                   release=hashes(release, ['model.safetensors', 'awq_quantized_modules.json', 'config.json']))
    verify_lfs_blob(release/'model.safetensors', receipt['release']['model.safetensors'])
    return local, release, receipt


def fingerprint(model, modules, expected_names=None):
    """Check the complete ABI and hash all packed data, including optional bias."""
    names = dict(model.named_modules())
    selected = {n for n, m in names.items() if isinstance(m, awq.WQLinear_GEMM)}
    require(len(selected) == 196 and set(modules) == {names[n] for n in selected}
            and (expected_names is None or selected == set(expected_names)), 'Wrong decoder coverage')
    h = hashlib.sha256()
    for name in sorted(selected):
        m = names[name]
        k, n = backend.shape_of(m)
        q, z, s = m.qweight, m.qzeros, m.scales
        require(m.w_bit == 4 and m.group_size == 128 and q.dtype == z.dtype == torch.int32
                and s.dtype == torch.float16 and q.shape == (k, n//8) and z.shape == (k//128, n//8)
                and s.shape == (k//128, n) and all(x.is_cuda and x.is_contiguous() for x in (q, z, s))
                and q.any() and (z == -2004318072).all() and torch.isfinite(s).all() and (s > 0).all(),
                'Invalid W4G128 storage')
        for key, value in sorted(m.state_dict().items()):
            h.update(f'{name}.{key}.{value.dtype}.{value.shape}'.encode())
            h.update(value.cpu().contiguous().numpy())
    return h.hexdigest()


@contextmanager
def fused_only(audit):
    """Run the original forward. Reject its fallback and count successful extension launches."""
    ext, naive, ok = awq.awq_ext, awq.WQLinear_GEMM._naive, awq._AWQ_EXT_OK
    require(ok and ext is not None, 'awq_ext unavailable')

    class Checked:
        @staticmethod
        def gemm_forward_cuda(x, *args):
            require(x.is_cuda and 1 <= x.shape[0] <= 512, 'Unexpected AWQ batch')
            out = ext.gemm_forward_cuda(x, *args)
            audit['fused_calls'] += 1
            return out

    def reject(*args):
        raise RuntimeError('Author CUDA kernel unavailable or failed. Rejecting dequantization fallback.')

    try:
        awq.awq_ext = Checked
        awq.WQLinear_GEMM._naive = reject
        yield
        require(awq._AWQ_EXT_OK, 'Extension disabled during measurement')
    finally:
        awq.awq_ext, awq.WQLinear_GEMM._naive, awq._AWQ_EXT_OK = ext, naive, ok


def use_triton(modules, audit):
    # Same cast, kernel, bias and return convention as token_reduction_runtime.load_model.
    from evaluation.protocols.int4_gemm import int4_matmul

    def forward(self, x):
        shape = x.shape[:-1] + (self.out_features,)
        out = int4_matmul(x.half().reshape(-1, self.in_features).contiguous(), self)
        audit['fused_calls'] += 1
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(shape).to(x.dtype)

    for module in modules:
        module.forward = MethodType(forward, module)


def projections(modules, audit):
    rows = []
    gen = torch.Generator(device='cuda:0').manual_seed(42)
    for shape in backend.SHAPES:
        module = next(m for m in modules if backend.shape_of(m) == shape)
        w = awq.dequantize_gemm(module.qweight, module.qzeros, module.scales, 4, 128).float()
        for m in study.ROWS:
            x = torch.randn(m, shape[0], generator=gen, device='cuda:0', dtype=torch.bfloat16)
            ref = x.float() @ w
            if module.bias is not None:
                ref += module.bias.float()
            before = audit['fused_calls']
            y = module(x)
            err = ((y.float()-ref).norm()/ref.norm()).item()
            require(y.dtype == x.dtype and y.shape == ref.shape and err <= study.ERROR_LIMIT,
                    'Projection reference failed')
            ms = diagnostics.samples(lambda: module(x))
            require(audit['fused_calls']-before == 146, 'Wrong microbenchmark dispatch')
            rows.append(dict(shape=backend.key(shape), m=m, relative_l2=err, ms=ms))
    return rows


def check_attention(model):
    require(all(m.config._attn_implementation == 'sdpa' for m in
                (model.model.language_model, model.model.visual)), 'Expected SDPA for text and vision')
    require(model.model.language_model.embed_tokens.weight.dtype == model.lm_head.weight.dtype
            == next(model.model.visual.parameters()).dtype == torch.bfloat16, 'BF16 interface drift')


class Study(Trial):
    def load(self, arm, local, release, receipt):
        from transformers import GenerationConfig
        import deploy_awq_qwen
        self.worker = None
        gc.collect()
        torch.cuda.empty_cache()
        self.method = 'baseline'  # full-retention decoder for all three models
        path = self.frozen['model_paths']['released_bf16']
        if arm == 'bf16':
            self.worker = t.load(self.frozen, 'baseline')
            backend.projections(self.worker[0])
            check_attention(self.worker[0])
            return None, []
        names = None
        if arm == 'local_triton':
            model, audit = load_model(local, True, 'sdpa', packed_cache=self.root/'cache',
                                       sidecar_sha256=receipt['local']['qat_quantized_weights.bin'])
            require(audit['integer_codes_verified'], 'Local pack unverified')
        else:
            from safetensors import safe_open
            model, _ = deploy_awq_qwen.load_packed_awq_qwen(str(release), 'cuda:0', torch.bfloat16)
            # The upstream loader disables missing-weight initialization. All surviving
            # floating parameters must have a checkpoint entry (allow tied aliases).
            with safe_open(release/'model.safetensors', framework='pt') as file:
                keys = set(file.keys())
            loaded = {id(param) for n, param in model.named_parameters(remove_duplicate=False) if n in keys}
            require(all(id(param) in loaded and param.is_cuda for param in model.parameters()),
                    'Missing release weights or device offload')
            names = p.read(release/'awq_quantized_modules.json')['modules']
            audit = dict(fused_calls=0)
        check_attention(model)
        modules = backend.projections(model)
        packed = fingerprint(model, modules, names)
        if arm == 'release_triton':
            use_triton(modules, audit)
        proc = t.processor(path)
        model.generation_config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
            use_cache=True, eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.pad_token_id)
        self.worker = model.eval(), audit, proc, t.processor(path)
        return packed, modules

    def window(self, names, fixed):
        model, audit, proc, _ = self.worker
        _, gpu, ahead = a.split(self.pipeline.execution)
        rows = []

        def finite(module, inputs, output):
            require(torch.isfinite(output).all(), 'Nonfinite logits')

        def consume(i, name, mode, value, wait):
            before = audit['fused_calls']
            torch.cuda.reset_peak_memory_stats()
            ids, trace = video._generate(model, value[0].to('cuda:0'), 'baseline',
                self.policy['feature_reduction'], gpu, cap=fixed or 256, fixed=bool(fixed), limit=self.limit)
            count = audit['fused_calls'] - before
            case = a.controls()[name]
            require(mode == 'fresh' and count == study.calls(self.arm, name, ids.numel())
                    and trace['input_visual_tokens'] == case['original_input_visual_tokens']
                    and trace['input_text_tokens'] == case['input_text_tokens'], 'Dispatch or prompt drift')
            if not fixed:
                eos = proc.tokenizer.eos_token_id
                require((ids.numel() == 256 or ids[0, -1].item() == eos)
                        and eos not in ids[0, :-1].tolist(), 'Natural EOS drift')
            proc.tokenizer.decode(ids[0], skip_special_tokens=True)
            peak = torch.cuda.max_memory_allocated()
            require(0 < peak <= self.limit, 'GPU memory limit')
            rows.append(dict(case=name, tokens=ids.numel(), calls=count, trace=trace['trace_identity'],
                kv=trace['final_kv_bytes'], peak=peak, reserved=torch.cuda.max_memory_reserved(),
                vision=trace['vision_and_embedding_seconds'], prefill=trace['prefill_seconds'],
                decode=trace['decode_seconds'], model=trace['model_seconds'], wait=wait, cpu=value[2]['total']))

        torch.cuda.synchronize()
        start = perf_counter()
        with model.lm_head.register_forward_hook(finite):
            ordered(names, lambda i, name, stop: self.build(self.pipeline.name, name, stop), consume, ahead=ahead)
        torch.cuda.synchronize()
        return dict(seconds=perf_counter()-start, rows=rows)

    def execute(self, plan, paths, save):
        from contextlib import nullcontext
        self.pipeline = video.restore(plan['pipeline'])
        records = []
        for i, arms in enumerate(plan['rounds']):
            for arm in arms:
                self.arm = arm
                log(f'Order {i+1} loading {arm}')
                packed, modules = self.load(arm, *paths)
                audit = self.worker[1]
                with fused_only(audit) if arm == 'release_cuda' else nullcontext():
                    micro = projections(modules, audit) if modules else []
                    for names in study.BLOCKS:
                        self.inputs(self.pipeline.name, names)
                        self.window([names[0]], 2)
                    data = dict(packed=packed, micro=micro, inputs=dict(self.expected))
                    for mode in study.MODES:
                        data[mode] = [self.window(names, 32 if mode == 'fixed32' else None)
                                      for names in study.BLOCKS]
                if modules:
                    require(packed == fingerprint(self.worker[0], modules), 'Packed state changed')
                del modules
                study.summarize(data, arm, self.limit)
                records.append(save(f'{i+1}-{arm}', data))
        return study.replay(plan, records, self.limit, False)

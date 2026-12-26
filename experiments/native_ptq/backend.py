"""Per-instance RTN dispatch. Never reuse the learned W8 sidecar for PTQ."""
from collections import Counter
from contextlib import contextmanager
import hashlib

import torch
from torch import nn

from evaluation.protocols.postquant_images import require
from experiments.packed_w8_speed.backend import SHAPES, key, projections, shape_of
from . import arithmetic
from .study import CONFIGS

GROUPS = (('self_attn', ('q_proj', 'k_proj', 'v_proj')), ('self_attn', ('o_proj',)),
          ('mlp', ('gate_proj', 'up_proj')), ('mlp', ('down_proj',)))


class Inputs:
    """Single-consumption Q/K/V or gate/up group. Keep the source alive until the last read."""
    def __init__(self, count):
        self.count = count
        self.clear()

    def clear(self):
        self.index, self.source, self.value = 0, None, None

    def get(self, index, x, encode):
        try:
            require(index == self.index, 'Unexpected projection order')
            if index == 0:
                self.source = x
                self.version = x._version
                self.value = encode(x)
            require(x is self.source and x._version == self.version, 'Changed shared input')
            self.index += 1
            result = self.value
            if self.index == self.count:
                self.clear()
            return result
        except BaseException:
            self.clear()
            raise


def proof(compiled):
    ptx = compiled.asm['ptx']
    require(any('mma.sync' in line and '.s32.s8.s8.s32' in line for line in ptx.splitlines())
            and '.target sm_80' in ptx, 'Missing signed SM80 INT8 MMA')
    return hashlib.sha256(compiled.asm['cubin']).hexdigest()


class Linear(nn.Module):
    def __init__(self, packed, audit, inputs, index):
        super().__init__()
        q, s, bias = packed
        self.out_features, self.in_features = q.shape
        require(shape_of(self) in SHAPES and q.dtype == torch.int8 and q.is_contiguous()
                and s.shape == (len(q),) and s.dtype == torch.float32 and s.is_contiguous()
                and torch.isfinite(s).all() and (s > 0).all() and (q != -128).all()
                and (bias is None or (bias.dtype == torch.bfloat16 and bias.shape == s.shape
                                      and torch.isfinite(bias).all())), 'Invalid PTQ buffers')
        for name, value in zip(('qweight', 'scales', 'bias'), packed):
            self.register_buffer(name, value)
        self.inputs, self.index, self.audit = inputs, index, audit
        self.name = key(shape_of(self))
        self.config = None
        self.mode = 'shared'
        self.verified = {}

    def forward(self, x):
        require(x.is_cuda and x.device == self.qweight.device == self.scales.device
                and x.dtype == torch.bfloat16 and x.shape[-1] == self.in_features
                and not torch.is_autocast_enabled('cuda'), 'Invalid PTQ activation')
        m = x.numel() // self.in_features
        require(1 <= m <= 512, 'Unexpected row count')
        category = 'full' if m == 512 else 'decode' if m == 1 else 'tail'
        if self.mode == 'oracle':
            y = arithmetic.reference(x.reshape(m, -1), self.qweight, self.scales, self.bias)
        else:
            require(self.config in CONFIGS and self.mode in ('shared', 'independent'), 'Invalid dispatch')

            from .kernels import encode, project
            def convert(source):
                self.audit['encode_'+category] += 1
                return encode(source.reshape(m, -1).contiguous())

            a, r = self.inputs.get(self.index, x, convert) if self.mode == 'shared' else convert(x)
            y, compiled = project(a, r, self, self.config)
            if compiled not in self.verified:
                self.verified[compiled] = proof(compiled)
            self.audit[category] += 1
        return y.reshape(*x.shape[:-1], self.out_features)


def pack(model, norms=()):
    """Quantize once per attempt. Only private CPU buffers survive between fresh loads."""
    layers = projections(model)
    require(all(type(m) is nn.Linear and m.weight.dtype == torch.bfloat16 for m in layers)
            and not getattr(model.config, 'qat', None), 'Expected released BF16 SFT')
    buffers, digest = [], hashlib.sha256()
    for norm in norms:
        digest.update(norm.contiguous().view(torch.uint8).numpy())
    for layer in layers:
        q, s = arithmetic.codes(layer.weight.detach())
        bias = layer.bias.detach().cpu() if layer.bias is not None else None
        values = q.cpu(), s.cpu(), bias
        for value in values:
            if value is not None:
                digest.update(value.contiguous().view(torch.uint8).numpy())
        buffers.append(values)
    return buffers, digest.hexdigest()


def install(model, buffers):
    modules = projections(model)
    require(len(modules) == len(buffers) == 196, 'Invalid decoder inventory')
    audit = Counter()
    i = 0
    for layer in model.model.language_model.layers:
        for branch, names in GROUPS:
            parent = getattr(layer, branch)
            shared = Inputs(len(names))
            for index, name in enumerate(names):
                original = getattr(parent, name)
                require(original is modules[i] and type(original) is nn.Linear
                        and original.weight.shape == buffers[i][0].shape
                        and original.weight.dtype == torch.bfloat16, 'Projection drift')
                replacement = Linear(buffers[i], audit, shared, index)
                setattr(parent, name, replacement.to(original.weight.device).eval())
                i += 1
    return audit


@contextmanager
def dispatch(model, choices, mode='shared'):
    layers = projections(model)
    require(mode in ('oracle', 'shared', 'independent') and set(choices) == set(map(key, SHAPES))
            and all(v in CONFIGS for v in choices.values())
            and all(type(m) is Linear and m.config is None for m in layers), 'Invalid PTQ plan')
    try:
        for m in layers:
            m.mode, m.config = mode, choices[m.name]
        yield
        require(all(m.inputs.index == 0 for m in layers), 'Unconsumed activation')
    finally:
        for m in layers:
            m.inputs.clear()
            m.config, m.mode = None, 'shared'

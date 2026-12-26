"""EXP-025-B8. Numeric-only interface for a separately reviewed calibration sample.
No dataset access, scoring or command to collect data. Keep statistics private.
"""
from contextlib import ExitStack, contextmanager
from evaluation.protocols import postquant_images as p
from evaluation.protocols.postquant_images import require
from experiments.video_inference_optimization.adaptive_audit import identity, numeric

GROUPS = (('input_layernorm', 'self_attn', ('q_proj', 'k_proj', 'v_proj')),
          ('post_attention_layernorm', 'mlp', ('gate_proj', 'up_proj')))


def groups(model):
    layers = model.model.language_model.layers
    require(len(layers) == 28, 'Wrong text decoder')
    for layer in layers:
        for norm, branch, names in GROUPS:
            yield getattr(layer, norm), [getattr(getattr(layer, branch), n) for n in names]


@contextmanager
def collect(model):
    """Use with reviewed, unpadded, batch-one BF16 forwards on the released checkpoint."""
    import torch
    maxima = [None] * 56

    def capture(i):
        def hook(module, args, output):
            require(output.ndim == 3 and output.shape[0] == 1 and output.shape[-1] == 2048
                    and output.dtype == torch.bfloat16, 'Unrecognized RMSNorm output')
            peak = output.detach().abs().amax((0, 1)).float()
            maxima[i] = peak if maxima[i] is None else torch.maximum(maxima[i], peak)
        return hook

    with ExitStack() as stack:
        for i, (norm, _) in enumerate(groups(model)):
            stack.enter_context(norm.register_forward_hook(capture(i)))
        yield maxima
    require(all(v is not None and torch.isfinite(v).all() for v in maxima), 'Incomplete calibration')


def receipt(data):
    """Validate hashed media inventory and frozen split exclusion before dispatch."""
    if data is None:
        return None
    require(set(data) == {'bf16', 'preprocessing', 'images', 'videos', 'excluded', 'seed', 'maxima'}
            and data['seed'] == 42 and len(data['images']) == len(data['videos']) == 64
            and len(data['excluded']) > 0, 'Expected approved 64 image + 64 video inventory')
    ids = data['images'] + data['videos']
    require(len(set(ids)) == 128 and set(ids).isdisjoint(data['excluded'])
            and all(map(identity, ids + data['excluded'] + [data['bf16'], data['preprocessing']])),
            'Duplicate, overlapping or invalid media identities')
    maxima = data['maxima']
    require(len(maxima) == 56 and all(len(row) == 2048 and numeric(row) and 0 < max(row) < 3.4e38
                                     for row in maxima), 'Invalid activation statistics')
    return dict(alpha=.5, images=64, videos=64, seed=42, bf16=data['bf16'],
                preprocessing=data['preprocessing'], statistics=p.digest(data),
                excluded=p.digest(sorted(set(data['excluded']))))


def validate(info, bf16):
    if info is not None:
        require(set(info) == {'alpha','images','videos','seed','bf16','preprocessing','statistics','excluded'}
                and info['bf16'] == bf16 and info['alpha'] == .5 and info['images'] == info['videos'] == 64
                and info['seed'] == 42 and all(identity(info[k]) for k in ('preprocessing','statistics','excluded')),
                'Calibration identity drift')


def fold(model, data):
    """Modify a private SFT copy once. Verify the paired transform before BF16 rounding."""
    import torch
    from .arithmetic import smooth
    norms = []
    for (norm, linears), row in zip(groups(model), data['maxima'], strict=True):
        amax = torch.tensor(row, device=norm.weight.device, dtype=torch.float32)
        updated, weights, d = smooth(norm.weight, [m.weight for m in linears], amax)
        torch.testing.assert_close(updated*d, norm.weight.float(), rtol=1.e-6, atol=1.e-7)
        for m, w in zip(linears, weights, strict=True):
            torch.testing.assert_close(w/d, m.weight.float(), rtol=1.e-6, atol=1.e-7)
            m.weight.copy_(w)
        norm.weight.copy_(updated)
        require(torch.isfinite(norm.weight).all(), 'Nonfinite smoothed norm')
        norms.append(norm.weight.detach().cpu().clone())
    return norms

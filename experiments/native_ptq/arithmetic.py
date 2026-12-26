"""Numerical contract. No model loading, calibration data access or native dispatch."""
import torch
from evaluation.protocols.postquant_images import require


def codes(rows, bits=8):
    require(bits in (4, 8) and rows.ndim == 2 and rows.numel() and rows.is_floating_point()
            and torch.isfinite(rows).all(), 'Expected finite nonempty rows')
    x = rows.float()
    limit = (1 << (bits - 1)) - 1
    peak = x.abs().amax(dim=1)
    scale = torch.where(peak == 0, 1., (peak / torch.full_like(peak, limit)).clamp_min(1.e-30))
    # Compare the fractional part explicitly. Adding .5 can round a near tie up.
    z = x.abs() / scale[:, None]
    base = z.floor()
    q = (base + ((z - base) >= .5)).clamp_max(limit)
    return (q * x.sign()).to(torch.int8).contiguous(), scale


def pack4(q):
    """Signed, low nibble first along K. Pad odd K with zero only after quantizing."""
    require(q.ndim == 2 and q.dtype == torch.int8 and q.numel() and
            ((q >= -7) & (q <= 7)).all(), 'Invalid symmetric INT4 codes')
    if q.shape[1] % 2:
        q = torch.nn.functional.pad(q, (0, 1))
    return ((q[:, ::2] & 15) | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()


def unpack4(packed, k):
    require(packed.dtype == torch.uint8 and packed.ndim == 2 and k > 0 and
            packed.shape[1] == (k+1)//2, 'Invalid INT4 layout')
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1).to(torch.int8)
    require(not (nibbles == 8).any() and not nibbles[:, k:].any(), 'Reserved code or dirty padding')
    return ((nibbles[:, :k] ^ 8) - 8).contiguous()


def reference(x, weight, scales, bias=None, bits=8):
    """Logical weights [N,K]. FP64 represents every integer partial sum exactly on CUDA."""
    a, r = codes(x, bits)
    require(weight.dtype == torch.int8 and scales.dtype == torch.float32
            and scales.shape == (len(weight),) and (scales > 0).all()
            and torch.isfinite(scales).all(), 'Invalid weight scales')
    dtype = torch.float64 if x.is_cuda else torch.int64
    accum = a.to(dtype) @ weight.T.to(dtype)
    y = (accum.float() * scales) * r[:, None]
    if bias is not None:
        y = y + bias.float()
    require(torch.isfinite(y).all(), 'Nonfinite projection')
    return y.bfloat16()


def smooth(norm, consumers, amax):
    """EXP-025-B candidate. Return transformed parameters without mutating SFT.
    Fold only at a common RMSNorm, using all consuming projections together.
    """
    require(norm.ndim == 1 and len(consumers) in (2, 3) and amax.shape == norm.shape
            and torch.isfinite(amax).all() and (amax >= 0).all()
            and all(w.ndim == 2 and w.shape[1] == len(norm) for w in consumers),
            'Invalid SmoothQuant group')
    maximum = torch.stack([w.float().abs().amax(0) for w in consumers]).amax(0)
    d = (amax.float().sqrt() / maximum.clamp_min(1.e-5).sqrt()).clamp_min(1.e-5)
    require(torch.isfinite(d).all(), 'Invalid smoothing factor')
    return norm.float() / d, [w.float() * d for w in consumers], d

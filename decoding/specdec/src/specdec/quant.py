"""QuantSpec's hierarchical KV quantizer (Tiwari et al., 2025), differentiable by straight-through.

A group of G cached vectors is stored as an upper INT4 code (asymmetric, round to nearest) and a
lower INT4 code of the upper step's residual (symmetric, scale = upper scale / 16).  The drafter
reads the upper code alone; the verifier reads both.  Keys use one range per channel (over the
tokens of the group); values use one range per token (over the channels).
"""
import torch


def ste_round(x):
    return x + (x.round() - x).detach()


def hier_quant(x, dim, bits=(4, 4), ref=None, clip=None, widen=1.0, soft=False):
    """Return (upper-only reconstruction, upper+lower reconstruction) of x.

    dim: axis the range is taken over (-2: per channel over tokens, -1: per token over channels).
    ref: optional tensor to take the range from (defaults to x).
    clip: optional multiplier (float or tensor broadcastable to the range) that shrinks the
          upper code's range around its centre; values outside saturate in the upper code.
    widen: the lower code covers `widen` upper steps instead of one, so it can absorb the
          residual of saturated values (at a proportionally coarser resolution).
    soft: straight-through range.  The forward pass uses the true min and max.  The backward
          pass treats the range as proportional to the standard deviation, so every entry
          (not only the two extremes) tells the transform how it changes the rounding error.
    """
    source = x if ref is None else ref
    low = source.amin(dim, keepdim=True)
    high = source.amax(dim, keepdim=True)
    if soft:
        mean = source.mean(dim, keepdim=True)
        spread = source.std(dim, keepdim=True).clamp_min(1e-8)
        ratio = spread / spread.detach()
        low = mean + (low - mean).detach() * ratio
        high = mean + (high - mean).detach() * ratio
    if clip is not None:
        centre = (high + low) / 2
        half = (high - low) / 2 * clip
        low, high = centre - half, centre + half
    levels = 2 ** bits[0] - 1
    step = (high - low).clamp_min(1e-8) / levels
    upper = low + step * ste_round((x - low) / step).clamp(0, levels)
    if bits[1] == 0:
        return upper, upper
    fine = widen * step / 2 ** bits[1]
    bound = 2 ** (bits[1] - 1)
    lower = fine * ste_round((x - upper) / fine).clamp(-bound, bound - 1)
    return upper, upper + lower


def group_quant(x, group, count, dim, bits=(4, 4), skip_first=False, clip=None, widen=1.0, soft=False):
    """Quantize the first count*group positions of x [B, H, T, d] in groups of `group` tokens."""
    batch, heads, _, width = x.shape
    length = count * group
    head = x[:, :, :length].reshape(batch, heads, count, group, width)
    ref = None
    if skip_first:  # leave the first token out of the range statistics (it is kept in full precision)
        ref = head.clone()
        ref[:, :, 0, 0] = head[:, :, 0, 1]
    upper, full = hier_quant(head, dim, bits, ref=ref, clip=clip, widen=widen, soft=soft)
    return upper.reshape(batch, heads, length, width), full.reshape(batch, heads, length, width)


def mixed_quant(x, dim, upper, total=8, clip=None, ref=None):
    """Nested code with a different number of upper bits (0..total-1) per coordinate.

    upper, clip: tensors broadcastable to x.  The drafter reads `upper` bits of each coordinate
    (the group mean when it gets none); the verifier reads all `total` bits.  The lower code
    covers whatever the upper code leaves: one upper step, the clipped tail, or the whole range.
    """
    source = x if ref is None else ref
    low = source.amin(dim, keepdim=True)
    high = source.amax(dim, keepdim=True)
    mean = source.mean(dim, keepdim=True)
    centre, half = (high + low) / 2, (high - low) / 2
    c = 1.0 if clip is None else clip
    lo = centre - half * c
    levels = 2 ** upper - 1
    step = (2 * half * c).clamp_min(1e-8) / levels.clamp_min(1)
    coded = lo + step * torch.minimum(ste_round((x - lo) / step).clamp_min(0), levels)
    has = upper > 0
    up = torch.where(has, coded, mean.expand_as(x))
    width = torch.where(has, torch.maximum(step, 2 * (1 - c) * half),
                        2 * torch.maximum(high - mean, mean - low)).clamp_min(1e-8)
    lower_bits = total - upper
    fine = width / 2 ** lower_bits
    bound = 2 ** (lower_bits - 1)
    code = torch.maximum(torch.minimum(ste_round((x - up) / fine), bound - 1), -bound)
    return up, up + fine * code


def group_quant_mixed(x, group, count, upper, total=8, clip=None, skip_first=False):
    """Per-channel ranges over each group; upper and clip are [H, d] tensors (bits per channel)."""
    batch, heads, _, width = x.shape
    length = count * group
    head = x[:, :, :length].reshape(batch, heads, count, group, width)
    ref = None
    if skip_first:
        ref = head.clone()
        ref[:, :, 0, 0] = head[:, :, 0, 1]
    shape = (1, heads, 1, 1, width)
    up, full = mixed_quant(head, -2, upper.reshape(shape), total, None if clip is None else clip.reshape(shape), ref)
    return up.reshape(batch, heads, length, width), full.reshape(batch, heads, length, width)


@torch.no_grad()
def quantize_weight(weight, bits=4, group=128, grid=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)):
    """Round-to-nearest weight quantization: asymmetric, one range per output row and per group
    of `group` input columns, range shrunk by the factor in `grid` that minimises squared error."""
    rows, cols = weight.shape
    w = weight.reshape(rows, cols // group, group)
    low0, high0 = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    levels = 2 ** bits - 1
    best = best_err = None
    for factor in grid:
        low, high = low0 * factor, high0 * factor
        step = (high - low).clamp_min(1e-8) / levels
        q = ((w - low) / step).round().clamp(0, levels) * step + low
        err = (q - w).square().sum(-1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            better = err < best_err
            best, best_err = torch.where(better, q, best), torch.where(better, err, best_err)
    return best.reshape(rows, cols)

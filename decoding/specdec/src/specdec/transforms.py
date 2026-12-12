"""Attention-compatible transforms of the cached keys and values.

A cached vector c (one KV head) is stored as Encode(c E) and read back as Decode_b(.) D, with
D = E^{-1}.  Keys: the read-side matrix moves onto the query (q . (k_hat D) = (q D^T) . k_hat),
one d x d product per head per step.  Values: D folds into the output projection and E into the
value projection, so reads cost nothing extra.  E need not be orthogonal.

kind = "fixed"  E = E0                                  (E0 from `init`)
kind = "orth"   E = E0 expm(P - P^T)                    (learned rotation on top of E0)
kind = "gl"     E = E0 expm(P)                          (learned invertible map on top of E0)

init: identity | hadamard | random | pca | pca_h        orthogonal
      bal_i | bal_r | bal_f (+ "_h")                    balanced (non-orthogonal), see balance()

draft = "bias" | "diag" | "full": the drafter's 4-bit read gets its own decoder in the stored
space, u -> u (I + M) + b, before D.  The verifier's read is untouched.

init = "btc_i" | "btc_r" | "btc_f": balanced coordinates without the Hadamard mix, quantized with
one range per channel and a per-channel number of draft bits chosen by greedy reverse
water-filling on the balanced spectrum (see allocate()).  cfg: avg_bits, alloc ("head" or
"global"), mix (rotate within each group of equal-bit coordinates), max_bits, clips.
"""
import heapq
import math

import torch
from torch import nn

# Error variance per unit variance of a b-bit uniform quantizer on roughly Gaussian data with
# the range multipliers in CLIPS (index = bits).
DISTORTION = [1.0, 0.42, 0.17, 0.037, 0.010, 0.0024, 0.00057, 0.00014, 0.000035]
CLIPS = [1.0, 0.4, 0.85, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0]


def allocate(weights, budget, max_bits=6, table=DISTORTION):
    """Bits per coordinate minimising sum_j weights_j * table[bits_j] for a total of `budget` bits.

    Greedy on the marginal gain, which is optimal because the table is convex in the bits.
    """
    bits = [0] * len(weights)
    heap = [(-w * (table[0] - table[1]), j) for j, w in enumerate(weights)]
    heapq.heapify(heap)
    for _ in range(min(budget, max_bits * len(weights))):
        _, j = heapq.heappop(heap)
        bits[j] += 1
        if bits[j] < max_bits:
            heapq.heappush(heap, (-weights[j] * (table[bits[j]] - table[bits[j] + 1]), j))
    return bits


def hadamard(width):
    h = torch.ones(1, 1)
    while h.shape[0] < width:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(width)


def balance(sigma, gram, rho=0.0, eps=1e-4, alpha=1.0, spectrum=False):
    """Contragredient (balancing) transform A with A^T sigma A = A^{-1} gram A^{-T} = diagonal.

    sigma: second moment of the cached vectors.  gram: second moment of what reads them (how
    strongly an error in each direction is felt).  With uniform quantization noise whose size
    follows the range of each stored coordinate, the weighted error sum_c (A^{-1} gram A^{-T})_cc
    (A^T sigma A)_cc is minimised over all invertible A by this A followed by a Hadamard mix, with
    value (nuclear norm of gram^{1/2} sigma^{1/2})^2 / d.  gram = I gives sigma^{-1/4}.
    rho shrinks gram towards the identity; eps is a relative ridge on both; alpha replaces gram
    by its matrix power (0 = identity, 1 = gram).
    """
    width = sigma.shape[-1]
    eye = torch.eye(width, dtype=torch.float64)
    sigma = sigma.double()
    gram = gram.double()
    sigma = sigma / sigma.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + eps * eye
    gram = gram / gram.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    if alpha != 1.0:
        values, vectors = torch.linalg.eigh(gram)
        values = values.clamp_min(1e-10).pow(alpha)
        gram = (vectors * values[..., None, :]) @ vectors.transpose(-1, -2)
        gram = gram / gram.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    gram = (1 - rho) * gram + rho * eye + eps * eye
    ls = torch.linalg.cholesky(sigma)
    lg = torch.linalg.cholesky(gram)
    _, s, vh = torch.linalg.svd(lg.transpose(-1, -2) @ ls)
    v = vh.transpose(-1, -2)
    forward = torch.linalg.solve_triangular(ls.transpose(-1, -2), v * s.sqrt()[..., None, :], upper=True)
    inverse = (s.rsqrt()[..., :, None] * vh) @ ls.transpose(-1, -2)
    if spectrum:
        return forward, inverse, s
    return forward, inverse


def initial(kind, name, layers, heads, width, stats, generator, cfg):
    """Return (E0, D0 = E0^{-1}), each [layers, heads, width, width]."""
    eye = torch.eye(width).expand(layers, heads, width, width).clone()
    if kind == "identity":
        return eye, eye
    if kind == "random":
        q, r = torch.linalg.qr(torch.randn(layers, heads, width, width, generator=generator))
        q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
        return q, q.transpose(-1, -2)
    signs = (torch.randint(0, 2, (layers, heads, width, 1), generator=generator) * 2 - 1).float()
    if kind == "hadamard":
        base = signs * hadamard(width)
        return base, base.transpose(-1, -2)
    if kind in ("pca", "pca_h"):
        _, vectors = torch.linalg.eigh(stats[name].double())
        vectors = vectors.flip(-1).float()
        if kind == "pca_h":
            vectors = vectors @ hadamard(width)
        return vectors, vectors.transpose(-1, -2)
    if kind.startswith("btc_"):  # placeholder; build_plans() installs the transform and the bit plan
        return eye, eye
    if kind.startswith("bal_"):
        reader = kind.split("_")[1]
        if reader == "i":
            gram = eye.double()
        elif reader == "r":
            gram = stats["Q" if name == "K" else "O"]
        elif reader == "f":
            gram = stats["F" + name]
        else:
            raise ValueError(kind)
        forward, inverse = balance(stats[name], gram, cfg.get("rho", 0.0), cfg.get("eps", 1e-4),
                                   cfg.get("alpha", 1.0))
        if kind.endswith("_h"):
            mix = hadamard(width).double()
            forward, inverse = forward @ mix, mix.transpose(-1, -2) @ inverse
        return forward.float(), inverse.float()
    raise ValueError(kind)


class Transforms(nn.Module):
    def __init__(self, layers, heads, width, cfg, stats=None, seed=0):
        super().__init__()
        self.kind = cfg.get("kind", "orth")
        self.which = cfg.get("which", "KV")
        self.draft = cfg.get("draft")
        self.draft_which = cfg.get("draft_which", "KV")
        self.learn_clip = cfg.get("clip")
        share = 1 if cfg.get("share") == "layer" else heads
        generator = torch.Generator().manual_seed(seed)
        inits = cfg.get("init", "identity")
        if isinstance(inits, str):
            inits = {"K": inits, "V": inits}
        self.names = [n for n in ("K", "V") if n in self.which]
        self.P = nn.ParameterDict()
        for name in self.names:
            enc, dec = initial(inits[name], name, layers, heads, width, stats, generator, cfg)
            self.register_buffer(f"E0_{name}", enc)
            self.register_buffer(f"D0_{name}", dec)
            if self.kind != "fixed":
                self.P[name] = nn.Parameter(torch.zeros(layers, share, width, width))
        self.M = nn.ParameterDict()
        self.b = nn.ParameterDict()
        if self.draft:
            for name in ("K", "V"):
                if name not in self.draft_which:
                    continue
                self.b[name] = nn.Parameter(torch.zeros(layers, heads, 1, width))
                if self.draft == "diag":
                    self.M[name] = nn.Parameter(torch.zeros(layers, heads, 1, width))
                elif self.draft == "full":
                    self.M[name] = nn.Parameter(torch.zeros(layers, heads, width, width))
        self.C = nn.ParameterDict()
        if self.learn_clip:  # learned range multiplier per layer and head, exp(C), started at cfg["clip"]
            start = math.log(float(self.learn_clip))
            self.C["K"] = nn.Parameter(torch.full((layers, heads, 1, 1, 1), start))
            self.C["V"] = nn.Parameter(torch.full((layers, heads, 1, 1, 1), start))
        # Reader weighting for layer-local fits: error e is scored as e G e^T, G = W W^T.
        self.weighted = cfg.get("weight")
        if self.weighted:
            for name in ("K", "V"):
                gram = {"i": None, "r": "Q" if name == "K" else "O", "f": "F" + name}[self.weighted]
                if gram is None:
                    factor = torch.eye(width).expand(layers, heads, width, width).clone()
                else:
                    g = stats[gram].double()
                    g = g / g.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
                    g = g + cfg.get("eps", 1e-4) * torch.eye(width, dtype=torch.float64)
                    factor = torch.linalg.cholesky(g).float()
                self.register_buffer(f"W_{name}", factor)
        self.build_plans(inits, layers, heads, width, stats, cfg, generator)
        self.mats = {}
        self.refresh()

    def build_plans(self, inits, layers, heads, width, stats, cfg, generator):
        """Balanced transform coding: balanced coordinates plus a per-channel bit allocation."""
        self.planned = [n for n in self.names if inits[n].startswith("btc_")]
        if not self.planned:
            return
        clips = torch.tensor(cfg.get("clips", CLIPS), dtype=torch.float32)
        max_bits, avg = cfg.get("max_bits", 6), cfg["avg_bits"]
        found = {}
        for name in self.planned:
            reader = inits[name].split("_")[1]
            sigma = stats["K" if name == "K" else "VC"].double()
            if reader == "i":
                gram = torch.eye(width, dtype=torch.float64).expand(layers, heads, width, width)
            else:
                gram = stats[("Q" if name == "K" else "O") if reader == "r" else "F" + name].double()
            forward, inverse, s = balance(sigma, gram, cfg.get("rho", 0.0), cfg.get("eps", 1e-4),
                                          cfg.get("alpha", 1.0), spectrum=True)
            scale = (sigma.diagonal(dim1=-2, dim2=-1).mean(-1) * gram.diagonal(dim1=-2, dim2=-1).mean(-1)).sqrt()
            found[name] = (forward, inverse, s, s * scale[..., None])
        if cfg.get("alloc", "head") == "global":  # one budget over every layer, head and planned cache
            flat = torch.cat([found[n][3].reshape(-1) for n in self.planned])
            bits = torch.tensor(allocate((flat ** 2).tolist(), round(avg * flat.numel()), max_bits))
            pieces = bits.split([found[n][3].numel() for n in self.planned])
            plans = {n: piece.reshape(layers, heads, width) for n, piece in zip(self.planned, pieces)}
        else:  # the same budget for every head
            plans = {}
            for name in self.planned:
                rows = found[name][2].reshape(-1, width)
                plans[name] = torch.tensor([allocate((row ** 2).tolist(), round(avg * width), max_bits)
                                            for row in rows]).reshape(layers, heads, width)
        for name in self.planned:
            forward, inverse = found[name][0], found[name][1]
            plan = plans[name]
            if cfg.get("mix", True):  # rotate within each run of coordinates that share a bit-width
                mixer = torch.zeros(layers, heads, width, width, dtype=torch.float64)
                for layer in range(layers):
                    for head in range(heads):
                        row, start = plan[layer, head], 0
                        while start < width:
                            stop = start
                            while stop < width and row[stop] == row[start]:
                                stop += 1
                            q, r = torch.linalg.qr(torch.randn(stop - start, stop - start, generator=generator,
                                                               dtype=torch.float64))
                            mixer[layer, head, start:stop, start:stop] = q * torch.sign(torch.diagonal(r))
                            start = stop
                forward, inverse = forward @ mixer, mixer.transpose(-1, -2) @ inverse
            self.register_buffer(f"E0_{name}", forward.float())
            self.register_buffer(f"D0_{name}", inverse.float())
            self.register_buffer(f"bits_{name}", plan.float())
            self.register_buffer(f"clip_{name}", clips[plan])

    def plan(self, layer, name):
        if name not in getattr(self, "planned", ()):
            return None
        return getattr(self, f"bits_{name}")[layer], getattr(self, f"clip_{name}")[layer]

    def draft_bits(self, default):
        """Average number of bits per stored scalar that the drafter reads, keys and values."""
        per = [float(getattr(self, f"bits_{n}").mean()) if n in getattr(self, "planned", ()) else float(default)
               for n in ("K", "V")]
        return {"K": per[0], "V": per[1], "mean": sum(per) / 2}

    def weight(self, layer, name):
        return getattr(self, f"W_{name}")[layer]

    def refresh(self, leaf=False):
        """Recompute E and D for every layer (call once per optimisation step).

        leaf=True hands out detached copies that collect gradients layer by layer; call push()
        afterwards to send those gradients through the parametrisation.
        """
        self.mats = {}
        self._leaf = leaf
        for name in self.names:
            enc, dec = getattr(self, f"E0_{name}"), getattr(self, f"D0_{name}")
            if self.kind == "orth":
                turn = torch.linalg.matrix_exp(self.P[name] - self.P[name].transpose(-1, -2))
                enc, dec = enc @ turn, turn.transpose(-1, -2) @ dec
            elif self.kind == "gl":
                enc = enc @ torch.linalg.matrix_exp(self.P[name])
                dec = torch.linalg.matrix_exp(-self.P[name]) @ dec
            elif self.kind != "fixed":
                raise ValueError(self.kind)
            self.mats[name] = (enc, dec)
        if leaf and self.kind != "fixed":
            self._full = self.mats
            self.mats = {name: tuple(m.detach().requires_grad_() for m in pair)
                         for name, pair in self._full.items()}

    def push(self):
        if not getattr(self, "_leaf", False) or self.kind == "fixed":
            return
        outputs, grads = [], []
        for name, pair in self._full.items():
            for full, leaf in zip(pair, self.mats[name]):
                if leaf.grad is not None:
                    outputs.append(full)
                    grads.append(leaf.grad)
        if outputs:
            torch.autograd.backward(outputs, grads)

    def encode(self, layer, name, x):
        if name not in self.mats:
            return x
        return x @ self.mats[name][0][layer]

    def decode(self, layer, name, upper, full, stored):
        """Errors of the 4-bit and 8-bit reads, mapped back to the model's own coordinates."""
        if name in self.b:
            if name in self.M:
                m = self.M[name][layer]
                upper = upper + (upper * m if self.draft == "diag" else upper @ m)
            upper = upper + self.b[name][layer]
        low, high = upper - stored, full - stored
        if name in self.mats:
            dec = self.mats[name][1][layer]
            low, high = low @ dec, high @ dec
        return low, high

    def clip(self, layer, name):
        if name not in self.C:
            return None
        return torch.exp(self.C[name][layer]).clamp(max=1.0)

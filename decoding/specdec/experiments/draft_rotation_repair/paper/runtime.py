"""W4KV4 / W16KV8 reference execution with one packed hierarchical prefix cache.

FP16 model execution and recent KV; FP32 quantizer statistics, softmax, and local
rotation accumulation. This is a correctness/reference runtime, not a fused kernel.
"""
import copy
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from specdec.quant import quantize_weight
from specdec.sim import Sim


PROJECTIONS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pack_nibbles(codes):
    flat = codes.to(torch.uint8).reshape(-1)
    if flat.numel() % 2:
        flat = F.pad(flat, (0, 1))
    return (flat[::2] | (flat[1::2] << 4)).contiguous()


def unpack_nibbles(packed, shape):
    count = 1
    for size in shape:
        count *= size
    result = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1)
    return result[:count].reshape(shape)


@dataclass
class PackedTensor:
    upper: torch.Tensor
    lower: torch.Tensor
    zero: torch.Tensor
    scale: torch.Tensor
    shape: tuple

    @classmethod
    def encode(cls, x, axis):
        if x.dtype != torch.float16:
            raise TypeError("Committed KV must be FP16")
        source = x.float()
        lo, hi = source.amin(axis, keepdim=True), source.amax(axis, keepdim=True)
        scale = (hi - lo).clamp_min(1e-8) / 15
        upper = ((source - lo) / scale).round().clamp(0, 15)
        coarse = lo + scale * upper
        lower = ((source - coarse) / (scale / 16)).round().clamp(-8, 7)
        return cls(pack_nibbles(upper), pack_nibbles(lower + 8), lo, scale, tuple(x.shape))

    def decode(self, draft):
        value = self.zero + self.scale * unpack_nibbles(self.upper, self.shape).float()
        if not draft:
            residual = unpack_nibbles(self.lower, self.shape).float() - 8
            value = value + (self.scale / 16) * residual
        return value.half()


class SharedCache:
    """Only verifier-committed KV enters the shared prefix; proposals stay provisional."""

    def __init__(self, layers, group=128):
        self.group = group
        self.capacity = 2 * group
        self.packed = [[] for _ in range(layers)]
        self.recent = [None for _ in range(layers)]
        self.length = 0
        self.flushes = 0

    @property
    def recent_length(self):
        return 0 if self.recent[0] is None else self.recent[0][0].shape[-2]

    def commit(self, states, count=None):
        if len(states) != len(self.recent):
            raise ValueError("One KV pair is required for each layer")
        available = states[0][0].shape[-2]
        count = available if count is None else count
        if not 0 <= count <= available:
            raise ValueError("Commit length exceeds verified inputs")
        if not count:
            return
        for i, (k, v) in enumerate(states):
            if k.dtype != torch.float16 or v.dtype != torch.float16:
                raise TypeError("Recent cache must stay FP16")
            if k.shape != v.shape or k.shape[-2] != available:
                raise ValueError("Inconsistent KV states")
            pair = (k[..., :count, :].contiguous(), v[..., :count, :].contiguous())
            previous = self.recent[i]
            self.recent[i] = pair if previous is None else tuple(
                torch.cat((old, new), dim=-2) for old, new in zip(previous, pair)
            )
        self.length += count
        while self.recent_length >= self.capacity:
            for i, (k, v) in enumerate(self.recent):
                self.packed[i].append((PackedTensor.encode(k[..., :self.group, :], -2),
                                       PackedTensor.encode(v[..., :self.group, :], -1)))
                self.recent[i] = (k[..., self.group:, :].contiguous(),
                                  v[..., self.group:, :].contiguous())
            self.flushes += 1

    def read(self, layer, draft):
        parts = self.packed[layer]
        recent = self.recent[layer]
        if recent is None:
            return None
        if not parts:
            return recent
        return tuple(torch.cat([pair[j].decode(draft) for pair in parts] + [recent[j]], dim=-2)
                     for j in (0, 1))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def acceptance_decision(p, q, proposed, uniform):
    """Return accepted draft count and the distribution for correction/bonus."""
    for i, token in enumerate(proposed):
        ratio = (p[i, token] / q[i][token]).clamp(max=1)
        if uniform[i] >= ratio:
            residual = (p[i] - q[i]).clamp_min(0)
            mass = residual.sum()
            if mass <= 0:
                raise RuntimeError("A rejected proposal must have positive correction mass")
            return i, residual / mass
    return len(proposed), p[len(proposed)]


class PaperRuntime(Sim):
    """FP16 target, frozen W4 draft, and optional five-type output corrections."""

    def __init__(self, model):
        model = model.eval().requires_grad_(False)
        if any(p.dtype != torch.float16 for p in model.parameters() if p.is_floating_point()):
            raise TypeError("Load the target model in FP16; do not quantize its weights")
        super().__init__(model, group=128, bits=(4, 4), sink_fp=False)
        self.device = next(model.parameters()).device
        self.draft_layers = copy.deepcopy(self.layers)
        for module in self.draft_layers.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(quantize_weight(module.weight.float(), bits=4, group=128).half())
        self.calibration_offset = 0
        self.rotations = {}
        self.use_rotations = True
        self.handles = []
        for i, layer in enumerate(self.draft_layers):
            for name in PROJECTIONS:
                parent = layer.mlp if hasattr(layer.mlp, name) else layer.self_attn
                self.handles.append(getattr(parent, name).register_forward_hook(self._hook(i, name)))

    def _hook(self, layer, name):
        def apply(module, args, output):
            if self.use_rotations and name in self.rotations:
                b, right = self.rotations[name]
                x = output.float()
                return (x + (x @ b[layer]) @ right[layer]).to(output.dtype)
            return output
        return apply

    def install(self, state):
        if set(state) != {"projections"} or set(state["projections"]) != set(PROJECTIONS):
            raise ValueError("Only the five documented projection types are allowed")
        from repair import positive_qr
        rotations = {}
        for name, (b, o) in state["projections"].items():
            b = positive_qr(b.to(self.device).float())
            o = positive_qr(o.to(self.device).float())
            identity = torch.eye(o.shape[-1], device=self.device)
            rotations[name] = (b, ((o - identity) @ b.mT).contiguous())
        self.rotations = rotations

    @torch.no_grad()
    def block(self, ids, cache, draft=False, suffix=None, teacher_current=None):
        """Process provisional inputs; cache mutation occurs only through commit()."""
        h = self.core.embed_tokens(ids)
        suffix_length = 0 if suffix is None or suffix[0] is None else suffix[0][0].shape[-2]
        start = cache.length + suffix_length
        positions = torch.arange(start, start + ids.shape[1], device=self.device)[None]
        cos, sin = self.core.rotary_emb(h, positions)
        states = []
        self.calibration_offset = start
        for i, layer in enumerate(self.draft_layers if draft else self.layers):
            q, own_k, own_v = self.qkv(layer, h, cos, sin)
            if own_k.dtype != torch.float16 or own_v.dtype != torch.float16:
                raise TypeError("Model execution changed KV dtype")
            states.append((own_k, own_v))
            k, v = (own_k, own_v) if teacher_current is None else teacher_current[i]
            prefix = cache.read(i, draft)
            if suffix is not None and suffix[i] is not None:
                k = torch.cat((suffix[i][0], k), dim=-2)
                v = torch.cat((suffix[i][1], v), dim=-2)
            if prefix is not None:
                k = torch.cat((prefix[0], k), dim=-2)
                v = torch.cat((prefix[1], v), dim=-2)
            k, v = self.expand(k), self.expand(v)
            past = k.shape[-2] - ids.shape[1]
            allowed = torch.arange(k.shape[-2], device=self.device)[None, :] <= (
                past + torch.arange(ids.shape[1], device=self.device)[:, None]
            )
            if teacher_current is None:
                mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                                       scale=layer.self_attn.scaling)
            else:
                # First-proposal diagnostics: previous tokens use the teacher KV,
                # but each current position uses the draft's own key and value.
                logits = q.float() @ k.float().mT
                diagonal = torch.arange(ids.shape[1], device=self.device)
                logits[..., diagonal, past + diagonal] += (
                    q.float() * (self.expand(own_k).float() - k[..., past:, :].float())
                ).sum(-1)
                weights = (logits * layer.self_attn.scaling).masked_fill(~allowed, -torch.inf).softmax(-1)
                mixed = weights @ v.float()
                mixed += weights[..., diagonal, past + diagonal, None] * (
                    self.expand(own_v).float() - v[..., past:, :].float()
                )
                mixed = mixed.half()
            h = self.finish(layer, h, mixed)
        return h, states

    @torch.no_grad()
    def forward(self, ids, draft=True):
        """Groupwise teacher-forced diagnostic/calibration with quantized past KV."""
        cache = SharedCache(len(self.layers), self.group)
        targets, drafts = [], []
        try:
            for chunk in ids.split(self.group, dim=1):
                p, states = self.block(chunk, cache)
                targets.append(p)
                if draft:
                    q, _ = self.block(chunk, cache, draft=True, teacher_current=states)
                    drafts.append(q)
                cache.commit(states)
        finally:
            self.calibration_offset = 0
        return {"p": torch.cat(targets, dim=1),
                "q": torch.cat(drafts, dim=1) if draft else torch.cat(targets, dim=1)}

    @torch.no_grad()
    def prefill(self, ids):
        """FP16 prefill followed by hierarchical packing, as in the paper."""
        cache = SharedCache(len(self.layers), self.group)
        if ids.shape[1]:
            _, states = self.block(ids, cache)
            cache.commit(states)
        self.calibration_offset = 0
        return cache

    def probabilities(self, hidden):
        return self.model.lm_head(self.core.norm(hidden)).float().softmax(-1)

    @torch.no_grad()
    def step(self, cache, pending, depth, generator):
        # Reserve space for the pending token and the bonus distribution's input.
        depth = min(depth, cache.capacity - cache.recent_length - 1)
        draft_suffix = [None] * len(self.layers)
        proposed, distributions = [], []
        token = pending
        for _ in range(depth):
            h, states = self.block(token, cache, draft=True, suffix=draft_suffix)
            q = self.probabilities(h)[0, -1]
            token = torch.multinomial(q, 1, generator=generator).reshape(1, 1)
            proposed.append(int(token.item()))
            distributions.append(q)
            draft_suffix = [new if old is None else tuple(torch.cat((a, b), dim=-2)
                            for a, b in zip(old, new)) for old, new in zip(draft_suffix, states)]
        verify_ids = torch.cat((pending, torch.tensor([proposed], device=self.device, dtype=torch.long)), dim=1)
        h, verified = self.block(verify_ids, cache)
        p = self.probabilities(h)[0]
        uniform = torch.rand(depth, device=self.device, generator=generator)
        accepted, correction = acceptance_decision(p, distributions, proposed, uniform)
        extra = int(torch.multinomial(correction, 1, generator=generator).item())
        # Only verifier KV for pending + accepted proposals survives rejection.
        cache.commit(verified, accepted + 1)
        return proposed[:accepted] + [extra], accepted, depth

    @torch.no_grad()
    def generate(self, ids, max_new_tokens, depth, seed=0, return_cache=False):
        if ids.shape[0] != 1 or ids.shape[1] < 1 or max_new_tokens < 1 or depth < 0:
            raise ValueError("Generation requires one nonempty prompt, positive length, and depth >= 0")
        cache = self.prefill(ids[:, :-1])
        pending = ids[:, -1:]
        generator = torch.Generator(device=self.device).manual_seed(seed)
        generated, accepted, proposed, rounds = [], 0, 0, 0
        round_log = []  # [accepted prefix length L, draft length used] per verification round
        synchronize(self.device)
        started = time.perf_counter()
        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            new, n_accept, n_propose = self.step(cache, pending, min(depth, remaining - 1), generator)
            generated.extend(new)
            pending = torch.tensor([[new[-1]]], device=self.device)
            accepted += n_accept
            proposed += n_propose
            rounds += 1
            round_log.append([n_accept, n_propose])
        synchronize(self.device)
        seconds = time.perf_counter() - started
        result = {"tokens": generated, "accepted": accepted, "proposed": proposed,
                  "rounds": rounds, "decode_seconds": seconds,
                  "tokens_per_second": len(generated) / seconds,
                  "cache_flushes": cache.flushes, "cache_length": cache.length,
                  "recent_length": cache.recent_length, "nominal_depth": depth,
                  "round_log": round_log}
        if return_cache:
            result["cache"] = cache
        return result

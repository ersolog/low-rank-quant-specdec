"""Differentiable five-projection repair under the unchanged QuantSpec cache policy."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "src")]

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from paper.runtime import PaperRuntime, PROJECTIONS, SharedCache
from repair import positive_qr, skew_exp


class Correction(nn.Module):
    """Original learnable-basis/skew-exponential parameterization, one projection."""

    def __init__(self, basis, rotation):
        super().__init__()
        self.basis = nn.Parameter(positive_qr(basis.float()))
        self.register_buffer("initial", positive_qr(rotation.float()))
        self.delta = nn.Parameter(torch.zeros_like(self.initial))

    def factors(self):
        return positive_qr(self.basis), self.initial @ skew_exp(self.delta)

    def forward(self, output):
        b, o = self.factors()
        right = (o - torch.eye(o.shape[-1], device=o.device)) @ b.T
        x = output.float()
        return (x + (x @ b) @ right).to(output.dtype)


class TrainableCorrections(nn.Module):
    def __init__(self, state, device):
        super().__init__()
        if set(state) != {"projections"} or set(state["projections"]) != set(PROJECTIONS):
            raise ValueError("Expected exactly the five projection corrections")
        self.projections = nn.ModuleDict({name: nn.ModuleList([
            Correction(b.to(device), o.to(device)) for b, o in zip(bases, rotations, strict=True)
        ]) for name, (bases, rotations) in state["projections"].items()})

    @torch.no_grad()
    def export(self):
        result = {}
        for name, layers in self.projections.items():
            pairs = [layer.factors() for layer in layers]
            result[name] = tuple(torch.stack(tensors).half().cpu() for tensors in zip(*pairs))
        return {"projections": result}


class DistillRuntime(PaperRuntime):
    def __init__(self, model):
        self.trainable = None
        super().__init__(model)

    def _hook(self, layer, name):
        frozen_hook = super()._hook(layer, name)

        def apply(module, args, output):
            if self.use_rotations and self.trainable is not None:
                return self.trainable.projections[name][layer](output)
            return frozen_hook(module, args, output)
        return apply

    def training_block(self, ids, cache, teacher_current, checkpoint_layers=True):
        """Same teacher-current diagnostic as PaperRuntime, with gradients enabled."""
        if self.trainable is None or not self.use_rotations:
            raise RuntimeError("Attach trainable corrections before KL fitting")
        h = self.core.embed_tokens(ids)
        positions = torch.arange(cache.length, cache.length + ids.shape[1], device=self.device)[None]
        cos, sin = self.core.rotary_emb(h, positions)
        for i, layer in enumerate(self.draft_layers):
            def compute(hidden, index=i, block_layer=layer):
                q, own_k, own_v = self.qkv(block_layer, hidden, cos, sin)
                k, v = teacher_current[index]
                prefix = cache.read(index, True)
                if prefix is not None:
                    k = torch.cat((prefix[0], k), dim=-2)
                    v = torch.cat((prefix[1], v), dim=-2)
                k, v = self.expand(k), self.expand(v)
                past = k.shape[-2] - ids.shape[1]
                allowed = torch.arange(k.shape[-2], device=self.device)[None, :] <= (
                    past + torch.arange(ids.shape[1], device=self.device)[:, None])
                diagonal = torch.arange(ids.shape[1], device=self.device)
                logits = q.float() @ k.float().mT
                delta = (q.float() * (self.expand(own_k).float() - k[..., past:, :].float())).sum(-1)
                logits = logits + F.pad(torch.diag_embed(delta), (past, 0))
                weights = (logits * block_layer.self_attn.scaling).masked_fill(~allowed, -torch.inf).softmax(-1)
                mixed = weights @ v.float()
                mixed = mixed + weights[..., diagonal, past + diagonal, None] * (
                    self.expand(own_v).float() - v[..., past:, :].float())
                return self.finish(block_layer, hidden, mixed.half())

            h = checkpoint(compute, h, use_reentrant=False) if checkpoint_layers else compute(h)
        return h


def kl_loss(runtime, hidden, target_hidden):
    with torch.no_grad():
        logp = F.log_softmax(runtime.model.lm_head(runtime.core.norm(target_hidden)).float(), dim=-1)
    logq = F.log_softmax(runtime.model.lm_head(runtime.core.norm(hidden)).float(), dim=-1)
    return (logp.exp() * (logp - logq)).sum(-1).mean()


def train_window(runtime, ids, loss_scale=128.0, checkpoint_layers=True):
    cache = SharedCache(len(runtime.layers), runtime.group)
    scored = (ids.shape[1] - runtime.first_scored()) // runtime.group
    if scored < 1 or ids.shape[1] % runtime.group:
        raise ValueError("Training windows need whole groups beyond the 256-token warmup")
    total = 0.0
    for chunk in ids.split(runtime.group, dim=1):
        with torch.no_grad():
            p, states = runtime.block(chunk, cache, draft=False)
        if cache.length >= runtime.first_scored():
            q = runtime.training_block(chunk, cache, states, checkpoint_layers)
            loss = kl_loss(runtime, q, p) / scored
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite full-vocabulary KL")
            total += loss.item()
            (loss * loss_scale).backward()
            del q, loss
        # Checkpoint backward must finish before changing the cache it reads.
        cache.commit(states)
    return total

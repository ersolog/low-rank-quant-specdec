"""Draft-only orthogonal corrections for fixed W4 weights and a shared W4/W8 KV cache."""
import math

import torch
from torch import nn

from specdec.quant import group_quant, quantize_weight
from specdec.sim import Sim


def skew_exp(a):
    return torch.linalg.matrix_exp(a - a.mT)


def positive_qr(a):
    q, r = torch.linalg.qr(a, mode="reduced")
    signs = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0)
    return q * signs.unsqueeze(-2)


class Repair(nn.Module):
    def __init__(self, residual=None, reader=None, learn_basis=False, projections=None):
        super().__init__()
        if residual is not None:
            b, o = residual
            self.basis = nn.Parameter(b, requires_grad=learn_basis)
            self.register_buffer("initial", o)
            self.delta = nn.Parameter(torch.zeros_like(o))
        if reader is not None:
            self.register_buffer("reader_initial", reader)
            self.reader_delta = nn.Parameter(torch.zeros_like(reader))
        if projections is not None:
            self.projections = nn.ModuleDict({name: Repair(pair, learn_basis=learn_basis)
                                              for name, pair in projections.items()})
        self.refresh()

    def refresh(self):
        if hasattr(self, "basis"):
            self.b = positive_qr(self.basis) if self.basis.requires_grad else self.basis
            self.o = self.initial @ skew_exp(self.delta)
            self.diff = self.o - torch.eye(self.o.shape[-1], device=self.o.device)
            self.right = (self.diff @ self.b.mT).contiguous() if not torch.is_grad_enabled() else None
        if hasattr(self, "reader_initial"):
            self.read = self.reader_initial @ skew_exp(self.reader_delta)
        for correction in getattr(self, "projections", {}).values():
            correction.refresh()

    def residual(self, i, x):
        if not hasattr(self, "basis"):
            return x
        if not torch.is_grad_enabled() and self.right is not None:
            flat = x.reshape(-1, x.shape[-1])
            return torch.addmm(flat, flat @ self.b[i], self.right[i]).view_as(x)
        return x + ((x @ self.b[i]) @ self.diff[i]) @ self.b[i].mT

    def export(self):
        result = {}
        if hasattr(self, "basis"):
            result["residual"] = (self.b.detach().cpu(), self.o.detach().cpu())
        if hasattr(self, "reader_initial"):
            result["reader"] = self.read.detach().cpu()
        if hasattr(self, "projections"):
            result["projections"] = {key: mod.export()["residual"] for key, mod in self.projections.items()}
        return result


class DraftSim(Sim):
    def __init__(self, model):
        super().__init__(model, group=128, bits=(4, 4), sink_fp=True, draft_wbits=4)
        self.draft_index = {layer: i for i, layer in enumerate(self.draft_layers)}
        self.repair = None
        self.projection_handles = []
        self.hooked_names = None
        self.set_projection_hooks(True)

    def set_projection_hooks(self, enabled, names=None):
        selected = frozenset(names) if enabled and names is not None else None
        if enabled == bool(self.projection_handles) and selected == self.hooked_names:
            return
        for handle in self.projection_handles:
            handle.remove()
        self.projection_handles.clear()
        self.hooked_names = selected
        if not enabled:
            return
        for i, layer in enumerate(self.draft_layers):
            for name, linear in layer.named_modules():
                short_name = name.split(".")[-1]
                if isinstance(linear, nn.Linear) and (selected is None or short_name in selected):
                    hook = self.projection_hook(i, short_name)
                    self.projection_handles.append(linear.register_forward_hook(hook))

    def projection_hook(self, i, name):
        def rotate(module, args, output):
            if self.repair is not None and name in getattr(self.repair, "projections", {}):
                return self.repair.projections[name].residual(i, output)
        return rotate

    @torch.no_grad()
    def quantize_verifier_weights(self):
        """Quantize the verifier after the independent frozen W4 draft has been created."""
        for layer in self.layers:
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    module.weight.copy_(quantize_weight(module.weight, bits=8))

    def qkv(self, layer, hidden, cos, sin):
        q, k, v = super().qkv(layer, hidden, cos, sin)
        i = self.draft_index.get(layer)
        if i is not None and self.repair is not None and hasattr(self.repair, "read"):
            q = q @ self.repair.read[0, i]
        return q, k, v

    def finish(self, layer, hidden, mixed):
        i = self.draft_index.get(layer)
        if i is not None and self.repair is not None and hasattr(self.repair, "read"):
            mixed = mixed @ self.repair.read[1, i]
        h = super().finish(layer, hidden, mixed)
        if i is not None and self.repair is not None:
            h = self.repair.residual(i, h)
        return h


def subspace_rotation(x, y, rank, ridge):
    """Fit orthogonal Procrustes in the joint span of predictive inputs and their errors."""
    d = x.shape[-1]
    cov = torch.zeros(d, d, device=x.device)
    cross = torch.zeros_like(cov)
    count = x.shape[0] * x.shape[1]
    for a, b in zip(x.split(4), y.split(4)):
        a, b = a.reshape(-1, d), b.reshape(-1, d)
        a = nn.functional.normalize(a, dim=-1) * math.sqrt(d)
        b = nn.functional.normalize(b, dim=-1) * math.sqrt(d)
        cov.addmm_(a.mT, a, alpha=1 / count)
        cross.addmm_(a.mT, b - a, alpha=1 / count)
    chol = torch.linalg.cholesky(cov + ridge * torch.eye(d, device=x.device))
    whitened = torch.linalg.solve_triangular(chol, cross, upper=False)
    left, _, right = torch.svd_lowrank(whitened, q=rank + 8, niter=3)
    inputs = torch.linalg.solve_triangular(chol.mT, left[:, :rank], upper=True)
    b = positive_qr(torch.cat((inputs, right[:, :rank]), dim=1))
    c = b.mT @ (cov + cross) @ b
    u, _, vh = torch.linalg.svd(c + ridge * torch.eye(c.shape[-1], device=c.device))
    sign = torch.linalg.slogdet(u @ vh).sign
    u[:, -1] *= sign
    return b, u @ vh


@torch.no_grad()
def calibrate(sim, ids, rank, ridge):
    """Align one layer, then feed that corrected draft state to the next calibration layer."""
    ids = ids.cuda()
    length = ids.shape[1]
    group = sim.group
    count = length // group - 1
    span = count * group
    tp = sim.core.embed_tokens(ids)
    dq = tp.clone()
    positions = torch.arange(length, device=ids.device)
    cos, sin = sim.core.rotary_emb(tp[:1], positions[None])
    causal = torch.full((length, length), -torch.inf, device=ids.device).triu(1)
    old = torch.arange(span, device=ids.device)[None] < (group * (positions // group - 1).clamp_min(0))[:, None]
    old[:, 0] = False
    old = old.float()
    bases, rotations = [], []
    eye = torch.eye(2 * rank, device=ids.device)
    for i, (teacher, draft) in enumerate(zip(sim.layers, sim.draft_layers)):
        for lo in range(0, len(ids), 2):
            sl = slice(lo, lo + 2)
            q, k, v = sim.qkv(teacher, tp[sl], cos, sin)
            qd, kd, vd = sim.qkv(draft, dq[sl], cos, sin)
            k4, k8 = group_quant(k, group, count, -2, (4, 4), skip_first=True)
            v4, v8 = group_quant(v, group, count, -1, (4, 4), skip_first=True)
            att = teacher.self_attn.scaling
            p = sim.attend(q, k, v, k8-k[:,:,:span], v8-v[:,:,:span], old, causal, att)
            d = sim.attend(qd, k, v, k4-k[:,:,:span], v4-v[:,:,:span], old, causal, att, own=(kd, vd))
            tp[sl] = sim.finish(teacher, tp[sl], p)
            dq[sl] = sim.finish(draft, dq[sl], d)
        b, o = subspace_rotation(dq[:, sim.first_scored():], tp[:, sim.first_scored():], rank, ridge)
        for chunk in dq.split(4):
            chunk.add_(((chunk @ b) @ (o - eye)) @ b.mT)
        bases.append(b)
        rotations.append(o)
        if i % 7 == 6:
            print("calibrated layer", i + 1, flush=True)
    # Verify that the streaming calibration uses the same paths as normal inference.
    base = sim.repair
    reader = base.read.detach() if base is not None and hasattr(base, "read") else None
    projections = {k: (v.b.detach(), v.o.detach()) for k,v in base.projections.items()} if base is not None and hasattr(base, "projections") else None
    sim.repair = Repair((torch.stack(bases), torch.stack(rotations)), reader, projections=projections)
    full = sim.forward(ids[:2])
    parity = {k: float((full[k] - h[:2]).norm() / h[:2].norm()) for k, h in (("q", dq), ("p", tp))}
    print("streaming parity", parity, flush=True)
    if max(parity.values()) > 2e-3:
        raise RuntimeError(f"Streaming calibration mismatch: {parity}")
    return sim.repair.export()

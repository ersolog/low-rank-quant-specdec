"""Orthogonal output corrections for individual frozen W4 linear maps."""
from collections import defaultdict

import torch

from repair import positive_qr


@torch.no_grad()
def fit_projections(sim, ids, rank, *, sample_directions=False, cap_norm=True, ridge_fraction=0.005,
                    names_to_fit=None):
    device = next(sim.model.parameters()).device
    # These four inputs cover all seven attention and MLP weight matrices.
    groups = {"q_proj": ("q_proj", "k_proj", "v_proj"), "o_proj": ("o_proj",),
              "gate_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
    if names_to_fit is not None:
        groups = {src:tuple(n for n in names if n in names_to_fit) for src,names in groups.items()}
        groups = {src:names for src,names in groups.items() if names}
    inputs = defaultdict(list)
    handles = []
    for i, layer in enumerate(sim.layers):
        for name in groups:
            parent = layer.mlp if hasattr(layer.mlp, name) else layer.self_attn
            def record(module, args, key=(i, name)):
                # Sample the same positions across projections. Exclude the warmup.
                offset = getattr(sim, "calibration_offset", 0)
                first = sim.first_scored()
                start = max(0, first - offset)
                start += (first - offset - start) % 8
                if start < args[0].shape[1]:
                    inputs[key].append(args[0][:, start::8].reshape(-1, args[0].shape[-1]).half().cpu())
            handles.append(getattr(parent, name).register_forward_pre_hook(record))
    try:
        for batch in ids.split(2):
            sim.forward(batch.to(device), draft=False)
    finally:
        for handle in handles:
            handle.remove()
    factors = defaultdict(list)
    for i, (teacher, draft) in enumerate(zip(sim.layers, sim.draft_layers)):
        for source, names in groups.items():
            x = torch.cat(inputs.pop((i, source))).to(device).float()
            # Bound per-token influence to avoid fitting a handful of activation outliers.
            if cap_norm:
                norms = x.norm(dim=1, keepdim=True)
                x = x / (norms / norms.median().clamp_min(1e-8)).clamp_min(1)
            if sample_directions:
                indices = torch.randperm(len(x), device=x.device)[:rank]
                directions = x[indices].mT
            else:
                _, _, directions = torch.svd_lowrank(x, q=rank + 8, niter=3)
                directions = directions[:, :rank]
            for name in names:
                pt = teacher.mlp if hasattr(teacher.mlp, name) else teacher.self_attn
                pd = draft.mlp if hasattr(draft.mlp, name) else draft.self_attn
                # The local solve is FP32 even when model execution and the KV buffer are FP16.
                target, quant = getattr(pt, name).weight.float(), getattr(pd, name).weight.float()
                pred = quant @ directions
                error = (target - quant) @ directions
                basis = positive_qr(torch.cat((pred, error), dim=1))
                # Fit the orthogonal map on all sampled activations, within this span.
                a, c = x @ (quant.mT @ basis), x @ (target.mT @ basis)
                cross = a.mT @ c
                ridge = ridge_fraction * a.square().sum() / a.shape[1]
                u, _, vh = torch.linalg.svd(cross + ridge * torch.eye(a.shape[1], device=x.device))
                u[:, -1] *= torch.linalg.slogdet(u @ vh).sign
                factors[name].append((basis.cpu(), (u @ vh).cpu()))
        if i % 7 == 6:
            print("calibrated projections", i+1, flush=True)
    return {"projections": {key: tuple(torch.stack(z) for z in zip(*pairs)) for key,pairs in factors.items()}}

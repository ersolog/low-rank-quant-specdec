import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from repair import DraftSim, Repair, calibrate, positive_qr
from projections import fit_projections
from specdec import data
from specdec.objectives import terms
from specdec.paths import MODEL
from specdec.run import build, evaluate, load_model


HERE = Path(__file__).resolve().parent
ARMS = ("reader", "rank32", "rank128", "joint", "larger", "projection4", "projection16", "projection48", "stack")
STAGES = (*ARMS, "test")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def map_tensors(obj, fn):
    if isinstance(obj, dict):
        return {k: map_tensors(v, fn) for k,v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(map_tensors(v, fn) for v in obj)
    return fn(obj)


def restore_packed(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return map_tensors(state, lambda t: positive_qr(t.float()))


def install(sim, state, learn_basis=False):
    residual = tuple(t.cuda() for t in state["residual"]) if "residual" in state else None
    reader = state["reader"].cuda() if "reader" in state else None
    projections = {key: tuple(t.cuda() for t in pair) for key,pair in state["projections"].items()} if "projections" in state else None
    sim.repair = Repair(residual, reader, learn_basis, projections)


def empty_reader(sim):
    return torch.eye(sim.width).expand(2, len(sim.layers), sim.heads, -1, -1).clone()


def best(stages):
    scores = [(json.loads((HERE / s / "validation.json").read_text())["score"], s) for s in stages]
    _, name = min(scores)
    return name, torch.load(HERE / name / "rotations.pt", map_location="cpu", weights_only=True)


def fit(sim, steps, lr, seed, *, tv_weight=0.5):
    train = data.windows("train", steps, 1024, seed=seed)
    params = [p for p in sim.repair.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.99))
    positions = torch.arange(sim.first_scored(), 1024, device="cuda")
    for step, ids in enumerate(train):
        frac = (step + 1) / steps
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 8) * (0.1 + 0.9 * (1 + math.cos(math.pi * frac)) / 2)
        optimizer.zero_grad(set_to_none=True)
        sim.repair.refresh()
        out = sim.forward(ids[None].cuda())
        p = sim.logits(out["p"], positions)[0].detach()
        q = sim.logits(out["q"], positions, draft=True)[0]
        losses = terms(("kl_pq", "tv") if tv_weight else ("kl_pq",), p, q)
        loss = losses["kl_pq"].mean()
        if tv_weight:
            loss = loss + tv_weight * losses["tv"].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % 40 == 0:
            print("step", step, "loss", loss.item(), flush=True)
    with torch.no_grad():
        sim.repair.refresh()


def test(sim, ref, folder, matched_w8=False):
    name, state = best(("w8",) if matched_w8 else ARMS)
    selection = json.loads((HERE / name / "validation.json").read_text())
    # Keep only FP16 rotation metadata on disk. Restore orthogonality at load time,
    # then use those very factors for both held-out tests and sampled draft rounds.
    packed = map_tensors(state, lambda t: t.half())
    torch.save(packed, folder/"packed_fp16.pt")
    state = restore_packed(folder/"packed_fp16.pt")
    compact_name, compact = best(("rank32", "projection4"))
    compact = map_tensors(compact, lambda t: t.half())
    torch.save(compact, folder/"compact_fp16.pt")
    compact = restore_packed(folder/"compact_fp16.pt")
    errors = {}
    n_params = 0
    if "residual" in state:
        b, o = state["residual"]
        errors["basis"] = (b.mT @ b - torch.eye(b.shape[-1])).abs().max().item()
        errors["rotation"] = (o.mT @ o - torch.eye(o.shape[-1])).abs().max().item()
        n_params += b.numel() + o.numel()
    if "reader" in state:
        r = state["reader"]
        errors["reader"] = (r.mT @ r - torch.eye(r.shape[-1])).abs().max().item()
        n_params += r.numel()
    for key,(b,o) in state.get("projections", {}).items():
        errors[key] = max((a.mT @ a - torch.eye(a.shape[-1])).abs().max().item() for a in (b,o))
        n_params += b.numel() + o.numel()
    assert max(errors.values()) < 1e-4
    write(folder/"selection.json", {"stage": name, "checkpoint": selection["winner"],
          "score": selection["score"], "scalars": n_params, "max_orthogonality_errors": errors,
          "compact_stage":compact_name})
    torch.save(state, folder/"rotations.pt")
    previous = torch.load(HERE.parent/"rotation_hill"/"test"/"rotations.pt", map_location="cpu", weights_only=True)
    tf = build(sim, {"kind": "fixed", "init": "identity"}, 0)
    for k, value in previous.items():
        getattr(tf, "E0_"+k).copy_(value)
        getattr(tf, "D0_"+k).copy_(value.mT)
    stream = data.stream("test")
    starts = [round(i*(len(stream)-2048)/23) for i in range(24)]
    mid = [(a+b)//2 for a,b in zip(starts, starts[1:])]
    new = [a + (b-a)//4 for a,b in zip(starts, starts[1:])]
    all_starts = sorted(starts + mid + new)
    assert all(b-a >= 2048 for a,b in zip(all_starts, all_starts[1:]))
    groups = {"original": starts, "prior_replication": mid, "fresh": new}
    result = {}
    for label, offsets in groups.items():
        ids = torch.stack([stream[o:o+2048] for o in offsets])
        result[label] = {}
        methods = ["quantspec", "new"] if matched_w8 else ["quantspec", "previous_shared", "new"]
        if label == "fresh":
            methods.append("compact")
        for method in methods:
            sim.repair = None
            if method in ("new", "compact"):
                with torch.no_grad():
                    install(sim, state if method == "new" else compact)
            m = evaluate(sim, tf if method == "previous_shared" else None, ids, 0, "wt2", ref)
            result[label][method] = m
            print(label, method, m["tv"], m["len_s8"], flush=True)
        assert result[label]["quantspec"]["per_seq"]["kl_fp"] == result[label]["new"]["per_seq"]["kl_fp"]
    write(folder/"results.json",result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    stage = args.stage
    folder = HERE/stage
    folder.mkdir(exist_ok=True)
    torch.manual_seed(807)
    sim = DraftSim(load_model())
    assert not any(p.requires_grad for p in sim.model.parameters())
    assert not any(p.requires_grad for p in sim.draft_layers.parameters())
    ref = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda",
                                              local_files_only=True).eval().requires_grad_(False)
    if stage == "test":
        return test(sim, ref, folder)
    validation = data.windows("validation", 24, 2048)
    trials = []

    @torch.no_grad()
    def validate(label):
        sim.repair.refresh()
        m = evaluate(sim, None, validation, 0, "validation", ref)
        score = m["tv"] + 0.25*m["kl_pq"] + 10*m["kl_fp"]
        assert math.isfinite(score)
        trials.append({"candidate": label, "score": score, "metrics": m})
        winner = min(trials, key=lambda t:t["score"])
        if winner["candidate"] == label:
            torch.save(sim.repair.export(), folder/"rotations.pt")
        write(folder/"validation.json", {"score": winner["score"], "winner": winner["candidate"], "trials": trials})
        print("validation", label, "rejection", m["tv"], "KL", m["kl_pq"], flush=True)

    if stage == "reader":
        install(sim, {"reader": empty_reader(sim)})
        validate("identity")
        plan = [(160, 1e-3), (220, 5e-4)]
    elif stage in ("rank32", "rank128", "larger"):
        if stage == "larger":
            source, _ = best(("rank32", "rank128"))
            rank = 256 if source == "rank128" else 64
        else:
            rank = 32 if stage == "rank32" else 128
        n_cal = 96 if stage == "larger" else 64
        state = calibrate(sim, data.windows("train", n_cal, 1024, seed=341), rank, ridge=0.07)
        install(sim, state, learn_basis=stage!="larger")
        validate("procrustes")
        plan = [(110, 3e-4)] if stage=="larger" else [(120, 4e-4), (120, 2e-4)]
    elif stage == "joint":
        source, state = best(("rank32","rank128"))
        _, reader_state = best(("reader",))
        # Refit the residual correction after enabling the already-distilled attention reader.
        install(sim, reader_state)
        rank = state["residual"][0].shape[-1]//2
        state = calibrate(sim, data.windows("train", 96, 1024, seed=651), rank, ridge=0.07)
        install(sim, state, learn_basis=True)
        validate("reader_plus_procrustes_" + source)
        plan = [(160, 3e-4), (160, 1.5e-4)]
    elif stage.startswith("projection"):
        rank = int(stage.removeprefix("projection"))
        state = fit_projections(sim, data.windows("train", 64, 1024, seed=479), rank)
        install(sim, state, learn_basis=True)
        validate("projection_procrustes")
        plan = [(140, 2e-4), (150, 1e-4)]
    elif stage == "stack":
        projection, state = best(("projection16","projection48"))
        source, residual_state = best(("rank32","rank128"))
        rank = residual_state["residual"][0].shape[-1]//2
        install(sim, state)
        state = calibrate(sim, data.windows("train", 96, 1024, seed=651), rank, ridge=0.07)
        install(sim, state, learn_basis=True)
        validate("projections_plus_procrustes_" + projection + "_" + source)
        plan = [(150, 3e-4), (170, 1.5e-4)]
    for i,(steps,lr) in enumerate(plan):
        if i:
            keep_basis = any(name.endswith("basis") and p.requires_grad for name,p in sim.repair.named_parameters())
            install(sim, torch.load(folder/"rotations.pt", map_location="cpu", weights_only=True), keep_basis)
        if stage == "stack":
            sim.repair.projections.requires_grad_(False)
        fit(sim, steps, lr, 7919 + 1723*i)
        validate("distill_" + str(i+1))
    write(folder/"done.json", {"stage":stage, "training":plan})


if __name__ == "__main__":
    main()

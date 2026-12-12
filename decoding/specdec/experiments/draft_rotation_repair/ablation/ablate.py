"""Matched W4/W8 rotation ablations on Qwen3-1.7B."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch

from projections import fit_projections
from repair import DraftSim, positive_qr
from search import fit, install, map_tensors, restore_packed, write
from specdec import data
from specdec.objectives import terms
from specdec.run import load_model


OUT = Path(__file__).resolve().parent
PREV = OUT.parent
NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def read(path):
    return json.loads(path.read_text())


def subset(state, names):
    return {"projections": {k: state["projections"][k] for k in names}}


def activate(sim, state, learn_basis=False):
    sim.repair = None
    if state:
        install(sim, state, learn_basis=learn_basis)


def store_state(label, state):
    # Every reported evaluation uses the same FP16 storage and QR restoration.
    path = OUT / (label + ".pt")
    torch.save(map_tensors(state, lambda t: t.detach().cpu().half()), path)
    return restore_packed(path)


@torch.no_grad()
def evaluate(sim, windows):
    values = {"tv": [], "kl_pq": []}
    for row in windows:
        out = sim.forward(row[None].cuda())
        positions = torch.arange(sim.first_scored(), row.shape[0], device="cuda")
        parts = {name: [] for name in values}
        for pos in positions.split(384):
            p = sim.logits(out["p"], pos)[0]
            q = sim.logits(out["q"], pos, draft=True)[0]
            for key, vector in terms(tuple(values), p, q).items():
                parts[key].append(vector)
        for key in values:
            values[key].append(torch.cat(parts[key]).mean().item())
    return {**{k: mean(v) for k,v in values.items()}, "per_window": values}


def validation():
    return data.windows("validation", 24, 2048)


def check(sim, label, state, windows=None, split="val"):
    with torch.no_grad():
        activate(sim, state)
        m = evaluate(sim, validation() if windows is None else windows)
    raw = 0
    if state:
        for pair in state.get("projections", {}).values():
            raw += sum(v.numel() for v in pair)
        raw += sum(v.numel() for v in state.get("residual", ()))
    m["fp16_mib"] = 2*raw/2**20
    m["maps_per_block"] = len((state or {}).get("projections", {})) + int("residual" in (state or {}))
    assert math.isfinite(m["tv"])
    write(OUT/f"{split}_{label}.json", m)
    print(split, label, "rejection_pct", 100*m["tv"], "MiB", m["fp16_mib"], flush=True)
    return m


def calibrated(sim, rank):
    torch.manual_seed(807)
    state = fit_projections(sim, data.windows("train",64,1024,seed=479), rank)
    label = f"cal{rank}"
    check(sim, label, store_state(label, state))


def previous(label):
    if label in ("full", "compact", "removed_block", "removed_projections"):
        pack = "compact_fp16.pt" if label == "compact" else "packed_fp16.pt"
        state = restore_packed(PREV/"w8"/"test"/pack)
        if label == "removed_block":
            return {"projections": state["projections"]}
        if label == "removed_projections":
            return {"residual": state["residual"]}
        return state
    state = torch.load(PREV/label/"rotations.pt", map_location="cpu", weights_only=True)
    return map_tensors(state,lambda t:positive_qr(t.half().float()))


TRAIN = ("kl_tv", "kl", "identity_kl", "random_kl", "fixed_basis_kl")


def distill(sim, mode):
    torch.manual_seed(807)
    state = restore_packed(OUT/"cal16.pt")
    if mode in ("identity_kl", "random_kl"):
        for name,(b,o) in state["projections"].items():
            if mode == "random_kl":
                b = positive_qr(torch.randn_like(b))
            state["projections"][name] = b, torch.eye(o.shape[-1]).expand_as(o).contiguous()
    activate(sim, state, learn_basis=mode!="fixed_basis_kl")
    # All five controls use the same 180 windows, optimizer and schedule.
    fit(sim, 180, 1.5e-4, 23059, tv_weight=0.5 if mode=="kl_tv" else 0)
    check(sim, mode, store_state(mode, sim.repair.export()))


def mask_label(rank, names):
    return f"r{rank}_" + "-".join(n.removesuffix("_proj") for n in NAMES if n in names)


def measure_masks(sim, rank, groups):
    state = restore_packed(OUT/f"cal{rank}.pt")
    for names in groups:
        label = mask_label(rank, names)
        if not (OUT/f"val_{label}.json").exists():
            check(sim, label, subset(state, names))


def adaptive_masks(sim, rank):
    def remaining_error(name):
        label = mask_label(16, [n for n in NAMES if n != name])
        return read(OUT/f"val_{label}.json")["tv"]
    ordered = sorted(NAMES, key=remaining_error, reverse=True)
    measure_masks(sim, rank, [ordered[:k] for k in (1,2,3,4,5,6)])


def state_for(label):
    if label == "baseline":
        return None
    if (OUT/(label+".pt")).is_file():
        return restore_packed(OUT/(label+".pt"))
    if label.startswith("r") and "_" in label and label.split("_")[0][1:].isdigit():
        rank, names = label.split("_")
        state = restore_packed(OUT/("cal"+rank[1:]+".pt"))
        return subset(state, [n+"_proj" for n in names.split("-")])
    return previous(label)


def selected_packed(label):
    path = OUT/(label+".pt")
    if path.is_file():
        return torch.load(path,map_location="cpu",weights_only=True)
    rank,names = label.split("_")
    raw = torch.load(OUT/("cal"+rank[1:]+".pt"),map_location="cpu",weights_only=True)
    return subset(raw,[n+"_proj" for n in names.split("-")])


def shortlist():
    scores = {p.stem[4:]:read(p) for p in OUT.glob("val_*.json")}
    base, full = (scores[k]["tv"] for k in ("baseline","full"))
    local = [k for k in scores if k.startswith("cal") or k in ("examples","examples_plain","no_ridge_cap")
             or (k.startswith("r") and k.split("_")[0][1:].isdigit())]
    retain = lambda k: (base - scores[k]["tv"]) / (base - full)
    def choose(fraction):
        eligible = [k for k in local if retain(k) >= fraction]
        if not eligible:
            return min(local,key=lambda k:scores[k]["tv"])
        return min(eligible,key=lambda k:(scores[k]["maps_per_block"], scores[k]["fp16_mib"], scores[k]["tv"], k))
    return {"ninety":choose(0.90), "eighty":choose(0.80)}


def confirmation_windows():
    # Score unexamined spans between earlier test windows and round-evaluation prefixes.
    stream = data.stream("test")
    starts = [round(i*(len(stream)-2048)/23) for i in range(24)]
    offsets = [a+3*(b-a)//4+1064 for a,b in zip(starts,starts[1:])]
    for start,off,end in zip(starts,offsets,starts[1:]):
        assert start+(end-start)//2+2048 <= off-1064 and off+1536 <= end
    return torch.stack([stream[o:o+1536] for o in offsets])


def heldout(sim, task):
    selected = shortlist()
    if task == 21:
        return round_test(sim,selected)
    if task == 18:
        write(OUT/"selection.json",selected)
        for key,label in selected.items():
            if key == "ninety" or selected["ninety"] != label:
                torch.save(selected_packed(label), OUT/(key+"_fp16.pt"))
    labels = list(dict.fromkeys(["baseline","full","compact","removed_block","removed_projections","stack","rank32",
                                "cal4","cal16","cal48",*TRAIN,"examples","no_ridge_cap","examples_plain",
                                "r16_gate-up-down","r16_q-o-gate-up-down",
                                *selected.values()]))
    windows = confirmation_windows()
    for label in labels[task-18::3]:
        check(sim,label,state_for(label),windows,"test")


@torch.no_grad()
def round_test(sim, selected, clean=False):
    from rounds import advance, prefill, time_draft
    protocol = read(PREV/"w8"/"test"/"rounds.json")
    depth, draws, length = (protocol[k] for k in ("draft_length","paths_per_prompt","prefix_length"))
    controls = [] if clean else ["cal16","cal48","kl","kl_tv","r16_gate-up-down","r16_q-o-gate-up-down"]
    labels = list(dict.fromkeys(["baseline","full",*controls,*selected.values()]))
    repairs = {}
    for label in labels:
        activate(sim,state_for(label))
        repairs[label] = sim.repair
    stream = data.stream("test")
    generator = torch.Generator(device="cuda").manual_seed(protocol["seed"])
    result = {"labels":labels,"paths_per_prompt":draws,"seed":protocol["seed"],"prompt_offsets":protocol["prompt_offsets"],"prompts":[]}
    for number,offset in enumerate(protocol["prompt_offsets"]):
        ids = stream[offset:offset+length+1][None].cuda()
        sim.repair = None
        low,high = prefill(sim,ids[:,:-1])
        suffix = {k:[None]*len(sim.layers) for k in ["p",*labels]}
        total = {k:torch.zeros(draws,device="cuda") for k in labels}
        survival = {k:torch.ones_like(t) for k,t in total.items()}
        token = ids[0,-1].expand(draws)
        path,targets = [],[]
        for j in range(depth):
            sim.repair = None
            p = advance(sim,token,length+j,high,suffix["p"],False)
            sampled = torch.multinomial(p,1,generator=generator)
            if number == 0:
                path.append(token[:1].contiguous())
                targets.append(p[0].clone())
            for k in labels:
                sim.repair = repairs[k]
                q = advance(sim,token,length+j,low,suffix[k],True)
                total[k] += survival[k]*torch.minimum(p,q).sum(-1)
                survival[k] *= (q.gather(1,sampled)/p.gather(1,sampled)).squeeze(1).clamp(max=1)
            token = sampled[:,0]
        result["prompts"].append({k:t.mean().item() for k,t in total.items()})
        if number == 0:
            path.append(token[:1].contiguous())
            lean = [] if clean else ["r16_gate-up-down","r16_q-o-gate-up-down"]
            timed = dict.fromkeys(["baseline","full",*lean,*selected.values()])
            result["timing"] = time_draft(sim,{k:repairs[k] for k in timed},low,high,path,length,targets)
        if number % 5 == 0:
            print("round prompt",number+1,result["prompts"][-1],flush=True)
    write(OUT/("clean_rounds.json" if clean else "rounds.json"),result)


def refit_shortlist(sim):
    selected = shortlist()
    clean = {}
    for budget, label in selected.items():
        source = state_for(label)["projections"]
        rank = next(iter(source.values()))[0].shape[-1]//2
        name = "clean_"+budget
        torch.manual_seed(807)
        # Fit only the chosen projections, straight against W8, with two tuning knobs removed.
        state = fit_projections(sim, data.windows("train",64,1024,seed=479), rank,
                                sample_directions=label.startswith("examples"),
                                names_to_fit=tuple(source), cap_norm=False, ridge_fraction=0.0)
        packed = store_state(name,state)
        check(sim,name,packed)
        check(sim,name,packed,confirmation_windows(),"test")
        sim.repair = None
        clean[budget] = name
    round_test(sim,clean,clean=True)


def followup(sim, task):
    if 4 <= task <= 8:
        distill(sim, TRAIN[task-4])
    elif task == 9:
        measure_masks(sim,16,[(n,) for n in NAMES])
    elif task == 10:
        measure_masks(sim,16,[[n for n in NAMES if n != skip] for skip in NAMES])
    elif task == 11:
        measure_masks(sim,16,[NAMES[:4], NAMES[4:], ("q_proj","o_proj","down_proj"),
                                ("o_proj","down_proj"), ("up_proj","down_proj"), ("gate_proj","up_proj")])
    elif task in (12,13,14):
        label = {12:"examples",13:"no_ridge_cap",14:"examples_plain"}[task]
        torch.manual_seed(807)
        plain = task in (13,14)
        state = fit_projections(sim, data.windows("train",64,1024,seed=479), 16,
                                sample_directions=task in (12,14), cap_norm=not plain,
                                ridge_fraction=0 if plain else 0.005)
        check(sim, label, store_state(label, state))
    elif task in (15,16,17):
        adaptive_masks(sim, (4,16,48)[task-15])
    elif task == 22:
        refit_shortlist(sim)
    else:
        heldout(sim, task)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", type=int)
    task = p.parse_args().task
    sim = DraftSim(load_model())
    sim.quantize_verifier_weights()
    assert not any(p.requires_grad for p in sim.model.parameters())
    assert not any(p.requires_grad for p in sim.draft_layers.parameters())
    if task in (0,1,2):
        calibrated(sim, (4,16,48)[task])
    elif task == 3:
        check(sim, "baseline", None)
        for label in ("full","removed_block","removed_projections","compact","stack","rank32"):
            check(sim, label, previous(label))
    else:
        followup(sim, task)


if __name__ == "__main__":
    main()

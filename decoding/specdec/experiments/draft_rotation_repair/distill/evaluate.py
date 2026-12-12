"""Matched evaluation of baseline, closed-form initialization, and KL-distilled repair.

Uses the same diagnostics, tuning, and fixed-depth evaluation as the paired
SpinQuant experiment. No training or selection uses held-out test metrics.
"""
import csv
import statistics

import torch

from paper.run import paired_interval, test_inputs, write
from specdec import data


@torch.no_grad()
def diagnostic(runtime, windows):
    tv, kl = [], []
    for ids in windows:
        outputs = runtime.forward(ids[None].to(runtime.device))
        per_tv, per_kl = [], []
        for pos in torch.arange(runtime.first_scored(), len(ids), device=runtime.device).split(128):
            p = runtime.probabilities(outputs["p"][:,pos])
            q = runtime.probabilities(outputs["q"][:,pos])
            per_tv.append((p-q).abs().sum(-1)/2)
            per_kl.append((p*(p.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum(-1))
        tv.append(torch.cat(per_tv, dim=-1).mean().item())
        kl.append(torch.cat(per_kl, dim=-1).mean().item())
    return {"rejection_pct":100*statistics.mean(tv), "kl":statistics.mean(kl),
            "per_window_tv":tv, "per_window_kl":kl}


def evaluate(runtime, args, out, initial, trained):
    windows, prompts, offsets = test_inputs()
    tuning = data.windows("validation", args.tuning_prompts, 1057)
    methods = (("baseline",None), ("closed_form",initial), ("distilled",trained))
    diagnostics, selection, generation = {}, {}, {}
    write(out/"evaluation_protocol.json", {**offsets, "tuning_split":"validation",
          "tuning_prompts":args.tuning_prompts, "repeats":args.tuning_repeats,
          "depth_candidates":args.depths, "output_tokens":args.output_tokens,
          "teacher_distribution":"identical fixed canonical W16KV8 for every method",
          "fixed_depth_diagnostic":8, "timing":"reference runtime only"})
    runtime.use_rotations = False
    generation["target_ar"] = [runtime.generate(ids[None].to(runtime.device),args.output_tokens,0,seed=6223+i)
                                for i,ids in enumerate(prompts)]
    write(out/"generation.json",generation)
    for name, state in methods:
        runtime.use_rotations = state is not None
        if state is not None:
            runtime.install(state)
        diagnostics[name] = diagnostic(runtime, windows)
        write(out/"first_proposal.json", diagnostics)
        print("diagnostic", name, diagnostics[name]["rejection_pct"], diagnostics[name]["kl"], flush=True)
        runtime.generate(tuning[0:1].to(runtime.device),3,args.depths[0],seed=17)
        samples = {d:[] for d in args.depths}
        for repeat in range(args.tuning_repeats):
            order = args.depths[repeat % len(args.depths):] + args.depths[:repeat % len(args.depths)]
            for depth in order:
                for i, ids in enumerate(tuning):
                    trial = runtime.generate(ids[None].to(runtime.device), args.output_tokens, depth,
                                             seed=23059+i+1000*repeat)
                    trial.pop("tokens")
                    samples[depth].append(trial)
                print("tune", name, "depth", depth, "repeat", repeat+1, flush=True)
        scores = {d:statistics.median(t["tokens_per_second"] for t in trials) for d,trials in samples.items()}
        chosen = max(args.depths, key=lambda d:(scores[d],-d))
        selection[name] = {"selected_depth":chosen,"median_tokens_per_second":scores,"trials":samples}
        write(out/"selection.json",selection)
        trials = [runtime.generate(ids[None].to(runtime.device),args.output_tokens,chosen,seed=6223+i)
                  for i,ids in enumerate(prompts)]
        fixed = trials if chosen == 8 else [runtime.generate(ids[None].to(runtime.device),args.output_tokens,8,seed=6223+i)
                                           for i,ids in enumerate(prompts)]
        generation[name] = {"depth":chosen,"trials":trials,"fixed_depth_8_trials":fixed,
            "accepted_per_round":sum(t["accepted"] for t in trials)/sum(t["rounds"] for t in trials),
            "fixed_depth_8_accepted_per_round":sum(t["accepted"] for t in fixed)/sum(t["rounds"] for t in fixed),
            "median_tokens_per_second":statistics.median(t["tokens_per_second"] for t in trials)}
        write(out/"generation.json",generation)
    comparisons = {}
    for left,right in (("distilled","baseline"),("closed_form","baseline"),
                       ("distilled","closed_form")):
        comparisons[f"{left}_minus_{right}_rejection_pp"] = paired_interval(
            [100*x for x in diagnostics[left]["per_window_tv"]],
            [100*x for x in diagnostics[right]["per_window_tv"]])
    write(out/"paired_comparisons.json",comparisons)
    with (out/"comparison.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["method","rejection_pct","kl","depth","accepted_per_round",
                                             "fixed_depth_8_accepted_per_round","median_reference_tokens_per_second"])
        writer.writeheader()
        for name,_ in methods:
            row = {"method":name,"rejection_pct":diagnostics[name]["rejection_pct"],"kl":diagnostics[name]["kl"]}
            row.update({k:generation[name][k] for k in ("depth","accepted_per_round","fixed_depth_8_accepted_per_round")})
            row["median_reference_tokens_per_second"] = generation[name]["median_tokens_per_second"]
            writer.writerow(row)


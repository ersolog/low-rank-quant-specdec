"""Calibrate and evaluate the five-projection method under QuantSpec precision settings."""
import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "src")]

import torch
from transformers import AutoModelForCausalLM

from projections import fit_projections
from runtime import PaperRuntime, PROJECTIONS
from specdec import data
from specdec.paths import MODEL


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def configuration(args):
    return {"schema": 1, "model": args.model, "draft_weight_bits": 4,
            "verifier_weight_bits": 16, "model_dtype": "float16",
            "draft_kv_bits": 4, "verifier_kv_bits": 8, "recent_kv_dtype": "float16",
            "group_size": 128, "residual_capacity": 256, "sink_exemption": False,
            "projections": list(PROJECTIONS), "input_rank": 48, "rotation_coordinates": 96,
            "cap_norm": False, "ridge_fraction": 0.0, "distillation": False,
            "calibration_windows": args.calibration_windows, "calibration_length": 1024,
            "calibration_seed": 479, "fit_seed": 807, "dataset": "wikitext-2",
            "prefill": "FP16 then hierarchical packing", "cache_storage": "packed upper/lower INT4",
            "implementation": "PyTorch reference; dequantized weight matmuls, no fused INT4 kernel"}


def paired_interval(x, y):
    differences = [a-b for a,b in zip(x,y,strict=True)]
    rng = random.Random(8771)
    draws = sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(5000))
    return [statistics.mean(differences), draws[124], draws[4874]]


def calibration(runtime, args, out, config):
    path = out / "rotations_fp16.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["configuration"] != config:
            raise ValueError("Existing checkpoint configuration differs; choose a new --output directory")
        runtime.install(saved["state"])
        return
    torch.manual_seed(config["fit_seed"])
    windows = data.windows("train", args.calibration_windows, 1024, seed=479)
    state = fit_projections(runtime, windows, 48, names_to_fit=PROJECTIONS,
                            cap_norm=False, ridge_fraction=0.0)
    packed = {"projections": {name: tuple(t.half().cpu() for t in pair)
                               for name,pair in state["projections"].items()}}
    temporary = path.with_suffix(".tmp")
    torch.save({"configuration": config, "state": packed}, temporary)
    temporary.replace(path)
    runtime.install(packed)
    write(out / "calibration.json", {"configuration": config,
          "fp16_mib": sum(t.numel()*t.element_size() for pair in packed["projections"].values()
                          for t in pair)/2**20})


def test_inputs():
    stream = data.stream("test")
    starts = [round(i*(len(stream)-2048)/23) for i in range(24)]
    prompt_offsets = [a+3*(b-a)//4 for a,b in zip(starts,starts[1:])]
    test_offsets = [offset+1064 for offset in prompt_offsets]
    if any(off+1536 > end for off,end in zip(test_offsets,starts[1:])):
        raise ValueError("Test stream is too short for the disjoint evaluation protocol")
    windows = torch.stack([stream[o:o+1536] for o in test_offsets])
    prompts = torch.stack([stream[o:o+1057] for o in prompt_offsets])
    return windows, prompts, {"first_proposal_offsets": test_offsets, "prompt_offsets": prompt_offsets}


@torch.no_grad()
def first_proposal(runtime, windows):
    result = {}
    for name, enabled in (("baseline",False),("rotation",True)):
        runtime.use_rotations = enabled
        tv, kl = [], []
        for ids in windows:
            outputs = runtime.forward(ids[None].to(runtime.device))
            chunks = {"tv":[], "kl":[]}
            for pos in torch.arange(runtime.first_scored(),len(ids),device=runtime.device).split(128):
                p = runtime.probabilities(outputs["p"][:,pos])[0]
                q = runtime.probabilities(outputs["q"][:,pos])[0]
                chunks["tv"].append((p-q).abs().sum(-1)/2)
                chunks["kl"].append((p*(p.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum(-1))
            tv.append(torch.cat(chunks["tv"]).mean().item())
            kl.append(torch.cat(chunks["kl"]).mean().item())
        result[name] = {"rejection_pct":100*statistics.mean(tv), "kl":statistics.mean(kl),
                        "per_window_tv":tv, "per_window_kl":kl}
        print("first-proposal",name,result[name]["rejection_pct"],flush=True)
    result["rotation_minus_baseline_rejection_pp"] = paired_interval(
        [100*x for x in result["rotation"]["per_window_tv"]],
        [100*x for x in result["baseline"]["per_window_tv"]])
    result["protocol"] = "groupwise teacher-forced diagnostic, quantized past KV, after 256-token warmup"
    return result


def tune(runtime, args, out):
    prompts = data.windows("validation", args.tuning_prompts, 1057)
    report = {"split":"validation", "dataset_model":["wikitext-2",args.model],
              "candidates":args.depths, "output_tokens":args.output_tokens,
              "repeats":args.tuning_repeats, "methods":{},
              "timing_scope":"reference-runtime decode only; not packed-kernel serving throughput"}
    for name, enabled in (("baseline",False),("rotation",True)):
        runtime.use_rotations = enabled
        runtime.generate(prompts[0:1].to(runtime.device), 3, args.depths[0], seed=17)
        samples = {depth:[] for depth in args.depths}
        # Rotate candidate order to reduce systematic warmup/order bias.
        for repeat in range(args.tuning_repeats):
            order = args.depths[repeat % len(args.depths):] + args.depths[:repeat % len(args.depths)]
            for depth in order:
                for index, ids in enumerate(prompts):
                    trial = runtime.generate(ids[None].to(runtime.device), args.output_tokens, depth,
                                             seed=23059+index+1000*repeat)
                    trial.pop("tokens")
                    samples[depth].append(trial)
                print("tune",name,"depth",depth,"repeat",repeat+1,flush=True)
        scores = {depth:statistics.median(t["tokens_per_second"] for t in trials)
                  for depth,trials in samples.items()}
        chosen = max(args.depths,key=lambda d:(scores[d],-d))
        report["methods"][name] = {"selected_depth":chosen,"median_tokens_per_second":scores,
                                    "trials":samples}
        write(out / "selection.json",report)
    return report


def generation_test(runtime, args, prompts, selection):
    result = {}
    for name, enabled, depth in (("target_ar",False,0),
                               ("baseline",False,selection["methods"]["baseline"]["selected_depth"]),
                               ("rotation",True,selection["methods"]["rotation"]["selected_depth"])):
        runtime.use_rotations = enabled
        trials = [runtime.generate(ids[None].to(runtime.device),args.output_tokens,depth,seed=6223+i)
                  for i,ids in enumerate(prompts)]
        rounds = sum(t["rounds"] for t in trials)
        proposed = sum(t["proposed"] for t in trials)
        accepted = sum(t["accepted"] for t in trials)
        result[name] = {"depth":depth,"accepted_per_round":accepted/rounds,
                        "accepted_fraction_of_proposed":accepted/proposed if proposed else None,
                        "median_tokens_per_second":statistics.median(t["tokens_per_second"] for t in trials),
                        "trials":trials}
        print("generation",name,"depth",depth,"accepted/round",accepted/rounds,flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all","calibrate","evaluate"),default="all")
    parser.add_argument("--output",type=Path,default=HERE/"results")
    parser.add_argument("--model",default=MODEL)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--calibration-windows",type=int,default=64)
    parser.add_argument("--tuning-prompts",type=int,default=6)
    parser.add_argument("--tuning-repeats",type=int,default=2)
    parser.add_argument("--output-tokens",type=int,default=90)
    parser.add_argument("--depths",type=int,nargs="+",default=[1,2,4,6,8,12,16])
    args = parser.parse_args()
    if args.model != MODEL:
        parser.error("Cached WikiText token IDs are for Qwen3-1.7B; retokenize before changing the model")
    if any(x < 1 for x in args.depths) or max(args.depths) >= 128 or len(set(args.depths)) != len(args.depths):
        parser.error("Depths must be unique integers in [1,127]")
    if min(args.calibration_windows,args.tuning_prompts,args.tuning_repeats) < 1 or args.output_tokens <= max(args.depths):
        parser.error("Positive sample counts and output-tokens greater than every candidate depth are required")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run this experiment through paper/run.sbatch on a GPU node")
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    config = configuration(args)
    manifest = out/"configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Output directory belongs to a different configuration")
    if args.stage == "evaluate" and not (out/"rotations_fp16.pt").exists():
        raise FileNotFoundError("Run --stage calibrate before --stage evaluate")
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float16,
                                                local_files_only=True).to(args.device)
    versions = {name:p._version for name,p in model.named_parameters()}
    runtime = PaperRuntime(model)
    write(manifest,config)
    calibration(runtime,args,out,config)
    if args.stage != "calibrate":
        selection = tune(runtime,args,out)
        windows,prompts,offsets = test_inputs()
        write(out/"evaluation_protocol.json",{**offsets,"output_tokens":args.output_tokens,
               "draft_lengths":{k:v["selected_depth"] for k,v in selection["methods"].items()}})
        diagnostics = first_proposal(runtime,windows)
        write(out/"first_proposal.json",diagnostics)
        generated = generation_test(runtime,args,prompts,selection)
        write(out/"generation.json",generated)
        with (out/"comparison.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=["method","rejection_pct","depth","accepted_per_round",
                                                  "median_reference_tokens_per_second"])
            writer.writeheader()
            for name in ("baseline","rotation"):
                writer.writerow({"method":name,"rejection_pct":diagnostics[name]["rejection_pct"],
                                 "depth":generated[name]["depth"],
                                 "accepted_per_round":generated[name]["accepted_per_round"],
                                 "median_reference_tokens_per_second":generated[name]["median_tokens_per_second"]})
    if any(p._version != versions[name] for name,p in model.named_parameters()):
        raise RuntimeError("Verifier parameters changed during calibration or evaluation")
    write(out/"completed.json",{"stage":args.stage,"verifier_unchanged":True,"torch":torch.__version__,
                                "device":str(runtime.device),"configuration":config})
    print("completed",out,flush=True)


if __name__ == "__main__":
    main()

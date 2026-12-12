"""Restore full-vocabulary KL training after the five-projection closed-form fit."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "src")]

import torch
from transformers import AutoModelForCausalLM

from distill.runtime import DistillRuntime, TrainableCorrections, train_window
from distill.evaluate import evaluate
from paper.runtime import synchronize
from paper.run import configuration as initialization_configuration, write
from specdec import data
from specdec.paths import MODEL


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def configuration(args):
    config = initialization_configuration(args)
    sources = [HERE/"run.py", HERE/"runtime.py", HERE/"evaluate.py",
               HERE.parent/"repair.py", HERE.parent/"paper/runtime.py", HERE.parent/"paper/run.py"]
    config.update({"schema": 2, "distillation": True,
        "objective": "KL(p_W16KV8 || q_W4KV4), full vocabulary; no TV or CE",
        "trainable": "five projection bases and skew-exponential rotation updates, all layers",
        "optimizer": "Adam, betas=(0.9,0.99)", "learning_rate": args.learning_rate,
        "schedule": "8-step warmup times cosine decay to 0.1 times base learning rate",
        "steps": args.steps, "gradient_clip": 1.0, "loss_scale": args.loss_scale,
        "train_order_seed": 807, "training_batch": "one window per step, six scored 128-token chunks",
        "initialization_sha256": sha256(args.initialization),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources}})
    return config


def initialize(args, out, config):
    path = out/"initial_rotations_fp16.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["configuration"] != config:
            raise ValueError("Initialization configuration differs")
        return saved["state"]
    saved = torch.load(args.initialization, map_location="cpu", weights_only=True)
    if saved["configuration"] != initialization_configuration(args):
        raise ValueError("Closed-form checkpoint must match this model, precision, and calibration setup")
    save(path, {"configuration": config, "state": saved["state"]})
    return saved["state"]


def learning_rate(step, steps, base):
    fraction = (step + 1) / steps
    return base * min(1, (step + 1) / 8) * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)


def train(runtime, args, out, config, initial):
    final = out/"rotations_fp16.pt"
    if final.exists():
        saved = torch.load(final, map_location="cpu", weights_only=True)
        if saved["configuration"] != config or not (out/"training.json").exists():
            raise ValueError("Final checkpoint has no matching completed training report")
        return saved["state"]
    torch.manual_seed(config["fit_seed"])
    runtime.use_rotations = True
    runtime.trainable = TrainableCorrections(initial, runtime.device)
    params = list(runtime.trainable.parameters())
    if any(p.requires_grad for p in runtime.model.parameters()) or any(
            p.requires_grad for p in runtime.draft_layers.parameters()):
        raise AssertionError("Verifier and base draft weights must remain frozen")
    versions = [p._version for p in runtime.draft_layers.parameters()]
    optimizer = torch.optim.Adam(params, lr=args.learning_rate, betas=(0.9,0.99))
    windows = data.windows("train", args.calibration_windows, 1024, seed=479)
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(807)).tolist()
    records, start = [], 0
    resume = out/"training_state.pt"
    if resume.exists():
        saved = torch.load(resume, map_location=runtime.device, weights_only=True)
        if saved["configuration"] != config:
            raise ValueError("Resume configuration differs")
        runtime.trainable.load_state_dict(saved["parameters"])
        optimizer.load_state_dict(saved["optimizer"])
        records, start = saved["records"], saved["step"]
        del saved
    for step in range(start, args.steps):
        synchronize(runtime.device)
        started = time.perf_counter()
        lr = learning_rate(step, args.steps, args.learning_rate)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        index = order[step % len(order)]
        loss = train_window(runtime, windows[index:index+1].to(runtime.device), args.loss_scale)
        for p in params:
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise FloatingPointError("Missing or non-finite correction gradient")
            p.grad.div_(args.loss_scale)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in params):
            raise FloatingPointError("Non-finite correction parameter")
        synchronize(runtime.device)
        record = {"step":step+1, "window":index, "kl":loss, "learning_rate":lr,
                  "gradient_norm":norm, "seconds":time.perf_counter()-started}
        records.append(record)
        write(out/"training_progress.json",records)
        print("train",json.dumps(record),flush=True)
        if (step+1) % 10 == 0 or step+1 == args.steps:
            save(resume,{"configuration":config, "parameters":runtime.trainable.state_dict(),
                         "optimizer":optimizer.state_dict(), "records":records, "step":step+1})
    if versions != [p._version for p in runtime.draft_layers.parameters()]:
        raise AssertionError("Base W4 weights changed during training")
    trained = runtime.trainable.export()
    runtime.trainable = None
    runtime.install(trained)
    errors = {}
    for name,(b,right) in runtime.rotations.items():
        eye = torch.eye(b.shape[-1],device=b.device)
        o = eye + right @ b
        errors[name] = max((b.mT@b-eye).abs().max().item(),(o.mT@o-eye).abs().max().item())
    if max(errors.values()) > 1e-4:
        raise FloatingPointError("Exported correction is not orthogonal after reload")
    write(out/"training.json",{"objective":config["objective"], "steps":records,
          "parameters":sum(p.numel() for p in params), "orthogonality_max_abs":errors,
          "base_draft_unchanged":True})
    save(final,{"configuration":config,"state":trained})
    del optimizer, params
    if runtime.device.type == "cuda":
        torch.cuda.empty_cache()
    return trained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all","train","evaluate"),default="all")
    parser.add_argument("--output",type=Path,default=HERE/"results")
    parser.add_argument("--initialization",type=Path,
                        default=HERE.parent/"paper/results/rotations_fp16.pt")
    parser.add_argument("--model",default=MODEL)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--steps",type=int,default=100)
    parser.add_argument("--learning-rate",type=float,default=1.5e-4)
    parser.add_argument("--loss-scale",type=float,default=128)
    parser.add_argument("--calibration-windows",type=int,default=64)
    parser.add_argument("--tuning-prompts",type=int,default=6)
    parser.add_argument("--tuning-repeats",type=int,default=2)
    parser.add_argument("--output-tokens",type=int,default=90)
    parser.add_argument("--depths",type=int,nargs="+",default=[1,2,4,6,8,12,16])
    args = parser.parse_args()
    if args.model != MODEL:
        parser.error("Cached WikiText token IDs are specific to Qwen3-1.7B")
    if min(args.steps,args.calibration_windows,args.tuning_prompts,args.tuning_repeats) < 1:
        parser.error("Sample and step counts must be positive")
    if not (math.isfinite(args.learning_rate) and args.learning_rate > 0 and
            math.isfinite(args.loss_scale) and args.loss_scale > 0):
        parser.error("Learning rate and loss scale must be finite and positive")
    if (min(args.depths) < 1 or max(args.depths) >= 128 or len(set(args.depths)) != len(args.depths)
            or args.output_tokens <= max(8,max(args.depths))):
        parser.error("Unique depths in [1,127] required; output length must exceed all depths and 8")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; submit distill/run.sbatch")
    config = configuration(args)
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    manifest = out/"configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Output configuration differs; use a fresh output directory")
    if args.stage == "evaluate" and not (out/"rotations_fp16.pt").exists():
        raise FileNotFoundError("Train the distilled checkpoint before evaluation")
    write(manifest,config)
    initial = initialize(args,out,config)
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float16,
                                               local_files_only=True).to(args.device)
    versions = {n:p._version for n,p in model.named_parameters()}
    runtime = DistillRuntime(model)
    trained = train(runtime,args,out,config,initial)
    if args.stage != "train":
        evaluate(runtime,args,out,initial,trained)
    if any(p._version != versions[n] for n,p in model.named_parameters()):
        raise AssertionError("Verifier parameters changed")
    write(out/"completed.json",{"stage":args.stage,"verifier_unchanged":True,"configuration":config})
    print("completed",out,flush=True)


if __name__ == "__main__":
    main()

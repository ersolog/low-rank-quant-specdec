"""Latency breakdown per speculative round with the canonical rotation checkpoints.

Runtime: the collaborators' PyTorch reference speculative decoder (SpecDec snapshot,
experiments/draft_rotation_repair/paper/runtime.py PaperRuntime), with the CUDA-event timing of
figures/scripts/fig_runtime_timing.py (Figure C; TimedRuntime and Recorder are imported unchanged).
This is a correctness/reference runtime with dequantized INT4 weights, not QuantSpec's kernels.

Two changes make the runtime run the canonical trained models (canonical-setup.md section 6):
  1. Draft weights. PaperRuntime rounds the draft weights with specdec.quant.quantize_weight
     (asymmetric RTN with a range-shrink search). We replace all seven linear maps of every draft
     layer with the train run's saved W4 (--draft-weights w4_<tag>.pt, {"<layer>.<proj>": fp16
     (d_out, d_in)}), for every method, No rotation included. --draft-weights rtn computes
     lowrank_rot.quant_w4(W_fp32, "rtn_asym") instead (plain min-max RTN, group 128; smoke tests).
     The verifier is not touched.
  2. Rotations. A checkpoint (lowrank_rot.py --save-corr) maps "<layer>.<proj>" to (B, O), the
     rotation y <- y + (y B)(O - I) B^T. It is installed with PaperRuntime.install (layer-stacked
     B and O, as in canonical-setup.md). install re-orthonormalizes B and O with a positive-diagonal
     QR; for an orthonormal B and orthogonal O that returns them unchanged up to rounding, and the
     largest deviation of the installed (b, (o - I) b^T) from the exact (B, (O - I) B^T) is recorded.

Prompts come from make_prompts.py: {"contexts": {"<L>": [{"id", "start", "end", "seed", "ids"}]}}.
Decode order: per repeat and mode, prompts in order; per prompt the method order is rotated by the
prompt position plus the repeat (methods interleaved in time); depths inside.

Modes (same seed, so the same tokens and rounds in every mode; see fig_runtime_timing.py):
  phases  chain of events at the phase boundaries of each round -> draft, verify, KV, reject, other
  nested  events around each rotation hook and KV read -> rotation time
  rounds  round-start events only -> round time without component events (overhead check)
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import time
import types
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from fig_runtime_timing import Recorder, TimedRuntime, sha256
from paper.runtime import PROJECTIONS, PaperRuntime
from specdec.paths import MODEL
from lowrank_rot import quant_w4

METHODS = ("no_rotation", "step1", "steps12")
MODES = ("phases", "nested", "rounds")
LINEARS = (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj")))


class CanonicalRuntime(TimedRuntime):
    """TimedRuntime with the canonical draft weights and (B, O) rotations."""

    def __init__(self, model, recorder, source_weights, draft_weights=None):
        super().__init__(model, recorder)
        replaced = 0
        with torch.no_grad():
            for i, layer in enumerate(self.draft_layers):
                for parent_name, names in LINEARS:
                    parent = getattr(layer, parent_name)
                    for name in names:
                        key = f"{i}.{name}"
                        module = getattr(parent, name)
                        if not isinstance(module, torch.nn.Linear):
                            raise TypeError(f"draft {key} is not a Linear")
                        if draft_weights is not None:
                            w = draft_weights[key].to(self.device, torch.float16)
                        else:
                            w = quant_w4(source_weights[key].to(self.device), "rtn_asym").to(torch.float16)
                        if w.shape != module.weight.shape:
                            raise ValueError(f"draft weight shape mismatch at {key}")
                        module.weight.copy_(w)
                        replaced += 1
        if replaced != 7 * len(self.draft_layers):
            raise AssertionError("expected seven linear maps per draft layer")
        self.replaced = replaced

    def install_corr(self, corr):
        """PaperRuntime.install with layer-stacked (B, O); returns the rotations and the largest
        deviation from the exact (B, (O - I) B^T)."""
        n = len(self.draft_layers)
        expected = {f"{i}.{name}" for i in range(n) for name in PROJECTIONS}
        if set(corr) != expected:
            raise ValueError(f"checkpoint keys differ from the 5 x {n} projections: "
                             f"missing {sorted(expected - set(corr))[:5]}, extra {sorted(set(corr) - expected)[:5]}")
        stacked = {p: (torch.stack([corr[f"{i}.{p}"][0] for i in range(n)]).float(),
                       torch.stack([corr[f"{i}.{p}"][1] for i in range(n)]).float()) for p in PROJECTIONS}
        self.install({"projections": stacked})
        deviation = 0.0
        for p, (b, o) in stacked.items():
            b, o = b.to(self.device), o.to(self.device)
            right = (o - torch.eye(o.shape[-1], device=self.device)) @ b.mT
            got_b, got_right = self.rotations[p]
            deviation = max(deviation, (got_b - b).abs().max().item(), (got_right - right).abs().max().item())
        return self.rotations, deviation


def source_weights_fp32(device):
    """FP32 copies of every decoder-layer linear weight, from the checkpoint's own dtype (bf16):
    the weights lowrank_rot quantizes (it loads the model with dtype=float32)."""
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True)
    out = {}
    for i, layer in enumerate(model.model.layers):
        for parent_name, names in LINEARS:
            for name in names:
                out[f"{i}.{name}"] = getattr(getattr(layer, parent_name), name).weight.data.clone()
    del model
    return out


def load_corr(path):
    corr = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(corr, dict) or not all(isinstance(v, (tuple, list)) and len(v) == 2 for v in corr.values()):
        raise ValueError(f"{path}: expected {{'<layer>.<proj>': (B, O)}}")
    return corr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--prompt-ids", nargs="+", default=None, help="subset of prompt ids (default: all)")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--repeats", type=int, default=2, help="phases-mode repeats")
    parser.add_argument("--nested-repeats", type=int, default=1)
    parser.add_argument("--rounds-repeats", type=int, default=2)
    parser.add_argument("--output-tokens", type=int, default=90)
    parser.add_argument("--warmup-tokens", type=int, default=24)
    parser.add_argument("--step1", type=Path, required=True)
    parser.add_argument("--steps12", type=Path, required=True)
    parser.add_argument("--draft-weights", required=True, help="w4_<tag>.pt of the train run, or 'rtn' (smoke tests)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool", type=int, default=120000)
    parser.add_argument("--reference-prompts", type=int, default=3,
                        help="host-speed reference: No rotation, depth 2, rounds mode, first prompts of the "
                             "reference context; at the start and at the end of the job")
    parser.add_argument("--reference-context", type=int, default=None, help="default: smallest context in the file")
    parser.add_argument("--smoke", action="store_true", help="first prompt, one repeat of each mode")
    parser.add_argument("--equivalence", action="store_true",
                        help="check that the timed decoder reproduces PaperRuntime.step/generate tokens")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device("cuda")
    spec = json.loads(args.prompt_file.read_text())
    contexts = spec["contexts"]
    entries = contexts[str(args.context)]
    if args.prompt_ids:
        by_id = {e["id"]: e for e in entries}
        entries = [by_id[str(i)] for i in args.prompt_ids]
    if args.smoke:
        entries = entries[:1]

    def tensors(items, length):
        out = []
        for e in items:
            ids = torch.tensor(e["ids"], dtype=torch.long)
            if ids.numel() != length:
                raise ValueError(f"prompt {e['id']} has {ids.numel()} tokens, not {length}")
            out.append((e["id"], ids, e["seed"]))
        return out
    prompts = tensors(entries, args.context)
    ref_context = args.reference_context or min(map(int, contexts))
    reference = tensors(contexts[str(ref_context)][:args.reference_prompts], ref_context)
    repeats = {"phases": args.repeats, "nested": args.nested_repeats, "rounds": args.rounds_repeats}
    if args.smoke:
        repeats = {m: 1 for m in MODES}

    corr = {"step1": load_corr(args.step1), "steps12": load_corr(args.steps12)}
    rtn = args.draft_weights == "rtn"
    draft_weights = None if rtn else torch.load(args.draft_weights, map_location="cpu", weights_only=True)
    source = source_weights_fp32(device) if rtn else None
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True).to(device)
    versions = {n: p._version for n, p in model.named_parameters()}
    recorder = Recorder(args.pool)
    runtime = CanonicalRuntime(model, recorder, source, draft_weights)
    del source, draft_weights
    installed, deviation = {"no_rotation": None}, {}
    for method in ("step1", "steps12"):
        installed[method], deviation[method] = runtime.install_corr(corr[method])
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"context": args.context, "prompts": [{k: e[k] for k in ("id", "start", "end", "seed") if k in e} for e in entries],
            "prompt_file": str(args.prompt_file), "prompt_file_sha256": sha256(args.prompt_file),
            "depths": args.depths, "repeats": repeats, "output_tokens": args.output_tokens,
            "reference_context": ref_context, "reference_prompts": [p for p, _, _ in reference], "methods": list(METHODS),
            "step1": str(args.step1), "step1_sha256": sha256(args.step1),
            "steps12": str(args.steps12), "steps12_sha256": sha256(args.steps12),
            "draft_weights": "lowrank_rot.quant_w4 rtn_asym g128 (computed)" if rtn else str(args.draft_weights),
            "draft_weights_sha256": None if rtn else sha256(Path(args.draft_weights)),
            "draft_linears_replaced": runtime.replaced, "install_max_abs_deviation": deviation,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device), "host": socket.gethostname(),
            "python": platform.python_version(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "smoke": args.smoke}
    (args.output / f"meta_ctx{args.context}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("meta", json.dumps({k: meta[k] for k in ("gpu", "host", "draft_weights", "install_max_abs_deviation")}), flush=True)
    out_path = args.output / f"decodes_ctx{args.context}.jsonl"
    done = set()
    if out_path.exists():   # requeued job: keep complete lines, skip their decodes
        good = []
        for line in out_path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            good.append(line)
            done.add((r["repeat"], r["mode"], r["method"], r["depth"], r["prompt_id"]))
        out_path.write_text("".join(l + "\n" for l in good))

    def use(method):
        runtime.use_rotations = installed[method] is not None
        if installed[method] is not None:
            runtime.rotations = installed[method]

    for method in METHODS:            # warm-up: every method, depth and mode, short decode
        use(method)
        for depth in args.depths:
            for mode in MODES:
                runtime.generate(prompts[0][1][None].to(device), args.warmup_tokens, depth, seed=17, mode=mode)
    print("warmup done", flush=True)
    if args.equivalence:
        checks = {}
        pid, ids, seed = prompts[0]
        ids = ids[None].to(device)
        for method in METHODS:
            use(method)
            for depth in args.depths:
                recorder.reset("rounds")
                runtime.step = types.MethodType(PaperRuntime.step, runtime)
                original = PaperRuntime.generate(runtime, ids, args.output_tokens, depth, seed=seed)
                del runtime.step
                timed = [runtime.generate(ids, args.output_tokens, depth, seed=seed, mode=m)["tokens"] for m in MODES]
                checks[f"{method}_depth{depth}"] = {"same_tokens": all(t == original["tokens"] for t in timed),
                                                    "rounds": original["rounds"], "accepted": original["accepted"]}
        (args.output / f"equivalence_ctx{args.context}.json").write_text(json.dumps(checks, indent=2) + "\n")
        print("equivalence", checks, flush=True)
        if not all(c["same_tokens"] for c in checks.values()):
            raise AssertionError("Timed runtime changed the generated tokens")

    def record(result, **fields):
        tokens = result.pop("tokens")
        return {"context": args.context, "host": meta["host"], "slurm_job_id": meta["slurm_job_id"],
                "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
                "tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                "tokens": tokens, **fields, **result}

    def run_reference(phase):
        use("no_rotation")
        with (args.output / f"reference_ctx{args.context}.jsonl").open("a") as sink:
            for pid, ids, seed in reference:
                result = runtime.generate(ids[None].to(device), args.output_tokens, 2, seed=seed)
                sink.write(json.dumps(record(result, reference_phase=phase, mode="reference", method="no_rotation",
                                             depth=2, prompt_id=pid, seed=seed, reference_context=ref_context)) + "\n")

    run_reference("start")
    with out_path.open("a") as sink:
        for repeat in range(max(repeats.values())):
            modes = MODES[repeat % 3:] + MODES[:repeat % 3]
            for mode in modes:
                if repeat >= repeats[mode]:
                    continue
                for k, (pid, ids, seed) in enumerate(prompts):
                    shift = (k + repeat) % 3
                    for method in METHODS[shift:] + METHODS[:shift]:
                        use(method)
                        for depth in args.depths:
                            if (repeat, mode, method, depth, pid) in done:
                                continue
                            result = runtime.generate(ids[None].to(device), args.output_tokens, depth, seed=seed, mode=mode)
                            sink.write(json.dumps(record(result, repeat=repeat, mode=mode, method=method,
                                                         depth=depth, prompt_id=pid, seed=seed)) + "\n")
                            sink.flush()
                print("done", repeat, mode, time.strftime("%H:%M:%S"), flush=True)
    run_reference("end")
    if any(p._version != versions[n] for n, p in model.named_parameters()):
        raise AssertionError("Verifier parameters changed")
    (args.output / f"completed_ctx{args.context}.json").write_text(json.dumps(
        {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "events_pool_grown": recorder.grown, "max_memory_gib": torch.cuda.max_memory_allocated() / 2**30},
        indent=2) + "\n")
    print("completed", flush=True)


if __name__ == "__main__":
    main()

"""Reference-runtime tokens/s vs. draft length, canonical protocol of aakv-fair-campaign-20261202.

canonical-setup.md sections 6 and 7:
  * PaperRuntime (FP16, W16KV8 verifier, PyTorch reference runtime with dequantized INT4
    weights; not QuantSpec's kernels). Rotation hooks are timed as part of the draft.
  * Each draft's 4-bit weights come from the train run's saved W4 file (or, for RTN only,
    from lowrank-rotations' deterministic `quant_w4(W, "rtn_asym")` on FP32-loaded weights;
    W4 hashes as canonical-setup.md v2 are recorded for every draft); rotations from its
    corr_*.pt, installed as in the canonical `load_draft`.
  * Prompts: the canonical test prompts (last P tokens of blocks of test windows), checked
    against the SHA-256 values of checks/canonical-windows.json; seed from the same file.
  * 90 new tokens, temperature 1, no EOS stop, prefill excluded from the time.
  * One 24-token warm-up decode per (method, draft length) before timing.
  * One decode per (prompt, draft length, method); methods interleaved per prompt with the
    order rotated by the prompt index; draft length 0 (verifier alone) once per prompt.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "src")]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from distill.evaluate import diagnostic
from paper.run import write
from paper.runtime import PROJECTIONS, PaperRuntime
from specdec.paths import MODEL


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def token_sha(ids):
    return hashlib.sha256(ids.to(torch.int64).numpy().tobytes()).hexdigest()


def linears(runtime):
    """{"<layer>.<name>": draft Linear} for the 7 linear types of every draft layer."""
    found = {}
    for i, layer in enumerate(runtime.draft_layers):
        for parent in (layer.self_attn, layer.mlp):
            for name, module in parent.named_children():
                if isinstance(module, torch.nn.Linear):
                    found[f"{i}.{name}"] = module
    if len(found) != 7 * len(runtime.draft_layers):
        raise ValueError(f"Expected 7 linear maps per layer, found {len(found)}")
    return found


def w4_hash(weights):
    """canonical-setup.md v2: SHA-256 over w4[k] viewed as int16, keys sorted by (layer, name)."""
    h = hashlib.sha256()
    for k in sorted(weights, key=lambda k: (int(k.split(".")[0]), k.split(".")[1])):
        h.update(weights[k].detach().cpu().contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()


def rtn_from_fp32(keys, quant_w4, device):
    """lowrank_rot.quant_w4(W, "rtn_asym").half() on weights loaded in FP32, as lowrank_rot.py does."""
    fp32 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True)
    weights = {}
    with torch.no_grad():
        for k in keys:
            layer, name = k.split(".")
            block = fp32.model.layers[int(layer)]
            parent = block.mlp if hasattr(block.mlp, name) else block.self_attn
            weights[k] = quant_w4(getattr(parent, name).weight.to(device), "rtn_asym").half()
    del fp32
    return weights


def build_draft(runtime, spec, rtn):
    """Return ({key: fp16 W4 on GPU}, metadata). spec = <w4.pt> or rtn_asym."""
    modules = linears(runtime)
    if spec == "rtn_asym":
        return rtn, {"source": "lowrank_rot.quant_w4(W, 'rtn_asym').half() on FP32-loaded weights",
                     "w4_sha256": w4_hash(rtn)}
    w4 = torch.load(spec, map_location="cpu", weights_only=True)
    if set(w4) != set(modules):
        raise ValueError(f"{spec}: keys do not match the 196 draft linear maps")
    weights = {}
    for k, module in modules.items():
        w = w4[k]
        if w.dtype != torch.float16 or w.shape != module.weight.shape:
            raise ValueError(f"{spec}: {k} has {w.dtype} {tuple(w.shape)}")
        weights[k] = w.to(module.weight.device)
    differ = sum(int(not torch.equal(weights[k], rtn[k])) for k in modules)
    return weights, {"source": "W4 file", "path": spec, "sha256": sha256(spec), "w4_sha256": w4_hash(weights),
                     "modules_differing_from_rtn_asym": differ}


def load_corr(path, layers):
    c = torch.load(path, map_location="cpu", weights_only=True)
    expected = {f"{i}.{p}" for i in range(layers) for p in PROJECTIONS}
    if set(c) != expected:
        raise ValueError(f"{path}: expected the 140 keys <layer>.<proj>")
    # As canonical-setup.md load_draft. install() applies positive QR to B and O; for an
    # orthonormal B and an orthogonal O that returns them unchanged.
    return {"projections": {p: (torch.stack([c[f"{i}.{p}"][0] for i in range(layers)]),
                                torch.stack([c[f"{i}.{p}"][1] for i in range(layers)])) for p in PROJECTIONS}}


def canonical_prompts(windows_json, test_text, length, tokenizer):
    spec = json.loads(Path(windows_json).read_text())["prompts"][str(length)]
    stream = tokenizer(open(test_text).read(), return_tensors="pt").input_ids[0]
    prompts = []
    for item in spec["items"]:
        ids = stream[item["start"]:item["end"]]
        if len(ids) != length or token_sha(ids) != item["sha256_int64"]:
            raise ValueError(f"Prompt {item['index']} does not match canonical-windows.json")
        prompts.append((item["index"], item["seed"], ids))
    return prompts, {"length": length, "count": len(prompts), "windows_json": str(windows_json),
                     "windows_json_sha256": sha256(windows_json), "test_text": str(test_text),
                     "test_text_sha256": sha256(test_text), "all_sha256_match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", action="append", required=True, help="name=<w4.pt> or name=rtn_asym")
    parser.add_argument("--method", action="append", required=True,
                        help="label=<draft name>:none or label=<draft name>:<corr.pt> (plot order)")
    parser.add_argument("--lowrank", type=Path, required=True, help="lowrank-rotations checkout (quant_w4)")
    parser.add_argument("--windows-json", type=Path, required=True, help="checks/canonical-windows.json")
    parser.add_argument("--test-text", type=Path, required=True, help="lowrank-rotations data/wikitext2_test.txt")
    parser.add_argument("--prompt-length", type=int, default=929)
    parser.add_argument("--limit-prompts", type=int, help="smoke test: first n prompts only")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16])
    parser.add_argument("--output-tokens", type=int, default=90)
    parser.add_argument("--warmup-tokens", type=int, default=24)
    parser.add_argument("--autoregressive", action="store_true", help="also time draft length 0 once per prompt")
    parser.add_argument("--check-windows", type=int, default=0,
                        help="first n test windows (1,024 tokens) for a PaperRuntime first-proposal check per method")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="continue an unfinished run with the same settings from its output file")
    args = parser.parse_args()
    if min(args.depths) < 1 or args.output_tokens <= max(args.depths):
        parser.error("depths >= 1 and output tokens above every depth")

    sys.path.insert(0, str(args.lowrank / "scripts"))
    import lowrank_rot

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True).to("cuda")
    runtime = PaperRuntime(model)
    layers = len(runtime.layers)
    modules = linears(runtime)
    rtn = rtn_from_fp32(list(modules), lowrank_rot.quant_w4, runtime.device)
    drafts, draft_meta = {}, {}
    for item in args.draft:
        name, _, spec = item.partition("=")
        drafts[name], draft_meta[name] = build_draft(runtime, spec, rtn)
        print("draft", name, draft_meta[name], flush=True)
    methods, corr_meta, states = [], {}, {}
    for item in args.method:
        label, _, rest = item.partition("=")
        draft, _, corr = rest.partition(":")
        if draft not in drafts or not corr or label in states:
            parser.error(f"--method {item}")
        states[label] = None if corr == "none" else load_corr(corr, layers)
        corr_meta[label] = {"draft": draft, "rotations": None if corr == "none" else
                            {"path": corr, "sha256": sha256(corr)}}
        methods.append((label, draft))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts, prompt_meta = canonical_prompts(args.windows_json, args.test_text, args.prompt_length, tokenizer)
    if args.limit_prompts:
        prompts = prompts[:args.limit_prompts]
        prompt_meta["count"] = len(prompts)

    current = {"draft": None}

    def use(label, draft):
        if current["draft"] != draft:
            with torch.no_grad():
                for k, module in modules.items():
                    module.weight.copy_(drafts[draft][k])
            current["draft"] = draft
        runtime.use_rotations = states[label] is not None
        if runtime.use_rotations:
            runtime.install(states[label])

    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    result = {"protocol": "canonical-setup.md v1 sections 6-7", "methods": corr_meta,
              "method_order": [m for m, _ in methods], "drafts": draft_meta, "prompts": prompt_meta,
              "depths": args.depths, "output_tokens": args.output_tokens, "warmup_tokens": args.warmup_tokens,
              "temperature": 1.0,
              "runtime": "SpecDec PaperRuntime (PyTorch reference, dequantized INT4 draft, W16KV8 verifier); not QuantSpec",
              "environment": {"host": socket.gethostname(), "device": torch.cuda.get_device_name(), "nvidia_smi": gpu,
                              "torch": torch.__version__, "cuda": torch.version.cuda,
                              "python": platform.python_version(),
                              "specdec_commit": git("-C", str(ROOT), "rev-parse", "HEAD"),
                              "lowrank_commit": git("-C", str(args.lowrank), "rev-parse", "HEAD"),
                              "slurm_job": os.environ.get("SLURM_JOB_ID")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.check_windows:
        stream = tokenizer(open(args.test_text).read(), return_tensors="pt").input_ids[0]
        windows = torch.stack([stream[1024 * i:1024 * (i + 1)] for i in range(args.check_windows)])
        result["check"] = {"windows": f"first {args.check_windows} canonical test windows x 1024"}
        for label, draft in methods:
            use(label, draft)
            d = diagnostic(runtime, windows)
            result["check"][label] = {"rejection_pct": d["rejection_pct"], "kl": d["kl"]}
            print("check", label, d["rejection_pct"], d["kl"], flush=True)
        write(args.output, result)

    warm = prompts[0][2][None].to(runtime.device)
    if args.autoregressive:
        runtime.use_rotations = False
        runtime.generate(warm, args.warmup_tokens, 0, seed=17)
    for label, draft in methods:
        use(label, draft)
        for depth in args.depths:
            runtime.generate(warm, args.warmup_tokens, depth, seed=17)
    print("warm-up done", flush=True)

    labels = [m for m, _ in methods]
    trials = {label: {d: [] for d in args.depths} for label in labels}
    autoregressive, done = [], 0
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text())
        for key in ("methods", "method_order", "drafts", "prompts", "depths", "output_tokens"):
            if previous[key] != json.loads(json.dumps(result[key])):
                raise ValueError(f"--resume: {key} differs from the unfinished run")
        done = previous.get("prompts_done", 0)
        trials = {label: {d: previous["trials"][label][str(d)] for d in args.depths} for label in labels}
        autoregressive = previous["autoregressive"]
        result["resumed"] = previous.get("resumed", []) + [{"after_prompts": done,
                                                            "environment": result["environment"]}]
        result["environment"] = previous["environment"]
        print("resume after", done, "prompts", flush=True)
    for n, (index, seed, ids) in enumerate(prompts):
        if n < done:
            continue
        x = ids[None].to(runtime.device)
        if args.autoregressive:
            runtime.use_rotations = False
            t = runtime.generate(x, args.output_tokens, 0, seed=seed)
            t.update(prompt=index, seed=seed)
            t.pop("round_log")
            autoregressive.append(t)
        rotated = methods[n % len(methods):] + methods[:n % len(methods)]
        for depth in args.depths:
            for label, draft in rotated:
                use(label, draft)
                t = runtime.generate(x, args.output_tokens, depth, seed=seed)
                t.update(prompt=index, seed=seed)
                trials[label][depth].append(t)
        print("prompt", index, " ".join(f"{label}:{trials[label][8][-1]['tokens_per_second']:.1f}"
                                        for label in labels if 8 in trials[label]), flush=True)
        result.update(trials=trials, autoregressive=autoregressive, prompts_done=n + 1)
        write(args.output, result)

    result["median_tokens_per_second"] = {
        label: {d: statistics.median(t["tokens_per_second"] for t in trials[label][d]) for d in args.depths}
        for label in labels}
    if autoregressive:
        result["autoregressive_median_tokens_per_second"] = statistics.median(
            t["tokens_per_second"] for t in autoregressive)
    write(args.output, result)
    for label in labels:
        print("median", label, {d: round(v, 2) for d, v in result["median_tokens_per_second"][label].items()},
              flush=True)


if __name__ == "__main__":
    main()

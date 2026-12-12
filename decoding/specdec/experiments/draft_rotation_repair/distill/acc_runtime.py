"""Acceptance vs. draft position in the collaborators' PaperRuntime with the canonical trained draft (aakv-fair-acc-20261202).

Canonical setup v1 (aakv-fair-campaign-20261202/canonical-setup.md), sections 6 and 7:
- FP16 Qwen3-1.7B, W16KV8 verifier, PaperRuntime (PyTorch reference runtime, dequantized INT4; not QuantSpec's kernels).
- Draft weights replaced by the train run's W4 (--w4 w4_<tag>.pt), or, for the RTN draft before a w4 file exists,
  computed here with lowrank_rot.quant_w4(W, "rtn_asym") on the FP32 weights, exactly as lowrank_rot.py builds them
  (--rtn-asym --arq-scripts DIR). The runtime's own clip-search RTN weights are never used.
- Rotations: no rotation, then each --corr LABEL=PATH (corr_<tag>_step1.pt, corr_<tag>.pt) through load_draft below.
- Prompts: the 32 prompts of 929 tokens, prompt j = test tokens [1024(j+1) - 929, 1024(j+1)), seed 6223 + j,
  SHA-256 checked against canonical-windows.json. 90 new tokens, temperature 1, draft length 8, one decode each.
- Warm-up: one 24-token decode per method. Methods interleaved per prompt, order rotated by the prompt index.
- --diagnostic: distill/evaluate.py diagnostic (first-proposal rejection, positions 256..1023) on the 32 test windows.
Per round it stores [accepted prefix length L, draft length used] (PaperRuntime.generate round_log).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "src")]

import torch
from transformers import AutoModelForCausalLM

from distill.evaluate import diagnostic
from paper.runtime import PaperRuntime
from specdec import data
from specdec.paths import MODEL

PROJ = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_tokens(t):
    return hashlib.sha256(t.to(torch.int64).numpy().tobytes()).hexdigest()


def load_draft(runtime, w4, corr_path=None):
    """canonical-setup.md section 6 load_draft, with w4 passed as the loaded dict."""
    n = 0
    with torch.no_grad():
        for L, layer in enumerate(runtime.draft_layers):
            for parent in (layer.self_attn, layer.mlp):
                for name, mod in parent.named_children():
                    if isinstance(mod, torch.nn.Linear):
                        w = w4[f"{L}.{name}"]; assert w.dtype == torch.float16 and w.shape == mod.weight.shape
                        mod.weight.copy_(w.to(mod.weight.device)); n += 1
    assert n == len(w4) == 7 * len(runtime.draft_layers)
    runtime.use_rotations = corr_path is not None
    if corr_path is not None:
        c = torch.load(corr_path, map_location="cpu"); nl = len(runtime.draft_layers)
        runtime.install({"projections": {p: (torch.stack([c[f"{i}.{p}"][0] for i in range(nl)]),
                                             torch.stack([c[f"{i}.{p}"][1] for i in range(nl)])) for p in PROJ}})


def rtn_asym_w4(arq_scripts):
    """W4 of lowrank_rot.py --wq rtn_asym: quant_w4 on the FP32 weights on the GPU, stored as float16."""
    sys.path.insert(0, str(arq_scripts))
    import lowrank_rot
    m32 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).cuda()
    w4 = {}
    with torch.no_grad():
        for L, layer in enumerate(m32.model.layers):
            for parent in (layer.self_attn, layer.mlp):
                for name, mod in parent.named_children():
                    if isinstance(mod, torch.nn.Linear):
                        w4[f"{L}.{name}"] = lowrank_rot.quant_w4(mod.weight.data, "rtn_asym").to(torch.float16).cpu()
    del m32; torch.cuda.empty_cache()
    return w4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--w4", type=Path, help="w4_<tag>.pt from the train run")
    src.add_argument("--rtn-asym", action="store_true", help="compute lowrank_rot rtn_asym W4 here (needs --arq-scripts)")
    ap.add_argument("--arq-scripts", type=Path, help="lowrank-rotations/scripts of arq-kv-spec 6109ab7")
    ap.add_argument("--save-w4", type=Path, help="with --rtn-asym: also save the computed W4 dict here")
    ap.add_argument("--draft", required=True, help="label for the draft weights, e.g. rtn or gptq")
    ap.add_argument("--corr", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--windows-json", type=Path, required=True, help="canonical-windows.json")
    ap.add_argument("--prompts", type=int, default=32, help="first N prompts of 929 tokens (smoke tests use fewer)")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--output-tokens", type=int, default=90)
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.rtn_asym and a.arq_scripts is None:
        ap.error("--rtn-asym needs --arq-scripts")

    canon = json.load(open(a.windows_json))
    stream = data.stream("test")
    assert sha_tokens(stream[:32768]) == canon["windows"]["test"]["sha256_int64"], "test stream differs from canonical"
    items = canon["prompts"]["929"]["items"][:a.prompts]
    prompts = []
    for it in items:
        ids = stream[it["start"]:it["end"]]
        assert len(ids) == 929 and sha_tokens(ids) == it["sha256_int64"], f"prompt {it['index']} differs"
        prompts.append((it["index"], it["seed"], ids))
    windows = stream[:32768].reshape(32, 1024)

    w4 = torch.load(a.w4, map_location="cpu") if a.w4 else rtn_asym_w4(a.arq_scripts)
    if a.save_w4 and a.rtn_asym:
        torch.save(w4, a.save_w4)
    keys = sorted(w4, key=lambda k: (int(k.split(".")[0]), k.split(".", 1)[1]))      # canonical-setup section 6 W4 hash
    w4_hash = hashlib.sha256(b"".join(w4[k].contiguous().view(torch.int16).numpy().tobytes() for k in keys)).hexdigest()

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True).to("cuda")
    runtime = PaperRuntime(model)
    methods = [("none", None)] + [tuple(c.split("=", 1)) for c in a.corr]
    rotations = {}
    for label, path in methods:            # install once per method, then swap the installed tensors per prompt
        load_draft(runtime, w4, path)
        rotations[label] = (runtime.use_rotations, dict(runtime.rotations))

    def use(label):
        runtime.use_rotations, runtime.rotations = rotations[label]

    res = {"draft": a.draft, "w4": str(a.w4) if a.w4 else "rtn_asym computed (lowrank_rot.quant_w4, FP32 weights)",
           "w4_file_sha256": sha_file(a.w4) if a.w4 else (sha_file(a.save_w4) if a.save_w4 else None),
           "w4_tensor_sha256": w4_hash,
           "checkpoints": {lab: {"path": p, "sha256": sha_file(p)} for lab, p in methods if p},
           "depth": a.depth, "output_tokens": a.output_tokens, "prompt_length": 929,
           "prompts": [{"index": i, "seed": s} for i, s, _ in prompts],
           "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "model_commit": getattr(model.config, "_commit_hash", None), "runs": {}}
    if a.diagnostic:
        res["diagnostic"] = {}
        for label, _ in methods:
            use(label)
            d = diagnostic(runtime, windows)
            res["diagnostic"][label] = d
            print("diagnostic", a.draft, label, d["rejection_pct"], d["kl"], flush=True)
    for label, _ in methods:               # warm-up: one 24-token decode per method
        use(label)
        runtime.generate(prompts[0][2][None].to(runtime.device), 24, a.depth, seed=17)
    trials = {label: [None] * len(prompts) for label, _ in methods}
    t0 = time.time()
    for pi, (idx, seed, ids) in enumerate(prompts):
        order = methods[pi % len(methods):] + methods[:pi % len(methods)]
        for label, _ in order:
            use(label)
            r = runtime.generate(ids[None].to(runtime.device), a.output_tokens, a.depth, seed=seed)
            assert sum(x for x, _ in r["round_log"]) == r["accepted"] and len(r["round_log"]) == r["rounds"]
            trials[label][pi] = {k: r[k] for k in ("tokens", "accepted", "proposed", "rounds", "decode_seconds",
                                                    "tokens_per_second", "round_log", "cache_flushes")}
        print("prompt", idx, {l: trials[l][pi]["accepted"] / trials[l][pi]["rounds"] for l, _ in methods}, flush=True)
    for label, _ in methods:
        t = trials[label]
        rounds = [x for tr in t for x in tr["round_log"]]
        acc = [sum(L >= j for L, _ in rounds) / len(rounds) for j in range(1, a.depth + 1)]
        full = [x for x in rounds if x[1] == a.depth]
        res["runs"][label] = {"trials": t, "rounds": len(rounds), "acceptance": acc,
                              "mean_accepted": sum(L for L, _ in rounds) / len(rounds),
                              "shortened_rounds": len(rounds) - len(full),
                              "acceptance_full_length": [sum(L >= j for L, _ in full) / len(full) for j in range(1, a.depth + 1)]}
        print(a.draft, label, "rounds", len(rounds), "E[L]", round(res["runs"][label]["mean_accepted"], 4),
              "Acc", [round(x, 3) for x in acc], flush=True)
    res["decode_wall_seconds"] = round(time.time() - t0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res) + "\n")
    tmp.replace(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()

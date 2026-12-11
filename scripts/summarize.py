"""Collect every result into results/SUMMARY.md and compare the headline numbers with the ones in our report and poster.

  python scripts/summarize.py [results/lowrank] [--no-check]
"""
import glob, json, os, sys

RES = next((a for a in sys.argv[1:] if not a.startswith("--")), os.environ.get("LOWRANK_RESULTS", "results/lowrank"))
CHECK = "--no-check" not in sys.argv
# Reported numbers (RTX 4090 / RTX 6000 Ada, torch 2.8). The lr 1.5e-5 runs reproduce to ~1e-3 across GPUs; tolerance 0.02 pt.
EXPECTED = {
    ("rtn_asym", "w16", "no_rotation"): 10.443, ("rtn_asym", "w16", "step1"): 6.601, ("rtn_asym", "w16", "steps1+2"): 6.420,
    ("rtn_asym", "w8", "no_rotation"): 10.465, ("rtn_asym", "w8", "step1"): 6.602, ("rtn_asym", "w8", "steps1+2"): 6.398,
    ("gptq", "w16", "no_rotation"): 6.344, ("gptq", "w16", "steps1+2"): 6.008,
    ("gptq", "w8", "no_rotation"): 6.378, ("gptq", "w8", "steps1+2"): 6.009,
}
TOL = 0.02
# GPTQ itself is GPU-sensitive (Cholesky + sequential rounding): on an RTX 6000 Ada the uncorrected GPTQ draft gives
# 6.299 (W16KV8) vs 6.344 on the RTX 4090 behind the report. After the corrections both land at ~6.00, so only the
# uncorrected GPTQ numbers get a wider tolerance.
TOL_KEY = {("gptq", v, "no_rotation"): 0.06 for v in ("w16", "w8")}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(r, k="rejection", nd=3):
    return "–" if r is None else f"{r[k]:.{nd}f}"


out, checks = [], []
out.append("# Results summary\n")
out.append(f"Source: `{RES}`. Rejection = 100 × mean TV(p_verify, q_draft) on held-out WikiText-2 windows (teacher-forced); "
           "KL = mean full-vocabulary KL(p‖q). Qwen3-1.7B, W4KV4 draft, k = 96, five projection types, distillation lr 1.5e-5.\n")

# 1. Main table
out.append("## 1. Held-out draft–verifier agreement (RTN 4-bit draft weights)\n")
out.append("| Draft correction | W16KV8 rej. (%) | W16KV8 KL | W8KV8 rej. (%) | W8KV8 KL |\n|---|---|---|---|---|")
both = {v: load(f"result_rtn_asym_v{v}_k96_both_lr1.5e-5.json") for v in ("w16", "w8")}
s2 = {v: load(f"result_rtn_asym_v{v}_k96_step2only_lr1.5e-5.json") for v in ("w16", "w8")}
rows = [("None", lambda v: (both[v] or {}).get("no_rotation")), ("Step 1 only", lambda v: (both[v] or {}).get("step1")),
        ("Step 2 from identity", lambda v: (s2[v] or {}).get("step2")), ("Steps 1 and 2", lambda v: (both[v] or {}).get("steps1+2"))]
for name, get in rows:
    out.append(f"| {name} | {fmt(get('w16'))} | {fmt(get('w16'), 'vocab_kl', 5)} | {fmt(get('w8'))} | {fmt(get('w8'), 'vocab_kl', 5)} |")
for v in ("w16", "w8"):
    r = both[v]
    if r:
        out.append(f"\n{v.upper()}KV8: Steps 1+2 lower rejection by {100 * (1 - r['steps1+2']['rejection'] / r['no_rotation']['rejection']):.1f}% vs no correction.")
out.append("")

# 2. GPTQ
out.append("## 2. QuantSpec's GPTQ 4-bit draft weights\n")
out.append("| Draft weights | Verifier | None | Step 1 | Steps 1+2 |\n|---|---|---|---|---|")
for wq, lab in (("rtn_asym", "RTN"), ("gptq", "GPTQ")):
    for v in ("w16", "w8"):
        r = load(f"result_{wq}_v{v}_k96_both_lr1.5e-5.json")
        if r:
            out.append(f"| {lab} | {v.upper()}KV8 | {fmt(r['no_rotation'])} | {fmt(r['step1'])} | {fmt(r['steps1+2'])} |")
            for st in ("no_rotation", "step1", "steps1+2"):
                if (wq, v, st) in EXPECTED:
                    checks.append((f"{lab} {v.upper()}KV8 {st}", r[st]["rejection"], EXPECTED[(wq, v, st)],
                                   TOL_KEY.get((wq, v, st), TOL)))
out.append("")

# 3. Distillation trace
out.append("## 3. Distillation trace (held-out rejection every 10 Adam steps, 32 windows)\n")
for lr_tag, lr in (("", "1.5e-4"), ("_lr1.5e-5", "1.5e-5")):
    for v in ("w16", "w8"):
        r = load(f"result_rtn_asym_v{v}_k96_both{lr_tag}_c32.json")
        if r:
            c = [round(h["rejection"], 3) for h in r["train_curve"]["heldout"]]
            out.append(f"- lr {lr}, {v.upper()}KV8: {c[0]} → peak {max(c)} → {c[-1]}")
out.append("")

# 4. Accepted length
al = load("accept_len_summary.json")
if al:
    out.append("## 4. Expected tokens per speculative round (teacher-forced, from per-position acceptance)\n")
    out.append("| Draft weights | Draft length | No correction | Steps 1+2 | Gain |\n|---|---|---|---|---|")
    for key, d in al.items():
        lab = "GPTQ" if key.startswith("gptq") else "RTN"
        if "vw16" not in key or "no_rotation" not in d or "steps1+2" not in d:
            continue
        for g in ("4", "8"):
            a, b = d["no_rotation"][g], d["steps1+2"][g]
            out.append(f"| {lab} | {g} | {a:.3f} | {b:.3f} | {100 * (b / a - 1):+.1f}% |")
    out.append("")
mc = [(wq, load(f"spec_mc_{wq}_vw16.json")) for wq in ("rtn_asym", "gptq")]
if any(r for _, r in mc):
    out.append("Real speculative sampling (Leviathan accept/resample, temperature 1, common random numbers):\n")
    out.append("| Draft weights | Run | Tokens per round |\n|---|---|---|")
    for wq, r in mc:
        if r:
            for k, v in r["runs"].items():
                out.append(f"| {'GPTQ' if wq == 'gptq' else 'RTN'} | {k} | {v['tokens_per_round']:.3f} |")
    out.append("")

# 5. Storage and cost
cq = load("corrq_rtn_asym_vw16.json")
if cq:
    out.append("## 5. Storing the corrections compactly (W16KV8, RTN)\n")
    out.append(" · ".join(f"{k}: {cq[k]['rejection']:.4f}" for k in ("fp32", "fp16", "int8", "int4") if k in cq) + "\n")
co = load("corr_overhead.json")
if co:
    out.append(f"Correction cost on {co['gpu']} (Marlin W4 projections, CUDA graph, batch 1): base {co['w4_projections_ms']:.3f} ms; "
               + ", ".join(f"k={k[1:]}: +{100 * co[k]['measured_overhead']:.0f}% (2-kernel +{100 * co[k]['two_kernel_overhead']:.0f}%)"
                           for k in ("k32", "k64", "k96", "k128") if k in co) + "\n")

# 6. Extras (run_all.sh --full)
ex = sorted(glob.glob(os.path.join(RES, "result_*_x_*.json")))
if ex:
    out.append("## 6. Ablations (`run_all.sh --full`)\n")
    out.append("| Run | lr | k | Step 1 | Steps 1+2 | Δ |\n|---|---|---|---|---|---|")
    for f in ex:
        r = json.load(open(f)); a = r["args"]
        if "steps1+2" in r:
            out.append(f"| {os.path.basename(f)[7:-5]} | {a['lr']:g} | {a['k']} | {r['step1']['rejection']:.3f} | "
                       f"{r['steps1+2']['rejection']:.3f} | {r['steps1+2']['rejection'] - r['step1']['rejection']:+.3f} |")
    out.append("")

# Check against the report
if CHECK and checks:
    out.append("## Check against the report\n")
    ok = True
    for name, got, want, tol in checks:
        good = abs(got - want) <= tol
        ok &= good
        out.append(f"- {'PASS' if good else 'DIFF'} {name}: {got:.3f} (report {want:.3f}, ±{tol})")
    out.append(f"\n**{'All headline numbers match the report' if ok else 'Some numbers differ from the report'}** "
               f"(tolerance ±{TOL} pt; ±0.06 pt for the uncorrected GPTQ draft, whose GPTQ rounding varies with the GPU).\n")

text = "\n".join(out)
dst = os.path.join(os.path.dirname(RES.rstrip("/")), "SUMMARY.md")
open(dst, "w").write(text)
print(text)
print("wrote", dst)

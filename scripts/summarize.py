"""Collect every result into results/SUMMARY.md and compare them with the report (Tables 2, 3 and 7).

  python scripts/summarize.py [results/lowrank] [--no-check]
"""
import glob, json, os, sys, random

RES = next((a for a in sys.argv[1:] if not a.startswith("--")), os.environ.get("LOWRANK_RESULTS", "results/lowrank"))
CHECK = "--no-check" not in sys.argv
# Report Table 3 (one RTX 3090, torch 2.x). Keys: (draft, scope suffix, verifier, stage) -> rejection (%).
T3 = {("gptq", ""): ((6.369, 6.180, 6.254, 6.017), (6.375, 6.175, 6.269, 6.031)),
      ("rtn_asym", ""): ((10.443, 6.601, 9.190, 6.429), (10.465, 6.602, 9.200, 6.390)),
      ("gptq", "_mlp"): ((5.831, 5.723, 5.753, 5.591), (5.851, 5.731, 5.776, 5.601)),
      ("rtn_asym", "_mlp"): ((9.689, 6.124, 8.396, 5.924), (9.698, 6.133, 8.409, 5.858))}
# Report Table 2: the RTN block of Table 3 from a separate training run of the same configuration.
T2 = {"w16": (10.443, 6.601, 9.221, 6.420), "w8": (10.465, 6.602, 9.229, 6.398)}
EXPECTED = {(wq, sc, v, st): vals[i][j] for (wq, sc), vals in T3.items() for i, v in enumerate(("w16", "w8"))
            for j, st in enumerate(("no_rotation", "step1", "step2", "steps1+2"))}
TOL = 0.02


def tol(wq, st):
    """Tolerance (pt). GPTQ's sequential rounding depends on the GPU (6.369 on a 3090, 6.344 on a 4090, 6.299 on an
    RTX 6000 Ada for the uncorrected W16KV8 draft), so the uncorrected GPTQ rows get 0.08 and the other GPTQ rows 0.06.
    Step 2 from identity starts from a random basis and ends ~0.03 apart across GPUs."""
    if wq == "gptq":
        return 0.08 if st == "no_rotation" else 0.06
    return 0.05 if st == "step2" else TOL


# Correction-form ablation (report Table 7, RTN draft, W16KV8, one H100). RTN rows only: the GPTQ draft's rounding
# depends on the GPU. Rows with distillation get a wider tolerance.
EXPECTED_CP = {
    ("orth", "step1", "act"): 6.601, ("orth", "step2", "act"): 9.208, ("orth", "steps1+2", "act"): 6.418,
    ("orth", "step1", "identity"): 10.395, ("orth", "step1", "identity_fit"): 9.528, ("orth", "steps1+2", "identity"): 8.944,
    ("lowrank_free", "step1", "act"): 6.463, ("lowrank_free", "step2", "act"): 9.313, ("lowrank_free", "steps1+2", "act"): 6.239,
    ("lowrank_free", "step1", "identity"): 10.349, ("lowrank_free", "step1", "identity_fit"): 9.365,
    ("lowrank_free", "steps1+2", "identity"): 9.009, ("dense_mul", "step1", "act"): 3.049, ("dense_add", "step1", "act"): 1.500,
}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(r, k="rejection", nd=3):
    return "–" if r is None else f"{r[k]:.{nd}f}"


def paired(a, b, n=10000):
    """Mean per-window rejection difference a - b (pp), 95% bootstrap interval over windows, windows where a is lower."""
    if a is None or b is None or not a.get("per_window") or len(a["per_window"]) != len(b["per_window"]):
        return None
    d = [x - y for x, y in zip(a["per_window"], b["per_window"])]
    scale = a["rejection"] / (sum(a["per_window"]) / len(d))        # per-window values may be fractions or percent
    scale = 100 if scale > 10 else 1
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return f"{scale * sum(d) / len(d):+.3f} [{scale * boot[n // 40]:+.3f}, {scale * boot[-n // 40 - 1]:+.3f}], {sum(x < 0 for x in d)}/{len(d)}"


out, checks = [], []
out.append("# Results summary\n")
out.append(f"Source: `{RES}`. Rejection = 100 × mean TV(p_verify, q_draft) on held-out WikiText-2 windows (teacher-forced); "
           "KL = mean full-vocabulary KL(p‖q). Qwen3-1.7B, W4KV4 draft, k = 96, five projection types, distillation lr 1.5e-5.\n")

# 1. Main table (report: rejection and KL for four draft blocks, two verifiers)
out.append("## 1. Held-out draft–verifier agreement\n")
out.append("| Draft | Correction | W16KV8 rej. (%) | W16KV8 KL | W8KV8 rej. (%) | W8KV8 KL |\n|---|---|---|---|---|---|")
blocks = [("gptq", "", "GPTQ 4-bit, all weights"), ("rtn_asym", "", "RTN 4-bit, all weights"),
          ("gptq", "_mlp", "GPTQ 4-bit, MLP only (QuantSpec scope)"), ("rtn_asym", "_mlp", "RTN 4-bit, MLP only")]
for wq, sc, title in blocks:
    both = {v: load(f"result_{wq}_v{v}_k96_both{sc}_lr1.5e-5.json") for v in ("w16", "w8")}
    s2 = {v: load(f"result_{wq}_v{v}_k96_step2only{sc}_lr1.5e-5.json") for v in ("w16", "w8")}
    if not any(both.values()) and not any(s2.values()):
        continue
    rows = [("None", lambda v: (both[v] or {}).get("no_rotation")), ("Step 1 only", lambda v: (both[v] or {}).get("step1")),
            ("Step 2 from identity", lambda v: (s2[v] or {}).get("step2")), ("Steps 1 and 2", lambda v: (both[v] or {}).get("steps1+2"))]
    for i, (name, get) in enumerate(rows):
        out.append(f"| {title if i == 0 else ''} | {name} | {fmt(get('w16'))} | {fmt(get('w16'), 'vocab_kl', 5)} | "
                   f"{fmt(get('w8'))} | {fmt(get('w8'), 'vocab_kl', 5)} |")
    for v in ("w16", "w8"):
        for st in ("no_rotation", "step1", "step2", "steps1+2"):
            r = s2[v] if st == "step2" else both[v]
            if r and st in r:
                checks.append((f"{title}, {v.upper()}KV8, {st}", r[st]["rejection"], EXPECTED[(wq, sc, v, st)], tol(wq, st)))
out.append("")
for wq, lab in (("gptq", "GPTQ"), ("rtn_asym", "RTN")):
    for v in ("w16", "w8"):
        r = load(f"result_{wq}_v{v}_k96_both_lr1.5e-5.json")
        if r:
            out.append(f"- {lab}, {v.upper()}KV8: Steps 1+2 lower rejection by "
                       f"{100 * (1 - r['steps1+2']['rejection'] / r['no_rotation']['rejection']):.1f}% vs no correction.")
out.append("")

# 2. Validation curves (report Figure 4)
cur = {(wq, v, lr): load(f"result_{wq}_v{v}_k96_both_lr{lr}.json") for wq in ("gptq", "rtn_asym") for v in ("w16", "w8")
       for lr in ("1.5e-5", "1.5e-4")}
if any(r and "train_curve" in r for r in cur.values()):
    out.append("## 2. Validation rejection during Step 2 (every 10 updates, 32 validation windows; update 0 = Step 1)\n")
    for (wq, v, lr), r in cur.items():
        if r and "train_curve" in r:
            c = [round(h["rejection"], 3) for h in r["train_curve"]["heldout"]]
            out.append(f"- {'GPTQ' if wq == 'gptq' else 'RTN'}, {v.upper()}KV8, lr {lr}: {c[0]} → peak {max(c)} → {c[-1]} "
                       f"(test after Step 2: {r['steps1+2']['rejection']:.3f})")
    out.append("")

# 3. Accepted length
al = load("accept_len_summary.json")
if al:
    out.append("## 3. Expected tokens per speculative round (teacher-forced, from per-position acceptance)\n")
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

# 4. Storage and cost
cq = load("corrq_rtn_asym_vw16.json")
if cq:
    out.append("## 4. Storing the corrections compactly (W16KV8, RTN)\n")
    out.append(" · ".join(f"{k}: {cq[k]['rejection']:.4f}" for k in ("fp32", "fp16", "int8", "int4") if k in cq) + "\n")
co = load("corr_overhead.json")
if co:
    out.append(f"Correction cost on {co['gpu']} (Marlin W4 projections, CUDA graph, batch 1): base {co['w4_projections_ms']:.3f} ms; "
               + ", ".join(f"k={k[1:]}: +{100 * co[k]['measured_overhead']:.0f}% (2-kernel +{100 * co[k]['two_kernel_overhead']:.0f}%)"
                           for k in ("k32", "k64", "k96", "k128") if k in co) + "\n")

# 5. Correction-form ablation (run_all.sh --full)
CPROWS = [("orth", "Rotation I + B(O - I)B^T (ours)", "", [("step1", "act", "Step 1 (Procrustes)", "both"), ("step2", "act", "Step 2 from identity", "step2only"),
           ("steps1+2", "act", "Steps 1 and 2", "both"), ("step1", "identity", "Step 1, G = I", "both"),
           ("step1", "identity_fit", "Step 1, G = I in the fit only", "step1"), ("steps1+2", "identity", "Steps 1 and 2, G = I in Step 1", "both")]),
          ("lowrank_free", "Free low rank I + B M B^T, same B", "_lowrank_free_ls", [("step1", "act", "Step 1 (least squares)", "both"),
           ("step2", "act", "Step 2 from identity", "step2only"), ("steps1+2", "act", "Steps 1 and 2", "both"),
           ("step1", "identity", "Step 1, G = I", "both"), ("step1", "identity_fit", "Step 1, G = I in the fit only", "step1"),
           ("steps1+2", "identity", "Steps 1 and 2, G = I in Step 1", "both")]),
          ("dense_mul", "Dense multiplicative R_d", "_dense_mul_ls", [("step1", "act", "Step 1 (least squares)", "both"),
           ("step2", "act", "Step 2 from identity, lr 1.5e-5", "step2only"), ("step2", "act", "Step 2 from identity, lr 1.5e-6", "step2only@1.5e-6"),
           ("steps1+2", "act", "Steps 1 and 2, lr 1.5e-5", "both"), ("steps1+2", "act", "Steps 1 and 2, lr 1.5e-6", "both@1.5e-6")]),
          ("dense_add", "Dense additive D", "_dense_add_ls", [("step1", "act", "Step 1 (least squares; = verifier weights)", "step1"),
           ("step2", "act", "Step 2 from zero, lr 1.5e-5", "step2only"), ("step2", "act", "Step 2 from zero, lr 1.5e-6", "step2only@1.5e-6")])]


def cp_result(wq, param, suffix, gram, run):
    stage, _, lr = run.partition("@")
    if param == "orth" and gram == "act":          # the canonical rotation rows are the main-table runs
        return load(f"result_{wq}_vw16_k96_{stage}_lr1.5e-5.json")
    g = "" if gram == "act" else f"_g{gram}"
    return load(f"result_{wq}_vw16_k96_{stage}_lr{lr or '1.5e-5'}{suffix}{g}.json")


if glob.glob(os.path.join(RES, "result_*_lowrank_free_*.json")):
    out.append("## 5. Correction-form ablation (W16KV8, rejection %, `run_all.sh --full`)\n")
    out.append("| Correction | GPTQ | RTN |\n|---|---|---|")
    nr = {wq: load(f"result_{wq}_vw16_k96_both_lr1.5e-5.json") for wq in ("gptq", "rtn_asym")}
    out.append(f"| No correction | {fmt((nr['gptq'] or {}).get('no_rotation'))} | {fmt((nr['rtn_asym'] or {}).get('no_rotation'))} |")
    for param, title, suffix, rows in CPROWS:
        out.append(f"| *{title}* | | |")
        for key, gram, label, run in rows:
            vals = {wq: (cp_result(wq, param, suffix, gram, run) or {}).get(key) for wq in ("gptq", "rtn_asym")}
            out.append(f"| {label} | {fmt(vals['gptq'])} | {fmt(vals['rtn_asym'])} |")
            if vals["rtn_asym"] and "@" not in run and (param, key, gram) in EXPECTED_CP:
                checks.append((f"Table 7 RTN {title.split(' ')[0]} {label}", vals["rtn_asym"]["rejection"],
                               EXPECTED_CP[(param, key, gram)], TOL if key == "step1" else 0.05))
    out.append("")

    out.append("Paired differences over the test windows (pp, 95% bootstrap interval, windows lower / total):\n")
    out.append("| Comparison | GPTQ | RTN |\n|---|---|---|")
    FREE = ("lowrank_free", "_lowrank_free_ls")
    for label, (x, kx), (y, ky) in (
            ("Step 1: least squares − Procrustes", ((*FREE, "act", "both"), "step1"), (("orth", "", "act", "both"), "step1")),
            ("From identity: free − rotation", ((*FREE, "act", "step2only"), "step2"), (("orth", "", "act", "step2only"), "step2")),
            ("Steps 1 and 2: free − rotation", ((*FREE, "act", "both"), "steps1+2"), (("orth", "", "act", "both"), "steps1+2")),
            ("G = I, Steps 1 and 2 − none", (("orth", "", "identity", "both"), "steps1+2"), (("orth", "", "act", "both"), "no_rotation")),
            ("G = I in the fit only, Step 1 − none", (("orth", "", "identity_fit", "step1"), "step1"), (("orth", "", "act", "both"), "no_rotation")),
            ("Dense additive from zero, lr 1.5e-6 − rotation Step 1", (("dense_add", "_dense_add_ls", "act", "step2only@1.5e-6"), "step2"), (("orth", "", "act", "both"), "step1"))):
        cells = [paired((cp_result(wq, *x) or {}).get(kx), (cp_result(wq, *y) or {}).get(ky)) or "–" for wq in ("gptq", "rtn_asym")]
        out.append(f"| {label} | {cells[0]} | {cells[1]} |")
    out.append("")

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

# Table 2 is checked against the same runs as the RTN block of Table 3
for v, vals in T2.items():
    both, s2 = (load(f"result_rtn_asym_v{v}_k96_{stage}_lr1.5e-5.json") or {} for stage in ("both", "step2only"))
    for st, want in zip(("no_rotation", "step1", "step2", "steps1+2"), vals):
        got = (s2 if st == "step2" else both).get(st)
        if got:
            checks.append((f"Table 2 {v.upper()}KV8, {st}", got["rejection"], want, tol("rtn_asym", st)))

# Check against the report
if CHECK and checks:
    out.append("## Check against the report\n")
    ok = True
    for name, got, want, t in checks:
        good = abs(got - want) <= t
        ok &= good
        out.append(f"- {'PASS' if good else 'DIFF'} {name}: {got:.3f} (report {want:.3f}, ±{t})")
    out.append(f"\n**{'All checked numbers match the report' if ok else 'Some numbers differ from the report'}** "
               f"(Tables 2, 3 and 7; tolerance ±{TOL} pt, ±0.05 pt for runs with Step 2 from identity or a G = I start, "
               "±0.08 pt for the uncorrected GPTQ draft and ±0.06 pt for the corrected ones, since GPTQ rounding varies with the GPU).\n")

text = "\n".join(out)
dst = os.path.join(os.path.dirname(RES.rstrip("/")), "SUMMARY.md")
open(dst, "w").write(text)
print(text)
print("wrote", dst)

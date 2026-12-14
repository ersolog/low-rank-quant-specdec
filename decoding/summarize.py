"""Write <results>/DECODING.md: every decoding number of the report next to this run's value.

Teacher-forced rejection values get a PASS/DIFF check. Sampled acceptance depends on the GPU's floating-point results
and timings depend on the GPU, so those are listed next to the report's values without a check.
  python decoding/summarize.py <results/decoding> [--no-check]
"""
import csv
import json
import random
import sys
from pathlib import Path

DEC = Path(sys.argv[1])
CHECK = "--no-check" not in sys.argv
checks, out = [], ["# Decoding results\n"]

T2 = {"w16": {"baseline": (9.658, .07420), "closed_form": (6.627, .03914), "identity_kl": (7.859, .05174), "distilled": (6.904, .04258)},
      "w8": {"No rotation": (9.527, .07151), "Step 1 only": (6.682, .03957), "Step 2 only": (7.397, .04593), "Steps 1 + 2": (6.450, .03641)}}
T6 = {"gptq": {"none": (91.9, 51.2, 5.50, 6.681), "step1": (94.0, 51.7, 5.65, 6.519), "full": (91.4, 49.5, 5.49, 6.464)},
      "gptqmlp": {"none": (92.6, 53.5, 5.67, 6.029), "step1": (92.3, 56.1, 5.73, 5.938), "full": (93.0, 52.6, 5.73, 5.884)},
      "rtn": {"none": (87.8, 29.9, 4.34, 10.690), "step1": (93.2, 46.5, 5.56, 7.072), "full": (92.6, 41.1, 5.06, 7.066)}}
T8 = {(929, 2): (242.2, 266.9, 266.4, 11.57), (929, 8): (630.6, 728.1, 733.0, 16.38), (4001, 2): (791.8, 814.5, 805.3, 3.19),
      (4001, 8): (1893.4, 2015.9, 2014.8, 4.94), (16289, 2): (2821.6, 2866.3, 2864.8, .22), (16289, 8): (6874.2, 7149.6, 6725.3, .34),
      (32673, 2): (5715.2, 5823.7, 5537.1, .11), (32673, 8): (13634.8, 13392.2, 13809.9, .18)}
LABEL = {"none": "None", "step1": "Step 1 only", "full": "Steps 1 and 2"}


def load(name):
    p = DEC / name
    return json.loads(p.read_text()) if p.exists() else None


def table(head):
    out.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))


def row(*cells):
    out.append("| " + " | ".join(map(str, cells)) + " |")


def missing(what):
    out.append(f"_{what}: no result (see logs/)._")


# Reference decoder's harness (Table 2 in earlier versions of the report)
out.append("## Rejection in the reference decoder's harness (earlier result, Table 2 in report versions before 13 December)\n")
table(["Verifier", "Method", "Rejection (%)", "Earlier report", "KL", "Earlier report"])
rows = {"w16": {}, "w8": {}}
fp, idn = load("ref_lr1.5e-4/first_proposal.json"), load("ref_step2only/first_proposal.json")
for key in T2["w16"]:
    d = (idn or {}).get(key) if key == "identity_kl" else (fp or {}).get(key)
    if d:
        rows["w16"][key] = (d["rejection_pct"], d["kl"])
p = DEC / "table2_w8/comparison.csv"
if p.exists():
    rows["w8"] = {r["method"]: (float(r["rejection_pct"]), float(r["kl"])) for r in csv.DictReader(p.open())}
names = {"baseline": "No rotation", "closed_form": "Step 1 only", "identity_kl": "Step 2 only", "distilled": "Steps 1 + 2"}
for ver in ("w16", "w8"):
    for key, (rej, kl) in T2[ver].items():
        got = rows[ver].get(key)
        name = names.get(key, key)
        row(ver.upper() + "KV8", name, f"{got[0]:.3f}" if got else "–", f"{rej:.3f}", f"{got[1]:.5f}" if got else "–", f"{kl:.5f}")
        if got:      # distillation at lr 1.5e-4 overshoots and its end point moves with the GPU
            checks.append((f"Reference harness {ver.upper()}KV8 {name} (earlier report)", got[0], rej, 0.15 if "2" in name else 0.02))
out.append("\nBoth halves use a clip-searched RTN draft, so they differ from Tables 2 and 3 (plain RTN, lr 1.5e-5). The W16KV8 rows use 96 "
           "coordinates on five projection types and 100 Step 2 updates; the W8KV8 rows use 32 coordinates on all seven "
           "types and 180 updates. Step 2 runs at lr 1.5e-4 in both.\n")

# Table 6 / Figure 2
out.append("## Figure 2 and Table 6: acceptance in real speculative decoding (draft length 8, 32 prompts)\n")
table(["Draft", "Correction", "Acc. j=1 (%)", "Acc. j=8 (%)", "E[L] [95% interval]", "Runtime rej. (%)", "Report: j=1 / j=8 / E[L] / rej."])
for draft, want in T6.items():
    d = load(f"acc_{draft}.json")
    for key, w in want.items():
        report = f"{w[0]} / {w[1]} / {w[2]:.2f} / {w[3]:.3f}"
        if not d:
            row(draft, LABEL[key], "–", "–", "–", "–", report); continue
        r = d["runs"][key]
        per = [(t["accepted"], t["rounds"]) for t in r["trials"]]
        rng = random.Random(0)
        boot = sorted(sum(a for a, _ in s) / sum(n for _, n in s) for s in (rng.choices(per, k=len(per)) for _ in range(5000)))
        rej = d.get("diagnostic", {}).get(key, {}).get("rejection_pct")
        row(draft, LABEL[key], f"{100 * r['acceptance'][0]:.1f}", f"{100 * r['acceptance'][-1]:.1f}",
            f"{r['mean_accepted']:.2f} [{boot[125]:.2f}, {boot[4874]:.2f}]", f"{rej:.3f}" if rej else "–", report)
        if rej:
            checks.append((f"Table 6 runtime rejection {draft} {LABEL[key]}", rej, w[3], 0.10 if draft != "rtn" or key == "full" else 0.02))
out.append("")

out.append("Paired difference in E[L], 95% bootstrap interval over prompts:\n")
table(["Draft", "Step 1 − none", "Steps 1 and 2 − none", "Steps 1 and 2 − Step 1"])
for draft in T6:
    d = load(f"acc_{draft}.json")
    if d:
        cells = []
        for a, b in (("step1", "none"), ("full", "none"), ("full", "step1")):
            per = [(x["accepted"], x["rounds"], y["accepted"], y["rounds"]) for x, y in zip(d["runs"][a]["trials"], d["runs"][b]["trials"])]
            diff = lambda s: sum(t[0] for t in s) / sum(t[1] for t in s) - sum(t[2] for t in s) / sum(t[3] for t in s)
            rng = random.Random(0)
            boot = sorted(diff(rng.choices(per, k=len(per))) for _ in range(5000))
            cells.append(f"{diff(per):+.2f} [{boot[125]:+.2f}, {boot[4874]:+.2f}]")
        row(draft, *cells)
out.append("\nReport: RTN Step 1 − none +1.22 [+0.81, +1.61], Steps 1 and 2 − Step 1 −0.50 [−0.85, −0.14]; "
           "GPTQ Step 1 − none +0.15 [−0.21, +0.46], Steps 1 and 2 − none −0.01 [−0.30, +0.29].\n")

# Figure 3
out.append("## Figure 3: median tokens/s vs draft length (929-token prompts)\n")
for draft in ("gptq", "rtn"):
    d = load(f"tps_{draft}.json")
    if not d:
        missing(f"Throughput, {draft} draft"); continue
    table([f"{draft} draft, {d['environment']['device']}"] + [f"γ={g}" for g in d["depths"]])
    for key, med in d["median_tokens_per_second"].items():
        row(LABEL[key], *(f"{med[str(g)]:.2f}" for g in d["depths"]))
    out.append(f"\nVerifier alone: {d['autoregressive_median_tokens_per_second']:.2f} tokens/s (report: 9.52 on an RTX 3090).\n")

# Table 8
out.append("## Table 8: time per speculative round (ms)\n")
p = DEC / "latency_tables/latency-full.csv"
if p.exists():
    by = {(int(r["context"]), int(r["depth"]), r["method"]): r for r in csv.DictReader(p.open())}
    table(["Prompt", "γ", "None", "Step 1 only", "Steps 1 and 2", "Rotation share (%)", "Report (RTX 3090): none / Step 1 / Steps 1 and 2 / share"])
    for (c, g), w in T8.items():
        if (c, g, "steps12") in by:
            a = [float(by[c, g, m]["total"]) for m in ("no_rotation", "step1", "steps12")]
            row(c, g, *(f"{x:.1f}" for x in a), f"{float(by[c, g, 'steps12']['rotation_share_pct']):.2f}", " / ".join(map(str, w)))
else:
    missing("Round timing")
out.append("")

# Rotated vs unrotated throughput
out.append("## Throughput gain from the rotations (16,417-token contexts, 90 tokens, draft length 8)\n")
table(["Step 2 lr", "Measured on", "Pairs (passages × seeds)", "Seeds used", "Rounds: unrotated → rotated", "Gain (%)", "Report (%)"])
REPORT = {("1.5e-5", 6, "all"): "+12.03 (16.19 → 14.33 rounds)", ("1.5e-5", 12, "all"): "about +10", ("1.5e-5", 6, "best"): "+20.53", ("1.5e-5", 6, "consecutive"): "+17.51",
          ("1.5e-4", 6, "best"): "+22.61 (see note)"}
for lr in ("1.5e-5", "1.5e-4"):
    d = load(f"speedup_lr{lr}.json")
    if not d:
        missing(f"Throughput gain at lr {lr}"); continue
    for kind, group in (("all", d["by_seed_count"]), ("best", d.get("best_two_seeds_per_passage", {})),
                        ("consecutive", d.get("best_two_consecutive_seeds", {}))):
        for n, s in group.items():
            row(lr, d["gpu"], f"{d['passages']} × {n}", {"all": "all", "best": "best 2 per passage, chosen after measuring",
                                                  "consecutive": "best 2 consecutive per passage, chosen after measuring"}[kind],
                f"{s['unrotated']['mean_rounds']:.2f} → {s['rotated']['mean_rounds']:.2f}", f"{s['throughput_gain_percent']:+.2f}",
                REPORT.get((lr, int(n), kind), "–"))
out.append("\nThe all-seed rows are the average effect. The best-2 rows keep the two seeds with the largest gain in each "
           "passage, which biases them upward; +22.61% is such a seed-selected value, not the average over two fixed seeds. "
           "The demo GIF replays one recorded passage and seed (+28.10%, NVIDIA L40S).\n")

if CHECK and checks:
    out.append("## Check against the report\n")
    ok = True
    for name, got, want, tol in checks:
        good = abs(got - want) <= tol
        ok &= good
        out.append(f"- {'PASS' if good else 'DIFF'} {name}: {got:.3f} (report {want:.3f}, ±{tol})")
    out.append(f"\n**{'All checked rejection values match the report' if ok else 'Some rejection values differ from the report'}.**")

dst = DEC.parent / "DECODING.md"
dst.write_text("\n".join(out) + "\n")
print("\n".join(out[-25:]) if CHECK else "", f"\nwrote {dst}")

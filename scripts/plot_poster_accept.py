"""Poster panel (plot_quantspec_reference.py style): does lower rejection give longer accepted runs?
Gain in expected tokens per speculative round over the uncorrected W4KV4 draft vs draft length, W16KV8 verifier.
Lines: teacher-forced expectation from per-position acceptance (scripts/accept_len.py, 32 held-out windows).
Hollow markers: real speculative sampling (scripts/spec_mc.py, 8 windows x 96 new tokens, temperature 1).
  python scripts/plot_poster_accept.py   ->  figures/accept_len.pdf
"""
import json
import torch
from reportlab.pdfgen import canvas
from plot_quantspec_ours import INK, MUTED, GRID, NAVY, BLUE, LIGHT, text, grid, key, ROOT, RES, FIG
from plot_poster_extra import polyline
from accept_len import tokens_per_round

W, H = 432, 184
LR = RES
GS = range(1, 9)


def gains(wq):
    A = torch.load(LR / f"alpha_{wq}_vw16_k96_both_lr1.5e-5.pt")
    base = {g: tokens_per_round(A["no_rotation"].float(), g).mean().item() for g in GS}
    out = {}
    for st in ("step1", "steps1+2"):
        out[st] = {g: 100 * (tokens_per_round(A[st].float(), g).mean().item() / base[g] - 1) for g in GS}
    mc = {}
    f = LR / f"spec_mc_{wq}_vw16.json"
    if f.exists():
        r = json.load(open(f))["runs"]
        for g in GS:
            if f"g{g}_steps1+2" in r and f"g{g}_no_rotation" in r:
                mc[g] = 100 * (r[f"g{g}_steps1+2"]["tokens_per_round"] / r[f"g{g}_no_rotation"]["tokens_per_round"] - 1)
    return out, mc, base


def panel(pdf, left, right, wq, title, ymax, step, show_mc=True):
    bottom, top = 38, 139
    out, mc, base = gains(wq)
    x_at = lambda g: left + 10 + (g - 1) * (right - left - 52) / 7
    y_at = lambda v: bottom + v * (top - bottom) / ymax
    text(pdf, left, 167, title, 13, NAVY, bold=True)
    grid(pdf, left, right, [(v, y_at(v)) for v in [i * step for i in range(int(ymax / step) + 1)]], lambda v: f"+{v:g}%")
    polyline(pdf, [(x_at(g), y_at(out["step1"][g])) for g in GS], LIGHT, r=2.3)
    polyline(pdf, [(x_at(g), y_at(out["steps1+2"][g])) for g in GS], NAVY, r=2.3)
    pdf.setStrokeColor(BLUE); pdf.setLineWidth(1.4)
    for g, v in (mc.items() if show_mc else ()):
        pdf.circle(x_at(g), y_at(v), 4.2, fill=0, stroke=1)
    v8 = out["steps1+2"][8]
    text(pdf, x_at(8) + 6, y_at(v8) - 3, f"+{v8:.1f}%", 9, NAVY, bold=True)
    for g in (1, 2, 4, 6, 8):
        text(pdf, x_at(g), bottom - 13, str(g), 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Draft length (tokens)", 11, align="center")
    return out, mc, base


if __name__ == "__main__":
    o = FIG / "accept_len.pdf"
    pdf = canvas.Canvas(str(o), pagesize=(W, H), invariant=True)
    pdf.setTitle("Tokens per round gain from the low-rank corrections")
    r1 = panel(pdf, 34, 203, "rtn_asym", "RTN draft weights", 20, 5)
    r2 = panel(pdf, 262, 429, "gptq", "GPTQ draft weights", 2, 0.5, show_mc=False)   # 8 sampled windows cannot resolve <2%
    key(pdf, 34, 152, LIGHT, "Step 1"); key(pdf, 86, 152, NAVY, "Steps 1+2")
    pdf.setStrokeColor(BLUE); pdf.setLineWidth(1.4); pdf.circle(164, 154.5, 3.5, fill=0, stroke=1)
    text(pdf, 171, 152, "sampled", 9, MUTED)
    text(pdf, 262, 152, "tokens per round vs. no correction", 9, MUTED)
    pdf.showPage(); pdf.save()
    for name, (out, mc, base) in (("RTN", r1), ("GPTQ", r2)):
        print(name, "base", {g: round(v, 3) for g, v in base.items()}, "\n  steps1+2 gain %", {g: round(v, 2) for g, v in out["steps1+2"].items()},
              "\n  step1 gain %", {g: round(v, 2) for g, v in out["step1"].items()}, "\n  sampled", {g: round(v, 2) for g, v in mc.items()})
    print("wrote", o)

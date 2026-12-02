"""Poster panel (plot_quantspec_reference.py style): does the method still help on QuantSpec's real draft weights?
Groups: RTN-asym W4 and GPTQ W4 (QuantSpec's Marlin recipe), both ours. (The team draft's Table 2 group was dropped 2026-12-02.)
Bars: no correction / Step 1 / Steps 1+2 (ours: distillation lr 1.5e-5). 32 held-out WikiText windows x 1024 tokens.
  python scripts/plot_poster_gptq.py   ->  figures/gptq_baseline.pdf
"""
import json
from reportlab.pdfgen import canvas
from plot_quantspec_ours import INK, MUTED, GRID, NAVY, BLUE, LIGHT, text, grid, key, ROOT, RES, FIG

W, H = 432, 184
PALE = LIGHT                     # no correction
COLS = (PALE, BLUE, NAVY)        # none, Step 1, Steps 1+2


def ours(wq, v):
    r = json.load(open(RES / f"result_{wq}_v{v}_k96_both_lr1.5e-5.json"))
    return r["no_rotation"]["rejection"], r["step1"]["rejection"], r["steps1+2"]["rejection"]


def panel(pdf, left, right, v, title):
    bottom, top = 38, 139
    y_at = lambda r: bottom + r * (top - bottom) / 11
    text(pdf, left, 167, title, 13, NAVY, bold=True)
    grid(pdf, left, right, [(r, y_at(r)) for r in (0, 2, 4, 6, 8, 10)], str)
    groups = [("RTN 4-bit", ours("rtn_asym", v)), ("GPTQ 4-bit", ours("gptq", v))]
    gw = (right - left) / 2
    for i, (name, vals) in enumerate(groups):
        cx = left + gw * (i + 0.5)
        for j, (val, col) in enumerate(zip(vals, COLS)):
            x = cx + (j - 1) * 24
            pdf.setFillColor(col); pdf.rect(x - 9, bottom, 18, y_at(val) - bottom, fill=1, stroke=0)
            text(pdf, x, y_at(val) + 4, f"{val:.2f}", 8, NAVY if j else MUTED, bold=True, align="center")
        text(pdf, cx, bottom - 13, name, 9.5, MUTED, align="center")
    return groups


if __name__ == "__main__":
    out = FIG / "gptq_baseline.pdf"
    pdf = canvas.Canvas(str(out), pagesize=(W, H), invariant=True)
    pdf.setTitle("Draft-weight quantizer vs low-rank corrections")
    g16 = panel(pdf, 26, 205, "w16", "W16KV8 verifier")
    g8 = panel(pdf, 252, 429, "w8", "W8KV8 verifier")
    key(pdf, 26, 152, PALE, "no correction", bar=True)
    key(pdf, 110, 152, BLUE, "Step 1", bar=True)
    key(pdf, 165, 152, NAVY, "Steps 1+2", bar=True)
    text(pdf, 216, 6, "First-proposal rejection (%), lower is better", 11, align="center")
    pdf.showPage(); pdf.save()
    for name, g in (("W16KV8", g16), ("W8KV8", g8)):
        print(name, [(n, tuple(round(x, 3) for x in vals)) for n, vals in g])
    print("wrote", out)

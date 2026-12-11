"""Report Figure 4: validation rejection (%) every 10 Step 2 updates, lr 1.5e-5 vs 1.5e-4, W16KV8 and W8KV8 verifiers,
GPTQ and RTN 4-bit drafts (32 WikiText-2 validation windows; update 0 = Step 1).
  python scripts/plot_valcurves.py   ->  figures/valcurves.pdf
Reads result_{gptq,rtn_asym}_v{w16,w8}_k96_both_lr{1.5e-5,1.5e-4}.json (run_all.sh phase 1, --curve-data validation).
"""
import json

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas
from plot_quantspec_ours import INK, MUTED, NAVY, text, grid, key, RES, FIG
from plot_poster_extra import polyline

W, H = 432, 210
ORANGE = HexColor("#D9822B")   # lr 1.5e-4


def curve(wq, v, lr):
    r = json.load(open(RES / f"result_{wq}_v{v}_k96_both_lr{lr}.json"))
    assert r["args"]["curve_data"] == "validation", "curve runs must use --curve-data validation"
    return [(h["step"], h["rejection"]) for h in r["train_curve"]["heldout"]]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(FIG / "valcurves.pdf"), pagesize=(W, H), invariant=True)
    pdf.setTitle("Validation rejection during Step 2")
    bottom, top = 50, 150
    key(pdf, 30, 172, NAVY, "lr 1.5e-5"); key(pdf, 115, 172, ORANGE, "lr 1.5e-4")
    text(pdf, 215, 168, "solid: W16KV8 verifier   dashed: W8KV8 verifier", 9, MUTED)
    for (left, right), (wq, ttl) in zip(((30, 203), (252, 425)), (("gptq", "GPTQ 4-bit draft"), ("rtn_asym", "RTN 4-bit draft"))):
        curves = {(v, lr): curve(wq, v, lr) for v in ("w16", "w8") for lr in ("1.5e-5", "1.5e-4")}
        vals = [r for c in curves.values() for _, r in c]
        lo, hi = min(vals), max(vals)
        pad = 0.08 * (hi - lo or 1)
        lo, hi = lo - pad, hi + pad
        y_at = lambda r: bottom + (r - lo) * (top - bottom) / (hi - lo)
        x_at = lambda s: left + 8 + s * (right - left - 52) / 100
        text(pdf, left, 192, ttl, 13, NAVY, bold=True)
        ticks = [lo + i * (hi - lo) / 3 for i in range(4)]
        nd = 1 if hi - lo >= 0.6 else 2
        grid(pdf, left, right, [(t, y_at(t)) for t in ticks], lambda r: f"{r:.{nd}f}")
        for (v, lr), pts in curves.items():
            col = NAVY if lr == "1.5e-5" else ORANGE
            polyline(pdf, [(x_at(s), y_at(r)) for s, r in pts], col, dashed=(v == "w8"), r=2.0)
        for v, lr in (("w16", "1.5e-5"), ("w16", "1.5e-4")):
            s, r = curves[(v, lr)][-1]
            text(pdf, x_at(s) + 6, y_at(r) - 3, f"{r:.3f}", 8, NAVY if lr == "1.5e-5" else MUTED, bold=True)
        for s in (0, 50, 100):
            text(pdf, x_at(s), bottom - 13, str(s), 10, MUTED, align="center")
        text(pdf, (left + right) / 2, bottom - 27, "Step 2 update", 10, MUTED, align="center")
    text(pdf, W / 2, 5, "Validation rejection (%), lower is better", 11, INK, align="center")
    pdf.showPage(); pdf.save()
    print("wrote", FIG / "valcurves.pdf")


if __name__ == "__main__":
    main()

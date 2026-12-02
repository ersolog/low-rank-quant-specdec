"""Poster panel, same style as the other reportlab panels: held-out rejection at the Step 1 initialization and after 100 KL
steps (Steps 1+2), distillation lr 1.5e-5, RTN-asym W4, both verifiers, 32 held-out windows. Replaces the TikZ endpoints figure.
  python scripts/plot_poster_endpoints.py   ->  figures/distill_endpoints.pdf
"""
import json
from reportlab.pdfgen import canvas
from plot_quantspec_ours import INK, MUTED, GRID, NAVY, BLUE, LIGHT, text, grid, key, ROOT, RES, FIG
from plot_poster_extra import polyline

W, H = 432, 184
OUT = FIG / "distill_endpoints.pdf"


def ends(v):
    r = json.load(open(RES / f"result_rtn_asym_v{v}_k96_both_lr1.5e-5.json"))
    return r["step1"]["rejection"], r["steps1+2"]["rejection"]


if __name__ == "__main__":
    pdf = canvas.Canvas(str(OUT), pagesize=(W, H), invariant=True)
    pdf.setTitle("Held-out rejection before and after distillation (lr 1.5e-5)")
    bottom, top, lo, hi = 38, 139, 6.35, 6.65
    y_at = lambda r: bottom + (r - lo) * (top - bottom) / (hi - lo)
    out = {}
    for (left, right), (v, ttl) in zip(((34, 203), (262, 431)), (("w16", "W16KV8 verifier"), ("w8", "W8KV8 verifier"))):
        a, b = ends(v); out[v] = (a, b)
        xa, xb = left + 38, right - 48
        text(pdf, left, 167, ttl, 13, NAVY, bold=True)
        grid(pdf, left, right, [(r, y_at(r)) for r in (6.4, 6.5, 6.6)], lambda r: f"{r:.1f}")
        polyline(pdf, [(xa, y_at(a)), (xb, y_at(b))], BLUE, r=3.0)
        text(pdf, xa - 8, y_at(a) - 3.5, f"{a:.3f}", 10, NAVY, bold=True, align="right")
        text(pdf, xb + 8, y_at(b) - 3.5, f"{b:.3f}", 10, NAVY, bold=True)
        text(pdf, xb + 8, y_at(b) + 9, f"({b - a:+.3f})", 9, MUTED)
        text(pdf, xa, bottom - 13, "Step 1", 10, MUTED, align="center")
        text(pdf, xb, bottom - 13, "+100 KL steps", 10, MUTED, align="center")
    key(pdf, 34, 152, BLUE, "learning rate 1.5e-5")
    text(pdf, W / 2, 6, "First-proposal rejection (%), lower is better", 11, align="center")
    pdf.showPage(); pdf.save()
    print({v: tuple(round(x, 3) for x in t) for v, t in out.items()}, "wrote", OUT)

"""Our QuantSpec measurements in the same format as the poster's plot_quantspec_reference.py (published Tables 4 and 6(b)).

Left:  acceptance at an 8k prefix vs draft length: published (Multi-LexSum) vs ours (KV4-only draft, PG-19, RTX 4090,
       P=8192, 20 windows x 60 tokens, unchanged QuantSpec numerics).
Right: decode speedup vs AR: published (tuned draft lengths, RTX A6000) vs ours (W4 MLP + KV4 draft, gamma=6,
       RTX 6000 Ada, 10 PG-19 windows x 60 tokens, same GPU for both contexts).
Numbers are read from the run logs; the published values are copied from plot_quantspec_reference.py.
  python scripts/plot_quantspec_ours.py      ->  figures/poster/quantspec_ours.pdf
"""
import os, re
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

WIDTH, HEIGHT = 432, 184
FONT_DIRECTORY = Path(reportlab.__file__).parent / "fonts"
pdfmetrics.registerFont(TTFont("Vera", str(FONT_DIRECTORY / "Vera.ttf")))
pdfmetrics.registerFont(TTFont("Vera-Bold", str(FONT_DIRECTORY / "VeraBd.ttf")))

INK = HexColor("#152535")
MUTED = HexColor("#4B5764")
GRID = HexColor("#DCE5ED")
NAVY = HexColor("#144281")
BLUE = HexColor("#1C82B9")
LIGHT = HexColor("#A9B4BF")          # published series (muted, dashed)

PUBLISHED_ACC = ((1, 96.58), (2, 96.61), (4, 95.59), (6, 91.23))
PUBLISHED_SPEEDUP = (("8k", 1.61), ("32k", 2.08))

ROOT = Path(__file__).resolve().parents[1]
GAMMA_LOGS = ROOT / "results" / "quantspec" / "logs" / "gamma"     # numbers-only copies of our QuantSpec benchmark logs
RES = Path(os.environ.get("LOWRANK_RESULTS", ROOT / "results" / "lowrank"))   # low-rank result files
FIG = Path(os.environ.get("FIG_DIR", ROOT / "figures"))                       # figure output folder


def last(pattern, txt):
    m = re.findall(pattern, txt)
    return float(m[-1]) if m else None


def our_acceptance():
    out = []
    for g in (1, 2, 4, 6):
        t = (GAMMA_LOGS / f"kvpath_P8192_g{g}_Knone_Vnone.log").read_text(errors="ignore")
        out.append((g, last(r"Acceptance Rate: ([0-9.]+)%", t)))
    return tuple(out)


# workstation A1 runs (RTX 6000 Ada, gamma=6; EXPERIMENTS.md A1-local): tokens/s of W4 MLP + KV4 QuantSpec and FP16 AR
OUR_SPEEDUP = (("8k", 57.46 / 48.30), ("32k", 38.47 / 28.64))


def text(pdf, x, y, label, size=11, color=INK, bold=False, align="left"):
    pdf.setFillColor(color)
    pdf.setFont("Vera-Bold" if bold else "Vera", size)
    {"left": pdf.drawString, "center": pdf.drawCentredString, "right": pdf.drawRightString}[align](x, y, label)


def grid(pdf, left, right, vertices, tick_text):
    for value, y in vertices:
        pdf.setStrokeColor(GRID); pdf.setLineWidth(0.55); pdf.line(left, y, right, y)
        text(pdf, left - 6, y - 3.5, tick_text(value), 10, MUTED, align="right")


def key(pdf, x, y, color, label, dashed=False, bar=False):
    pdf.setStrokeColor(color); pdf.setFillColor(color)
    if bar:
        pdf.rect(x, y - 1, 9, 7, fill=1, stroke=0)
    else:
        pdf.setLineWidth(2)
        if dashed:
            pdf.setDash(3, 2)
        pdf.line(x, y + 2.5, x + 12, y + 2.5); pdf.setDash()
    text(pdf, x + 15, y, label, 9, MUTED)


def plot_acceptance(pdf, ours):
    left, right = 24, 203
    bottom, top = 38, 139
    x_at = lambda gamma: left + 15 + (gamma - 1) * (right - left - 30) / 5
    y_at = lambda rate: bottom + (rate - 90) * (top - bottom) / 10

    text(pdf, left, 167, "Acceptance at 8k (%)", 13, NAVY, bold=True)
    key(pdf, left, 152, LIGHT, "published", dashed=True)
    key(pdf, left + 72, 152, BLUE, "ours (KV4 draft)")
    grid(pdf, left, right, [(rate, y_at(rate)) for rate in range(90, 99, 2)], str)

    pub = dict(PUBLISHED_ACC); mine = dict(ours)
    for series, color, dashed, is_pub in ((PUBLISHED_ACC, LIGHT, True, True), (ours, BLUE, False, False)):
        path = pdf.beginPath(); path.moveTo(x_at(series[0][0]), y_at(series[0][1]))
        for g, r in series[1:]:
            path.lineTo(x_at(g), y_at(r))
        pdf.setStrokeColor(color); pdf.setLineWidth(2)
        if dashed:
            pdf.setDash(3, 2)
        pdf.drawPath(path); pdf.setDash()
        for g, r in series:
            x, y = x_at(g), y_at(r)
            pdf.setFillColor(color); pdf.circle(x, y, 3.2, fill=1, stroke=0)
            dx = {1: -3, 2: 3, 6: 13}.get(g, 0)
            other = mine[g] if is_pub else pub[g]
            above = r >= other                                   # higher point labeled above, lower below
            text(pdf, x + dx, y + 7.5 if above else y - 13, f"{r:.2f}", 9, MUTED if is_pub else NAVY, bold=True, align="center")
    for g, _ in ours:
        text(pdf, x_at(g), bottom - 13, str(g), 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Draft length (tokens)", 11, align="center")


def plot_speedup(pdf):
    left, right = 255, 429
    bottom, top = 38, 139
    y_at = lambda s: bottom + s * (top - bottom) / 2.5

    text(pdf, left, 167, "Decode speedup vs. AR", 13, NAVY, bold=True)
    key(pdf, left, 152, LIGHT, "published", bar=True)
    key(pdf, left + 66, 152, BLUE, "ours", bar=True)
    grid(pdf, left, right, [(v / 2, y_at(v / 2)) for v in range(6)], lambda v: f"{v:g}×")

    for x, (ctx, pub), (_, ours) in zip((296, 375), PUBLISHED_SPEEDUP, OUR_SPEEDUP):
        for dx, s, col, lab in ((-15, pub, LIGHT, MUTED), (15, ours, BLUE, NAVY)):
            pdf.setFillColor(col); pdf.rect(x + dx - 13, bottom, 26, y_at(s) - bottom, fill=1, stroke=0)
            text(pdf, x + dx, y_at(s) + 6, f"{s:.2f}×", 9, lab, bold=True, align="center")
        text(pdf, x, bottom - 13, ctx, 10, MUTED, align="center")

    pdf.setStrokeColor(NAVY); pdf.setLineWidth(0.75); pdf.setDash(3, 2)
    pdf.line(left, y_at(1), right, y_at(1)); pdf.setDash()
    text(pdf, right, y_at(1) + 4, "AR", 9, NAVY, bold=True, align="right")
    text(pdf, (left + right) / 2, 6, "Context length (tokens)", 11, align="center")


if __name__ == "__main__":
    out_dir = FIG; out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "quantspec_ours.pdf"
    pdf = canvas.Canvas(str(output), pagesize=(WIDTH, HEIGHT), invariant=True)
    pdf.setTitle("QuantSpec: published vs our measurements")
    pdf.setAuthor("Ours: Llama-2-7B-32K-Instruct on PG-19; published: Tiwari et al., ICML 2025, Tables 4 and 6(b)")
    ours = our_acceptance()
    print("ours acceptance:", ours, " ours speedup:", [(c, round(s, 3)) for c, s in OUR_SPEEDUP])
    plot_acceptance(pdf, ours)
    plot_speedup(pdf)
    pdf.showPage(); pdf.save()
    print("wrote", output)

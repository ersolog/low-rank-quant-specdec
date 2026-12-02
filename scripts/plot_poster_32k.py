"""32k variants of the QuantSpec poster panels (same style as plot_quantspec_ours.py). The 8k-only originals are kept:
  figures/poster/quantspec_ours_32k.pdf   - acceptance vs draft length at 8k AND 32k; speedup bars with the 32k bar at the
                                            solo-measured best draft length (8k: best of gamma 4/6, P=8000; 32k: gamma=4)
  figures/poster/throughput_ours_32k.pdf  - speedup vs AR over draft length at 8k (RTX 4090) and 32k (RTX 6000 Ada), + per-step cost
32k data: workstation RTX 6000 Ada, Llama-2-7B-32K-Instruct, PG-19, P=32000, 10 windows x 60 tokens (EXPERIMENTS.md R08).
The 32k gamma sweep ran with all four GPUs busy; gamma=4 W4+KV4 and FP16 AR were then rerun alone (the hollow marker).
  python scripts/plot_poster_32k.py
"""
import re
from pathlib import Path
from reportlab.pdfgen import canvas
from plot_quantspec_ours import (WIDTH as W, HEIGHT as H, INK, MUTED, GRID, NAVY, BLUE, LIGHT, PUBLISHED_ACC, PUBLISHED_SPEEDUP,
                                 OUR_SPEEDUP, text, grid, key, last, our_acceptance, plot_speedup, ROOT, GAMMA_LOGS, FIG)
import plot_quantspec_ours as Q
from plot_poster_extra import gamma_data, polyline

OUT = FIG
WS = ROOT / "results" / "quantspec" / "logs" / "gamma_ws32k"
GS = (1, 2, 3, 4, 6, 8, 10, 12)


def ws_sweep(tag):
    d = {}
    for g in GS:
        t = (WS / f"{tag}_P32000_g{g}{'_concurrent' if (tag, g) == ('fullsystem', 4) else ''}.log").read_text(errors="ignore")
        d[g] = dict(acc=last(r"Acceptance Rate: ([0-9.]+)%", t), tps=last(r"Tokens per second :([0-9.]+)", t),
                    draft=last(r"draft time :([0-9.]+)s", t), verify=last(r"target time :([0-9.]+)s", t))
    return d


SOLO_G4 = last(r"Tokens per second :([0-9.]+)", (WS / "fullsystem_P32000_g4.log").read_text())
SOLO_AR = last(r"Tokens per second: ([0-9.]+)", (WS / "ar_fp16_P32000.log").read_text())
KV32, FS32 = ws_sweep("kvpath"), ws_sweep("fullsystem")


def acceptance_32k(pdf):
    """Left panel: published (8k) and ours at 8k and 32k, KV4-only draft."""
    left, right, bottom, top = 24, 203, 38, 139
    x_at = lambda g: left + 15 + (g - 1) * (right - left - 30) / 5
    y_at = lambda r: bottom + (r - 90) * (top - bottom) / 10
    text(pdf, left, 167, "Acceptance, KV4 draft (%)", 13, NAVY, bold=True)
    key(pdf, left, 152, LIGHT, "published 8k", dashed=True)
    key(pdf, left + 80, 152, BLUE, "ours 8k")
    key(pdf, left + 130, 152, NAVY, "ours 32k")
    grid(pdf, left, right, [(r, y_at(r)) for r in range(90, 99, 2)], str)
    o8 = our_acceptance()
    o32 = tuple((g, KV32[g]["acc"]) for g in (1, 2, 4, 6))
    series = ((PUBLISHED_ACC, LIGHT, True), (o8, BLUE, False), (o32, NAVY, False))
    for pts, col, dashed in series:
        pth = pdf.beginPath(); pth.moveTo(x_at(pts[0][0]), y_at(pts[0][1]))
        for g, r in pts[1:]:
            pth.lineTo(x_at(g), y_at(r))
        pdf.setStrokeColor(col); pdf.setLineWidth(2)
        if dashed:
            pdf.setDash(3, 2)
        pdf.drawPath(pth); pdf.setDash()
        pdf.setFillColor(col)
        for g, r in pts:
            pdf.circle(x_at(g), y_at(r), 3.0, fill=1, stroke=0)
    # value labels only at the longest draft, where the three series separate
    for (pts, col, _), dy in zip(series, (-4, 0, 0)):
        g, r = pts[-1]
        text(pdf, x_at(g) + 6, y_at(r) - 3 + dy, f"{r:.1f}", 8.5, MUTED if col == LIGHT else col, bold=True)
    for g in (1, 2, 4, 6):
        text(pdf, x_at(g), bottom - 13, str(g), 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Draft length (tokens)", 11, align="center")
    return o8, o32


def quantspec_32k():
    out = OUT / "quantspec_ours_32k.pdf"
    pdf = canvas.Canvas(str(out), pagesize=(W, H), invariant=True)
    pdf.setTitle("QuantSpec: published vs our measurements (8k and 32k)")
    o8, o32 = acceptance_32k(pdf)
    ar8 = last(r"Tokens per second: ([0-9.]+)", (WS / "ar_fp16_P8000.log").read_text())
    best8 = max(last(r"Tokens per second :([0-9.]+)", (WS / f"fullsystem_P8000_g{g}.log").read_text()) for g in (4, 6))
    sp = (("8k", best8 / ar8), ("32k", SOLO_G4 / SOLO_AR))   # both solo on the RTX 6000 Ada, best of gamma 4/6 at 8k
    Q.OUR_SPEEDUP = sp
    plot_speedup(pdf)
    pdf.showPage(); pdf.save()
    print("quantspec_ours_32k: acc8k", o8, "acc32k", o32, "speedup", [(c, round(s, 3)) for c, s in sp])


def throughput_32k():
    fs8, kv8 = gamma_data("fullsystem"), gamma_data("kvpath")
    ar8 = last(r"Tokens per second: ([0-9.]+)", (GAMMA_LOGS / "ar_fp16_P8192.log").read_text())
    pdf = canvas.Canvas(str(OUT / "throughput_ours_32k.pdf"), pagesize=(W, H), invariant=True)
    pdf.setTitle("QuantSpec speedup vs draft length, 8k and 32k (ours)")
    left, right, bottom, top = 30, 203, 38, 139
    x_at = lambda g: left + 10 + (g - 1) * (right - left - 20) / 11
    y_at = lambda v: bottom + (v - 0.6) * (top - bottom) / 1.0
    text(pdf, left, 167, "W4+KV4 speedup vs. AR", 13, NAVY, bold=True)
    key(pdf, left, 152, BLUE, "8k (4090)"); key(pdf, left + 66, 152, NAVY, "32k (6000 Ada)")
    grid(pdf, left, right, [(v / 10, y_at(v / 10)) for v in range(6, 17, 2)], lambda v: f"{v:g}×")
    pdf.setStrokeColor(NAVY); pdf.setLineWidth(0.75); pdf.setDash(3, 2); pdf.line(left, y_at(1), right, y_at(1)); pdf.setDash()
    text(pdf, right, y_at(1) + 4, "AR", 9, NAVY, bold=True, align="right")
    s8 = {g: fs8[g]["tps"] / ar8 for g in sorted(fs8)}
    s32 = {g: FS32[g]["tps"] / SOLO_AR for g in GS}
    polyline(pdf, [(x_at(g), y_at(s)) for g, s in s8.items()], BLUE, r=2.6)
    polyline(pdf, [(x_at(g), y_at(s)) for g, s in s32.items()], NAVY, r=2.6)
    solo = SOLO_G4 / SOLO_AR                                 # gamma=4 rerun alone: hollow marker
    pdf.setStrokeColor(NAVY); pdf.setLineWidth(1.4); pdf.circle(x_at(4), y_at(solo), 4.2, fill=0, stroke=1)
    text(pdf, x_at(4), y_at(solo) + 7, f"{solo:.2f}×", 9, NAVY, bold=True, align="center")
    g8 = max(s8, key=s8.get)
    text(pdf, x_at(g8) + 3, y_at(s8[g8]) - 14, f"{s8[g8]:.2f}×", 9, BLUE, bold=True, align="center")
    for g in (1, 2, 4, 6, 8, 10, 12):
        text(pdf, x_at(g), bottom - 13, str(g), 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Draft length (tokens)", 11, align="center")
    # right: per-step cost at 8k (unchanged from throughput_ours.pdf, RTX 4090, gamma=6)
    left, right = 262, 427
    items = [("AR", 1000 / ar8, LIGHT), ("KV4", 1000 * kv8[6]["draft"] / 6, LIGHT), ("W4+KV4", 1000 * fs8[6]["draft"] / 6, BLUE),
             ("Verify", 1000 * fs8[6]["verify"], NAVY)]
    y_at = lambda v: bottom + v * (top - bottom) / 30
    text(pdf, left, 167, "Cost per step (ms)", 13, NAVY, bold=True)
    text(pdf, left, 152, "8k: draft steps vs one 7-token verify", 9, MUTED)
    grid(pdf, left, right, [(v, y_at(v)) for v in range(0, 31, 10)], str)
    xs = [left + 20 + i * (right - left - 42) / 3 for i in range(4)]
    for x, (lab, v, col) in zip(xs, items):
        pdf.setFillColor(col); pdf.rect(x - 13, bottom, 26, y_at(v) - bottom, fill=1, stroke=0)
        text(pdf, x, y_at(v) + 5, f"{v:.1f}", 9, NAVY, bold=True, align="center")
        text(pdf, x, bottom - 13, lab, 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Pass", 11, align="center")
    pdf.showPage(); pdf.save()
    print("throughput_ours_32k: 8k", {g: round(s, 3) for g, s in s8.items()}, "\n  32k (concurrent / solo AR)",
          {g: round(s, 3) for g, s in s32.items()}, " solo g4", round(solo, 3), "AR32", SOLO_AR)


if __name__ == "__main__":
    quantspec_32k()
    throughput_32k()

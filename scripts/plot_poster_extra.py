"""Two more poster panels in the plot_quantspec_reference.py style (same canvas, Vera fonts, INK/NAVY/BLUE/GRID):
  figures/poster/throughput_ours.pdf  - QuantSpec throughput vs draft length (8k prefix, RTX 4090) + per-step cost
  figures/poster/distill_trace.pdf    - held-out rejection during distillation, lr 1.5e-4 vs 1.5e-5, both verifiers (old "(paper)" label: distill_trace_old_paperlabel.pdf)
  python scripts/plot_poster_extra.py
"""
import json, re
from pathlib import Path
from reportlab.pdfgen import canvas
from plot_quantspec_ours import (INK, MUTED, GRID, NAVY, BLUE, LIGHT, text, grid, key, last, GAMMA_LOGS, ROOT, RES, FIG)

W, H = 432, 184
OUT = FIG


def gamma_data(path):
    d = {}
    for f in GAMMA_LOGS.glob(f"{path}_P8192_g*_Knone_Vnone.log"):
        t = f.read_text(errors="ignore")
        if "QS_DONE" in t:
            g = int(re.search(r"_g(\d+)_", f.name)[1])
            d[g] = dict(tps=last(r"Tokens per second :([0-9.]+)", t), draft=last(r"draft time :([0-9.]+)s", t),
                        verify=last(r"target time :([0-9.]+)s", t))
    return d


def polyline(pdf, pts, color, dashed=False, r=3.0):
    p = pdf.beginPath(); p.moveTo(*pts[0])
    for xy in pts[1:]:
        p.lineTo(*xy)
    pdf.setStrokeColor(color); pdf.setLineWidth(2)
    if dashed:
        pdf.setDash(3, 2)
    pdf.drawPath(p); pdf.setDash()
    pdf.setFillColor(color)
    for x, y in pts:
        pdf.circle(x, y, r, fill=1, stroke=0)


def throughput():
    fs, kv = gamma_data("fullsystem"), gamma_data("kvpath")
    ar = last(r"Tokens per second: ([0-9.]+)", (GAMMA_LOGS / "ar_fp16_P8192.log").read_text())
    pdf = canvas.Canvas(str(OUT / "throughput_ours.pdf"), pagesize=(W, H), invariant=True)
    pdf.setTitle("QuantSpec throughput vs draft length (ours)")
    # left: tokens/s vs gamma
    left, right, bottom, top = 30, 203, 38, 139
    gs = sorted(fs)
    x_at = lambda g: left + 10 + (g - 1) * (right - left - 20) / 11
    y_at = lambda v: bottom + (v - 35) * (top - bottom) / 35
    text(pdf, left, 167, "Throughput at 8k (tok/s)", 13, NAVY, bold=True)
    key(pdf, left, 152, BLUE, "W4+KV4 draft"); key(pdf, left + 92, 152, LIGHT, "KV4 draft")
    grid(pdf, left, right, [(v, y_at(v)) for v in range(35, 71, 10)], str)
    pdf.setStrokeColor(NAVY); pdf.setLineWidth(0.75); pdf.setDash(3, 2); pdf.line(left, y_at(ar), right, y_at(ar)); pdf.setDash()
    text(pdf, right, y_at(ar) + 4, "AR", 9, NAVY, bold=True, align="right")
    polyline(pdf, [(x_at(g), y_at(kv[g]["tps"])) for g in gs], LIGHT)
    polyline(pdf, [(x_at(g), y_at(fs[g]["tps"])) for g in gs], BLUE)
    gb = max(gs, key=lambda g: fs[g]["tps"])
    text(pdf, x_at(gb), y_at(fs[gb]["tps"]) + 7, f"{fs[gb]['tps'] / ar:.2f}×", 9, NAVY, bold=True, align="center")
    for g in (1, 2, 4, 6, 8, 10, 12):
        text(pdf, x_at(g), bottom - 13, str(g), 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Draft length (tokens)", 11, align="center")
    # right: per-step cost (ms), gamma = 6
    left, right = 262, 427
    items = [("AR", 1000 / ar, LIGHT), ("KV4", 1000 * kv[6]["draft"] / 6, LIGHT), ("W4+KV4", 1000 * fs[6]["draft"] / 6, BLUE),
             ("Verify", 1000 * fs[6]["verify"], NAVY)]
    y_at = lambda v: bottom + v * (top - bottom) / 30
    text(pdf, left, 167, "Cost per step (ms)", 13, NAVY, bold=True)
    text(pdf, left, 152, "draft steps vs one 7-token verify", 9, MUTED)
    grid(pdf, left, right, [(v, y_at(v)) for v in range(0, 31, 10)], str)
    xs = [left + 20 + i * (right - left - 42) / 3 for i in range(4)]
    for x, (lab, v, col) in zip(xs, items):
        pdf.setFillColor(col); pdf.rect(x - 13, bottom, 26, y_at(v) - bottom, fill=1, stroke=0)
        text(pdf, x, y_at(v) + 5, f"{v:.1f}", 9, NAVY, bold=True, align="center")
        text(pdf, x, bottom - 13, lab, 10, MUTED, align="center")
    text(pdf, (left + right) / 2, 6, "Pass", 11, align="center")
    pdf.showPage(); pdf.save()
    print("wrote throughput_ours.pdf  peak", gb, round(fs[gb]["tps"] / ar, 3))


def distill_trace(full=True):
    """full: curves scored on all 32 held-out windows (end at the table numbers); else the 8-window subset."""
    sfx = "_c32" if full else ""
    R = lambda v, tag: json.load(open(RES / f"result_rtn_asym_v{v}_k96_both{tag}{sfx}.json"))["train_curve"]["heldout"]
    name = "distill_trace.pdf" if full else "distill_trace_8win.pdf"
    pdf = canvas.Canvas(str(OUT / name), pagesize=(W, H), invariant=True)
    pdf.setTitle("Held-out rejection during distillation (ours)")
    lo = 6.2 if full else 6.4
    bottom, top = 52, 139
    y_at = lambda v: bottom + (v - lo) * (top - bottom) / 2.2
    key(pdf, 30, 152, LIGHT, "learning rate 1.5e-4"); key(pdf, 150, 152, BLUE, "learning rate 1.5e-5")
    for (left, right), (v, ttl) in zip(((30, 203), (252, 425)), (("w16", "W16KV8 verifier"), ("w8", "W8KV8 verifier"))):
        x_at = lambda s: left + 8 + s * (right - left - 52) / 100
        text(pdf, left, 167, ttl, 13, NAVY, bold=True)
        grid(pdf, left, right, [(r, y_at(r)) for r in ((6.2, 6.8, 7.4, 8.0) if full else (6.4, 7.0, 7.6, 8.2))], lambda r: f"{r:.1f}")
        for tag, col in (("" if full else "_curve", LIGHT), ("_lr1.5e-5", BLUE)):
            h = R(v, tag)
            polyline(pdf, [(x_at(c["step"]), y_at(c["rejection"])) for c in h], col, r=2.3)
            text(pdf, x_at(h[-1]["step"]) + 6, y_at(h[-1]["rejection"]) - 3, f"{h[-1]['rejection']:.3f}", 9,
                 MUTED if col == LIGHT else NAVY, bold=True)
        for s in (0, 50, 100):
            text(pdf, x_at(s), bottom - 13, str(s), 10, MUTED, align="center")
        text(pdf, (left + right) / 2, bottom - 27, "Adam step", 10, MUTED, align="center")
    text(pdf, W / 2, 5, "First-proposal rejection (%), lower is better", 11, align="center")
    pdf.showPage(); pdf.save()
    print("wrote", name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    throughput()
    distill_trace(full=False)
    if (RES / "result_rtn_asym_vw16_k96_both_lr1.5e-5_c32.json").exists():
        distill_trace(full=True)

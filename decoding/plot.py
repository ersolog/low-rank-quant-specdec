"""The report's acceptance and tokens/s figures from the decoding results.
  python decoding/plot.py <results/decoding> <figures>   ->  decoding_acceptance.pdf, decoding_tps.pdf
"""
import json
import statistics
import sys
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_poster_extra import polyline  # noqa: E402
from plot_quantspec_ours import GRID, LIGHT, MUTED, NAVY, text  # noqa: E402

STEP1 = HexColor("#6FA8D6")
METHODS = (("none", "None", LIGHT), ("step1", "Step 1 only", STEP1), ("full", "Steps 1 and 2", NAVY))
W, H = 432, 190
BOTTOM, TOP = 38, 138


def axes(pdf, left, right, title, ymax, step, ticks, x_at, xlabel):
    text(pdf, left, 172, title, 12, NAVY, bold=True)
    y_at = lambda v: BOTTOM + v * (TOP - BOTTOM) / ymax
    for i in range(int(round(ymax / step)) + 1):
        pdf.setStrokeColor(GRID); pdf.setLineWidth(0.7); pdf.line(left, y_at(i * step), right, y_at(i * step))
        text(pdf, left - 4, y_at(i * step) - 3, f"{i * step:g}", 8, MUTED, align="right")
    for t in ticks:
        text(pdf, x_at(t), BOTTOM - 12, str(t), 8, MUTED, align="center")
    text(pdf, (left + right) / 2, 10, xlabel, 10, align="center")
    return y_at


def legend(pdf):
    x = 34
    for _, label, color in METHODS:
        pdf.setFillColor(color); pdf.circle(x, 157, 3, fill=1, stroke=0)
        text(pdf, x + 7, 154, label, 9, MUTED); x += 30 + 5.6 * len(label)


def figure(path, panels):
    pdf = canvas.Canvas(str(path), pagesize=(W, H), invariant=True)
    for (left, right), draw in zip(((34, 208), (252, 426)), panels):
        draw(pdf, left, right)
    legend(pdf); pdf.showPage(); pdf.save()
    print("wrote", path)


def acceptance(data, title):
    def draw(pdf, left, right):
        n = data["depth"]
        x_at = lambda j: left + 10 + (j - 1) * (right - left - 20) / (n - 1)
        y_at = axes(pdf, left, right, title, 100, 20, range(1, n + 1), x_at, "Draft position j")
        for key, _, color in METHODS:
            polyline(pdf, [(x_at(j + 1), y_at(100 * v)) for j, v in enumerate(data["runs"][key]["acceptance"])], color, r=2.3)
    return draw


def throughput(data, title, ymax):
    def draw(pdf, left, right):
        depths = data["depths"]
        x_at = lambda d: left + 10 + depths.index(d) * (right - left - 20) / max(1, len(depths) - 1)
        y_at = axes(pdf, left, right, title, ymax, ymax / 4, depths, x_at, "Draft length")
        ar = data["autoregressive_median_tokens_per_second"]
        pdf.setStrokeColor(MUTED); pdf.setLineWidth(1); pdf.setDash(3, 2); pdf.line(left, y_at(ar), right, y_at(ar)); pdf.setDash()
        for key, _, color in METHODS:
            pdf.setStrokeColor(color); pdf.setLineWidth(1)
            for d in depths:
                v = [t["tokens_per_second"] for t in data["trials"][key][str(d)]]
                if len(v) > 1:
                    q = statistics.quantiles(v, n=4, method="inclusive"); pdf.line(x_at(d), y_at(q[0]), x_at(d), y_at(min(q[2], ymax)))
            med = data["median_tokens_per_second"][key]
            polyline(pdf, [(x_at(d), y_at(med[str(d)])) for d in depths], color, r=2.3)
    return draw


def main():
    dec, fig = Path(sys.argv[1]), Path(sys.argv[2])
    load = lambda name: json.loads((dec / f"{name}.json").read_text())
    figure(fig / "decoding_acceptance.pdf", [acceptance(load("acc_gptq"), "GPTQ 4-bit draft (%)"),
                                             acceptance(load("acc_rtn"), "RTN 4-bit draft (%)")])
    tps = [load("tps_gptq"), load("tps_rtn")]
    top = max(max(max(m.values()) for m in t["median_tokens_per_second"].values()) for t in tps)
    ymax = 4 * -(-1.25 * top // 4)
    figure(fig / "decoding_tps.pdf", [throughput(t, f"{n}: tokens/s", ymax) for t, n in zip(tps, ("GPTQ draft", "RTN draft"))])


if __name__ == "__main__":
    main()

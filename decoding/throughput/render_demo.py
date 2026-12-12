"""Render the recorded Qwen single-passage comparison as a two-panel GIF."""
import argparse
import bisect
import itertools
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TRACE = Path(__file__).resolve().parent / "data/demo_trace.json"


def font(size):
    for name in ("/System/Library/Fonts/Menlo.ttc", "DejaVuSansMono.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def read_arms():
    trace = json.loads(TRACE.read_text())
    arms = []
    for key, label in (("no_rotation", "unrotated draft"), ("steps12", "rotated draft")):
        r = trace["arms"][key]
        ends = itertools.accumulate(t / 1000 for t in r["round_ms"])
        times = [t for t, (accepted, _) in zip(ends, r["per_round"]) for _ in range(1 + accepted)]
        pieces = [bytes.fromhex(trace["token_bytes"][str(token)]) for token in r["tokens"]]
        assert len(r["round_ms"]) == len(r["per_round"]) == r["rounds"]
        assert len(times) == len(pieces) == 90 and abs(times[-1] - r["decode_seconds"]) < .03
        prefixes = [b"".join(pieces[:i]).decode("utf-8", errors="replace") for i in range(len(pieces)+1)]
        arms.append((label, times, prefixes, r["decode_seconds"]))
    return arms


def render(output):
    arms = read_arms()
    width, pad, body_y = 1380, 24, 76
    column = width // 2
    body, title, stats, foot = (font(n) for n in (20, 22, 18, 14))
    canvas = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def wrap(text):
        rows = []
        for paragraph in text.strip().split("\n"):
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}" if line else word
                if line and canvas.textlength(candidate, font=body) > column - 2*pad - 18:
                    rows.append(line)
                    line = word
                else:
                    line = candidate
            rows.append(line)
        return rows

    height = max(370, body_y + 27 * max(len(wrap(prefixes[-1])) for _,_,prefixes,_ in arms) + 95)

    def frame(counts):
        im = Image.new("RGB", (width, height), "#171717")
        draw = ImageDraw.Draw(im)
        draw.line((column, 0, column, height), fill="#565656", width=2)
        for side, (label, times, prefixes, seconds) in enumerate(arms):
            x, n = side * column + pad, counts[side]
            draw.text((x, 21), f"Qwen3-1.7B / {label}", font=title, fill="#fafafa", anchor="lt")
            rows = wrap(prefixes[n])
            for i, row in enumerate(rows):
                draw.text((x, body_y + i*27), row, font=body, fill="#ededed", anchor="lt")
            if n < len(times):
                cx = x + int(draw.textlength(rows[-1], font=body)) + 2
                cy = body_y + (len(rows)-1)*27
                draw.rectangle((cx, cy, cx+9, cy+20), fill="#afafaf")
            else:
                caption = f"{n} tokens in {seconds:.2f} s  |  {n/seconds:.2f} tokens/s"
                draw.text((x, height-66), caption, font=stats, fill="#ccc", anchor="lt")
        draw.text((width-pad, height-23), "4× playback", font=foot, fill="#a0a0a0", anchor="rt")
        return im

    count = math.ceil(max(arm[1][-1] for arm in arms) * 10/4) + 1
    palette = frame((90, 90)).quantize(colors=160)
    frames, durations, previous = [], [], None
    for i in range(count):
        counts = tuple(bisect.bisect_right(times, i*4/10) for _,times,_,_ in arms)
        duration = 600 if i == 0 else 4500 if i == count-1 else 100
        if counts == previous:
            durations[-1] += duration
        else:
            frames.append(frame(counts).quantize(palette=palette, dither=Image.Dither.NONE))
            durations.append(duration)
            previous = counts
    frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, disposal=1, optimize=True)
    rates = [len(times)/seconds for _,times,_,seconds in arms]
    print(f"{output}: {rates[0]:.6f} → {rates[1]:.6f} tokens/s "
          f"({100*(rates[1]/rates[0]-1):+.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("specdec-demo.gif"))
    render(parser.parse_args().out)

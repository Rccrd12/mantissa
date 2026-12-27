#!/usr/bin/env python3
"""shots.js's pictures and two frames of the demo GIF, their corners rounded, into docs/media: python3 compose.py SHOTS.
Also assets/why-speed.svg, the README's speed table (code) as bars."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO, SHOTS = Path(__file__).resolve().parents[2], Path(sys.argv[1])
MEDIA = REPO / "docs/media"
TERMINAL = 157                               # the GIF's frame where the corrected script is about to run


def rounded(im, r: int = 24):
    mask = Image.new("L", (im.width * 2, im.height * 2))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width * 2 - 1, im.height * 2 - 1), r * 2, fill=255)
    out = im.convert("RGBA")
    out.putalpha(mask.resize(im.size, Image.LANCZOS))
    return out


def save(im, name: str):
    im.save(MEDIA / name, optimize=True)


for name in ("why-simple", "why-models", "why-files", "why-ask"):
    save(rounded(Image.open(SHOTS / f"{name}.png")), f"{name}.png")

a, b = (rounded(Image.open(SHOTS / f"phone-{i}.png"), 56) for i in (1, 2))
both = Image.new("RGBA", (a.width + 60 + b.width, a.height))
both.paste(a, (0, 0))
both.paste(b, (a.width + 60, 0))
save(both, "why-anywhere.png")

gif = Image.open(MEDIA / "mantissa-demo.gif")
gif.seek(gif.n_frames - 1)
save(rounded(gif.convert("RGB").crop((438, 0, 1920, 1131))), "why-live.png")   # (the chat and the Preview)
gif.seek(TERMINAL)
save(rounded(gif.convert("RGB").crop((585, 115, 1790, 700))), "why-terminal.png")

# the README's table, writing code, Qwen4 and Mistral 2026-12-27, the others 2026-12-23 and 24: Mantissa, llama.cpp
ROWS = [("Qwen4-35B-A3B", "GSQ-RCO IQ3_XXS", 134, 63), ("Mistral 5 Nano 95B-A7B", "GSQ-RCO IQ2_XXS", 83, 32),
        ("Gemma 4 26B-A4B", "UD-Q4_K_XL", 80, 64),
        ("GLM-4.7-Flash", "UD-Q4_K_XL", 49, 35), ("Inkling 2 Mini", "UD-Q4_K_XL", 43, 29)]
old = (REPO / "assets/qwen4-35b-8gb-bench.svg").read_text(encoding="utf-8")
style = old[old.index("<style>"):old.index("</style>") + 8]
X, W = 250, 600
H = 120 + len(ROWS) * 62 + 40
label = "Writing code on an 8 GB laptop GPU, in tok/s, Mantissa against llama.cpp b13654 tuned: " + "; ".join(
    f"{n} {q} {m} against {c}" for n, q, m, c in ROWS)
bar = lambda cls, y, v: f'<rect class="{cls}" x="{X}" y="{y}" width="{v / ROWS[0][2] * W:.1f}" height="20" rx="4"/>'
s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {H}" width="960" height="{H}" role="img" aria-label="{label}">',
     style, f'<rect class="bg" width="960" height="{H}" rx="12"/>',
     '<text class="h" x="24" y="40">Writing code on an 8 GB laptop GPU</text>',
     '<rect class="hi" x="24" y="60" width="14" height="14" rx="3"/><text class="t2" x="46" y="72">Mantissa</text>',
     '<rect class="lo" x="124" y="60" width="14" height="14" rx="3"/>',
     '<text class="t2" x="146" y="72">llama.cpp b13654, its expert cache on and tuned · tokens per second, higher is better</text>']
for i, (name, quant, ours, theirs) in enumerate(ROWS):
    y = 104 + i * 62
    s += [f'<text class="n1" x="24" y="{y + 16}">{name}</text><text class="t3" x="24" y="{y + 34}">{quant}</text>',
          bar("hi", y, ours), f'<text class="v1" x="{X + ours / ROWS[0][2] * W + 8:.1f}" y="{y + 15}">{ours}</text>',
          bar("lo", y + 22, theirs), f'<text class="v2" x="{X + theirs / ROWS[0][2] * W + 8:.1f}" y="{y + 37}">{theirs}</text>']
s.append(f'<text class="t3" x="24" y="{H - 18}">RTX 5070 Laptop 8 GB · 32 GB of RAM · the same file in both engines · Qwen4 and Mistral with 2.2.0 on 2026-12-27, the others 2026-12-23 and 24</text></svg>')
(REPO / "assets/why-speed.svg").write_text("".join(s) + "\n", encoding="utf-8")

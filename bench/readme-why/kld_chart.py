#!/usr/bin/env python3
"""assets/qwen4-kld-vs-llama.svg from bench/kld.md's figures of 2026-12-27: python3 kld_chart.py."""
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets"
TEXTS = [("All four texts", "8,196 positions"), ("English", "wikitext-2, 8K tokens"), ("Italian", "Wikipedia, 8K tokens"),
         ("Code", "Python and C++, 8K tokens"), ("A 32K-token text", "wikitext-2")]
# (title, note, decimals, [(the bar's class, name, a value a text)])
PANELS = [
    ("The same file in both engines: IQ3_XXS", "distance from llama.cpp with an F16 cache", 4,
     [("hi", "Mantissa, IQ3_XXS", (0.0289, 0.0224, 0.0430, 0.0260, 0.0242)),
      ("lo", "llama.cpp, IQ3_XXS", (0.0252, 0.0190, 0.0382, 0.0226, 0.0210))]),
    ("The two files: distance from a better quant", "UD-Q4_K_XL, read by llama.cpp with an F16 cache", 3,
     [("hi", "Mantissa, IQ3_XXS", (0.151, 0.120, 0.239, 0.129, 0.116)),
      ("lo", "llama.cpp, IQ3_XXS", (0.149, 0.121, 0.237, 0.124, 0.114)),
      ("hi2", "Mantissa, Gyro-M-fast", (0.243, 0.223, 0.407, 0.142, 0.201))])]
X, W = 300, 560

old = (ASSETS / "qwen4-35b-8gb-bench.svg").read_text(encoding="utf-8")
style = old[old.index("<style>"):old.index("</style>") + 8]
s, y = [], 116
for title, note, digits, series in PANELS:
    s.append(f'<text class="t1" x="24" y="{y + 16}">{title}</text><text class="t2" x="24" y="{y + 36}">{note}</text>')
    y += 54
    top, most = y, max(max(v) for _, _, v in series)
    for i, (name, sub) in enumerate(TEXTS):
        s.append(f'<text class="n1" x="24" y="{y + 13}">{name}</text><text class="t3" x="24" y="{y + 28}">{sub}</text>')
        for cls, _, values in series:
            w = values[i] / most * W
            s.append(f'<path class="{cls}" d="M{X},{y} H{X + w - 4:.1f} q4,0 4,4 v6 q0,4 -4,4 H{X} Z"/>'
                     f'<text class="{"v2" if cls == "lo" else "v1"}" x="{X + w + 8:.1f}" y="{y + 12}">{values[i]:.{digits}f}</text>')
            y += 16
        y += 14
    s.append(f'<line class="axis" x1="{X}" y1="{top - 4}" x2="{X}" y2="{y - 10}"/>')
    y += 14
H = y + 24
label = "KL divergence on Qwen4-35B-A3B, in nats, lower is closer. " + " ".join(
    f"{title}, {note}: " + "; ".join(f"{n} {v[0]:.{d}f}" for _, n, v in series) + "." for title, note, d, series in PANELS)
key = "".join(f'<rect class="{c}" x="{x}" y="80" width="14" height="14" rx="3"/><text class="t2" x="{x + 22}" y="92">{n}</text>'
              for x, (c, n, _) in zip((24, 190, 356), PANELS[1][3]))
(ASSETS / "qwen4-kld-vs-llama.svg").write_text(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {H}" width="960" height="{H}" role="img" aria-label="{label}">{style}'
    f'<rect class="bg" width="960" height="{H}" rx="12"/><text class="h" x="24" y="40">How close the answers stay: Qwen4-35B-A3B</text>'
    f'<text class="t2" x="24" y="62">KL divergence in nats, lower is closer, with a 4-bit KV cache (q4_0) in every bar</text>{key}{"".join(s)}'
    f'<text class="t3" x="24" y="{H - 16}">RTX 5070 Laptop 8 GB · Mantissa 2.2.0 · llama.cpp b13654 · 2026-12-27 · bench/kld.md</text></svg>\n', encoding="utf-8")

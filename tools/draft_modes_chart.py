"""tools/draft_modes_chart.py - the README's chart of the four Drafting modes (Auto, DFlash 2, MTP, Off), from the
results.json of a tools/dflash2_bench.py run with --arms auto,df,mtp3p,off: the median tok/s of each mode on each prompt.

    python tools/draft_modes_chart.py <out>/results.json --gpu "RTX 5070 Laptop 8 GB" --quant "GSQ-RCO IQ3_XXS" \\
        --engine "Mantissa 2.0.1 (abc1234)" --date 2026-12-09 [--svg assets/qwen4-drafting-modes.svg]

The style is the README's other charts' (assets/inkling2-mini-8gb-bench.svg): light and dark from the reader's theme,
Auto - the default when both drafters are on the PC - in blue, the other modes in gray, each bar named and numbered.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ARMS = [("auto", "Auto"), ("df", "DFlash 2"), ("mtp3p", "MTP"), ("off", "Off")]
PROMPTS = [("code", "Writing code", "a Python class with tests, greedy"),
           ("chat", "Chat", "a trip to Florence, greedy"),
           ("math", "Math, step by step", "two trains, greedy"),
           ("bconv", "basalt-bench conversation", "its prompt and sampling, temperature 0.6"),
           ("bprose", "basalt-bench prose", "its prompt and sampling, temperature 0.6"),
           ("bstruct", "basalt-bench structured output", "JSON, greedy")]
STYLE = """<style>
svg{--bg:#ffffff;--t1:#191919;--t2:#666666;--hi:#257de0;--lo:#c4c4c4;--axis:#d0d0d0}
@media (prefers-color-scheme: dark){svg{--bg:#0d1117;--t1:#efefef;--t2:#9c9c9c;--hi:#338ced;--lo:#4a4f57;--axis:#3a3f47}}
.bg{fill:var(--bg)}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
.h{font-size:22px;font-weight:700;fill:var(--t1)}
.t1{font-size:16px;font-weight:600;fill:var(--t1)}
.t2{font-size:13px;fill:var(--t2)}
.t3{font-size:12px;fill:var(--t2)}
.n1{font-size:14px;font-weight:700;fill:var(--t1)}
.m1{font-size:12px;font-weight:700;fill:var(--t1)}
.m2{font-size:12px;fill:var(--t2)}
.v1{font-size:13px;font-weight:700;fill:var(--t1)}
.v2{font-size:13px;fill:var(--t1)}
.hi{fill:var(--hi)}.lo{fill:var(--lo)}
.axis{stroke:var(--axis);stroke-width:1}
</style>"""


def medians(results: dict) -> dict:
    """{(arm, prompt): median tok/s} over the runs that wrote a figure."""
    out = {}
    for key, runs in results.items():
        arm, prompt = key.split("|")
        v = [r["tps"] for r in runs if "tps" in r]
        if v:
            out[(arm, prompt)] = statistics.median(v)
    return out


def svg(med: dict, footer: str, title: str) -> str:
    prompts = [p for p in PROMPTS if any((a, p[0]) in med for a, _ in ARMS)]
    vmax = max(med.values())
    X0, XW, BAR, GAP = 360, 480, 12, 3
    parts, y = [], 128
    for key, name, note in prompts:
        top = y
        parts.append(f'<text class="n1" x="24" y="{y + 13}">{name}</text><text class="t3" x="24" y="{y + 29}">{note}</text>')
        for i, (arm, label) in enumerate(ARMS):
            v = med.get((arm, key))
            by = y + i * (BAR + GAP)
            hi = arm == "auto"
            parts.append(f'<text class="{"m1" if hi else "m2"}" x="{X0 - 10}" y="{by + 10}" text-anchor="end">{label}</text>')
            if v is None:
                parts.append(f'<text class="m2" x="{X0 + 8}" y="{by + 10}">not measured</text>')
                continue
            x1 = X0 + v / vmax * XW
            r = 4
            parts.append(f'<path class="{"hi" if hi else "lo"}" d="M{X0},{by} H{x1 - r:.1f} Q{x1:.1f},{by} {x1:.1f},{by + r} '
                         f'V{by + BAR - r} Q{x1:.1f},{by + BAR} {x1 - r:.1f},{by + BAR} H{X0} Z"><title>{label}: {v:.1f} tok/s</title></path>')
            parts.append(f'<text class="{"v1" if hi else "v2"}" x="{x1 + 8:.1f}" y="{by + 10}">{v:.1f}</text>')
        y += len(ARMS) * (BAR + GAP) - GAP
        parts.append(f'<line class="axis" x1="{X0}" y1="{top - 3}" x2="{X0}" y2="{y + 3}"/>')
        y += 22
    H = y + 26
    desc = "; ".join(f"{name}: " + ", ".join(f"{label} {med[(arm, key)]:.1f}" for arm, label in ARMS if (arm, key) in med)
                     for key, name, _ in prompts)
    head = (f'<text class="h" x="24" y="40">{title}</text>'
            '<text class="t1" x="24" y="84">Decode with each Drafting setting</text>'
            '<text class="t2" x="24" y="104">tokens per second, higher is better; the medians of interleaved runs</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {H}" width="960" height="{H}" role="img" '
            f'aria-label="{title}, decode in tok/s with each Drafting setting. {desc}">{STYLE}'
            f'<rect class="bg" width="960" height="{H}" rx="12"/>{head}{"".join(parts)}'
            f'<text class="t3" x="24" y="{y + 6}">{footer}</text></svg>\n')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--svg", default="assets/qwen4-drafting-modes.svg")
    ap.add_argument("--title", default="", help="default: Qwen4-35B-A3B <quant> on an 8 GB laptop GPU: the drafters "
                    "(every tok/s chart names its quant in the title)")
    ap.add_argument("--gpu", default="RTX 5070 Laptop 8 GB · Core Ultra 9 285H · 32 GB DDR5 · Windows 11")
    ap.add_argument("--quant", default="GSQ-RCO IQ3_XXS")
    ap.add_argument("--engine", required=True, help="Mantissa's version and commit, for the footer")
    ap.add_argument("--date", required=True)
    a = ap.parse_args(argv)
    med = medians(json.loads(Path(a.results).read_text(encoding="utf-8")))
    if not med:
        raise SystemExit(f"{a.results}: no run wrote a tok/s figure")
    title = a.title or f"Qwen4-35B-A3B {a.quant} on an 8 GB laptop GPU: the drafters"
    if a.quant not in title:
        raise SystemExit(f"--title must name the quant ({a.quant}): a tok/s figure is never shown without it")
    footer = f"{a.gpu} · {a.quant} · {a.engine} · measured {a.date} · details in bench/drafting-modes.md"
    Path(a.svg).write_text(svg(med, footer, title), encoding="utf-8")
    print("\n".join(f"{p:8} " + "  ".join(f"{label} {med.get((arm, p), float('nan')):6.1f}" for arm, label in ARMS)
                    for p, _, _ in PROMPTS))
    print("written:", a.svg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

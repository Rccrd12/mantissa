# KLD of Qwen4-35B-A3B: the first two measurements

With Mantissa 2.0.0 and 2.0.2 dev against an earlier llama.cpp. The current one, and how it is measured, is in [bench/kld.md](../kld.md).

## Measured (2026-12-12)

**RTX 5070 Laptop (8 GB), 32 GB of RAM, Windows.** ISTA-DASLab's GSQ-RCO IQ3_XXS, Mantissa 2.0.2 dev (`86d3670`, main
after #135, built on the laptop), llama.cpp `5535733` and the same texts as on 2026-12-09 (their sha256 checked). 8,196
positions on the four texts; KL against llama.cpp with an F16 cache:

| | Mean KLD (nats) | 99th pct | Same top-1 | Perplexity |
|---|---:|---:|---:|---:|
| **Mantissa, q4_0 cache** | **0.0271 ± 0.0008** | 0.258 | 93.55% | +0.45% |
| llama.cpp, q4_0 cache | 0.0257 ± 0.0008 | 0.253 | 93.88% | +0.46% |

| By text (mean KLD) | wiki | it | code | long (32K) |
|---|---:|---:|---:|---:|
| Mantissa q4_0 | 0.0202 | 0.0436 | 0.0251 | 0.0196 |
| llama.cpp q4_0 | 0.0190 | 0.0394 | 0.0243 | 0.0200 |

| `long` by depth (sampled positions) | 0-2K | 2-8K | 8-16K | 16-24K | 24-32K |
|---|---:|---:|---:|---:|---:|
| Mantissa q4_0 | 0.0249 | 0.0220 | 0.0204 | 0.0186 | 0.0168 |
| llama.cpp q4_0 | 0.0186 | 0.0204 | 0.0220 | 0.0191 | 0.0189 |

Mantissa is about 5% further than llama.cpp, within two standard errors: the same quality on this file, as on
2026-12-09 (0.0268) with Mantissa 2.0.0, before 2.0.1's fused prompt kernels. llama.cpp's numbers are the same as then,
the same build on the same texts. Mantissa's KLD does not grow with the depth. Its two paths against F16, prompt /
decode: wiki 0.0222 / 0.0183, it 0.0359 / 0.0512, code 0.0267 / 0.0236, long 0.0199 / 0.0156; on `it` the decode part
is further, as on 2026-12-09 for both engines in the second half of that text. Between the two q4_0 caches the KL is
0.0311 ± 0.0009, 93.25% the same top-1 (0.031 on 2026-12-09). Mantissa's furthest positions: 6272 (0.559), 1760
(0.428), 1632 (0.361). The runs took about 9 minutes.

## Measured before (2026-12-09)

**RTX 5070 Laptop (8 GB), 32 GB of RAM, Windows.** ISTA-DASLab's GSQ-RCO IQ3_XXS (the setup's recommendation for this
card), Mantissa 2.0.0 as installed, llama.cpp `5535733`. 8,196 positions on the four texts; KL against llama.cpp with
an F16 cache:

| | Mean KLD (nats) | 99th pct | Same top-1 | Perplexity |
|---|---:|---:|---:|---:|
| **Mantissa, q4_0 cache** | **0.0268 ± 0.0007** | 0.261 | 93.66% | +0.96% |
| llama.cpp, q4_0 cache | 0.0257 ± 0.0008 | 0.253 | 93.88% | +0.46% |

| By text (mean KLD) | wiki | it | code | long (32K) |
|---|---:|---:|---:|---:|
| Mantissa q4_0 | 0.0213 | 0.0398 | 0.0245 | 0.0217 |
| llama.cpp q4_0 | 0.0190 | 0.0394 | 0.0243 | 0.0200 |

Mantissa is 4.5% further than llama.cpp, about one standard error: the same quality on this file. Its KLD does not grow
with the depth (`long`: 0.026 in the first 2K, 0.021 past 24K). The first 2K were measured with every position kept,
2,048 instead of 128: 0.0264 ± 0.0015 for Mantissa and 0.0241 ± 0.0013 for llama.cpp, the same median (0.0063 and
0.0062); the 128 sampled positions had given 0.030 against 0.019, because of one outlier at position 1760. Its decode path scores like its prompt path; in `it`
the second half of the text is further on both engines (Mantissa 0.046 against 0.034, llama.cpp 0.042 against 0.037 at
the same positions), so it is the text, not the path. Between the two q4_0 caches the KL is 0.031, a little more than
each one's distance from F16: two independent quantization errors (the engines rotate differently). Not measured:
the run-to-run noise of one engine, Mantissa with an F16 cache, and the distance from BF16. The whole run took 16
minutes; the RAM available fell to 1.5 GB for a few seconds while llama.cpp loaded the experts.

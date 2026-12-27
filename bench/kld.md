# KLD: Mantissa against llama.cpp on the same GGUF

How far Mantissa's next-token distributions are from llama.cpp's when both read the same quantized model. Until now
Mantissa's answers were checked by bit-for-bit parity of its kernels, by the top-1 / top-5 agreement with llama.cpp's
greedy output (`bench/qwen4-quants.md`), by needle-in-a-haystack at 32K-128K and by reading its Italian. None of
these says how much probability moves where the two engines agree on the top token. The Kullback-Leibler divergence
does: 0 when the distributions are the same, in nats, averaged over every position of a real text.

## Measured (2026-12-12)

**RTX 5070 Laptop (8 GB), 32 GB of RAM, Windows.** ISTA-DASLab's GSQ-RCO IQ3_XXS, Mantissa 2.0.2 dev (`86d3670`, main
after #135, built on the laptop), llama.cpp `5535733` and the same texts as on 2026-12-09 (their sha256 checked). 8,196
positions on the four texts; KL against llama.cpp with an F16 cache:

<p align="center"><img src="../assets/qwen4-kld-vs-llama.svg" width="860" alt="Mantissa and llama.cpp, each with a 4-bit KV cache, against llama.cpp with an F16 cache: mean KL divergence by text and by depth"></p>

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

## What is measured

One GGUF (Qwen4-35B-A3B, the quant Mantissa's setup installed), three teacher-forced runs on the same token ids:

| Run | Engine | KV cache |
|---|---|---|
| `ref` | llama.cpp (`tools/llm_logits_dump.cpp`) | F16 |
| `llama` | llama.cpp | q4_0 for K and V |
| `mantissa` | Mantissa (`mantissa generate --dump-logits`) | `--kv q4_0` |

Both 4-bit caches rotate K and V with a Hadamard transform before quantizing them: Mantissa always, llama.cpp by
default since its attention-rotation change (`LLAMA_ATTN_ROT_DISABLE=1` turns it off; the script leaves it on). Only
the 10 sparse-attention layers of the 40 have a KV cache; the GatedDeltaNet layers keep a state that is not quantized.

For each pair, at every kept position: KL(P_a ‖ P_b), whether the most likely token is the same, whether b's top 5
holds a's top token, and the log-probability of the text's actual next token (the perplexity change). The answer is
`mantissa` against `ref` next to `llama` against `ref`: the same distance means the same quality on that file.
`llama` against `mantissa` is the difference between the two engines with the same 4-bit cache.

Mantissa reads the first part of each text through its batched prompt path and the rest through its decode path
(verify windows with every token committed, `--prefill-until`), so the report gives the two separately: a bug on one
path shows there and not on the other. The drafters are not loaded: they only propose tokens, and the model's own
logits for each committed position are what is scored.

### The texts

| Segment | Text | Tokens | Positions kept | Mantissa's prompt path / decode path |
|---|---|---:|---:|---|
| `wiki` | wikitext-2 test (English Wikipedia), from the start | 8,192 | every 4th: 2,049 | 0-4K / 4K-8K |
| `it` | seven Italian Wikipedia articles | 8,192 | 2,049 | 0-4K / 4K-8K |
| `code` | Mantissa's own Python and C++/CUDA sources | 8,192 | 2,049 | 0-4K / 4K-8K |
| `long` | wikitext-2 test after `wiki` | 32,768 | every 16th: 2,049 | 0-30K / 30K-32K |

`long` is reported by depth too (0-2K, 2-8K, 8-16K, 16-24K, 24-32K): a 4-bit cache that loses precision shows a KLD
growing with the depth. The texts are downloaded once into `<out>/text` (wikitext-2 from Hugging Face, as llama.cpp's
`scripts/get-wikitext-2.sh` gets it; the Italian from it.wikipedia.org's API) and their sha256 is in `meta.json`: copy
that folder to repeat the measurement elsewhere on the same texts.

## Running it

**1. Build `llm_logits_dump` with llama.cpp** (CPU work only, 10-25 minutes; Visual Studio's C++ tools and the CUDA
toolkit, as Mantissa's own build):

```
git clone https://github.com/ggml-org/llama.cpp %USERPROFILE%\llama.cpp-kld
cmake -S tools\kld -B build-kld -DLLAMA_CPP_DIR=%USERPROFILE%\llama.cpp-kld -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build-kld --config Release -j
```

`120` is an RTX 50; 89 for an RTX 40, 86 for an RTX 30. The executable is `build-kld\bin\Release\llm_logits_dump.exe`
(or `build-kld\bin\` with Ninja). With Ninja or Makefiles `--config Release` is ignored and
`-DCMAKE_BUILD_TYPE=Release` is what counts (the CMakeLists picks Release when none is given): a Debug llama.cpp is many
times slower on the CPU.

**2. Close Mantissa** (and anything else on the GPU): the script stops if another program is computing on it.

**3. Run**, from the repository, with the installed config's model:

```
python tools\kld_vs_llama.py --gguf <models>\Qwen4-35B-A3B-...-00001-of-00002.gguf ^
    --dump build-kld\bin\Release\llm_logits_dump.exe --llama-desc "<llama.cpp commit>" --out kld-out
```

`--config` defaults to `mantissa-qwen4-35b.json` beside the repository, else in `%LOCALAPPDATA%\Programs\Mantissa`;
the Mantissa run takes its engine, pack, GGUF, prompt chunk and expert cache from it, with `--kv q4_0 --kv-streaming
off` (`--kv config` keeps the config's own cache, NVFP4 in the Qwen4 setup: what the app runs, whose prompt
attention differs from q4_0's). `--gguf` must be the file that config's `--native` names (the same quant). llama.cpp keeps the routed experts in
RAM and the rest on the GPU (`-ot exps=CPU`).

On the 8 GB laptop with 32 GB of RAM, expect about 30 minutes: 12 runs one after the other (4 texts × 3), each loading
the model, then the scores. The dumps are ~2 GB each and at most three are on the disk at once (~6 GB free needed); each
is deleted once its text is scored. A stopped run resumes where it stopped. `--segments wiki,it` runs only some texts;
`--report-only` writes the report again.

**A higher-precision reference** (`--hq-gguf <BF16 or Q8_0 GGUF>`): a fourth run, llama.cpp on the CPU with an F16 cache,
and every run scored against it too: how far each is from the unquantized model, not only from each other. It needs RAM
for the whole file (BF16: ~70 GB), so a bigger machine than the laptop.

## Mistral 5 Nano and the general engine

`mantissa-nemochonk` (Mistral 5 Nano) and `mantissa-gemma4` (Gemma 4, GLM and the other MoE models) keep their KV cache in
F16, so a 4-bit cache in llama.cpp would be no yardstick for them. There the three runs are llama.cpp with every expert on
the CPU (`ref`), llama.cpp with its own cache of experts on the GPU (`llama`: `--moe-cache-mib`,
`--moe-cache-cpu-share`) and Mantissa, all with an F16 cache, on the same texts and positions. `llama` against `ref` is how
far llama.cpp moves from itself when its experts run elsewhere. `kld_vs_llama.py` picks this from the config's engine.

These two engines write no logits as shipped. `python tools/kld/add_dump.py SOURCES` adds `--dump-logits` to a checkout made
for the measurement, which is then built as usual; the arithmetic stays the engine's own. No numbers yet.

## Comparing two quants

The runs above say how faithfully an engine computes one file, not how good the file is. For two quants of one model, add
a better one as the reference: `--hq-gguf UD-Q4_K_XL.gguf --hq-gpu --also gyro:gyro.json` scores the config's own file and
the one in `gyro.json` against llama.cpp on the Q4, on the same texts and positions.

## Reading the report

`kld-out/report.md` (and `report.json`): one table per pair, by text and in all; Mantissa's two paths; `long` by depth;
the positions with the largest KLD.

* **Mantissa as good as llama.cpp**: its mean KLD against `ref` within about 20% of llama.cpp q4_0's (or within twice
  the standard errors), the same top-1 agreement within a point, a similar 99th percentile, and the decode path no
  worse than the prompt path.
* **Where the numbers sit**: a mean KLD under ~0.005 nats is not noticeable in use; ~0.01-0.05 is the distance of a
  good 4-bit weight quant from BF16; above ~0.1 the answers change visibly. A cache's quantization alone usually stays
  in the low end of that range.
* **What would be a problem**: Mantissa's KLD growing with the depth in `long` where llama.cpp's doesn't (its 4-bit
  cache); the decode path clearly worse than the prompt path (a path that computes differently); a mean like llama.cpp's
  but a much larger 99.9th percentile or maximum (rare positions that break: the report lists them, to read back); a
  perplexity change above about +1%.

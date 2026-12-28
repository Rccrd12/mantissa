# KLD: Mantissa against llama.cpp on the same GGUF

How far Mantissa's next-token distributions are from llama.cpp's when both read the same quantized model. Until now
Mantissa's answers were checked by bit-for-bit parity of its kernels, by the top-1 / top-5 agreement with llama.cpp's
greedy output (`bench/qwen4-quants.md`), by needle-in-a-haystack at 32K-128K and by reading its Italian. None of
these says how much probability moves where the two engines agree on the top token. The Kullback-Leibler divergence
does: 0 when the distributions are the same, in nats, averaged over every position of a real text.

## Measured (2026-12-27)

**RTX 5070 Laptop (8 GB), 32 GB of RAM, Windows.** Qwen4-35B-A3B, Mantissa 2.2.0 (`a66fe829`, built with
`--dump-logits`), llama.cpp b13654. 8,196 positions on the four texts, 2,049 each; mean KL divergence in nats ± standard
error, and how often the most likely token is the same. One run each.

<p align="center"><img src="../assets/qwen4-kld-vs-llama.svg" width="860" alt="KL divergence on Qwen4-35B-A3B with a 4-bit KV cache, in nats, over four texts. From llama.cpp with an F16 cache on the same IQ3_XXS file: Mantissa 0.0289, llama.cpp 0.0252. From the larger UD-Q4_K_XL: IQ3_XXS 0.151 in Mantissa and 0.149 in llama.cpp, Gyro-M-fast 0.243"></p>

**The same file in both engines**, GSQ-RCO IQ3_XXS, against llama.cpp with an F16 cache:

| | Mantissa, q4_0 cache | llama.cpp, q4_0 cache |
|---|---:|---:|
| English (`wiki`) | 0.0224 ± 0.0014, 93.5% | 0.0190 ± 0.0009, 94.1% |
| Italian (`it`) | 0.0430 ± 0.0025, 91.4% | 0.0382 ± 0.0019, 92.3% |
| Code (`code`) | 0.0260 ± 0.0011, 92.9% | 0.0226 ± 0.0010, 93.6% |
| 32K (`long`) | 0.0242 ± 0.0014, 93.9% | 0.0210 ± 0.0014, 94.1% |
| **All** | **0.0289 ± 0.0008, 92.9%** | **0.0252 ± 0.0007, 93.5%** |

Mantissa is 15% further than llama.cpp. Position by position the difference is 0.0038 ± 0.0007: small, but beyond the
error and there on all four texts. Its cause isn't known yet.

| `long` by depth (sampled positions) | 0-2K | 2-8K | 8-16K | 16-24K | 24-32K |
|---|---:|---:|---:|---:|---:|
| Mantissa q4_0 | 0.0299 | 0.0291 | 0.0217 | 0.0221 | 0.0239 |
| llama.cpp q4_0 | 0.0229 | 0.0222 | 0.0206 | 0.0185 | 0.0223 |

Neither grows with the depth. The perplexity of the texts changes by +0.14% with Mantissa and -0.22% with llama.cpp.
Mantissa's two paths, prompt / decode: wiki 0.0259 / 0.0188, it 0.0380 / 0.0481, code 0.0262 / 0.0259, long 0.0244 /
0.0223.

**Two files against a better quant**, UD-Q4_K_XL read by llama.cpp with an F16 cache:

| | IQ3_XXS, Mantissa | IQ3_XXS, llama.cpp q4_0 | IQ3_XXS, llama.cpp F16 | Gyro-M-fast, Mantissa |
|---|---:|---:|---:|---:|
| English | 0.120 ± 0.006, 87.0% | 0.121 ± 0.006, 85.9% | 0.118 ± 0.006, 86.7% | 0.223 ± 0.011, 80.0% |
| Italian | 0.239 ± 0.011, 81.1% | 0.237 ± 0.011, 81.0% | 0.237 ± 0.011, 81.2% | 0.407 ± 0.018, 76.0% |
| Code | 0.129 ± 0.006, 84.3% | 0.124 ± 0.006, 85.0% | 0.125 ± 0.006, 85.6% | 0.142 ± 0.005, 84.9% |
| 32K | 0.116 ± 0.006, 87.1% | 0.114 ± 0.006, 86.8% | 0.113 ± 0.006, 87.1% | 0.201 ± 0.010, 82.8% |
| **All** | **0.151 ± 0.004, 84.9%** | **0.149 ± 0.004, 84.7%** | **0.148 ± 0.004, 85.1%** | **0.243 ± 0.006, 80.9%** |

The engine makes no measurable difference here: Mantissa and llama.cpp on the same file are 0.0019 ± 0.0014 apart. The
file does: Gyro-M-fast is 0.092 ± 0.005 further than IQ3_XXS, 0.168 on Italian and 0.013 on code.

By perplexity, which looks only at the word the text really has next, the two files are level: 6.9% above UD-Q4_K_XL's for
Gyro-M-fast and 6.4% for IQ3_XXS, with Gyro-M-fast ahead on code (10% against 15%).

UD-Q4_K_XL is itself a quant, not the original model. Mantissa ran with a q4_0 cache, the kind llama.cpp has too, not
with the NVFP4 the app uses on an RTX 50. The two measurements before this one are in [the archive](archive/kld.md).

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
for the measurement, which is then built as usual; the arithmetic stays the engine's own. Not measured yet.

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

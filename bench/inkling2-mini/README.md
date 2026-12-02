# Inkling 2 Mini benchmarks: how they were measured

Back to the [README](../../README.md).

Every number here was measured on 2026-12-01 with Unsloth's `Inkling-2-Mini-UD-Q4_K_XL.gguf` unless a row says otherwise, greedy, one engine at a time on an idle GPU, a cold prompt every run.

## 1. RTX 5070 Laptop 8 GB: engines side by side

The machine: a laptop with an RTX 5070 Laptop GPU 8 GB (PCIe 4.0), Intel Core Ultra 9 285H (6 P + 8 E + 2 LP-E cores, no SMT), 32 GB DDR5, Windows 11, CUDA 13.5.

> **Being re-measured.** The Unsloth Studio rows below, the prompt-reading ones above all (60–181 tok/s), don't match what the same laptop gets in daily use: 600–700 tok/s reading with UD-Q3_K_XL and a 64K context. They stay here as the record of that run, but the main README no longer uses their prompt numbers until the comparison is run again.

Prompts: a short chat prompt, and 37K tokens of real source code (the Lumo app) as one user message. Answers of 512 tokens, temperature 0. Each engine got the same GGUF file except the Q3 row.

| Engine | Quant | Context | Decode, short prompt | Read 37K tokens | Decode after it |
|---|---|---:|---:|---:|---:|
| maya-ik2, this fork, 8 GB settings | UD-Q4_K_XL | 64K | 34–38 tok/s | 59 s, 632 tok/s | 31.8 tok/s |
| Unsloth Studio 0.1.926-beta (llama.cpp b12858), the owner's saved settings (`-ot` expert offload, flash-attn on, `--no-op-offload`) | UD-Q3_K_XL | 64K | 19–21 tok/s | 10 min 20 s, 60 tok/s | 17 tok/s |
| Unsloth Studio, the same saved settings with flash-attn turned on (the saved Q4 profile did not start: flash-attn off with a q8 KV cache) | UD-Q4_K_XL | 40K | 14–17 tok/s | 4 min 17 s, 145 tok/s | 18 tok/s |
| Unsloth Studio, automatic settings (adds the DSpark drafter, ~20% acceptance) | UD-Q4_K_XL | 64K | 9.6 tok/s | 3 min 41 s, 169 tok/s | 9.6 tok/s |
| Unsloth Studio, automatic settings, drafter off | UD-Q4_K_XL | 64K | 12.3–12.6 tok/s | | |
| Unsloth Studio, its new LRU expert cache forced on (`--moe-cache-mib auto`) | UD-Q4_K_XL | 64K | 4–5 tok/s | 181 tok/s | 4.8 tok/s |

Notes:
* Studio 0.1.926's LRU expert cache turns itself on only when 25% to 75% of the experts fit on the GPU. On 8 GB about 8% would, so it stays off in automatic mode, and forcing it was slower.
* `--no-op-offload` makes llama.cpp compute the CPU-side experts' prompt work on the CPU too, which is why the Q3 profile reads the long prompt so slowly. It was the owner's everyday profile, so it's reported as is.
* The engine's own prompt speed depends on the chunk it can lend from the expert cache: 4,096-token chunks (`IK2_LEND_CHUNK`, default) read a 5,500-token prompt at ~700 tok/s on this laptop, 2,048 at 522.

### Against upstream and against the hand-picked settings

5,500-token prompt (this repo's `docs/SETTINGS.md`), 131,072 context, 511 tokens generated, two runs each for this fork:

| Build | Settings | Prompt | Decode | Peak VRAM |
|---|---|---:|---:|---:|
| this fork, plug and play | `--model`, `--max-context` | 718.8 / 698.5 tok/s | 35.98 / 34.95 tok/s | 6,982 MiB |
| this fork | the 13 settings Lumo used to pass | 712.8 / 717.9 tok/s | 35.14 / 35.78 tok/s | 6,982 MiB |
| alesha-pro/maya-inkling-mini `main`, Maya v1.1.84 | upstream build | ~780 tok/s | ~15 tok/s | |

Upstream ran about 69% of the expert work on the CPU on this laptop.

## 2. NVIDIA L4 on Colab: four engines

Same machine as below (NVIDIA L4, 12 vCPU / 6 cores, AVX-512, CUDA 13.0), a 5,500-token prompt, 512 tokens generated, a 131,072-token context, no drafter. Smaller cards: an outside process holds the rest of the VRAM, the same amount for every engine; "4 cores" pins the run to 4 CPU cores. The first four engines load the same file, Unsloth's current `Inkling-2-Mini-UD-Q4_K_XL.gguf` (`inkling2_loop`, 17.6 GB). Prompt / decode in tok/s:

| Card | This fork, plug and play | Original maya-inkling-mini | llama.cpp, default `llama-server` | Strata, same GGUF |
|---|---:|---:|---:|---:|
| 24 GB (whole card) | 1,423.6 / **47.27** (every expert in VRAM) | 1,732.4 / **46.70** (every expert in VRAM) | 633.1 / **34.11** | 958 / **32.8** |
| 16 GB | 1,043.5 / **41.75** | 649.3 / **6.98** | 132.6 / **9.68** | 620 / **28.7** |
| 12 GB | 701.3 / **35.66** | 677.8 / **11.37** | 111.1 / **3.49** | 409 / **22.3** |
| 8 GB | 708.1 / **24.49** | 675.4 / **11.42** | out of memory at start (7.0 GiB compute buffer) | 250 / **14.2** |
| 8 GB, 4 cores | 757.2 / **20.10** | 678.3 / **6.56** | out of memory at start | 250 / **12.4** |
| 6 GB | 200.6 / **16.95** | 678.4 / **5.91** | out of memory at start (KV cache) | 209 / **9.5** |
| 4 GB | (not run) | 679 / **5.8** | | |

And Strata with its own pack for each card size (a different quantization: SQ-20 19.4 GB, SQ-15 14.3 GB, SQ-10 10.5 GB), launched as it comes, with its own tuning and drafting choices:

| Card | Pack | Prompt / decode |
|---|---|---:|
| 24 GB | SQ-20 | 1,022 / **32.9** |
| 16 GB | SQ-15 | 1,031 / **32.0** |
| 12 GB | SQ-10 | 1,060 / **35.7** |
| 8 GB | SQ-10 | 728 / **24.8** |
| 8 GB, 4 cores | SQ-10 | 726 / **24.8** |
| 6 GB | SQ-10 | 464 / **17.0** |

Versions: this fork `3e72683` (#9's branch), the original `262540e` (Maya v1.1.84), llama.cpp `92f76e5` (master), Strata's Inkling 2 Mini engine 0.1.71 (CUDA). The two Maya engines ran from the command line (`--tokens`, `--gen`); llama.cpp and Strata through their OpenAI-compatible chat endpoint, which adds a little overhead to theirs. llama.cpp ran with no settings beyond the model and the context, as a new user would start it; tuned expert offload (`-ot`, `--n-cpu-moe`) is not measured here.

After this run, the prompt fixes merged into `main` with #9 (`--chunk 4096` where every expert fits in VRAM, the lent chunk taken from the pool that can lend the most, the cache following the GPU's memory off Windows too) changed this fork's rows:

| Card | Before (`3e72683`) | `main` |
|---|---:|---:|
| 24 GB, prompt | 1,423.6 | **1,855** (the original: 1,732) |
| 6 GB, prompt / decode | 200.6 / 16.95 | 388 / 15.7 |

The other rows were not re-run. At 6 GB the prompt still trails the original (678) and Strata's SQ-10 (464). The 4 GB path came with #11 after this run; on the L4 only the original was measured there, and on the laptop this fork reads a 5,500-token prompt at 255 tok/s and decodes at 22.4. Magnitude hasn't run: Inkling 2 Mini doesn't seem to be in its catalog.

## 3. NVIDIA L4 on Colab, shrunk to smaller cards

[`colab-plug-and-play.ipynb`](colab-plug-and-play.ipynb) builds the engine, downloads the model, and runs `maya-ik2` from the command line with a 5,500-token prompt, `--max-context 131072` and `--gen 512`. Smaller cards are emulated with `IK2_BALLAST_MIB`, VRAM the engine takes for nothing at start. The machine: NVIDIA L4 (23 GB, 72 W, ~300 GB/s), 12 vCPU / 6 cores, CUDA 13.0.

| Run | Free at load | Expert path | Prompt | Decode | What plug and play set |
|---|---:|---|---:|---:|---|
| whole card, plug and play | 21.8 GiB | every expert in VRAM | 1,164.9 | 46.33 | `--threads 6 IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1 IK2_KV=fp8` |
| whole card, `IK2_AUTO=0` | 21.6 GiB | cache | 1,120.1 | 30.26 | (none) |
| ~16 GB, plug and play | | cache | 1,143.3 | 41.05 | the cache-path set below |
| ~12 GB, plug and play | | cache | 757.6 | 36.29 | the cache-path set below |
| ~8 GB, plug and play | | cache | 755.0 | 25.38 | the cache-path set below |
| ~8 GB, plug and play, `IK2_CPU=0` | 7.0 GiB | cache | 758.8 | 19.02 | the same without the CPU lane |
| ~8 GB, the 13 hand-picked settings, `IK2_AUTO=0` | | cache | 201.1 | 16.85 | (none) |
| ~8 GB, `IK2_AUTO=0`, nothing set | 7.0 GiB | cache | | | out of memory at load |

The cache-path set: `--threads 6 IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1 IK2_DENSE=q8 IK2_ROOM_MIB=auto IK2_GATE_TILE=64 IK2_KV=fp8 IK2_KV_GROW=1 --chunk 512 IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1 IK2_UP_MS=5`.

The hand-picked settings read the prompt at 201 tok/s on Linux because they don't include `IK2_KV_GROW`, which is on by default only on Windows: without it the whole 131K KV cache takes its memory at load, and the expert cache has nothing left to lend for big prompt chunks. Plug and play turns it on everywhere on the cache path.

The same notebook confirmed that Unsloth's two GGUF layouts (`inkling2`, before 2026-11-23, and `inkling2_loop`, after) produce the same 64 greedy tokens after the 5,500-token prompt.

## 4. Your own machine

Build `maya-ik2` as in the [quick start](../../README.md#quick-start), then make a prompt file of token ids and run the engine directly. The tokenizer files come from the quick start's `strata_tokenizer.py` step:

```bash
python - <<'PY'
import sys; sys.path.insert(0, "tools")
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir("ik2/tokenizer")
ids = tok.encode(open("docs/SETTINGS.md", encoding="utf-8").read()[:40000])[:5500]
open("prompt-5500.txt", "w").write(",".join(map(str, ids)))
print(len(ids), "tokens")
PY
build/maya-ik2 --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 131072 --tokens @prompt-5500.txt --gen 512
```

The engine prints `prompt: N tokens in S s (X tok/s)` and `generation: N tokens in S s (Y tok/s)`, plus the `plug and play` line with what it chose. Close anything else that uses the GPU first, and on a laptop plug it in. To compare, run llama.cpp or another engine on the same GGUF with the same prompt and context.

If you post numbers, include the GPU and its VRAM, the CPU, the OS, the driver / CUDA version, the context, and the `plug and play` line. Issues and PRs with results from other cards are very welcome, 12 and 16 GB ones especially.

# Inkling 2 Mini on Mantissa: the full guide

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines; a 26B looped MoE, Apache 2.0) runs on Mantissa's `mantissa-ik2` engine, from [Unsloth's GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) as it is. On an 8 GB laptop GPU it decodes **UD-Q4_K_XL** at 34–44 tok/s with a 128K context, about twice the best llama.cpp setup found, and it picks its own settings for the card it finds.

Back to the [README](../../README.md) · the other model: [Qwen4-35B-A3B](qwen4-35b-a3b.md) · every setting: [SETTINGS.md](../SETTINGS.md) · the 24 GB path, the kernels and the model's arithmetic: [INKLING2-MINI.md](../INKLING2-MINI.md) and [INKLING2.md](../INKLING2.md)

- [At a glance](#at-a-glance)
- [Why this exists](#why-this-exists)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [Limits](#limits)

<p align="center"><a href="#against-other-engines"><img src="../../assets/inkling2-mini-8gb-bench.svg" alt="Inkling 2 Mini UD-Q4_K_XL on an RTX 5070 Laptop 8 GB at a 128K context, decode after a 5,500-token prompt and reading that prompt: Mantissa 39.8 tok/s and 1,155 tok/s; llama.cpp b13171 with the best settings that fit 19.4 and 564; the original maya-inkling-mini 14.1 and 812 on 2026-12-02; Unsloth Studio's llama.cpp with its automatic settings 8.4 and 294" width="860"></a></p>

## At a glance

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, decode** | UD-Q4_K_XL, 128K context: 34–44 tok/s. llama.cpp b13171 with the best expert offload that fits decodes 18–20, Unsloth Studio's automatic settings 5–11 | The experts stay in RAM with a VRAM cache of the ones in use. The CPU computes the ones that miss instead of copying them over PCIe. A whole token is one CUDA graph |
| **8 GB laptop, reading a long prompt** | UD-Q4_K_XL: a 37K-token prompt in 27 s, against 1 min 10 s for tuned llama.cpp b13171 | Big lent chunks; the next layer's experts are copied while the GPU computes the current one |
| **16 and 12 GB** (L4) | UD-Q4_K_XL: 42.2 and 37.0 tok/s | The cache holds most of what the text uses, and the CPU computes the rest at the same time |
| **24 GB** | UD-Q4_K_XL: a tie with the original engine, 47.2 against 46.7 tok/s | Every expert fits in VRAM: the original engine's path |
| **4 and 6 GB** (L4) | UD-Q4_K_XL: 14.1 and 16.4 tok/s. Prompts at 893 tok/s on 6 GB, but 375 on 4 GB against the original engine's 679 | A small cache lends almost all of itself to the prompt; on 4 GB it is too small to lend big chunks |
| **Setup** | The model and a context size are all it needs | At load it measures the free VRAM, the PCIe link and the CPU, picks the settings and prints them |

Measured on the laptop below, and on cards from 4 to 24 GB simulated on an L4 ([On other card sizes](#on-other-card-sizes)). Numbers from other cards are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

## Why this exists

Inkling 2 Mini is a 26B looped MoE: 14.7 GiB of experts, 128 per layer, 8 per token. On a card with 8 to 16 GB the usual answer is to push the experts to the CPU, and on an 8 GB laptop that means 18–20 tok/s in llama.cpp with the best expert offload that fits, and 5–11 with Unsloth Studio's automatic settings at 128K. The original engine had an 8 GB mode, but it needed a dozen hand-picked `IK2_*` settings, and the right ones depend on the card, the CPU, the PCIe link and what else is using the GPU.

Mantissa makes that path the default:

* **Plug and play.** At load the engine measures the free VRAM, the host-to-GPU link and the CPU, sets what it needs and prints one line saying what it chose. Anything you set by hand wins.
* **The cache follows the GPU's real free memory.** A 4K monitor or a browser on the same GPU no longer pushes the engine's buffers into system RAM without a word: the cache gives VRAM back and takes it again as the desktop needs it.
* **The context grows with the conversation.** Asking for 128K doesn't shrink the expert cache from the first message.
* **Long prompts in big chunks, with the copies hidden.** 37K tokens in 27 s on the laptop.
* **Down to 4 GB.** An 8 GB laptop made to act as a 4 GB card still decodes at 22–27 tok/s.
* **Unsloth's current GGUF.** Both the original `inkling2` layout and the `inkling2_loop` layout Unsloth switched to on 2026-11-23 load, and give the same tokens.

## Benchmarks

All on an HP Omen laptop: RTX 5070 Laptop GPU 8 GB (PCIe Gen5 x8, 50 W by default and up to 75 W with Dynamic Boost), Core Ultra 9 285H, 32 GB of DDR5, Windows 11, CUDA 13.5. On this laptop runs vary by about 10% with the temperature of the GPU and of the CPU and with what Windows is doing: read every laptop number as a range.

### Against other engines

Every engine on Unsloth's **UD-Q4_K_XL** on the laptop above, on 2026-12-12 (driver 621.47, the median of 3 runs), with no drafter. A 128K context, greedy, 512-token answers, a cold prompt every run, one engine at a time on an idle GPU. The prompts are 53 tokens, 5,500 tokens (`docs/SETTINGS.md`) and 37,000 tokens of real source code, the same tokens for every engine. Mantissa (`86d3670`) ran plug and play (`--model` and `--max-context` only). llama.cpp b13171 ran with the best settings that fit in 8 GB: the experts of looped layers 6–8 on the GPU, `-b 2048 -ub 1024`, a q8_0 KV cache and flash attention. Unsloth Studio's own llama.cpp, b13099, ran with the flags Studio launches. The original engine was measured on 2026-12-02 and is no longer on the laptop ([the exact commands](../../bench/inkling2-mini/README.md#2026-12-12-llamacpp-b13171-and-unsloth-studios-b13099)).

#### Reading prompts

| Engine | 5,500 tokens | 37,000 tokens |
|---|---:|---:|
| **Mantissa 2.0.2 dev** | **1,155 tok/s** | **1,359 tok/s** (27 s) |
| llama.cpp b13171, best settings that fit | 564 tok/s | 530 tok/s (1 min 10 s) |
| The original maya-inkling-mini, 2026-12-02 | 812 tok/s | |
| Unsloth Studio's llama.cpp b13099, its automatic settings | 294 tok/s | 381 tok/s (1 min 37 s) |

#### Decoding speed

| Engine | After a 53 / 5,500 / 37,000-token prompt |
|---|---:|
| **Mantissa 2.0.2 dev** | **44.2 / 39.8 / 34.2** |
| llama.cpp b13171, best settings that fit | 19.6 / 19.4 / 17.9 |
| The original maya-inkling-mini, 2026-12-02 | – / 14.1 / – |
| Unsloth Studio's llama.cpp b13099, its automatic settings | 10.8 / 8.4 / 5.3 |

What it says:

* **Decode:** 1.9–2.3× llama.cpp's best settings at 128K, 4–6.5× Unsloth Studio's automatic settings, and about 2.8× the original engine, which ran 59% of the expert picks on the CPU on this laptop.
* **Reading prompts:** 2.0–2.6× tuned llama.cpp at 128K. On 2026-12-02 llama.cpp b12858 read the two prompts at 851 and 880 tok/s with `-ub 2048`; b13171 asks 2.7 GB of VRAM for that prompt buffer and doesn't start with it even with one looped layer on the GPU, so it reads in steps of 1,024 tokens. Its decode is a little faster than b12858's 17.1 / 18.3 / 16.6.
* **With a 16K context**, on 2026-12-02 with b12858, llama.cpp fit more experts on the card and got closer: its best settings decode at 20–22 tok/s on UD-Q3_K_XL and UD-Q4_K_XL, and read the 5,500-token prompt at 906–1,004 tok/s, a tie. Mantissa wasn't run at 16K.

**At a 32K context, against llama.cpp's own expert cache**, on 2026-12-23: b13654 with `--moe-cache-fit` and the CPU share its tuner measured best, 200 greedy tokens, no drafter, medians of 3 runs taking turns, in tok/s:

| | Mantissa | llama.cpp b13654, tuned |
|---|---:|---:|
| Writing: code / prose / thinking | **43** / **47** / **49** | 29 / 30 / 31 |
| Writing after an 8,000-token prompt | **43** | 28 |
| Reading that prompt | **1,282** | 728 |

The CPU now computes the NVFP4 experts with 16-bit integers, about 10% more writing speed on the same laptop with the same answers, token for token.

The 2026-12-02 rows, UD-Q3_K_XL, Unsloth Studio with its drafter on and llama.cpp's own LRU expert cache among them, are in the [bench notes](../../bench/inkling2-mini/README.md).

### Drafting

On 8 GB Mantissa decodes without a drafter. Thinking Machines' DSpark drafter helps only where every expert is in VRAM: on the 8 GB laptop it decoded 17–18 tok/s against 32 without it, since drafted tokens pull many more experts to the CPU. On a 24 GB card it helps, up to 212 tok/s ([On other card sizes](#on-other-card-sizes)).

### Quality

The model is computed as the GGUF holds it, with no pruning and no requantizing: the NVFP4 experts of layers 0 to 19 are Thinking Machines' own 4-bit codes, as Unsloth's file carries them. The FP8 KV cache, which plug and play turns on only when the context needs it, moved 5 of 48 top-1 tokens off a float64 reference, where FP16 moved none; `IK2_KV=f16` keeps FP16 where it fits. A KL divergence against llama.cpp, as [Qwen4's](qwen4-35b-a3b.md#quality), isn't measured yet.

### When the RAM is short

The experts the card can't hold stay pinned in RAM, 14.7 GiB of them: keep about 16 GB free, so 32 GB in the PC. With 16 GB of RAM and a card under 24 GB, UD-Q4_K_XL doesn't start and the setup recommends Gyro-S, 7.7 GB. A PC with 16 GB of RAM isn't measured yet.

### On other card sizes

The smaller cards here are simulated: the laptop or an L4 with part of its VRAM held back.

**The laptop as a smaller card.** VRAM taken at start with `IK2_BALLAST_MIB`, plug and play, UD-Q4_K_XL, 128K context, the 5,500-token prompt:

| Card | Free VRAM at load | Prompt | Decode |
|---|---:|---:|---:|
| 8 GB (the laptop as it is) | 6.84 GiB | 1,155 tok/s | 39.8 tok/s |
| ~6 GB | ~5.3 GiB | 241 tok/s | 27.4 tok/s |
| 4 GB | ~3.6 GiB | 468 tok/s | 24.8 tok/s |

The 8 and 4 GB rows are from 2026-12-12, the median of 3 runs; after a 53 and a 37,000-token prompt the 4 GB case decodes 27.1 and 21.7 tok/s and reads the long prompt at 501 tok/s. The 6 GB row is from an earlier build, whose prompt reading was slower. With 2.8 GiB free the engine doesn't start: the cache needs a floor next to the dense weights. More rows are in the [bench notes](../../bench/inkling2-mini/README.md#the-laptop-as-a-smaller-card).

**Three engines on one card, from 24 GB down to 4 GB.** A Colab NVIDIA L4 (23 GB, 6 cores / 12 vCPU), every engine with a 131K context, the same 5,500-token prompt and 512 tokens to write, with no drafter. Smaller cards were made by holding the rest of the VRAM, the same for every engine, and every engine started as a new user would start it: the original maya-inkling-mini with only `IK2_KV=fp8`, llama.cpp with only the model and the context. All three load the same **UD-Q4_K_XL** file (17.6 GB). Decode in tok/s:

<p align="center"><img src="../../assets/inkling2-mini-l4-engines.svg" alt="Out of the box, decode speed on one NVIDIA L4 with VRAM held back to act as 24, 16, 12, 8 and 6 GB cards. Mantissa: 47.2, 42.2, 37.0, 25.4, 16.4 tok/s. Original maya-inkling-mini as it starts: 46.7, 7.0, 11.4, 11.4, 5.9. Plain llama-server: 34.1, 9.7, 3.5, then does not start." width="860"></p>

| Free VRAM | **Mantissa** | Original maya-inkling-mini | llama.cpp, default `llama-server` |
|---|---:|---:|---:|
| 24 GB (whole card) | **47.2** | 46.7 | 34.1 |
| 16 GB | **42.2** | 7.0 | 9.7 |
| 12 GB | **37.0** | 11.4 | 3.5 |
| 8 GB | **25.4** | 11.4 | doesn't start |
| 8 GB, 4 CPU cores | **20.8** | 6.6 | doesn't start |
| 6 GB | **16.4** | 5.9 | doesn't start |
| 4 GB | **14.1** | 5.8 | – |

What it says:

* **On the same file, out of the box, Mantissa is ahead from 16 GB down:** 2–6× the original engine started without its 8 GB settings, and llama.cpp's defaults don't start below 12 GB. At 24 GB it ties the original, since both keep every expert in VRAM.
* **Prompt reading is ahead down to 6 GB and behind at 4 GB:** 1,392–1,622 tok/s from 16 to 8 GB, 893 at 6 GB, 375 at 4 GB against the original's 679.
* **Differences under ~5% are ties.** llama.cpp's defaults don't fit a 131K context at 8 GB or less; tuned offload isn't measured on the L4.

Mantissa's column is from 2026-12-02 with the [L4 notebook](../../bench/inkling2-mini/colab-l4-main-refresh.ipynb), the others from 2026-12-01. The L4 is a 72 W server card on a 6-core VM, so real cards with the same VRAM and a desktop CPU should all do better. With about 7 GiB or more free, prompts are read in 8,192-token chunks, which can cost 3–9% of the decode in the 8, 12 and 16 GB rows, for prompts up to 55% faster. Full table with prompt speeds, versions and commits: [bench/inkling2-mini](../../bench/inkling2-mini/README.md#2-nvidia-l4-on-colab-three-engines). The [plug and play notebook](../../bench/inkling2-mini/colab-plug-and-play.ipynb) shows what the engine picks on each card size.

**24 GB: the original engine's path.** All 3,072 experts, the dense weights and an FP8 KV cache fit on one 24 GB card, with up to 344K context. The original project measured on one RTX 3090 at 300 W, UD-Q4_K_XL:

| Text, greedy | Plain decode | With the DSpark drafter | llama.cpp b12590 |
|---|---:|---:|---:|
| Prose | 126 tok/s | 131 tok/s | 57.0 tok/s |
| New code | 125 tok/s | 149 tok/s | |
| Editing a document | 124 tok/s | 212 tok/s | |
| A 64K-token document | 104 tok/s | 125 tok/s | 42.7 tok/s |

The configs for that path are in [`docs/inkling2-mini/`](../inkling2-mini/), and the [guide](../INKLING2-MINI.md) has the build and how the kernels work. The original project has kept going since: it also runs ISTA's GSQ-RCO quants and a `Q8_0` DSpark drafter, which Mantissa doesn't have yet. For a 24 GB card and no need for the 8 GB work, [the original project](https://github.com/alesha-pro/maya-inkling-mini) is the place to look.

## Quick start

### Windows: the app, nothing to build

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. The engines come compiled: the NVIDIA driver 580 or newer is all it needs. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu and pick **Inkling 2 Mini** when the setup asks which model. It shows the size before downloading Unsloth's UD-Q4_K_XL, 17.6 GB.
3. Chat on its page, or point other apps at `http://127.0.0.1:8080/v1`.

A PC already set up with another model adds Inkling 2 Mini from Settings › About › Set up again.

You need:
- an NVIDIA RTX 30 or newer with 4 GB of VRAM or more, 8 GB recommended;
- about 16 GB of free RAM for the experts the card can't hold, so 32 GB in the PC ([When the RAM is short](#when-the-ram-is-short));
- 17.6 GB of disk for the model.

### Linux, or from the source

The same setup, with the engine built on your PC:

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh --setup          # pick Inkling 2 Mini
```

It builds the engine, asks before the download and opens the page on http://127.0.0.1:8080. [SETUP.md](../SETUP.md) has every option, `--inkling-repo` and `--inkling-gguf` for a fine-tune too.

**By hand, without the setup.** You need an NVIDIA GPU with compute capability 8.0 or newer (RTX 30, 40 and 50 series, A100, L4, H100; not Turing or older, so no T4), CUDA 12.8+ (13.x works), CMake 3.21+, Ninja and Python 3.10+. On Windows, run the same commands from a Developer Command Prompt for VS 2022, or 2026 with CUDA 13.2+; [WINDOWS.md](../WINDOWS.md) has the prerequisites.

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub

# the engine: set CMAKE_CUDA_ARCHITECTURES to your GPU (80 A100, 86 RTX 30, 89 RTX 40 / L4, 120 RTX 50)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j --target mantissa-ik2

# the weights (17.6 GB) and the tokenizer files
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check

# an OpenAI- and Anthropic-compatible server on http://127.0.0.1:18000/v1, model "inkling-2-mini"
python serve/server.py --engine mantissa --config docs/inkling2-mini/ik2-mini-auto.json --host 127.0.0.1 --port 18000
```

[`ik2-mini-auto.json`](../inkling2-mini/ik2-mini-auto.json) passes only the model and a 64K context; change `--max-context` to what you need, up to 131072 on 8 GB and 344064 on 24 GB. At start the engine prints what it picked, for example on the 8 GB laptop:

```
plug and play (14.71 GiB of experts, 6.84 GiB free, host -> GPU 23.7 GB/s): IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1
  IK2_DENSE=q8 IK2_ROOM_MIB=auto IK2_GATE_TILE=64 IK2_KV=fp8 --chunk 512 IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1
  IK2_LAZY_MAX=2 IK2_LAZY_PER=1 IK2_UP_MS=5
```

### Using it from other apps

The server speaks the OpenAI and Anthropic APIs, with streaming, tool calls, reasoning effort and pictures (with the image encoder built, see the [guide](../INKLING2-MINI.md#2-build-the-image-encoder-optional)). Through the app the port is 8080, by hand 18000:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

Without `"reasoning_effort": "none"` the model thinks first, and the thinking counts against `max_tokens`.

### Tips for 8 GB cards

* **Plug your monitor into the integrated GPU if you can.** On the test laptop a 4K monitor on the NVIDIA GPU's HDMI port cost 5–8 tok/s, 33 against ~41, because the desktop's windows take VRAM. On the USB-C port, driven by the integrated GPU, the engine gets the whole card.
* **Keep ~16 GB of RAM free.** The experts not in VRAM stay pinned in host memory, 14.7 GiB of them.
* **128K fits.** The KV cache only takes memory as the conversation grows, so a large `--max-context` doesn't slow a short chat down.
* **On Windows,** "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" for `mantissa-ik2.exe` in the NVIDIA Control Panel turns a silent slowdown into a clear error if VRAM ever runs out.

## How it fits in 8 GB

Inkling 2 Mini has 24 layers, and layers 6 to 17 run three times, so a token is 48 layer visits, each with 8 of 128 experts. The experts are 14.7 GiB in UD-Q4_K_XL; an 8 GB card holds about a quarter of them next to the dense weights and the KV cache.

1. **The experts live in pinned RAM, with a VRAM cache of the ones in use.** The cache keeps the experts the text keeps using: in the original project's 8 GB measurement 84% of the picks hit it. It is built from 64 MiB chunks that it gives back when the desktop needs VRAM and takes again later (`IK2_VRAM_FOLLOW`).
2. **The CPU computes the experts that miss.** Copying an expert over PCIe costs more than computing it where it is, so a missed expert runs on the CPU from RAM (AVX2, Q8 and NVFP4) while the GPU runs the cached ones, and background copies refresh the cache without making the GPU wait.
3. **One CUDA graph per token.** The GPU never waits for the host between the embedding and the logits: on the original's resident path a token is 757 launches replayed as one graph, where llama.cpp runs about 7,350 for this model.
4. **Long prompts in lent chunks.** A prompt reads in chunks of up to 4,096 tokens, 8,192 where about 7 GiB or more is free; the next layer's experts are copied while the GPU computes the current one, and during a prompt the cache keeps the looped layers' experts first. On 6 and 4 GB a small cache lends almost all of itself and runs each layer's experts in groups that fit. Every kernel and cuBLAS workspace is set up at load, so a 128K prompt never needs new VRAM halfway through.
5. **The KV cache grows with the conversation** (`IK2_KV_GROW`): memory backs only the rows the chat has reached.
6. **Plug and play** (`IK2_AUTO`) decides all of the above at load from three numbers: the VRAM free next to the experts, the dense weights and the KV at your context, the host-to-GPU bandwidth it measures, and the CPU's kernels and cores. Every choice and its threshold is in [SETTINGS.md](../SETTINGS.md) under `IK2_AUTO`; `IK2_AUTO=0` turns it all off.

## Limits

* **Two machines measured.** One laptop and an L4 with part of its VRAM taken; 6 and 4 GB were only simulated. Real 4–16 GB cards aren't measured yet.
* **The CPU and the RAM matter.** The CPU computes the experts that miss the cache, so fewer cores cost decode (L4 at 8 GB: 25.4 tok/s with 6 cores, 20.8 with 4), and the experts need ~16 GB of free RAM.
* **UD-Q4_K_XL is the measured quant.** The setup also offers unsloth's quants from UD-IQ1_S to UD-Q4_K_M, run end to end only on an RTX 5060 8 GB (13–21 tok/s); `UD-Q8_K_XL` keeps BF16 experts the engine doesn't read.
* **AgentionAI's Gyro-S and Gyro-M are new here.** The engine reads [their GGUFs](https://huggingface.co/agentionai/Inkling-2-Mini-Gyro-GGUF) in place, on the GPU only: an expert outside its cache is copied there, never computed by the CPU. On an RTX 5070 Laptop 8 GB both write 40-43 tok/s, read a 4,400-token prompt at about 1,550 tok/s and find a word hidden in 13,800 tokens. Gyro-S wrote its reasoning as the answer to one long prompt with thinking off; Gyro-M did not. Their quality isn't measured. For pictures, `mantissa-vision` needs a vocabulary file in place of the model's: `python tools/vision_vocab.py Inkling-2-Mini-Gyro-S.gguf inkling-vocab.gguf`.
* **One request at a time on 8 GB.** `--parallel N` works on cards that hold every expert; on smaller ones requests queue.
* **No drafter on 8 GB** ([Drafting](#drafting)).
* **RTX 30 or newer (`sm_80`).** The kernels use instructions Turing and older don't have.
* **Prompt reading at 4 GB.** 375 tok/s on the L4 with 3.6 GiB free, against ~680 for the original engine, which decodes 2.4× slower there.
* **Bigger chunks cost a little decode.** With ~7 GiB or more free, prompts read in 8,192-token chunks: up to 55% faster, decode 3–9% slower. `IK2_LEND_CHUNK=4096` keeps the smaller ones.
* **Decode slows with depth.** On the laptop ~40 tok/s near the start of a chat, ~31 after 37K tokens, ~18 after 123K.

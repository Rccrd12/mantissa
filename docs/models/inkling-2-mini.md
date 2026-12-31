# Inkling 2 Mini on Mantissa: the full guide

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines; a 26B looped MoE, Apache 2.0) runs on Mantissa's `mantissa-ik2` engine, from [Unsloth's GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) as it is. On an 8 GB laptop GPU it writes **UD-Q4_K_XL** at 43–49 tok/s, about 1.5 times llama.cpp with its expert cache tuned, and it picks its own settings for the card it finds.

Back to the [README](../../README.md) · the other model: [Qwen4-35B-A3B](qwen4-35b-a3b.md) · every setting: [SETTINGS.md](../SETTINGS.md) · the 24 GB path, the kernels and the model's arithmetic: [INKLING2-MINI.md](../INKLING2-MINI.md) and [INKLING2.md](../INKLING2.md)

- [At a glance](#at-a-glance)
- [Why this exists](#why-this-exists)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [Pictures](#pictures)
- [Limits](#limits)

<p align="center"><a href="#against-llamacpp"><img src="../../assets/inkling2-mini-8gb-bench.svg" alt="Inkling 2 Mini UD-Q4_K_XL on an RTX 5070 Laptop 8 GB at a 32K context, both engines on the same file: after an 8,000-token prompt Mantissa writes at 43 tok/s and llama.cpp b13654 with its expert cache tuned at 28; they read that prompt at 1,282 and 728 tok/s" width="860"></a></p>

## At a glance

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, writing** | UD-Q4_K_XL, 32K context: 43–49 tok/s, against 28–31 in llama.cpp with its expert cache tuned | The experts stay in RAM with a VRAM cache of the ones in use. The CPU computes the ones that miss instead of copying them over PCIe. A whole token is one CUDA graph |
| **8 GB laptop, reading a long prompt** | UD-Q4_K_XL: 1,282 tok/s on 8,000 tokens, against 728 | Big lent chunks; the next layer's experts are copied while the GPU computes the current one |
| **4 to 24 GB** | It runs on all of them | From 24 GB every expert fits in VRAM; on 4 GB a small cache lends almost all of itself to the prompt |
| **Setup** | The model and a context size are all it needs | At load it measures the free VRAM, the PCIe link and the CPU, picks the settings and prints them |

Measured on the laptop below. Numbers from other cards are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

## Why this exists

Inkling 2 Mini is a 26B looped MoE: 14.7 GiB of experts, 128 per layer, 8 per token. On a card with 8 to 16 GB the usual answer is to push the experts to the CPU, and on the 8 GB laptop that means 15–16 tok/s in llama.cpp as it comes, or 28–31 with its own cache of experts in VRAM, tuned. The original engine had an 8 GB mode, but it needed a dozen hand-picked `IK2_*` settings, and the right ones depend on the card, the CPU, the PCIe link and what else is using the GPU.

Mantissa makes that path the default:

* **Plug and play.** At load the engine measures the free VRAM, the host-to-GPU link and the CPU, sets what it needs and prints one line saying what it chose. Anything you set by hand wins.
* **The cache follows the GPU's real free memory.** A 4K monitor or a browser on the same GPU no longer pushes the engine's buffers into system RAM without a word: the cache gives VRAM back and takes it again as the desktop needs it.
* **The context grows with the conversation.** Asking for 128K doesn't shrink the expert cache from the first message.
* **Long prompts in big chunks, with the copies hidden.** The next layer's experts are copied while the GPU computes the current one.
* **Down to 4 GB.** The cache shrinks to what the card has, and the CPU computes more.
* **Unsloth's current GGUF.** Both the original `inkling2` layout and the `inkling2_loop` layout Unsloth switched to on 2026-11-23 load, and give the same tokens.

## Benchmarks

All on an HP Omen laptop: RTX 5070 Laptop GPU 8 GB (PCIe Gen5 x8, 50 W by default and up to 75 W with Dynamic Boost), Core Ultra 9 285H, 32 GB of DDR5, Windows 11, CUDA 13.5. On this laptop runs vary by about 10% with the temperature of the GPU and of the CPU and with what Windows is doing: read every laptop number as a range.

### Against llama.cpp

Both engines on the same file, Unsloth's **UD-Q4_K_XL**, on 2026-12-23: a 32K context, 200 greedy tokens, no drafter, medians of 3 runs taking turns, in tok/s. llama.cpp is b13654 with its own cache of experts in VRAM (`--moe-cache-fit`) and the CPU share its tuner measured best:

| | Mantissa | llama.cpp, tuned |
|---|---:|---:|
| Writing: code / prose / thinking | **43** / **47** / **49** | 29 / 30 / 31 |
| Writing after an 8,000-token prompt | **43** | 28 |
| Reading that prompt | **1,282** | 728 |

Started with only the model and the context, the same llama.cpp writes at 15–16 tok/s and reads that prompt at about 207 (2026-12-24, 2 runs).

### Drafting

On 8 GB Mantissa writes without a drafter. Thinking Machines' DSpark drafter helps only where every expert is in VRAM. With the experts in RAM it never gets to propose, and the VRAM it takes slows the rest: on the laptop UD-Q4_K_XL wrote at 36–39 tok/s with it loaded and 41–43 without (2026-12-23).

### Quality

The model is computed as the GGUF holds it, with no pruning and no requantizing: the NVFP4 experts of layers 0 to 19 are Thinking Machines' own 4-bit codes, as Unsloth's file carries them. The FP8 KV cache, which plug and play turns on only when the context needs it, moved 5 of 48 top-1 tokens off a float64 reference, where FP16 moved none; `IK2_KV=f16` keeps FP16 where it fits. A KL divergence against llama.cpp, as [Qwen4's](qwen4-35b-a3b.md#quality), isn't measured yet.

### When the RAM is short

The experts the card can't hold stay pinned in RAM, 14.7 GiB of them: keep about 16 GB free, so 32 GB in the PC. With 16 GB of RAM and a card under 24 GB, UD-Q4_K_XL doesn't start and the setup recommends Gyro-S, 7.7 GB. A PC with 16 GB of RAM isn't measured yet.

### On other card sizes

Only the 8 GB laptop is measured with the current engine. Speeds for cards from 4 to 24 GB, all from earlier engines, are kept with their dates in the [archive](../../bench/archive/inkling-2-mini.md#on-other-card-sizes).

On a 24 GB card all 3,072 experts, the dense weights and an FP8 KV cache fit in VRAM, with up to 344K of context, and the DSpark drafter helps. The configs for that path are in [`docs/inkling2-mini/`](../inkling2-mini/), and the [guide](../INKLING2-MINI.md) has the build and how the kernels work. [The original project](https://github.com/alesha-pro/maya-inkling-mini) has kept going since: it also runs ISTA's GSQ-RCO quants and a `Q8_0` DSpark drafter, which Mantissa doesn't have yet.

## Quick start

### Windows: the app, nothing to build

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. The engines come compiled: the NVIDIA driver 580 or newer is all it needs. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu and pick **Inkling 2 Mini** when the setup asks which model. It shows the size before downloading Unsloth's UD-Q4_K_XL, 17.6 GB.
3. Chat on its page, or point other apps at `http://127.0.0.1:8080/v1`.

A PC already set up with another model adds Inkling 2 Mini from Settings › About › Set up again.

You need:
- an NVIDIA RTX 30 or newer with 4 GB of VRAM or more, 8 GB recommended;
- about 16 GB of free RAM for the experts the card can't hold, so 32 GB in the PC ([When the RAM is short](#when-the-ram-is-short));
- 17.6 GB of disk for the model, and 0.6 GB for its image encoder.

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

The server speaks the OpenAI and Anthropic APIs, with streaming, tool calls, reasoning effort and pictures ([Pictures](#pictures)). Through the app the port is 8080, by hand 18000:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

Without `"reasoning_effort": "none"` the model thinks first, and the thinking counts against `max_tokens`.

### Tips for 8 GB cards

* **Plug your monitor into the integrated GPU if you can.** A 4K monitor on the NVIDIA GPU's HDMI port slows the answers, because the desktop's windows take VRAM. On the USB-C port, driven by the integrated GPU, the engine gets the whole card.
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

## Pictures

The setup downloads the model's image encoder, unsloth's `mmproj-F16.gguf` (0.64 GB), with the model; `--no-vision` leaves it out. A model set up without it gets it from the Models page or by running the setup again.

`mantissa-vision` reads a picture on the GPU, in memory the expert cache lends it and takes back after. Where the card can't lend enough, it reads on the CPU, at up to 1,024 image tokens a picture. It starts when a picture arrives. To build it by hand, see the [guide](../INKLING2-MINI.md#2-build-the-image-encoder-optional).

On the laptop, Gyro-S at a 32K context, thinking off, one run each (2026-12-31). The first word of the answer comes after:

| Picture | Image encoder on the GPU | On the CPU |
|---|---:|---:|
| A drawing, 800 x 512 | 2.2 s | 2.0 s |
| A receipt, 600 x 800 | 2.2 s | 2.5 s |
| A screenshot, 1908 x 988 | 3.1 s | 9.1 s |

All three were read correctly both ways. The encoder needs 2.17 GB of VRAM: the expert cache lent 1.44 GB of it and took it back after each picture. The same text question got the same answer before and after the pictures, at 46 to 47 tok/s with the encoder on the GPU and 47 to 48 without one.

## Limits

* **One machine measured.** The 8 GB laptop. Other cards, from 4 to 24 GB, haven't been measured with the current engine ([On other card sizes](#on-other-card-sizes)).
* **The CPU and the RAM matter.** The CPU computes the experts that miss the cache, so fewer cores mean slower answers, and the experts need ~16 GB of free RAM.
* **UD-Q4_K_XL is the measured quant.** The setup also offers unsloth's quants from UD-IQ1_S to UD-Q4_K_M, run end to end only on an RTX 5060 8 GB; `UD-Q8_K_XL` keeps BF16 experts the engine doesn't read.
* **AgentionAI's Gyro-S and Gyro-M are new here.** The engine reads [their GGUFs](https://huggingface.co/agentionai/Inkling-2-Mini-Gyro-GGUF) in place, on the GPU only: an expert outside its cache is copied there, never computed by the CPU. On the laptop both find a word hidden in 13,800 tokens; their speed isn't measured with the current engine yet. Gyro-S wrote its reasoning as the answer to one long prompt with thinking off; Gyro-M did not. Their quality isn't measured.
* **One request at a time on 8 GB.** `--parallel N` works on cards that hold every expert; on smaller ones requests queue.
* **No drafter on 8 GB** ([Drafting](#drafting)).
* **RTX 30 or newer (`sm_80`).** The kernels use instructions Turing and older don't have.
* **Bigger chunks cost a little decode.** With ~7 GiB or more free, prompts read in 8,192-token chunks, faster, and answers are a little slower. `IK2_LEND_CHUNK=4096` keeps the smaller ones.
* **Answers slow down as the conversation grows.** Each token reads more context. 8,000 tokens in, the laptop still writes at 43 tok/s; past that isn't measured with the current engine yet.

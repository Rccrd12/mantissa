# Qwen4-35B-A3B on Mantissa: the full guide

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen; 35B parameters, 3B active, Apache 2.0) runs on Mantissa's `mantissa` engine from a GGUF as it is: [unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), ISTA-DASLab's GSQ-RCO, or a fine-tune. It is made for one 8 GB GPU with 16–32 GB of RAM. With the setup's choice on 8 GB, **GSQ-RCO IQ3_XXS**, and the MTP drafter, Mantissa writes code at 152 tok/s on an 8 GB laptop GPU, chat at 104 and Italian prose at 95; with **Gyro-M-fast**, code at 179, chat at 117 and Italian prose at 105. On the same file llama.cpp with its expert cache tuned writes at 60–65.

Back to the [README](../../README.md) · the other model: [Inkling 2 Mini](inkling-2-mini.md) · every flag: [SETTINGS.md](../SETTINGS.md#qwen4-35b-a3b) · the setup in detail: [SETUP.md](../SETUP.md)

- [At a glance](#at-a-glance)
- [Why this exists](#why-this-exists)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [Limits](#limits)

<p align="center"><a href="#against-llamacpp"><img src="../../assets/qwen4-35b-8gb-bench.svg" width="860" alt="Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an RTX 5070 Laptop 8 GB at a 128K context, both engines on the same file: after a 6,300-token prompt Mantissa writes at 131 tok/s with the MTP drafter and llama.cpp b13654 with its expert cache tuned at 60; they read that prompt at 2,653 and 1,255 tok/s"></a></p>

## At a glance

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, decode** | GSQ-RCO IQ3_XXS, MTP drafter: 152 tok/s writing code, 104 on chat, 95 on Italian prose, 155 on JSON. On the same file llama.cpp with its expert cache tuned writes at 60–65 | The experts a conversation uses most stay in VRAM and move as it goes. The CPU computes the ones that miss. A drafter proposes tokens, and the model checks every one |
| **8 GB laptop, reading a prompt** | GSQ-RCO IQ3_XXS: 2,653 tok/s on a 6,300-token prompt, twice llama.cpp's speed | The prompt's experts run in fused int8 kernels, its dense projections on int8 tensor cores, in big chunks |
| **Long contexts** | 128K on 8 GB with the KV cache all in VRAM, up to 1M with part of it in RAM | The KV cache past a window kept in VRAM streams from RAM, and its RAM copy only grows as the conversation does |
| **16 GB of RAM** | It runs, slower than with 32 GB | The RAM keeps a cache of the experts the conversation uses and reads the others from the SSD |
| **Quality** | GSQ-RCO IQ3_XXS: as far from UD-Q4_K_XL as in llama.cpp, a KL divergence of 0.151 nats against 0.149. Gyro-M-fast is further, 0.243 | The model is computed as the GGUF holds it |
| **Pictures** | Read by the model's own vision tower | The image encoder borrows VRAM from the expert cache only while it runs |

Measured on the laptop below. Numbers from other cards are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

## Why this exists

Qwen4-35B-A3B is a 35B mixture of experts: 40 layers of 256 experts, 8 per token, 11.3 GiB of experts in GSQ-RCO IQ3_XXS. On an 8 GB card the usual answer is to push the experts to the CPU, and on the 8 GB laptop that means 31 tok/s in llama.cpp on the same file, or 64 with its own cache of experts in VRAM, tuned.

Mantissa is built for that card:

* **Two drafters.** The MTP drafter from Qwen's updated layer drafts by default. DFlash 2 stays installed: Drafting on the Models page offers it alone, or Auto, which takes turns between the two by the text. The model checks every drafted token.
* **The expert cache follows the conversation.** The experts the text uses most move into VRAM as it goes, and the CPU computes the ones that miss.
* **Prompts in fused int8 kernels,** in chunks of equal size.
* **Long contexts on a small card.** The KV cache is 4-bit and all in VRAM up to 128K on 8 GB, and streams from RAM beyond, up to 1M.
* **16 GB of RAM works.** The RAM keeps a cache of the experts and reads the others from the SSD.
* **Any GGUF of the model.** Unsloth's, ISTA-DASLab's or a fine-tune, its header checked before the download.
* **Tuned for your PC.** Tune for this PC measures a few engine settings in 5 to 12 minutes and keeps only what is surely faster.

## Benchmarks

All on an HP Omen laptop: RTX 5070 Laptop GPU 8 GB (PCIe Gen5 x8, 50 W by default and up to 75 W with Dynamic Boost), Core Ultra 9 285H, 32 GB of RAM, Windows 11, CUDA 13.5. On this laptop runs vary by 10–20% with the temperature of the GPU and of the CPU and with what Windows is doing, so the arms of every comparison below ran interleaved where they could. The numbers in [Drafting](#drafting) are from warm starts, as the app runs: the server answers a short question at load, and the expert cache starts from the experts the last runs used.

### Against llama.cpp

Both engines on the same file, ISTA-DASLab's **GSQ-RCO IQ3_XXS**, and beside them AgentionAI's **Gyro-M-fast**, which llama.cpp b13654 can't open, on 2026-12-27: a 128K context, answers of 600 greedy tokens, medians of 3 rounds with the three taking turns, each a new start of the engine. In tok/s:

| Writing | Mantissa, IQ3_XXS | llama.cpp, tuned, IQ3_XXS | Mantissa, Gyro-M-fast |
|---|---:|---:|---:|
| Code | **152** | 62 | **179** |
| Prose, in Italian | **95** | 65 | **105** |
| Chat | **104** | 63 | **117** |
| A story | **97** | 65 | **105** |
| JSON | **155** | 64 | **174** |
| Maths | **140** | 64 | **164** |
| After a 6,300-token prompt | **131** | 60 | **145** |
| Prose, then code, then JSON | **108** | 63 | **132** |
| **Mean** | **123** | 63 | **140** |
| **Reading the 6,300 tokens** | **2,653** | 1,255 | **2,652** |

* **Mantissa** is 2.2.0's engine behind the app's server, with the MTP drafter, the default, and the setup's 4-bit KV cache (NVFP4). It starts with the experts that five other texts used, as the app remembers the experts of your last chats.
* **llama.cpp, tuned** is b13654 with its own cache of experts in VRAM (`--moe-cache-fit`), a 4-bit KV cache (q4_0) and no MTP, which slows it on average. It is the fastest of three setups tried at 128K: with its default F16 cache it wrote at 56 tok/s instead of 65, with `--moe-cache-cpu-share 0.9` at 44. With the model and the context alone, on 24 December at 32K, it wrote at 31 tok/s on average.
* **Not in the prompts:** the app's instructions and tools.
* One text's rounds differ by up to 12% with IQ3_XXS and 28% with Gyro-M-fast, whose first round was mostly the slowest.

What it says:

* **Writing:** Mantissa is 2.2–2.4× as fast as tuned llama.cpp on code, maths and JSON, 1.6× on chat, and 1.5× on prose and stories.
* **Most of that is the drafter.** With Drafting off, the engine of 24 December wrote code, chat and maths at 62–64 tok/s ([below](#drafting)), about what llama.cpp does with its cache.
* **Reading prompts:** 2.1× as fast.
* **Gyro-M-fast** writes 14% faster than IQ3_XXS on average, 18% on code. It is less precise on prose, and close on code ([Quality](#quality)).

The other two drafters on the same prompts, on 24 December, are in [bench/drafting-modes.md](../../bench/drafting-modes.md#eight-more-prompts-with-llamacpp-beside-them).

### Drafting

**The MTP drafter is the default because it is ahead on prose and chat, where Qwen writes slowest,** and over all fourteen texts measured, by 2%. DFlash 2 is the better choice for maths and long JSON.

<p align="center"><img src="../../assets/qwen4-drafting-modes.svg" width="860" alt="Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an 8 GB laptop GPU: the two drafters, writing speed over fourteen texts. Prose and chat: MTP 82 tok/s on average, DFlash 2 76. Code and mixed text: 101 and 99. Maths and JSON: 127 and 136. All fourteen: 99 and 97"></p>

The Drafting settings of the Models page on GSQ-RCO IQ3_XXS, with Mantissa after 2.1.0 (`6c480a1`) on the laptop above, 2026-12-24, medians of 3 runs taking turns, in tok/s:

| Text | Context | **MTP drafter**, the default | Auto | DFlash 2 | Off |
|---|---:|---:|---:|---:|---:|
| *Prose and chat* | | | | | |
| Italian prose | 32K | **72** | 70 | 62 |  |
| A story | 32K | 72 | **73** | 70 |  |
| Prose | 64K | **87** | 82 | 81 | 66 |
| Chat | 32K | **85** | 81 | 79 |  |
| Chat, a weekend in Florence | 64K | **85** | 81 | 75 | 64 |
| Conversation | 64K | 92 | 95 | **95** | 65 |
| *Code and mixed text* | | | | | |
| Code | 32K | 109 | 106 | **111** |  |
| Code, a class with tests | 64K | **122** | 114 | 119 | 62 |
| After a 6,300-token prompt | 32K | **96** | 91 | 89 |  |
| Prose, then code, then JSON | 32K | **83** | 78 | 83 |  |
| *Maths and JSON* | | | | | |
| Maths | 32K | 110 | 108 | **117** |  |
| Maths, step by step | 64K | 117 | 132 | **137** | 64 |
| JSON | 32K | **115** | 112 | 108 |  |
| Long JSON | 64K | 179 | 188 | **196** | 91 |
| **Average of the fourteen** | | **99** | 97 | 97 | |

The fourteen texts come from two sets: six at a 64K context and eight at 32K. Compare the drafters along a row, not one row with another. The averages are geometric means, and Off was measured only in the first set. [The prompts and every run](../../bench/drafting-modes.md).

Auto takes turns between the two drafters by the text. It is never more than 7% behind the best on the 64K set, and level with DFlash 2 over the fourteen.

The MTP drafter is built from the layer Qwen updated on 2026-12-07 and proposes up to 7 tokens a round, as many as pay on the text; DFlash 2 proposes up to 8.

### Quality

<p align="center"><a href="../../bench/kld.md"><img src="../../assets/qwen4-kld-vs-llama.svg" width="860" alt="KL divergence on Qwen4-35B-A3B with a 4-bit KV cache, in nats, over four texts. From llama.cpp with an F16 cache on the same IQ3_XXS file: Mantissa 0.0289, llama.cpp 0.0252. From the larger UD-Q4_K_XL: IQ3_XXS 0.151 in Mantissa and 0.149 in llama.cpp, Gyro-M-fast 0.243"></a></p>

With GSQ-RCO IQ3_XXS and a 4-bit KV cache (q4_0) in both engines, on 8,196 positions of English, Italian, code and a 32K text, 2026-12-27 with 2.2.0: from llama.cpp on the larger UD-Q4_K_XL, a KL divergence of 0.151 nats for Mantissa and 0.149 for llama.cpp, within the measurement error. From llama.cpp on the same file with a full-precision (F16) cache, 0.0289 and 0.0252, a small gap that is beyond the error, with the same most likely token 92.9% and 93.5% of the time.

Gyro-M-fast, which writes faster, is further from UD-Q4_K_XL than IQ3_XXS: 0.243 in all, 0.142 against 0.129 on code, 0.223 against 0.120 on English and 0.407 against 0.239 on Italian. By perplexity, how well they guess the texts themselves, the two are closer ([MODELS.md](../MODELS.md)). The app's NVFP4 cache on the RTX 50 wasn't measured this time. [The measurement →](../../bench/kld.md)

UD-Q2_K_XL is closer to UD-Q4_K_XL than IQ3_XXS on English, Italian and code, and about 8% slower on code ([measured apart, 2026-12-29 and 31](../MODELS.md#ud-q2_k_xl-or-gsq-rco-iq3_xxs-on-8-gb)).

### When the RAM is short

GSQ-RCO IQ3_XXS's experts take 11.3 GiB, so a 16 GB PC holds part of them. The part in RAM is a cache that follows the conversation: an expert neither the GPU nor the RAM holds is read from the SSD into the slot of its layer's least recently used one, and an expert the GPU's adaptive tier evicts takes the RAM slot of the one it brings in. With part of the experts in RAM the GPU also takes a share of the missing ones over PCIe from the first answer.

A 16 GB PC with Windows and a browser open leaves the engine about 5–6 GiB for its experts. The engine chooses how much on its own: the RAM available when it starts, less what Windows keeps free. `MANTISSA_EXPERT_RAM_GB` sets it by hand.

Contexts up to 1M run there too, with 32K cells per layer in VRAM and the rest of the KV cache in RAM (`--kv-streaming on`). The KV cache's RAM grows with the context, so the experts get less of it, and past 256K prompts are read in smaller chunks.

**Larger quants.** UD-IQ4_XS's experts take 16.2 GiB and UD-Q4_K_S's 18 GiB. When the PC can't give the engine that much, it reads them from the GGUF file as needed, and writes slower.

The speed with little RAM isn't measured with the current engine yet.

### On other card sizes

Only the 8 GB laptop is measured with the current engine. Speeds for cards from 6 to 96 GB, all from earlier engines, are kept with their dates in the [archive](../../bench/archive/qwen4-35b-a3b.md#on-other-card-sizes).

## Quick start

### Windows: the app, nothing to build

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. The engine comes compiled: the NVIDIA driver 580 or newer is all it needs. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu. It checks the PC, asks how long your conversations may be and sets up Qwen4-35B-A3B in its window: GSQ-RCO IQ3_XXS on 8 GB, 27.1 GB, downloaded after it shows you the size.
3. Chat on its page, or point other apps at `http://127.0.0.1:8080/v1`.

Nothing is compiled: besides the download, the first setup takes a few minutes to index the files and build the drafter. Two measurements on this PC can follow, both on the setup's card: the Speed test, 1–2 minutes, which picks the drafter and is ticked unless you untick it, and Tune Mantissa for this PC, 5 to 8 minutes, off unless you tick it.

You need:
- an NVIDIA GPU with 6 GB of VRAM or more, 8 GB recommended. On 6 GB the setup picks a 32K context, and it writes slower than on 8 GB. Under 6 GB Qwen4-35B-A3B doesn't start, because its fixed weights alone fill a 4 GB card; the setup stops there and points to Inkling 2 Mini, which runs on 4 GB;
- 16 GB of RAM or more, 32 GB recommended ([When the RAM is short](#when-the-ram-is-short));
- about 37 GB of disk for the model, its pack, the drafter and the picture encoder, on an NVMe SSD.

### Linux, or from the source

The same setup, with the engine built on your PC. Besides the above it needs an NVIDIA GPU from Volta (V100) on, the CUDA toolkit (12.8, or 13.x) and a C++ compiler; on Windows that is Visual Studio 2022 Build Tools, and [WINDOWS.md](../WINDOWS.md) has the steps.

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

Only this way compiles anything: the first run takes 20–40 minutes, most of it building the engine and the picture encoder, which the Windows app ships ready. The download and the measurements it offers come on top:
1. It checks the PC and asks which GPUs and how much context to use.
2. It builds the engine for your GPU.
3. It recommends a quant for your card and RAM (ISTA-DASLab's GSQ-RCO IQ3_XXS on 8 GB, 27.1 GB in two files), shows the files and downloads them only when you answer `y`, then checks each against its published sha256.
4. It builds the pack, the engine's index of the files plus the MTP drafter, from the MTP layer Qwen updated on 2026-12-07 (2.0 GB, the same file for every quant, shown and asked first; `--mtp-from-model` uses the one in the model's file).
5. It offers the picture encoder.
6. It offers the DFlash 2 drafter (0.8 GB, sha256-checked). The MTP drafter drafts by default, and the Models page can switch to DFlash 2 or Auto; `--no-dflash2` skips the download.
7. It offers to measure whether the drafter makes answers faster on this PC, 1–2 minutes with the model loaded twice (`--drafting on` drafts without measuring).
8. It offers to tune Mantissa for this PC, 5 to 8 minutes with the PC busy, no by default (`--tune-pc` measures without asking).
9. It starts the dashboard on http://127.0.0.1:8080.

Later runs just start it. Every step and option is in [SETUP.md](../SETUP.md).

### Using it from other apps

The server speaks the OpenAI, Anthropic and Responses APIs, with streaming, tool calls and pictures:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

Thinking has four levels: `none`, `low`, `high` (the default) and `xhigh`. The thinking counts against `max_tokens`.

### Tips for 8 GB cards

* **Plug your monitor into the integrated GPU if you can.** The VRAM the desktop's windows take is VRAM the expert cache loses.
* **Using the PC while the model is loaded?** Turn on Low memory in the Models page's engine settings: when the free RAM falls under 4 GB the experts give their pages back, and come back when it is free again.
* **64K is the default context on 8 GB.** Up to 128K the KV cache stays 4-bit in VRAM; past that it streams from RAM.
* **On Windows,** "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" for `mantissa.exe` in the NVIDIA Control Panel turns a silent slowdown into a clear error if VRAM ever runs out.

## How it fits in 8 GB

Qwen4-35B-A3B has 40 layers of 256 experts, 8 of them per token. The experts are 11.3 GiB in GSQ-RCO IQ3_XXS, 16.2 GiB in UD-IQ4_XS and 18 GiB in UD-Q4_K_S; an 8 GB card holds a part of them next to the dense weights and the KV cache.

1. **The experts live in RAM, read straight from the GGUF.** Nothing is converted. On Windows at most 40% of the RAM is registered with CUDA, and the rest is locked, because Windows counts registered memory against the GPU.
2. **A VRAM cache of the experts in use, which moves as the conversation goes.** Every round the adaptive tier swaps up to 24 experts towards the ones the text is using. Which experts start in VRAM comes from a profile written by the setup, or from your own routing traces (`tools/make_profile.py`).
3. **The CPU computes the experts that miss.** It runs them from RAM with AVX2 / AVX-VNNI kernels, bit for bit ggml's. A share goes over PCIe instead, as the engine measures at start. The GPU's own layers run as CUDA graphs.
4. **A drafter proposes tokens, and the model checks them all at once.** There are two. The MTP drafter is built by the setup, with its experts in 2 bits, from the layer Qwen updated on 2026-12-07, and proposes up to 7 tokens a round, as many as pay on the text (`--mtp-from-model` builds it from the layer in the model's own file). DFlash 2, RadixArk's drafter for this model (0.8 GB), proposes up to 8 a round and leads on predictable text such as JSON. The MTP drafts by default; Drafting on the Models page also offers DFlash 2, Auto, which takes turns between them by the text, or off. Either drafter's output head reads only the 33,044 most useful rows of the vocabulary, and the check still scores all of it.
5. **The KV cache takes as little memory as the context allows.** It is INT8 while it fits a small share of the VRAM, about 20K tokens on 8 GB. Past that it is 4-bit and all in VRAM, up to 128K on 8 GB: NVFP4 on the RTX 50 series, the format Qwen4 was trained for, and q4_0 on other cards. Past that too it is INT8 again, with a window of recent tokens in VRAM (`--kv-resident`) and the rest in RAM, whose copy only grows as the conversation reaches it.

The model is computed as the GGUF holds it, with no pruning and no requantizing: only the drafter's experts are 2-bit. Every draft is checked by the model, so drafting doesn't change the answer. The one exception is a near tie between two tokens, where the different window shapes can round the other way.

## Limits

* **One machine measured.** The 8 GB laptop. Other cards, from 6 to 96 GB, haven't been measured with the current engine ([On other card sizes](#on-other-card-sizes)).
* **Cards that hold the whole model.** From 24 GB llama.cpp was ahead on mixed prompts and at reading, with an earlier engine. Since then Mantissa has a path for a card that holds every expert, not measured against llama.cpp yet.
* **RAM.** GSQ-RCO IQ3_XXS's experts take 11.3 GiB, UD-IQ4_XS's 16.2. With less free than that the engine reads part of them from the SSD and decodes slower. At 128K a 32 GB PC is tight once other apps hold a few GB, so the setup defaults to 64K.
* **One quant measured here.** GSQ-RCO IQ3_XXS, the setup's choice on cards under 10 GB. UD-Q2_K_XL is [compared with it](../MODELS.md#ud-q2_k_xl-or-gsq-rco-iq3_xxs-on-8-gb) on a few texts. The others run, with no speed from the current engine yet.
* **Drafting measured on one laptop.** Auto, the MTP drafter and DFlash 2 are compared on the 8 GB laptop only; on other cards the setup measures DFlash 2 against the MTP drafter, and DFlash 2 drafts when it is at least 5% faster.
* **The DFlash 2 drafter declares no license** on its model card. The setup shows where it comes from and asks before downloading it; `--no-dflash2` uses only the model's own MTP block.
* **NVIDIA only.** CUDA from Volta (V100) on; there is no AMD or Apple path.
* **One request at a time.** Concurrent requests queue. Agents that take turns don't read their conversations again: each comes back from RAM ([SETTINGS.md](../SETTINGS.md#several-conversations-at-once)).

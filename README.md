<h1 align="center"><img src="assets/mantissa-logo.svg" width="40" align="top" alt=""> Mantissa</h1>

<p align="center"><b>Big mixture-of-experts models on small GPUs.</b><br>
<b>Qwen4-35B-A3B GSQ-RCO IQ3_XXS at 113 tok/s writing code and Inkling 2 Mini UD-Q4_K_XL at 34–44 tok/s, each on one 8 GB laptop GPU.</b></p>

<h3 align="center"><a href="https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe">Download for Windows</a></h3>

<p align="center">An NVIDIA RTX 20 or newer with 4 GB of VRAM or more: 6 GB for Qwen4-35B-A3B, 4 GB for Inkling 2 Mini on an RTX 30 or newer.<br>16 GB of RAM or more, 32 GB recommended, and about 40 GB of disk.</p>

<p align="center">
<a href="#quick-start"><b>Quick start</b></a> ·
<a href="docs/models/qwen4-35b-a3b.md"><b>Qwen4-35B-A3B guide</b></a> ·
<a href="docs/models/inkling-2-mini.md"><b>Inkling 2 Mini guide</b></a> ·
<a href="docs/models/other-models.md"><b>Other models</b></a> ·
<a href="docs/TROUBLESHOOTING.md"><b>Didn't work as expected?</b></a>
</p>

<p align="center"><img src="docs/media/mantissa-demo.gif" width="960" alt="Mantissa's chat with Qwen4-35B-A3B Gyro-M on an 8 GB laptop GPU: the model writes expenses.csv and a Python script, runs it in the sandbox, fixes the script's error and runs it again, and the bar chart page it made opens in the Preview, at 113 tok/s for the whole answer"><br>
<sub>Real time, not sped up: Qwen4-35B-A3B Gyro-M on an RTX 5070 Laptop (8 GB) with 32 GB of RAM, the app's default settings, Thinking Off, recorded 2026-12-24.</sub></p>

## Why Mantissa

* **26–35B models on an 8 GB GPU.** Qwen4-35B-A3B and Inkling 2 Mini run from their GGUF files as they are, with no pruning and no requantizing. The experts the conversation uses stay on the card and the rest wait in RAM. 16 GB of RAM works, 32 GB is better.
* **An app, or just the terminal.** On Windows one installer gives you a window with the chat, the Models page and a live Monitor of the speed, the GPU and the memory, and it updates itself. If you'd rather stay in a terminal, `./mantissa.sh` (Windows: `START-MANTISSA.bat`) sets up and starts the same server, with no app. Either way other apps reach it through the OpenAI and Anthropic APIs, and so does your phone.
* **Any compatible GGUF from Hugging Face.** Unsloth's and ISTA-DASLab's quants are a click away, and a fine-tune (Heretic included) loads from any repository or from your disk. Its header is checked before the download.
* **Fast, with the model's own answer.** A drafter proposes tokens, and the model checks every drafted token. On the same file, with a 4-bit KV cache, its output stays as close to llama.cpp's with a full-precision cache as llama.cpp's own ([Quality](#quality)). Open source, MIT.

## Speed at a glance

Qwen4-35B-A3B **GSQ-RCO IQ3_XXS**, the same file for both engines, on an RTX 5070 Laptop 8 GB with 32 GB of RAM, a 64K context, 256 greedy tokens, medians, in tok/s:

| GSQ-RCO IQ3_XXS | Chat, after 65 / 2.5K / 6.2K tokens | Code | Reading 6.2K tokens |
|---|---:|---:|---:|
| **Mantissa 2.1.0**, DFlash 2 | **72** / **94** / **94** | **115** | **2,625** |
| llama.cpp b13171, tuned | 28 / 28 / 28 | 28 | 1,275 |

Mantissa 2.1.0 as the app runs it, with DFlash 2, its default drafter, and the setup's NVFP4 KV cache, every start warm, measured on 2026-12-20 with the release's code. llama.cpp b13171 on 2026-12-12, on the same prompts. With Qwen4's MTP drafter llama.cpp was no faster: 30 tok/s on code, 23 after the short prompt ([details](docs/models/qwen4-35b-a3b.md#against-llamacpp)).

<p align="center"><a href="docs/models/qwen4-35b-a3b.md#against-llamacpp"><img src="assets/qwen4-35b-8gb-bench.svg" width="860" alt="Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an RTX 5070 Laptop 8 GB at a 64K context, both engines on the same file: after a 6,200-token prompt Mantissa 2.1.0 decodes at 93.5 tok/s with DFlash 2 and llama.cpp b13171 at 27.5; they read that prompt at 2,625 and 1,275 tok/s"></a></p>

The Drafting settings on the same laptop and file on 2026-12-24, with the engine after 2.1.0, warm starts as the app runs them, medians of 3, in tok/s. Code, chat and math are 384 greedy tokens, then basalt-bench's conversation and prose at temperature 0.6 and its JSON:

| GSQ-RCO IQ3_XXS | Code | Chat | Math | Conversation | Prose | JSON | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash 2 | 119 | 75 | **137** | **95** | 81 | **196** | **117** |
| Auto | 114 | 81 | 132 | 95 | 82 | 188 | 115 |
| **MTP drafter**, the default | **122** | **85** | 117 | 92 | **87** | 179 | 114 |
| Off | 62 | 64 | 64 | 65 | 66 | 91 | 69 |

The three drafters are level on average: DFlash 2 leads on math and JSON, the MTP drafter on prose and chat, and Auto is never more than 7% behind the best. The MTP is the default after 2.1.0, because it is ahead where Qwen writes slowest. On eight more prompts it writes 93 tok/s on average, DFlash 2 90, and llama.cpp b13654 with its expert cache tuned 64. **[Drafting →](docs/models/qwen4-35b-a3b.md#drafting)**

Inkling 2 Mini UD-Q4_K_XL on the same laptop: 43–49 tok/s at 32K, about 1.5× llama.cpp b13654 with its expert cache tuned; 34–44 tok/s at 128K on 2026-12-12. Gemma 4 26B-A4B with its MTP drafter: 72–94 tok/s against 59–74 ([details](docs/models/other-models.md#what-runs)).

### On 12, 16 and 24 GB cards

Qwen4-35B-A3B **UD-IQ4_XS** on a cloud A100 held to 12, 16 and 24 GB of VRAM, 2026-12-11, a 64K context, 256 greedy tokens, medians of 3, in tok/s. Mantissa 2.0.2 dev drafts with DFlash 2:

| UD-IQ4_XS | Chat, after 65 / 2.2K / 5.5K tokens | Code | Reading 2.2K / 5.5K / 11K tokens |
|---|---:|---:|---:|
| **24 GB** | 150 / 187 / 168 | 214 | 2,723 / 3,932 / 4,378 |
| **16 GB** | 127 / 158 / 145 | 159 | 2,096 / 3,949 / 4,415 |
| **12 GB** | 96 / 118 / 116 | 111 | 1,542 / 3,325 / 3,489 |

With drafting off, one token at a time, Mantissa decodes 86 / 89 / 88 and 83 on code at 12 GB, 96 at 16 GB and 110–114 at 24 GB. The A100's CPU and RAM are faster than a desktop's, so on a real 12–24 GB card the numbers may move a little.

**[Full benchmarks →](docs/models/qwen4-35b-a3b.md#benchmarks)** llama.cpp, 16 GB of RAM, 1M tokens of context, cards from 6 to 96 GB simulated on one cloud GPU, and [Inkling 2 Mini's](docs/models/inkling-2-mini.md#benchmarks).

## Quality

The speed doesn't cost accuracy. On the same GSQ-RCO IQ3_XXS file, both with a 4-bit KV cache, Mantissa's output is at a KL divergence of 0.0271 nats from llama.cpp with a full-precision cache and llama.cpp's own at 0.0257, within two standard errors. Both pick the reference's most likely token 93.6% and 93.9% of the time, and the distance doesn't grow across a 32K-token text. Measured on 2026-12-12 with today's engine.

<p align="center"><a href="bench/kld.md"><img src="assets/qwen4-kld-vs-llama.svg" width="860" alt="On Qwen4-35B-A3B GSQ-RCO IQ3_XXS with a 4-bit KV cache in both engines, the KL divergence from llama.cpp with an F16 cache is 0.0271 nats for Mantissa and 0.0257 for llama.cpp: 0.0202 and 0.0190 on English, 0.0436 and 0.0394 on Italian, 0.0251 and 0.0243 on code, and from 0.025 in the first 2K tokens to 0.017 past 24K on a 32K-token text"></a></p>

**[How it was measured →](bench/kld.md)**

## Made for your PC

* **The setup picks for you.** It checks the GPU and the RAM, then picks the quant, the context and the KV cache that fit: INT8, 4-bit, or partly in RAM for long contexts.
* **Drafting** uses Qwen's MTP drafter by default. The Models page also offers DFlash 2, faster on math and long JSON, and Auto, which switches between the two as the text changes. The setup's Speed test, 1–2 minutes, checks which drafter makes answers faster on your PC.
* **Tune for this PC**, in the setup or on the Models page, measures the engine's settings on your hardware for a few minutes and keeps only what is surely faster.
* **Low memory**, a switch on the Models page, for a PC you use while the model is loaded: when the free RAM runs short, experts give their memory back, and return when it is free again.

## Quick start

### Windows

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. It installs for your user, with no admin rights and nothing else to install: the NVIDIA driver 580 or newer is enough. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu. The first time it checks the PC and asks how long your conversations may be. It then finds the model on the PC or downloads it after showing the size: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 27.1 GB, on a GPU under 10 GB.
3. Pick a model on the Models page and chat. Other apps reach it at `http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic), coding agents as [docs/HARNESSES.md](docs/HARNESSES.md) shows, and your phone or another device from Settings › Use on other devices.

Updates happen in the app: **Update** downloads the new version while you chat and opens Mantissa again, with your models and settings.

### Linux, or from the source

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

The first run checks the PC, builds the engines, asks before every download and opens the page on http://127.0.0.1:8080. [SETUP.md](docs/SETUP.md) has every step and option.

## Models

### Qwen4-35B-A3B

[Qwen's](https://huggingface.co/Qwen/Qwen4-35B-A3B) 35B mixture of experts, 3B active, with pictures. The setup's choice on 8 GB is ISTA-DASLab's GSQ-RCO IQ3_XXS: 113 tok/s writing code and 72–97 on chat on the laptop, with DFlash 2. Up to 1M tokens of context, 16 GB of RAM at the least. It runs on RTX 20 cards too: on a Turing T4 it builds, loads, answers and passes its kernel checks. **[The full guide →](docs/models/qwen4-35b-a3b.md)**

### Inkling 2 Mini

[Thinking Machines'](https://huggingface.co/thinkingmachines/Inkling-2-Mini) 26B looped mixture of experts, 128K of context on an 8 GB card. UD-Q4_K_XL at 34–44 tok/s on the laptop at 128K, 43–49 at 32K, about 1.5× tuned llama.cpp, and 22–27 tok/s with 4 GB of VRAM free. Needs an RTX 30 or newer. **[The full guide →](docs/models/inkling-2-mini.md)**

### Other models

Models Mantissa has no engine for, dense ones too, run on [llama.cpp](https://github.com/ggml-org/llama.cpp), downloaded the first time one needs it: with pictures when the model reads them, at llama.cpp's own speed. The Models page says which engine runs each model, and can switch those Mantissa has an engine for to llama.cpp and back.

Gemma 4 26B-A4B, Qwen3-30B-A3B, GLM-4.7-Flash, Flint 1.1 and other MoE GGUFs whose parts Mantissa knows come in from the Models page by their Hugging Face address or from your disk; the header is checked before any download. Qwen3.8-Flash-Next, 68 GB, runs on the 8 GB laptop with 31 GB of RAM by reading part of its experts from the SSD. **[How it works, what runs and what doesn't →](docs/models/other-models.md)**

## How it works

* **Experts in RAM, a VRAM cache of the ones in use.** The cache follows the conversation, and gives VRAM back when the desktop needs it.
* **The CPU computes the experts that miss.** The GPU and the CPU work side by side, and on an RTX 50 a share of the misses crosses PCIe to the GPU instead.
* **Drafting that doesn't change the answer.** A drafter proposes several tokens and the model checks them all in one step.
* **Long contexts on small cards.** The KV cache takes memory only as the conversation grows, and most of it can sit in RAM.

## Contributing

Help is welcome, most of all numbers from cards we have not measured.

* **A speed report:** `./mantissa.sh --bench`, then `--report` (Windows: `START-MANTISSA.bat`), in a [speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml). Name the quant beside every tok/s: two speeds on different quants don't compare.
* **A bug:** check [Didn't work as expected?](docs/TROUBLESHOOTING.md) first, then run `--report` right after the problem and attach `mantissa-report.txt` to a [bug report](https://github.com/Rccrd12/mantissa/issues/new?template=bug_report.yml).
* **A pull request:** one topic, based on `main`, with numbers before and after on your hardware.

How to measure, what a pull request needs and where help is most welcome: [CONTRIBUTING.md](CONTRIBUTING.md). The rest of the docs: [models](docs/MODELS.md), [setup](docs/SETUP.md), [settings](docs/SETTINGS.md), [Windows](docs/WINDOWS.md), [use it on other devices](docs/PHONE.md).

## Credits

Mantissa is made by Riccardo Gentili ([@Rccrd12](https://github.com/Rccrd12)), building on the projects below.

The Inkling engine is based on [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), which built the Inkling engine for Inkling 2 Mini: the loop, the path that keeps every expert in VRAM, the tensor-core kernels for NVFP4 experts and attention, FP8 KV, and speculative decoding with the official DSpark drafter. That work is part of [Project Maya](https://github.com/mw00/project-maya) by Peasant Smith ([@mw00](https://github.com/mw00)) and the Maya contributors, which grew out of [Strata](https://github.com/Niko1221/Strata) by Niko1221. Most of the core is offered back to Project Maya in [mw00/project-maya#1095](https://github.com/mw00/project-maya/pull/1095).

The Qwen4 prompt's experts run in Strata's fused int8 kernels, and its int8 prompt attention in Strata's v3 kernel, copied unchanged in `third_party/strata_fused/`, and its GDN recurrence and fused hyper-connection read are ported from Strata's kernels in `src/prefill/kernels.cu` ([Strata](https://github.com/Niko1221/Strata) by Niko1221, MIT). Giving the CPU part of a short prompt's experts is Strata's idea too, written anew here.

Mistral 5 Nano's written token as a fixed list of CUDA graphs, where the GPU picks its own experts, and its wide-load products with the matrices that stay on the GPU come from the C2-Lite fork of Strata ([Makdok/strata-c2-lite](https://github.com/Makdok/strata-c2-lite), MIT).

Models without an engine of Mantissa's run on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT), its official release unchanged.

The Qwen4 decode window's dense projections on int8 tensor cores and its PCIe rules (a share only on layers with 4 or more misses, the experts with the most tokens first) come from [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT).

Contributions to the original Inkling project that this one builds on:
* [@ImagineNotChetng](https://github.com/ImagineNotChetng): the 8 GB cache and CPU miss path, and `ik2-mini-8gb.json` ([#4](https://github.com/alesha-pro/maya-inkling-mini/pull/4)), which is where this project started.
* [@cobra91](https://github.com/cobra91): the Windows / CUDA 13 port and two-GPU expert parallel.
* [@PrasoonPratham](https://github.com/PrasoonPratham): Windows MSVC hardening ([#3](https://github.com/alesha-pro/maya-inkling-mini/pull/3)).
* [@joeldeteves](https://github.com/joeldeteves): `--parallel` continuous batching with a paged KV pool ([#5](https://github.com/alesha-pro/maya-inkling-mini/pull/5)).
* [@mkultraware](https://github.com/mkultraware): the Windows `serve_multi` fix and host-RAM conversation caching ([#10](https://github.com/alesha-pro/maya-inkling-mini/pull/10), [#11](https://github.com/alesha-pro/maya-inkling-mini/pull/11)).

The Gyro quants of Mistral 5 Nano, Qwen4-35B-A3B and Inkling 2 Mini are [AgentionAI](https://huggingface.co/agentionai)'s; the engine reads them from their format's specification, [agention-gyro](https://gitlab.com/agentionai-group/agention-gyro) (Apache 2.0), and their lookup of a trellis state follows Strata's (MIT).

Weights: [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its drafter by Thinking Machines, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, its [DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) by RadixArk, GGUFs by [Unsloth](https://huggingface.co/unsloth) and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), whose GSQ-RCO IQ3_XXS is the setup's choice for Qwen4 on cards under 10 GB. Qwen4's language correction is yi-sudo's [qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix) and its tables, ported after [its Basalt port](https://github.com/yi-sudo/qwen4-langfix-basalt) (Apache 2.0: [third_party/licenses](third_party/licenses/qwen4-langfix-APACHE-2.0.txt)). Mantissa is the engine [Lumo](https://github.com/Rccrd12/Lumo) runs for Inkling 2 Mini.

## License

The code is MIT, like the projects it comes from ([LICENSE](LICENSE), which keeps their copyright notices). The Inkling 2 Mini and Qwen4-35B-A3B weights are Apache 2.0. The DFlash 2 drafter's model card declares no license: the setup shows where it comes from and asks before downloading it, and `--no-dflash2` drafts with the model's own MTP block instead.

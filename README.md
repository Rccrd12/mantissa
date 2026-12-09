<h1 align="center"><img src="assets/mantissa-logo.svg" width="40" align="top" alt=""> Mantissa</h1>

<p align="center"><b>Big mixture-of-experts models on small GPUs.</b><br>
<b>Qwen4-35B-A3B at 78–87 tok/s writing code and Inkling 2 Mini at 35–40 tok/s, each on one 8 GB laptop GPU.<br>Measured side by side: about twice llama.cpp, and faster than Unsloth Studio and Strata.</b></p>

<h3 align="center"><a href="https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe">Download for Windows</a></h3>

<p align="center">One installer, nothing else to set up: an NVIDIA RTX 20 or newer with 6 GB of VRAM or more (8 GB recommended), 16 GB of RAM or more (32 GB recommended), about 40 GB of disk.<br>
Double-click <code>Mantissa-Setup.exe</code>, start Mantissa from the Start menu, and the chat opens in a window of its own.</p>

<p align="center">
<a href="docs/models/qwen4-35b-a3b.md"><b>Qwen4-35B-A3B: the full guide</b></a> ·
<a href="docs/models/inkling-2-mini.md"><b>Inkling 2 Mini: the full guide</b></a> ·
<a href="#quick-start"><b>Quick start</b></a> ·
<a href="https://github.com/Rccrd12/mantissa/releases"><b>Releases</b></a> ·
<a href="docs/TROUBLESHOOTING.md"><b>Didn't work as expected?</b></a>
</p>

<p align="center"><img src="docs/media/mantissa-demo.gif" width="960" alt="Mantissa writing a Python script with Qwen4-35B-A3B (IQ3_XXS) at about 110 tok/s on an 8 GB laptop GPU, then its Monitor"><br>
<sub>Real time, not sped up: Qwen4-35B-A3B IQ3_XXS on an RTX 5070 Laptop (8 GB) with 32 GB of RAM, temperature 1.0, drafting Auto.</sub></p>

Mantissa runs models that don't fit on your GPU from the GGUF files as Unsloth publishes them, computed as they are: no pruning, no requantizing. The experts that don't fit on the card stay in RAM, the ones the conversation is using are kept in VRAM, and the CPU computes the rest at the same time. Each model gets an engine built around its own shape, and each is plug and play: give it the model and a context size, and it picks the rest.

## Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B parameters, 3B active, on one 8 GB GPU and 32 GB of RAM.

On an RTX 5070 Laptop 8 GB with UD-IQ4_XS and the DFlash 2 drafter, through the server:

| Writing code | Decode |
|---|---:|
| Greedy | 85–87 tok/s |
| Temperature 1.0 | 81 tok/s |
| A 9,400-token answer, temperature 1.0, chat page open | 79 tok/s |

Prompts are read at 1,000–1,500 tok/s up to a few thousand tokens, at about 1,850–1,900 tok/s at 16–32K, and still at about 1,200 tok/s at 120K tokens, where it decodes at 50–54 tok/s. Code is where the drafter guesses best: on prose fewer drafts are accepted, and the decode is slower.

On a GPU under 10 GB the setup recommends ISTA-DASLab's [GSQ-RCO IQ3_XXS](docs/MODELS.md#qwen4-35b-a3b), with 32 GB of RAM too: against unsloth's UD-IQ4_XS the same decode writing code (87.6 tok/s against 84.4 in the same runs), about 7% faster on structured output, prompts read 9–15% faster, 4 GB more RAM free and a smaller download. UD-IQ4_XS answers a little better, but on 32 GB its 16 GiB of experts leave the PC almost no RAM, and Windows starts moving the engine out of it.

**With 16 GB of RAM.** GSQ-RCO IQ3_XXS's experts don't all fit, so the RAM keeps a cache of the ones the conversation uses and reads the others from the SSD. On the same laptop with the experts' RAM cut to what a 16 GB PC leaves them, Mantissa decodes 33–38 tok/s in a conversation and 71 on structured output with 4 GiB of experts in RAM, 51–52 and 88–94 with 6 GiB (32 GB: 71 and 122). Long contexts work too: with 4 GiB, a 256K prompt reads at about 800 tok/s and then decodes at 28 tok/s; 1M fits, but reading a 1M-token prompt takes over an hour. [The numbers →](docs/models/qwen4-35b-a3b.md#when-the-ram-is-short)

Against other engines on the same laptop, a 64K context, three prompts of 65, 2,200 and 5,500 tokens, 256 greedy tokens each:

| Mixed prompts, 256 greedy tokens | Decode | Reading a 5,500-token prompt |
|---|---:|---:|
| **Mantissa** (DFlash 2, UD-IQ4_XS) | **57–67 tok/s** | **1,215 tok/s** |
| Unsloth Studio, automatic settings | 34–42 tok/s | 305 tok/s |
| llama.cpp b12966, best settings found | 29–30 tok/s | 769 tok/s |
| llama.cpp b12966, defaults | 29–31 tok/s | 307 tok/s |

Unsloth Studio and llama.cpp ran Unsloth's UD-Q4_K_S, a day earlier. Mantissa on that same file, with its MTP drafter, decoded at 54–61 tok/s.

Against [Strata](https://github.com/Niko1221/Strata) and its own smaller Qwen4 pack, in turns: 23–27 tok/s, and 242 tok/s on the long prompt (Mantissa in the same session, with the MTP drafter: 49–56 and 1,178). [All the numbers →](docs/models/qwen4-35b-a3b.md#benchmarks)

Against [Basalt](https://github.com/jesdga95/basalt) 0.7.1 on the same laptop, on basalt-bench's JSON prompt (greedy): Mantissa decodes at 172–175 tok/s with GSQ-RCO IQ3_XXS and about 154 with UD-IQ4_XS, Basalt at 191 with its NVFP4 experts.

**On bigger GPUs.** On one RTX PRO 6000 cut down to 8–32 GB, against llama.cpp on the same UD-IQ4_XS: from 8 to 16 GB Mantissa decodes 1.4–1.7× faster than llama.cpp's best and reads prompts 1.1–1.9× faster. From 24 GB, where the whole model fits in VRAM, llama.cpp with its MTP drafting is faster (Mantissa 0.8× on mixed prompts, 0.5–0.6× reading prompts), and Mantissa stays ahead only on code. Strata 0.2.28 on the same file and cards decodes as fast as Mantissa on 8–12 GB, faster from 16 GB (up to 1.2×), and reads prompts 1.6–2× faster from 8 GB; Mantissa is ahead of it on code (1.2–1.4×) and on 6 GB (1.36×), and on the 8 GB laptop with the same file and 16–19 GB of RAM free, where Strata reads part of its experts from the SSD, it decodes 3.3–6.4× faster than Strata. [Why, and what is missing →](docs/models/qwen4-35b-a3b.md#on-gpus-with-16-gb-or-more)

* **Drafts up to 8 tokens at a time** with the DFlash 2 drafter (0.8 GB, asked before it downloads), or two with the model's own MTP block. The model checks every draft.
* **Learns the conversation.** The experts the text keeps using move into VRAM as you chat.
* **Reads pictures** with the model's own vision tower.
* **Its quants and settings on one page.** The Models page lists the model once with its quants: switch to one, download another (GSQ-RCO IQ3_XXS and unsloth's Q3 and Q4 GGUFs) or load it. The chat's presets are the ones Qwen publishes: Thinking, and No thinking.
* **One installer on Windows.** [Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe) comes with the engine compiled: it checks the PC, finds or downloads the model and its drafter and opens the chat in a window of its own, and it updates itself from there. On Linux, `./mantissa.sh` builds and starts it.

**[Qwen4-35B-A3B: the full guide →](docs/models/qwen4-35b-a3b.md)** Benchmarks, setup, how it fits in 8 GB, limits.

## Inkling 2 Mini

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines: a 26B looped MoE, 128K of context on an 8 GB card.

<p align="center"><img src="assets/inkling2-mini-8gb-bench.svg" alt="On an RTX 5070 Laptop 8 GB with a 128K context, Mantissa decodes Inkling 2 Mini at 34 to 40 tok/s after a 5,500-token prompt, against 19.9 and 18.3 for llama.cpp with the best expert offload found (Q3 and Q4), 14.1 for the original engine and 7 to 8 for Unsloth Studio automatic settings. It reads a 37K-token prompt in 33 to 37 s, against 38.5 and 42.1 s for tuned llama.cpp and 2 min 05 s for Unsloth Studio automatic settings." width="860"></p>

* **About twice llama.cpp's best** on the 8 GB laptop at 128K (35–40 tok/s against 17–20), and faster on long prompts too: 37K tokens in 33–37 s.
* **From 24 GB down to 4 GB.** The fastest engine measured on the same file from 16 GB down, about 20 tok/s on 4 GB, and every expert in VRAM on a 24 GB card.
* **Plug and play.** At load it measures the VRAM, the PCIe link and the CPU, and sets itself.

**[Inkling 2 Mini: the full guide →](docs/models/inkling-2-mini.md)** Benchmarks on the laptop and from 24 GB down to 4 GB, setup, how it works, limits.

## The engine

* **Experts in RAM, a VRAM cache of the ones in use.** The cache follows the conversation, and it gives VRAM back when the desktop needs it.
* **The CPU computes the experts that miss.** The GPU and the CPU work side by side; on an RTX 50, where the GPU's tensor cores leave it room and the CPU computes a pack's experts slower than the link carries them, a share of the misses is copied over PCIe from RAM and computed on the GPU instead.
* **Drafting that doesn't change the answer.** Qwen4's DFlash 2 drafter (or its own MTP block) and Inkling's DSpark drafter propose tokens, and the model checks every one.
* **Long contexts on small cards.** INT8 / FP8 KV caches that take memory only as the conversation grows, with most of it in RAM when VRAM is short.
* **A server and a dashboard.** OpenAI, Anthropic and Responses APIs with streaming, tool calls, pictures and thinking levels, plus a chat dashboard in the browser. A `max_tokens` past the end of the context is lowered to the room the prompt leaves, as llama.cpp does, so agents' long budgets don't fail.
* **Windows and Linux**, on NVIDIA GPUs.

## Quick start

### Windows: the app

You need an NVIDIA RTX 20, 30, 40 or 50 series GPU with 6 GB of VRAM or more (8 GB recommended), the NVIDIA driver 580 or newer, 16 GB of RAM or more (32 GB recommended) and about 40 GB free on an SSD.

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. It installs for your user only, with no admin rights, and brings everything it needs: no CUDA toolkit, Visual Studio or Python. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu. The first time it checks the PC, asks how long your conversations may be, finds Qwen4-35B-A3B if it's already on the PC or downloads it (27.1 GB on a GPU under 10 GB, ISTA-DASLab's GSQ-RCO IQ3_XXS; after showing you the size and asking), offers the DFlash 2 drafter (0.8 GB), and builds its index.
3. The chat, the monitor and the models open in Mantissa's own window, with no model loaded until you pick one on its Models page (the same page works in a browser at http://127.0.0.1:8080, and on your phone from Settings › Use on your phone). Other programs can use the same model at `http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic).

Closing Mantissa's window stops it.

Updates happen in the app: when a new version is out, a note in the corner of the page says so, and **Update** downloads it while you keep chatting, installs it silently and opens Mantissa again. The models and their settings stay.

### Linux, or from the source

**Qwen4-35B-A3B** (NVIDIA from Volta on, 6 GB of VRAM or more with 8 GB recommended, 16 GB of RAM or more, 32 GB recommended):

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

The first run checks the PC, builds the engine, asks before downloading the model (27.1 GB on a GPU under 10 GB) and the drafter (0.8 GB) and opens the dashboard on http://127.0.0.1:8080. More in [the Qwen4 guide](docs/models/qwen4-35b-a3b.md#quick-start).

**Inkling 2 Mini** (NVIDIA RTX 30 or newer, 4 GB of VRAM or more, 24 GB of RAM): built from the source on Linux and Windows: [the Inkling guide](docs/models/inkling-2-mini.md#build-from-source-linux-and-windows).

To work on the app's look with no model and no GPU, `START-UI-DEV.bat` (`./ui-dev.sh` on Linux) opens it with a mock engine that writes sample answers.

Both answer as an OpenAI- and Anthropic-compatible server. Numbers from your own card are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml). The rest of the docs: [models](docs/MODELS.md), [setup](docs/SETUP.md), [settings](docs/SETTINGS.md), [Windows](docs/WINDOWS.md), [use it on your phone](docs/PHONE.md) (at home or over Tailscale, with a PIN or a password).

## Contributing

Help is welcome, most of all numbers from cards we have not measured.

* **A speed report:** `./mantissa.sh --bench`, then `--report` (Windows: `START-MANTISSA.bat`), in a [speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml). Name the quant beside every tok/s: two speeds on different quants don't compare.
* **A bug:** check [Didn't work as expected?](docs/TROUBLESHOOTING.md) first, then run `--report` right after the problem and attach `mantissa-report.txt` to a [bug report](https://github.com/Rccrd12/mantissa/issues/new?template=bug_report.yml).
* **A pull request:** one topic, based on `main`, with numbers before and after on your hardware.

How to measure, what a pull request needs and where help is most welcome: [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

The Inkling engine is based on [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), which built the Inkling engine for Inkling 2 Mini: the loop, the path that keeps every expert in VRAM, the tensor-core kernels for NVFP4 experts and attention, FP8 KV, and speculative decoding with the official DSpark drafter. That work is part of [Project Maya](https://github.com/mw00/project-maya) by Peasant Smith ([@mw00](https://github.com/mw00)) and the Maya contributors, which grew out of [Strata](https://github.com/Niko1221/Strata) by Niko1221. Most of the core is offered back to Project Maya in [mw00/project-maya#1095](https://github.com/mw00/project-maya/pull/1095).

The Qwen4 decode window's dense projections on int8 tensor cores and its PCIe rules (a share only on layers with 4 or more misses, the experts with the most tokens first) come from [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT).

Contributions to the original Inkling project that this one builds on:
* [@ImagineNotChetng](https://github.com/ImagineNotChetng): the 8 GB cache and CPU miss path, and `ik2-mini-8gb.json` ([#4](https://github.com/alesha-pro/maya-inkling-mini/pull/4)), which is where this project started.
* [@cobra91](https://github.com/cobra91): the Windows / CUDA 13 port and two-GPU expert parallel.
* [@PrasoonPratham](https://github.com/PrasoonPratham): Windows MSVC hardening ([#3](https://github.com/alesha-pro/maya-inkling-mini/pull/3)).
* [@joeldeteves](https://github.com/joeldeteves): `--parallel` continuous batching with a paged KV pool ([#5](https://github.com/alesha-pro/maya-inkling-mini/pull/5)).
* [@mkultraware](https://github.com/mkultraware): the Windows `serve_multi` fix and host-RAM conversation caching ([#10](https://github.com/alesha-pro/maya-inkling-mini/pull/10), [#11](https://github.com/alesha-pro/maya-inkling-mini/pull/11)).

Weights: [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its drafter by Thinking Machines, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, its [DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) by RadixArk, GGUFs by [Unsloth](https://huggingface.co/unsloth). Qwen4's language correction is yi-sudo's [qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix) and its tables, ported after [its Basalt port](https://github.com/yi-sudo/qwen4-langfix-basalt) (Apache 2.0: [third_party/licenses](third_party/licenses/qwen4-langfix-APACHE-2.0.txt)). Mantissa is the engine [Lumo](https://github.com/Rccrd12/Lumo) runs for Inkling 2 Mini.

## License

The code is MIT, like the projects it comes from ([LICENSE](LICENSE), which keeps their copyright notices). The Inkling 2 Mini and Qwen4-35B-A3B weights are Apache 2.0. The DFlash 2 drafter's model card declares no license: the setup shows where it comes from and asks before downloading it, and `--no-dflash2` drafts with the model's own MTP block instead.

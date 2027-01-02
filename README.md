<h1 align="center"><img src="assets/mantissa-logo.svg" width="40" align="top" alt=""> Mantissa</h1>

<p align="center"><b>Big mixture-of-experts models on small GPUs.</b><br>
<b>Qwen4-35B-A3B GSQ-RCO IQ3_XXS writes code at 152 tok/s on an 8 GB laptop GPU, 179 with the smaller Gyro-M-fast.<br>Mistral 5 Nano 95B-A7B GSQ-RCO IQ2_XXS writes it at 83 on the same laptop, thinking included.</b></p>

<h3 align="center"><a href="https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe">Download for Windows</a></h3>

<p align="center">An NVIDIA RTX 20 or newer. Qwen4 needs 6 GB of VRAM and 16 GB of RAM.<br>For Mistral 5 Nano, 8 GB of VRAM and 32 GB of RAM. About 40 GB of disk.</p>

<p align="center">
<a href="#quick-start"><b>Quick start</b></a> ·
<a href="#why-mantissa"><b>Why Mantissa</b></a> ·
<a href="#speed-at-a-glance"><b>Speed</b></a> ·
<a href="#models"><b>Models</b></a> ·
<a href="docs/SETUP.md"><b>Setup</b></a> ·
<a href="docs/SETTINGS.md"><b>Settings</b></a> ·
<a href="docs/TROUBLESHOOTING.md"><b>Didn't work as expected?</b></a>
</p>

<p align="center"><img src="docs/media/mantissa-demo.gif" width="960" alt="Mantissa's chat with Qwen4-35B-A3B Gyro-M on an 8 GB laptop GPU: the model writes expenses.csv and a Python script and runs it in the sandbox, the bar chart page it made opens in the Preview, and it writes its analysis beside it, at 142 tok/s for the whole answer"><br>
<sub>Real time, not sped up: Mantissa 2.2.0 with Qwen4-35B-A3B Gyro-M on an RTX 5070 Laptop (8 GB) with 32 GB of RAM, the app's default settings, Thinking Off, recorded 2026-12-27.</sub></p>

<h1 align="center" id="why-mantissa">Why Mantissa</h1>

<p align="center"><b>A local model that does the work, on the laptop you already have.</b><br>Qwen4-35B-A3B GSQ-RCO IQ3_XXS writes code at 152 tok/s on an 8 GB laptop GPU, 179 with the smaller Gyro-M-fast.<br>Mistral 5 Nano GSQ-RCO IQ2_XXS, a 95B MoE, writes it at 83, thinking included.<br>Then it runs that code, fixes it and shows you the result.</p>

### It works on your files, and your files stay safe

Name a file or a folder and the model copies it into the chat's own folder. It reads, searches and edits the copies, never the originals. You see every change line by line and choose what goes back, and each original is saved first. Regenerate an answer, and what it did to the copies is undone.

<p align="center"><img src="docs/media/why-files.png" width="760" alt="Review and put back: two copies the model changed, expenses.py and README.md, with the removed lines in red, the new ones in green, and the button that writes them over the originals"></p>

### It has its own terminal

The model writes a script, runs it, reads the error, corrects it and runs it again, by itself. Every command runs in a sandbox that sees only the chat's folder, so it can use your Python and Node without reaching the rest of your files. The terminal is on Windows only.

<p align="center"><img src="docs/media/why-terminal.png" width="760" alt="A real chat with Qwen4-35B-A3B Gyro-M: it writes expenses.csv and make_chart.py, runs the script, gets exit 1, edits the script and runs it again"></p>

### You see what it makes, live

Pages, games and charts open beside the chat and reload as the model changes them. Diagrams are drawn in the chat itself. On Windows a Python script runs there too, in a terminal you can type in.

<p align="center"><img src="docs/media/why-live.png" width="760" alt="The same chat, finished: the bar chart the script made is open in the Preview beside the answer, which was written at 113 tok/s"></p>

### You decide how far it goes

Each chat has its own permissions. **Chat** only reads and plans. **Ask**, the default, checks with you before a command uses the internet. **Run** goes ahead without asking. When a web page or a file holds text that tries to give the model orders, Mantissa shows it to you, and the internet waits for your click in Run too. Your original files change only on your click, in every mode.

<p align="center"><img src="docs/media/why-ask.png" width="760" alt="The card of a command that wants the internet, pip install matplotlib, with Deny and Allow"></p>

### Faster than 8 GB should allow

Qwen4-35B-A3B is bigger than an 8 GB card, and so are the other four here. Mantissa has its own engines for them: the parts in use stay on the GPU, and the rest waits in RAM. The GGUF you download is the one that runs, with no pruning and no requantizing.

<p align="center"><a href="#speed-at-a-glance"><img src="assets/why-speed.svg" width="760" alt="Writing code on an 8 GB laptop GPU, in tok/s, Mantissa against llama.cpp b13654 tuned: Qwen4-35B-A3B GSQ-RCO IQ3_XXS 152 against 62; Mistral 5 Nano 95B-A7B GSQ-RCO IQ2_XXS 83 against 32; Gemma 4 26B-A4B UD-Q4_K_XL 101 against 65; GLM-4.7-Flash UD-Q4_K_XL 74 against 43; Inkling 2 Mini UD-Q4_K_XL 43 against 29"></a></p>

### Long chats pick up where you left them

Close Mantissa, restart the PC or switch model, then open a long chat with Qwen4-35B-A3B or Mistral 5 Nano again. What the model has read of it comes back from the SSD instead of being read from the start. You set how much disk the chats may take, 8 GB unless you change it, and Incognito chats are never saved.

### Almost any model, dense or MoE

Paste a Hugging Face address or pick a GGUF on your disk, fine-tunes included. What Mantissa's own engines don't run, dense models too, runs on [llama.cpp](https://github.com/ggml-org/llama.cpp), which it downloads by itself. Where llama.cpp has a drafter for the model, Mantissa finds it and turns it on: Qwen3.5-9B goes from 57 to 105 tok/s with its own, on the 8 GB laptop. The files, the terminal and the Preview work the same way, and a model with an engine of Mantissa's can switch to llama.cpp and back.

<p align="center"><img src="docs/media/why-models.png" width="760" alt="The Models page: Qwen4 35B A3B, Mistral 5 Nano, Gemma 4 26B A4B and Inkling 2 Mini on Mantissa Engine, and the dense Qwen3.5-9B on llama.cpp"></p>

### Simple from the first minute

One installer on Windows. The setup picks a model that fits your PC and downloads it, then you type. **Tune for this PC** tries the engine's settings on your hardware and keeps the ones that measure faster.

<p align="center"><img src="docs/media/why-simple.png" width="760" alt="Mantissa's start page: What are we building today?, a message box with Qwen4 35B A3B ready, and four suggestions"></p>

### Yours, on every device

Open the same Mantissa from your phone, at home or away, with a PIN or a password. Coding agents and other programs reach it through the OpenAI and Anthropic APIs. The model runs on your PC, web search stays off until you turn it on, and it is all open source, under the MIT license.

<p align="center"><img src="docs/media/why-anywhere.png" width="480" alt="Mantissa on a phone: the start page, and the menu that switches model"></p>

## Speed at a glance

Five models on one laptop: an RTX 5070 Laptop with 8 GB, 32 GB of RAM and a Core Ultra 9 285H, on Windows. Both engines run the same file and take turns, at a context of 128K for Qwen4, 64K for Mistral 5 Nano and 32K for the others. In tok/s, **Mantissa** / llama.cpp:

| Model and file | Writing code | Writing after a long prompt | Reading that prompt |
|---|---:|---:|---:|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md#against-llamacpp), GSQ-RCO IQ3_XXS | **152** / 62 | **131** / 60 | **2,653** / 1,255 |
| [Mistral 5 Nano 95B-A7B](docs/models/mistral-5-nano.md#what-to-expect), GSQ-RCO IQ2_XXS | **83** / 32 | **75** / 33 | **825** / 327 |
| [Gemma 4 26B-A4B](docs/models/other-models.md#what-runs), UD-Q4_K_XL | **101** / 65 | **101** / 58 | **3,112** / 1,563 |
| [GLM-4.7-Flash](docs/models/other-models.md#what-runs), UD-Q4_K_XL | **74** / 43 | **67** / 37 | **1,897** / 1,074 |
| [Inkling 2 Mini](docs/models/inkling-2-mini.md#against-llamacpp), UD-Q4_K_XL | **43** / 29 | **43** / 28 | **1,282** / 728 |

Measured on 2026-12-27 with 2.2.0's engines, but for Inkling 2 Mini, on 2026-12-23. The long prompt is 6,300 tokens for Qwen4, 5,100 for Mistral and 8,000 for the others. Answers are greedy and of 600 tokens, except Mistral's, below, and Inkling's, of 200. Gemma's and GLM's are mostly thinking. The figures are medians of 3 runs.

* **Mistral 5 Nano is measured with the app's prompt and settings:** its instructions and tools, whole answers of 500 to 4,000 tokens, thinking included, temperature 0.7. The program alone, after the thinking, comes at 100 tok/s against 34. ISTA-DASLab's file is on the Models page from 2.2.1; [the guide](docs/models/mistral-5-nano.md#ista-daslabs-gguf) says how to run it on 2.2.0.
* **Qwen4 is faster still with Gyro-M-fast:** 179 tok/s on code, 145 after the long prompt and 140 on average over eight prompts, measured in the same way. It is [less precise on prose](#quality), and close on code. It isn't in the table because llama.cpp can't open that file. The setup's choice is IQ3_XXS, and Gyro-M-fast is a click away on the Models page.
* **llama.cpp is b13654 at its best here:** its expert cache is on and tuned for this laptop. Started with only the model and the context, it writes Qwen4 at 31 tok/s on average. On Qwen4 both engines have a 4-bit KV cache, which at 128K makes llama.cpp faster than its default.
* **Drafters:** Mantissa drafts with the MTP on Qwen4, Mistral 5 Nano and Gemma 4. llama.cpp does on Gemma 4 alone, because it slows the other two down. On Gemma 4 and GLM Mantissa also guesses from text that repeats.
* **The gap depends on the text.** Qwen4 is closest on Italian prose, 95 tok/s against 65. Over eight prompts it averages 123 against 63.
* **With 2.2.2, on the same laptop:** GLM-4.7-Flash writes code at 77 tok/s where it wrote at 69, and Gemma 4 with Drafting off at 76 where it wrote at 72. Mistral 5 Nano's GSQ-RCO IQ2_XXS goes from 79 to 85 with Drafting off. Qwen4 is as fast as in the table: 150 on code, [with five more of its files](#other-files-of-qwen4-and-mistral-5-nano). llama.cpp wasn't run again that day, so these stay out of the table.
* **Your PC will differ.** The same laptop moves by 10–18% from one session to the next.

<p align="center"><a href="docs/models/qwen4-35b-a3b.md#against-llamacpp"><img src="assets/qwen4-35b-8gb-bench.svg" width="860" alt="Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an RTX 5070 Laptop 8 GB at a 128K context, both engines on the same file: after a 6,300-token prompt Mantissa writes at 131 tok/s with the MTP drafter and llama.cpp b13654 with its expert cache tuned at 60; they read that prompt at 2,653 and 1,255 tok/s"></a></p>

### Other files of Qwen4 and Mistral 5 Nano

Mantissa alone, on the same laptop. A bigger file is mostly slower and takes more RAM. Six files of Qwen4-35B-A3B, in tok/s:

| File | Writing code | Writing Italian | Chat | Writing after a long prompt | Reading that prompt | Its experts, in RAM | Least RAM left free |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gyro-M-fast | **176** | **106** | **118** | **175** | **2,609** | 8.0 GiB | 6.3 GiB |
| UD-IQ2_XS | 153 | 93 | 106 | 127 | 2,534 | 9.5 GiB | 5.3 GiB |
| GSQ-RCO IQ3_XXS, the setup's choice | 150 | 94 | 102 | 129 | 2,317 | 11.3 GiB | 3.3 GiB |
| UD-Q2_K_XL | 134 | 89 | 102 | 118 | 2,545 | 12.4 GiB | 3.2 GiB |
| GSQ-RCO Q4_K_S | 125 | 85 | 94 | 112 | 1,978 | 15.8 GiB | 1.0 GiB |
| UD-Q4_K_XL | 110 | 77 | 78 | 90 | 1,888 | 19.9 GiB | almost none |

Measured on 2027-01-01 with 2.2.2's engine, the files taking turns: a 128K context, the MTP drafter, greedy answers of 600 tokens without thinking, medians of 3 runs. The long prompt is about 6,000 tokens. A few small programs were open.

* **With 32 GB of RAM, the two 4-bit files leave little or nothing for other programs.** They are for a PC with more RAM.
* **UD-IQ2_XS here is unsloth's newer Dynamic v3.5 file**, not yet the one on the Models page.

The three files of Mistral 5 Nano ran on the same evening with the same engine and settings, so their rows compare with each other:

| Mistral 5 Nano 95B-A7B file | Size | Short questions | Writing after a 64K text | Reading that text |
|---|---:|---:|---:|---:|
| Gyro-S | 23.2 GB | **93** | **78** | **1,970** |
| UD-IQ2_XXS | 26.8 GB | **93** | **83** | **1,988** |
| GSQ-RCO IQ2_XXS | 28.1 GB | **95** | **85** | **2,013** |

2026-12-29, an engine between 2.2.1 and 2.2.2, a 64K context, temperature 0.7, one run. The short questions are 84, with answers of about 210 tokens, thinking included. The long text is a novel in Italian, with seven questions on it. The table at the top has GSQ-RCO IQ2_XXS at 83: there the prompt has the app's instructions and tools, and the answers are longer.

GSQ-RCO IQ3_XXS, 37.0 GB, is more precise and doesn't fit in the RAM, so part of it is read from the SSD at every token. On 2026-12-31, with 2.2.2's engine, it wrote at **56 tok/s** over 12 questions with Drafting off, and at 50 with it on. With Drafting off too, over 6 questions, Gyro-S wrote at 80 and GSQ-RCO IQ2_XXS at 85.

### Other cards

On a rented RTX 3070 with 8 GB and a server's processor, 2.2.2 writes with Mistral 5 Nano at 79 to 86 tok/s, where the version before wrote at 40 to 45 and llama.cpp writes at 51 on the same file. Measured on 2026-12-31.

**An RTX 20 or 40 runs the same faster path from 2.2.2, but nobody has measured it there.** Mistral 5 Nano's first start checks it on the card, and goes back to the slower path by itself if it fails. If you have one of these cards, a [speed report](#contributing) helps.

Speeds from other cards and earlier engines are in the [archive](bench/archive/README.md).

## Quality

The speed costs next to no accuracy. On the same Qwen4 GSQ-RCO IQ3_XXS file, both with a 4-bit KV cache, Mantissa and llama.cpp end up equally far from a better quant, UD-Q4_K_XL: a KL divergence of 0.151 nats and 0.149, within the measurement error. Held directly against llama.cpp with a full-precision cache, Mantissa is slightly further than llama.cpp's own 4-bit cache, 0.0289 against 0.0252.

**The faster file is less precise.** Gyro-M-fast is at 0.243 from the same quant. On code it is close to IQ3_XXS, 0.142 against 0.129; the gap is on prose, in Italian most of all. Measured on 2026-12-27 with 2.2.0.

<p align="center"><a href="bench/kld.md"><img src="assets/qwen4-kld-vs-llama.svg" width="860" alt="KL divergence on Qwen4-35B-A3B with a 4-bit KV cache, in nats, over four texts. From llama.cpp with an F16 cache on the same IQ3_XXS file: Mantissa 0.0289, llama.cpp 0.0252. From the larger UD-Q4_K_XL: IQ3_XXS 0.151 in Mantissa and 0.149 in llama.cpp, Gyro-M-fast 0.243"></a></p>

**Mistral and Gemma guess the next word as well as in llama.cpp.** The perplexity over the same four texts is 6.72 in both engines for Mistral 5 Nano (ISTA-DASLab's GSQ-RCO IQ2_XXS) and 11.11 in both for Gemma 4 26B (UD-Q4_K_XL). The single probabilities still move a little. From llama.cpp with its experts on the CPU, the KL divergence is:

| File | Mantissa | llama.cpp with its expert cache |
|---|---:|---:|
| Mistral 5 Nano, GSQ-RCO IQ2_XXS | 0.0092 | 0.0022 |
| Gemma 4 26B, UD-Q4_K_XL | 0.0104 | 0.0083 |

**[How it was measured →](bench/kld.md)**

## Models

| Model | Needs | Good to know |
|---|---|---|
| **[Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)** | 6 GB of VRAM, 16 GB of RAM | The setup's choice. Reads pictures, up to 1M tokens of context |
| **[Mistral 5 Nano](docs/models/mistral-5-nano.md)** | 32 GB of RAM for the smallest files | 95B, reads pictures. Its Gyro-S file is 23.2 GB and starts answering a 6,000-token prompt in 2.75 s on an RTX 5070 Laptop |
| **[Inkling 2 Mini](docs/models/inkling-2-mini.md)** | RTX 30 or newer, 4 GB of VRAM | 26B, reads pictures, 128K of context on an 8 GB card |
| **[Gemma 4 26B-A4B, Qwen3-30B-A3B, GLM-4.7-Flash, Flint 1.1](docs/models/other-models.md)** | Depends on the file | Mantissa's general engine for mixtures of experts |
| **[Qwen3.8-Flash-Next](docs/models/other-models.md#qwen38-flash-next-larger-than-the-ram)** | 68 GB of disk | Larger than the RAM: it reads part of its experts from the SSD. Reads pictures, not tried on a GPU yet |
| **[Other models, dense ones too](docs/MODELS.md#models-on-llamacpp)** | Depends on the file | Run on llama.cpp, at llama.cpp's own speed, with a [drafter](docs/MODELS.md#the-drafter-of-a-model-on-llamacpp) where there is one |

Add a model by its Hugging Face address or from a file on your disk, fine-tunes included. Mantissa reads the file's header before the download and says which engine runs it. **[What runs and what doesn't →](docs/models/other-models.md)**

## Quick start

### Windows

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. It installs for your user, with no admin rights and nothing else to install: the NVIDIA driver 580 or newer is enough. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu. The first time it checks the PC and asks how long your conversations may be. It then finds the model on the PC or downloads it after showing the size: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 27.1 GB of which 11.5 are its n-gram table, on a GPU under 10 GB.
3. Pick a model on the Models page and chat. Other apps reach it at `http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic), coding agents as [docs/HARNESSES.md](docs/HARNESSES.md) shows, and your phone or another device from Settings › Use on other devices.

Updates happen in the app: **Update** downloads the new version while you chat and opens Mantissa again, with your models and settings.

For Open WebUI, scripts or a launcher of your own, the releases from 2.2.2 also have `Mantissa-Server-Windows.zip`: the same compiled engines and server, [run from a terminal](docs/WINDOWS.md#from-a-terminal-without-the-window) without the app's window.

### Linux, or from the source

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

The first run checks the PC, builds the engines, asks before every download and opens the page on http://127.0.0.1:8080. [SETUP.md](docs/SETUP.md) has every step and option.

### With your own GGUFs or launcher

* **Your GGUFs:** Models › **Add a model** takes a file or a whole folder and says why one can't run. In a terminal it is `START-MANTISSA.bat --setup --add-model D:\models`.
* **Your launcher** starts `START-MANTISSA.bat --config mantissa-<model>.json --port 8080` in Mantissa's folder. `mantissa.exe` alone is only the engine, with no HTTP API.
* **On Windows the model loads at the first request** and the browser opens by itself: `MANTISSA_START_UNLOADED=0` loads it at the start, `MANTISSA_OPEN=0` keeps the browser closed.
* **Engine flags** go in the config's `"args"` and environment variables in its `"env"`: [SETTINGS.md](docs/SETTINGS.md) lists them, [SETUP.md](docs/SETUP.md) the command-line options.

## How it works

* **Experts in RAM, a VRAM cache of the ones in use.** The cache follows the conversation, and gives VRAM back when the desktop needs it.
* **The CPU computes the experts that miss.** It works beside the GPU, and on an RTX 30 or 50 a share of the misses crosses PCIe to the GPU instead.
* **Drafting that doesn't change the answer.** A drafter proposes several tokens and the model checks them all in one step. On Qwen4 you can choose between [two drafters](docs/models/qwen4-35b-a3b.md#drafting): the MTP, the default, is ahead on prose and chat, and DFlash 2 on maths and long JSON.
* **Long chats kept on the SSD.** What Qwen4 and Mistral 5 Nano have read of a chat of 4,096 tokens or more is saved, and read back after a restart.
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

Mistral 5 Nano's written token as a fixed list of CUDA graphs, where the GPU picks its own experts, and its wide-load products with the matrices that stay on the GPU come from the C2-Lite fork of Strata ([Makdok/strata-c2-lite](https://github.com/Makdok/strata-c2-lite), MIT). Keeping on the card an expert that was brought in for one token is an idea of [PhorelStrata](https://github.com/phorel/phorelstrata)'s (MIT).

Keeping what a long chat has read on the SSD is an idea of [nimblechonk](https://github.com/hamb1y/nimblechonk) by hamb1y (MIT); no code of it is used.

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

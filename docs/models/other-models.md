# Other models on Mantissa: how it works

Mantissa runs mixture-of-experts models on small cards. Qwen4-35B-A3B and Inkling 2 Mini have engines and guides of their own; every other model goes through the same path: Mantissa reads the GGUF's header, says whether it can run it, and hands it to the engine that knows its parts. This guide explains that path: how a model is added, which ones run, which don't and why, and what happens when a new model comes out.

Back to the [README](../../README.md) · the two models with their own guide: [Qwen4-35B-A3B](qwen4-35b-a3b.md) and [Inkling 2 Mini](inkling-2-mini.md) · the setup's reference: [MODELS.md](../MODELS.md) · every setting: [SETTINGS.md](../SETTINGS.md#the-moe-engine)

- [Mantissa's three engines](#mantissas-three-engines)
- [Adding a model](#adding-a-model)
- [What runs](#what-runs)
- [What doesn't run, and why](#what-doesnt-run-and-why)
- [How a big model fits in a small card](#how-a-big-model-fits-in-a-small-card)
- [Qwen3.8-Flash-Next, larger than the RAM](#qwen38-flash-next-larger-than-the-ram)
- [When a new model comes out](#when-a-new-model-comes-out)

## Mantissa's three engines

| Engine | Runs | Built for |
|---|---|---|
| **Qwen4 engine** | Qwen4-35B-A3B and Qwen3.8-Flash-Next | Qwen4's layers, its DFlash 2 and MTP drafters, prompts read on fused int8 kernels |
| **Inkling engine** | Inkling 2 Mini, and Inkling-2-Small by hand | Inkling's looped layers and its DSpark drafter |
| **MoE engine** | Gemma 4 26B-A4B and any other MoE whose parts it knows | A model built from its GGUF: each layer's attention, router and experts, from the pieces the file names |

The first two are tuned for one model each, which is where Mantissa's fastest numbers come from. The MoE engine is general: a new model needs no code when every piece of it is one the engine already has.

## Adding a model

1. On the Models page, **Add a model › From Hugging Face or this PC**, and type the model's repository (`ORG/NAME`, or `ORG/NAME:QUANT` for one of its files), a Hugging Face link, or the path of a `.gguf` or of a folder of them on this PC (**Browse** picks either). The setup window has the same field under **Other model**, and a terminal has `./mantissa.sh --setup --add-model unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-Q4_K_XL`.
2. Mantissa reads the file's header alone, a few MB, and answers before any download: which engine runs it, how big it is, and what is missing when it can't run it.
3. **Download and set up** fetches the files at the repository's current commit and checks them, writes the model's tokenizer and chat template from the GGUF, and adds the model to the Models page with a config of its own.

A Qwen4-35B-A3B, Gemma 4 26B-A4B or Inkling 2 Mini file, anyone's fine-tune or quant included, goes through that model's own setup instead. A Qwen3.8-Flash-Next file goes through the Qwen4 engine's setup as a model of its own: its own row and config, its own MTP drafter and image encoder. `ollama pull hf.co/ORG/NAME:QUANT` against Mantissa adds a model the same way.

## What runs

| Model | Engine | Status |
|---|---|---|
| **Qwen4-35B-A3B** | Qwen4 | The main model ([guide](qwen4-35b-a3b.md)) |
| **Inkling 2 Mini** | Inkling | From 4 to 24 GB ([guide](inkling-2-mini.md)) |
| **Gemma 4 26B-A4B** | MoE | With pictures and its MTP drafter; in the Windows app from 2.2.0 |
| **Qwen3 MoE**: Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3-235B-A22B | MoE | Checked against llama.cpp token by token |
| **DeepSeek 2**: GLM-4.7-Flash, DeepSeek-V2-Lite, DeepSeek-V3 and their fine-tunes | MoE | Checked against llama.cpp token by token; drafts with the GGUF's own MTP block |
| **Flint 1.1** | MoE | Runs after a check at its first load |
| **Dense models** and other MoE models | [llama.cpp](../MODELS.md#models-on-llamacpp) | With pictures when the model reads them, at llama.cpp's own speed; not measured by Mantissa |
| **Qwen3.8-Flash-Next** | Qwen4 | From the Models page, bigger than the RAM ([below](#qwen38-flash-next-larger-than-the-ram)); not measured through the setup yet |
| **Inkling-2-Small** | Inkling | By hand, on servers with about 330 GB of RAM ([MODELS.md](../MODELS.md#inkling-2-small-by-hand-for-now)) |

**The first-load check.** A model of an architecture Mantissa never ran is set up with a warning that it may not start or may answer wrong. When it first loads, the engine scores a short text of about 500 tokens in English, Italian and code; a model it computes wrong predicts that text badly, a perplexity above 60 or fewer than a quarter of its tokens guessed, and is not served. The verdict is kept, so the check runs once per model file.

**What is measured.** On the 8 GB laptop of the other guides, 2026-12-27, Mantissa 2.2.0 against llama.cpp b13654 with its own expert cache, tuned by its `moe-cache-tune.py`. Unsloth's `UD-Q4_K_XL` of each model, a 32K context, greedy answers of 600 tokens, medians of 3 rounds taking turns, in tok/s:

| | Gemma 4 26B-A4B, Mantissa | llama.cpp | GLM-4.7-Flash, Mantissa | llama.cpp |
|---|---:|---:|---:|---:|
| Code | **101** | 65 | **74** | 43 |
| Prose | **96** | 55 | **76** | 44 |
| Reasoning | **138** | 79 | **76** | 40 |
| After an 8,000-token prompt | **101** | 58 | **67** | 37 |
| **Mean** | **109** | 64 | **73** | 41 |
| Reading that prompt | **3,112** | 1,563 | **1,897** | 1,074 |
| First word after it | **2.6 s** | 5.2 s | **4.2 s** | 7.5 s |

The answers start with the thinking, which takes most of the 600 tokens. Gemma 4 drafts with its MTP in both engines; with GLM neither uses one. Mantissa also guesses from text that repeats, with both models. The expert caches start empty, where the app starts from the experts of your last chats. Speeds move by 10-18% from one session to the next, so compare only within the table. Qwen3-30B-A3B and Flint 1.1 aren't measured against other engines yet, and the MoE engine's files say "not measured by Mantissa".

Gemma 4 guesses four texts as well as in llama.cpp, with a perplexity of 11.11 in both. Its KL divergence from llama.cpp with the experts on the CPU is 0.0104, against 0.0083 for llama.cpp's own expert cache (2026-12-28, [the measurement](../../bench/kld.md#measured-2026-12-28)).

## What doesn't run, and why

| What | Why |
|---|---|
| **An architecture llama.cpp doesn't have either** | A new kind of attention, router or layer needs its kernels written first, in one of the two |
| **No chat template in the GGUF** | The template comes from the file; without it, no engine can format a conversation |
| **An Inkling file split in parts** | The Inkling engine reads one file |
| **Mantissa's own engines for GLM-5.3, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash** | They were removed in 2.0.0, when Mantissa focused on the models it runs best. The code is still in git history |
| **AMD and Apple GPUs** | Mantissa is CUDA only since 2.0.0: an NVIDIA RTX 20 or newer |

For a model not in these lists, `python tools/gguf_inspect.py MODEL.gguf`, or `hf:ORG/REPO/PATH.gguf` for a file on Hugging Face, reads its header and says which engine runs it, which of its pieces Mantissa has and where, whether it carries an MTP drafter, and how much of it a 6 to 24 GB card would hold.

## How a big model fits in a small card

A 26B or 30B mixture of experts in 4 bits has 15–20 GB of experts, more than an 8 GB card holds, but each token uses only a few of them. Mantissa's engines build on that:

* **The experts live in RAM, and the card keeps a cache of the ones in use.** After each step the experts used most take the place of ones used less, so the cache follows the conversation, and the next start begins with the experts this PC used most.
* **The CPU computes the experts the card doesn't hold**, from RAM, while the GPU runs the rest of the layer; the Qwen4 engine also copies a share of them over PCIe.
* **Prompts are read in big passes**, up to 4,096 tokens at a time on the MoE engine, so each layer's experts are copied to the card once for the whole pass, and the next layer's while this one runs. Experts go to the GPU 16 a launch, grouped by how many tokens picked them.
* **The attention reads the conversation once.** Reading a prompt or writing, the heads and tokens that share keys and values go through them together on tensor cores, so an answer slows down little after a long prompt.
* **Drafting.** A drafter guesses the next tokens and the model checks them all in one step, so the answer is the model's own. On the MoE engine every model drafts from the conversation when it repeats something written before. A model whose GGUF carries its own MTP block drafts with that too, unless Drafting is off on the Models page: on 8 GB GLM-4.7-Flash writes 13 to 20% faster with it. Its published GGUFs leave the block out, so Mantissa downloads it with the model, 2 GB.

## Qwen3.8-Flash-Next, larger than the RAM

Qwen3.8-Flash-Next is a 48-layer mixture of 512 experts that runs on the Qwen4 engine. ISTA-DASLab's GSQ-RCO IQ2_XS is 68 GB, 33 GB of them experts. On the laptop with 31 GB of RAM the card keeps about 1.3 GiB of experts and the RAM 17 GiB, and the rest is read from the SSD as the conversation needs it.

It isn't measured with the current engine yet: the tables of 2026-12-11 are in the [archive](../../bench/archive/other-figures.md#docsmodelsother-modelsmd). A question asked a second time runs faster, because the experts it routes are already in the VRAM and the RAM. The setup ranks the first start's experts by what its drafter measurement routed, and the PC learns the rest as you use it.

Unsloth's UD-IQ2_XS runs too: 76 GB, with 39.4 GB of experts. A pack whose experts the RAM can't hold reads them in tiers, VRAM, then RAM, then the SSD, instead of loading them all; the card leaves room for the drafter; and DFlash 2 reads the layer Qwen3.8's drafter was trained on ([CHANGELOG.md](../../CHANGELOG.md)).

It reads pictures with its own image encoder, unsloth's `mmproj-F16.gguf` (0.9 GB), which the setup downloads with any quant of the model; `--no-vision` leaves it out. Run the setup again to add it to a model already set up. The encoder reads pictures for it on the CPU; the model's answers about them haven't been tried on a GPU yet.

## When a new model comes out

Mantissa reads GGUF files, so a new model can come in as soon as someone publishes it as a GGUF. What happens then depends on what the model is made of:

1. **A new fine-tune or quant of a model Mantissa runs**, such as a Qwen4-35B-A3B fine-tune or another quant of Gemma 4 26B-A4B: it goes through that model's own setup and runs the same day, on the same engine.
2. **A new model in the Qwen3 MoE or DeepSeek 2 family**: add it from the Models page and it runs the same day on the MoE engine, with no new version of Mantissa. If its GGUF carries an MTP block, it drafts with it.
3. **Another MoE, or a dense model**, of an architecture llama.cpp has: it runs on llama.cpp. A MoE can get an engine of Mantissa's later: its pieces are written, checked against llama.cpp token by token, and come with an update.
4. **An architecture neither has**: the setup says so and downloads nothing. llama.cpp's update in Settings › About and updates may bring it.

To know which case a new model is before downloading it, add it on the Models page, which reads only the header, or run `python tools/gguf_inspect.py hf:ORG/REPO/PATH.gguf`, which lists its pieces and which of them Mantissa has. A model you'd like Mantissa to run, or numbers from your card, are welcome as an [issue](https://github.com/Rccrd12/mantissa/issues/new/choose) or a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

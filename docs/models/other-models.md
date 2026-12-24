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

1. On the Models page, **Add a model › From Hugging Face or a file**, and type the model's repository (`ORG/NAME`, or `ORG/NAME:QUANT` for one of its files), a Hugging Face link, or the path of a `.gguf` on this PC. The setup window has the same field under **Other model**, and a terminal has `./mantissa.sh --setup --add-model unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-Q4_K_XL`.
2. Mantissa reads the file's header alone, a few MB, and answers before any download: which engine runs it, how big it is, and what is missing when it can't run it.
3. **Download and set up** fetches the files at the repository's current commit and checks them, writes the model's tokenizer and chat template from the GGUF, and adds the model to the Models page with a config of its own.

A Qwen4-35B-A3B, Gemma 4 26B-A4B or Inkling 2 Mini file, anyone's fine-tune or quant included, goes through that model's own setup instead. A Qwen3.8-Flash-Next file goes through the Qwen4 engine's setup as a model of its own: its own row and config, its own MTP drafter, and no pictures. `ollama pull hf.co/ORG/NAME:QUANT` against Mantissa adds a model the same way.

## What runs

| Model | Engine | Status |
|---|---|---|
| **Qwen4-35B-A3B** | Qwen4 | The main model, measured on every release ([guide](qwen4-35b-a3b.md)) |
| **Inkling 2 Mini** | Inkling | Measured from 4 to 24 GB ([guide](inkling-2-mini.md)) |
| **Gemma 4 26B-A4B** | MoE | With pictures and its MTP drafter; not offered by the Windows app yet |
| **Qwen3 MoE**: Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3-235B-A22B | MoE | Checked against llama.cpp token by token |
| **DeepSeek 2**: GLM-4.7-Flash, DeepSeek-V2-Lite, DeepSeek-V3 and their fine-tunes | MoE | Checked against llama.cpp token by token; can draft with the GGUF's own MTP block, `--mtp-nextn 1`, slower on 8 GB |
| **Flint 1.1** and other MoE GGUFs whose pieces the engine has | MoE | Run after a check at their first load |
| **Qwen3.8-Flash-Next** | Qwen4 | From the Models page, bigger than the RAM ([below](#qwen38-flash-next-larger-than-the-ram)); not measured through the setup yet |
| **Inkling-2-Small** | Inkling | By hand, on servers with about 330 GB of RAM ([MODELS.md](../MODELS.md#inkling-2-small-by-hand-for-now)) |

**The first-load check.** A model of an architecture Mantissa never ran is set up with a warning that it may not start or may answer wrong. When it first loads, the engine scores a short text of about 500 tokens in English, Italian and code; a model it computes wrong predicts that text badly, a perplexity above 60 or fewer than a quarter of its tokens guessed, and is not served. The verdict is kept, so the check runs once per model file.

**What is measured.** On the 8 GB laptop of the other guides, 2026-12-23, against llama.cpp b13654 with its own expert cache, tuned by its `moe-cache-tune.py`. A 32K context, 200 greedy tokens an answer, the engines taking turns, unsloth's `UD-Q4_K_XL` of each model, in tok/s:

| | Mantissa | llama.cpp, tuned |
|---|---:|---:|
| **Gemma 4 26B-A4B**, its MTP drafter in both: code / thinking / after an 8,000-token prompt | **80** / **94** / **72** | 64 / 74 / 59 |
| Reading that prompt | **2,678** | 1,328 |
| **GLM-4.7-Flash**, no drafter in either: code / prose / thinking / after an 8,000-token prompt | **49** / **50** / **49** / **46** | 35 / 38 / 36 / 35 |
| Reading that prompt | **1,206** | 1,038 |

Gemma's rows are medians of 3 runs, GLM's means of 2; Mantissa was ahead in every pair of runs. Speeds move by 10-18% from one session to the next, so compare only within the table. Qwen3-30B-A3B and Flint 1.1 aren't measured against other engines yet, and the MoE engine's files say "not measured by Mantissa".

## What doesn't run, and why

| What | Why |
|---|---|
| **Dense models** | Mantissa's speed comes from keeping a mixture of experts' experts in RAM with a VRAM cache of the ones in use. A dense model uses every weight for every token, so there is nothing to cache: llama.cpp is the right tool for it |
| **A MoE with a piece the engine doesn't have** | A new kind of attention, router or layer needs its kernels written first. The setup names the pieces that are missing |
| **A tokenizer Mantissa can't read** | Mantissa reads byte-level BPE with the pre-tokenizers of Qwen, Qwen2, GLM-4/5, DeepSeek-V3, Flint and o200k, and Gemma's SentencePiece. Another one needs its rules transcribed |
| **No chat template in the GGUF** | Mantissa writes the template from the file; without it, it can't format a conversation |
| **Gemma 4 E2B and E4B** | Their per-layer embeddings are a piece the MoE engine doesn't have |
| **An Inkling file split in parts** | The Inkling engine reads one file |
| **GLM-5.3, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash** | Their engines were removed in 2.0.0, when Mantissa focused on the models it runs best. The code is still in git history |
| **AMD and Apple GPUs** | Mantissa is CUDA only since 2.0.0: an NVIDIA RTX 20 or newer |

For a model not in these lists, `python tools/gguf_inspect.py MODEL.gguf`, or `hf:ORG/REPO/PATH.gguf` for a file on Hugging Face, reads its header and says which engine runs it, which of its pieces Mantissa has and where, whether it carries an MTP drafter, and how much of it a 6 to 24 GB card would hold.

## How a big model fits in a small card

A 26B or 30B mixture of experts in 4 bits has 15–20 GB of experts, more than an 8 GB card holds, but each token uses only a few of them. Mantissa's engines build on that:

* **The experts live in RAM, and the card keeps a cache of the ones in use.** After each step the experts used most take the place of ones used less, so the cache follows the conversation, and the next start begins with the experts this PC used most.
* **The CPU computes the experts the card doesn't hold**, from RAM, while the GPU runs the rest of the layer; the Qwen4 engine also copies a share of them over PCIe.
* **Prompts are read in big passes**, up to 4,096 tokens at a time on the MoE engine, so each layer's experts are copied to the card once for the whole pass, and the next layer's while this one runs. Experts go to the GPU 16 a launch, grouped by how many tokens picked them.
* **The attention reads the conversation once.** Reading a prompt or writing, the heads and tokens that share keys and values go through them together on tensor cores, so an answer slows down little after a long prompt.
* **Drafting.** A drafter guesses the next tokens and the model checks them all in one step, so the answer is the model's own. On the MoE engine the models whose GGUF carries an MTP block draft with it, and every model drafts from the conversation when it repeats something written before.

## Qwen3.8-Flash-Next, larger than the RAM

Qwen3.8-Flash-Next is a 48-layer mixture of 512 experts that runs on the Qwen4 engine. ISTA-DASLab's GSQ-RCO IQ2_XS is 68 GB, 33 GB of them experts. On the laptop with 31 GB of RAM the card keeps about 1.3 GiB of experts and the RAM 17 GiB, and the rest is read from the SSD as the conversation needs it.

2026-12-11, greedy, thinking off, an 8K context; a 32-token short answer, 256 tokens of chat and of code, a 164-token repeat and a 64-token edit, each the first time it is asked, in tok/s:

| Qwen3.8-Flash-Next | Short / chat / code / repeat / edit | Reading a prompt | Least free RAM |
|---|---:|---:|---:|
| **Mantissa**, GSQ-RCO IQ2_XS, MTP drafter | **12.8** / **15.4** / 18.5 / 18.1 / 10.0 | **42–48** | 1.1–2.9 GB |
| Mantissa, GSQ-RCO IQ2_XS, DFlash 2 | 10.8 / 10.6 / **19.0** / **19.7** / 10.2 | | |
| Mantissa, Unsloth UD-IQ2_XS, MTP drafter | 5.8 / 8.0 / 11.5 / 12.2 / 7.1 | | |
| llama.cpp, Unsloth UD-IQ2_XS | 5.8 / 10.4 / 10.4 / 9.4 / **10.9** | 5.5–6.3 | 0.1–1.3 GB |

The same question asked a second time runs faster, 20–30 tok/s, because the experts it routes are already in the VRAM and the RAM: that is not what a new conversation sees. In the app, 2.0.4 started at about 12 tok/s, with an expert profile that did not know which experts the model uses; after Tune for this PC and with the experts the PC learned, a chat ran at 17.8 tok/s. From 2.0.5 the setup ranks the profile by what its drafter measurement routed, so the first start begins with the experts the model uses.

GSQ-RCO IQ2_XS is run here as Strata's tools pack it, with their expert profile and MTP layer; Unsloth's UD-IQ2_XS is 76 GB with 39.4 GB of experts. Each arm ran once, so these numbers are rough. In 2.0.2 a pack whose experts the RAM can't hold reads them in tiers, VRAM, then RAM, then the SSD, instead of loading them all; the card leaves room for the drafter; and DFlash 2 reads the layer Qwen3.8's drafter was trained on ([CHANGELOG.md](../../CHANGELOG.md)).

## When a new model comes out

Mantissa reads GGUF files, so a new model can come in as soon as someone publishes it as a GGUF. What happens then depends on what the model is made of:

1. **A new fine-tune or quant of a model Mantissa runs**, such as a Qwen4-35B-A3B fine-tune or another quant of Gemma 4 26B-A4B: it goes through that model's own setup and runs the same day, on the same engine.
2. **A new MoE whose pieces the MoE engine already has**, for example a new model in the Qwen3 MoE or DeepSeek 2 family, or one that reuses their kind of attention, router and experts: add it from the Models page and it runs the same day, with no new version of Mantissa. If its architecture was never checked, the setup says so and the first-load check refuses it if the engine computes it wrong. If its GGUF carries an MTP block, it drafts with it.
3. **A MoE with a piece Mantissa doesn't have yet**, such as a new kind of attention, a new router or a tokenizer that splits text a new way: the setup says which piece is missing and downloads nothing. That piece has to be written, its kernels checked against llama.cpp token by token, and it comes with a Mantissa update. Then the model, and every later one built from the same pieces, runs like case 2.
4. **A dense model** stays outside Mantissa: keeping experts in RAM doesn't help it, and llama.cpp is the tool for it.

To know which case a new model is before downloading it, add it on the Models page, which reads only the header, or run `python tools/gguf_inspect.py hf:ORG/REPO/PATH.gguf`, which lists its pieces and which of them Mantissa has. A model you'd like Mantissa to run, or numbers from your card, are welcome as an [issue](https://github.com/Rccrd12/mantissa/issues/new/choose) or a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

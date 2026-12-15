# Other models on Mantissa

Besides Qwen4-35B-A3B and Inkling 2 Mini, Mantissa runs other mixture-of-experts models from their GGUF: Qwen3-30B-A3B, GLM-4.7-Flash, Flint 1.1 and others whose pieces its MoE engine knows, added from the app by their Hugging Face address or from your disk. Qwen3.8-Flash-Next, bigger than the RAM, runs on the Qwen4 engine with its experts read from the SSD.

Back to the [README](../../README.md) · the two models with their own guide: [Qwen4-35B-A3B](qwen4-35b-a3b.md) and [Inkling 2 Mini](inkling-2-mini.md) · the setup's reference: [MODELS.md](../MODELS.md#another-model) · every setting: [SETTINGS.md](../SETTINGS.md#the-moe-engine)

- [At a glance](#at-a-glance)
- [Adding a model](#adding-a-model)
- [Which models it runs](#which-models-it-runs)
- [How it runs on a small card](#how-it-runs-on-a-small-card)
- [Measured](#measured)
- [Qwen3.8-Flash-Next, larger than the RAM](#qwen38-flash-next-larger-than-the-ram)
- [Limits](#limits)
- [A model Mantissa does not run yet](#a-model-mantissa-does-not-run-yet)

## At a glance

| What | How |
|---|---|
| **Add a model** | Models page › Add a model › From Hugging Face or a file, the setup window's Other model, or `--add-model` in a terminal. The file's header is read before anything is downloaded |
| **Checked token by token against llama.cpp** | Qwen3 MoE (`qwen3moe`: Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3-235B-A22B) and DeepSeek 2 (`deepseek2`: GLM-4.7-Flash, DeepSeek-V2-Lite, DeepSeek-V3) |
| **Other MoE architectures** | Run when the engine has all their pieces, after a check at the first load that refuses a model it computes wrong |
| **Small cards** | The experts a conversation uses most stay in VRAM, the CPU computes the others while the GPU works |
| **Drafting** | From the conversation itself, and with the GGUF's own MTP block where it has one (GLM-4.7-Flash, DeepSeek V3, Ling 2) |
| **Bigger than the RAM** | Qwen3.8-Flash-Next, 68 GB, on a laptop with 8 GB of VRAM and 31 GB of RAM: 20–34 tok/s with its MTP drafter |

## Adding a model

On the Models page, **Add a model › From Hugging Face or a file** takes a repository (`ORG/NAME`, `ORG/NAME:QUANT`), a huggingface.co or hf.co link, or a `.gguf` on this PC. The setup window's card has the same field (**Other model**), and a terminal has `--add-model`:

```
./mantissa.sh --setup --add-model unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-Q4_K_XL
./mantissa.sh --setup --add-model D:\models\my-model-Q4_K_M.gguf
```

Before any download Mantissa reads the file's header alone, a few MB, and says whether it runs the model, on which engine, and what is missing when it doesn't. **Download and set up** then fetches the files pinned to the repository's commit, checks them by sha256, writes the model's tokenizer and chat template from the GGUF, and adds a config of its own (`mantissa-<model>-<quant>.json`) to the Models page. The sampling is the one the GGUF names, else temperature 0.7 and top-p 0.95. `ollama pull hf.co/ORG/NAME:QUANT` against Mantissa does the same.

Qwen4-35B-A3B, Gemma 4 26B-A4B and Inkling 2 Mini files, anyone's, go through their own setup instead. A dense model is refused.

## Which models it runs

The MoE engine (`mantissa-gemma4`) builds a model from its GGUF's header: each layer's attention, its router and its experts, from the pieces it knows. Two families were checked against llama.cpp token by token:

- **Qwen3 MoE** (`qwen3moe`): Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3-235B-A22B.
- **DeepSeek 2** (`deepseek2`): GLM-4.7-Flash, DeepSeek-V2-Lite, DeepSeek-V3 and their fine-tunes, with the sigmoid router and the expert groups they use.

Another MoE whose layers are all of kinds the engine composes runs too: Flint 1.1, with its attention sinks and its full layers without rope, is one. The setup warns that Mantissa never ran it, and at the first load the server checks it: the engine scores a fixed text of about 500 tokens in English, Italian and code, and a model that predicts it far worse than a working one, a perplexity above 60 or fewer than 25% of its tokens its best guess, is not served. The verdict is kept beside the config, so the check runs once per model file.

The tokenizers it reads: byte-level BPE with the pre-tokenizers of Qwen, Qwen2, GLM-4/5, DeepSeek-V3, Flint and o200k, and Gemma's SentencePiece.

## How it runs on a small card

A 30B MoE in 4 bits is 16–20 GB of experts, more than an 8 GB card holds. The engine splits the work:

- **The expert cache.** The VRAM left after the dense weights and the KV cache holds as many experts as fit. After each pass the experts the CPU computed most are copied in, a few a pass, only when they have been used more than the ones they push out, so the cache follows the conversation. The positions of the KV cache a conversation hasn't reached yet lend their room to it.
- **The CPU lane.** A token's experts are picked on the GPU; the cached ones run there in one launch, and the others go to the CPU, which computes them from RAM while the GPU runs the rest of the layer, its dense MLP and its shared experts. Its threads sit on the fastest cores, and each expert's rows are unpacked once for all the tokens of a pass.
- **A warm start.** How much each expert was used is saved beside the config, so the next start's cache begins with the experts this PC uses most instead of empty.
- **Prompts in big passes.** A prompt is read in passes of up to 4,096 tokens, on int8 tensor cores, each pass copying a layer's experts to the GPU once and the next layer's while this one runs. In short passes the CPU computes the experts that only a token or two picked.
- **Memory.** The experts stay in RAM, pinned up to half the RAM less 0.5 GB under Windows, where pinned memory comes out of the GPU's shared memory, and the rest pageable.
- **Drafting.** When the conversation's last tokens appeared earlier in it, the tokens that followed are guessed and checked in the same pass as the next one; it costs nothing when nothing repeats. A GGUF that carries its own MTP block drafts with it as well, and one quantized without it can take the block from an MTP-only GGUF beside it. Every guess is checked, so the answer is the model's own.

## Measured

On the 8 GB laptop (RTX 5070 Laptop, Core Ultra 9 285H, 31 GB of RAM), the engine's own attention and the CPU's help with short prompt passes doubled Flint 1.1's prompt reading, 91 tok/s on a 163-token prompt instead of 47, and made Qwen3-30B-A3B's and GLM-4.7-Flash's up to 1.35× faster. These models have no guide of their own yet and the PC tuning doesn't cover them, so their speed on another PC isn't measured by Mantissa.

## Qwen3.8-Flash-Next, larger than the RAM

Qwen3.8-Flash-Next is a 48-layer mixture of 512 experts that runs on the Qwen4 engine. Its GSQ-RCO IQ2_XS is 68 GB, 33 GB of them experts, more than the laptop's RAM: the card keeps about 1.3 GiB of experts, the RAM 17 GiB, and the rest is read from the SSD as the conversation asks for it. With its MTP drafter Mantissa writes about as fast as Strata on the same files on average, reads prompts twice as fast and leaves more RAM free.

On the 8 GB laptop with 31 GB of RAM, 2026-12-11, greedy, thinking off, an 8K context; a 32-token short answer, 256 tokens of chat and of code, a 164-token repeat and a 64-token edit, each asked twice and the second kept, in tok/s:

| Qwen3.8-Flash-Next | Short / chat / code / repeat / edit | Reading a prompt | Least free RAM |
|---|---:|---:|---:|
| **Mantissa**, GSQ-RCO IQ2_XS, MTP drafter | **31.5** / **20.1** / 29.3 / 34.1 / 25.9 | **42–48** | 1.1–2.9 GB |
| Mantissa, GSQ-RCO IQ2_XS, DFlash 2 | 17.9 / 18.9 / 29.2 / 39.4 / 26.9 | | |
| Strata 0.2.29, GSQ-RCO IQ2_XS, DFlash 2 | 16.4 / 19.3 / **32.9** / **47.6** / **30.6** | 19–21 | 45 MB |
| Strata 0.2.29, GSQ-RCO IQ2_XS, MTP drafter | 7.2 / 12.0 / 20.7 / 37.1 / 26.7 | | |
| Mantissa, Unsloth UD-IQ2_XS, MTP drafter | 22.1 / 8.8 / 12.8 / 23.2 / 17.3 | | |
| llama.cpp, Unsloth UD-IQ2_XS | 10.4 on average | 5.5–6.3 | 0.1–1.3 GB |

GSQ-RCO IQ2_XS is ISTA-DASLab's quant as Strata packs it, run by both engines with Strata's expert profile and MTP layer; Unsloth's UD-IQ2_XS is 76 GB with 39.4 GB of experts. Each arm ran once, warm: a second identical Strata run gave 6.8–26.8 tok/s, so these numbers are rough.

Since then, in 2.0.2, a pack whose experts the RAM can't hold reads them in tiers, VRAM, then RAM, then the SSD, instead of loading them all and paging; the expert cache leaves room for the drafter, where DFlash 2 ran out of memory on the third prompt; and DFlash 2 reads the layer Qwen3.8's drafter was trained on. Reading the next layer's experts from the SSD ahead of its routing made decode slower, 16.3 tok/s instead of 25.1, so it is off ([CHANGELOG.md](../../CHANGELOG.md)).

## Limits

- **Text only.** The MoE engine's models read no pictures.
- **No drafter model of their own.** The MoE engine's models draft from the conversation and, where the GGUF has one, with its MTP block; DFlash 2 and DSpark are for the Qwen4 engine's and Inkling's models.
- **Not tuned per PC.** The setup's PC tuning covers Qwen4 and Inkling 2 Mini; these models start from the engine's defaults.
- **Dense models are refused**, and so is a model with a piece the engine doesn't have or a tokenizer it can't read, saying what is missing.

## A model Mantissa does not run yet

`python tools/gguf_inspect.py MODEL.gguf`, or `hf:ORG/REPO/PATH.gguf` for a file on Hugging Face, reads a GGUF's header only, a few MB and never the weights, and says how much of the model Mantissa already knows: the engine that runs it today if any, each layer's pieces and where each one is written, whether the file carries an MTP drafter, and the bytes of its experts, dense weights and KV cache with an estimate of the experts a 6 to 24 GB card keeps in VRAM. `--json` gives the same as JSON.

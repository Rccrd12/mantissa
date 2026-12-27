# The models

Two model families run here, each on an engine built for it. This page has each one's files, what they need and
what is special about it. Back to the [README](../README.md). The full guide of each model, with its benchmarks:
[Qwen4-35B-A3B](models/qwen4-35b-a3b.md), [Inkling 2 Mini](models/inkling-2-mini.md).

- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Inkling 2 Mini](#inkling-2-mini)
- [Inkling-2-Small (by hand, for now)](#inkling-2-small-by-hand-for-now)
- [A model Mantissa does not run yet](#a-model-mantissa-does-not-run-yet)

## Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; 35B parameters, 3B active, Apache 2.0) runs on
the `mantissa` engine, from [unsloth's GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) as they are: the setup
downloads one, checks each file's sha256 and indexes it in place (`tools/iq_pack.py`), so nothing is converted or copied.

Any of unsloth's eight Q3 and Q4 quants runs, ISTA-DASLab's GSQ-RCO IQ3_XXS and AgentionAI's Gyro ones. Each is two files: the weights with
the MTP block, which differ, and the per-layer n-gram table (11.5 GB, IQ4_NL), which is the same file in all of them, so
a second quant downloads only its first file. The setup asks which one. On a GPU under 10 GB it recommends GSQ-RCO
IQ3_XXS whatever the RAM: it decodes as fast as UD-IQ4_XS writing code and about 7% faster on structured output, reads
prompts 9-15% faster and leaves 4 GB more RAM free (below). UD-IQ4_XS answers a little better, but on 32 GB of RAM its
16 GiB of experts left the 8 GB laptop 0.5 GB free with the app open, Windows paged about 10 GB of the engine out and
the decode fell to about 50 tok/s. On a larger GPU it recommends the largest whose experts
leave about 13 GiB of the RAM free, less the experts the GPU caches beyond an 8 GB one's (its VRAM less ~3.3 GiB for
the engine and the desktop's reserve), never less than UD-IQ4_XS from 32 GB of RAM, and the smallest when none fits
(16 GB + 32 GB: UD-Q4_K_XL; never UD-Q5_K_M, offered for PCs with the RAM for it); `--qwen-quant` (or `--model`)
names one without asking. Any other quant on Hugging Face: `python tools/hf_quant.py manifest REPO QUANT` writes its
manifest (the commit, each file's bytes and sha256) and reads its header first, about a MB, to say whether an engine
runs it (its architecture, the experts' types the GPU kernels take) before anything is downloaded.

| `--qwen-quant` | Files | Download | Experts in RAM |
| --- | --- | ---: | ---: |
| `qwen4-35b-gsq-iq3_xxs` | **ISTA-DASLab GSQ-RCO IQ3_XXS** (the choice under 10 GB of VRAM): IQ1_M ... IQ3_S experts and down, per layer | 27.1 GB | 11.3 GiB |
| `qwen4-35b-gyro-m-fast` | AgentionAI Gyro-M-fast (measured below; offered, not recommended yet): TQ2_T experts, 2.1 bits a weight | 22.9 GB | 8.0 GiB |
| `qwen4-35b-gyro-l-fast` | AgentionAI Gyro-L-fast (measured below; offered, not recommended yet): TQP6 experts, TQP7 down, 3.1-3.6 bits a weight | 27.6 GB | 12.3 GiB |
| `qwen4-35b-iq3_xxs` | UD-IQ3_XXS: IQ3_XXS / IQ3_S / IQ4_XS experts, IQ3_S / Q4_K / IQ4_XS down | 28.7 GB | 13.2 GiB |
| `qwen4-35b-iq3_s` | UD-IQ3_S: IQ3_XXS / IQ3_S / IQ4_XS experts, IQ3_S / IQ4_XS / Q4_K down | 29.8 GB | 14.5 GiB |
| `qwen4-35b-q3_k_xl` | UD-Q3_K_XL: IQ3_S / IQ4_XS experts, Q4_K down | 30.9 GB | 15.0 GiB |
| `qwen4-35b-iq4_xs` | UD-IQ4_XS: IQ4_XS experts, Q4_K down | 32.0 GB | 16.2 GiB |
| `qwen4-35b-iq4_nl` | UD-IQ4_NL: IQ4_XS / Q4_K experts, Q4_K / Q5_K down | 33.1 GB | 17.0 GiB |
| `qwen4-35b` | **UD-Q4_K_S** (measured below): IQ4_XS / Q4_K experts, Q5_K down | 34.2 GB | 18.0 GiB |
| `qwen4-35b-q4_k_m` | UD-Q4_K_M: IQ4_XS / Q4_K / Q5_K experts, Q5_K / Q6_K down | 35.2 GB | 18.8 GiB |
| `qwen4-35b-q4_k_xl` | UD-Q4_K_XL: Q4_K / Q5_K experts, Q5_K / Q6_K down | 36.2 GB | 19.9 GiB |
| `qwen4-35b-q5_k_m` | UD-Q5_K_M (offered, never recommended; on the RTX 5060 8 GB runner with 63 GB of RAM and DFlash 2: decode 21.0 tok/s, prefill 301 / 576 tok/s at 2K / 8K): Q5_K experts, the n-gram table the Q4 quants share | 38.5 GB | ~22 GiB |

**AgentionAI's Gyro** (`qwen4-35b-gyro-m-fast`, `qwen4-35b-gyro-l-fast`). [Their
GGUFs](https://huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF) keep the experts trellis-coded: each group of four
weights (Gyro-M) or two (Gyro-L) is looked up in a fixed codebook by 15 bits of the block. The experts' rows are stored
rotated by a Hadamard transform, so the engine rotates each expert's input the same way. The files run as they are
downloaded, with unsloth's n-gram table as their second file. The repo's other two files keep the dense weights in Q8_0,
0.8 GB more; AgentionAI measures the "fast" ones listed here 18-23% faster to decode, and a little further
from the full model. Pictures: the setup writes a small copy of the file's header for the image encoder, whose
llama.cpp doesn't know the trellis types (`tools/vision_vocab.py`).

Perplexity on an RTX 5070 Laptop 8 GB, 2,048 positions of each text's 8,192 tokens, lower is better:

| Text | Gyro-L-fast | Gyro-M-fast | GSQ-RCO IQ3_XXS |
| --- | ---: | ---: | ---: |
| Code | 6.22 | 6.58 | 7.02 |
| English (wikitext-2) | 6.80 | 7.21 | 7.00 |
| Italian (Wikipedia) | 8.43 | 8.94 | 8.70 |

Both are clearly better than GSQ-RCO on code. In English and Italian the differences from it are within about two
standard errors.

Speed on the same laptop, tokens/s, two starts each:

| | Gyro-L-fast | Gyro-M-fast | GSQ-RCO IQ3_XXS |
| --- | ---: | ---: | ---: |
| Code | 93 / 100 | 144 / 147 | 100 / 103 |
| Italian text | 55 / 55 | 58 / 65 | 57 / 70 |
| Reading a 4,200-token prompt | 1,424 / 1,493 | 1,962 / 1,960 | 1,842 / 1,840 |
| RAM left free | 5-6 GB | about 10 GB | 6-7 GB |

GSQ-RCO wrote code at 110-115 tokens/s in runs an hour earlier; the difference isn't explained yet.

**ISTA-DASLab's GSQ-RCO IQ3_XXS** (`qwen4-35b-gsq-iq3_xxs`). [Their GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) uses the
same tensor types as unsloth's i-quants, chosen tensor by tensor: IQ1_M to IQ3_S experts, 11.3 GiB in RAM (UD-IQ4_XS:
16.2), a BF16 token embedding, BF16 `attn_k` / `attn_v` (uploaded as the Q8_0 blocks llama.cpp makes from them). Its
first file is 15.5 GB; the second is unsloth's n-gram table, linked from a quant already here or downloaded from unsloth.
ISTA-DASLab measure 99.6% of the full model on AIME25, GPQA-Diamond and LiveCodeBench v6. On the 8 GB laptop, against
UD-IQ4_XS with the same engine and settings (DFlash 2, 64K, the setup's 700 MiB reserve; 3 alternated cycles, medians).
This comparison ran with an earlier engine; today's speeds, with DFlash 2, are in [the full guide](models/qwen4-35b-a3b.md#benchmarks):

| | GSQ-RCO IQ3_XXS | UD-IQ4_XS |
| --- | ---: | ---: |
| Decode, 65 / 2.2K / 5.5K-token prompt (tok/s) | 58.7 / 67.7 / 69.9 | 56.3 / 68.4 / 68.1 |
| Decode, writing code (tok/s) | 87.6 | 84.4 |
| Prompt reading, 2.2K / 5.5K (tok/s) | 1,126 / 1,462 | 979 / 1,342 |
| Experts in the VRAM cache / found there | 3,053 / 79-88% | 1,780 / 66-80% |
| RAM free with the server loaded | 7.7-8.3 GB | 3.8 GB |
| Top-1 / top-5 = llama.cpp b13002's, teacher-forced | 96.1% / 100% | 94.5% / 99.6% |

Decode is the same within the laptop's run-to-run spread; prompts are read 9-15% faster and 4 GB more RAM stays free.
Its token embedding takes 970 MiB of mapped host memory (UD-IQ4_XS's Q5_K one: 333 MiB).

All run on NVIDIA from Volta (V100) on, Linux and Windows, made for one 8 GB GPU; with it, the RAM they need is about
the experts plus 13 GiB. 6 GB GPUs work too (measured on 8 GB acting as 6, UD-Q4_K_S: decode 41-48 tok/s against
54-59, prompts ~800 tok/s against ~1,150-1,600). On 4 GB none starts, whatever the quant: the engine's own weights
take the VRAM; the setup stops there and points to Inkling 2 Mini, which runs on 4 GB. The tensor types of every file, layer by layer, are in
[bench/qwen4-quants.md](../bench/qwen4-quants.md).

- **Experts:** 40 layers of 256, 8 a token. They sit in RAM (18 GiB in UD-Q4_K_S); the ones a conversation uses most stay in VRAM,
  and the rest are computed on the CPU or copied over PCIe, as the engine measures at start.
- **Drafting:** the MTP drafter by default, which the setup builds (from the layer
  Qwen updated on 2026-12-07, or from the GGUF's own MTP block: `tools/mtp_from_gguf.py`, its experts requantized to 2
  bits). RadixArk's DFlash 2 (0.8 GB, asked before the download) can draft in its place, or take turns with it (Auto).
  Every draft is checked by the model, so the answer is the same with or without it.
- **Context:** 16K to 256K; by default 32K up to 6 GB of VRAM, 64K for 8-12 GB, 128K from 16 GB. The KV cache is INT8 while it fits in VRAM (about 20K tokens on 8 GB), then 4-bit and
  all in VRAM up to 128K on 8 GB (NVFP4 on the RTX 50 series, q4_0 on the others), then INT8 streamed from pinned RAM.
- **Pictures:** the model's vision tower (`mmproj-F16.gguf`, 0.9 GB), read by `mantissa-vision` on the GPU only while a
  picture is encoded.
- **Thinking levels:** none, low, high and xhigh.
- **Measured** on an RTX 5070 Laptop 8 GB with a Core Ultra 9 285H and 32 GB of RAM, Mantissa 2.1.0 on 2026-12-20,
  every start warm: with GSQ-RCO IQ3_XXS and DFlash 2, 115 tok/s writing code and 72-94 on chat, prompts of 2.5K to
  21K tokens read at 2,155-2,996 tok/s. Before 2.0.1, with a single drafter: UD-IQ4_XS and DFlash 2, 78-87 tok/s
  writing code and 57-67 on mixed prompts; UD-Q4_K_S and the MTP drafter, 54-62 tok/s. Against other engines in
  [the Qwen4 guide](models/qwen4-35b-a3b.md#against-llamacpp). The other quants are not measured on 8 GB yet.

Set it up with `./mantissa.sh --setup` (`START-MANTISSA.bat --setup` on Windows). Its settings: [SETTINGS.md](SETTINGS.md#qwen4-35b-a3b).

### Files of anyone else's

A fine-tune of Qwen4-35B-A3B (an abliterated one such as synthetic0x's Heretic, a model tuned for a language) or a
quant someone made of it runs on the same engine when its file is laid out as Qwen's. The setup takes it from any
Hugging Face repository or from this PC:

```
./mantissa.sh --setup --qwen-repo synthetic0x/Qwen4-35B-A3B-Heretic-GGUF --qwen-quant IQ4_XS
./mantissa.sh --setup --qwen-gguf /path/to/Qwen4-35B-A3B-MyMix-Q4_K_M.gguf
```

(In the terminal's menu it is the last entry, "A file of anyone else's".) Before anything is downloaded the setup reads
the file's header (`tools/hf_quant.py`, a few MB) and stops, saying why, when the engine would not run it: another
architecture than `qwen4exp`, experts of a type without a GPU kernel, the geometry the engine is built for changed, an
n-gram table (`per_layer_token_embd`) in a type its reader does not decode (it reads IQ4_NL, Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, F16, BF16 and F32), or an output head or token embedding the engine cannot read. The table may be in the model's own file
or in a shard of its own. The picture encoder is unsloth's `mmproj-F16.gguf`. A file whose name is not a quant's
(orcarouter's `...-abliterated-Mix-33G.gguf`) is listed by what its name says past the repository's (`Mix-33G`). A
gated repository (one that asks you to accept its terms) is read with your Hugging Face token: accept the terms on
its page, then set `HF_TOKEN` or run `hf auth login`.

synthetic0x's Heretic, read on 2026-12-09: IQ1_M to Q3_K_L keep the n-gram table in Q4_0, which the engine reads
since this version; IQ4_XS and up (SMX3_XL, SMX4_L too) in Q5_0 or Q8_0; BF16 is refused (its output head is BF16).

**These files are not measured by Mantissa.** They may run slower or answer worse than the quants listed above, and
the drafters (Qwen's MTP layer, DFlash 2) are trained on Qwen's own weights: on a fine-tune they may guess fewer tokens,
so the speed they add may be smaller. The setup says so, and the Models page names who made the file
(`synthetic0x Heretic IQ4_XS`).

On Heretic IQ4_XS they guess as many as on unsloth's UD-IQ4_XS (RTX 5060 8 GB, 2026-12-09, greedy, 256 tokens a
prompt; tokens a round, the drafter's tokens plus the model's own):

| Prompt | no drafter | MTP: Heretic / unsloth | DFlash 2: Heretic / unsloth | Heretic's own MTP layer |
| --- | --- | --- | --- | --- |
| code | 1.88 | 2.47 / 2.69 | 3.94 / 3.77 | 2.32 |
| math | 1.89 | 2.66 / 2.64 | 4.44 / 4.59 | 2.39 |
| chat | 1.57 | 1.80 / 1.83 | 1.90 / 1.77 | 1.66 |
| async code | 1.86 | 2.53 / 2.49 | 3.58 / 3.67 | 2.34 |

The MTP layer synthetic0x publishes beside its quants (`mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf`) guesses fewer than Qwen's
updated layer, which the setup uses for every quant.

## Inkling 2 Mini

**[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (thinkingmachines; a 26B looped MoE,
Apache 2.0) runs on the `mantissa-ik2` engine, from [unsloth's GGUFs](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
as they are. [AgentionAI's Gyro-S and Gyro-M](https://huggingface.co/agentionai/Inkling-2-Mini-Gyro-GGUF) (`inkling-2-mini-gyro-s`, 7.7 GB, and
`inkling-2-mini-gyro-m`, 8.4 GB) run too. Both the original `inkling2` layout and the `inkling2_loop` layout load, and give the same tokens.

| Files | Size | Runs on |
| --- | --- | --- |
| unsloth's UD-Q4_K_XL | 17.6 GB | NVIDIA from Ampere (`sm_80`) on, Linux and Windows; 24 GB of VRAM for every expert, or 4 GB and up with the experts in RAM |

The engine picks its settings at load (`IK2_AUTO`), so a model file and a context size are all it needs. The full guide, with the speeds measured from 4 to 24 GB: [models/inkling-2-mini.md](models/inkling-2-mini.md); on a 24 GB card:
[INKLING2-MINI.md](INKLING2-MINI.md).

- **Thinking levels:** none, low, medium, high and xhigh.

### Anyone else's Inkling 2 Mini and Gemma 4 files

As for Qwen4-35B-A3B ([above](#files-of-anyone-elses)), the setup takes a fine-tune of Inkling 2 Mini or of Gemma 4
26B-A4B, or a quant someone made of it, from any Hugging Face repository or from this PC:

```
./mantissa.sh --setup --inkling-repo ORG/NAME --inkling-quant Q4_K_M
./mantissa.sh --setup --inkling-gguf /path/to/my-inkling.gguf
./mantissa.sh --setup --gemma4-repo ORG/NAME --gemma4-quant Q4_K_M
./mantissa.sh --setup --gemma4-gguf /path/to/my-gemma.gguf
```

(In the terminal's menu: "A file of anyone else's", the last entry of "Which file?".) The setup reads the header first
and stops, saying why, when the engine would not run the file: another architecture (`inkling2` or `inkling2_loop` for
`mantissa-ik2`, `gemma4` for `mantissa-gemma4`), experts or other weights of a type it has no kernel for, Gemma 4's
per-layer embeddings (E2B, E4B), an Inkling file split in parts (`mantissa-ik2` reads one file). A downloaded file goes
in a folder of its own in the model's (`<models>/gemma-4-26B-A4B-it/<org>--<repo>/`), with its own tokenizer written
from it; a file on this PC is used where it is. Gemma 4's vision tower and MTP drafter stay unsloth's. The config keeps
where the file came from, and a setup again checks it again. Gated repositories, files of any name: as for Qwen.

**These files are not measured by Mantissa** either: they may run slower or answer worse than unsloth's, and on Gemma
4 the MTP drafter, trained on Gemma's own weights, may guess fewer of a fine-tune's tokens.

## Inkling-2-Small (by hand, for now)

**[Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** (thinkingmachines; 594 B, ~17 B active,
Apache 2.0) runs on the same `mantissa-ik2` engine, from unsloth's GGUFs as they are - not from the setup yet: a
tokenizer folder and a run config by hand, then `serve/server.py` ([INKLING2.md](INKLING2.md) section 6).

| Files | Size | Runs on |
| --- | --- | --- |
| [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) (NVFP4 experts, layers 0-39) | 330 GiB; the experts ~323 GiB of pinned RAM | NVIDIA, Ampere on (CUDA), Linux; one or two GPUs. Run on H200 (35 tok/s) and RTX PRO 6000 (22; two: 42) |
| unsloth's UD-Q3_K_XL (IQ3_XXS / IQ4_XS experts) | 266 GiB; ~260 GiB of pinned RAM | the same; H200: 44.6 tok/s |

Text only, one request at a time. Its engine settings: [SETTINGS.md](SETTINGS.md#inkling-2-small).

## Another model

Mantissa is not only Qwen4, Gemma 4 and Inkling: the MoE engine (`mantissa-gemma4`) composes a mixture-of-experts
model's layers from its GGUF's header, and [llama.cpp](https://github.com/ggml-org/llama.cpp), the second engine, runs
the models Mantissa's own do not, dense ones too. Either way a model is added by its Hugging Face repository or a file
on this PC - on the Models page (Add a model › From Hugging Face or a file), on the setup window's card (Other model), or
in a terminal:

```
./mantissa.sh --setup --add-model unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-Q4_K_XL
./mantissa.sh --setup --add-model D:\models\my-model-Q4_K_M.gguf
```

The address may be `ORG/NAME:QUANT`, `ORG/NAME` (its GGUF files are listed to pick one), a huggingface.co or hf.co
link, or a `.gguf` path. Before anything is downloaded `tools/model_add.py` reads the header alone (a few MB) and says
which engine runs it:

| The file | What the setup does |
| --- | --- |
| Qwen4-35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini (anyone's) | their own setup, as `--qwen-repo`, `--gemma4-repo`, `--inkling-repo` would |
| `qwen3moe` (Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3-235B-A22B...), `deepseek2` (DeepSeek-V2-Lite, DeepSeek-V3 and their fine-tunes), `nemotron_h_moe` (NVIDIA Nemotron 3 Nano 30B-A3B, Nemotron-Labs-Cascade-3-30B-A3B) | the MoE engine, with a config of its own (`mantissa-<model>-<quant>.json`) |
| a dense model, another MoE architecture, a tokenizer Mantissa can't read | [llama.cpp](#models-on-llamacpp), when it has the architecture |
| Flint 1.1, or another MoE architecture llama.cpp does not have, whose blocks the MoE engine has | the MoE engine with `--arch-untested`: checked at its first load, and the setup says so |
| an architecture neither has, no tokenizer, no chat template | refused, saying what is missing |

The files are downloaded pinned to the repository's commit and checked by sha256 (a file on this PC is used where it
is); the tokenizer and the chat template are written from the GGUF (byte-level BPE with the pre-tokenizers of Qwen,
Qwen2, GLM-4/5, DeepSeek-V3, Flint, Tekken, o200k and Gemma's SentencePiece); the sampling is the one the GGUF names, else
temperature 0.7, top-p 0.95. On the MoE engine such a model runs text only and without a drafter. Mantissa has not measured it: the
setup, the card and the Models page say so. Its engine settings are the MoE engine's
([SETTINGS.md](SETTINGS.md)); the PC tuning does not cover it yet.

### Models on llama.cpp

The first model that needs it downloads llama.cpp once, its official release for CUDA from GitHub (about 0.7 GB on
Windows), into `build-llama/`: the latest stable version, each file checked by sha256. When GitHub can't be asked which one
that is, or it doesn't start on this PC, it is the version this Mantissa was tried with, v1.2.0. It needs an NVIDIA
GPU from the RTX 20 series on; on Windows and on Linux, x64 and ARM. The Models page says which engine each model runs
on, and **Settings › Engines** which version of llama.cpp is here: a newer stable one is looked for every six hours and
installed with a click on **Update**; when the loaded model does not start with it, the version before comes back.

The chats, the API, the tools, the Monitor and the model switch are the same. What is different:

- pictures work when the model's repository has its image encoder, an `mmproj` file: the setup downloads it with the
  model (`--no-vision`: not) and the Models page has its **Images** switch; no videos;
- **Drafting** is only for Qwen4 and Gemma 4, with their own MTP, and off until you turn it on;
- the loop guard works on the thinking, the answer and the same tool call made again and again; the text inside a tool
  call is not watched;
- the chat template, the tokenizer and the tool calls are llama.cpp's, read from the GGUF;
- the language correction and `--bench` do not cover it; it is tuned for this PC by itself the first time it is loaded or
  idle ([SETTINGS.md](SETTINGS.md#a-model-on-llamacpp));
- as many layers as fit go to the GPU and the CPU runs the rest. With images on, Mantissa asks llama.cpp to leave less
  VRAM unused (`--fit-target 256`); if another program needs that memory, a larger value in `"args"` gives it back;
- the setup starts it at a 16K context: a dense model that leaves the VRAM slows down much more than a MoE one;
- its Engine settings are llama.cpp's own ([SETTINGS.md](SETTINGS.md#a-model-on-llamacpp)), any other option of
  `llama-server` in **More llama.cpp options**. They are the `"args"` in its config, after `--model` and `--max-context`.

Mantissa has not measured these models one by one: their speed is llama.cpp's. One was tried on an RTX 5070 Laptop (8 GB):
Qwen3.5-9B Q4_K_M, images on and 16K of context, all on the GPU with 256 MiB, wrote at about 58 tok/s (46 after a prompt of
12,000 tokens) and read that prompt at about 2,100.

### llama.cpp in place of Mantissa's engine

A model with an engine of Mantissa's can run on llama.cpp instead: open it on the Models page, choose llama.cpp under
**Engine** and press **Reload on llama.cpp**. The model menu over a chat has the same choice. The first time, the button
downloads llama.cpp. The files are the same, and nothing of the model is downloaded or converted again.

- Mantissa Engine stays the default. llama.cpp is usually slower unless the whole model fits in VRAM; the measurements are
  on [each model's page](models/qwen4-35b-a3b.md#against-llamacpp).
- Each engine keeps its own settings, its tuning included, so switching back finds Mantissa's as they were. The first
  switch starts llama.cpp with the model's GPUs, its images and its context, 64K at most.
- llama.cpp can't read Gyro files, and v1.2.0 doesn't have Mistral 5 Nano's architecture (a newer version may): there the
  choice says why.
- If llama.cpp's folder is gone, the model starts on Mantissa's engine.

A model Mantissa has no engine for stays on llama.cpp.

## A model Mantissa does not run yet

`python tools/gguf_inspect.py MODEL.gguf` (or `hf:ORG/REPO/PATH.gguf` for a file on Hugging Face) reads a GGUF's
header only, a few MB and never the weights, and says how much of the model Mantissa already knows: the engine that
runs it today if any, each layer's blocks and where each one is written (the Qwen4 engine, the Inkling engine, an
engine removed on 2026-12-04 and still in git history at `dc2c5177^`, or nowhere yet), whether the file carries an MTP
drafter, and the bytes of its experts, dense weights and KV cache with an estimate of the experts a 6 to 24 GB card
keeps in VRAM. For a qwen4exp file it also says what the engine refuses at load and which fused kernels have an
instance for its sizes. `--json` gives the same as JSON.

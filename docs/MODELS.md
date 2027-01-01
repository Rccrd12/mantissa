# The models

This page has the files of Qwen4 and Inkling, what they need and what is special about each. Back to the [README](../README.md). The full guide of each model, with its benchmarks:
[Qwen4-35B-A3B](models/qwen4-35b-a3b.md), [Mistral 5 Nano](models/mistral-5-nano.md),
[Inkling 2 Mini](models/inkling-2-mini.md), [the others](models/other-models.md).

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
IQ3_XXS whatever the RAM: it leaves about 4 GB more RAM free than UD-IQ4_XS (below). UD-IQ4_XS answers a little better,
but on 32 GB of RAM its 16 GiB of experts leave too little for Windows and the app, and the answers slow down.
Gyro-M-fast writes faster, but on prose it is further from the full model (below). On a larger GPU it recommends the largest whose experts
leave about 13 GiB of the RAM free, less the experts the GPU caches beyond an 8 GB one's (its VRAM less ~3.3 GiB for
the engine and the desktop's reserve), never less than UD-IQ4_XS from 32 GB of RAM, and the smallest when none fits
(16 GB + 32 GB: UD-Q4_K_XL; never UD-Q5_K_M, offered for PCs with the RAM for it); `--qwen-quant` (or `--model`)
names one without asking. The Models page marks the same quant as Recommended, and lists the others by level
([Which quants the Models page lists](#which-quants-the-models-page-lists)). Any other quant on Hugging Face: `python tools/hf_quant.py manifest REPO QUANT` writes its
manifest (the commit, each file's bytes and sha256) and reads its header first, about a MB, to say whether an engine
runs it (its architecture, the experts' types the GPU kernels take) before anything is downloaded.

| `--qwen-quant` | Files | Download | Experts in RAM |
| --- | --- | ---: | ---: |
| `qwen4-35b-gsq-iq3_xxs` | **ISTA-DASLab GSQ-RCO IQ3_XXS** (the choice under 10 GB of VRAM): IQ1_M ... IQ3_S experts and down, per layer | 27.1 GB | 11.3 GiB |
| `qwen4-35b-gyro-m-fast` | AgentionAI Gyro-M-fast (offered, for speed on code): TQ2_T experts, 2.1 bits a weight | 22.9 GB | 8.0 GiB |
| `qwen4-35b-gyro-l-fast` | AgentionAI Gyro-L-fast (offered, its speed not measured yet): TQP6 experts, TQP7 down, 3.1-3.6 bits a weight | 27.6 GB | 12.3 GiB |
| `qwen4-35b-gyro-m`, `-gyro-l` | AgentionAI Gyro-M and Gyro-L: the same experts, dense weights in Q8_0 (offered, not run yet) | 23.7, 28.4 GB | 8.0, 12.3 GiB |
| `qwen4-35b-gsq-iq2_s`, `-gsq-q3_k_xxs`, `-gsq-q2_k_xl`, `-gsq-q3_k`, `-gsq-iq3_s`, `-gsq-q3_k_xl` | ISTA-DASLab's other GSQ-RCO files (offered, not run yet) | 24.9 to 30.3 GB | 9.4 to 13.8 GiB |
| `qwen4-35b-gsq-q4_k_s` | ISTA-DASLab GSQ-RCO Q4_K_S (offered, never recommended): IQ4_XS and Q4_K experts, a few layers in Q2_K and Q3_K, [measured below](#gsq-rco-q4_k_s-on-8-gb) | 32.4 GB | 15.8 GiB |
| `qwen4-35b-q2_k_xl` | UD-Q2_K_XL (offered, never recommended): IQ3_XXS / IQ3_S / IQ4_XS experts, [measured below](#ud-q2_k_xl-or-gsq-rco-iq3_xxs-on-8-gb) | 27.7 GB | 12.4 GiB |
| `qwen4-35b-iq3_xxs` | UD-IQ3_XXS: IQ3_XXS / IQ3_S / IQ4_XS experts, IQ3_S / Q4_K / IQ4_XS down | 28.7 GB | 13.2 GiB |
| `qwen4-35b-iq3_s` | UD-IQ3_S: IQ3_XXS / IQ3_S / IQ4_XS experts, IQ3_S / IQ4_XS / Q4_K down | 29.8 GB | 14.5 GiB |
| `qwen4-35b-q3_k_xl` | UD-Q3_K_XL: IQ3_S / IQ4_XS experts, Q4_K down | 30.9 GB | 15.0 GiB |
| `qwen4-35b-iq4_xs` | UD-IQ4_XS: IQ4_XS experts, Q4_K down | 32.0 GB | 16.2 GiB |
| `qwen4-35b-iq4_nl` | UD-IQ4_NL: IQ4_XS / Q4_K experts, Q4_K / Q5_K down | 33.1 GB | 17.0 GiB |
| `qwen4-35b` | **UD-Q4_K_S**: IQ4_XS / Q4_K experts, Q5_K down | 34.2 GB | 18.0 GiB |
| `qwen4-35b-q4_k_m` | UD-Q4_K_M: IQ4_XS / Q4_K / Q5_K experts, Q5_K / Q6_K down | 35.2 GB | 18.8 GiB |
| `qwen4-35b-q4_k_xl` | UD-Q4_K_XL: Q4_K / Q5_K experts, Q5_K / Q6_K down | 36.2 GB | 19.9 GiB |
| `qwen4-35b-q5_k_m` | UD-Q5_K_M (offered, never recommended): Q5_K experts, the n-gram table the Q4 quants share | 38.5 GB | ~22 GiB |

**AgentionAI's Gyro** (`qwen4-35b-gyro-m-fast`, `qwen4-35b-gyro-l-fast`). [Their
GGUFs](https://huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF) keep the experts trellis-coded: each group of four
weights (Gyro-M) or two (Gyro-L) is looked up in a fixed codebook by 15 bits of the block. The experts' rows are stored
rotated by a Hadamard transform, so the engine rotates each expert's input the same way. The files run as they are
downloaded, with unsloth's n-gram table as their second file. The repo's other two files, `qwen4-35b-gyro-m` and
`qwen4-35b-gyro-l`, keep the dense weights in Q8_0, 0.8 GB more; AgentionAI measures the "fast" ones faster to decode, and
a little further from the full model. Pictures: the setup writes a small copy of the file's header for the image encoder, whose
llama.cpp doesn't know the trellis types (`tools/vision_vocab.py`).

Perplexity on an RTX 5070 Laptop 8 GB, 2,048 positions of each text's 8,192 tokens, lower is better:

| Text | Gyro-L-fast | Gyro-M-fast | GSQ-RCO IQ3_XXS |
| --- | ---: | ---: | ---: |
| Code | 6.22 | 6.58 | 7.02 |
| English (wikitext-2) | 6.80 | 7.21 | 7.00 |
| Italian (Wikipedia) | 8.43 | 8.94 | 8.70 |

Both are clearly better than GSQ-RCO on code. In English and Italian the differences from it are within about two
standard errors.

By KL divergence from UD-Q4_K_XL, which looks at every possible word and not only the text's own, Gyro-M-fast is further than
IQ3_XXS: 0.243 nats against 0.151, close on code (0.142 and 0.129) and further on prose ([kld.md](../bench/kld.md)).

Gyro-M-fast writes code at 179 tok/s and IQ3_XXS at 152 ([the guide](models/qwen4-35b-a3b.md#against-llamacpp)).
Gyro-L-fast's speed isn't measured with the current engine yet.

**ISTA-DASLab's GSQ-RCO IQ3_XXS** (`qwen4-35b-gsq-iq3_xxs`). [Their GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) uses the
same tensor types as unsloth's i-quants, chosen tensor by tensor: IQ1_M to IQ3_S experts, 11.3 GiB in RAM (UD-IQ4_XS:
16.2), a BF16 token embedding, BF16 `attn_k` / `attn_v` (uploaded as the Q8_0 blocks llama.cpp makes from them). Its
first file is 15.5 GB; the second is unsloth's n-gram table, linked from a quant already here or downloaded from unsloth.
ISTA-DASLab measure 99.6% of the full model on AIME25, GPQA-Diamond and LiveCodeBench v6. Its speed is in
[the full guide](models/qwen4-35b-a3b.md#benchmarks). Against UD-IQ4_XS on the 8 GB laptop:

| | GSQ-RCO IQ3_XXS | UD-IQ4_XS |
| --- | ---: | ---: |
| RAM free with the server loaded | 7.7-8.3 GB | 3.8 GB |
| Top-1 / top-5 = llama.cpp b13002's, teacher-forced | 96.1% / 100% | 94.5% / 99.6% |

Its token embedding takes 970 MiB of mapped host memory (UD-IQ4_XS's Q5_K one: 333 MiB).

#### UD-Q2_K_XL or GSQ-RCO IQ3_XXS on 8 GB

GSQ-RCO IQ3_XXS stays the setup's choice. unsloth's UD-Q2_K_XL, in Dynamic v3.5, is on the Models page for who prefers
precision to speed on code. Both measured on an RTX 5070 Laptop 8 GB with 32 GB of RAM, 2026-12-29 and 31, with the app's
settings and the MTP drafter. Despite its name UD-Q2_K_XL's experts are in 3 and 4 bits.

| | GSQ-RCO IQ3_XXS | UD-Q2_K_XL |
| --- | ---: | ---: |
| KL divergence from UD-Q4_K_XL, English | 0.132 ± 0.007 | **0.105** ± 0.006 |
| the same, Italian | 0.239 ± 0.011 | **0.191** ± 0.009 |
| the same, code | 0.130 ± 0.006 | **0.074** ± 0.003 |
| 16 problems with one exact answer, asked twice: right | 28 of 32 | 31 of 32 |
| 12 everyday questions in Italian, tok/s (median) | 92 | 93 |
| Code, tok/s (one text, median of 3) | **132** | 121 |
| A chat question in Italian, tok/s (one text, median of 3) | **89** | 83 |
| RAM free with the model loaded | 3.6 GiB | 3.3 GiB |

UD-Q2_K_XL is closer to the larger quant on all three texts, most of all on code. The reference is unsloth's too, which may
favour it a little. Over the 12 questions the two write at the same speed, within the error (-1.6%, from -6.0 to +3.0). On
code it is about 8% slower. Its reasoning was about 10% longer, within the error too (from -6 to +31%). It isn't measured with
16 GB of RAM or on a 6 GB card. With 2.2.2, in one session, it writes code at 134 tok/s against 150
([all six](../README.md#other-files-of-qwen4-and-mistral-5-nano)).

#### GSQ-RCO Q4_K_S on 8 GB

ISTA-DASLab's 4-bit file runs on the same laptop, slower and with little RAM to spare: 2.2.1 at a 128K context, 2026-12-31.
Its answers weren't compared.

| | GSQ-RCO IQ3_XXS | GSQ-RCO Q4_K_S |
| --- | ---: | ---: |
| 12 everyday questions in Italian, tok/s (median) | **100** | 91 |
| Code, tok/s (one text, median of 3) | **154** | 121 |
| Experts in the GPU's cache | 3,109 | 1,873 |
| Least RAM free, idle PC | 6.0 GiB | 2.5 GiB |
| Least RAM free, 3 GiB more held by other programs | 2.5 GiB | 0.15 GiB |

The engine read no experts from the SSD, even with the RAM full. How the other programs run then wasn't measured. With
2.2.2, in one session, it writes code at 125 tok/s against 150
([all six](../README.md#other-files-of-qwen4-and-mistral-5-nano)).

All run on NVIDIA from Volta (V100) on, Linux and Windows, made for one 8 GB GPU; with it, the RAM they need is about
the experts plus 13 GiB. 6 GB GPUs work too, more slowly. On 4 GB none starts, whatever the quant: the engine's own weights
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
- **Speed:** [the Qwen4 guide](models/qwen4-35b-a3b.md#benchmarks) has it for GSQ-RCO IQ3_XXS on an 8 GB laptop, and
  [UD-Q2_K_XL is compared with it](#ud-q2_k_xl-or-gsq-rco-iq3_xxs-on-8-gb) above. The others aren't measured with the current engine yet.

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

The engine picks its settings at load (`IK2_AUTO`), so a model file and a context size are all it needs. The full guide: [models/inkling-2-mini.md](models/inkling-2-mini.md); on a 24 GB card:
[INKLING2-MINI.md](INKLING2-MINI.md).

- **Pictures:** the model's vision tower (`mmproj-F16.gguf`, 0.64 GB), read by `mantissa-vision` on the GPU only while a
  picture is encoded.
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
| [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) (NVFP4 experts, layers 0-39) | 330 GiB; the experts ~323 GiB of pinned RAM | NVIDIA, Ampere on (CUDA), Linux; one or two GPUs. Run on H200 and on one and two RTX PRO 6000 |
| unsloth's UD-Q3_K_XL (IQ3_XXS / IQ4_XS experts) | 266 GiB; ~260 GiB of pinned RAM | the same |

Text only, one request at a time. Its engine settings: [SETTINGS.md](SETTINGS.md#inkling-2-small).

## Which quants the Models page lists

Every quant of the five models Mantissa has an engine for, when that engine reads each type in the file: Qwen4 35B A3B,
Qwen3.8-Flash-Next, Inkling 2 Mini, Gemma 4 26B A4B and Mistral 5 Nano, from unsloth, ISTA-DASLab and AgentionAI.

- **By level.** Q1 to Q8 as the file's name says it, IQ and TQ counted with Q. AgentionAI's Gyro-S, M and L are Q1, Q2 and
  Q3.
- **Tested** means Mantissa has run the file on a PC. **Not tested** means only its header was read: the engine has a
  kernel for every type in it, and nobody has looked at its speed or its answers yet.
- **Slower** or **It may not start** is about this PC: hover it for the reason.
- The list is part of a release: the setup's own files and `tools/quant_list.json`. `python tools/quant_list.py` reads the
  repositories again and writes it, the headers alone, 13 MB a file.
- **Left out:** files with a type no engine reads, such as a BF16 output head on Qwen4; files without Qwen4's n-gram table,
  unless the setup knows where to take it; and AgentionAI's two MXFP4 files of Mistral 5 Nano, in two parts, which the
  setup doesn't take from anyone but unsloth yet.

Any other file is added by its address, as below.

## Another model

Mantissa is not only Qwen4, Gemma 4 and Inkling: the MoE engine (`mantissa-gemma4`) composes a mixture-of-experts
model's layers from its GGUF's header, and [llama.cpp](https://github.com/ggml-org/llama.cpp), the second engine, runs
the models Mantissa's own do not, dense ones too. Either way a model is added by its Hugging Face repository or a file
on this PC - on the Models page (Add a model › From Hugging Face or this PC), on the setup window's card (Other model), or
in a terminal:

```
./mantissa.sh --setup --add-model unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:UD-Q4_K_XL
./mantissa.sh --setup --add-model D:\models\my-model-Q4_K_M.gguf
./mantissa.sh --setup --add-model D:\models
```

The address may be `ORG/NAME:QUANT`, `ORG/NAME` (its GGUF files are listed to pick one), a huggingface.co or hf.co
link, a `.gguf` path, or a folder on this PC: its models are listed to pick one, a split model once, and each that can't
run says why (a shard missing, a download cut short, an architecture nothing here runs). Image encoders, drafters and
vocabularies are left out, and a folder is listed only for the PC Mantissa runs on, not for other devices. **Browse**, there too,
picks the file or its folder. An image encoder beside a file on this PC is used only when it is that model's. Before anything is downloaded `tools/model_add.py` reads the header alone (a few MB) and says
which engine runs it:

| The file | What the setup does |
| --- | --- |
| Qwen4-35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini (anyone's) | their own setup, as `--qwen-repo`, `--gemma4-repo`, `--inkling-repo` would |
| Mistral 5 Nano, a file the Models page lists (by its name and size) | its own setup; a file on this PC is used where it is. Its other files are refused |
| `qwen3moe` (Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3-235B-A22B...), `deepseek2` (DeepSeek-V2-Lite, DeepSeek-V3 and their fine-tunes) | the MoE engine, with a config of its own (`mantissa-<model>-<quant>.json`) |
| a dense model, another MoE architecture, a tokenizer Mantissa can't read | [llama.cpp](#models-on-llamacpp), when it has the architecture |
| Flint 1.1, or another MoE architecture llama.cpp does not have, whose blocks the MoE engine has | the MoE engine with `--arch-untested`: checked at its first load, and the setup says so |
| an architecture neither has, no tokenizer, no chat template | refused, saying what is missing |

The files are downloaded pinned to the repository's commit and checked by sha256 (a file on this PC is used where it
is); the tokenizer and the chat template are written from the GGUF (byte-level BPE with the pre-tokenizers of Qwen,
Qwen2, GLM-4/5, DeepSeek-V3, Flint, o200k and Gemma's SentencePiece); the sampling is the one the GGUF names, else
temperature 0.7, top-p 0.95. On the MoE engine such a model runs text only, and drafts with its MTP
layer where the GGUF has one; GLM-4.7-Flash's, which its published quants leave out, downloads with the model (2 GB, `--drafting
off`: not). Mantissa has not measured the model: the setup, the card and the Models page say so. Its engine settings are the MoE engine's
([SETTINGS.md](SETTINGS.md)); the PC tuning does not cover it yet.

### Models on llama.cpp

The first model that needs it downloads llama.cpp once, its official release for CUDA from GitHub (about 0.7 GB on
Windows), into `build-llama/`: the latest stable version, each file checked by sha256. When GitHub can't be asked which one
that is, or it doesn't start on this PC, it is the version this Mantissa was tried with, v1.2.0. It needs an NVIDIA
GPU from the RTX 20 series on; on Windows and on Linux, x64 and ARM. The Models page says which engine each model runs
on, and **Settings › About and updates** which version of llama.cpp is here: a newer stable one is looked for every six hours and
installed with a click on **Update**; when the loaded model does not start with it, the version before comes back.

The chats, the API, the tools, the Monitor and the model switch are the same. What is different:

- pictures work when the model's repository has its image encoder, an `mmproj` file: the setup downloads it with the
  model (`--no-vision`: not) and the Models page has its **Images** switch; no videos;
- **Drafting** is on for every model that has [a drafter](#the-drafter-of-a-model-on-llamacpp), until the tuning finds the
  model faster without;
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

### The drafter of a model on llama.cpp

A drafter guesses the next tokens and the model checks them all in one step, so the answer is the same and can come sooner.
The setup looks for one in this order, and **Drafting** is then on:

1. the model's own file, when it has the model's MTP layers and llama.cpp drafts with that architecture's;
2. for a GGUF on this PC, its folder; for one from Hugging Face, its repository: a file named `mtp`, `dflash` or `dspark`;
3. `tools/llama_drafters.json`, a list of drafters by the model they were made for, each at a fixed revision with its
   sha256. A model made from one of those, that says so in its header or its name, gets the same drafter.

The file's header is read before the download, and one made for a model of another size, vocabulary or architecture is left
out. It goes in the model's folder, under `drafter`, and in the config as `"drafter"`. `--drafting off` skips all of it.

Measured on an RTX 5070 Laptop (8 GB), Q4_K_M files whole on the GPU, 16K of context, images off, three answers of 200
tokens at temperature 0.7, twice each:

| Model | Drafting off | On | Drafter |
| --- | --- | --- | --- |
| Qwen3.5-9B | 57 tok/s | 105 tok/s | its MTP layers |
| Qwen3.5-9B | 57 tok/s | 154 tok/s | DFlash 2, a file of 0.87 GB |
| Qwen3.5-4B | 94 tok/s | 191 tok/s | DFlash 2, a file of 0.46 GB |

A prompt of 4,096 tokens was read 5 to 13% slower with Drafting on.

A drafter takes VRAM, 0.1 to 2 GB, kept free for it when the model is loaded: a larger context, images or a smaller card can
move part of the model to the CPU. Where the model writes faster without, the
[tuning for this PC](SETTINGS.md#a-model-on-llamacpp) turns Drafting off. If llama.cpp can't start with the drafter, the
model starts without it. Another way to draft goes in **More llama.cpp options**: `--spec-draft-model FILE` for a drafter of
yours, `--spec-draft-n-max N` for the tokens a round, or another `--spec-type`.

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

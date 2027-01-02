# Mistral 5 Nano on Mantissa: the full guide

`mantissa-nemochonk` runs Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B parameters, 7B active) from AtomicChat's GGUFs, `IQ2_XXS`, `IQ2_S` or `MXFP4_MOE`, and from unsloth's. It reads pictures too, with unsloth's image encoder.

Back to the [README](../../README.md) · the other models: [other-models.md](other-models.md) · the report on building its engine, with that time's measurements: [MISTRAL5-NANO.md](../MISTRAL5-NANO.md)

## What it is

40 layers held in three residual streams: 32 gated DeltaProduct layers, a recurrent state in place of a KV cache, and 8 attention layers with one KV head and a lightning indexer that reads only 2,048 past positions once the context is longer. 28 layers route each token to 10 of 512 experts that work in a 768-wide latent space. The GGUF's tokenizer is Mistral's Tekken (`tekken-num3`).

The engine follows `ref/nemochonk.py`, a reference forward pass held to llama.cpp PR 35028 on a tiny random model (`tests/nemochonk_ref_test.py`).

## Run it

On Mantissa for Windows from 2.1.0, Mistral 5 Nano is on the Models page: Download takes AgentionAI's `Gyro-S`, unsloth's MTP head and image encoder, and writes the tokenizer and the config. Up to 2.2.1 it took unsloth's `UD-IQ2_XXS`, and a model set up then stays as it is. That file and unsloth's others, `UD-Q2_K_XL` up to `UD-Q8_K_XL`, are in the same list, and Drafting and Images beside it say whether the MTP head (3.5 GB) and the image encoder (3.3 GB) come along. The setup does the same with `python mantissa.py --setup --model mistral-5-nano` (or `mistral-5-nano-iq2_xxs`, `mistral-5-nano-q4_k_xl` and so on). A file of that list already on this PC is used where it is: choose it in **Add a model**, or in the setup's **Other model**. By hand:

1. Mantissa for Windows has `build/mantissa-nemochonk.exe` from 2.1.0. Elsewhere, build it as in [CONTRIBUTING.md](../../CONTRIBUTING.md): `cmake --build build --target mantissa-nemochonk`.
2. Download unsloth's `UD-IQ2_XXS` (26.8 GB) from `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` into `models/`; [mantissa-mistral5-nano-unsloth.json](../mistral5-nano/mantissa-mistral5-nano-unsloth.json) runs it. Its perplexity is 9.36 against 14.06 for AtomicChat's `IQ2_XXS`, and it is smaller; [`Gyro-S`](#which-file-with-32-gb-of-ram) does better still. unsloth's larger ones, `UD-Q2_K_XL` (38.3 GB) up to `UD-Q8_K_XL` (58 GB), need more RAM or are read from the SSD; point the config's `--model` at the file, or at the first part of a split one.
   Or AtomicChat's, from `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`: `IQ2_XXS` (29 GB), which [mantissa-mistral5-nano.json](../mistral5-nano/mantissa-mistral5-nano.json) runs. Both parts of `MXFP4_MOE` (53.4 GB) keep the original expert weights but run much slower, from the SSD; `IQ2_S` (28.8 GB) answers much worse.
3. Write the tokenizer: `python tools/strata_tokenizer.py --gguf models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf --out mistral5-nano`.
4. Copy the config to Mantissa's folder, and the model appears on the Models page.

## What to expect

**Against llama.cpp, with the app's prompt and settings.** ISTA-DASLab's `GSQ-RCO IQ2_XXS`, the same file in both engines, on an RTX 5070 Laptop 8 GB with 32 GB of RAM and a Core Ultra 9 285H, 2026-12-27: a 64K context, the app's instructions and tools in the prompt (5,093 tokens), thinking on low, temperature 0.7, top_p 0.95, answers that end by themselves or at 4,000 tokens. Mantissa is 2.2.0's engine with the MTP; llama.cpp is b13654 with its own expert cache and no drafter. Medians of 3 rounds taking turns, minimum and maximum in brackets, in tok/s:

| Question | Mantissa, all it writes | llama.cpp, all it writes | Mantissa, after the thinking | llama.cpp, after the thinking |
|---|---:|---:|---:|---:|
| A Python program | **83** (79–91) | 32 (32–32) | **100** (91–108) | 34 (34–34) |
| How a lighthouse works | **77** (75–81) | 33 (32–34) | **90** (82–92) | 36 (36–36) |
| A story of 500 words | **75** (71–80) | 33 (32–34) | **79** (74–80) | 36 (33–37) |
| Reading the 5,093 tokens | **6.2 s** | 15.6 s | | |

- The engine ran on its own, without the image encoder, and each start began from the experts list that comes with Mantissa.
- Once, on the program, Mantissa was still thinking at 4,000 tokens: that answer counts in the first column and not in the third, which there has two rounds.
- The file is close to the RAM's size: 17 to 22 GB were free before each start, and both engines read part of the experts from the SSD during an answer.
- llama.cpp's CPU share, 0.95, is the best one found for `UD-IQ2_XXS` and wasn't searched again for this file.

**On an RTX 50, from 2.2.0.** RTX 5070 Laptop 8 GB, 32 GB of RAM, Core Ultra 9 285H, 2026-12-27, with a 64K context, MTP and answers of 200 tokens. `Gyro-S`: before, the path of a launch at a time (`NEMO_STEP=0`), and the new one took turns, means of two runs each; the texts of 4K and more were read once by each, three hours apart.

| `Gyro-S` | First word, before | First word, 2.2.0 | Writing, before | Writing, 2.2.0 |
|---|---:|---:|---:|---:|
| Short questions | 0.53 s | **0.20** s | 32.3 tok/s | **75.6** tok/s |
| After 250 tokens | 1.29 s | **0.53** s | 33.5 tok/s | **80.0** tok/s |
| After 6,000 tokens | 6.3 s | **2.75** s | 32.1 tok/s | **72.0** tok/s |
| After a text of 4K | 4.9 s | **3.5** s | 26.4 tok/s | **63.5** tok/s |
| 16K | 15.7 s | **11.2** s | 33.3 tok/s | **69.1** tok/s |
| 32K | 31.5 s | **23.1** s | 32.2 tok/s | **66.1** tok/s |
| 60K | 61.2 s | **45.2** s | 30.9 tok/s | **61.7** tok/s |

The 2.75 s are of the release's last change, a prompt's experts, attention and routers on the tensor cores, against 4.19 s without it, two runs each in turn; the texts of 4K and more were read before it. The same prompt takes 2.9 s instead of 4.1 with `UD-IQ2_XXS`, and 5.8 instead of 6.8 with `GSQ-RCO-IQ2_XXS`, one run.

With unsloth's `UD-IQ2_XXS`, six questions of 34 to 60 tokens and answers of 256: 74.8 tok/s instead of 37.5, one run each. The engine is ready 5 s after it starts instead of 3.3. The RAM it keeps for the experts fills behind the first question, in about 10 s. A program that took 10 GB at once got them in 6 s, with an answer being written: the engine gave back 6.5 GB, the answer went on, and Windows had almost no RAM free for 3 s.

**unsloth's `UD-IQ2_XXS` against llama.cpp**, 2026-12-27, the same laptop and engines at a 32K context: short greedy answers of 200 tokens, which start with the thinking, medians of 3 rounds taking turns, in tok/s:

| | Mantissa | llama.cpp b13654, tuned |
|---|---:|---:|
| Writing: code / prose / reasoning | **67** / **69** / **71** | 27 / 30 / 28 |
| Writing after an 8,000-token prompt | **58** | 28 |
| Reading that prompt | **1,944** | 442 |

Both fill the 32 GB of RAM to the last few hundred MB, so with other programs open either can be slower. The RTX 20 and 40 run the same path from 2.2.2, but it hasn't been measured on them; up to 2.2.1 they ran the engine of 24 December, about half as fast, whose figures are in [the archive](../../bench/archive/other-figures.md#docsmodelsmistral-5-nanomd). The other files aren't measured with the current engine yet.

AtomicChat's `IQ2_S` loses too much: on the same 760-token text its perplexity is 17.3 in llama.cpp PR 35028 and 17.4 in Mantissa, against 3.6 and 3.5 for `MXFP4_MOE`, and in chat its thinking falls into loops. Check a new quant with `llama-perplexity` before trusting it.

### Long texts

A novel in Italian (I promessi sposi) and this project's sources, cut to each length, on the same laptop with the MTP and the app's settings, 2026-12-29. Seven questions on each text: three facts in its first 2,400 tokens, one at a quarter, one at half, one near the end, and one on something that isn't there. The first word is of the second text, with the RAM already full of experts:

| Context | Right, `Gyro-S` | Right, `UD-IQ2_XXS` | First word, `Gyro-S` | Writing, `Gyro-S` |
|---|---:|---:|---:|---:|
| 16K | 14 of 14 | 14 of 14 | 6.6 s | 86.7 tok/s |
| 32K | 14 of 14 | 14 of 14 | 14.0 s | 84.3 tok/s |
| 64K | 14 of 14 | 14 of 14 | 31.9 s | 78.2 tok/s |
| 128K | 14 of 14 | 14 of 14 | 72.5 s | 71.7 tok/s |
| 256K, without the MTP | 14 of 14 | 13 of 14 | 206.8 s | 53.6 tok/s |

- `GSQ-RCO IQ2_XXS` was asked up to 64K: 14 of 14 at 16K, 32K and 64K.
- These are facts to find again, one at a time. They don't say how well the model reasons over a whole long text.
- The setup starts the model at 64K. Up to 2.2.1 it was 32K, because of AtomicChat's `IQ2_XXS`, which on 18 December didn't find the first file of a long text again at 32K and 64K, in Mantissa or in llama.cpp.
- At 256K the attention's cache leaves little of 8 GB of VRAM. Up to 2.2.1 the engine doesn't start there with the MTP: turn Drafting off. After it, the engine leaves the MTP out by itself and the log says so. With `Gyro-S`, a text of 258,564 tokens was read in 232 s without the MTP and in 378 s with it in shorter passes, one run each.

How it runs: the experts the GPU's cache holds run there, the others on the CPU from RAM (the CPU lane), and the cache keeps the most picked. The prompt goes in passes of up to 8,192 tokens, each expert run once for all the tokens that picked it. A generated token's fixed work is replayed from CUDA graphs.

- The thinking has three levels, low, high and max, and can't be turned off; low is the default.
- The prompt is written as Mistral's own tokenizer writes it, not by the GGUF's template (AtomicChat's has no tools): the tools and the thinking level before the first user message, as unsloth's template does too.
- The recurrent state can't go back, so the engine keeps 8 checkpoints of it: a prompt that leaves the conversation, as when the loop guard drops repeats or a message is changed, restarts from the nearest one before that place. They are close together near the end of the chat and further apart going back, so the further back a change is, the more is read again. 4 more stay where a chat's first message and its last ones start: a new chat with the same tools and thinking level goes on from there.

## unsloth's GGUFs

Same tokenizer as AtomicChat's, token for token, and the same tensors, mixed differently by layer: `UD-IQ2_XXS` keeps its experts in IQ1_S to IQ2_S. A few small matrices stay in F32 or BF16 (the indexer's projection, and in some quants the recurrence's gates); the engine runs them as Q8_0, and says how many at load. In `UD-Q8_K_XL` that is most dense matrices of 12 layers. `UD-Q4_K_XL` and `UD-Q8_K_XL` keep the experts in the original MXFP4, like `MXFP4_MOE`.

Perplexity on the same tokens in both engines, llama.cpp b13506 with `-ngl 99 -ot exps=CPU -t 12`:

| GGUF | Wikitext-2, 15 windows of 512 | Bicycle text, 2 of 256 |
|---|---|---|
| unsloth `UD-IQ2_XXS`, 26.8 GB | Mantissa 9.35, llama.cpp 9.36 ± 0.40 | 5.12, 5.16 ± 0.69 |
| AtomicChat `IQ2_XXS`, 29 GB | Mantissa 14.04, llama.cpp 14.06 ± 0.63 | 9.46-9.75, 9.74 ± 1.63 |

The 8 matrices `UD-IQ2_XXS` keeps in F32 or BF16 cost nothing measurable as Q8_0. With the CPU lane on, Mantissa's perplexity moves about 1.5% between runs on the short text and 0.03% on wikitext; without it, it repeats exactly. The file is larger than the RAM Windows leaves it, so part of a token's experts comes from the SSD.

## Which file with 32 GB of RAM

Three files that fit, in Mantissa with the same settings on the same laptop, 2026-12-29; `Gyro-M` was not measured. Perplexity over 12 texts of 4,096 tokens, 48,372 positions a file, lower is better: web pages in English and Italian, and this project's code, four texts each.

| | `Gyro-S`, 23.2 GB | `UD-IQ2_XXS`, 26.8 GB | `GSQ-RCO IQ2_XXS`, 28.1 GB |
|---|---:|---:|---:|
| English | **11.86** | 12.69 | 12.55 |
| Italian | **14.68** | 16.58 | 17.27 |
| Code | **3.44** | 3.55 | 3.65 |
| All | **8.43** | 9.07 | 9.25 |
| Questions right, of 84 | 81 | 76 | 78 |

`Gyro-S` is the lowest on each of the 12 texts: 7.1% ± 1.2 under `UD-IQ2_XXS` and 8.8% ± 1.6 under `GSQ-RCO IQ2_XXS`. The other two are 1.8% ± 0.8 apart. The questions, short problems, programs to read and facts, asked once each at temperature 0.7, are too few to tell the three apart.

## AgentionAI's Gyro GGUFs

`Gyro-S` (23.2 GB) and `Gyro-M` (27.4 GB), from `agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF`, are in the Models page's list. `Gyro-S` is the setup's own choice, for [its perplexity](#which-file-with-32-gb-of-ram) and its size; `python mantissa.py --setup --model mistral-5-nano-gyro-m` takes the other. They run as they are downloaded, with unsloth's MTP head and image encoder beside them. The setup takes them at one commit, because they were encoded again under the same names.

Their experts are trellis-coded, 1.6 to 2.1 bits a weight: each group of four weights is looked up in a fixed codebook by 15 bits of the block. Their rows are stored rotated by a Hadamard transform, so the engine rotates each expert's input the same way. A prompt's experts picked by many tokens are written out as Q8_0 on the GPU first, with the same int8 values. The engine takes the types `TQK4` to `TQK7` and `TQ2_T`, and the pair types `TQP5` to `TQP7`, which no file of this model uses.

On the same laptop, both in Mantissa with the CPU lane on, 2026-12-23, lower is better:

| | `Gyro-S`, 23.2 GB | `UD-IQ2_XXS`, 26.8 GB |
|---|---|---|
| Perplexity, wikitext-2, 15 windows of 512 | 8.05 | 9.34 |
| Perplexity, Italian prose, 8 windows of 512 | 10.81 | 13.08 |
| Perplexity, C++ / Python, 8 windows of 512 each | 2.17 / 3.67 | 2.27 / 3.79 |

Its speeds are [above](#what-to-expect). `Gyro-M` was not measured.

## ISTA-DASLab's GGUF

`GSQ-RCO IQ2_XXS` (28.1 GB), from `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, is in the Models page's list from 2.2.1, or `python mantissa.py --setup --model mistral-5-nano-gsq-rco-iq2_xxs`. It runs as it is downloaded, with unsloth's MTP head and image encoder beside it; its tokenizer is the same as unsloth's, token for token. The setup takes it at one commit, the file whose speeds are [above](#what-to-expect). They were measured at a 64K context, the one the setup starts it at.

The repository's larger files, `IQ2_XS` (31.1 GB), `IQ2_S` (34.1 GB), `IQ3_XXS` (37.0 GB) and `IQ3_S` (40.0 GB), are in the list too. They hold the same types.

`IQ3_XXS` doesn't fit in the laptop's card and 32 GB of RAM, so part of its experts come from the SSD at every token. It writes at 56 tok/s there, over 12 questions in Italian, English and code with Drafting off, against 40 before (2026-12-31, two and three runs). With Drafting on it is slower, 50 tok/s: the MTP head takes RAM the experts need, and a guess asks the SSD for more of them. The larger `IQ3_S`, and the two between, were not run.

On 8,196 positions of English, Italian, code and a 32K text its perplexity is 6.72 in Mantissa and in llama.cpp. From llama.cpp with its experts on the CPU, Mantissa is at a KL divergence of 0.0092 and llama.cpp's own expert cache at 0.0022 (2026-12-28, [the measurement](../../bench/kld.md#measured-2026-12-28)).

On 2.2.0 it is set up by hand. Set up `UD-IQ2_XXS` first, for its tokenizer, MTP head and image encoder. Then download NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf from [ISTA-DASLab's repository](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), copy the model's config under a new name, change its `model_name`, and point the copy's `--model` at the file. It appears on the Models page beside the first.

## Pictures

unsloth's repository has the model's image encoder, a Pixtral of 1.7B parameters (`mmproj-F16.gguf`, 3.3 GB). `mantissa-vision` reads it, and the engine puts its rows in place of the picture's `[IMG]` tokens, as llama.cpp does.

1. Download `mmproj-F16.gguf` into `models/` as `mistral5-nano-mmproj-F16.gguf`.
2. Write the vocabulary file the encoder opens: `python tools/nemochonk_vision_vocab.py models/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf models/mistral5-nano-vocab.gguf`. The llama.cpp `mantissa-vision` is built on doesn't know the `nemochonk` architecture, so it can't open the model's own file.
3. Use [mantissa-mistral5-nano-unsloth.json](../mistral5-nano/mantissa-mistral5-nano-unsloth.json), or add its `"vision"` to your config.

The encoder runs on the CPU, at up to 1,024 image tokens a picture: the engine doesn't lend it GPU memory yet. It starts when a picture arrives and ends once it has read it, as the 4.3 GB of RAM it takes hold 3,300 experts the rest of the time; `"resident": true` in `"vision"` keeps it running. On a GPU with room for it beside the model, `"gpu": true, "resident": true` in `"vision"` keeps it there. Pictures only, no videos.

It reads with three in four of the cores, 4 to 16, unless `"vision"` has its own `"threads"`. On a Core Ultra 9 285H (6 P, 8 E and 2 LP-E cores), the encoder alone, medians of 2 rounds, the same bytes with every number of threads:

| Threads | Start | 448x448, 271 tokens | 1260x924, 1,025 tokens |
|---|---|---|---|
| 4 | 4.5 s | 11.4 s | 56.0 s |
| 6 | 4.0 s | 8.0 s | 39.6 s |
| 8 | 3.9 s | 6.5 s | 33.6 s |
| 12 | 4.1 s | 5.1 s | 26.6 s |
| 16 | 3.9 s | 19.1 s | 38.4 s |

Numbers between 12 and 16, and other processors, were not measured.

In Mantissa's own chat a picture is read as soon as it is attached, while nothing else runs, and the request finds it read. A request that doesn't bring it goes first: the encoder ends and starts again at the next quiet moment. Taken out of the box, the picture is no longer read and the encoder ends. The last 64 pictures stay read until Mantissa closes or another model loads, without the encoder running, so a message edited with the same picture doesn't read it again. An app that uses the API has its pictures read when it sends them.

With the model, `Gyro-S` on the same processor and an RTX 5070 Laptop, 1260x924 pictures at 12 threads, one run, from sending to the first word: 1.6 s for a picture read before, 1.4 s for a message edited with the same picture, 24.1 s for one sent 10 s after it was attached, 36.2 s for one read only when sent (62.5 s at 4 threads). A text-only question asked during a reading got its first word in 0.4 s, as without one, and the picture was then read again from the start. The encoder took 0.4 s to end once its picture was removed. Free RAM fell to 0.5 GB for a moment while the first picture's encoder loaded, and to 1.8 to 2.2 GB with the next ones.

On the CPU, `mantissa-vision` keeps the inputs of the encoder's F16 weights within FP16's range, 65504. Its last layer works near that limit and passed it on some pictures: one row of the picture became NaN, and the answer made no sense. On `assets/social-preview.png` as it was in 2.2.0 that row now matches a float32 run at cosine 0.999997, and the other 1,010 are the same bytes as before. On a GPU this isn't done; there too, a picture with such a row is refused.

## MTP

AtomicChat's GGUFs leave out the model's MTP head, which guesses the next three tokens. unsloth's has it in a file of its own, `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.5 GB, its experts MXFP4): `--mtp FILE` loads it as it is; the BF16 one runs the same, as Q8_0. Otherwise, `tools/nemochonk_mtp_gguf.py` makes it from the original checkpoint's `mtp_*` tensors (1.9 GB, in `consolidated-0000*-of-00004.safetensors`).

It guesses up to two tokens a step, only while the head gives its guess a probability of 0.85 or more, and among the vocabulary's first 32,768 rows. After 4 steps in a row that gave one token the head rests. More guesses don't pay here: the tokens a step checks pick their own experts, and the CPU computes most of them.

The setup turns it on, and Drafting on the Models page turns it off. By hand it is off unless `--mtp` is given. On an RTX 50 it no longer makes writing faster: on the laptop, `Gyro-S` at a 64K context wrote six answers of up to 300 tokens at 72.7 and 73.4 tok/s with it, and at 73.7 without (2026-12-29). Where a long context leaves too little VRAM to read a prompt with it, the engine turns it off by itself.

## Settings

The engine reads a few environment variables, through the config's `env`:

- `--cpu-threads N` in the config's `args`, CPU threads on the Models page: the CPU lane's threads. By default the engine picks them: the P-cores and a quarter of the E-cores on a hybrid CPU, 8 on the laptop (6 P-cores and 8 E-cores), where 8 was the fastest; one a core on the others. Only the laptop's were measured, and Tune for this PC finds the best on yours. `NEMO_CPU_THREADS` does the same through `env`, except for `8` and `12`, which older setups wrote on every PC: the server drops them.
- `NEMO_BATCH`: the tokens of a prompt read in one pass, 256 by default; the setup writes 8192, the fastest on the laptop.
- `NEMO_DISK_BENCH=1`: measures the SSD on the model's experts and exits.
- `NEMO_DENSE_Q=5`: the dense layers on the GPU in Q5_0 instead of Q8_0, which leaves room for twice the experts, with a perplexity 1.2-1.6% higher on code and technical prose. The config sets it; with `4` it is about 9% higher.
- `NEMO_PROFILE=1`: where a token's time goes, in the log.
- `NEMO_STEP=0` or `1`: a written token as a fixed list of CUDA graphs, the experts picked on the GPU, so the host is only asked for the experts the card doesn't hold. On by default with an RTX 20, 30, 40 or 50. It was measured on an RTX 50 and a 30 only: on a 20 or 40 the first start writes 20 tokens both ways, and where the words differ, CUDA gives an error or the card doesn't answer, the engine goes a launch at a time, as before, says so in the log and keeps it in a file beside `NEMO_PICKS`, `.step` at its end, until the engine or the driver changes. `1` skips that check, `try` runs it on any card. It needs the CPU lane, and kernels for the quant's expert types; without them the log says why and a token goes a launch at a time. The settings below that say "with `NEMO_STEP`" follow it.
- `NEMO_LINK=0`, `auto` or `1` to `100`, with `NEMO_STEP`: experts the card doesn't hold wait in RAM, and the GPU brings some of them in by itself while the CPU computes the others; the share of each layer follows whichever ends last (a number fixes it, in percent). On by default (`auto`) where there are 4 GB of RAM to take.
- `NEMO_LINK_GB`: the RAM those experts take. By default what they need, as long as a sixth of the PC's RAM, 3 GB at least, is left free. Windows lets the GPU have half of the RAM: what is asked for past it is ordinary RAM, which only the CPU reads. Experts that fit in neither come from the disk.
- `NEMO_LINK_RECENT=0` or `1`, with `NEMO_LINK`: the experts picked lately stay in RAM, rather than those picked most, and one that came from the disk stays at once, in a place up to 30% larger than itself if need be. On where the experts don't all fit in the card and the RAM, as with `IQ3_XXS` and 32 GB, or `IQ2_XXS` with 21 GB of them free. `NEMO_LINK_HALF`: the tokens after which a pick is worth half (2048; 128 with `NEMO_DIRECT`). `NEMO_LINK_WIDE`: a place's size at most, in percent of its expert's (130).
- `NEMO_DIRECT=0` or `1`, with `NEMO_LINK_RECENT`: once the model has started, the experts that are only on the disk are read past Windows' file cache, and the file is no longer mapped into memory. While it is, Windows hands the disk such reads one at a time: on our laptop an expert of `IQ3_XXS` took 3.4 ms, and 1.2 without the mapping. The RAM Windows would have used for the file goes to the experts, up to 3.5 GB left free. On by default on Windows with `NEMO_LINK_RECENT`; `0` reads through the file cache.
- `NEMO_STAY=0` or `1`, with `NEMO_LINK`: an expert the GPU brings in from RAM stays on the card if it is picked enough, where it otherwise crosses PCIe a second time to enter the card's cache. Off by default: on an RTX 5070 Laptop the speed is the same, 80.7 tok/s against 80.6 with `Gyro-S` and 57.7 against 57.7 with `GSQ-RCO-IQ3_XXS` (2027-01-02, six questions a run, without MTP), and no other card has been measured. `NEMO_STAY_SLOTS`: the places of the cache kept free for it (24, 32 at most).
- `NEMO_LINK_FREE`: with less than this many GB of RAM free, 1.5 by default and 2.5 with `NEMO_DIRECT`, some of it goes back to the other programs, while the model writes and between two requests, and is taken again when they are done with it. `0`: never. `NEMO_LINK_CHECK=1` holds some of these experts against the file after every step, for a test.
- `NEMO_PICKS=FILE`: how often each expert was picked in the answers so far, kept in that file, so the card and the RAM start with the right ones. A chat's system prompt and tools barely count when experts are chosen, since they say little of the answer; `NEMO_COUNT_ALL=1` counts them as the rest. The server sets it beside the config, as `<config>.experts-learned.bin`, and at the first start copies `serve/mistral5-experts.bin` there, the experts our own test texts used; `MANTISSA_LEARNED_EXPERTS=0` turns it off.
- `NEMO_SLOT_FIT=0` or `1`: places in the card's cache as large as each layer's experts, not all as large as the largest, which matters where a quant's layers mix types. On with `NEMO_STEP`.
- `NEMO_CPU_REST=0` or `1`: the CPU rests while it waits for the GPU instead of spinning, where it has UMWAIT. On with `NEMO_STEP`.
- `NEMO_CPU_PLACE`: where the CPU lane's threads run. `0` leaves it to the system; `1` asks Windows for the fast cores; `2` gives each a core of its own; `3` asks for the clock that saves power, but for the thread that drives the GPU. `3` on laptops with `NEMO_STEP`, where the power the CPU leaves goes to the GPU: with `NEMO_CPU_REST` 4.5% faster with `GSQ-RCO` on the RTX 5070 Laptop. `0` elsewhere.
- `NEMO_STEP_GUESS=0` or `1`, with `NEMO_STEP`: the next layer's likely experts read ahead from the file. On where the experts take more than 60% of the RAM and `NEMO_LINK` is off.
- `NEMO_TRUNK=0`, `NEMO_EXPERTS=0` and `NEMO_PDL=0`, with `NEMO_STEP`: back to the usual products with the matrices that stay on the GPU and with the experts, and to a kernel starting only once the one before it has ended.
- `NEMO_HEAD2=0`, with `NEMO_TRUNK`: the matrix that scores the vocabulary read whole. By default a `Q6_K` or `Q5_K` one, as in `Gyro-S` and `UD-IQ2_XXS`, is read in two passes: two bits of each weight for every word, then the other bits for the best 8,192, whose scores are the same as before. The sampler looks at 64.
- `NEMO_SPEC=0` or `1`, with `--mtp`: how many guesses a step checks follows what they are worth, from the times measured as it writes, and the head rests where it doesn't pay. On with `NEMO_STEP`; otherwise a step checks two guesses above a fixed chance. The answers don't change. `NEMO_COPIES=0` turns off the guesses copied from the text so far, which cost no step of the head: with `NEMO_STEP` they are there without `--mtp` too.
- `NEMO_MTP_DRAFT`: the guesses a step with `--mtp`, 1 to 3, 2 by default.
- `NEMO_MTP_EXPERTS`: the experts a guess of the MTP head runs on, 0 to 10: 3 by default with `NEMO_STEP`, all 10 otherwise. They run on the CPU and are most of what a guess costs; fewer make it faster and less often right.
- `NEMO_MTP_VOCAB`: the first tokens of the vocabulary a guess is chosen among, 32768 by default. The trunk always scores them all.
- `NEMO_MTP_WORDS=FILE`: token ids of 32 bits, the commonest first. The output head's rows are laid out in that order, so the tokens a guess is chosen among have more of a text at the same cost: of Italian web pages 92% with the 32,768 commonest and 98% with 65,536, against 75% and 84% in the vocabulary's order. The answer's own scores don't change. `serve/mistral5-words.bin` is such a list.
- `--check-guesses N`, with `--mtp` and `--tokens`: how often the head is right about a text's last N tokens, whatever its confidence, and how much of the text its share of the vocabulary has.
- `--check-rows N`, with `--mtp` and `--tokens`: what a step of 1 to 4 tokens takes on a text's last N, after others like it, once in a while, and with guesses that don't hold.
- `NEMO_HEAD_GRAPH=0`, with `NEMO_STEP`: the MTP head's guess a kernel at a time, as without the graphs. By default it is one graph.
- `NEMO_TILES`, `NEMO_ATTN_TILES` and `NEMO_ROUTER_TILES`: a long prompt's experts, attention and routers on the GPU's tensor cores, with kernels of their own for `Gyro-S` and the `IQ1_S` to `IQ2_S` files. On by default; `0` turns each off, and `NEMO_TILES=N` takes only the experts N tokens or more picked, 16 by default. `NEMO_DENSE_TILES=17` does the same with the matrices every token takes, off by default. `NEMO_TILE_CHECK=1` holds these products against exact ones, slowly, for a test.
- `NEMO_PROMPT_SPLIT=0` or `1`: an expert only one or two of a prompt's tokens picked is computed by the CPU, or copied to the GPU too where the CPU would end last. On with `NEMO_STEP`; it matters for short messages.
- `NEMO_KV_SLOTS=0`, with `NEMO_STEP`: no experts in the part of the attention caches a chat hasn't reached yet. By default they go there and leave as it grows.
- `NEMO_CKPT`: the checkpoints kept, 8 by default, 0 for none: the prompt's, and the last two of an answer, one every 128 generated tokens. A new one takes the place of the one whose loss costs least, not of the oldest; the one at the end of the turn's prompt stays, and the last before it.

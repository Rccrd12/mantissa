# Figures taken out of the other pages

The paragraphs, list items and table rows that gave speeds of earlier engines, as they read until 2026-12-24, page by page. Some also hold text that is still in the page.

## docs/models/mistral-5-nano.md

Back to the [README](../../README.md) · the other models: [other-models.md](../../docs/models/other-models.md) · the technical report, with every measurement: [MISTRAL5-NANO.md](mistral-5-nano-report.md)

2. Download unsloth's `UD-IQ2_XXS` (26.8 GB) from `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` into `models/`; [mantissa-mistral5-nano-unsloth.json](../../docs/mistral5-nano/mantissa-mistral5-nano-unsloth.json) runs it. With 32 GB of RAM it is the best choice: perplexity 9.36 against 14.06 for AtomicChat's `IQ2_XXS`, and smaller. unsloth's larger ones, `UD-Q2_K_XL` (38.3 GB) up to `UD-Q8_K_XL` (58 GB), need more RAM or are read from the SSD; point the config's `--model` at the file, or at the first part of a split one.
   Or AtomicChat's, from `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`: `IQ2_XXS` (29 GB), which [mantissa-mistral5-nano.json](../../docs/mistral5-nano/mantissa-mistral5-nano.json) runs. Both parts of `MXFP4_MOE` (53.4 GB) keep the original expert weights but run three times slower; `IQ2_S` (28.8 GB) answers much worse.

| GGUF | Prompt, 4K / 16K / 32K / 64K tokens | Answer, code |
|---|---|---|
| `IQ2_XXS`, 29 GB | 291 / 345 / 350 / 324 tok/s | 19.6 tok/s, 17.4 with the dense layers in Q8_0 |
| `IQ2_S`, 28.8 GB | 66-72 tok/s at 663 tokens | 24-26 tok/s on a short chat |
| `MXFP4_MOE`, 53.4 GB | 10-12 tok/s at 663 tokens | 7 tok/s, 13 after a short prompt |

The llama.cpp figures in the next two paragraphs are without its expert cache; the table after them has it on.

On AtomicChat's `IQ2_XXS`, the same code prompt, 300 tokens greedy, three runs each, interleaved: Mantissa 17.4 tok/s with the GGUF's Q8_0 dense layers, llama.cpp 14.0 (`-ngl 99 -ot exps=CPU -t 12`). The experts don't all fit in 32 GB of RAM, so the answer's speed depends on how many Windows' file cache holds: the same build gave 9-18 tok/s from run to run, and 24-25 on a text that repeats. llama.cpp read the 4K prompt at 232 tok/s by default, 415 with `-ub 2048` and the experts of 40 layers on the CPU; at 16K, 317.

At long contexts, 120 tokens greedy: the answer comes at 24.3 tok/s at 4K, 21.9 at 16K, 24.2 at 32K and 23.3 at 64K; llama.cpp gives 331 / 22.0 tok/s at 32K and 363 / 24.4 at 64K. At 32K and 64K neither finds the first file of a long text again, so the config stops at 32K.

`IQ2_S` fits in RAM; `MXFP4_MOE` doesn't, and the experts left out are read from the SSD. AtomicChat's `IQ2_S` loses too much: on the same 760-token text its perplexity is 17.3 in llama.cpp PR 35028 and 17.4 in Mantissa, against 3.6 and 3.5 for `MXFP4_MOE`, and in chat its thinking falls into loops. Use `MXFP4_MOE` for answers you need, and check a new quant with `llama-perplexity` before trusting it.

How it runs: the experts the GPU's cache holds run there, the others on the CPU from RAM (the CPU lane), and the cache keeps the most picked. The prompt goes in batches of 256 tokens, each expert run once for all the tokens that picked it. A generated token's fixed work is replayed from CUDA graphs.

- The recurrent state can't go back, so the engine keeps 8 checkpoints of it: a prompt that leaves the conversation a little way back, as when the loop guard drops repeats, restarts from the nearest one, under half a second instead of 25 s at 2,000 tokens. A changed message far back still restarts from the beginning.

The 8 matrices `UD-IQ2_XXS` keeps in F32 or BF16 cost nothing measurable as Q8_0. With the CPU lane on, Mantissa's perplexity moves about 1.5% between runs on the short text and 0.03% on wikitext; without it, it repeats exactly. On the code prompt, 300 tokens greedy, interleaved: `UD-IQ2_XXS` 20.2-21.5 tok/s in Mantissa, 15.1-17.4 in llama.cpp without its expert cache, and 4-10% faster since the experts are asked of the SSD by 4 threads. The file is larger than the RAM Windows leaves it, so each token reads about 20 MB from the SSD in both engines; on a text whose experts stay in RAM Mantissa gives 26-28 tok/s.

On the same laptop, both in Mantissa with the CPU lane on, `NEMO_DENSE_Q=5` for the speeds, 2026-12-23, with the engine of before:

| | `Gyro-S`, 23.2 GB | `UD-IQ2_XXS`, 26.8 GB |
|---|---|---|
| Answer without MTP, code prompt, 300 tokens greedy, 3 runs | 25.6-26.1 tok/s | 23.8-24.5 tok/s |
| Answer with MTP, code prompt | 29.0-29.5 tok/s | 25.0-26.1 tok/s |
| Answer with MTP, Italian prose | 27.2-27.9 tok/s | 27.4-27.8 tok/s |
| Prompt of 4,096 tokens | 407-408 tok/s | 373-398 tok/s |

The engine after 2.1.0 is 28-44% faster with `Gyro-S`. The two engines took turns on the same laptop on 2026-12-24, with a 64K context, MTP, images on and the app's sampling: 300 tokens an answer, medians of 3 rounds.

| `Gyro-S` | Engine of before | Engine after 2.1.0, `NEMO_CPU_THREADS=8`, `NEMO_BATCH=8192` |
|---|---:|---:|
| Writing: code / Italian prose / reasoning | 24.4 / 26.0 / 28.5 tok/s | **32.4** / **33.8** / **36.5** tok/s |
| Writing after a 5,000-token prompt | 22.8 tok/s | **32.8** tok/s |
| First token after that prompt | 15.7 s | **5.5 s** |

In the first table, the Italian and code texts are short, so the 3-4% on code is small. `UD-IQ2_XXS` had read the same prompt at 416-422 tok/s three days before, so the prompt's speed is no clear win. `Gyro-M` was not measured.

It guesses up to two tokens a step, only while the head gives its guess a probability of 0.85 or more (`NEMO_MTP_P`). On `UD-IQ2_XXS`, code prompt: 24.2 tok/s against 22.4 without MTP and 23.4 guessing always; on Italian prose, where the head is right a third of the time, 24.9 against 26.5 without and 21.9 guessing always, so keep it for code. Since the head rests after 4 steps in a row that gave one token and runs its experts for its last row only: code 24.4-24.7 against 23.1 without, prose 26.7-27.3 against 27.8. With the head guessing among the vocabulary's first 32,768 rows (`NEMO_MTP_VOCAB`), medians on a noisy machine: code 23.3 against 21.3 without MTP, prose 28.6 against 27.3; reading a prompt costs it nothing now, 322 tok/s at 4K against 324 without. Before the threshold: On `UD-IQ2_XXS`, code prompt, 300 tokens greedy: 22.6 tok/s without it, 23.3 with one guess (73-77% kept), 23.1-24.4 with two (65-73%), 20.0 with three (51-56%); a later session gave 17.1-20.9 with two against 20.5 without, as acceptance fell below 60%. On AtomicChat's `IQ2_XXS` two were 9% faster and three no faster: the tokens a step checks pick their own experts, and the CPU computes most of them. It is off unless `--mtp` is given.

- `NEMO_BATCH`: the tokens of a prompt read in one pass, 256 by default; the setup writes 8192, which read an 8,026-token prompt in 8.7 s on the laptop against 11.6 with 2048.
- `NEMO_PF_THREADS`: the threads that ask the SSD for a token's experts, 4 by default; on the laptop 4 were 4-10% faster than one call, 6, 8 and 12 no faster.
- `NEMO_DENSE_Q=5`: the dense layers on the GPU in Q5_0 instead of Q8_0, which leaves room for twice the experts: 19.6 tok/s against 16.8 on the laptop, perplexity 1.2-1.6% higher on code and technical prose. The config sets it; `4` loses about 9%.
- `NEMO_ATTN_IDX=0`: attention over every past position instead of only the 2,048 the indexer keeps; slower past 16K, 201 tok/s reading a 64K prompt against 324.

With the engine of 24 December 2026, which cards before the RTX 50 still run:

On an RTX 5070 Laptop, 8 GB, with 32 GB of RAM and a Core Ultra 9 285H:

**unsloth's `UD-IQ2_XXS` against llama.cpp's own expert cache**, 2026-12-24: b13654 with `--moe-cache-fit`, the CPU share it does best with and no MTP, which slowed it by 26%; Mantissa as the setup runs it. Greedy answers, medians of 2 runs taking turns, in tok/s:

| | Mantissa | llama.cpp b13654, tuned |
|---|---:|---:|
| Writing: code / prose / thinking | **33** / **34** / **38** | 27 / 29 / 28 |
| Writing after an 8,000-token prompt | **35** | 28 |
| Reading that prompt | **1,123** | 407 |

Both fill the 32 GB of RAM to the last few hundred MB, so with other programs open either can be slower.

`Gyro-S` writes at 32–37 tok/s. The other files aren't measured with the current engine yet. The experts that don't fit in RAM are read from the SSD, so an answer's speed depends on how many Windows' file cache holds.

Speeds on the same laptop on 2026-12-24, with a 64K context, MTP, images on and the app's sampling: 300 tokens an answer, medians of 3 rounds, `NEMO_CPU_THREADS=8` and `NEMO_BATCH=8192` as the setup writes them.

| `Gyro-S` | |
|---|---:|
| Writing: code / Italian prose / reasoning | **32** / **34** / **37** tok/s |
| Writing after a 5,000-token prompt | **33** tok/s |
| First token after that prompt | **5.5 s** |

The Italian and code texts are short, so the 3-4% on code is small. `Gyro-M` was not measured.

## docs/models/other-models.md

| Model | Engine | Status |
|---|---|---|
| **Qwen4-35B-A3B** | Qwen4 | The main model, measured on every release ([guide](../../docs/models/qwen4-35b-a3b.md)) |
| **Inkling 2 Mini** | Inkling | Measured from 4 to 24 GB ([guide](../../docs/models/inkling-2-mini.md)) |

2026-12-11, greedy, thinking off, an 8K context; a 32-token short answer, 256 tokens of chat and of code, a 164-token repeat and a 64-token edit, each the first time it is asked, in tok/s:

| Qwen3.8-Flash-Next | Short / chat / code / repeat / edit | Reading a prompt | Least free RAM |
|---|---:|---:|---:|
| **Mantissa**, GSQ-RCO IQ2_XS, MTP drafter | **12.8** / **15.4** / 18.5 / 18.1 / 10.0 | **42–48** | 1.1–2.9 GB |
| Mantissa, GSQ-RCO IQ2_XS, DFlash 2 | 10.8 / 10.6 / **19.0** / **19.7** / 10.2 | | |
| Mantissa, Unsloth UD-IQ2_XS, MTP drafter | 5.8 / 8.0 / 11.5 / 12.2 / 7.1 | | |
| llama.cpp, Unsloth UD-IQ2_XS | 5.8 / 10.4 / 10.4 / 9.4 / **10.9** | 5.5–6.3 | 0.1–1.3 GB |

The same question asked a second time runs faster, 20–30 tok/s, because the experts it routes are already in the VRAM and the RAM: that is not what a new conversation sees. In the app, 2.0.4 started at about 12 tok/s, with an expert profile that did not know which experts the model uses; after Tune for this PC and with the experts the PC learned, a chat ran at 17.8 tok/s. From 2.0.5 the setup ranks the profile by what its drafter measurement routed, so the first start begins with the experts the model uses.

GSQ-RCO IQ2_XS is run here as Strata's tools pack it, with their expert profile and MTP layer; Unsloth's UD-IQ2_XS is 76 GB with 39.4 GB of experts. Each arm ran once, so these numbers are rough. In 2.0.2 a pack whose experts the RAM can't hold reads them in tiers, VRAM, then RAM, then the SSD, instead of loading them all; the card leaves room for the drafter; and DFlash 2 reads the layer Qwen3.8's drafter was trained on ([CHANGELOG.md](../../CHANGELOG.md)).

With the engine of 23 December 2026:

**What is measured.** On the 8 GB laptop of the guides, 2026-12-23, against llama.cpp b13654 with its own expert cache, tuned by its `moe-cache-tune.py`. A 32K context, 200 greedy tokens an answer, the engines taking turns, unsloth's `UD-Q4_K_XL` of each model, in tok/s:

| | Mantissa | llama.cpp, tuned |
|---|---:|---:|
| **Gemma 4 26B-A4B**, its MTP drafter in both: code / thinking / after an 8,000-token prompt | **80** / **94** / **72** | 64 / 74 / 59 |
| Reading that prompt | **2,678** | 1,328 |
| **GLM-4.7-Flash**, no drafter in either: code / prose / thinking / after an 8,000-token prompt | **49** / **50** / **49** / **46** | 35 / 38 / 36 / 35 |
| Reading that prompt | **1,206** | 1,038 |

Gemma's rows are medians of 3 runs, GLM's means of 2; Mantissa was ahead in every pair of runs. Speeds move by 10-18% from one session to the next, so compare only within the table.

## docs/MODELS.md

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
| `qwen4-35b-gyro-m-fast` | AgentionAI Gyro-M-fast (measured below; offered, not recommended yet): TQ2_T experts, 2.1 bits a weight | 22.9 GB | 8.0 GiB |
| `qwen4-35b-gyro-l-fast` | AgentionAI Gyro-L-fast (measured below; offered, not recommended yet): TQP6 experts, TQP7 down, 3.1-3.6 bits a weight | 27.6 GB | 12.3 GiB |
| `qwen4-35b` | **UD-Q4_K_S** (measured below): IQ4_XS / Q4_K experts, Q5_K down | 34.2 GB | 18.0 GiB |
| `qwen4-35b-q5_k_m` | UD-Q5_K_M (offered, never recommended; on the RTX 5060 8 GB runner with 63 GB of RAM and DFlash 2: decode 21.0 tok/s, prefill 301 / 576 tok/s at 2K / 8K): Q5_K experts, the n-gram table the Q4 quants share | 38.5 GB | ~22 GiB |

**AgentionAI's Gyro** (`qwen4-35b-gyro-m-fast`, `qwen4-35b-gyro-l-fast`). [Their
GGUFs](https://huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF) keep the experts trellis-coded: each group of four
weights (Gyro-M) or two (Gyro-L) is looked up in a fixed codebook by 15 bits of the block. The experts' rows are stored
rotated by a Hadamard transform, so the engine rotates each expert's input the same way. The files run as they are
downloaded, with unsloth's n-gram table as their second file. The repo's other two files keep the dense weights in Q8_0,
0.8 GB more; AgentionAI measures the "fast" ones listed here 18-23% faster to decode, and a little further
from the full model. Pictures: the setup writes a small copy of the file's header for the image encoder, whose
llama.cpp doesn't know the trellis types (`tools/vision_vocab.py`).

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
This comparison ran with an earlier engine; today's speeds, with DFlash 2, are in [the full guide](../../docs/models/qwen4-35b-a3b.md#benchmarks):

| | GSQ-RCO IQ3_XXS | UD-IQ4_XS |
| --- | ---: | ---: |
| Decode, 65 / 2.2K / 5.5K-token prompt (tok/s) | 58.7 / 67.7 / 69.9 | 56.3 / 68.4 / 68.1 |
| Decode, writing code (tok/s) | 87.6 | 84.4 |
| Prompt reading, 2.2K / 5.5K (tok/s) | 1,126 / 1,462 | 979 / 1,342 |
| Experts in the VRAM cache / found there | 3,053 / 79-88% | 1,780 / 66-80% |

Decode is the same within the laptop's run-to-run spread; prompts are read 9-15% faster and 4 GB more RAM stays free.
Its token embedding takes 970 MiB of mapped host memory (UD-IQ4_XS's Q5_K one: 333 MiB).

All run on NVIDIA from Volta (V100) on, Linux and Windows, made for one 8 GB GPU; with it, the RAM they need is about
the experts plus 13 GiB. 6 GB GPUs work too (measured on 8 GB acting as 6, UD-Q4_K_S: decode 41-48 tok/s against
54-59, prompts ~800 tok/s against ~1,150-1,600). On 4 GB none starts, whatever the quant: the engine's own weights
take the VRAM; the setup stops there and points to Inkling 2 Mini, which runs on 4 GB. The tensor types of every file, layer by layer, are in
[bench/qwen4-quants.md](../qwen4-quants.md).

- **Measured** on an RTX 5070 Laptop 8 GB with a Core Ultra 9 285H and 32 GB of RAM, Mantissa 2.1.0 on 2026-12-20,
  every start warm: with GSQ-RCO IQ3_XXS and DFlash 2, 115 tok/s writing code and 72-94 on chat, prompts of 2.5K to
  21K tokens read at 2,155-2,996 tok/s. Before 2.0.1, with a single drafter: UD-IQ4_XS and DFlash 2, 78-87 tok/s
  writing code and 57-67 on mixed prompts; UD-Q4_K_S and the MTP drafter, 54-62 tok/s. Against other engines in
  [the Qwen4 guide](../../docs/models/qwen4-35b-a3b.md#against-llamacpp). The other quants are not measured on 8 GB yet.

The engine picks its settings at load (`IK2_AUTO`), so a model file and a context size are all it needs. The full guide, with the speeds measured from 4 to 24 GB: [models/inkling-2-mini.md](../../docs/models/inkling-2-mini.md); on a 24 GB card:
[INKLING2-MINI.md](../../docs/INKLING2-MINI.md).

| Files | Size | Runs on |
| --- | --- | --- |
| [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) (NVFP4 experts, layers 0-39) | 330 GiB; the experts ~323 GiB of pinned RAM | NVIDIA, Ampere on (CUDA), Linux; one or two GPUs. Run on H200 (35 tok/s) and RTX PRO 6000 (22; two: 42) |
| unsloth's UD-Q3_K_XL (IQ3_XXS / IQ4_XS experts) | 266 GiB; ~260 GiB of pinned RAM | the same; H200: 44.6 tok/s |

## docs/INKLING2-MINI.md

**Check that every expert stays in VRAM.** The VRAM column is with nothing else on the card. If another program
holds some of it, the configs above may not fit, and then the experts stay in host memory and decode runs at 50
to 80 tok/s instead of 125. The engine says so when it starts, and the server prints the line:

| Setting | What it does |
|---|---|
| `IK2_BATCH_PREFILL=1` | Experts of a prompt chunk handled in batches: about 6% faster prefill |

**Keeping conversations in host RAM (`IK2_SLOT_KEEP`).** On the default `--parallel 1` path, `IK2_SLOT_KEEP` (default `8`, `0` to turn off) parks a displaced conversation of 2,048+ tokens in host RAM before another request (for example an agent's side summary, sub-agent, or image caption) overwrites VRAM. It saves the global KV rows, sliding windows, conv histories, and drafter context (`IK2_SLOT_RAM_GB` caps memory; default is half of free RAM above a 4 GiB reserve). When the original conversation comes back, its prefix is copied back instead of re-prefilled: on an RTX 4090, a 54.5K-token chat takes 1.15 GiB of RAM and restores in ~70 ms (turn in 0.5 to 0.7 s against 12.6 s to re-read the prompt) with identical greedy tokens and full drafter speed.

One RTX 3090 (GPU 3 of 4, the others idle) at a 300 W power limit, driver 610.43, the `gpu-unlock` kernel module loaded, AMD EPYC 7642, Ubuntu 22.04. Unsloth `UD-Q4_K_XL`, FP8 KV, context 344,064, greedy. Each row is a cold start: the prompt is read from scratch, then the engine generates.

| Prompt, tokens | Prefill, tok/s | Decode after it, tok/s |
|---:|---:|---:|
| 47 | 187 | 128.7 |
| 4,096 | 2,742 | 124.2 |
| 63,981 (a real document) | 2,361 | 105.6 |
| 127,910 (a real document) | 2,079 | 90.6 |
| 340,000 | 1,473 | 62.3 |

The command behind every row:

Through the HTTP server, one client, no drafter: a new story 129.5 tok/s, new Python code at temperature 0.7 127.2 tok/s. A chat turn of 12 new tokens is read in 56 ms.

With the drafter (context 262,144, `IK2_DRAFT_CTX=65536`, the same card), against plain decode on the same build:

| Text | Prompt, tokens | Plain, tok/s | Drafter, tok/s | Tokens per window | Plain tokens left |
|---|---:|---:|---:|---:|---:|
| Prose | 42 | 126.0 | 131.1 | 2.63 | 241 of 383 |
| New code | 51 | 125.5 | 148.7 | 2.93 | 99 |
| Editing a document | 512 | 123.7 | 211.6 | 4.36 | 17 |
| Copying code | 512 | 124.0 | 188.1 | 3.71 | 1 |
| A real document | 63,981 | 103.6 | 124.8 | 3.27 | 49 |

Through the server new code runs at 182 to 207 tok/s greedy and about 205 at temperature 0.7. A coding agent (DeepSeek Harness) writing a 3-file landing page wrote its files at 150 to 167 tok/s.

With `--parallel 4` through the server (262,144 context, FP8 KV, no drafter), 4 concurrent 300-token prompts decode at ~205 tok/s aggregate against ~120 tok/s solo. On a batch of 96 GSM8K prompts end-to-end (including uncached prefills), 4 concurrent requests finish in 239.6 s (127.7 tok/s) against 393.1 s (78.2 tok/s) with `--parallel 1`.

llama.cpp `b12590` with the Inkling 2 pull requests, same card and file: 57.0 tok/s decode and 1,052 tok/s prefill of 4,096 tokens; 65,536 tokens deep 42.7 and 630.

[`ik2-mini-8gb.json`](../../docs/inkling2-mini/ik2-mini-8gb.json) runs the same file on a card that holds a quarter of the experts. The experts stay in pinned host memory (14.7 GiB of RAM), the GPU keeps a 3.8 GiB cache of them, and the CPU computes each missing expert from host memory while the GPU runs the cached ones. Measured on a laptop with an RTX 5070 Laptop GPU (8 GB, PCIe 4.0 x8), a Ryzen 9 270 (AVX-512) and DDR5 that reads at 58 GB/s: 40 to 43 tok/s through the server on five chat prompts of 500 to 600 tokens, at a 16,384 token context. llama.cpp with its experts on the CPU gets 12.5 tok/s on the same laptop.

| Setting | What it does |
|---|---|
| `IK2_ROOM_MIB=auto` | The VRAM left free beside the cache at load: 256 MiB instead of 2 GiB. The cache then follows what the GPU has free (`IK2_VRAM_FOLLOW`, on by default): a monitor on the GPU takes more VRAM as windows open on it, and once the GPU is full Windows moves some of the engine's buffers into host memory, or all of it out of VRAM between requests, without a word (10 to 25 tok/s instead of 35 to 38 on an RTX 5070 Laptop with a 4K monitor on its HDMI port). The cache gives back VRAM to keep 400 MiB free and takes it again when the room comes back. Without that (`IK2_VRAM_FOLLOW=0`, or no NVML) `auto` leaves 384 MiB when a monitor is on the GPU. A number sets the margin itself |
| `IK2_LAZY_MAX=2`, `IK2_LAZY_PER=1` | At most 2 background copies in flight and 1 started per layer visit. The cache still follows the text: 84% hits against 49% with no copies |

The limits on that laptop: the CPU computes a miss at 37 to 41 GB/s of the 58 GB/s the RAM gives, and the GPU kernels of a token take about 15 ms. A longer context leaves less VRAM for the cache, so 32,768 tokens give about 36 tok/s and 65,536 about 32.

**Weights in flight.** The first tensor core kernel was slower than the scalar one: 100 tok/s against 118. A warp waits for a block's bytes before it asks for the next ones, so the speed of a kernel here is set by how many bytes are requested at once. With 8 warps on the same 16 rows, each taking its own stride of the row, the same code runs at 745 GB/s.

* **The drafter through the general prompt path.** A window of 5 cost 41 ms there (the expert groups built on the host, a sync per layer): code 66 tok/s. It needed the window path above.
* **Approximating the expert input with 2 int8 parts and DP4A.** 125 tok/s, but 71 of 96 on GSM8K against 73.

## docs/INKLING2.md

UD-Q4_K_XL, KV in FP16, the experts in pinned host memory, PCIe 5:

| | H200 (141 GB) | RTX PRO 6000 (96 GB) | 2x RTX PRO 6000, `IK2_EP=1` |
| --- | --- | --- | --- |
| Expert cache | ~114 GiB | ~67 GiB | one on each GPU |
| Decode | 35-36 tok/s (`IK2_CPU=1`: 36.2) | 22 tok/s | 42 tok/s |
| A 21.8k-token prompt, fresh | 5.9 s | 7.7-8.0 s | 7.25-7.8 s |
| A 105k-token prompt | 19.3 s | | |

(Two GPUs read a prompt hardly faster: nsys shows each idle over a third of the time, waiting on its copies - the
link is busy only 61% - with the host's per-layer work between them. Decode nearly doubles.)

UD-Q3_K_XL on the H200: decode 44.6 tok/s (its experts are smaller: fewer misses, more of them cached).

What did not help (kept out): prefetching two or three layers ahead, or before the routing round trip (both crowd
the cache: a 21.8k prompt on an RTX PRO 6000 went 8.05 -> 9.7 s); predicting the next layer's experts from this
layer's input (46% precise); tensor parallel experts (42.8 vs EP's 41.3 tok/s but slower prompts); the drafter (`--draft`: 2.4-2.7 tokens a step, but verifying 8 costs ~260 ms).

**Measured**, one RTX 3090 (24 GB, 300 W), UD-Q4_K_XL, tok/s:

| | llama.cpp b12590 | `mantissa-ik2`, FP16 cache | FP8 cache |
| --- | --- | --- | --- |
| A token, 47 tokens deep | 57 | 112 | 110 |
| 4,096 deep | | 106 | 107 |
| 65,536 deep | | 84 | 91 |
| 131,072 deep (context 262,144) | | | 81 |
| A prompt of 4,096 / 65,536 tokens | 1052 / - | 2526 / 2499 | 2504 / 2387 |
| Sampling at temperature 1 | | 110 | |

**Context.** The eight visits of the layers without a window keep 32 KB a token in FP16, 16 KB in FP8. With an FP8
cache every expert stays in VRAM up to `--max-context 352256` (text only; 22.3 GiB at 262,144), and 262,144 fits
beside the image encoder. Past that the engine falls back to the cache path (64 tok/s). An FP8 cache is as far
from the FP16 logits whichever kernels read it (KL 1.9e-3 on the tensor cores, 2.0e-3 scalar, over 199 forced
tokens; FP16 on the tensor cores 2.2e-5) - but any two FP8 runs part within a few tokens: a difference of 1e-5
flips codes of a 3-bit mantissa.

Whether a window pays depends on the text: the drafts are taken 1.8 tokens a step in prose, 3 in new code, 4.3 in a
document's edit. A controller decides each step (`SpecCtl`): a window of B's expected tokens, (1 - a^B) / (1 - a)
with a the recent acceptance, over its measured time, against a plain token's; after 8 plain tokens it drafts once
to look again. One RTX 3090, greedy, against plain decode: prose 131 / 127 tok/s, new code 162 / 126, an edit 213 /
124; through the server new code 207 tok/s, at temperature 0.7 209. The drafter's context: its windowed layers a
ring of 2048 rows, the layer without a window the whole context in FP16 (`IK2_DRAFT_CTX` caps it: a 64K document
continues at 3.07 tokens a step with the whole context, 2.24 with the last 16K).

## docs/SETTINGS.md

| Flag | Default | What it does |
| --- | --- | --- |
| `--kv q4_0` | past 20K on 8 GB | the KV cache in 4 bits after a Hadamard rotation, all in VRAM. Measured on the 8 GB laptop at 120K against INT8 streamed: the same decode speed, prompts 9-13% slower (fewer expert slots), over 1 GB of RAM left free instead of under 100 MB, and the same needle-in-a-haystack score (12/12, needles at 5-95% of the context) |
| `--kv nvfp4` | the 4 bits on RTX 50 | the KV cache in NVFP4, the 4-bit format Qwen4 was trained for (vLLM serves it with `--kv-cache-dtype nvfp4`): every value an E2M1 code, an E4M3 scale every 16 values, no rotation; the same VRAM as `q4_0` and the same streaming. The GPU's FP4 instructions on the RTX 50 series (an engine built with CUDA 13), the same bits in software on the other cards. Where the setup goes 4-bit it writes `nvfp4` on the RTX 50 series, `q4_0` on the others. Measured on the 8 GB laptop at 32-128K against `q4_0`: needle-in-a-haystack 9/9 both, Italian errors 10.1 vs 9.4 per 1,000 words (within the noise), prompts 0-2% faster, decode the same. |
| `--expert-cache auto` | auto | the experts kept in VRAM: the free VRAM less the reserve. The rest are computed on the CPU from RAM (on the 8 GB laptop that decoded 69-70 tok/s against 65 when a share went over PCIe; `--pcie-frac N` sends one) |
| `--vram-reserve-mib N` | the setup writes 900 up to 7 GiB of VRAM, 700 up to 14.5 GiB, 1200 above (the engine alone: 700) | the VRAM left free beside the expert cache. On an 8 GB laptop 1200 decodes like 700, and a 128K prompt once ran the card out of memory with 700. On a 6 GB card 900 leaves ~160 more experts in VRAM (not measured yet). A new setup keeps a value set by hand, not the 1200 earlier setups wrote |
| `--prefill auto` | `auto` | `auto`: prompts read in the largest chunk the expert cache can lend its buffers (16384 down to 256, in steps of 256; about 10,500 on 8 GB with Qwen4 35B IQ3_XXS, where 2,048 at 1M tokens of context became 3,328; a prompt longer than the chunk is read in equal parts and lends only their buffers), so a small card's first prompt does not run out of memory; on 8 GB an 8192-token prompt read 27-31% faster than in chunks of 2048, and from 16 GB prompts read 15-20% faster, the same decode. A number: chunks of that many tokens |
| `MANTISSA_PLE_RAM` (environment) | auto | the n-gram table read into RAM, when the RAM left after the experts holds it with 6 GB to spare, on a thread of its own while the rows keep coming from the drive: each verify window then stops waiting for the drive (on a cloud A100 with a slow disk 1-6 ms a window). `0` never, `1` whenever the RAM can be allocated; Low memory (`MANTISSA_SPILL=1`) keeps it on the drive |
| `MANTISSA_PLE_OVERLAP` (environment) | 1 | a verify window starts while its n-gram rows are still being read, and waits for them only at layer 1, which uses them: the embedding and layer 0 hide the read; the same rows. On the A100 with the table on the drive, 16 GB: 129.0 / 150.0 tok/s instead of 121.9 / 139.0, 24 GB: 164.7 / 211.3 instead of 156.7 / 203.4. `0`: read before the window, as before |
| `MANTISSA_LOOKUP_ALONE` (environment) | 1 | with drafting off, prompt lookup drafts on its own, windows up to 8 tokens, without running the MTP drafter for a first guess each round; the same tokens, +3% on the A100 at 24 GB. `0`: as before |

**The language correction** (`"env": {"MANTISSA_LANGFIX": "<file>"}`, off by default: `./mantissa.sh --setup --langfix`
sets it, a setup again keeps it, `--no-langfix` takes it out). Qwen4-35B-A3B writes Chinese characters and English words into answers in other languages, in BF16 too
([QwenLM/Qwen4 #22](https://github.com/QwenLM/Qwen4/issues/22) for Italian). The engine applies yi-sudo's
[qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix) (Apache-2.0, ported after its
[Basalt port](https://github.com/yi-sudo/qwen4-langfix-basalt)): a linear probe on the head's input says which of 30
languages is being written, and the logits of the scripts that language practically never uses are lowered before any
sampling step, on every row the model checks. A translation asked for still works: the probe follows the text being
written. With `--langfix` the setup downloads the 30 MB file (pinned, sha256-checked) beside the models. Measured on
the 8 GB laptop (GSQ-RCO IQ3_XXS, Chinese, Japanese and Korean characters blocked, 213 Italian answers read blind) it
did not lower the errors (10.8 a thousand words against 9.2 with thinking high) and cost 8% of the speed, so it is off
unless asked for.

The first answer after the model loads used to be slower than the next ones: on Qwen4 the CUDA kernels load on first
use (`--cuda-loading lazy`) and each decode window's CUDA graph is captured the first time its size comes up (a
256-token story measured 50-53 tok/s on the first request, 54-55 once warm), and Inkling's expert cache started empty.
Two things now happen at load:

**The VRAM experts, a weight row once for several tokens.** In a decode window of several tokens an expert in VRAM is
often routed by more than one of them (on JSON, windows of 8 tokens, most of them). Its gate/up and down rows are now
read and decoded once for 4, 3 or 2 of those tokens at a time instead of once per token: each block's weights decoded
once and applied to every token's activations, the IQ3_XXS grid read from shared memory, and the groups of experts
shared by at most 24 rows of thread blocks (`MANTISSA_HIT_GY=n` sets the 24, 0 for one row per group). The sums are the
same bits. On an RTX 5070 Laptop (Qwen4 35B IQ3_XXS, JSON) the VRAM experts take 10.4 ms a window instead of 14.8; the
tokens a second gain less (+1.6%), because the GPU then waits on the CPU's experts. `MANTISSA_HIT_MULTI=0` keeps one
token at a time (an A/B arm). A down row of 16 calls (n_ff 512 of an i-quant) takes two a warp instead of leaving
half of its warp idle (`MANTISSA_DOWN_H16=0`: a warp a row), and the swiglu and the q8_1 quantize between gate/up and
down are one kernel over the entries the window uses (`MANTISSA_EXPERT_FUSE=0`: two, over every possible entry); the
same bits either way.

**The window's size after slow rounds.** DFlash 2's window takes the size that commits the most tokens a millisecond by
each size's measured round time. A round's time moves with the experts it reads, not only with its size, so a few slow
rounds of 8 rows could price 8 rows out, and a size not chosen is not measured again: on JSON with UD-IQ4_XS, 7 rows
stayed for 189 rounds where 8 commit 12% more a millisecond. A size not measured for 32 rounds is now tried again
(while its drafts likely hold), its round replacing its old figure. `MANTISSA_WINDOW_RECHECK=n` sets the 32
(0: 256, as before). Each size's figure is the lower median of its last 8 rounds, and the round that captures a
size's graph does not count: a round's time has a long tail that does not depend on its size (JSON, IQ3_XXS: 8 rows
52 ms at the median, 113 at p90), and a running mean carried the stalls into the figure of the size chosen most while
a size probed a few times kept its quiet rounds; 8 rows' capture (283 ms) and a cold round (305) kept 5 and 6 rows for
37 rounds (`MANTISSA_WINDOW_ROBUST=0`: the running mean, the capture counted, as before). `MANTISSA_WINDOW_TRACE=1` writes each window's choice to stderr (`WT` lines).

**The PCIe share of a short prompt.** A message of up to 64 tokens (`--short-read`) is read a window of 7 or 8 tokens at a
time. Without `--pcie-frac` the engine times these windows with 35% of the missing experts over PCIe and with the answer's
share, and reads the next ones the faster way: seven messages of about 60 tokens in 412 ms on average with the MTP, 453
before, and in 394 with DFlash 2, 428 before.

**The PCIe share (with `--pcie-frac N`).** Of a layer's experts missing from VRAM, a share goes over PCIe only on a
layer with 4 or more of them (as Basalt does; `MANTISSA_PCIE_MIN_MISS=n` sets the 4), the ones with the most rows first
(`MANTISSA_PCIE_BY_ROWS=0`: in routing order). `MANTISSA_PCIE_MODE=dma` moves them with the copy engine (the layer's
blobs in one call on CUDA 12.8 or newer, `MANTISSA_DMA_BATCH=0` one call each), `kernel` with a copy kernel;
`MANTISSA_PCIE_FRAC=x` sets the share when the config does not. On an RTX 50 with DFlash 2 the dense projections on
tensor cores (below) leave the GPU waiting for the CPU's experts, and a share of 0.55 with the copy kernel (scaled
down on a link under 20 GB/s) pays where the CPU computes a missed expert slower than the link carries it: decoding
starts at 0, and every 48 windows (and 1 GB of rows) the CPU's speed over its expert rows (the `pool multi` line's
GB/s) is set against the link's probe; a light stretch reads slow (UD-IQ4_XS, chat: 16 GB/s once against 35-45), so
the share changes only when two such periods in a row agree, at most 4 times. It is taken when the CPU's best period without it
is under 1.15x the link's speed (a period slowed by something else, such as Windows paging the experts out with the
RAM full, does not turn it on: UD-IQ4_XS read 8-24 GB/s on a laptop at 99% RAM) and kept under 1.3x (the reading falls with the CPU's load: IQ3_XXS reads 23 GB/s at 0, 17-22 with the share). On the laptop the IQ3_XXS pack's rows run at 18-21 GB/s against 21-25 (the share: JSON 142 -> 170
tok/s, prose and chat even), the UD-IQ4_XS pack's at 43-46 (the share: JSON 150 -> 131), so the first takes it and
the second does not (`MANTISSA_PCIE_AUTO=0`: the share at once). The copy kernel runs on a stream of its own beside
the layer's VRAM experts, with 1 block a multiprocessor (`MANTISSA_PCIE_SIDE_BLOCKS=n`), so the link and VRAM work
at once: on the laptop (JSON, IQ3_XXS) 38.9 -> 36.3 ms a window; more blocks take SMs from the VRAM experts
(`MANTISSA_PCIE_SIDE=0`: the copy after the VRAM experts, as before); the same bits. Elsewhere it stays off (without the tensor cores, at
0.55: JSON +4.8%, conversation -6%); `MANTISSA_PCIE_FRAC_NATIVE=x` sets the default share.

**The drafter beside the verify.** On the 8 GB laptop (Qwen4 35B GSQ-RCO IQ3_XXS, DFlash 2) the drafter took 9-16%
of a verify window, after the verify. Its window attention now runs a block for each run of 64 keys, read once for
all the query rows and heads that share it, instead of a block for each row and head that read every key again: 4.4
-> 3.4 ms of drafter a window; the same sums to float rounding (the `dflash2_attn_parity` test checks it against a CPU
reference; `MANTISSA_DFLASH2_ATTN=0`: the kernel of before). The drafter's context is committed inside the window's
graph, on a stream of its own, as soon as its last tap is written (layer 36 of 40), as Basalt does, instead of after
the window, and the host then only books the rows that hold: commit and emit 0.72 -> 0.23 ms a window
(`MANTISSA_DFLASH2_EARLY=0`: after the window). Both together, 3 starts of 3 runs each, chat 65 / 2.5K / 6.7K and code:
72.2 / 95.0 / 96.5 / 113.1 tok/s against 70.3 / 89.6 / 89.1 / 114.2 without them; every start with them beat every
start without them at 2.5K and 6.7K, and the two overlap at 65 and on code. The answer is the same.

**RTX 50: the dense projections on int8 tensor cores (on by default on an RTX 50).** A decode window's GDN qkv, z and
output projections, QSA q and output projections and the output head run with Basalt's dense kernels (MIT):
each 32-value block's integer dot for 16 rows and 8 tokens in one `mma.sync`, the weights staged in shared memory by
bulk copies. Compute capability 9.0 or newer (on consumer cards the RTX 50 series); Q4_K, Q5_K, Q6_K, Q3_K, Q8_0,
IQ4_XS and IQ3_S weights, the others keep the mat-vec. The same terms as the mat-vec added in another order, so the
logits agree to a float rounding, not in bits, so a greedy answer can take another path (the laptop's JSON test
puts a newline after its opening bracket, then writes the same items). On the laptop the projections take 3.1 ms less a window and the head 1.7 ms less. On by
default on compute capability 12.x (the RTX 50, where it was measured); `MANTISSA_DENSE_TC=1` takes it on 9.0 and
newer, `=0` turns it off. `MANTISSA_DENSE_TC_MASK` picks the projections (1 GDN qkv, 2 GDN z, 4 GDN out, 8 QSA q, 16
QSA out, 64 the output head; default 95, all).

**The hyper-connection weights** (`hc_*`, 240 small matrices) are read straight from the GGUF's Q8_0 blocks instead
of the pack's BF16 copy: about 320 MB of VRAM goes to the expert cache instead (on the 8 GB laptop 1354 slots instead
of 1187, and +5-6 tok/s decode in the field tests). Answers can differ slightly from the BF16 copy, because they use
the file's exact values. `MANTISSA_HC_NATIVE=0` goes back to the BF16 copy.
In a decode window the read's norm takes a block per token and stream instead of one per token (a window's 8 blocks
left most of the GPU idle), and its down step copies the next activation tile in while it uses this one; the same
bits. `MANTISSA_HC_NORM_SPLIT=0` keeps a block per token, `MANTISSA_HC_DOWN_DB=0` one tile at a time.
Each weight chunk is turned into floats once for all the window's tokens (a byte permute and an add, not an I2F), the
activations sit in shared memory without bank conflicts, the up step keeps its activations in registers and reduces
the window's sums together, and both steps are built once a window size so a chunk's dots run side by side: on the
laptop (IQ3_XXS, JSON) down + up went from 5.4 to 4.5 ms a round, the same bits. `MANTISSA_HC_UP_REG=0` brings back
the up step of shared-memory reads, `MANTISSA_HC_STATIC_T=0` the window size read at run time.
Three more kernels for the same read issue a block's loads together instead of a row at a time, and write the same
bits: `MANTISSA_HC_DOWN_QS` splits each down row's chunks over a block's warps (1, 2 or 4 rows a block, 0 the tiles
above), `MANTISSA_HC_UP_PF` loads 4, 8 or 16 rows of the up step ahead of their sums (0 the up step above), and
`MANTISSA_HC_NORM_REG=1` keeps the norm's products in registers. The first two take one value, or eight separated by
commas, one a window size. All three are on for Qwen4 35B-A3B (2 rows a block up to 2 tokens, then 4; 8 rows ahead;
the norm in registers); `MANTISSA_HC_DOWN_QS=0 MANTISSA_HC_UP_PF=0 MANTISSA_HC_NORM_REG=0` brings back the kernels of
before. `fused_gr_bench` (a test target) times every choice on the card, checks the bits, and prints the fastest as
these variables.

**Reading a prompt: the dense projections on int8 tensor cores, and fewer bytes a token.** The GDN qkv, gate and
output projections and the QSA q and output projections of a prompt chunk run on llama.cpp's MMQ kernels (MIT) from the
GGUF's own blocks: the chunk's 16-bit rows quantized once to q8_1, a product per weight. The keys and values (BF16) and
the shared expert keep cuBLAS, and the hyper-connection products too (on MMQ they were 78 ms slower at 21K). Like the
decode window's tensor cores above, the logits move by a rounding, not further from llama.cpp: against it with an F16
K / V cache, Mantissa with its NVFP4 cache, the mean KLD is 0.0309 against 0.0311 with the FP16 projections, the same
top-1 (92.95 against 92.98 %), the prompt-read part 0.024-0.040 a text against 0.023-0.040 (`tools/kld_vs_llama.py
--kv config`; with a q4_0 cache, 0.0285 against 0.0271). `MANTISSA_PF_DENSE_MMQ=0` keeps
the FP16 projections, which give the bits of before. The chunk's buffers take about 255 KB a token instead of 450:
where Strata's fused kernels read every streamed chunk's experts, MMQ's q8_1 rows and FP32 intermediate are sized only
for a chunk under 2,048 tokens (`MANTISSA_PREFILL_FUSED_BUFS=0` sizes them for every chunk), the FP16 layer (IQ1_M)
gathers one expert's rows at a time, and the hyper-connection read's intermediate sits in the region the halves share.
`--prefill auto` then picks the largest chunk on a 256-token grid up to 16384 (`MANTISSA_PREFILL_GRID=0`: only 8192,
6144, 4096 and their halves; `MANTISSA_PREFILL_AUTO_MAX=n` a lower cap). On the RTX 5070 Laptop (Qwen4 35B IQ3_XXS, 8 GB)
a 21,075-token prompt reads at 2,810-2,860 tok/s instead of 2,410-2,430 and a 6,152-token one at 2,410-2,460 instead of
2,110. Read in 2 chunks instead of 3 (`MANTISSA_PREFILL_LEND_PCT=93`) the 21K prompt was no faster: the expert products
saved 61 ms and the hyper-connection write lost 80.

**Reading a prompt: two queries a block in the attention.** With 8 query heads a KV head (Qwen4 35B-A3B) the NVFP4
prompt attention filled 8 of its tensor-core products' 16 rows; it now takes two neighbouring queries a block over the
union of their selected cells, which they mostly share, so all 16 rows are in use and a shared cell is read and decoded
once. Every query still sees exactly its own cells; only the order of its sums changes. On the RTX 5070 Laptop the
21,075-token prompt's attention went from 1,133 to 785 ms; against llama.cpp with an F16 K / V cache, with Mantissa's
NVFP4 cache, the prompt-read KLD is the same or lower on every text (long: 0.0246 against 0.0247).
`MANTISSA_PROMPT_ATTN_PAIR=0` keeps one query a block. `MANTISSA_PROMPT_ATTN_HILO=0`, off by default, drops the low half
of q and p: one product instead of two, at FP16 rounding. `qsa_prompt_attn_parity` checks the pairs with
`QSA_PARITY_HEADS=16`.

**Reading a prompt: the GDN convolution normalises q and k itself.** The q/k L2 norm runs in the convolution's kernel,
so the chunk's q and k are not read and written a second time: the same bits, 231 to 179 ms at 21K on the laptop.
`MANTISSA_GDN_CONV_L2=0` keeps the two kernels; `pf_hc_gdn_parity` checks both.

| Setting | Default | What it does |
| --- | --- | --- |
| `--prompt-chunk N` | `-1`: the largest that fits, at most 4096 | a prompt without pictures is read in passes of up to N tokens. Each pass copies every expert a layer needs to the GPU once, so fewer passes copy less: on an RTX 5070 Laptop 8 GB, a 26B-A4B model in UD-Q4_K_XL read 6,900 tokens at 946 tok/s in passes of 4096 (29 GiB copied), 823 in passes of 2048 (54 GiB). The pass's buffers are lent by the expert cache's last slots while it runs (235 of 547 there), so the cache keeps its size for the decode; `-1` takes the largest of 4096, 3072, 2048 ... that leaves two layers of experts in the cache. Not with `--attn-blocks`, MLA models, a model whose attention takes the shared GQA block or `--dump`. `0`: passes of `--chunk` |
| `MANTISSA_G4_BIG_PREFETCH` | on | in a pass bigger than `--chunk`, the next layer's experts are copied while this layer's run (2.6% faster on a 6,900-token prompt with 2.0.2). `0`: off |

| Variable | Default | What it does |
| --- | --- | --- |
| `IK2_WARM` | the server sets it to `<config>.experts-learned.bin` | a profile of how often each expert is picked (written by `IK2_POP_OUT=FILE` over some prompts, or by `IK2_WARM_SAVE`): the cache filled with the most picked at load, and the prompts' prefetch seeded with the counts. The first requests then do not start from an empty cache (a 600-token first request 7.0 -> 4.2 s on an H200) |
| `IK2_EP` | off | `1` with `--gpus 2`: expert parallel - each layer's experts dealt to both GPUs by how often they are picked, each GPU its own cache and link; attention and the KV cache on GPU 0. Decode 22 -> 42 tok/s on two RTX PRO 6000s. Off, `--gpus 2` splits the layers |
| `IK2_CPU` | off | `1`: in decode, a missing NVFP4 expert computed on the CPU (AVX-512) when that is sooner than its copy over PCIe (H200 node, with `IK2_CPU_LAZY=0`: 34.5 -> 36.2 tok/s); one GPU only. `IK2_CPU_LAZY=0`: such an expert is not copied into the cache afterwards either (the link carries less) |
| `IK2_KV_GROW` | on where `IK2_VRAM_FOLLOW` is, past an 8K context | `0`: every full layer's KV rows get their memory at load, as before. On, each full visit's K and V is a reserved range of addresses with memory under its first 8,192 rows; the next rows get theirs as the conversation reaches them (4,096 at least, 1,024 ahead of the write; at a request's start for its whole prompt), the expert cache giving back what the GPU lacks for them. A short chat at 128K then reads its prompt as fast as at 64K (an RTX 5070 Laptop 8 GB: 5.6K tokens in 7–8 s instead of 15–19, 40K in 49 s instead of 112). Rows once backed stay backed until the engine ends. |
| `IK2_AUTO` | on | plug and play: where every expert, the dense weights and the K / V cache at the context fit in VRAM only with an FP8 K / V cache, the engine sets `IK2_KV=fp8` alone (NVIDIA L4, 24 GB, at 131K); where every expert fits, a looped model (Inkling-2-Mini) also gets `--chunk 4096` if its scratch fits beside them (a lent chunk would take resident experts' room: the L4 read 5,500 tokens at 1,138-1,424 tok/s in lent chunks, 1,783 at 4096); where they do not fit even so (Inkling-2-Mini on 8, 12 or 16 GB), it sets `IK2_DENSE=q8`, `IK2_ROOM_MIB=auto`, `IK2_GATE_TILE=64`, `--chunk 512`, `IK2_KV=fp8` where an FP16 K / V cache at the context would take over a quarter of the free VRAM, and `IK2_LEND_CHUNK=1024` where the GPU has less free than the dense weights and three layers of the biggest experts, `IK2_LEND_CHUNK=8192` where it has the dense weights and 5.8 such layers free or more (an NVIDIA L4 with 7.24 GiB free: 5,500 / 12,000 / 37,000 tokens at 1,392 / 1,502 / 1,199 tok/s instead of 921 / 1,332 / 1,182, decode 3-9% slower; with 6.24 GiB the bigger rings left too little to lend) (a 4 GB card: the sliding layers' rings sized for 4,096-token chunks took ~280 MiB of its cache; for 1,024, ~40 MiB more than for 512); where the CPU has the lane's kernels also the CPU lane: `IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1`, with `IK2_UP_MS=5` where the host -> GPU link measures under 40 GB/s (RTX 5070 Laptop: 21.6 tok/s without the lane, 34 with it), and off Windows `IK2_KV_GROW=1` with `IK2_VRAM_FOLLOW=1` and `IK2_FOLLOW_FREE_MIB=256` (Windows' defaults but 256 MiB kept free, not 400; the rows past 8K get their memory from the cache, so without the follower a 32K prompt died on an 8-16 GB card). On the cache path, on a hybrid CPU with cores outside its L3 (a Core Ultra), `--threads` the L3's cores less four, 8 at least: 9 CPU lane threads instead of 7 on a Core Ultra 9 285H, 36.6 tok/s instead of 33.8 after a 5,500-token prompt, the same tokens, with the PC as responsive. Everywhere: `--threads` the physical cores where there are fewer than 8, `IK2_BATCH_PREFILL=1`, `IK2_Q8_UNROLL=1`. Each only where it was left unset (one set by hand wins); the start prints what it set. `0`: none of them |
| `IK2_LEND_CHUNK` | 4096 | a looped model's long prompt (Inkling-2-Mini) runs in chunks of up to this many tokens, their scratch lent by the expert cache for the prompt; the passes even (5,500 tokens: 2 of 2,750). Every expert not in VRAM streams in once a chunk, so fewer chunks copy less: on an RTX 5070 Laptop 8 GB at 131K, 522 tok/s at 2048, 700 at 4096 (52.7 GiB copied instead of 77.8). The sliding layers' rings are sized for it at load: 4096 takes 37 of the decode cache's 763 slots, 8192 took 112 and the chunk no longer fit. Plug and play sets 8192 where the GPU has the dense weights and 5.8 layers of the biggest experts free (`IK2_AUTO`). The pool that lends the biggest chunk lends it, keeping two layers' slots and 80 for the prefetch; where no pool can, one layer's and 16 (the prompt then without the prefetch, which such a pool runs without anyway): an NVIDIA L4 as a 6 GB card lent nothing before and read 5,500 tokens in 11 passes of 512 (259 GiB copied, 201 tok/s). `0`: off. Where the budget cannot give each pool a layer's experts even merged (a 4 GB card: Inkling-2-Mini's 128 experts of 8.1 MiB are 1,033 MiB), the pools go down to 32 slots and a prompt's layer runs its experts in groups that fit, a token's misses on the CPU lane: an RTX 5070 Laptop as a 4 GB card (3.62 GiB free, 96 + 32 slots) read 5,500 tokens at 255 tok/s and wrote 22 tok/s, where the engine stopped before ("--cache-gb too small") |
| `IK2_GROUP_ALWAYS` | on | a prompt's layer whose pool holds its experts but not two layers' (no prefetch: `prefetch_layer` needs two layers' slots and 16) also runs them in groups as `IK2_GROUP_PP` does, where that makes two groups of 8 or more. An NVIDIA L4 with 5.6 GiB free (181 slots kept beside a lent chunk) read 5,500 tokens at 772 tok/s in one group, 919 in groups (5.8 GiB: 781 -> 919), the same chunks and bytes copied, the logits equal to the bit. The same sums in the same order. `0`: one group where the pool holds the layer's experts |
| `IK2_HOST` | pinned; `mmap` when every expert stays in VRAM | `mmap`: the experts read through the page cache instead of pinned (for a host without the RAM: unusably slow from network storage, 0.34 tok/s). With every expert in VRAM they are copied there straight from the mapped files and no pinned copy is kept (Inkling-2-Mini loads in 3 s from the page cache) |
| `IK2_ATTN_MMA` | `1` | a token's attention on the tensor cores, a warp straight from the KV cache (65,536 tokens deep on an RTX 3090: 63 -> 77 tok/s with an FP16 cache, 53 -> 84 with FP8). `0`: the scalar kernels; `2`: the layers without a window only |
| `IK2_EXPERT_MMA`, `IK2_EXPERT_MMA_SPLIT`, `IK2_EXPERT_MMA_SPLIT_DOWN` | `1`, `8`, `4` | a token's NVFP4 experts on the tensor cores straight from their blocks (resident path): the gate / up input as two FP16 limbs in two columns, a code times its scale exact in FP16, FP32 sums. A group of 16 rows is a block of `SPLIT` warps, each a stride of the 64-value blocks (the weights in flight). One RTX 3090, Inkling-2-Mini: 121 -> 127 tok/s. `0`: the scalar kernels (also what Q8_0 experts take) |
| `IK2_SLOT_KEEP` | `8` | `--serve` (one request at a time): a conversation another request would throw away (an agent's side call: a summary, a sub-task, a picture's description) is kept in host RAM first - the full layers' KV before its last prompt's end, that point's conv histories and sliding windows, the drafter's context - and a later request that goes on from it gets it back in a copy instead of reading its prompt again (one RTX 4090, Inkling-2-Mini with the drafter: 54.5k tokens are 1.15 GiB, parked in 0.1-0.4 s and back in 0.07 s against 12 s read again; the answers the same). Conversations of 2048 tokens or more; at most this many, the least recently used given up first. `0`: off |
| `IK2_RG_SLOTS` | 96 tokens' picks | with every expert in VRAM, a prompt of up to this many slots (tokens x picks) has its experts read by groups - an expert's blocks once for up to 8 of its tokens - instead of decoded to FP16 for a GEMM (a chat turn of 12 new tokens 118 -> 56 ms). `0`: never |
| `IK2_CAND` | on | sampling takes the largest logits found on the device (a thousand and a few more) instead of the vocabulary's logits every token (100 -> 110 tok/s at temperature 1; the same tokens for the same seed). `0`: the logits |

## docs/TROUBLESHOOTING.md

What to expect: on an 8 GB RTX 5070 Laptop with 32 GB of RAM, Qwen4-35B-A3B GSQ-RCO IQ3_XXS writes code at about
113 tok/s and chats at 72-97 tok/s. Code is always the fastest, because the drafter guesses more of it right.
`./mantissa.sh --bench` (Windows: `START-MANTISSA.bat --bench`) runs a standard test you can compare with the
[README's numbers](../../README.md#speed-at-a-glance) and with other people's [speed reports](https://github.com/Rccrd12/mantissa/issues?q=label%3Aspeed-report).

| Likely cause | What to do |
| --- | --- |
| **16 GB of RAM.** Part of the experts is read from the SSD as the answer needs them. | Expected: Qwen4 GSQ-RCO IQ3_XXS decodes 33-38 tok/s in a conversation there. Keep the model on an NVMe SSD, not a hard disk or a USB drive. [The numbers](../../docs/models/qwen4-35b-a3b.md#when-the-ram-is-short) |
| **A long conversation.** Each token reads the whole context. | Expected: Qwen4 UD-IQ4_XS decodes 50-54 tok/s at 120K tokens. Start a new chat for a new task. |
| **Drafting off.** | Set **Drafting** to Auto on the Models page. Without it the model writes one token at a time. |

## The drafters on Heretic, from docs/MODELS.md

On Heretic IQ4_XS they guess as many as on unsloth's UD-IQ4_XS (RTX 5060 8 GB, 2026-12-09, greedy, 256 tokens a
prompt; tokens a round, the drafter's tokens plus the model's own):

| Prompt | no drafter | MTP: Heretic / unsloth | DFlash 2: Heretic / unsloth | Heretic's own MTP layer |
| --- | --- | --- | --- | --- |
| code | 1.88 | 2.47 / 2.69 | 3.94 / 3.77 | 2.32 |
| math | 1.89 | 2.66 / 2.64 | 4.44 / 4.59 | 2.39 |
| chat | 1.57 | 1.80 / 1.83 | 1.90 / 1.77 | 1.66 |
| async code | 1.86 | 2.53 / 2.49 | 3.58 / 3.67 | 2.34 |

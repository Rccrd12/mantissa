# Running a 95B mixture-of-experts model on an 8 GB laptop GPU: Mistral 5 Nano in Mantissa

*Technical report, Mantissa project, December 2026. Work done 17-21 December 2026, released in Mantissa 2.1.0; code in
[PR #179](https://github.com/Rccrd12/mantissa/pull/179) and the commits cited below. To run the model, see the short
guide [models/mistral-5-nano.md](models/mistral-5-nano.md).*

## At a glance

Unsloth's `UD-IQ2_XXS` (26.76 GB), the file Mantissa downloads for Mistral 5 Nano, on an RTX 5070 Laptop (8 GB) with
32 GB of RAM, against llama.cpp on the same file and machine, greedy decoding.

**With the engine of 24 December** ([PR #220](https://github.com/Rccrd12/mantissa/pull/220)), whose prompt path is new,
against llama.cpp b13654 with its expert cache and the CPU share it does best with (0.95), no MTP, which slowed it by 26%.
Greedy answers, medians of 2 interleaved rounds:

| 24 December, tok/s | Mantissa, as the setup runs it | llama.cpp, tuned |
|---|---|---|
| Decode, code / prose / reasoning | **33** / **34** / **38** | 27 / 29 / 28 |
| Decode after an 8K prompt | **35** | 28 |
| Prefill, 8K tokens | **1,123** | 407 |

Both fill the RAM to its last few hundred MB, and llama.cpp's speed moves with it (section 6.5).

**On 23 December, with the engine before it,** we had measured against llama.cpp b13654 with its expert cache in VRAM
(`--moe-cache-fit`), which the first comparison left off. The two engines were close: Mantissa ahead on code and reasoning, with MTP; llama.cpp read
long prompts faster, and wrote faster after one when enough RAM was free. Medians of 3 interleaved rounds, 400 tokens
each; section 6.5 has every arm and the caveats.

| 23 December, tok/s | Mantissa, MTP (shipped default) | Mantissa, no MTP | llama.cpp, expert cache | llama.cpp, no expert cache |
|---|---|---|---|---|
| Decode, this report's code prompt | **30.3** | 26.1 | 26.3 | 25.6 |
| Decode, another code prompt | **32.2** | 29.2 | 27.7 | 28.9 |
| Decode, Italian prose | 30.9 | 30.9 | 30.9 | 29.3 |
| Decode, a reasoning question | **34.9** | 31.0 | 30.7 | 30.0 |
| Decode after an 8K prompt | 29.6 | 28.3 | **33.0** | 31.2 |
| Prefill, 8K tokens | 349 | 387 | **427** | 200 |

**The first comparison, 19-21 December, llama.cpp without its expert cache.** Kept as measured; it does not describe
llama.cpp at its best.

| | Mantissa | llama.cpp | Mantissa vs llama.cpp |
|---|---|---|---|
| Perplexity, wikitext-2, 15 windows of 512 (lower is better) | 9.35 | 9.36 ± 0.40 | same |
| Decode, code prompt, interleaved runs | 20.2-21.5 tok/s | 15.1-17.4 tok/s | **ahead in every run**, +28% between midpoints |
| Decode, code prompt, with MTP (shipped default) | 23.3-24.7 tok/s | not supported | +7-9% over no MTP |
| Prefill, 4K tokens | 318-343 tok/s | 112-114 tok/s; 101-107 with `-ub 2048` | **about 3×** |
| Prefill, 16K | 341-367 tok/s | 170-179; 283-285 with `-ub 2048` | +20-30% against its best |
| Prefill, 32K | 347 tok/s | 183-187; 321-330 with `-ub 2048` | +5-8% against its best |
| Decode after a 4K prompt | 29.4-29.8 tok/s | 27.0-28.6 tok/s | +3-10%, not interleaved |

Not yet measured on `UD-IQ2_XXS`, so from AtomicChat's `IQ2_XXS` (28.95 GB), the file of the first two days: prefill
at 64K, where llama.cpp led (363 against 324 tok/s), and retrieval in a long text, which failed at 32K in both engines
(section 6.4). On a machine where the file fits in RAM none of this has been measured (section 11).

## Abstract

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) is a 95B-parameter mixture-of-experts model with 7B active
parameters per token, 512 experts per layer, a Gated DeltaProduct recurrence and sparse attention driven by a lightning
indexer. We report on running it on a consumer laptop (RTX 5070 Laptop, 8 GB VRAM, 32 GB RAM), where even its 2-bit
quantizations (26.8-29 GB) do not fit in the RAM Windows leaves free. We built a dedicated engine in Mantissa that
keeps a learned cache of hot experts in VRAM, computes the rest on the CPU concurrently with the GPU, groups prompt
tokens by expert, and restricts attention to the positions the indexer selects. On Unsloth's `UD-IQ2_XXS`, against
llama.cpp without its expert cache, on the same file and machine, perplexity is the same (9.35 against 9.36), decode on a code prompt is faster in every
interleaved run (20.2-21.5 against 15.1-17.4 tok/s), prefill is faster up to 32K (about 3× at 4K, 5-8% at 32K against
llama.cpp's best batch size), and decode after a 4K prompt is 3-10% faster. Against a newer llama.cpp with that cache on, Mantissa is ahead only with
MTP, by about 15% on code, and llama.cpp read an 8K prompt about 20% faster (section 6.5), until the prompt path of 24
December, 2.8× llama.cpp's speed on the same prompt. MTP speculative decoding first lost on this hardware, because each drafted token selects its
own experts and the CPU computes most of them; drafting only when the head is at least 85% sure, and resting it when
it misses, turned that into a 7-9% gain on code. We also report what did not help, including a custom RAM tier that
loses to the OS page cache on an SSD whose throughput depends on read size rather than queue depth, and the
measurement pitfalls that misled us, since they apply to anyone benchmarking a model larger than their RAM.

## Contents

1. [Introduction](#1-introduction)
2. [Background: the model and the files](#2-background-the-model-and-the-files)
3. [Correctness](#3-correctness)
4. [System design](#4-system-design)
5. [Experimental setup](#5-experimental-setup)
6. [Results](#6-results)
7. [Where the time goes](#7-where-the-time-goes)
8. [MTP: from a loss to a small gain](#8-mtp-from-a-loss-to-a-small-gain)
9. [Negative results](#9-negative-results)
10. [Benchmarking pitfalls](#10-benchmarking-pitfalls)
11. [Limitations](#11-limitations)
12. [Future work](#12-future-work)
13. [Conclusion](#13-conclusion)
- [Appendix A. Every llama.cpp run](#appendix-a-every-llamacpp-run)
- [Appendix B. Timeline](#appendix-b-timeline)
- [Appendix C. Engine settings](#appendix-c-engine-settings)
- [Acknowledgements](#acknowledgements)

## 1. Introduction

Large sparse MoE models activate only a few billion parameters per token, which in principle makes them fast enough
for consumer hardware. In practice the total weights must still live somewhere. On a laptop with 8 GB of VRAM and
32 GB of RAM, a 27-29 GB file leaves the GPU holding a small fraction of the experts, the RAM holding most of the rest,
and the SSD serving what the RAM cannot. Speed then depends less on arithmetic than on where each expert is when a
token needs it.

Mistral 5 Nano makes this harder than most MoE models. It routes each token to 10 of 512 experts in each of 28 MoE
layers, touching about 1 GB of expert weights per token spread over many small, distinct pieces of the file. Its
architecture also shares almost nothing with the models Mantissa already supported.

This report describes:

1. an engine for the model, verified against a reference implementation and against llama.cpp (sections 3-4);
2. how a VRAM expert cache, a concurrent CPU lane, expert-grouped prefill and indexer-restricted attention perform
   against llama.cpp's CPU-expert offload (sections 5-6);
3. a profiling study of where time goes when the model does not fit in RAM, including the SSD's behaviour (section 7);
4. MTP speculative decoding on an offloaded MoE, which loses unless the drafting adapts (section 8);
5. negative results (section 9), benchmarking pitfalls (section 10), limitations (section 11) and future work
   (section 12).

The work started on AtomicChat's GGUFs, the only ones available on the first day; Unsloth's came out on the second and
are what Mantissa now uses. Sections that rest on AtomicChat's files say so. All numbers come from one laptop: we do
not claim they generalize to other machines, and section 11 discusses what likely does and does not transfer.

## 2. Background: the model and the files

| | Mistral 5 Nano |
|---|---|
| Parameters | 95B total, ~7B active per token |
| Layers | 40: 32 Gated DeltaProduct (recurrent) + 8 attention |
| Recurrence | DeltaProduct, 3 Householder steps per token; a fixed-size state instead of a KV cache |
| Attention | 16 heads of 256, a single K/V head (MQA), no RoPE, scale 1/16 |
| Context selection | a lightning indexer scores past positions and keeps the top 2,048 |
| MoE | 28 layers, 512 experts, top-10 routing, plus a shared expert |
| Expert space | a 768-wide latent: project down, run the experts, project up |
| Activation | squared ReLU with a tanh clamp |
| Residual | 3 streams (hyper-connections), mixed at every layer |
| MTP | a head of depth 3, not included in the GGUFs |
| Tokenizer | Tekken (`tekken-num3`) |
| Trained context | 1M tokens |

Compared with the Qwen-family engine Mantissa already had (Gated DeltaNet, GQA with RoPE, fewer and larger experts,
SwiGLU, one residual stream), nearly every component differs, so the model got its own engine, `mantissa-nemochonk`
(`src/nemochonk/`), behind the same server and app.

**Files.** Two sets of GGUFs follow the `nemochonk` architecture of llama.cpp
[PR 35028](https://github.com/ggml-org/llama.cpp/pull/35028):

- **AtomicChat's**, out first: `IQ2_XXS` (28.95 GB: experts in IQ2_XXS, ~2.06 bits per weight; dense parts in Q8_0,
  4.59 GB), `IQ2_S` (28.8 GB) and `MXFP4_MOE` (53.4 GB). No MTP head.
- **Unsloth's**, a day later: `UD-IQ2_XXS` (26.76 GB, experts mixed by layer from IQ1_S to IQ2_S) up to `UD-Q8_K_XL`
  (58 GB); `UD-Q4_K_XL` and up keep the experts in the original MXFP4. The MTP head comes as a GGUF of its own
  (`mtp-…-Q8_0.gguf`, 3.5 GB), and the image encoder, a 1.7B-parameter Pixtral (`mmproj-F16.gguf`, 3.3 GB), too. A few
  small matrices stay in F32 or BF16 (the indexer's projection, in some quants the recurrence's gates); the engine runs
  them as Q8_0, at no measurable cost in perplexity.

Of these, only the 2-bit files come close to fitting in 32 GB of RAM, and `UD-IQ2_XXS` is the one Mantissa downloads.

## 3. Correctness

1. The architecture was taken from vLLM's implementation and from llama.cpp PR 35028.
2. A Python reference forward pass, one operation at a time (`ref/nemochonk.py`), matches PR 35028 on a tiny model
   with random weights: logits equal within 1e-4 (`tests/nemochonk_ref_test.py`).
3. The CUDA engine was checked against the reference layer by layer.
4. The tokenizer matches llama.cpp token for token, and AtomicChat's and Unsloth's files tokenize identically.
5. Perplexity matches llama.cpp within the uncertainty on every GGUF tried (below).

**Perplexity, Unsloth's `UD-IQ2_XXS` against AtomicChat's `IQ2_XXS`.** llama.cpp b13506, same tokens in both
engines.

| GGUF | Wikitext-2, 15 windows of 512 | Bicycle text, 2 windows of 256 |
|---|---|---|
| Unsloth `UD-IQ2_XXS`, 26.76 GB | Mantissa 9.35, llama.cpp 9.36 ± 0.40 | 5.12, 5.16 ± 0.69 |
| AtomicChat `IQ2_XXS`, 28.95 GB | Mantissa 14.04, llama.cpp 14.06 ± 0.63 | 9.46-9.75, 9.74 ± 1.63 |

Unsloth's file is both smaller and much better: 9.36 against 14.06 on wikitext. With the CPU lane on, Mantissa's
perplexity moves about 1.5% between runs on the short text and 0.03% on wikitext; without it, it repeats exactly.

**AtomicChat's three files** (first day, llama.cpp PR 35028). Text: the first 512 tokens of a text about the
bicycle; Mantissa's first value is over 511 tokens, in brackets over 2 blocks of 128, the scheme `llama-perplexity`
uses with `n_ctx 256`.

| GGUF | Size | Mantissa | llama.cpp | Decode | Prefill |
|---|---|---|---|---|---|
| `MXFP4_MOE` | 53.4 GB | **3.53** (3.54) | **3.64** ± 0.43 | 6-7 tok/s, varied text | 10-12 tok/s |
| `IQ2_S` | 28.8 GB | 14.6 (17.37) | 17.30 ± 2.98 | 24-26 tok/s, but output loops | 66-72 tok/s |
| `IQ2_XXS` | 28.95 GB | 9.92 (9.52) | 9.76 ± 1.63 | 19.5-20.6 tok/s, code | 291-350 tok/s |

AtomicChat's `IQ2_S` produced looping reasoning in chat, while `MXFP4_MOE` answered the same prompt with a working
program. Both engines give `IQ2_S` the same poor perplexity, so the fault is in the file; AtomicChat's model card marks
it experimental.

## 4. System design

We describe each design choice next to what llama.cpp does with the same file, since llama.cpp is our only baseline.

### 4.1 Weight placement

**llama.cpp** (`-ngl 99 -ot exps=CPU` or `--n-cpu-moe 40`) puts the dense parts in VRAM and keeps **all experts in RAM,
computed on the CPU** for every decoded token, 280 expert evaluations per token. The file is memory-mapped; what does
not fit in RAM is paged in from the SSD by Windows.

**Mantissa** puts the dense parts in VRAM too, but:

- **requantizes them from Q8_0 to Q5_0 on load** (`NEMO_DENSE_Q=5`), from 4.59 to 3.34 GB (the output head stays
  Q8_0 unless `NEMO_DENSE_Q_HEAD=1`);
- turns all remaining VRAM into a **cache of frequently selected experts** (on AtomicChat's file 1,379 experts with
  Q5_0 dense weights, 671 with Q8_0; on `UD-IQ2_XXS` 1,387), admitted by selection frequency on a background thread
  (`NEMO_ADMIT_ASYNC`);
- computes the experts the cache misses on the CPU (the **lane**) **concurrently** with the GPU, which computes the
  cached ones; the two partial sums are then added.

### 4.2 The CPU lane

- IQ2_XXS and IQ3_XXS use ggml's dot products, called row by row at 1-2 tokens, 2.3× faster than our first kernels
  with identical results (a349583). IQ3_S and IQ2_XS use our own kernels (0.72 → 0.22 ms and 0.31 → 0.20 ms per call,
  088520d).
- A dedicated thread pool with dynamic work distribution, so P-cores take more rows than E-cores; no mutex (idle
  threads sleep on the work counter itself, e15c03f); threads **not pinned** to cores (section 7.1).
- The activation and the requantization of activations are fused into the up projection's tasks.
- Expert pages are requested from Windows ahead of use: as soon as the router picks them, and a guess for the next
  layer (`NEMO_GEN_PREFETCH`, `NEMO_GUESS`). Since 19 December the requests for a token's experts are spread over 4
  threads instead of one call (`NEMO_PF_THREADS`, b8eef68), 4-10% faster on code (section 6.1).

### 4.3 Prefill

llama.cpp at the default `-ub 512` computes prompt experts on the CPU too; at `-ub 2048` it copies experts to the GPU
for large batches.

Mantissa processes the prompt in passes of up to 8,192 tokens (`NEMO_BATCH`) and, in each layer, **groups the pass's
tokens by expert**: each expert crosses PCIe once per pass and runs on the GPU through llama.cpp's MMQ kernels for all
tokens that selected it, up to 8 experts a launch. Experts reach the GPU through a ring of pinned bounce
buffers filled by 8 threads while the GPU computes earlier ones, on a stream of their own, and the
next layers' experts are read ahead from disk (`NEMO_PREFETCH`) when the pass picks most of a layer's experts; a shorter
one asks only for its own picks.

- **A layer's router goes first**: the host has the picks, and reads and copies experts, while the
  GPU runs the layer's mixer.
- **A pass can be long** (`NEMO_BATCH`, up to 16,384): only the experts see all of it at once. The mixers and the dense
  products take it 512 tokens at a time (`NEMO_ROWS`), since their buffers need three times the VRAM a token.
- **Its buffers are lent by the expert cache**: they lie over the cache's last slots while the prompt is
  read, and the slots take the experts picked most once it ends, so they cost the answer nothing.
- The recurrence, the routers and the attention have kernels of their own for a prompt: the
  recurrence keeps its state in registers from one token to the next, and the attention's take 16 heads a block.

### 4.4 Decode, GPU side

- The 32 DeltaProduct layers run from a **CUDA graph** recorded once and replayed each token.
- All cached experts of a layer run in **one launch per matrix product**.
- Router outputs, latent activations and partial sums live in **mapped host memory**, so no explicit copies are issued
  (`NEMO_MAPPED`).
- **Attention is computed only over the 2,048 positions the indexer selects** (`NEMO_ATTN_IDX`, fae5f60). PR 35028,
  like our first version, scores the whole context and masks the rest. Three kernels implement it: one compacts the
  selected positions into a list (prefix sum with warp ballots; below 2,048 positions it takes all of them in order),
  two compute scores and outputs over that list. The top-k selects exactly 2,048 positions (radix select), so the
  compaction is exact. On short prompts the output is identical to full attention.
  The output kernel first gave each head one block walking 2,048 gathered V rows, 375 µs a call and 3 ms a token;
  it now spreads the work over the GPU in blocks of 64 positions by 8 heads (9ba8ad6).

### 4.5 Recurrent-state checkpoints

A recurrent state cannot be rewound like a KV cache. In chat, every new request diverges from the previous prompt a
few tokens before its end, because the template rewrites the last turn, so without help the whole conversation would
be recomputed. The engine keeps 8 snapshots of the state along the sequence (`NEMO_CKPT`) and resumes from the nearest
one: **0.4 s instead of 25 s** on a 2,000-token chat (6301f85).

### 4.6 A cache that forgets the prompt

The cache admits the experts picked most often. At first the counts summed the whole prompt, so after a 4K prompt the
prompt's experts outnumbered those of the answer, and an expert the answer needed never displaced one: 85 of a token's
280 experts ran on the GPU after a 4K prompt, against about 148 after a short one. The counts are now shifted right
once a prompt is read (`NEMO_FREQ_SHIFT=8`) and halved every 128 generated tokens (`NEMO_FREQ_HALF`), and a token may
admit 16 experts instead of 8 (`NEMO_ADMIT`). Section 6.3 gives the effect.

Until 23 December only the command line shifted the counts: `--serve`, which the app runs, skipped that step. Both do it
now, and a prompt under 4,096 tokens shifts them less, by log2(tokens / 16), so a short message doesn't wipe what the
conversation has taught the cache. Its own effect wasn't measured.

### 4.7 Pictures

Unsloth's repository carries the model's image encoder. `mantissa-vision`, built on llama.cpp's `mtmd`, reads it and
the engine puts its rows in place of the picture's `[IMG]` tokens, as llama.cpp does. It runs on the CPU, at up to
1,024 image tokens a picture, because the engine does not lend it GPU memory yet. We have not measured its speed or
quality in this report.

## 5. Experimental setup

| | |
|---|---|
| CPU | Intel Core Ultra 9 285H: 6 P-cores, 8 E-cores, 2 low-power E-cores |
| RAM | 32 GB (31.4 GB visible) |
| GPU | NVIDIA RTX 5070 Laptop, 8 GB |
| SSD | SK hynix PC801 2 TB NVMe, software BitLocker (XTS-AES 128), NTFS |
| OS | Windows, with the usual desktop apps open |
| Baseline, 17-18 Dec (AtomicChat's files) | llama.cpp PR 35028, commit 14e7c7a, `llama-completion` (`llama-bench` for the first day) |
| Baseline, from 19 Dec (Unsloth's files) | llama.cpp b13506 for perplexity (`-ngl 99 -ot exps=CPU -t 12`) |

**Workloads.**
- *Code prompt:* a short request for a program, 22-24 tokens in, 300 out, greedy. Every token selects different
  experts, so it exposes SSD traffic. This is our decode benchmark.
- *Prose prompt:* 31 tokens of Italian prose, used for MTP, where the head guesses worse than on code.
- *Long prompts:* 4K-64K tokens, for prefill and for decode after a long prompt. On the first two days a file
  repeated to length; it keeps selecting the same experts, which stay in RAM, so its decode numbers are optimistic
  (section 10).

**Protocol.** Greedy decoding, the Mantissa app closed. Decode speed on this machine varies from 9 to 18 tok/s across
runs of the same build depending on the OS page cache, so engine comparisons alternate runs and report all values or
medians, and say when they do not. llama.cpp used `-no-cnv` and `--ignore-eos` where noted; runs without them are
flagged (section 10). The llama.cpp command lines are in appendix A.

## 6. Results

### 6.1 Decode on code

**Unsloth's `UD-IQ2_XXS`, code prompt, 300 tokens, greedy, interleaved runs.**

| | Mantissa | llama.cpp |
|---|---|---|
| One call for a token's experts | 20.2-21.5 tok/s | 15.1-17.4 tok/s |
| 4 threads for a token's experts (`NEMO_PF_THREADS=4`) | 22.3 tok/s against 20.1 with one call, median of 5; 20.5 against 19.6 in 4 later rounds, ahead in each | – |
| With MTP, shipped default (section 8) | 23.3-24.7 tok/s, 7-9% over the same build without | not supported |

Every Mantissa run was ahead of every llama.cpp run. With 3 threads the speed was as with 4; 6, 8 and 12 gave 19.7, 19.9
and 20.5. The next layer's guess (`NEMO_GUESS`): 0 → 20.0, 10 → 20.6, 20 → 19.8, 30 → 18.1 tok/s. A VRAM margin of
0.25 GB instead of 0.75 (the display runs on the integrated GPU) cached 1,667 experts instead of 1,387, at the same
speed.

**How the engine got there, on AtomicChat's `IQ2_XXS`** (same prompt, llama.cpp PR 35028,
`-ngl 99 -ot exps=CPU -t 12`).

| Engine state | Mantissa | llama.cpp |
|---|---|---|
| Start of day 2 | 7.7 tok/s | 12.15 tok/s |
| Unpinned threads, mutex-free pool, dense Q8_0 (same weights as llama.cpp), interleaved | **17.35 tok/s** | 14.01 / 13.09 / 14.38 tok/s |
| Dense Q5_0 and top-k attention | 19.5-20.6 tok/s | not rerun |

**Dense-weight precision** (`NEMO_DENSE_Q`), AtomicChat's `IQ2_XXS`, decode on code.

| | Q8_0 (as in file) | Q5_0 | Q4_0 |
|---|---|---|---|
| Perplexity, bicycle text | 9.92 | 9.77 | 10.80 |
| Perplexity, code | 11.36 | 11.54 | – |
| Perplexity, technical prose | 7.55 | 7.65 | – |
| Experts cached in VRAM | 671 | 1,379 | 1,630 |
| Decode | 16.82 tok/s | **19.61 tok/s** | 19.96 tok/s |

Q5_0 costs 1.2-1.6% perplexity on code and technical prose (the bicycle text improves, within noise) and doubles the
expert cache for **+17%** decode. Q4_0 adds 2% more speed for a much larger quality loss. Q5_0 is the default for every
file.

**Lane threads** (`NEMO_CPU_THREADS`, AtomicChat's file): 8 → 20.57, 9 → 19.79, 10 → 20.48, 12 → 19.54,
16 → 11.92 tok/s. 8 to 12 are within noise; at 16 the low-power E-cores join and every layer waits for them. On
`UD-IQ2_XXS`, 2026-12-24, two runs of four prompts, 8 against 12: writing 35.0 tok/s against 34.0 on average, reading a short
prompt 9-30% faster and one of 8,000 tokens 4%. The setup writes 8 since then, 12 before.

### 6.2 Prefill

**`UD-IQ2_XXS`, prefill in tok/s, two interleaved rounds.**

| Context | Mantissa | llama.cpp, default | llama.cpp, `-ub 2048 -b 2048` |
|---|---|---|---|
| 4K | **318-343** | 112-114 | 101-107 |
| 16K | **341-367** | 170-179 | 283-285 |
| 32K | **347** | 183-187 | 321-330 |

With the MTP head loaded, Mantissa reads a 4K prompt at 322 tok/s against 324 without it (section 8).

**AtomicChat's `IQ2_XXS`, repeating prompt** (`-no-cnv --ignore-eos`, `-ot exps=CPU` or `--n-cpu-moe 40`),
including 64K, not yet measured on Unsloth's file.

| Context | Mantissa, top-k / full attention | llama.cpp |
|---|---|---|
| 4K | 291 / 256 | 147-164 |
| 16K | 345 / 328 | 302-305 |
| 32K | 350 / 283 | 319-364 |
| 64K | 324 / 201 | **363** |

Restricting attention to the indexer's selection gives **+61% prefill at 64K** over full attention. At 64K llama.cpp
led by 12% on this file. llama.cpp at `-ub 2048 --n-cpu-moe 40` reached 415 tok/s at 4K in a first-day run (appendix A),
so its default batch is not always its best case.

### 6.3 Decode after a long prompt

On `UD-IQ2_XXS`, before the changes of section 4.6, decode after a 4K prompt was 24 tok/s against 27-28.6 in llama.cpp:
the cache was holding the prompt's experts. Fading the counts and 16 admissions a token gave 26.4-27.3 after 4K and
25.6-26.9 after 16K. Spreading the attention output over the GPU (section 4.4) gave **29.4-29.8 after 4K and 29.8-30.0
after 16K**, against 27.1-27.6 for the same build without it, in two interleaved rounds; perplexity within 0.15%
(wikitext 12.093 against 12.111, a long prompt 2.7781 against 2.7741). llama.cpp's 28-30 after 16K and 32K came from an
answer that repeated one sentence, so we do not compare against them. These runs were not interleaved with llama.cpp.

**AtomicChat's `IQ2_XXS`, decode after a repeating prompt, 120 tokens** (top-k / full attention), before the
changes of section 4.6.

| Context | Mantissa | llama.cpp | GPU wait per token, Mantissa |
|---|---|---|---|
| 4K | 24.3 / 24.3 tok/s | 25.3 | 15.7 / 15.8 ms |
| 16K | 21.9 / 21.9 tok/s | 25.3 | 15.8 / 19.1 ms |
| 32K | 24.2 / 19.1 tok/s | 22.0 | 16.5 / 22.9 ms |
| 64K | 23.3 / 17.3 tok/s | 24.4 | 17.4 / 31.0 ms |

Top-k attention gives **+35% decode at 64K** and keeps it flat from 4K to 64K. llama.cpp ran 200 tokens at 4K-16K and
120 at 32K-64K; none of these runs were interleaved.

### 6.4 Long-context quality

Measured on AtomicChat's `IQ2_XXS` only. Prompt: a long text made of code files, followed by a question about the
first file.

| Context | Mantissa | llama.cpp |
|---|---|---|
| 4K | correct | – |
| 16K | correct | – |
| 32K | wrong | wrong, generic and looping |
| 64K | wrong | wrong, repeats the question |

Neither engine retrieves the first file at 32K or beyond on this file. We attribute this to the model (a preview, at
2 bits) rather than to either engine, and the default context stops at 32K although 128K loads. Unsloth's file, with a
much lower perplexity, may do better; we have not tested it. In one 16K greedy case, top-k attention repeated a sentence
that full attention did not; `NEMO_ATTN_IDX=0` restores full attention.

### 6.5 Against llama.cpp's expert cache (23 December)

llama.cpp has a cache of experts in VRAM of its own (`--moe-cache-mib`, `--moe-cache-fit`), and every earlier run in this
report left it off. We measured `UD-IQ2_XXS` again with llama.cpp b13654 (official Windows build, CUDA 13.5) and the
engine of [PR #214](https://github.com/Rccrd12/mantissa/pull/214), at a 32K context. Every engine started afresh in each
round, in rotating order, answered a warm-up, then five prompts of the same token ids in the same order, 400 greedy
tokens each, the end of text ignored. "This report's code prompt" is the one of section 6.1, 22 tokens, without a chat
template; the others use the model's own.

- **No expert cache:** `-ngl 99 -cmoe -fa on -np 1 -c 32768 --jinja -t 12`.
- **Expert cache:** the same with `--moe-cache-fit -fitt 256`. It chose a 1,671 MiB cache and a 2,048-token micro-batch.

**Three rounds, tok/s, median (min-max).**

| | Code, this report's | Code | Prose | Reasoning | After 8K | Prefill, 8K |
|---|---|---|---|---|---|---|
| Mantissa, MTP | 30.3 (27.7-30.4) | 32.2 (31.6-34.1) | 30.9 (30.7-31.5) | 34.9 (34.2-36.6) | 29.6 (28.7-29.8) | 349 (347-367) |
| Mantissa, no MTP | 26.1 (25.8-26.6) | 29.2 (28.3-29.3) | 30.9 (30.2-31.3) | 31.0 (30.9-31.4) | 28.3 (28.0-28.7) | 387 (380-390) |
| llama.cpp, expert cache | 26.3 (24.3-27.2) | 27.7 (21.4-27.9) | 30.9 (24.5-31.6) | 30.7 (23.6-32.0) | 33.0 (23.3-33.9) | 427 (408-439) |
| llama.cpp, no expert cache | 25.6 (25.0-25.8) | 28.9 (27.9-30.1) | 29.3 (29.3-30.6) | 30.0 (28.6-30.1) | 31.2 (31.1-31.3) | 200 (200-202) |

- **Without MTP the engines decode at the same speed**, but for the 8K prompt, after which llama.cpp is ahead.
- **llama.cpp's expert cache helps prefill (2.1×) far more than decode** on this file.
- **llama.cpp's cache has a slow mode on this PC.** In some starts it read 14-44 GB from the SSD an answer instead of
  0.6-3 GB, left about 7 GB of RAM free, and decoded at 21-25 tok/s: the minimums above are one such round. In 10 starts
  it happened in all 7 with 23.1 GB of RAM free or less at the start, and in none of the 3 with more. We have not shown
  the cause. In a second set of 3 rounds, with a download running, all three were slow: 24.5 on this report's code
  prompt, 21.6 on the other, 23.7 after 8K, against 28.3, 31.4 and 27.4 for Mantissa with MTP.
- **Another user's options** (`--moe-cache-mib 2000 --moe-cache-cpu-share 0 -b 800 -ub 800 -t 6 --lazy-mode on
  -ctk q8_0 -ctv q8_0`) run out of memory here with `--load-mode none`; without it they gave 21-26 tok/s in the median and
  24-32 in the one round of three without the heavy reads.
- **Mantissa reads more from the SSD:** 15-18 GB in its first answer, 4-5 GB by the fourth, against 2.7-3.0 and
  0.9-1.5 GB for llama.cpp without the cache. Why is open.
- **Why llama.cpp was at 15.1-17.4 before.** Those runs were single `llama-completion` answers right after loading, with
  b13506. The same command gave 20.7 on 23 December, and 17.7 with b13654, one run each. On the server, after a warm-up,
  b13506 gave 23.1 and b13654 24.4 (medians of 3), so the version explains about 6%; the rest is the measurement and the
  PC's state. Section 6.1's Mantissa runs were single answers too, so its comparison stands for what it measured:
  the first answer, without llama.cpp's cache.

## 7. Where the time goes

Tools: Nsight Systems, WPR/ETW with Windows symbols (as administrator), the engine's own `NEMO_PROFILE`, and Windows
performance counters.

### 7.1 Thread behaviour (build 7092c56, 25.6 s of decode, 299 tokens)

**CPU lane threads.**

| Where the time goes | % |
|---|---|
| Spinning, waiting for the next layer | 43.2 |
| IQ2 dot products | 36.0 |
| Page faults served from disk | 6.3 |
| Other page faults | 4.0 |
| ntdll | 4.4 |
| DPCs | 1.8 |
| Working-set trim | 1.2 |

Lane threads lost their core to a DPC or quantum end in 57.9% of context switches, to page-fault collisions with other
threads in 22.9%, to disk page faults in 13.3%, and to pool waits in 4.3%.

**Main thread.**

| Where the time goes | % |
|---|---|
| Waking other threads (`KeAlertThreadByThreadIdEx`) | 40.8 |
| IQ2 dot products, helping the lane | 16.5 |
| `Pool::run` | 15.0 |
| CUDA driver | 12.6 |
| Page faults served from disk | 2.9 |
| Graphics driver | 2.1 |

The prefetch thread spends nearly all its time in `MiPrefetchVirtualMemory`; 80.7% of its stalls are disk page faults.

Two changes followed. **Unpinning lane threads** gave +16% (14.57 → 16.93 tok/s): with pinning, whenever Windows lent a
thread's core to something else, the whole layer waited for that one thread. **Removing the pool's mutex**, so idle
threads sleep on the work counter, cut the main thread's wake-up cost; together they gave the 17.35 tok/s of section 6.1.

### 7.2 Disk traffic (a run at 8.87 tok/s, 33.8 s of decode)

- 33,040 reads, 6,212 MB: 978 reads/s, 184 MB/s.
- Sizes: 55% ≤ 64 KB, 15% ≤ 256 KB, 29% ≤ 1 MB.
- Service time: mean 0.41 ms, p95 0.83, p99 1.46, max 12.3.
- Queue depth: max 21, mean 0.40. **The disk was busy 9% of the time.**
- All reads were paging I/O, half synchronous. The prefetch thread issued 16,699 reads (5.2 GB); the other threads
  took about 16,341 page faults of 64 KB, about 54 per token.

The SSD is far from saturated. The cost is latency: each synchronous page fault stalls one lane thread, and the layer
waits for its slowest thread.

### 7.3 AtomicChat's file, build of 18 December (49 ms per token)

| | ms per token |
|---|---|
| CPU computing cache-missed experts | 26 |
| of which the GPU idles, between `k_combine` and `k_add` | ~22 |
| GPU compute | 9 |
| Kernel launches and synchronization on the main thread | ~14 |

The main thread is 88% busy. Per token: about 25 MB and 134 page faults read from disk, with free RAM at zero. One
expert costs the lane 0.27 ms on the repeating prompt and 0.54-0.61 ms on code; the difference is the SSD.

### 7.4 The SSD

`NEMO_DISK_BENCH=1`, reading expert-sized ranges from the model file. MB/s, mean ms per read in brackets.

| Read size | QD 1 | QD 4 | QD 16 | QD 32 |
|---|---|---|---|---|
| 128 KB | 712 (0.18) | 713 (0.70) | 698 (2.86) | 689 (5.79) |
| 832 KB | 1,743 (0.47) | 2,081 (1.56) | 2,092 (6.20) | 2,114 (12.26) |
| 4 MB | 4,213 (0.95) | 4,449 (3.59) | 4,369 (14.6) | 4,348 (29.2) |

Through the memory map, 832 KB reads gave 618 MB/s on one thread and 5,262 MB/s on 12 (806 and 6,317 as
administrator).

Throughput depends on read size and barely on queue depth, unlike typical NVMe behaviour. Our most likely explanation is
software BitLocker decrypting every read on the CPU; we did not test with it off. This is why a custom RAM tier with
128 KB reads lost to Windows' page cache (section 9).

### 7.5 Why IQ2 costs more on the CPU

On random experts (`NEMO_LANE_BENCH2`), IQ2 dot products on the CPU run at 4.3 GB/s against 14 GB/s for MXFP4, **3×
slower per byte**: IQ2 looks up a grid vector for every 8 weights, MXFP4 does not. A 2-bit file is smaller, but its
experts are not cheap to compute on the CPU.

### 7.6 Unsloth's file (19 December)

Nsight Systems and Windows' counters on `UD-IQ2_XXS`, code prompt:

- Both engines read about **20 MB a token from the SSD**, in 4 KB page faults: the file is larger than the RAM Windows
  leaves it, whichever engine runs it.
- The GPU is busy 15% of the time in Mantissa and 2% in llama.cpp.
- The GPU idles **10-16 ms a token** between `k_combine` and `k_add`, waiting for the CPU's experts in each MoE layer.
- On a text whose experts stay in RAM, Mantissa gives 26-28 tok/s: that is roughly what the SSD costs.

## 8. MTP: from a loss to a small gain

The model has an MTP head of depth 3: it guesses up to three tokens past the one just written, and the model checks
them all in one pass. If it gets 2 of 3 right, one pass yields 3 tokens.

### 8.1 The first attempt: a loss

AtomicChat's GGUFs omit the model's MTP head, and llama.cpp does not support MTP for this architecture. We fetched only the
`mtp_*` tensors from the original safetensors on Hugging Face with HTTP range requests, converted them with
`tools/nemochonk_mtp_gguf.py` (about 1.8 GB), and implemented drafting and verification following vLLM PR 68198
(`--mtp FILE`, `NEMO_MTP_DRAFT` 1-3).

**On AtomicChat's files, 17-18 December, drafting always.**

| When | Build | Prompt | Drafts | Accepted | Tokens per step | With MTP | Without |
|---|---|---|---|---|---|---|---|
| 17 Dec | IQ2_S | repeating | 3 | 72% | 3.2 | ~24 tok/s | ~24 tok/s |
| 17 Dec | IQ2_S | repeating | 1 / 2 | 85% / 81% | 1.86 / 2.6 | – | – |
| 18 Dec 03:22 | early | code | 3 | 58.4% | 2.75 | 6.6-7.2 | 7.68 |
| 08:45 | RAM tier | code | 3 | 58.4% | 2.75 | 11.27 | 12.4-13.1 |
| 10:05 | 82e9aee | code | 1 / 2 / 3 | 74.9 / 63.3 / 58.4% | 1.75 / 2.27 / 2.75 | 16.28 / **17.70** / 16.50 | 16.29 |
| 10:35 | dense Q5_0 | 16K | 2 | 61.1% | 2.22 | 18.90 | **21.79** |
| 10:40 | dense Q5_0 | 64K | 2 | 50.0% | 2.00 | 13.21 | **16.65** |
| 11:37 | top-k + Q5_0 | 20K | 2 | 45.2% | 1.90 | 18.68 | ~24 |

Best case: +9% with two drafts on a short code prompt. At long context, acceptance fell to 45-61% and MTP was 13-21%
slower, so it was left off.

### 8.2 Why it loses on an offloaded MoE

**Why.** For a dense model, verifying k tokens costs about as much as decoding one, because the same weights are read
once. In a fine-grained MoE **each verified token selects its own experts**: three tokens can need up to 30 distinct
experts per layer instead of 10. We measured the CPU lane computing 24-52% more experts with MTP, and the lane is the
bottleneck, so the extra work cancels the accepted tokens. We expect the same effect wherever experts are offloaded to
a slower device.

### 8.3 Unsloth's head and adaptive drafting (19 December)

Unsloth published the head as a GGUF (`mtp-…-Q8_0.gguf`, 3.5 GB, experts in MXFP4). It loads with `--mtp` as it is and
its guesses are kept as often as ours, being the same weights.

**Drafting always**, `UD-IQ2_XXS`, code prompt, 300 tokens greedy, two runs each: 22.6-22.7 tok/s without MTP; 1 draft
73-77% accepted, 23.3-23.4; 2 drafts 65-73%, 23.1-24.4 (+2-8%); 3 drafts 51-56%, 20.0 (-12%). A later session gave
17.1-20.9 with two drafts against 20.5 without, as acceptance fell below 60%.

**Adaptive drafting.** A guess whose probability under the head is below `NEMO_MTP_P` ends the step's guesses, so the
model checks only likely tokens. Same prompt, 6-7 interleaved runs, medians:

| `NEMO_MTP_P` | Code | Accepted |
|---|---|---|
| no MTP | 22.4 tok/s | – |
| 0 (always) | 23.4 | 54-70% |
| 0.5 | 21.5 | |
| 0.7 | 23.5 | |
| **0.85** | **24.2** | 92-95%; 32-53% of steps without a guess |
| 0.95 | 22.1 | |
| 0.85, 3 drafts / 1 draft | 24.4 / 22.4 | |

On the prose prompt the head is right 27-32% of the time: 26.5 tok/s without MTP, 21.9 drafting always, 24.9 at 0.85.

**The head's own cost.** A head that runs every step and never guesses (`NEMO_MTP_P=1`) was 14-15% slower than no MTP:
a step of the head costs 6-8 ms, nearly all its 10 experts computed on the CPU from the MTP file. Two changes:

- **Resting.** After 4 steps in a row that gave one token the head rests 16 tokens (`NEMO_MTP_PAUSE_AFTER`,
  `NEMO_MTP_PAUSE`). At first this did not help, because on waking the head ran every skipped row through its experts;
  only the last row's output is ever read, so it now runs its experts for that row alone, and not at all while it
  follows a prompt (11cb2d3). Medians of 3 interleaved runs: code 23.1 tok/s without MTP, 24.7 with, 24.4 resting;
  prose 27.8, 27.3, 26.7.
- **A lighter step.** Following a 4K prompt the head took about 1 s, and prefill at 4K fell from 323 to 288 tok/s.
  Embedding rows are now dequantized in one copy and one launch, for the trunk too, and the head's norms in one launch
  each (807d964): 324 tok/s without the head, 322 with it, perplexity bit-identical. A head step also projected onto
  the whole 262,144-row vocabulary and took its softmax on the host, about 3.5 ms of 6.4; it now guesses among the
  first 32,768 rows (`NEMO_MTP_VOCAB`, 17befc2), where Tekken puts its control tokens, the bytes and its commonest
  pieces: about 90% of the tokens of code and 75% of Italian prose. Fewer guesses are kept on code (81-85% against
  91-96%), but the head is surer of those it makes. Medians of 3 interleaved runs, a noisy machine: code 23.3 tok/s
  against 21.3 without MTP; prose 28.6 against 27.3.

**Result.** With all of the above, MTP gives **+7-9% on code** across three sessions, and on prose from -6% to +5%, better as the
head got lighter (+5% in the last session).
It is on in the configuration Mantissa writes, with 2 drafts at 0.85, and off in a hand-written config unless `--mtp`
is given.

**What might help further:** guessing among the commonest token ids instead of the first ones, to keep more of the
guesses on code; verifying only guesses whose experts are already cached on the GPU.

## 9. Negative results

| Attempt | Setting | Result | Why |
|---|---|---|---|
| Custom RAM tier, read straight from the SSD | `NEMO_TIER` | 7.4-8.5 vs 13.4-14.8 tok/s | small reads are slow on this SSD (section 7.4) |
| The same, in chunks across threads | – | worse than whole reads | same |
| Experts copied to private memory | `NEMO_ARENA_GB` | no stable gain | memory taken from the page cache is missed elsewhere |
| Experts locked in RAM | `NEMO_LOCK_GB` | no gain | same |
| Minimum working set | `NEMO_WS_GB` | no gain | same |
| Freeing RAM pages of weights already in VRAM | `NEMO_RAM_FREE` | 15% fewer SSD reads, same speed (17.9 vs 18.1) | page-fault latency matters, not volume |
| Splitting lane experts with the GPU | `NEMO_SPLIT` | slower | copying costs more than computing on the CPU |
| MMQ for the decoded token | `NEMO_GEN_MMQ` | slower | MMQ pays off only with many tokens |
| IQ2 grid via gathers | `MANTISSA_IQ2_VAR=3` | no gain | – |
| Longer spin, or `umwait` | – | 21.4-25.2, within noise | – |
| Choosing admissions during GPU work | ff483fa | 21.05 vs 21.33 | reverted (066a7d1) |
| Threads pinned to cores | `NEMO_CPU_PIN` | -16% | section 7.1 |
| 16 lane threads | `NEMO_CPU_THREADS` | 11.92 vs 19.5-20.6 | low-power E-cores stall each layer |
| Dense weights in Q4_0 | `NEMO_DENSE_Q=4` | +2% speed, perplexity 10.80 | quality loss too large |
| Bigger prompt batch alone | `NEMO_BATCH` | +13% | at 2048 it shrank the VRAM cache until the mixer buffers were capped (`NEMO_PCH`) |

The common thread of the memory experiments: once the model does not fit, Windows' page cache is a hard baseline to
beat, and any memory an engine takes for itself is taken from that cache.

## 10. Benchmarking pitfalls

These misled us, at real cost in time. They apply to any engine when the model is larger than RAM.

1. **A repeating prompt overstates decode speed.** It reuses the same experts, which stay resident, so the SSD never
   appears. We measured 21-25 tok/s on it while code ran at 5-6.
2. **A very short prompt does too.** `MXFP4_MOE` gave 13 tok/s after a 6-token prompt and 6-7 on varied text.
3. **Run-to-run noise is large** (9-18 tok/s for one build). Alternate engines and compare medians.
4. **`llama-completion` without `-no-cnv` runs in chat mode**, applying the template and truncating long prompts: a 16K
   or 32K prompt became 11,876 tokens in our first comparison.
5. **Without `--ignore-eos`** llama.cpp may stop early and decode speed is not measured.
6. llama.cpp's `failed to fit params to free device memory ... abort` is a warning; the run continues.
7. **Profiles need symbols and the right sample type.** Counting context-switch stacks as CPU time made 58% look like
   kernel time. Separating timer samples from context-switch samples gave section 7.1.
8. **A bad quant looks like an engine bug.** Perplexity in two independent engines settled `IQ2_S` in minutes.
9. **Check the baseline's output too.** llama.cpp's 28-30 tok/s after a 16K and a 32K prompt came from an answer that
   repeated one sentence.
10. **Read the baseline's options again before publishing.** llama.cpp had an expert cache of its own, and this report
   compared with it off until 23 December.
11. **A drafting gain on one prompt is not a gain.** MTP was +9% on a short code prompt and 13-21% slower at long
    context; the head's acceptance differs between code and prose by a factor of three.

## 11. Limitations

- **One machine.** All results come from one laptop. The SSD's size-bound throughput (likely BitLocker), the low-power
  E-cores and the 8 GB GPU all shape the numbers. On a machine where the file fits in RAM, the decode gap to
  llama.cpp should shrink or change, since the VRAM cache matters less; we have not measured it.
- **Two quants in depth.** AtomicChat's `IQ2_XXS` and Unsloth's `UD-IQ2_XXS`. Unsloth's larger files, `UD-Q2_K_XL`
  (38.3 GB) to `UD-Q8_K_XL` (58 GB), load but were not measured; at the size of `MXFP4_MOE` (6-7 tok/s here) we would
  expect similar speed on this laptop.
- **Some results only on AtomicChat's file:** prefill at 64K, long-context retrieval, the profiles of sections 7.1-7.3
  and the dense-weight study.
- **Not every comparison is interleaved.** Decode on code (section 6.1) and prefill (section 6.2) on
  `UD-IQ2_XXS` are, and so is all of section 6.5; decode after a 4K prompt (section 6.3) is not.
- **Small evaluation sets.** Perplexity uses wikitext-2 (15 windows of 512) and a 512-token text; long-context quality
  uses one retrieval task. They show the engines agree, not how good the model is.
- **Run-to-run noise** limits differences smaller than ~10% outside interleaved runs.
- **Pictures** are supported but not measured here.
- **The model is a preview**, run here at 2 bits.

## 12. Future work

In order of expected gain:

1. **A quant under about 24 GB**, so that all experts stay in RAM. With the experts in RAM the engine already reaches
   26-28 tok/s on `UD-IQ2_XXS`.
2. **More RAM** (48-64 GB) has the same effect without a new quant, and opens `UD-Q2_K_XL` and up.
3. **The 10-16 ms per token the GPU waits for the CPU:** give the GPU more experts, or start the next layer while the
   CPU finishes.
4. **Launches and synchronization** (~14 ms per token on the first day's profile): capture the 8 attention layers in
   CUDA graphs too, which is delicate because the context length changes each token.
5. **Measure on `UD-IQ2_XXS` what was only measured on AtomicChat's file:** prefill at 64K, where llama.cpp led by 12%,
   and long-context retrieval.
6. **MTP:** guess among the commonest token ids, and check only guesses whose experts are cached.
7. **Pictures on the GPU**, when the expert cache can lend it memory.

On this laptop with a 27-29 GB file, we do not expect decode on code without MTP to go much past the 26-29 tok/s of
section 6.5: each token touches about 1 GB of experts and the RAM cannot hold them all.

## 13. Conclusion

A 95B fine-grained MoE model runs on an 8 GB laptop GPU at 26-29 tok/s on code after a warm-up, 30-32 with MTP, with output matching
llama.cpp. llama.cpp with its own expert cache was close on 23 December; the engine of 24 December is ahead on every prompt we tried. What made the difference was not faster arithmetic but placement and latency: a learned VRAM cache of hot
experts that forgets the prompt, CPU and GPU working on the same layer at once, prompt tokens grouped by expert,
attention limited to what the model's own indexer selects, and a thread pool that tolerates Windows taking cores away.
Speculative decoding loses on an offloaded MoE when each drafted token pulls in its own experts, and gains a little
only when the head drafts what it is sure of and rests when it is not. Replacing the OS page cache with an
engine-managed tier loses on an SSD whose speed depends on read size. The quant mattered as much as the engine:
Unsloth's 2-bit file is smaller than AtomicChat's and has a third lower perplexity. When the model does not fit in RAM,
the SSD's latency is the bottleneck, and the benchmark prompt decides whether it shows up.

---

## Appendix A. Every llama.cpp run

**17-18 December, AtomicChat's `IQ2_XXS`.**

PR 35028, commit 14e7c7a, always `-m …IQ2_XXS.gguf -ngl 99`. The first four rows are `llama-bench`; the others are
`llama-completion` with `--temp 0`.

| When | Options | Prompt | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| 17 Dec evening | default | 512 tokens | 101 | 18, repeating |
| 17 Dec evening | default | 4K | 232 | – |
| 17 Dec evening | `-ub 2048 --n-cpu-moe 40` | 4K | 415 | – |
| 17 Dec evening | default | 16K | 317 | – |
| 18 Dec 03:33 | `-ot exps=CPU -t 12 -c 4096 -n 300` | code, 22 tokens | 5.14 | **12.15** |
| 08:45-08:46 | same | code, 23-24 tokens | 5.2-6.7 | 13.39-13.56 |
| 09:56, 3 runs | same | code, 24 tokens | ~5.1 | **14.01 / 13.09 / 14.38** |
| 10:40 | `-ub 2048 -b 2048`, chat mode | 4K → 4,089 tokens | 110-118 | 20.8-22.4 |
| 10:40 | same, prompts truncated | 16K and 32K → 11,876 tokens | 233-269 | 23.8-24.1 |
| 10:55 | `-no-cnv -ot exps=CPU` | 4K | **150.31** | – |
| 10:55 | `-no-cnv --n-cpu-moe 40` | 4K | **163.56** | – |
| 10:55 | `-no-cnv`, `-ot` / `--n-cpu-moe 40` | 16K | **304.50 / 305.36** | – |
| 10:55 | `-no-cnv`, `-ot` / `--n-cpu-moe 40` | 32K | **319.10 / 364.27** | 22.02 / 23.27 |
| 11:05 | `-no-cnv --ignore-eos -n 200 -ot exps=CPU` | 4K | 147.38 | **25.30** |
| 11:05 | same | 16K | 302.31 | **25.29** |
| 11:30 | `-no-cnv --ignore-eos -n 120 --n-cpu-moe 40` | 32K | **331.39** | **22.02** |
| 11:30 | same | 64K | **363.01** | **24.41** |

The chat-mode runs are the invalid ones of pitfall 4, kept for completeness. The first day's figures come from the
work notes rather than surviving logs.

**From 19 December, Unsloth's `UD-IQ2_XXS`** (perplexity with llama.cpp b13506; the prefill runs' flags were not all
recorded):

| Options | What | Result |
|---|---|---|
| `llama-perplexity -ngl 99 -ot exps=CPU -t 12` | wikitext-2, 15 windows of 512 | 9.36 ± 0.40 |
| same | bicycle text, 2 windows of 256 | 5.16 ± 0.69 |
| interleaved with Mantissa | code prompt, 300 tokens | 15.1-17.4 tok/s |
| default batch, two rounds | prefill 4K / 16K / 32K | 112-114 / 170-179 / 183-187 tok/s |
| `-ub 2048 -b 2048`, two rounds | prefill 4K / 16K / 32K | 101-107 / 283-285 / 321-330 tok/s |
| – | decode after a 4K prompt | 27.0-28.6 tok/s |

The speed runs on the code prompt used `llama-completion -n 300 --temp 0 -no-cnv --ignore-eos -ngl 99 -ot exps=CPU -t 12
-c 8192`, without the expert cache. The runs of 23 December, with it, are in section 6.5.

## Appendix B. Timeline

**Day 1, 17 December.** Most decode figures here use short or repeating prompts and are optimistic (section 10).

| Time | Step | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| 20:36 | first runs, MXFP4 | 0.7-3.2 | 1.6-3.3 |
| 21:14 | CPU lane instead of copying missing experts to the GPU (203 → 3 ms of copies per token) | 1.3-4.3 | 3.9 → 7.1-8.2 |
| 21:20 | lane, second version; VNNI MXFP4 kernel, 1.7× per core | 2.7-4.5 | 5.3 → 9.4-11.7 |
| 21:35 | prompt in batches of 16, experts grouped | 6.6-11.2 | 4.3-13.0 |
| 22:09 | switch to IQ2_S | 18.3-28.2 | 16.0-18.2 |
| 22:23 | batches of 256 | 30-54 | 12.5-18.5 |
| 22:26 | same engine on MXFP4 | 9.4-11.6 | 7.1-7.3 |
| 22:30-22:32 | CUDA graphs, fewer launches | 54-72 | 24.8-26.3 |
| 23:01 | MTP, first round | ~6 | 17.4-24.2 |
| 23:37 | recurrent-state checkpoints | 40-68 | 18.6-25.8 |
| 00:05 | expert prefetch | – | up to 32, short repeating text |
| 00:12 | context 8K-128K | – | 23.2-24.4 |
| 00:18 | switch to IQ2_XXS after IQ2_S's perplexity | 69-70 | 17.2-20.1 |

Overnight, prefill: launches grouped and moved to MMQ, 16K from 60 to 213 tok/s (68d558f, 8dac22b); next layers' experts
read ahead (313c88f), 16K at 260-290; 8 bounce-buffer threads (05235ee), 4K from 205 to 275-300. Decode on the
repeating prompt reached 24-25 tok/s, then the code prompt showed 5-7.7 tok/s against llama.cpp's 12-14, and profiling
replaced trial and error.

**Day 2, 18 December.** From 7.7 against 12.15 tok/s on code:

1. Custom RAM tier, three versions (bfbfd39, 2a16dd2, 7092c56), off by default (section 9).
2. Administrator profile with WPR/ETW (section 7.1).
3. Unpinned threads and mutex-free pool (e15c03f): 17.35 against 14.01.
4. MTP, second round (section 8.1); left off.
5. Dense weights in Q5_0 (cdd0448): +17%.
6. Long context before top-k attention: prefill 312 / 325 / 275 / 194 tok/s and decode 23.7 / 21.8 / 19.4 / 16.7 at
   4K / 16K / 32K / 64K.
7. Top-k attention (fae5f60): sections 6.2 and 6.3.
8. Thread sweep, `NEMO_RAM_FREE` (c6e7d53, off by default in 6d19fcf), admissions during GPU work (ff483fa, reverted).

**19-21 December, Unsloth's files.**

1. Unsloth's GGUFs stopped at load (small F32 and BF16 matrices); they now run as Q8_0. `UD-IQ2_XXS` measured: section 3.
2. Unsloth's MTP head loads as it is; 2 drafts by default (bb33b21).
3. 4 threads for a token's expert requests (b8eef68): +4-10%.
4. MTP drafts only at 0.85 probability or more (d1e259d), the head rests and runs its last row only (11cb2d3), lighter
   steps and a 32K-row vocabulary (807d964, 17befc2).
5. Cache counts that fade after a prompt, 16 admissions a token, attention output spread over the GPU (9ba8ad6): decode
   after a 4K prompt from 24 to 29.4-29.8 tok/s.
6. The system prompt kept across chats with MTP on: a new chat after a 1,200-token system prompt starts its answer in
   1.3 s instead of 5.6.
7. Pictures through Unsloth's image encoder.
8. Mantissa 2.1.0 (21 December): Mistral 5 Nano on the Models page, downloading `UD-IQ2_XXS`, the MTP head and the
   image encoder.

## Appendix C. Engine settings

Environment variables of `mantissa-nemochonk`, set through the config's `env`. In bold, those the config Mantissa writes changes; it also passes `--mtp` with Unsloth's head
([mantissa-mistral5-nano-unsloth.json](mistral5-nano/mantissa-mistral5-nano-unsloth.json) is the same by hand, without MTP).

| Variable | Default | Effect |
|---|---|---|
| **`NEMO_CPU_THREADS`** | P-cores; **8** | CPU lane threads |
| **`NEMO_BATCH`** | 256; **8192** | prompt tokens per pass, up to 16384 |
| `NEMO_ROWS` | 512 | prefill: tokens of a pass a dense product takes at a time |
| **`NEMO_DENSE_Q`** | Q8_0; **5** | dense weights in VRAM as Q5_0 (5) or Q4_0 (4) |
| `NEMO_ATTN_IDX` | on | attention over the indexer's top-k only; 0 for full |
| `NEMO_RAM_FREE` | off | drop RAM pages of weights already in VRAM |
| `NEMO_CPU_PIN` | off | pin each lane thread to a core |
| `NEMO_GUESS` | 10 | next layer's experts requested ahead; 0 for none |
| `NEMO_GEN_PREFETCH` | on | request the lane's experts as soon as they are picked |
| `NEMO_PF_THREADS` | 4 | threads that request those experts from the SSD |
| `NEMO_MTP_P` | 0.85 | with `--mtp`, the head's least probability for a guess; 0 guesses always |
| `NEMO_MTP_PAUSE_AFTER` | 4 | steps in a row that gave one token before the head rests; 0 never |
| `NEMO_MTP_PAUSE` | 16 | tokens the head rests |
| `NEMO_MTP_VOCAB` | 32768 | with `--mtp`, the vocabulary's first rows the head guesses among; 0 all |
| `NEMO_PREFETCH` | 2 | prefill: MoE layers whose experts are read ahead; 0 for none |
| `NEMO_PCH` | 256 | prefill: tokens per pass in the mixers |
| `NEMO_MMQ_MIN` | 16 | prefill: minimum tokens to run an expert with MMQ |
| `NEMO_RING` | a layer's, 32 | prefill: experts on the GPU at a time, copied or waiting to run; by default a layer's in a pass of 1,024 tokens or more, where the cache lends the room |
| `NEMO_MAPPED` | on | router and sums in mapped host memory |
| `NEMO_ADMIT_ASYNC` | on | cache admissions on a background thread |
| `NEMO_ADMIT` | 16 | experts a generated token may admit to the cache |
| `NEMO_FREQ_SHIFT` | 8 | pick counts shifted right once a prompt is read, less for a prompt under 4,096 tokens (31 clears them) |
| `NEMO_FREQ_HALF` | 128 | generated tokens between two halvings of the pick counts |
| `NEMO_GEN_MMQ` | off | MMQ for the decoded token |
| `NEMO_SPLIT`, `NEMO_SPLIT_MAX` | off | split lane experts with the GPU |
| `NEMO_TIER` | off | the engine's own RAM tier |
| `NEMO_ARENA_GB`, `NEMO_LOCK_GB`, `NEMO_WS_GB` | off | memory experiments |
| `NEMO_UP_CHUNK`, `NEMO_DN_CHUNK` | 128 / 32 | rows per lane task |
| `NEMO_MTP_DRAFT` | 2 | drafts per step with `--mtp`, 1 to 3 |
| `NEMO_CKPT`, `NEMO_CKPT_EVERY` | 8 / 128 | recurrent-state snapshots kept, and decoded tokens between two |
| `NEMO_PROFILE` | off | per-token time breakdown in the log |
| `NEMO_LANE_BENCH2`, `NEMO_DISK_BENCH` | off | benchmarks, then exit |

## Acknowledgements

AtomicChat for the first GGUFs; Unsloth for the GGUFs Mantissa now uses, the MTP head and the image encoder; llama.cpp
PR 35028, the reference for the architecture, and llama.cpp, the baseline for every comparison; ggml, whose IQ2 dot
products and MMQ kernels Mantissa uses; vLLM for the model's implementation and PR 68198 for MTP; Mistral AI for the
model.

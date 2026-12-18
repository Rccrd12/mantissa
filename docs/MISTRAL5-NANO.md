# Mistral 5 Nano on an 8 GB laptop GPU: the full report

How Mantissa runs Mistral 5 Nano, a 95B mixture-of-experts model, on a laptop with an 8 GB GPU and 32 GB of RAM: what
the model needs, how the engine works, every measurement against llama.cpp, what helped, what didn't, and what is
left. Two days of work, 17-18 December 2026, PR [#179](https://github.com/Rccrd12/mantissa/pull/179).

To run it yourself, the short guide is [models/mistral-5-nano.md](models/mistral-5-nano.md). This page is the long
version, for anyone who wants the numbers behind it, or wants to run a model bigger than their RAM with any engine.

## Contents

1. [Summary](#1-summary)
2. [Test machine and method](#2-test-machine-and-method)
3. [The model, and why it needed its own engine](#3-the-model-and-why-it-needed-its-own-engine)
4. [How Mantissa runs it, compared with llama.cpp](#4-how-mantissa-runs-it-compared-with-llamacpp)
5. [Which GGUF to use](#5-which-gguf-to-use)
6. [Speed](#6-speed)
7. [Long context](#7-long-context)
8. [MTP: why it doesn't pay off here](#8-mtp-why-it-doesnt-pay-off-here)
9. [What profiling showed](#9-what-profiling-showed)
10. [The SSD](#10-the-ssd)
11. [What didn't work](#11-what-didnt-work)
12. [Bugs found and fixed](#12-bugs-found-and-fixed)
13. [Benchmarking pitfalls we hit](#13-benchmarking-pitfalls-we-hit)
14. [Engine settings](#14-engine-settings)
15. [What is left](#15-what-is-left)
16. [How it got here: the timeline](#16-how-it-got-here-the-timeline)
17. [Appendix: every llama.cpp run](#17-appendix-every-llamacpp-run)
18. [Credits](#18-credits)

---

## 1. Summary

- **Mistral 5 Nano** is published as `mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95B parameters, 7B active per token.
  Its architecture shares almost nothing with the Qwen models Mantissa already ran, so it got its own engine,
  `mantissa-nemochonk` (`src/nemochonk/`). The server and the app are the same.
- **Same results as llama.cpp.** Perplexity matches llama.cpp (PR 35028, the `nemochonk` architecture) within the
  noise on all three GGUFs tried. The tokenizer matches token for token.
- **The file to use is AtomicChat's `IQ2_XXS`** (28.95 GB). Their `IQ2_S` is broken (perplexity 17.3 against 9.8), and
  `MXFP4_MOE` is excellent but, at 53.4 GB, three times slower on 32 GB of RAM.
- **Speed against llama.cpp**, same file, same laptop:

| | Mantissa | llama.cpp | |
|---|---|---|---|
| Answer on a short code prompt, same dense weights (Q8_0), interleaved runs | **17.4 tok/s** | 14.0 tok/s | Mantissa +24% |
| Answer on a short code prompt, shipped config (dense in Q5_0) | **19.5-20.6 tok/s** | 13.1-14.4 tok/s | Mantissa ahead, not interleaved |
| Reading a 4K prompt | **291 tok/s** | 147-164 tok/s | Mantissa +80% |
| Reading a 16K prompt | **345 tok/s** | 302-305 tok/s | Mantissa +13% |
| Reading a 32K prompt | 350 tok/s | 319-364 tok/s | even |
| Reading a 64K prompt | 324 tok/s | **363 tok/s** | llama.cpp +12% |
| Answer after 4K / 16K / 32K / 64K | 24.3 / 21.9 / 24.2 / 23.3 tok/s | 25.3 / 25.3 / 22.0 / 24.4 tok/s | close, either way |

- **The limit is the RAM.** The 29 GB file doesn't fit in 32 GB next to Windows, so while it writes the engine reads
  about 25 MB per token back from the SSD. On text that keeps picking the same experts (nothing read from disk) the
  answer reaches 27 tok/s; on code, where the experts change all the time, 20-21.
- **What ships:** `IQ2_XXS`, 32K context, dense weights requantized to Q5_0 on load, no MTP.

The answer's speed on this laptop swings a lot from run to run, up to 9-18 tok/s for the same build, depending on what
Windows' file cache holds. Every comparison that matters below was done with alternating runs and medians, and says so.

---

## 2. Test machine and method

| | |
|---|---|
| CPU | Intel Core Ultra 9 285H: 6 P-cores, 8 E-cores, 2 low-power E-cores |
| RAM | 32 GB (31.4 GB visible) |
| GPU | RTX 5070 Laptop, 8 GB |
| SSD | SK hynix PC801 2 TB NVMe, software BitLocker (XTS-AES 128), NTFS |
| OS | Windows, with the usual apps open |

- **Prompt speed** ("reading") is prefill, **answer speed** ("writing") is decoding.
- Everything is greedy (temperature 0) unless noted, with Mantissa's app closed.
- llama.cpp is the build of [PR 35028](https://github.com/ggml-org/llama.cpp/pull/35028) (commit 14e7c7a), the only
  one with this architecture. Its exact command lines are in the [appendix](#17-appendix-every-llamacpp-run).
- **The code prompt** asks for a short program: 22-24 tokens in, 300 out. It is the honest test for the answer's
  speed, because every token picks different experts.
- **The repeating prompt** is a file repeated many times. It is fine for prompt speed, but it flatters the answer's
  speed: it keeps hitting the same experts, which stay in RAM. Long-context answer speeds in this report use it, so
  they read higher than code would.

---

## 3. The model, and why it needed its own engine

| | Mistral 5 Nano | Qwen4 / Qwen 3.8 (Mantissa's existing engine) |
|---|---|---|
| Layers | 40: **32 Gated DeltaProduct** + **8 MQA attention** | Gated DeltaNet + GQA attention |
| Recurrence | DeltaProduct, **3 Householder steps** per token | DeltaNet, one step |
| Attention | 16 heads of 256, **one K/V head**, **no RoPE**, scale 1/16 | RoPE, several K/V heads |
| Context selection | **Lightning indexer**: picks the 2,048 most useful past positions | none |
| Experts | 28 MoE layers, **512 experts**, **10** per token | fewer, larger experts |
| Expert space | **768-wide latent**: project down, run the experts, project up | full width |
| Activation | **squared ReLU with a tanh clamp** | SwiGLU |
| Residual | **3 streams (hyper-connections)**, mixed at every layer | one stream |
| MTP | head of **depth 3** | depends on the model |
| Tokenizer | Tekken (`tekken-num3`) | Qwen |

**The file.** `IQ2_XXS` is 28.95 GB: the experts in IQ2_XXS (about 2.06 bits per weight), the dense parts (attention,
recurrence, latent projections, shared expert, output head) in **Q8_0, 4.59 GB**. Each token touches about **1 GB of
experts**: 10 experts in 28 layers, plus the shared expert.

**How the engine was built.**
1. The architecture was read from vLLM's code and from llama.cpp PR 35028.
2. A Python reference, one operation at a time (`ref/nemochonk.py`), was checked against PR 35028 on a tiny model with
   random weights: logits equal within 0.0001 (`tests/nemochonk_ref_test.py`).
3. The CUDA engine was checked against the reference, layer by layer.

---

## 4. How Mantissa runs it, compared with llama.cpp

Both read the same GGUF and produce the same numbers. The difference is **where** each part is computed and **how**
the weights move.

### 4.1 Where the weights live

**llama.cpp** (`-ngl 99 -ot exps=CPU` or `--n-cpu-moe 40`):
- The dense parts go to VRAM.
- **All experts stay in RAM and always run on the CPU**, for every token. While writing, the GPU only does the dense
  part.
- The file is memory-mapped: whatever doesn't fit in RAM, Windows reads back from the SSD through page faults.

**Mantissa:**
- The dense parts go to VRAM, **requantized from Q8_0 to Q5_0** on load (`NEMO_DENSE_Q=5`): about 3 GB instead of 4.6.
- All the VRAM left becomes a **cache of the most-picked experts**: **1,379** of them with Q5_0, 671 with Q8_0. A
  cached expert runs on the GPU without touching RAM.
- Experts outside the cache run on the CPU, in the "**lane**". GPU and CPU work **at the same time** on the same layer,
  the GPU on the cached experts and the CPU on the rest, then the results are summed.
- The cache learns: an expert gets in when it is asked for often, on a separate thread so the answer doesn't stop
  (`NEMO_ADMIT_ASYNC`).

In short: llama.cpp computes 280 experts per token on the CPU (10 × 28 layers). Mantissa computes only the ones the
cache misses there, and the GPU does the rest in parallel.

### 4.2 Experts on the CPU

| | llama.cpp | Mantissa |
|---|---|---|
| IQ2_XXS kernels | ggml's | ggml's dot products, called row by row at 1-2 tokens: **2.3× faster** than our first kernels, same bits |
| IQ3_S, IQ2_XS | ggml's | our own: IQ3_S from 0.72 to 0.22 ms, IQ2_XS from 0.31 to 0.20 ms |
| Threads | ggml's pool | own pool with **dynamic work** (P-cores take more rows than E-cores), **no mutex**, threads **not pinned to cores** |
| Activation | a separate op | squared ReLU and quantization **inside** the up projection's tasks |
| Pages from disk | Windows page faults | Windows page faults, but the experts are **asked of Windows ahead**, as soon as they are picked and for the next layer (`NEMO_GEN_PREFETCH`, `NEMO_GUESS`) |

### 4.3 Reading the prompt

**llama.cpp:** with the default batch (`-ub 512`) the experts run on the CPU for the prompt too, hence 150-164 tok/s at
4K. With `-ub 2048` large batches copy the experts to the GPU and run them there: about 415 tok/s at 4K.

**Mantissa:**
- The prompt goes in **batches of up to 2,048 tokens** (`NEMO_BATCH`).
- In each layer, the batch's tokens are **grouped by expert**: each expert crosses PCIe **once per batch** and runs on
  the GPU with **llama.cpp's MMQ kernels** for every token that picked it.
- Experts reach the GPU through a **ring of pinned bounce buffers**, filled by **8 threads** while the GPU computes the
  previous ones.
- The **next layers' experts are read ahead** from disk (`NEMO_PREFETCH`).
- Projections, recurrence and attention for the whole batch go in **a few launches**, instead of the ~680 launches
  per prompt token of the first version.
- The indexer's top-k runs **on the GPU**, with no copy back to the CPU.

### 4.4 Writing the answer, GPU side

| | llama.cpp | Mantissa |
|---|---|---|
| Recurrent layers | ggml graph | **CUDA graph** for the 32 DeltaProduct layers: recorded once, replayed every token |
| Cached experts | – | **one launch per product** for all cached experts |
| Router, latent, sums | host-device copies | **mapped host memory**: the GPU writes where the CPU reads, no copy calls (`NEMO_MAPPED`) |
| Attention | over the whole context, with a mask | **only on the 2,048 positions the indexer picked** (`NEMO_ATTN_IDX`) |

The last line is why Mantissa doesn't slow down at 32K and 64K: the indexer keeps 2,048 positions whatever the
context, and only those are computed. PR 35028 (and Mantissa until the last day) scores the whole context and then
discards most of it.

### 4.5 What Mantissa adds

- **Checkpoints of the recurrent state.** DeltaProduct layers carry a state that can't be rewound like a KV cache.
  Mantissa keeps 8 copies along the conversation: when a prompt diverges a little before its end (every chat message
  does, because the template changes the last part), it resumes from the nearest one. **From 25 s to 0.4 s** on a
  2,000-token chat.
- **MTP**, with a head extracted from the original checkpoint ([section 8](#8-mtp-why-it-doesnt-pay-off-here)). It
  works but doesn't pay off on this laptop.
- **Requantizing the dense weights** on load (Q8_0 → Q5_0).
- **An internal profile** (`NEMO_PROFILE`): per token, how much time goes to CPU, GPU, waits and launches.

### 4.6 Every difference and what it gave

| What | llama.cpp | Mantissa | Effect measured |
|---|---|---|---|
| Experts in VRAM | none | 1,379 cached | fewer experts on the CPU |
| Dense weights | Q8_0, 4.59 GB | Q5_0, ~3 GB | +17% answer speed |
| Prompt experts | CPU at `-ub 512`, GPU at `-ub 2048` | always GPU, grouped, MMQ | +80% at 4K |
| Prompt transfers | ggml copies | bounce ring, 8 threads, prefetch | 4K from 205 to 275-300 tok/s |
| Recurrence when writing | ggml graph | CUDA graph | fewer launches |
| Long-context attention | full, masked | top-k only | +61% reading, +35% writing at 64K |
| CPU pool | ggml | no mutex, dynamic, unpinned | +16% from unpinning alone |
| Resuming a chat | – | checkpoints | 25 s → 0.4 s |
| MTP | no | yes | not worth it on this laptop |

---

## 5. Which GGUF to use

| GGUF | Size | Perplexity, Mantissa | Perplexity, llama.cpp | Answer | Prompt |
|---|---|---|---|---|---|
| `MXFP4_MOE` | 53.4 GB | **3.53** (3.54) | **3.64** ± 0.43 | 6-7 tok/s on varied text | 10-12 tok/s |
| `IQ2_S` | 28.8 GB | 14.6 (17.37) | 17.30 ± 2.98 | 24-26 tok/s, but loops | 66-72 tok/s |
| **`IQ2_XXS`** | 28.95 GB | 9.92 (9.52) | 9.76 ± 1.63 | **19.5-20.6 tok/s on code** | **291-350 tok/s** |

Text: the first 512 tokens of a text about the bicycle. Mantissa's first number is over 511 tokens,
the one in brackets over 2 blocks of 128, the same scheme as `llama-perplexity` with `n_ctx 256`. The two engines
differ within the uncertainty. `IQ2_XXS` was measured at 9.92 with Q8_0 dense weights; with Q5_0 it is 9.77.

- **`IQ2_S` is broken, and it is the file, not the engine.** In chat its reasoning loops; with `MXFP4_MOE` the same
  prompt wrote a working HTML game. Both engines give it the same bad perplexity. AtomicChat's model card marks it
  experimental; `IQ2_XXS` is their calibrated quant and keeps the dense parts in Q8_0.
- **Check any new quant of this model with `llama-perplexity` before trusting it.** A 2-bit file can look fine for a
  few sentences and fall apart in long reasoning.
- **Unsloth** has since published UD-Q4_K_XL (53.4 GB) and UD-Q8_K_XL (58 GB), plus the MTP head in Q8_0 (3.53 GB)
  and BF16 (5.11 GB). Q4_K_XL is as big as `MXFP4_MOE`, so on this laptop it should run like it, around 7 tok/s (an
  estimate, not measured). What would help is a Q2 or Q3 under about 24 GB.

### Dense weights: Q8_0, Q5_0 or Q4_0

The dense weights sit on the GPU. Shrinking them leaves room for more experts there (`NEMO_DENSE_Q`):

| | Q8_0 (file) | **Q5_0** | Q4_0 |
|---|---|---|---|
| Perplexity, bicycle text | 9.92 | **9.77** | 10.80 |
| Perplexity, code | 11.36 | 11.54 | – |
| Perplexity, technical prose | 7.55 | 7.65 | – |
| Experts cached | 671 | 1,379 | 1,630 |
| Answer on code | 16.82 tok/s | **19.61 tok/s** | 19.96 tok/s |

Q5_0 costs 1.2-1.6% perplexity on code and technical prose (on the bicycle text it improves, which is noise) and gives
**+17%**. Q4_0 adds only 2% more speed and loses too much quality. Q5_0 is the default.

---

## 6. Speed

### 6.1 Answer on code

The fair comparison, alternating runs on the same code prompt, 300 tokens greedy:

| Date | Mantissa | llama.cpp (`-ngl 99 -ot exps=CPU -t 12`) |
|---|---|---|
| 18 Dec, start of day | 7.7 tok/s | 12.15 tok/s |
| 18 Dec, after unpinning threads and the mutex-free pool | **17.35 tok/s** (dense Q8_0, same weights as llama.cpp) | 14.01 / 13.09 / 14.38 tok/s |
| 18 Dec, with dense Q5_0 and top-k attention | 19.5-20.6 tok/s | not rerun |

Lane threads (`NEMO_CPU_THREADS`), shipped build: 8 → 20.57, 9 → 19.79, 10 → 20.48, 12 → 19.54, **16 → 11.92** tok/s.
Between 8 and 12 it is noise; at 16 the two low-power E-cores join and the whole layer waits for them.

### 6.2 Prompt and answer at long context

Repeating prompt, 120 tokens out, greedy:

| Context | Prompt, top-k / full attention | Answer, top-k / full | GPU wait per token, top-k / full |
|---|---|---|---|
| 4K | 291 / 256 tok/s | 24.3 / 24.3 tok/s | 15.7 / 15.8 ms |
| 16K | 345 / 328 tok/s | 21.9 / 21.9 tok/s | 15.8 / 19.1 ms |
| 32K | 350 / 283 tok/s | **24.2 / 19.1 tok/s** | 16.5 / 22.9 ms |
| 64K | **324 / 201 tok/s** | **23.3 / 17.3 tok/s** | 17.4 / 31.0 ms |

llama.cpp on the same prompts, `-no-cnv --ignore-eos`: prompt 147-164 tok/s at 4K, 302-305 at 16K, 319-364 at 32K,
363 at 64K; answer 25.3 at 4K and 16K, 22.0 at 32K, 24.4 at 64K.

Top-k attention (`NEMO_ATTN_IDX`, on by default) uses three kernels: one compacts the positions the indexer marked into
a list (a prefix sum with ballots; under 2,048 positions it takes them all in order), and two compute the scores and
the output on that list only. The top-k marks exactly 2,048 positions (radix select), so the compaction is safe. On
short prompts the text it writes is identical to full attention.

---

## 7. Long context

The model is trained up to 1M tokens, and 128K loads on this laptop. Speed holds (section 6.2). Quality is the
problem.

Test: a long text made of code files, with a question about the first file.

| Context | Mantissa | llama.cpp |
|---|---|---|
| 4K | right | – |
| 16K | right | – |
| 32K | wrong | wrong, generic and looping |
| 64K | wrong | wrong, repeats the questions |

At 32K and 64K llama.cpp doesn't find the first file either: it is a limit of this model (a preview, at 2 bits), not of
the engine. That is why the shipped config stops at 32K even though 128K loads.

One case to watch: at 16K, greedy, with top-k attention, an answer repeated a sentence that full attention did not.
It is a single case, and the shipped config samples at temperature 0.7. If you see it, `NEMO_ATTN_IDX=0` goes back to full
attention.

---

## 8. MTP: why it doesn't pay off here

**The problem:** the GGUFs don't include the MTP head, and llama.cpp doesn't support MTP for this model.

**Getting the head:** the `mtp_*` tensors were read from the original safetensors on Hugging Face with HTTP range
requests, fetching only those slices and not the whole checkpoint. `tools/nemochonk_mtp_gguf.py` turns them into a
GGUF of about 1.8 GB, and `--mtp FILE` loads it. The implementation follows vLLM PR 68198.

**How it works:** the head guesses 1, 2 or 3 tokens past the one just written, and the model checks them all in one
pass. If it gets 2 of 3 right, one pass yields 3 tokens.

| When | Build | Prompt | Guesses | Accepted | Tokens per step | With MTP | Without |
|---|---|---|---|---|---|---|---|
| 17 Dec | IQ2_S | repeating | 3 | 72% | 3.2 | ~24 tok/s | ~24 tok/s |
| 17 Dec | IQ2_S | repeating | 1 / 2 | 85% / 81% | 1.86 / 2.6 | – | – |
| 18 Dec 03:22 | early | code | 3 | 58.4% | 2.75 | 6.6-7.2 | 7.68 |
| 08:45 | RAM tier | code | 3 | 58.4% | 2.75 | 11.27 | 12.4-13.1 |
| 10:05 | 82e9aee | code | 1 / 2 / 3 | 74.9 / 63.3 / 58.4% | 1.75 / 2.27 / 2.75 | 16.28 / **17.70** / 16.50 | 16.29 |
| 10:35 | dense Q5_0 | 16K | 2 | 61.1% | 2.22 | 18.90 | **21.79** |
| 10:40 | dense Q5_0 | 64K | 2 | 50.0% | 2.00 | 13.21 | **16.65** |
| 11:37 | top-k + Q5_0 | 20K | 2 | 45.2% | 1.90 | 18.68 | about 24 |

**Why it loses.** With a dense model, checking 3 tokens costs almost the same as writing one: the same weights are read
once. Here **every token picks its own 10 experts**, so checking 3 tokens means up to 30 different experts per layer
instead of 10. In the measurements the CPU lane computed **24-52% more experts**, and the lane is the bottleneck. The
extra work eats the gain from the accepted tokens. At long context acceptance drops (45-61%) and MTP slows things
down: +9% on a short code prompt, -13% to -21% at long context. It is off unless `--mtp` is given.

**What might make it worth it** (not done):
- Adaptive MTP: guess only when the head is confident, stop when it misses. Estimate: +10-20% on predictable text, no
  loss elsewhere.
- Check only guesses whose experts are already cached on the GPU.
- Unsloth's official MTP head might be accepted a bit more often. Untested.

---

## 9. What profiling showed

Tools: Nsight Systems, WPR/ETW with Windows symbols (as administrator), the engine's `NEMO_PROFILE`, Windows counters.

### 9.1 Admin profile, early build (25.6 s of writing, 299 tokens)

**Lane threads:**

| Where the time goes | % |
|---|---|
| Spinning, waiting for the next layer | 43.2 |
| IQ2 dot products | 36.0 |
| Page faults from disk | 6.3 |
| Other page faults | 4.0 |
| ntdll | 4.4 |
| DPCs | 1.8 |
| Working set trim | 1.2 |

Why they leave the core: DPC or quantum end 57.9%, page faults colliding with other threads 22.9%, page faults from
disk 13.3%, waiting on the pool 4.3%.

**Main thread:**

| Where the time goes | % |
|---|---|
| Waking the other threads (`KeAlertThreadByThreadIdEx`) | 40.8 |
| IQ2 dot products, helping the lane | 16.5 |
| `Pool::run` | 15.0 |
| CUDA driver | 12.6 |
| Page faults from disk | 2.9 |
| Graphics driver | 2.1 |

**Prefetch thread:** almost all inside `MiPrefetchVirtualMemory`. When it stops, 80.7% of the time it is a page fault
from disk.

Three findings came out of this:
1. Lane threads spent **43% spinning**, and were taken off their core mostly by DPCs and quantum ends. **Pinning each
   thread to a core was hurting**: when Windows gave that core to something else, the whole layer waited. Unpinned:
   **+16%** (14.57 → 16.93 tok/s).
2. The main thread spent **41% waking the others**. The pool now has no mutex: idle threads sleep on the work counter
   itself. Together: **17.35 against llama.cpp's 14.01**, the first time ahead on code.
3. The SSD was busy only **9%** of the time ([section 10](#10-the-ssd)).

### 9.2 Disk reads (a run at 8.87 tok/s, 33.8 s of writing)

- 33,040 reads, 6,212 MB, 978 reads per second, 184 MB/s.
- Sizes: 55% up to 64 KB, 15% up to 256 KB, 29% up to 1 MB.
- Service time: mean 0.41 ms, p95 0.83, p99 1.46, max 12.3.
- Max queue 21, mean 0.40. **Disk busy only 9% of the time.**
- All paging reads, half of them synchronous: the thread waits.
- The prefetch thread does 16,699 reads (5.2 GB); the other threads about 16,341 page faults of 64 KB, **about 54 per
  token**.

The disk isn't saturated, but every page fault stops a lane thread, and with it the whole layer.

### 9.3 Final profile (shipped build, 49 ms per token)

| | ms per token |
|---|---|
| CPU computing the experts the cache misses | 26 |
| of which the GPU waits, between `k_combine` and `k_add` | ~22 |
| Actual GPU work | 9 |
| Launches and syncs on the main thread | ~14 |

Main thread busy 88%. Disk: about 25 MB and 134 page faults from disk per token, free RAM at zero.

**Repeating text against code:** each expert costs the lane 0.27 ms on repeating text and 0.54-0.61 ms on code. The
whole difference is the SSD.

---

## 10. The SSD

`NEMO_DISK_BENCH=1` reads experts from the model file the way the engine does. MB/s, mean ms per read in brackets:

| Read size | 1 at a time | 4 in parallel | 16 | 32 |
|---|---|---|---|---|
| 128 KB | 712 (0.18) | 713 (0.70) | 698 (2.86) | 689 (5.79) |
| 832 KB | 1,743 (0.47) | 2,081 (1.56) | 2,092 (6.20) | 2,114 (12.26) |
| 4 MB | 4,213 (0.95) | 4,449 (3.59) | 4,369 (14.6) | 4,348 (29.2) |

Memory-mapped, 832 KB reads: 618 MB/s with one thread, 5,262 with 12. As administrator, nearly the same (806 and
6,317).

- Speed depends on the **size** of each read, not on how many run at once: more reads in parallel don't help. An NVMe
  SSD normally scales with queue depth.
- The most likely cause is **software BitLocker**: the CPU decrypts every read. We don't recommend turning it off;
  it is worth knowing if your own numbers look like these.
- This is why the engine's own RAM tier with 128 KB reads lost: 700 MB/s against Windows' page faults, which reach
  5 GB/s across threads.

---

## 11. What didn't work

| Attempt | Setting | Result | Why |
|---|---|---|---|
| Experts copied to private memory | `NEMO_ARENA_GB` | no stable gain | the memory taken from Windows' cache was missed elsewhere |
| Experts locked in RAM | `NEMO_LOCK_GB` | no gain | same |
| Minimum working set | `NEMO_WS_GB` | no gain | same |
| Bigger batch alone | `NEMO_BATCH` | +13% | not enough alone, and batch 2048 shrank the VRAM cache (fixed later) |
| Splitting the lane's experts with the GPU | `NEMO_SPLIT` | slower | copying them to the GPU costs more than computing them on the CPU |
| MMQ for the generated token | `NEMO_GEN_MMQ` | slower | MMQ pays off only with many tokens |
| IQ2 grid read with gathers | `MANTISSA_IQ2_VAR=3` | no gain | – |
| Longer spin, or umwait | – | 21.4-25.2, noise | – |
| The engine's own RAM tier | `NEMO_TIER` | 7.4-8.5 against 13.4-14.8 tok/s | small reads are slow on this SSD |
| RAM tier in chunks across threads | – | worse than whole reads | same |
| Dense weights in Q4_0 | `NEMO_DENSE_Q=4` | +2% speed, perplexity 10.80 | too much loss |
| MTP | `--mtp` | +9% on a short prompt, -13% to -21% at long context | [section 8](#8-mtp-why-it-doesnt-pay-off-here) |
| Freeing RAM for weights already on the GPU | `NEMO_RAM_FREE` | 15% fewer SSD reads, same speed (17.9 vs 18.1) | page-fault latency matters, not volume |
| Picking admissions while the GPU runs the next layer | ff483fa | 21.05 against 21.33 | reverted |
| 16 lane threads | `NEMO_CPU_THREADS` | 11.92 against 19.5-20.6 | the low-power E-cores slow the whole layer |
| Threads pinned to cores | `NEMO_CPU_PIN` | -16% | off by default |

Also measured on the kernels (`NEMO_LANE_BENCH2`, random experts): **IQ2 on the CPU is 3× slower per byte than MXFP4**
(4.3 GB/s against 14). IQ2 looks up a grid vector for every 8 weights; MXFP4 doesn't.

---

## 12. Bugs found and fixed

| Bug | Symptom | Fix |
|---|---|---|
| 4-D tensor shapes | weights read wrong | dimension order as the GGUF stores it |
| RAM tier threads not joined | crash on exit, 0xC0000409 | a destructor that stops and joins them |
| RAM tier's 128 KB reads | tier slower | whole reads, tier off by default |
| Next-layer guess changed the output | different text with `NEMO_GUESS` | the guess only reads now |
| Data races in the pool, found with TSAN | rare wrong results | atomic counters |
| 25 s pause after the loop guard | chat stalls | recurrent state checkpoints |
| Batch 2048 shrank the expert cache | fewer experts in VRAM | mixer buffers 256 rows wide (`NEMO_PCH`) |

---

## 13. Benchmarking pitfalls we hit

These cost real time. If you benchmark a big MoE on a machine where it doesn't fit in RAM, they will probably cost you
too.

1. **A repeating prompt lies about answer speed.** It picks the same experts again and again, they stay in RAM, and
   the SSD never shows up. We measured 21-25 tok/s that way while code ran at 5-6. Measure answers on varied text,
   such as code, from the start.
2. **A 6-token prompt lies too.** `MXFP4_MOE` gave 13 tok/s after a 6-token prompt and 6-7 on varied text.
3. **Run-to-run noise is huge** when the file doesn't fit in RAM: 9-18 tok/s for the same build, depending on what
   Windows' cache holds. Alternate runs between the two engines and compare medians.
4. **`llama-completion` without `-no-cnv` starts in chat mode**: it applies the template and truncates the prompt. Our
   first long-context comparisons were wrong because of it (a 16K or 32K prompt became 11,876 tokens).
5. **Without `--ignore-eos`** llama.cpp stops at the first end of text and the answer speed can't be measured.
6. llama.cpp always prints `failed to fit params to free device memory ... abort`. It is only a warning; it runs.
7. **Reading a profile:** counting context-switch stacks as CPU time made it look like 58% went to the kernel. With
   symbols, and timer samples separated from context-switch samples, the picture was section 9.1.
8. **Check what you think you found is new.** Twice an "idea" (balancing P- and E-cores, fast thread wake-up) turned
   out to be already in the engine.
9. **A bad quant looks like an engine bug.** Before blaming the engine for `IQ2_S`'s loops, perplexity in both engines
   showed it was the file.

---

## 14. Engine settings

Environment variables of `mantissa-nemochonk`, set through the config's `env`. In bold the ones the shipped config
([mantissa-mistral5-nano.json](mistral5-nano/mantissa-mistral5-nano.json)) changes.

| Variable | Default | What it does |
|---|---|---|
| **`NEMO_CPU_THREADS`** | P-cores; **12 in the config** | the CPU lane's threads |
| **`NEMO_BATCH`** | 256; **2048 in the config** | prompt tokens per batch, up to 4096 |
| **`NEMO_DENSE_Q`** | Q8_0; **5 in the config** | dense weights on the GPU in Q5_0 (5) or Q4_0 (4) |
| `NEMO_ATTN_IDX` | on | attention only on the indexer's top-k; 0 for full attention |
| `NEMO_RAM_FREE` | off | drops from RAM the pages of weights already on the GPU |
| `NEMO_CPU_PIN` | off | pins each lane thread to a core |
| `NEMO_GUESS` | 10 | next layer's experts asked of the file cache ahead, 0 for none |
| `NEMO_GEN_PREFETCH` | on | the lane's experts asked of Windows as soon as they are picked |
| `NEMO_PREFETCH` | on | prompt: next layers' experts read ahead |
| `NEMO_PCH` | 256 | prompt: tokens per pass in the mixers |
| `NEMO_MMQ_MIN` | 16 | prompt: minimum tokens to run an expert with MMQ |
| `NEMO_MAPPED` | on | router and sums in mapped host memory |
| `NEMO_ADMIT_ASYNC` | on | cache admissions on a separate thread |
| `NEMO_GEN_MMQ` | off | MMQ for the generated token |
| `NEMO_SPLIT`, `NEMO_SPLIT_MAX` | off | splits the lane's experts with the GPU |
| `NEMO_TIER` | off | the engine's own RAM tier, read straight from the SSD |
| `NEMO_ARENA_GB`, `NEMO_LOCK_GB`, `NEMO_WS_GB` | off | memory experiments |
| `NEMO_UP_CHUNK`, `NEMO_DN_CHUNK` | 128 / 32 | rows per task in the lane |
| `NEMO_MTP_DRAFT` | – | guesses per step with `--mtp`, 1 to 3 |
| `NEMO_CKPT`, `NEMO_CKPT_EVERY` | 8 / 128 | recurrent state checkpoints kept, and generated tokens between two |
| `NEMO_PROFILE` | off | prints where each token's time goes |
| `NEMO_LANE_BENCH2`, `NEMO_DISK_BENCH` | off | benchmarks, then exit |

---

## 15. What is left

In order of expected gain:

1. **A smaller quant, under about 24 GB.** All experts would stay in RAM and the SSD reads would go. On repeating text,
   where nothing is read from disk, the engine already does 27 tok/s: this is the biggest possible gain. Worth
   watching Unsloth and AtomicChat.
2. **More RAM.** With 48 or 64 GB the file fits: the simplest fix of all.
3. **The 22 ms the GPU waits for the CPU:** give the GPU more experts, or let it start the next layer while the CPU
   finishes.
4. **The 14 ms of launches and syncs:** put the 8 attention layers in CUDA graphs too. Delicate, because the context
   length changes every token.
5. **Adaptive MTP** ([section 8](#8-mtp-why-it-doesnt-pay-off-here)).
6. **Prompt reading at 64K**, where llama.cpp is 12% ahead.

**Honest estimate:** on this laptop, with this quant, going past 25 tok/s on code is unlikely. The model touches about
1 GB of experts per token and the RAM can't hold them all.

---

## 16. How it got here: the timeline

### Day 1, 17 December

| Time | Step | Prompt tok/s | Answer tok/s |
|---|---|---|---|
| 20:36 | first runs (MXFP4) | 0.7-3.2 | **1.6-3.3** |
| 21:14 | CPU lane | 1.3-4.3 | 3.9 → 7.1-8.2 |
| 21:20 | lane, second version | 2.7-4.5 | 5.3 → 9.4-11.7 |
| 21:35 | prompt in batches of 16 | 6.6-11.2 | 4.3-13.0 |
| 22:09 | **IQ2_S** | 18.3-28.2 | 16.0-18.2 |
| 22:23 | batches of 256, experts grouped | 30-54 | 12.5-18.5 |
| 22:26 | same engine on MXFP4 | 9.4-11.6 | 7.1-7.3 |
| 22:30-22:32 | CUDA graph, fewer launches | 54-72 | **24.8-26.3** |
| 23:01 | MTP, short prompt | ~6 | 17.4-24.2 |
| 23:37 | checkpoints | 40-68 | 18.6-25.8 |
| 00:05 | prefetch | – | up to 32 on short repeating text |
| 00:12 | context 8K-128K | – | 23.2-24.4 |
| 00:18 | **IQ2_XXS** | 69-70 | 17.2-20.1 |

"Short" prompt is 6 tokens, "long" 663. Most answer speeds here are on short or repeating prompts, so they are higher
than code would give (pitfalls 1 and 2).

- **First real run, MXFP4:** "The capital of France is" → " Paris. It is the largest city in France…" at 3.3 tok/s.
  The tokenizer matched llama.cpp token for token.
- **The CPU lane.** The first engine copied missing experts from RAM to the GPU every token: 203 ms of copies. Running
  them on the CPU, where they already are, cut copies to 3 ms and took the answer from 3.9 to 8.2 tok/s; a VNNI
  MXFP4 kernel, 1.7× faster on one core, took it to 11.5.
- **The prompt in batches.** One token at a time gave 3 tok/s; batches of 16, each expert computed once for all the
  tokens that picked it, gave 10-11.
- **IQ2_S** (28.8 GB, fits in RAM): answer 18 tok/s, prompt 24-28; batches of 256 with grouped experts took the prompt
  to 48-54; CUDA graphs and fewer launches to 25-26 / 66-72.
- **MTP, first round:** head extracted, high acceptance, no gain at 24 tok/s.
- **Kernels:** IQ3_S from 0.72 to 0.22 ms, IQ2_XS from 0.31 to 0.20 ms (088520d); IQ2_XXS and IQ3_XXS through ggml's
  dot products at 1-2 tokens, 2.3× faster (a349583).
- **Checkpoints** (6301f85): resuming after the loop guard from 25 s to 0.4 s.
- **IQ2_S quality:** reasoning loops in chat; perplexity showed the file was at fault. Switched to **IQ2_XXS**:
  perplexity 9.8 in llama.cpp, 9.5 in Mantissa, answer 18-19 tok/s. With Q8_0 dense weights the cache holds 700
  experts, against 1,870 with IQ2_S.

**First push against llama.cpp (night of 17-18).** llama.cpp's reference that night: 18 tok/s answer on repeating
text, prompt 101 tok/s at 512 tokens, 232 at 4K, 317 at 16K, 415 at 4K with `-ub 2048`.
- Prompt: the profile showed **~680 CUDA launches per prompt token**. Grouped and moved to MMQ, 16K went from 60 to
  213 tok/s (68d558f, 8dac22b). Reading the next layers' experts ahead (313c88f): 16K at 260-290, 4K at 271, and the
  answer after a 16K prompt from 6 to 14 tok/s. 8 threads filling the bounce buffers (05235ee): 4K from 205 to
  275-300, 16K to 309 with batches of 4096.
- Answer, on the repeating prompt: spinning instead of sleeping between layers (3 ms per token saved), async
  admissions, mapped memory, one launch for all cached experts. 24-25 tok/s.
- **Then the code prompt:** 5-6 tok/s, then 7.7, against llama.cpp's 12-14. The repeating prompt had been hiding the
  SSD. From here on, answer speed was measured on code only, and profiling came before more experiments.

Why Qwen 3.8 Flash Next is faster on the same laptop: its experts are fewer and larger, and its file splits better
between RAM and VRAM. Mistral picks 10 of 512 experts in every layer, so it touches many more distinct pages of the
file.

### Day 2, 18 December

Start: **7.7 against llama.cpp's 12.15 tok/s** on the code prompt.

1. **The engine's own RAM tier** (`NEMO_TIER`): read experts from the SSD into a cache of its own instead of Windows'
   page faults. v1 (bfbfd39) +25-30% but crashed on exit; v2 with 128 KB chunks across threads (2a16dd2) 7.4-8.5
   against 13.4-14.8 without. The disk bench explained why (section 10). v3 whole reads, off by default (7092c56).
2. **Admin profile** with WPR/ETW (section 9.1).
3. **Unpinned threads, mutex-free pool** (e15c03f): 14.57 → 16.93, then **17.35 against 14.01**. First time ahead.
4. **MTP, second round:** two guesses +9% on the short prompt (17.70 against 16.29), slower at long context.
5. **Dense weights in Q5_0** (cdd0448): +17%.
6. **Long context** before top-k attention: prompt 312 / 325 / 275 / 194 tok/s and answer 23.7 / 21.8 / 19.4 / 16.7 at
   4K / 16K / 32K / 64K. Both fell with context because attention reread every position, even the ones the indexer
   had dropped.
7. **Top-k attention** (fae5f60): +61% prompt and +35% answer at 64K (section 6.2).
8. **Last tries:** thread count, `NEMO_RAM_FREE` (c6e7d53, off by default in 6d19fcf), admissions during GPU work
   (ff483fa, reverted in 066a7d1). MTP removed from the shipped config.

---

## 17. Appendix: every llama.cpp run

`llama-completion` from PR 35028, commit 14e7c7a, always with `-m …IQ2_XXS.gguf -ngl 99 --temp 0`.

| When | Options | Prompt | Prompt tok/s | Answer tok/s |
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

The chat-mode runs are the wrong ones from pitfall 4, kept for completeness. The first day's runs come from the work
notes, not from logs.

---

## 18. Credits

- [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF) for the GGUFs, and
  [Unsloth](https://huggingface.co/unsloth) for theirs.
- llama.cpp [PR 35028](https://github.com/ggml-org/llama.cpp/pull/35028), the reference for the architecture and for
  every comparison, and ggml's IQ2 dot products and MMQ kernels, which Mantissa uses.
- vLLM, for the model's code and PR 68198, the reference for MTP.
- Mistral AI for the model.

# Inkling 2 Mini: earlier measurements

> Kept as it was measured, with earlier engines. For the current engine see [the guide](../../docs/models/inkling-2-mini.md).

<p align="center"><a href="#against-other-engines"><img src="inkling2-mini-8gb-2026-12-12.svg" alt="Inkling 2 Mini UD-Q4_K_XL on an RTX 5070 Laptop 8 GB at a 128K context, decode after a 5,500-token prompt and reading that prompt: Mantissa 39.8 tok/s and 1,155 tok/s; llama.cpp b13171 with the best settings that fit 19.4 and 564; the original maya-inkling-mini 14.1 and 812 on 2026-12-02; Unsloth Studio's llama.cpp with its automatic settings 8.4 and 294" width="860"></a></p>

## Against other engines

Every engine on Unsloth's **UD-Q4_K_XL** on the laptop above, on 2026-12-12 (driver 621.47, the median of 3 runs), with no drafter. A 128K context, greedy, 512-token answers, a cold prompt every run, one engine at a time on an idle GPU. The prompts are 53 tokens, 5,500 tokens (`docs/SETTINGS.md`) and 37,000 tokens of real source code, the same tokens for every engine. Mantissa (`86d3670`) ran plug and play (`--model` and `--max-context` only). llama.cpp b13171 ran with the best settings that fit in 8 GB: the experts of looped layers 6–8 on the GPU, `-b 2048 -ub 1024`, a q8_0 KV cache and flash attention. Unsloth Studio's own llama.cpp, b13099, ran with the flags Studio launches. The original engine was measured on 2026-12-02 and is no longer on the laptop ([the exact commands](../inkling2-mini/README.md#2026-12-12-llamacpp-b13171-and-unsloth-studios-b13099)).

### Reading prompts

| Engine | 5,500 tokens | 37,000 tokens |
|---|---:|---:|
| **Mantissa 2.0.2 dev** | **1,155 tok/s** | **1,359 tok/s** (27 s) |
| llama.cpp b13171, best settings that fit | 564 tok/s | 530 tok/s (1 min 10 s) |
| The original maya-inkling-mini, 2026-12-02 | 812 tok/s | |
| Unsloth Studio's llama.cpp b13099, its automatic settings | 294 tok/s | 381 tok/s (1 min 37 s) |

### Decoding speed

| Engine | After a 53 / 5,500 / 37,000-token prompt |
|---|---:|
| **Mantissa 2.0.2 dev** | **44.2 / 39.8 / 34.2** |
| llama.cpp b13171, best settings that fit | 19.6 / 19.4 / 17.9 |
| The original maya-inkling-mini, 2026-12-02 | – / 14.1 / – |
| Unsloth Studio's llama.cpp b13099, its automatic settings | 10.8 / 8.4 / 5.3 |

What it says:

* **Decode:** 1.9–2.3× llama.cpp's best settings at 128K, 4–6.5× Unsloth Studio's automatic settings, and about 2.8× the original engine, which ran 59% of the expert picks on the CPU on this laptop.
* **Reading prompts:** 2.0–2.6× tuned llama.cpp at 128K. On 2026-12-02 llama.cpp b12858 read the two prompts at 851 and 880 tok/s with `-ub 2048`; b13171 asks 2.7 GB of VRAM for that prompt buffer and doesn't start with it even with one looped layer on the GPU, so it reads in steps of 1,024 tokens. Its decode is a little faster than b12858's 17.1 / 18.3 / 16.6.
* **With a 16K context**, on 2026-12-02 with b12858, llama.cpp fit more experts on the card and got closer: its best settings decode at 20–22 tok/s on UD-Q3_K_XL and UD-Q4_K_XL, and read the 5,500-token prompt at 906–1,004 tok/s, a tie. Mantissa wasn't run at 16K.

The 2026-12-02 rows, UD-Q3_K_XL, Unsloth Studio with its drafter on and llama.cpp's own LRU expert cache among them, are in the [bench notes](../inkling2-mini/README.md).

## Drafting

On 8 GB Mantissa decodes without a drafter. Thinking Machines' DSpark drafter helps only where every expert is in VRAM: on the 8 GB laptop it decoded 17–18 tok/s against 32 without it, since drafted tokens pull many more experts to the CPU. On a 24 GB card it helps, up to 212 tok/s ([On other card sizes](#on-other-card-sizes)).

## On other card sizes

The smaller cards here are simulated: the laptop or an L4 with part of its VRAM held back.

**The laptop as a smaller card.** VRAM taken at start with `IK2_BALLAST_MIB`, plug and play, UD-Q4_K_XL, 128K context, the 5,500-token prompt:

| Card | Free VRAM at load | Prompt | Decode |
|---|---:|---:|---:|
| 8 GB (the laptop as it is) | 6.84 GiB | 1,155 tok/s | 39.8 tok/s |
| ~6 GB | ~5.3 GiB | 241 tok/s | 27.4 tok/s |
| 4 GB | ~3.6 GiB | 468 tok/s | 24.8 tok/s |

The 8 and 4 GB rows are from 2026-12-12, the median of 3 runs; after a 53 and a 37,000-token prompt the 4 GB case decodes 27.1 and 21.7 tok/s and reads the long prompt at 501 tok/s. The 6 GB row is from an earlier build, whose prompt reading was slower. With 2.8 GiB free the engine doesn't start: the cache needs a floor next to the dense weights. More rows are in the [bench notes](../inkling2-mini/README.md#the-laptop-as-a-smaller-card).

**Three engines on one card, from 24 GB down to 4 GB.** A Colab NVIDIA L4 (23 GB, 6 cores / 12 vCPU), every engine with a 131K context, the same 5,500-token prompt and 512 tokens to write, with no drafter. Smaller cards were made by holding the rest of the VRAM, the same for every engine, and every engine started as a new user would start it: the original maya-inkling-mini with only `IK2_KV=fp8`, llama.cpp with only the model and the context. All three load the same **UD-Q4_K_XL** file (17.6 GB). Decode in tok/s:

<p align="center"><img src="inkling2-mini-l4-engines.svg" alt="Out of the box, decode speed on one NVIDIA L4 with VRAM held back to act as 24, 16, 12, 8 and 6 GB cards. Mantissa: 47.2, 42.2, 37.0, 25.4, 16.4 tok/s. Original maya-inkling-mini as it starts: 46.7, 7.0, 11.4, 11.4, 5.9. Plain llama-server: 34.1, 9.7, 3.5, then does not start." width="860"></p>

| Free VRAM | **Mantissa** | Original maya-inkling-mini | llama.cpp, default `llama-server` |
|---|---:|---:|---:|
| 24 GB (whole card) | **47.2** | 46.7 | 34.1 |
| 16 GB | **42.2** | 7.0 | 9.7 |
| 12 GB | **37.0** | 11.4 | 3.5 |
| 8 GB | **25.4** | 11.4 | doesn't start |
| 8 GB, 4 CPU cores | **20.8** | 6.6 | doesn't start |
| 6 GB | **16.4** | 5.9 | doesn't start |
| 4 GB | **14.1** | 5.8 | – |

What it says:

* **On the same file, out of the box, Mantissa is ahead from 16 GB down:** 2–6× the original engine started without its 8 GB settings, and llama.cpp's defaults don't start below 12 GB. At 24 GB it ties the original, since both keep every expert in VRAM.
* **Prompt reading is ahead down to 6 GB and behind at 4 GB:** 1,392–1,622 tok/s from 16 to 8 GB, 893 at 6 GB, 375 at 4 GB against the original's 679.
* **Differences under ~5% are ties.** llama.cpp's defaults don't fit a 131K context at 8 GB or less; tuned offload isn't measured on the L4.

Mantissa's column is from 2026-12-02 with the [L4 notebook](../inkling2-mini/colab-l4-main-refresh.ipynb), the others from 2026-12-01. The L4 is a 72 W server card on a 6-core VM, so real cards with the same VRAM and a desktop CPU should all do better. With about 7 GiB or more free, prompts are read in 8,192-token chunks, which can cost 3–9% of the decode in the 8, 12 and 16 GB rows, for prompts up to 55% faster. Full table with prompt speeds, versions and commits: [bench/inkling2-mini](../inkling2-mini/README.md#2-nvidia-l4-on-colab-three-engines). The [plug and play notebook](../inkling2-mini/colab-plug-and-play.ipynb) shows what the engine picks on each card size.

**24 GB: the original engine's path.** All 3,072 experts, the dense weights and an FP8 KV cache fit on one 24 GB card, with up to 344K context. The original project measured on one RTX 3090 at 300 W, UD-Q4_K_XL:

| Text, greedy | Plain decode | With the DSpark drafter | llama.cpp b12590 |
|---|---:|---:|---:|
| Prose | 126 tok/s | 131 tok/s | 57.0 tok/s |
| New code | 125 tok/s | 149 tok/s | |
| Editing a document | 124 tok/s | 212 tok/s | |
| A 64K-token document | 104 tok/s | 125 tok/s | 42.7 tok/s |

The configs for that path are in [`docs/inkling2-mini/`](../../docs/inkling2-mini), and the [guide](../../docs/INKLING2-MINI.md) has the build and how the kernels work. The original project has kept going since: it also runs ISTA's GSQ-RCO quants and a `Q8_0` DSpark drafter, which Mantissa doesn't have yet. For a 24 GB card and no need for the 8 GB work, [the original project](https://github.com/alesha-pro/maya-inkling-mini) is the place to look.

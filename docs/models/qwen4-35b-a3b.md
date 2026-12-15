# Qwen4-35B-A3B on Mantissa: the full guide

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen; 35B parameters, 3B active, Apache 2.0) runs on Mantissa's `mantissa` engine from a GGUF as it is: [unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), ISTA-DASLab's GSQ-RCO, or a fine-tune. It is made for one 8 GB GPU with 16–32 GB of RAM. With the setup's choice on 8 GB, **GSQ-RCO IQ3_XXS**, and DFlash 2, its default drafter, Mantissa writes code at 113 tok/s on an 8 GB laptop GPU and decodes chat at 72–97 tok/s. On the same file Strata 0.2.29 with DFlash 2 and its experts in RAM decodes 76–108, Unsloth Studio 30–31 and llama.cpp 28.

Back to the [README](../../README.md) · the other model: [Inkling 2 Mini](inkling-2-mini.md) · every flag: [SETTINGS.md](../SETTINGS.md#qwen4-35b-a3b) · the setup in detail: [SETUP.md](../SETUP.md)

- [At a glance](#at-a-glance)
- [Why this exists](#why-this-exists)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [Limits](#limits)

<p align="center"><a href="#against-other-engines"><img src="../../assets/qwen4-35b-8gb-bench.svg" width="860" alt="Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an RTX 5070 Laptop 8 GB at a 64K context, every engine on the same file: after a 6,700-token prompt Mantissa 2.0.2 decodes at 96.5 tok/s with DFlash 2, Strata 0.2.29 at 91.7 with DFlash 2 and its experts in RAM, Unsloth Studio at 30.3 and llama.cpp b13171 at 27.5; they read that prompt at 2,573, 2,310, 536 and 1,275 tok/s"></a></p>

## At a glance

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, decode** | GSQ-RCO IQ3_XXS, DFlash 2: 113 tok/s writing code, 72–97 on chat, 178 on structured output (JSON). On the same file Strata 0.2.29 decodes 76–108 with DFlash 2 and its experts in RAM, Unsloth Studio 30–31 and llama.cpp 28 | The experts a conversation uses most stay in VRAM and move as it goes. The CPU computes the ones that miss. A drafter proposes tokens, and the model checks every one |
| **8 GB laptop, reading a prompt** | GSQ-RCO IQ3_XXS: 2,100 / 2,573 / 2,957 tok/s on 2.5K / 6.7K / 21K tokens, about 2× llama.cpp's speed and 11–19% faster than Strata | The prompt's experts run in Strata's fused int8 kernels, its dense projections on int8 tensor cores, in big chunks |
| **8 GB laptop, a 128K context** | UD-IQ4_XS, DFlash 2: 50–54 tok/s after a 120K–126K-token prompt, with no out-of-memory. A needle at 120K is found | The KV cache past a window kept in VRAM streams from RAM, and its RAM copy only grows as the conversation does |
| **16 GB of RAM** | GSQ-RCO IQ3_XXS: 41 tok/s in a conversation with 4 GiB of experts in RAM, 58 with 6 GiB. 1M tokens of context fit | The RAM keeps a cache of the experts the conversation uses and reads the others from the SSD |
| **Quality** | GSQ-RCO IQ3_XXS: a KL divergence of 0.0271 nats from llama.cpp with a full-precision (F16) KV cache, against 0.0257 for llama.cpp's own 4-bit cache on the same file | The model is computed as the GGUF holds it |
| **Pictures** | Read by the model's own vision tower. A description took 6.7 s on the laptop | The image encoder borrows VRAM from the expert cache only while it runs |

Measured on the laptop below, and on cards from 6 to 96 GB simulated on a cloud GPU ([On other card sizes](#on-other-card-sizes)). Numbers from other cards are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

## Why this exists

Qwen4-35B-A3B is a 35B mixture of experts: 40 layers of 256 experts, 8 per token, 11.3 GiB of experts in GSQ-RCO IQ3_XXS. On an 8 GB card the usual answer is to push the experts to the CPU, and on the 8 GB laptop that means 30 tok/s with Unsloth Studio's automatic settings on the same file, and 28 with llama.cpp tuned by hand.

Mantissa is built for that card:

* **Two drafters.** DFlash 2 drafts by default. The MTP drafter from Qwen's updated layer stays installed, so Drafting Auto on the Models page can take turns between them by the text. The model checks every drafted token.
* **The expert cache follows the conversation.** The experts the text uses most move into VRAM as it goes, and the CPU computes the ones that miss.
* **Prompts in Strata's fused int8 kernels,** in chunks of equal size: up to 29% faster than before 2.0.1.
* **Long contexts on a small card.** The KV cache is 4-bit and all in VRAM up to 128K on 8 GB, and streams from RAM beyond, up to 1M.
* **16 GB of RAM works.** The RAM keeps a cache of the experts and reads the others from the SSD.
* **Any GGUF of the model.** Unsloth's, ISTA-DASLab's or a fine-tune, its header checked before the download.
* **Tuned for your PC.** Tune for this PC measures a few engine settings in about 5 minutes and keeps only what is surely faster.

## Benchmarks

All on an HP Omen laptop: RTX 5070 Laptop GPU 8 GB (PCIe Gen5 x8, 50 W by default and up to 75 W with Dynamic Boost), Core Ultra 9 285H, 32 GB of RAM, Windows 11, CUDA 13.5. On this laptop runs vary by 10–20% with the temperature of the GPU and of the CPU and with what Windows is doing, so the arms of every comparison below ran interleaved where they could. Mantissa's numbers in [Against other engines](#against-other-engines) and [Drafting](#drafting) are from warm starts, as the app runs: the server answers a short question at load, and the expert cache starts from the experts the last runs used.

### Against other engines

Every engine on the same file, ISTA-DASLab's **GSQ-RCO IQ3_XXS**, on the laptop above. A 64K context, everything through each engine's OpenAI-compatible server and measured the same way by the client: 256 greedy tokens, thinking off, prompts of 65, 2,535, 6,668 and 21,052 tokens and a 70-token code prompt, each starting with a line of its own so no engine answers from a prompt cache. One engine at a time on the GPU; medians, in tok/s.

* **Mantissa 2.0.2** with the setup's config: DFlash 2, its default drafter, and the NVFP4 KV cache the setup writes on RTX 50 cards, through the app's server, every start warm: one start to prime it, then 3 starts of 3 runs each, medians of the 9 ([`bench/engines_warm.py`](../../bench/engines_warm.py)). The decode was measured on 2026-12-13 with the code of the release (`5dbac48`, its two decode switches on, as 2.0.2 ships them), the prompt reading the same afternoon with `af8a3afa`, before that change, which changes only the decode.
* **Strata 0.2.29**, its Qwen engine 0.1.77, the latest one it offers, measured on 2026-12-13 in the same session as Mantissa's prompt reading, the same way: our GGUF brought in as Strata's own custom build, DFlash 2 set in its run config, RadixArk's drafter as Strata downloads it. Its expert arena held every expert in RAM on two of the three starts; Strata uses it only when 7 GiB of RAM stay free beside it, about 18 GiB in all. The table gives those two starts, 6 runs; the third start, without the arena, is below.
* **Unsloth Studio** 2026.12.3 with its automatic settings, on 2026-12-09.
* **llama.cpp b13171** as llama-server with the settings found fastest on this laptop: `-fa on -b 4096 -ub 4096 --fit on -np 1 --jinja`, without a drafter, its fastest ([below](#llamacpp-with-qwen4s-mtp-drafter)). Measured on 2026-12-12, interleaved with Mantissa.

#### Reading prompts

| Engine | 2,535 tokens | 6,668 | 21,052 |
|---|---:|---:|---:|
| Mantissa 2.0.2 | **2,100** | **2,573** | **2,957** |
| Strata 0.2.29, engine 0.1.77, experts in RAM | 1,766 | 2,310 | 2,607 |
| llama.cpp b13171 | 1,002 | 1,275 | 1,429 |
| Unsloth Studio | 500 | 536 | 498 |

#### Decoding speed

| Engine | After a 65 / 2,535 / 6,668-token prompt | Writing code |
|---|---:|---:|
| **Mantissa 2.0.2**, DFlash 2 | 72.2 / 95.0 / **96.5** | **113.1** |
| Strata 0.2.29, DFlash 2, experts in RAM | **75.9** / **96.0** / 91.7 | 107.6 |
| Strata 0.2.29, DFlash 2, experts from the files | 63.2 / 80.4 / 77.9 | 88.6 |
| Unsloth Studio, its automatic settings | 30.6 / 29.8 / 30.3 | 30.2 |
| llama.cpp b13171, tuned settings | 28.0 / 27.9 / 27.5 | 28.3 |

What it says:

* **Decode:** against Strata with its experts in RAM, both drafting with DFlash 2, Mantissa is 5% faster after the 6,668-token prompt and on code, level after 2,535 tokens and 5% slower after the short prompt; against Strata reading its experts from the files it is 1.1–1.3× faster. 2.4–3.7× Unsloth Studio, 2.6–4.0× llama.cpp.
* **Reading prompts:** Mantissa reads 11–19% faster than Strata, 2.0–2.1× faster than llama.cpp and 4.2–5.9× faster than Unsloth Studio. 2.0.2's prompt path reads in bigger chunks, with its dense projections on int8 tensor cores ([CHANGELOG.md](../../CHANGELOG.md)).
* **The laptop's state moves these numbers.** On 2026-12-15 the release build measured 61.4 / 84.5 / 86.6 and 106.5 on code, reading 2,007 / 2,404 / 2,743, with its CPU at 83–86 °C and throttling 45–52% of the time, against 77–79 °C and 8–24% on 2026-12-13.

#### Strata 0.2.29 with its drafters

Strata 0.2.29 (engine 0.1.77, as 0.2.28) drafts on Qwen4-35B-A3B with its MTP drafter or with DFlash 2. Measured on 2026-12-10 on the same laptop, file, client and prompts, the two arms interleaved, 3 cycles, medians, in tok/s:

| Arm | Decode after 65 / 2,535 / 6,668 tokens | Writing code | Reading 2,535 / 6,668 / 21,052 |
|---|---:|---:|---:|
| Strata 0.2.29, `"drafting": "dflash2"` | 65.5 / 84.2 / 76.7 | 83.8 | 994 / 1,751 / 1,956 |
| Strata 0.2.29, `"drafting": "mtp"` | 64.0 / 67.8 / 64.0 | 69.1 | 1,019 / 1,755 / 1,895 |

* Strata's drafting was set in its run config for this file (a GGUF of Mantissa's, brought in as Strata's own custom build), and its MTP drafter built from Qwen's layer of 2026-12-07 with Strata's `tools/gsq_mtp_patch.py`. Its DFlash 2 is RadixArk's drafter, downloaded by Strata (0.79 GB).
* On this run Strata read prompts with its experts read from the model files: its setup asked for 18.3 GiB of RAM for them, and 15.6–17.0 GiB were available. Its prompt reading above is lower than with its experts in RAM for that reason; that run is in [Against other engines](#against-other-engines).
* Mantissa ran interleaved with these arms that afternoon, but not every one of its starts was warm, so its row is in [Decoding speed](#decoding-speed), measured warm with DFlash 2 on 2026-12-13.

#### llama.cpp with Qwen4's MTP drafter

The GGUF carries Qwen4's MTP layer, and llama.cpp b13171 drafts with it (`--spec-type draft-mtp`). Measured on 2026-12-12 with the tuned settings above, 2 and 3 tokens a round against no drafter, interleaved with Mantissa, the same client and prompts, 3 starts of 3 runs, medians, in tok/s:

| Arm | Decode after 65 / 2,535 / 6,668 tokens | Writing code | Reading 2,535 / 6,668 / 21,052 | Drafts accepted |
|---|---:|---:|---:|---:|
| llama.cpp b13171, no drafter | 28.0 / 27.9 / 27.5 | 28.3 | 1,002 / 1,275 / 1,429 | |
| llama.cpp b13171, MTP, 2 tokens | 22.6 / 28.6 / 27.7 | 29.8 | 1,051 / 1,166 / 1,292 | 75% |
| llama.cpp b13171, MTP, 3 tokens | 19.6 / 28.1 / 25.0 | 29.6 | 901 / 1,158 / 1,262 | 64% |
| Mantissa 2.0.2 dev, DFlash 2, the same session | **65.2** / **78.1** / **83.3** | **106.5** | **1,808** / **2,044** / **2,546** | |

With its experts in RAM llama.cpp gains at most 5% from the MTP drafter, on code, and loses up to 30% after a short prompt: checking the drafts costs about what they save. The CPU ran at 78 °C with throttling in 28% of the samples, so Mantissa's row is below its [warm-start numbers](#decoding-speed); the arms share those conditions.

### Drafting

The four Drafting settings of the Models page, Mantissa 2.0.2 dev (`86d3670`, main on 2026-12-12) with the setup's 64K config, on the laptop above, 2026-12-12. Each setting runs through the app's server, every start warm, after a start of its own to prime it; the settings interleaved, 3 cycles, medians, in tok/s ([the protocol](../../bench/drafting-modes.md)):

| Qwen4-35B-A3B GSQ-RCO IQ3_XXS | **DFlash 2**, the default | Auto | MTP drafter | Off |
|---|---:|---:|---:|---:|
| Code, 256 greedy tokens¹ | **114.8** | 100.1 | 92.3 | 58.8 |
| Chat, 384 greedy tokens | 70.5 | **75.9** | 74.8 | 60.8 |
| Math, 384 greedy tokens | **128.3** | 117.8 | 101.6 | 63.3 |
| basalt-bench conversation, temperature 0.6 | **88.2** | 83.2 | 88.0 | 62.2 |
| basalt-bench prose, temperature 0.6 | 76.6 | 80.2 | **83.6** | 64.0 |
| basalt-bench structured output (JSON) | **178.4** | 174.5 | 115.2 | 96.8 |
| **Mean of the six** | **109.5** | 105.3 | 92.6 | 67.7 |
| **Furthest behind the best** | 8.4% | 12.8% | 35% | |

¹ Code as in [Against other engines](#against-other-engines): the code prompt after the three chat prompts on the same server, 3 starts of 3 runs, medians of 9, measured on 2026-12-12 in a run of its own with the settings interleaved. Its DFlash 2 is 114.8 there against 120.1 in that table, the spread between sessions on this laptop.

<p align="center"><img src="../../assets/qwen4-drafting-modes.svg" width="860" alt="Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an RTX 5070 Laptop 8 GB, the four Drafting settings over six prompts, every start warm: mean decode 109.5 tok/s with DFlash 2, the default, 105.3 with Auto, 92.6 with the MTP drafter alone and 67.7 with drafting off; on its worst prompt DFlash 2 falls 8% behind the best drafter, on prose, Auto 13%, on code, and the MTP drafter 35%, on JSON"></p>

DFlash 2, the default, is the fastest on average: 4% ahead of Auto and 18% ahead of the MTP drafter alone, and at most 8% behind the best, on prose and chat. Auto takes turns between the two by the text and falls up to 13% behind DFlash 2 alone, on code and math. The MTP drafter alone falls 35% behind on JSON. Drafting with DFlash 2 is 1.2–2.0× faster than Off.

The MTP drafter is built from the layer Qwen updated on 2026-12-07 and proposes 2 tokens a round; DFlash 2 proposes up to 8, and wins on predictable text such as JSON. On basalt-bench's JSON prompt Mantissa decodes at 178 tok/s with DFlash 2 alone, above, and [Basalt](https://github.com/jesdga95/basalt) 0.7.1 at 191 with its own NVFP4 experts.

### Quality

<p align="center"><a href="../../bench/kld.md"><img src="../../assets/qwen4-kld-vs-llama.svg" width="860" alt="On Qwen4-35B-A3B GSQ-RCO IQ3_XXS with a 4-bit KV cache in both engines, the KL divergence from llama.cpp with an F16 cache is 0.0271 nats for Mantissa and 0.0257 for llama.cpp over 8,196 positions of English, Italian, code and a 32K-token text, and Mantissa's does not grow with the depth"></a></p>

With GSQ-RCO IQ3_XXS and a 4-bit KV cache in both engines, measured against llama.cpp with a full-precision (F16) cache on 8,196 positions of English, Italian, code and a 32K text: a KL divergence of 0.0271 nats for Mantissa 2.0.2 dev and 0.0257 for llama.cpp, the same most likely token 93.6% and 93.9% of the time, and no drift up to 32K (2026-12-12). The cache is q4_0 because a 4-bit one is what the setup writes on 8 GB for its default 64K context (NVFP4 on the RTX 50 series), and it is where precision is most at stake. [The measurement →](../../bench/kld.md)

### When the RAM is short

GSQ-RCO IQ3_XXS's experts take 11.3 GiB, so a 16 GB PC holds part of them. The part in RAM is a cache that follows the conversation: an expert neither the GPU nor the RAM holds is read from the SSD into the slot of its layer's least recently used one, and an expert the GPU's adaptive tier evicts takes the RAM slot of the one it brings in. With part of the experts in RAM the GPU also takes a share of the missing ones over PCIe from the first answer. Measured on the 8 GB laptop (RTX 5070 Laptop, NVMe) on 2026-12-12 with Mantissa 2.0.2 dev (`86d3670`), the RAM given to the experts capped with `MANTISSA_EXPERT_RAM_GB` and `--experts-from-gguf on`, a 64K context with the NVFP4 KV cache, 600 tokens, DFlash 2, decode in tok/s:

| Experts in RAM | Conversation (greedy) | Structured output | SSD reads, conversation | Engine's memory, peak |
|---|---:|---:|---:|---:|
| 4 GiB | 41 | 65 | 11.7 MiB a token | 13.2 GiB |
| 6 GiB | 58 | 94 | 4.2 MiB a token | 15.3 GiB |
| 8 GiB | 73 | 152 | 0.2 MiB a token | 17.4 GiB |
| all (11.3 GiB, 32 GB PC) | 81 | 145 | none | 20.4 GiB |

The conversation's speed moves about 15% from run to run, as the drafts it accepts change with the text. The structured output writes the same 600 tokens at 4, 6 and 8 GiB; with every expert in RAM the CPU computes the missing ones, which rounds differently, so its text differs. The engine's memory is what it commits, its RAM and page file together. A 16 GB PC with Windows and a browser open leaves the engine about 5–6 GiB for its experts: about 50–58 tok/s in a conversation. The engine chooses how much on its own (the RAM available when it starts, less what Windows keeps free); `MANTISSA_RAM_LRU=0` keeps the old fixed set and `MANTISSA_PCIE_START_ON=0` starts without the PCIe share. Mantissa 2.0.2 (`af8a3afa`) is at least as fast: on 2026-12-13, run in turns with `86d3670` in the same session, it wrote the structured output 3% faster at 4 and 6 GiB. That evening the laptop's CPU ran slow and both engines measured 6–10% below the table, so the table keeps 2026-12-12's runs.

Long contexts on the same 16 GB setup (`--kv-streaming on`: 32K cells per layer in VRAM, the rest of the KV in RAM, here in NVFP4; real prompts made of source files and documents, 200 tokens answered, each answer checked against the files). The prompt reading is Mantissa 2.0.2's, up to 512K on 2026-12-13 with `af8a3afa` and at 1M on 2026-12-15 with the release build; the decode is 2026-12-12's, for the same reason as above. The KV's RAM grows with the context, so the experts got less of it at 512K and 1M:

| Context | Experts in RAM | Prompt reading | First token | Decode |
|---|---:|---:|---:|---:|
| 32K | 4 GiB | 1,065 tok/s | 30 s | 26.5 tok/s |
| 128K | 4 GiB | 1,255 tok/s | 1 min 42 s | 25.6 tok/s |
| 256K | 4 GiB | 1,057 tok/s | 4 min 3 s | 22.4 tok/s |
| 512K | 3 GiB | 689 tok/s | 12 min 23 s | 17.8 tok/s |
| 1M | 2 GiB | 240 tok/s | 72 min | 12.2 tok/s¹ |

Every answer was right but one detail at 1M: the 2026-12-15 answer puts the expert cache's example of 48 layers × 512 experts next to Inkling 2 Small. These prompts lean on the CPU and the SSD more than any other row, so they move most with the laptop's state: the 1M reading ran with the CPU at 97 °C and throttling nearly all the time. ¹ At 1M the 2026-12-15 run decoded 9.7 tok/s, each round as fast as on 2026-12-12 but its different text accepted fewer drafts, 1.63 tokens a round against 2.07.

Each chunk of the prompt brings about 9,800 experts to the GPU whatever its size, so bigger chunks read faster. Since 2.0.2 the engine takes chunks of 10,000–13,000 tokens up to 256K and about 9,300 at 512K, against 6,096 and 4,096 before: at 512K, 55 chunks and 0.54 million experts brought to the GPU, against 125 chunks and 1.18 million on 2026-12-12; at 1M, 313 chunks of 3,323 tokens and 3.1 million experts, against 508 chunks and 5.0 million. Past 256K the reading slows as the chunks get smaller and the attention looks over more context.

**Larger quants.** UD-IQ4_XS's experts take 16.2 GiB and UD-Q4_K_S's 18 GiB. When the PC can't give the engine that much, it reads them from the GGUF file as needed: UD-Q4_K_S then decodes at 21–25 tok/s, against about 51 with every expert in RAM, on the same PC with the user's apps open.

### On other card sizes

These card sizes are simulated: one cloud GPU with the rest of its VRAM held by another process. They were measured before 2.0.1: Drafting Auto, the MTP drafter from Qwen's updated layer and the fused prompt kernels are not in these numbers yet.

Measured on 2026-12-06 on a Google Colab G4: one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, PCIe Gen5 x16), an AMD EPYC 9B45 with 48 vCPU, 177 GiB of RAM, Linux. Each card size is that GPU with another process holding the rest of the VRAM, so the engine has the card's size less 600 MiB free when it starts; Mantissa (`d2d1cad`, before 2.0.0's RTX 50 work) ran the config its setup writes for a card of that size, with DFlash 2. The protocol is the one above (64K context, prompts of 65, 2.1K and 5.3K tokens and a code prompt of 70, 256 greedy tokens, thinking off, measured by the same client), with a warm-up thrown away and the median of 2 cycles. llama.cpp `8e821c7` (master that day) ran the same UD-IQ4_XS three ways: its defaults, the best settings found on the laptop (`-fa on -b 4096 -ub 4096`) and Unsloth Studio's choices there (MTP drafting of 2 tokens, Q8 KV cache). Its own `--fit` placed the layers on every card. In tok/s, Mantissa against llama.cpp's best arm on each line:

| Card | Decode, mixed prompts (mean of 3): Mantissa / llama.cpp | Writing code | Reading 5.3K tokens |
|---|---:|---:|---:|
| 8 GB | **161** / 103 (1.57×) | **228** / 122 | **5,365** / 3,271 |
| 12 GB | **190** / 115 (1.65×) | **267** / 140 | **6,890** / 4,009 |
| 16 GB | **190** / 138 (1.38×) | **290** / 165 | **5,724** / 5,210 |
| 24 GB | 193 / **228** (0.85×) | **298** / 269 | 5,795 / **10,742** |
| 32 GB | 193 / **233** (0.83×) | **301** / 272 | 6,707 / **10,748** |
| 96 GB (all of it) | 195 / **236** (0.83×) | **295** / 277 | 6,676 / **10,719** |

llama.cpp's best decode is its MTP arm on every card (without drafting: 92, 108, 129 and 177–184 tok/s); its best prompt reading is the tuned arm. GSQ-RCO IQ3_XXS, which keeps fewer bytes per expert, decoded 171 / 180 / 189 tok/s at 8 / 12 / 16 GB and 178–186 from 24 GB.

* **Where the model does not fit (8–16 GB)**, Mantissa is ahead of llama.cpp, as on the laptop. The margin is smaller here (1.6× at 8 GB, against 2× on the laptop) because this machine's CPU and PCIe x16 link make llama.cpp's experts in RAM cheap too: it decodes 103 tok/s on 8 GB here against 29–30 on the laptop. A desktop with a 12–16 GB card and an ordinary CPU should land between the two.
* **Where it fits (24 GB and up)**, llama.cpp is faster on mixed prompts and reads prompts about twice as fast. Mantissa's speed stops growing at 12 GB: it decodes about 190 tok/s from 12 GB to 96 GB, with every expert in VRAM from 24 GB (21 GB of VRAM in use).
* **What is missing.** The Qwen engine is built around the expert cache: the adaptive tier moving experts, the misses computed on the CPU, the host deciding where each expert is. When every expert is on the card none of that is needed, but the engine runs the same way: a DFlash 2 round (about 3.5 tokens) takes about 18 ms here, where llama.cpp writes one token in 5.4 ms without drafting. Where those 18 ms go hasn't been profiled yet. The Inkling engine has the path this calls for (every expert in VRAM, a token's launches with nothing from the host in between: `IK2_FAST`); the Qwen engine does not have one yet. Until it does, on a GPU that holds the whole model llama.cpp is the faster choice for prose, and Mantissa for code.
* **Prompt reading from 16 GB.** The setup gave cards from 16 GB 2,048-token prompt chunks. With `--prefill auto` in the config's `"args"` the same engine read prompts 15–20% faster on every card from 16 GB, and decode stayed the same (16 GB: 5,639 / 6,787 tok/s on the 2.1K / 5.3K prompts against 4,760 / 5,746; 24 GB: 5,623 / 6,845 against 4,890 / 5,852; 96 GB: 6,148 / 8,121 against 5,384 / 6,755). `--prefill 8192` measured the same as `auto`. Since 2.0.2 the setup chooses `auto` on every card; the table above is from the setup's 2,048-token chunks.
* **The MTP drafter of before 2.0.1**, from the model's own layer and 1 draft a round, decoded UD-IQ4_XS faster than DFlash 2 on the shortest prompt (171–176 tok/s against 143–159) and slower on code (204–210 against 280–315) and on the 2.1K prompt (190–194 against 223–243). 2.0.1 drafts with Auto instead, which takes turns between DFlash 2 and the MTP drafter from Qwen's updated layer.

**6 GB of VRAM.** On the same machine, with 6 GB less 600 MiB free and a 32K context for every engine, and the RAM cut by another process to what a 32 GB PC (25 GiB free) or a 24 GB PC (17 GiB free) leaves with the system and a browser open. That process's memory can't go to swap, so this is harsher than a real PC; the disk read 2.3 GB/s. Mixed prompts / code / reading 2.1K / 5.3K tokens, in tok/s, against llama.cpp's best arm, and how much faster Mantissa decodes:

| PC | Mantissa | llama.cpp | Decode |
|---|---|---|---|
| 32 GB, UD-IQ4_XS | 110 / 174 / 2,589 / 3,171 | 69 / 101 / 2,357 / 2,926 | 1.59× |
| 24 GB, GSQ-RCO IQ3_XXS | 76 / 102 / 3,055 / 2,004 | 57 / 65 / 1,837 / 659 | 1.33× |
| 24 GB, UD-IQ4_XS | 12.7 / 13.8 / 37 / 40 | 2.3–3.3 / 1.5–2.0 / 11–39 | 3.8× |

On a 24 GB PC take GSQ-RCO IQ3_XXS, as the setup does on a card under 10 GB: UD-IQ4_XS's 16.2 GiB of experts don't fit beside the system, and both engines then read them from the disk. On Colab the engine couldn't read the notebook's cgroup and took half the RAM as free; the 24 GB rows set `MANTISSA_EXPERT_RAM_GB=11` and `--experts-from-gguf on` for UD-IQ4_XS, the choice a 24 GB PC with 17 GiB free makes.

**Strata on the same cards.** [Strata](https://github.com/Niko1221/Strata) 0.2.28 (engine 0.1.75.1, CUDA 13) ran the same UD-IQ4_XS, prepared by its own setup, with the settings that setup wrote (expert cache auto, 4,096-token prompt chunks, INT8 KV, `--spec 2` lookup drafting, MTP off: its setup doesn't download the draft layer for a GGUF), the context set to 64K (32K on 6 GB), the same client and prompts. Its setup warns that on Blackwell its engine is built but not yet run with this model. In tok/s, Mantissa / Strata:

| Card | Decode, mixed prompts | Writing code | Reading 5.3K tokens |
|---|---:|---:|---:|
| 6 GB, a 32 GB PC's RAM | **110** / 81 (1.36×) | **174** / 90 | **3,171** / 1,613 |
| 8 GB | 161 / 164 (0.98×) | **228** / 161 | 5,365 / **8,584** |
| 12 GB | 190 / 192 (0.99×) | **267** / 186 | 6,890 / **10,441** |
| 16 GB | 190 / **202** (0.94×) | **290** / 201 | 5,724 / **11,277** |
| 24 GB | 193 / **235** (0.82×) | **298** / 246 | 5,795 / **12,174** |
| 32 GB | 193 / **233** (0.83×) | **301** / 243 | 6,707 / **12,097** |
| 96 GB (all of it) | 195 / **236** (0.83×) | **295** / 243 | 6,676 / **12,214** |

On this machine Strata decodes mixed prompts level with Mantissa on 8–12 GB, 1–2% ahead, and faster from 16 GB, reads prompts 1.6–2× faster from 8 GB, and from 24 GB, with every expert in VRAM (21 GB in use), decodes as fast as llama.cpp with MTP and reads prompts faster than it. Mantissa stays ahead on code on every card (1.2–1.4×, DFlash 2) and on 6 GB. On the 8 GB laptop, Strata's latest engine and Mantissa 2.0.1 on the same GSQ-RCO IQ3_XXS are in [Against other engines](#against-other-engines).

## Quick start

### Windows: the app, nothing to build

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. The engine comes compiled: the NVIDIA driver 580 or newer is all it needs. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu. It checks the PC, asks how long your conversations may be and sets up Qwen4-35B-A3B in its window: GSQ-RCO IQ3_XXS on 8 GB, 27.1 GB, downloaded after it shows you the size.
3. Chat on its page, or point other apps at `http://127.0.0.1:8080/v1`.

Nothing is compiled: besides the download, the first setup takes a few minutes to index the files and build the drafter. Two measurements on this PC can follow, both on the setup's card: the Speed test, 1–2 minutes, 54 s on the laptop, which picks the drafter and is ticked unless you untick it, and Tune Mantissa for this PC, about 5 minutes, off unless you tick it.

You need:
- an NVIDIA GPU with 6 GB of VRAM or more, 8 GB recommended. On 6 GB the setup picks a 32K context, and decode is slower than on 8 GB: UD-IQ4_XS on the cloud GPU decoded 110 tok/s on 6 GB against 161 on 8 GB ([6 GB of VRAM](#on-other-card-sizes)). Under 6 GB Qwen4-35B-A3B doesn't start, because its fixed weights alone fill a 4 GB card; the setup stops there and points to Inkling 2 Mini, which runs on 4 GB;
- 16 GB of RAM or more, 32 GB recommended ([When the RAM is short](#when-the-ram-is-short));
- about 37 GB of disk for the model, its pack, the drafter and the picture encoder, on an NVMe SSD.

### Linux, or from the source

The same setup, with the engine built on your PC. Besides the above it needs an NVIDIA GPU from Volta (V100) on, the CUDA toolkit (12.8, or 13.x) and a C++ compiler; on Windows that is Visual Studio 2022 Build Tools, and [WINDOWS.md](../WINDOWS.md) has the steps.

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

Only this way compiles anything: the first run takes 20–40 minutes, most of it building the engine and the picture encoder, which the Windows app ships ready. The download and the measurements it offers come on top:
1. It checks the PC and asks which GPUs and how much context to use.
2. It builds the engine for your GPU.
3. It recommends a quant for your card and RAM (ISTA-DASLab's GSQ-RCO IQ3_XXS on 8 GB, 27.1 GB in two files), shows the files and downloads them only when you answer `y`, then checks each against its published sha256.
4. It builds the pack, the engine's index of the files plus the MTP drafter, from the MTP layer Qwen updated on 2026-12-07 (2.0 GB, the same file for every quant, shown and asked first; `--mtp-from-model` uses the one in the model's file).
5. It offers the picture encoder.
6. It offers the DFlash 2 drafter (0.8 GB, sha256-checked). With both drafters on the PC, DFlash 2 drafts and Drafting Auto stays on the Models page; `--no-dflash2` skips it, and the MTP drafter drafts alone.
7. It offers to measure whether the drafter makes answers faster on this PC, 1–2 minutes with the model loaded twice (`--drafting on` drafts without measuring).
8. It offers to tune Mantissa for this PC, about 5 minutes with the PC busy, no by default (`--tune-pc` measures without asking).
9. It starts the dashboard on http://127.0.0.1:8080.

Later runs just start it. Every step and option is in [SETUP.md](../SETUP.md).

### Using it from other apps

The server speaks the OpenAI, Anthropic and Responses APIs, with streaming, tool calls and pictures:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

Thinking has four levels: `none`, `low`, `high` (the default) and `xhigh`. The thinking counts against `max_tokens`.

### Tips for 8 GB cards

* **Plug your monitor into the integrated GPU if you can.** The VRAM the desktop's windows take is VRAM the expert cache loses.
* **Using the PC while the model is loaded?** Turn on Low memory in the Models page's engine settings: when the free RAM falls under 4 GB the experts give their pages back, and come back when it is free again.
* **64K is the default context on 8 GB.** Up to 128K the KV cache stays 4-bit in VRAM; past that it streams from RAM.
* **On Windows,** "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" for `mantissa.exe` in the NVIDIA Control Panel turns a silent slowdown into a clear error if VRAM ever runs out.

## How it fits in 8 GB

Qwen4-35B-A3B has 40 layers of 256 experts, 8 of them per token. The experts are 11.3 GiB in GSQ-RCO IQ3_XXS, 16.2 GiB in UD-IQ4_XS and 18 GiB in UD-Q4_K_S; an 8 GB card holds a part of them next to the dense weights and the KV cache.

1. **The experts live in RAM, read straight from the GGUF.** Nothing is converted. On Windows at most 40% of the RAM is registered with CUDA, and the rest is locked, because Windows counts registered memory against the GPU.
2. **A VRAM cache of the experts in use, which moves as the conversation goes.** Every round the adaptive tier swaps up to 24 experts towards the ones the text is using. With it off, decode is about a quarter slower. Which experts start in VRAM comes from a profile written by the setup, or from your own routing traces (`tools/make_profile.py`).
3. **The CPU computes the experts that miss.** It runs them from RAM with AVX2 / AVX-VNNI kernels, bit for bit ggml's. A share goes over PCIe instead, as the engine measures at start. The GPU's own layers run as CUDA graphs.
4. **A drafter proposes tokens, and the model checks them all at once.** There are two. The MTP drafter is built by the setup, with its experts in 2 bits, from the layer Qwen updated on 2026-12-07, and proposes 2 tokens a round (`--mtp-from-model` builds it from the layer in the model's own file). DFlash 2, RadixArk's drafter for this model (0.8 GB), proposes up to 8 a round and leads on predictable text such as JSON. With both on the PC, DFlash 2 drafts; Drafting on the Models page also offers Auto, which takes turns between them by the text, the MTP drafter alone, or off. Either drafter's output head reads only the 33,044 most useful rows of the vocabulary, and the check still scores all of it.
5. **The KV cache takes as little memory as the context allows.** It is INT8 while it fits a small share of the VRAM, about 20K tokens on 8 GB. Past that it is 4-bit and all in VRAM, up to 128K on 8 GB: NVFP4 on the RTX 50 series, the format Qwen4 was trained for, and q4_0 on other cards. Past that too it is INT8 again, with a window of recent tokens in VRAM (`--kv-resident`) and the rest in RAM, whose copy only grows as the conversation reaches it.

The model is computed as the GGUF holds it, with no pruning and no requantizing: only the drafter's experts are 2-bit. Every draft is checked by the model, so drafting doesn't change the answer. The one exception is a near tie between two tokens, where the different window shapes can round the other way.

## Limits

* **Cards that hold the whole model.** From 24 GB llama.cpp with its MTP drafting decoded mixed prompts faster before 2.0.1 (Mantissa 0.8×) and reads prompts about twice as fast: the Qwen engine has no path yet for every expert in VRAM ([On other card sizes](#on-other-card-sizes)).
* **Two machines measured.** The laptop, and one cloud GPU cut down to 6–96 GB. Real 12–24 GB desktop cards and Windows desktops haven't been benchmarked yet.
* **RAM.** GSQ-RCO IQ3_XXS's experts take 11.3 GiB, UD-IQ4_XS's 16.2. With less free than that the engine reads part of them from the SSD and decodes slower. At 128K a 32 GB PC is tight once other apps hold a few GB, so the setup defaults to 64K.
* **Three quants measured here.** GSQ-RCO IQ3_XXS (the setup's choice on cards under 10 GB), UD-IQ4_XS and UD-Q4_K_S. The other six run, with their speeds measured only on a 24 GB L4 ([bench/qwen4-quants.md](../../bench/qwen4-quants.md)).
* **Drafting measured on one laptop.** Auto, the MTP drafter and DFlash 2 are compared on the 8 GB laptop only; on other cards the setup measures Auto against the MTP drafter and keeps the faster.
* **The DFlash 2 drafter declares no license** on its model card. The setup shows where it comes from and asks before downloading it; `--no-dflash2` uses only the model's own MTP block.
* **NVIDIA only.** CUDA from Volta (V100) on; there is no AMD or Apple path.
* **One request at a time.** Concurrent requests queue. Agents that take turns don't read their conversations again: each comes back from RAM ([SETTINGS.md](../SETTINGS.md#several-conversations-at-once)).

# Qwen4-35B-A3B: earlier measurements

> Kept as it was measured, with earlier engines. For the current engine see [the guide](../../docs/models/qwen4-35b-a3b.md).

The laptop is an RTX 5070 Laptop 8 GB with a Core Ultra 9 285H and 32 GB of RAM. The Drafting settings of 2026-12-12 are in [drafting-modes.md](../drafting-modes.md#2026-12-12).

## Against llama.cpp

Both engines on the same file, ISTA-DASLab's **GSQ-RCO IQ3_XXS**, on the laptop above. A 64K context, everything through each engine's OpenAI-compatible server and measured the same way by the client: 256 greedy tokens, thinking off, prompts of about 75, 2,550, 6,155 and 21,080 tokens and a 70-token code prompt, each starting with a line of its own so neither engine answers from a prompt cache. One engine at a time on the GPU, each started afresh in each of 3 rounds, in rotating order, on 2026-12-23. Medians of the 3 rounds, in tok/s. A 5–6 MB/s download ran on the PC the whole time, the same for every row.

* **Mantissa** 2.1.0's Qwen engine, rebuilt that day, with the setup's config: DFlash 2, that release's default drafter, and the NVFP4 KV cache the setup writes on RTX 50 cards, through the app's server, every start warm.
* **llama.cpp b13654, expert cache**: `-ngl 99 -cmoe --moe-cache-fit -fitt 512 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja -t 12`. It chose a 2,480 MiB cache of experts in VRAM and a 4,096-token micro-batch.
* **The same with Qwen4's MTP drafter**: `--spec-type draft-mtp` added.
* **llama.cpp b13654, no expert cache**: `-fa on -b 4096 -ub 4096 --fit on -np 1 --jinja`, the settings this page compared with until 2026-12-23.

### Reading prompts

| Engine | 2,550 tokens | 6,155 | 21,080 |
|---|---:|---:|---:|
| Mantissa | **2,179** | **2,452** | **2,859** |
| llama.cpp b13654, expert cache | 1,285 | 1,424 | 1,578 |
| llama.cpp b13654, expert cache and MTP | 1,138 | 1,293 | 1,459 |
| llama.cpp b13654, no expert cache | 969 | 1,135 | 1,328 |

### Decoding speed

| Engine | After a 75 / 2,550 / 6,155-token prompt | Writing code |
|---|---:|---:|
| **Mantissa**, DFlash 2 | **69.0** / **93.9** / **93.1** | **115.7** |
| llama.cpp b13654, expert cache | 63.2 / 61.6 / 61.4 | 61.8 |
| llama.cpp b13654, expert cache and MTP | 48.4 / 58.7 / 57.1 | 62.1 |
| llama.cpp b13654, no expert cache | 29.9 / 28.8 / 29.2 | 29.5 |

What it says:

* **The expert cache doubles llama.cpp's speed here.** The versions of this page before 2026-12-23 measured llama.cpp without it, at 28 tok/s, and gave Mantissa a 2.6–4.1× lead: that lead was over llama.cpp without its expert cache.
* **Decode:** Mantissa with DFlash 2 decodes 1.9× as fast on code, 1.5× after the longer prompts and 1.1× after the short one. Most of that is the drafter: with Drafting off Mantissa decoded code at 59 tok/s on 2026-12-12 ([below](../../docs/models/qwen4-35b-a3b.md#drafting)), about what llama.cpp does with its cache.
* **Reading prompts:** Mantissa reads 1.7–1.8× faster.
* **The laptop's state moves these numbers.** On 2026-12-20, the PC otherwise idle, 3 warm starts of 3 runs with the release's code ([`bench/engines_warm.py`](../engines_warm.py)) gave Mantissa 72.1 / 93.5 / 93.5 and 114.8 on code, reading 2,155 / 2,625 / 2,996. On 2026-12-15, its CPU at 83–86 °C and throttling 45–52% of the time, 61.4 / 84.5 / 86.6 and 106.5 on code.

### llama.cpp with Qwen4's MTP drafter

The GGUF carries Qwen4's MTP layer, and llama.cpp drafts with it (`--spec-type draft-mtp`). With the expert cache on, it was no faster on code and slower elsewhere (the tables above). Measured on 2026-12-12 with b13171 and no expert cache, 2 and 3 tokens a round against no drafter, interleaved with Mantissa, the same client and prompts, 3 starts of 3 runs, medians, in tok/s:

| Arm | Decode after 65 / 2,549 / 6,156 tokens | Writing code | Reading 2,549 / 6,156 / 21,079 | Drafts accepted |
|---|---:|---:|---:|---:|
| llama.cpp b13171, no drafter | 28.0 / 27.9 / 27.5 | 28.3 | 1,002 / 1,275 / 1,429 | |
| llama.cpp b13171, MTP, 2 tokens | 22.6 / 28.6 / 27.7 | 29.8 | 1,051 / 1,166 / 1,292 | 75% |
| llama.cpp b13171, MTP, 3 tokens | 19.6 / 28.1 / 25.0 | 29.6 | 901 / 1,158 / 1,262 | 64% |
| Mantissa 2.0.2 dev, DFlash 2, the same session | **65.2** / **78.1** / **83.3** | **106.5** | **1,808** / **2,044** / **2,546** | |

With its experts in RAM llama.cpp gains at most 5% from the MTP drafter, on code, and loses up to 30% after a short prompt: checking the drafts costs about what they save. The CPU ran at 78 °C with throttling in 28% of the samples, so Mantissa's row is below its [warm-start numbers](#decoding-speed); the arms share those conditions.

## When the RAM is short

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

## On other card sizes

**12, 16 and 24 GB, on 2026-12-11.** UD-IQ4_XS on a cloud A100 held to each size, with Mantissa 2.0.2 dev and DFlash 2: a 64K context, 256 greedy tokens, medians of 3, in tok/s:

| UD-IQ4_XS | Chat, after 65 / 2.2K / 5.5K tokens | Code | Reading 2.2K / 5.5K / 11K tokens |
|---|---:|---:|---:|
| **24 GB** | 150 / 187 / 168 | 214 | 2,723 / 3,932 / 4,378 |
| **16 GB** | 127 / 158 / 145 | 159 | 2,096 / 3,949 / 4,415 |
| **12 GB** | 96 / 118 / 116 | 111 | 1,542 / 3,325 / 3,489 |

With drafting off it decodes 86 / 89 / 88 on chat and 83 on code at 12 GB, 96 at 16 GB and 110–114 at 24 GB. The A100's CPU and RAM are faster than a desktop's, so a real card may be slower.

**6 to 96 GB, on 2026-12-06.** These card sizes are simulated too: one cloud GPU with the rest of its VRAM held by another process. They were measured before 2.0.1: Drafting Auto, the MTP drafter from Qwen's updated layer and the fused prompt kernels are not in these numbers yet.

Measured on 2026-12-06 on a Google Colab G4: one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, PCIe Gen5 x16), an AMD EPYC 9B45 with 48 vCPU, 177 GiB of RAM, Linux. Each card size is that GPU with another process holding the rest of the VRAM, so the engine has the card's size less 600 MiB free when it starts; Mantissa (`d2d1cad`, before 2.0.0's RTX 50 work) ran the config its setup writes for a card of that size, with DFlash 2. llama.cpp ran without its expert cache (`--moe-cache-fit`), which doubled its speed on the laptop, so where the model does not fit its rows here are likely below its best. The protocol was the laptop's of that time (64K context, prompts of 65, 2.1K and 5.3K tokens and a code prompt of 70, 256 greedy tokens, thinking off, measured by the same client), with a warm-up thrown away and the median of 2 cycles. llama.cpp `8e821c7` (master that day) ran the same UD-IQ4_XS three ways: its defaults, the best settings found on the laptop (`-fa on -b 4096 -ub 4096`) and Unsloth Studio's choices there (MTP drafting of 2 tokens, Q8 KV cache). Its own `--fit` placed the layers on every card. In tok/s, Mantissa against llama.cpp's best arm on each line:

| Card | Decode, mixed prompts (mean of 3): Mantissa / llama.cpp | Writing code | Reading 5.3K tokens |
|---|---:|---:|---:|
| 8 GB | **161** / 103 (1.57×) | **228** / 122 | **5,365** / 3,271 |
| 12 GB | **190** / 115 (1.65×) | **267** / 140 | **6,890** / 4,009 |
| 16 GB | **190** / 138 (1.38×) | **290** / 165 | **5,724** / 5,210 |
| 24 GB | 193 / **228** (0.85×) | **298** / 269 | 5,795 / **10,742** |
| 32 GB | 193 / **233** (0.83×) | **301** / 272 | 6,707 / **10,748** |
| 96 GB (all of it) | 195 / **236** (0.83×) | **295** / 277 | 6,676 / **10,719** |

llama.cpp's best decode is its MTP arm on every card (without drafting: 92, 108, 129 and 177–184 tok/s); its best prompt reading is the tuned arm. GSQ-RCO IQ3_XXS, which keeps fewer bytes per expert, decoded 171 / 180 / 189 tok/s at 8 / 12 / 16 GB and 178–186 from 24 GB.

* **Where the model does not fit (8–16 GB)**, Mantissa is ahead of llama.cpp, as on the laptop. The margin is smaller here (1.6× at 8 GB, against 2× on the laptop that day) because this machine's CPU and PCIe x16 link make llama.cpp's experts in RAM cheap too: it decodes 103 tok/s on 8 GB here against 29–30 on the laptop. A desktop with a 12–16 GB card and an ordinary CPU should land between the two.
* **Where it fits (24 GB and up)**, llama.cpp is faster on mixed prompts and reads prompts about twice as fast. Mantissa's speed stops growing at 12 GB: it decodes about 190 tok/s from 12 GB to 96 GB, with every expert in VRAM from 24 GB (21 GB of VRAM in use).
* **What is missing.** The Qwen engine is built around the expert cache: the adaptive tier moving experts, the misses computed on the CPU, the host deciding where each expert is. When every expert is on the card none of that is needed, but the engine runs the same way: a DFlash 2 round (about 3.5 tokens) takes about 18 ms here, where llama.cpp writes one token in 5.4 ms without drafting. Where those 18 ms go hasn't been profiled yet. The Inkling engine has the path this calls for (every expert in VRAM, a token's launches with nothing from the host in between: `IK2_FAST`); the Qwen engine does not have one yet. Until it does, on a GPU that holds the whole model llama.cpp is the faster choice for prose, and Mantissa for code.
* **Prompt reading from 16 GB.** The setup gave cards from 16 GB 2,048-token prompt chunks. With `--prefill auto` in the config's `"args"` the same engine read prompts 15–20% faster on every card from 16 GB, and decode stayed the same (16 GB: 5,639 / 6,787 tok/s on the 2.1K / 5.3K prompts against 4,760 / 5,746; 24 GB: 5,623 / 6,845 against 4,890 / 5,852; 96 GB: 6,148 / 8,121 against 5,384 / 6,755). `--prefill 8192` measured the same as `auto`. Since 2.0.2 the setup chooses `auto` on every card; the table above is from the setup's 2,048-token chunks.
* **The MTP drafter of before 2.0.1**, from the model's own layer and 1 draft a round, decoded UD-IQ4_XS faster than DFlash 2 on the shortest prompt (171–176 tok/s against 143–159) and slower on code (204–210 against 280–315) and on the 2.1K prompt (190–194 against 223–243). 2.0.1 drafts with Auto instead, which takes turns between DFlash 2 and the MTP drafter from Qwen's updated layer.

**6 GB of VRAM.** On the same machine, with 6 GB less 600 MiB free and a 32K context for every engine, and the RAM cut by another process to what a 32 GB PC (25 GiB free) or a 24 GB PC (17 GiB free) leaves with the system and a browser open. That process's memory can't go to swap, so this is harsher than a real PC; the disk read 2.3 GB/s. Mixed prompts / code / reading 2.1K / 5.3K tokens, in tok/s, against llama.cpp's best arm, also without its expert cache, and how much faster Mantissa decodes:

| PC | Mantissa | llama.cpp | Decode |
|---|---|---|---|
| 32 GB, UD-IQ4_XS | 110 / 174 / 2,589 / 3,171 | 69 / 101 / 2,357 / 2,926 | 1.59× |
| 24 GB, GSQ-RCO IQ3_XXS | 76 / 102 / 3,055 / 2,004 | 57 / 65 / 1,837 / 659 | 1.33× |
| 24 GB, UD-IQ4_XS | 12.7 / 13.8 / 37 / 40 | 2.3–3.3 / 1.5–2.0 / 11–39 | 3.8× |

On a 24 GB PC take GSQ-RCO IQ3_XXS, as the setup does on a card under 10 GB: UD-IQ4_XS's 16.2 GiB of experts don't fit beside the system, and both engines then read them from the disk. On Colab the engine couldn't read the notebook's cgroup and took half the RAM as free; the 24 GB rows set `MANTISSA_EXPERT_RAM_GB=11` and `--experts-from-gguf on` for UD-IQ4_XS, the choice a 24 GB PC with 17 GiB free makes.

# Qwen4-35B-A3B on Mantissa: the full guide

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen; 35B parameters, 3B active, Apache 2.0) runs on Mantissa's `mantissa` engine, from [Unsloth's GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) as they are. It is made for one 8 GB GPU in a PC with 32 GB of RAM. With the setup's defaults, UD-IQ4_XS and the [DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), an 8 GB laptop GPU writes code at 78–87 tok/s and decodes mixed prompts at 57–67 tok/s: about twice llama.cpp b12966 (default or tuned) and Strata, 1.6–1.7× Unsloth Studio, and it reads long prompts 1.6–5× faster than all of them.

Back to the [README](../../README.md) · the other model: [Inkling 2 Mini](inkling-2-mini.md) · every flag: [SETTINGS.md](../SETTINGS.md#qwen4-35b-a3b) · the setup in detail: [SETUP.md](../SETUP.md)

- [At a glance](#at-a-glance)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [Limits](#limits)

## At a glance

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, decode** | With UD-IQ4_XS and DFlash 2: 78–87 tok/s writing code, 57–67 on mixed prompts, against 29–31 for llama.cpp b12966 (its defaults or the best expert offload found) and 34–42 for Unsloth Studio | The experts a conversation uses most stay in VRAM and move as it goes. The CPU computes the ones that miss. A drafter proposes up to 8 tokens, and the model checks every draft |
| **8 GB laptop, a 128K context** | With DFlash 2: 50–54 tok/s after a 120K–126K-token prompt, with no out-of-memory. With MTP: 56–62 tok/s near the start of a chat, 48–56 deep into it. A needle at 120K is found | The KV cache is INT8. Past a window kept in VRAM it streams from RAM, and its RAM copy only grows as the conversation does |
| **8 GB laptop, reading a prompt** | About 1,000–1,500 tok/s up to a few thousand tokens, 1,850–1,900 at 16–32K, and about 1,200 at 120K tokens. On a 5,500-token prompt: 1,215 tok/s, against 769 for tuned llama.cpp, about 305 for llama.cpp's defaults and Unsloth Studio, and 242 for Strata | Prompts are read in chunks of 2,048 tokens |
| **Pictures** | Read by the model's own vision tower. A description took 6.7 s on the laptop | The image encoder borrows VRAM from the expert cache only while it runs, then gives it back |
| **Setup** | One command checks the PC, builds the engine, downloads and checks the model and starts the dashboard | Every setting the laptop needed is the default, and the server picks the expert cache's size at start |

Measured on the laptop below, and from 8 to 96 GB on a cloud GPU ([On GPUs with 16 GB or more](#on-gpus-with-16-gb-or-more)). Numbers from other cards are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

## Benchmarks

All on an HP Omen laptop: RTX 5070 Laptop GPU 8 GB (PCIe Gen5 x8, 45 W), Core Ultra 9 285H, 32 GB of RAM, Windows 11, CUDA 13.5. On this laptop runs vary by 10–20% with the GPU's temperature and what Windows is doing, so the arms of every comparison below ran interleaved.

### UD-IQ4_XS and DFlash 2

The setup now recommends ISTA-DASLab's GSQ-RCO IQ3_XXS on cards under 10 GB, measured against UD-IQ4_XS in alternated runs: the same decode (58.7 / 67.7 / 69.9 tok/s on 65 / 2.2K / 5.5K-token prompts against 56.3 / 68.4 / 68.1, and 87.6 on code against 84.4), prompts read 9–15% faster, 4 GB more RAM free ([docs/MODELS.md](../MODELS.md#qwen4-35b-a3b)). The numbers below are UD-IQ4_XS's.

The config the setup wrote for an 8 GB card before it: UD-IQ4_XS, the DFlash 2 drafter (`--dflash2 DIR --spec 8`), a 700 MiB VRAM reserve, INT8 KV, the adaptive tier. Through the server, on a prompt asking for code, thinking off:

| Writing code | Decode |
|---|---:|
| Greedy | 85–87 tok/s (UD-Q4_K_S, the same way: 73–79) |
| Temperature 1.0 | 81.4 tok/s (with a 1,200 MiB reserve: 76.3) |
| A 9,388-token answer, temperature 1.0, the chat page open | 78.6 tok/s |
| After a 120K / 126K-token prompt, 128K context | 49.6 / 54.1 tok/s |
| Mixed prompts of 65 / 2.2K / 5.5K tokens, greedy, 64K context ([against other engines](#against-other-engines)) | 57.1 / 64.8 / 67.1 tok/s |

* **Why code.** The drafter proposes up to 8 tokens and the model checks them in one round. On code it gets 77–80% of them right, about 3.5–4 tokens per round, and a round takes 46–48 ms. On the mixed prompts it got about 70–75% right after a 2.2K or 5.5K-token prompt and about 50% after a 65-token one, so the decode is slower there. Prose sampled at temperature 1.0 hasn't been measured with DFlash 2 yet.
* **Why UD-IQ4_XS.** Its experts are smaller, so the same VRAM holds more of them: 1,720 with the 700 MiB reserve, against 1,412 with 1,200 MiB and 1,107 for UD-Q4_K_S. About 70% of the experts each token needs are then found on the card. It also holds 1.8 GiB less in RAM.
* **Prompts** are read at about 900 tok/s on 1,700 tokens, 1,180 on 7,000, 1,290 on 13,700, and 1,194 / 1,209 on 120K / 126K. A 126K-token prompt takes about 104 s.
* **VRAM** never went below 1,262 MiB free, at 120K and 126K tokens too, because the KV cache past its window in VRAM streams from RAM.
* **Other apps.** A browser rendering the answer takes CPU time from the experts the CPU computes. A 7,900-token answer ran at 58.9 tok/s with the chat page open before the page was fixed to repaint less often, and at 76.2 with it closed.

### Before DFlash 2: UD-Q4_K_S and the MTP drafter

The numbers below were measured with the setup's config before DFlash 2: UD-Q4_K_S, 64K context, the model's own MTP block drafting (`--spec 2`), the adaptive tier, INT8 KV, a 1,200 MiB reserve.

#### Decode, through the server

Greedy, 256-token answers, 4 interleaved cycles per arm, one warm-up thrown away, medians:

| Prompt | Short (36 tokens) | 2K tokens |
|---|---:|---:|
| **Mantissa** | **62.4 tok/s** | **61.9 tok/s** |

On creative writing at temperature 1.0 the drafts are accepted less often. 256-token stories gave 54–55 tok/s once warm, and 50–53 on the first request.

#### A 128K context on 8 GB

`--max-context 131072 --kv int8 --kv-resident 20480`, decode in tok/s at different depths, medians of 2–3 interleaved cycles:

| Context already filled | Decode |
|---|---:|
| empty (36 tokens) | 61.6 |
| 2K | 60.0 |
| 16K | 58.8 |
| ~64K | 48.0 |
| ~120K | 56.2 |

Prompts read at about 1,300 tok/s at every depth (1,330–1,410 from 16K to 120K), and a needle at 120K is found. At 128K a 32 GB PC has only 0.4–0.7 GB of RAM left after a long prompt. Runs where Windows trims the engine's memory slow down, which is why ~64K came out below ~120K. The setup's default context is 64K for that reason.

### Against other engines

Same laptop, a 64K context, everything through each engine's OpenAI-compatible server and measured the same way by the client: 256 greedy tokens, thinking off, prompts of 65, 2.2K and 5.5K tokens, each starting with a line of its own so no engine answers from a prompt cache. One warm-up thrown away, then 3 cycles with the engines in turn, one at a time on the GPU; medians, in tok/s:

| Engine | Decode, 65 / 2.2K / 5.5K-token prompt | Prompt reading, 2.2K / 5.5K |
|---|---:|---:|
| **Mantissa**, the setup's defaults: DFlash 2, UD-IQ4_XS | **57.1 / 64.8 / 67.1** | **877 / 1,215** |
| Mantissa, MTP drafter, UD-Q4_K_S | 54.0 / 55.4 / 60.5 | 884 / 1,204 |
| Unsloth Studio 2026.12.3, its automatic settings | 33.6 / 41.9 / 40.2 | 260 / 305 |
| llama.cpp b12966, its defaults (model and context only) | 29.4 / 30.5 / 30.1 | 254 / 307 |
| llama.cpp b12966, the best settings found | 28.5 / 29.9 / 30.4 | 345 / 769 |

* **llama.cpp's best settings:** `-ngl 99 -fa on -ncmoe 37 -b 4096 -ub 4096`. With 34, 35 or 36 expert layers on the CPU it ran out of VRAM at a 64K context, at load or on the first request. Its MoE cache and its MTP drafting didn't do better in earlier tries.
* **Unsloth Studio** runs the same llama.cpp b12966. It picked a 32K context by itself (the others ran at 64K), 35 expert layers on the CPU, a Q8 KV cache and MTP drafting with 2 tokens.
* **The files.** Unsloth Studio, llama.cpp and Mantissa's MTP row ran Unsloth's UD-Q4_K_S, in turns on the same day. Mantissa's DFlash 2 row ran a day later on UD-IQ4_XS, the quant its setup now picks on 8 GB, with the setup's config (64K context, `--spec 8`, a 700 MiB reserve), 19 GB of RAM free and one server load for the three cycles. Its first token on the 65-token prompt came in 0.82 s.
* **Mantissa's MTP row** ran the setup's config of the time (1,200 MiB reserve). VRAM in use: Mantissa 6.0 GiB, llama.cpp 6.0–7.2 GiB, Unsloth Studio 7.3 GiB.

**Strata.** [Strata](https://github.com/Niko1221/Strata) 0.2.27 runs its own Qwen4 packs, not the GGUF, so it ran with the pack it picks for an 8 GB card: Compact, 11.5 GB of experts at about 2.1 bits plus an 11.5 GB lookup table, at its factory settings with a 64K context. It keeps 25% of its experts on the card. Its MTP draft layer loads, but its server drafts nothing on this card, with the setup's settings or the ones its docs suggest for cards under 14 GB (`--draft-vocab en`, a deeper `--spec`). Forced on in its engine's own test mode it works (74% of first drafts accepted) but decodes 0.8× as fast: with 75% of the experts in RAM, checking 2–3 tokens pulls in many more experts over PCIe. So on 8 GB it runs best without drafts, as measured here; Strata publishes no numbers for Qwen4 on an 8 GB card (its own: 79–80 tok/s with Compact on an M5 Max). It ran on another day, in turns with Mantissa (then on UD-Q4_K_S with the MTP drafter), the same protocol, with 18–20 GB of RAM free before each start. The DFlash 2 row is the run above, not in turns with Strata:

| | Decode, 65 / 2.2K / 5.5K-token prompt | Prompt reading, 2.2K / 5.5K | First token on the 65-token prompt |
|---|---:|---:|---:|
| **Mantissa**, DFlash 2, UD-IQ4_XS | **57.1 / 64.8 / 67.1** | **877 / 1,215** | 0.82 s |
| Mantissa, MTP drafter, UD-Q4_K_S, in turns with Strata | 48.8 / 54.0 / 55.6 | 894 / 1,178 | 0.99 s |
| Strata 0.2.27, Compact pack | 26.6 / 23.3 / 22.8 | 234 / 242 | **0.43 s** |

On a short question Strata starts answering first; Mantissa decodes 2–3× faster and reads long prompts 4–5× faster. With less free RAM (13 GB) the gap narrows: an earlier run in the same conditions gave Mantissa 38–40 tok/s against Strata's 24–25, since Mantissa keeps 18 GiB of experts in RAM and Strata's pack is half that.

### On GPUs with 16 GB or more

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
* **Prompt reading from 16 GB.** The setup gives cards from 16 GB 2,048-token prompt chunks. With `--prefill auto` in the config's `"args"` the same engine read prompts 15–20% faster on every card from 16 GB, and decode stayed the same (16 GB: 5,639 / 6,787 tok/s on the 2.1K / 5.3K prompts against 4,760 / 5,746; 24 GB: 5,623 / 6,845 against 4,890 / 5,852; 96 GB: 6,148 / 8,121 against 5,384 / 6,755). `--prefill 8192` measured the same as `auto`. The setup doesn't choose `auto` there yet.
* **MTP instead of DFlash 2.** On the same cards the MTP drafter decoded faster on the shortest prompt (171–176 tok/s against 143–159) and slower on code (204–210 against 280–315) and on the 2.1K prompt (190–194 against 223–243), so DFlash 2 stays the default.

**6 GB of VRAM.** On the same machine, with 6 GB less 600 MiB free and a 32K context for every engine, and the RAM cut by another process to what a 32 GB PC (25 GiB free) or a 24 GB PC (17 GiB free) leaves with the system and a browser open. That process's memory can't go to swap, so this is harsher than a real PC; the disk read 2.3 GB/s. Mixed prompts / code / reading 2.1K and 5.3K tokens, in tok/s, against llama.cpp's best arm:

| PC | Mantissa | llama.cpp | Mantissa / llama.cpp |
|---|---|---|---|
| 32 GB, UD-IQ4_XS | 110 / 174 / 2,589 and 3,171 | 69 / 101 / 2,357 and 2,926 | 1.59× decode |
| 24 GB, GSQ-RCO IQ3_XXS (the setup's choice under 10 GB) | 76 / 102 / 3,055 and 2,004 | 57 / 65 / 1,837 and 659 | 1.33× decode, 1.56× code |
| 24 GB, UD-IQ4_XS (its experts don't fit the RAM) | 12.7 / 13.8 / 37 and 40 | 2.3–3.3 / 1.5–2.0 / 11–39 | 3.8× decode |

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

On this machine Strata decodes mixed prompts as fast as Mantissa on 8–12 GB and faster from 16 GB, reads prompts 1.6–2× faster from 8 GB, and from 24 GB, with every expert in VRAM (21 GB in use), decodes as fast as llama.cpp with MTP and reads prompts faster than it. Mantissa stays ahead on code on every card (1.2–1.4×, DFlash 2) and on 6 GB. The machine decides it. On the 8 GB laptop (RTX 5070 Laptop, Core Ultra 9 285H, 31 GB of RAM, 16–19 GB free before each start), the same day, on the same UD-IQ4_XS with Mantissa 2.0.0 (DFlash 2) and Strata 0.2.28 (the settings its setup wrote for the card: lookup drafting, no MTP), a 64K context, the same client, 2 rounds in turns, the medians:

| 8 GB laptop | Decode, 77 / 2.5K / 6.9K-token prompt · code | Reading 2.5K / 6.9K tokens |
|---|---:|---:|
| **Mantissa** 2.0.0 | **49.7 / 56.4 / 56.3 · 79.1** | **1,304** / 1,339 |
| Strata 0.2.28 | 15.3 / 14.0 / 13.3 · 12.4 | 598 / **1,401** |

Mantissa decodes 3.3–4.2× faster on mixed prompts and 6.4× on code, and reads the 2.5K prompt 2.2× faster; on the 6.9K one they are level. The free RAM decides most of it: with 15 GiB available Strata keeps 8 GiB of headroom, so it held only 7 GiB of experts in RAM and read the rest from the SSD (its log: "experts via mmap (not enough RAM for the expert arena)"), its prompt path too; Mantissa, with the same RAM free, kept more of them close. So this row is a laptop with 16–19 GB free, not an 8 GB + 32 GB PC with 25 GB free, where Strata would hold every expert in RAM; that case isn't measured yet. (The prompts are cut at 4 characters a token here, so they came out at 2.5K and 6.9K tokens rather than 2.1K and 5.3K.)

### When the RAM is short

Measured with UD-Q4_K_S, whose experts take 18 GiB of RAM (UD-IQ4_XS: 16.2 GiB). When the PC can't give the engine that much, it reads them from the GGUF file as needed and decodes at 21–25 tok/s, against about 51 with them all in RAM on the same PC with the user's apps open.

**16 GB of RAM.** GSQ-RCO IQ3_XXS's experts take 11.3 GiB, so a 16 GB PC holds part of them. The part in RAM is a cache that follows the conversation: an expert neither the GPU nor the RAM holds is read from the SSD into the slot of its layer's least recently used one, and an expert the GPU's adaptive tier evicts takes the RAM slot of the one it brings in. With part of the experts in RAM the GPU also takes a share of the missing ones over PCIe from the first answer. Measured on the 8 GB laptop (RTX 5070 Laptop, NVMe), the RAM given to the experts capped with `MANTISSA_EXPERT_RAM_GB`, 600 tokens, DFlash 2, decode in tok/s:

| Experts in RAM | Conversation (greedy) | Structured output | SSD reads, conversation | Engine's working set |
|---|---:|---:|---:|---:|
| 4 GiB, fixed (before) | 15–18 | 20 | 50–56 MiB a token | 6.3 GiB |
| 4 GiB | 33–38 | 71 | 17 MiB a token | 6.3 GiB |
| 6 GiB | 52 | 94 | 6 MiB a token | 8.3 GiB |
| 8 GiB | 61 | 129 | 0.9 MiB a token | 10.3 GiB |
| all (11.3 GiB, 32 GB PC) | 71 | 122 | none | |

The conversation's speed moves about 15% from run to run (the drafts it accepts change with the text); the structured output writes the same tokens in every row since the PCIe share. The last row is the same laptop with 32 GB at the default temperature. A 16 GB PC with Windows and a browser open leaves the engine about 5–6 GiB for its experts: about 45–50 tok/s in a conversation. The engine chooses how much on its own (the RAM available when it starts, less what Windows keeps free); `MANTISSA_RAM_LRU=0` keeps the old fixed set and `MANTISSA_PCIE_START_ON=0` starts without the PCIe share.

Long contexts on the same 16 GB setup (`--kv-streaming on`: 32K cells per layer in VRAM, the rest of the KV in RAM; real prompts made of source files and documents, 200 tokens answered, each answer checked against the files). The KV's RAM grows with the context, so the experts got less of it at 512K and 1M:

| Context | Experts in RAM | Prompt reading | First token | Decode |
|---|---:|---:|---:|---:|
| 32K | 4 GiB | 817 tok/s | 39 s | 30.8 tok/s |
| 128K | 4 GiB | 882 tok/s | 2 min 25 s | 28.4 tok/s |
| 256K | 4 GiB | 795 tok/s | 5 min 22 s | 27.7 tok/s |
| 512K | 3 GiB | 491 tok/s | 17 min | 19.5 tok/s |
| 1M | 2 GiB | 224 tok/s | 77 min | 12.5 tok/s |

Past 256K the prompt reading slows mostly because the engine takes smaller chunks (6,144 tokens up to 256K, 4,096 at 512K, 2,048 at 1M) and each chunk brings about 9,500 experts to the GPU whatever its size (5–7 s of a chunk's 7–9 s); the last chunks of a 512K or 1M prompt also take 1.4–1.7× the first, as the attention looks over more context.

## Quick start

You need:
- an NVIDIA GPU from Volta (V100) on, with 6 GB of VRAM or more; 8 GB recommended. On 6 GB the setup picks a 32K context, and decode is about 15-35% slower than on 8 GB (on the 8 GB card acting as a 6 GB one, UD-Q4_K_S with the MTP drafter: 41-48 tok/s against 54-59; on the cloud GPU, UD-IQ4_XS with DFlash 2: 110 against 161, [6 GB of VRAM](#on-gpus-with-16-gb-or-more)). Under 6 GB it doesn't start, and the setup points to Inkling 2 Mini, which runs on 4 GB;
- 32 GB of RAM;
- about 37 GB of disk for the model, its pack, the drafter and the picture encoder, on an NVMe SSD;
- Linux or Windows 10/11, with the CUDA toolkit (12.8, or 13.x) and a C++ compiler. On Windows that is Visual Studio 2022 Build Tools; [WINDOWS.md](../WINDOWS.md) has the steps.

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

The first run takes 20–40 minutes plus the download:
1. It checks the PC and asks which GPUs and how much context to use.
2. It builds the engine for your GPU.
3. It recommends a quant for your card and RAM (ISTA-DASLab's GSQ-RCO IQ3_XXS on 8 GB, 27.1 GB in two files), shows the files and downloads them only when you answer `y`, then checks each against its published sha256.
4. It builds the pack, the engine's index of the files plus the MTP drafter, from the MTP layer Qwen updated on 2026-12-07 (2.0 GB, the same file for every quant, shown and asked first; `--mtp-from-model` uses the one in the model's file).
5. It offers the picture encoder.
6. It offers the DFlash 2 drafter (0.8 GB, sha256-checked), for structured output: the MTP drafter drafts by default, and Drafting on the Models page switches to DFlash 2. `--no-dflash2` skips it.
7. It starts the dashboard on http://127.0.0.1:8080.

Later runs just start it. Every step and option is in [SETUP.md](../SETUP.md).

The server speaks the OpenAI, Anthropic and Responses APIs, with streaming, tool calls and pictures:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

Thinking has four levels: `none`, `low`, `high` (the default) and `xhigh`. The thinking counts against `max_tokens`.

## How it fits in 8 GB

Qwen4-35B-A3B has 40 layers of 256 experts, 8 of them per token. The experts are 16.2 GiB in UD-IQ4_XS and 18 GiB in UD-Q4_K_S; an 8 GB card holds a part of them next to the dense weights and the KV cache.

1. **The experts live in RAM, read straight from the GGUF.** Nothing is converted. On Windows at most 40% of the RAM is registered with CUDA, and the rest is locked, because Windows counts registered memory against the GPU.
2. **A VRAM cache of the experts in use, which moves as the conversation goes.** Every round the adaptive tier swaps up to 24 experts towards the ones the text is using. With it off, decode falls from about 52 to 38 tok/s. Which experts start in VRAM comes from a profile written by the setup, or from your own routing traces (`tools/make_profile.py`).
3. **The CPU computes the experts that miss.** It runs them from RAM with AVX2 / AVX-VNNI kernels, bit for bit ggml's. A share goes over PCIe instead, as the engine measures at start. The GPU's own layers run as CUDA graphs.
4. **A drafter proposes tokens, and the model checks them all at once.** By default it is the model's MTP block, in windows of 3 tokens (2 drafts a round): the setup rebuilds it, with its experts in 2 bits, from the layer Qwen updated on 2026-12-07, whose second and third drafts hold far more often than before (68% and 54% instead of 49% and 16% on unsloth's bench), or in windows of 2 from the layer in the model's own GGUF (`--mtp-from-model`, where DFlash 2 stays the default). On the 8 GB laptop it wrote code at 88.8 tok/s and chat and prose at 73-79, 4-10% faster than DFlash 2, RadixArk's drafter for this model (0.8 GB), which proposes up to 8 tokens per round on one GPU and stays far ahead on structured output (171.9 against 107.0 tok/s on JSON): Drafting on the Models page switches to it. Either drafter's output head reads only the 33,044 most useful rows of the vocabulary, and the check still scores all of it.
5. **The KV cache is INT8, and most of it can sit in RAM.** A window of recent tokens stays in VRAM (`--kv-resident`). The RAM copy of the rest only grows as the conversation reaches it, so 128K costs 0.2 GiB of RAM at start instead of 1.3.

The model is computed as the GGUF holds it, with no pruning and no requantizing: only the drafter's experts are 2-bit. Every draft is checked by the model, so drafting doesn't change the answer. The one exception is a near tie between two tokens, where the different window shapes can round the other way.

## Limits

* **Cards that hold the whole model.** From 24 GB llama.cpp with its MTP drafting decodes mixed prompts faster (Mantissa 0.8×) and reads prompts about twice as fast: the Qwen engine has no path yet for every expert in VRAM ([On GPUs with 16 GB or more](#on-gpus-with-16-gb-or-more)).
* **Two machines measured.** The laptop, and one cloud GPU cut down to 8–32 GB. Real 12–24 GB desktop cards and Windows desktops haven't been benchmarked yet.
* **32 GB of RAM.** The experts need 18 GiB in RAM to run at full speed. At 128K a 32 GB PC is tight once other apps hold a few GB, so the setup defaults to 64K.
* **Three quants measured here.** GSQ-RCO IQ3_XXS (the setup's choice on cards under 10 GB), UD-IQ4_XS and UD-Q4_K_S. The other six run, with their speeds measured only on a 24 GB L4 ([bench/qwen4-quants.md](../../bench/qwen4-quants.md)).
* **DFlash 2 measured on code.** Prose and other engines haven't been measured with it yet.
* **The DFlash 2 drafter declares no license** on its model card. The setup shows where it comes from and asks before downloading it; `--no-dflash2` uses only the model's own MTP block.
* **NVIDIA only.** CUDA from Volta (V100) on; there is no AMD or Apple path.
* **One request at a time.** Concurrent requests queue.

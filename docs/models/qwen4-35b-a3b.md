# Qwen4-35B-A3B on Mantissa: the full guide

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen; 35B parameters, 3B active, Apache 2.0) runs on Mantissa's `mantissa` engine, from [Unsloth's UD-Q4_K_S GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) as it is. It is made for one 8 GB GPU in a PC with 32 GB of RAM. On an 8 GB laptop GPU it decodes at 55–62 tok/s, with the model's own MTP block drafting. That is about 1.7–1.9× llama.cpp with the best expert offload found.

Back to the [README](../../README.md) · the other model: [Inkling 2 Mini](inkling-2-mini.md) · every flag: [SETTINGS.md](../SETTINGS.md#qwen4-35b-a3b) · the setup in detail: [SETUP.md](../SETUP.md)

- [At a glance](#at-a-glance)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [Limits](#limits)

## At a glance

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, decode** | 55–62 tok/s against 31–33 for llama.cpp b12966 with the best expert offload found | The experts a conversation uses most stay in VRAM and move as it goes. The CPU computes the ones that miss. The model's own MTP block drafts tokens, and the model checks every draft |
| **8 GB laptop, a 128K context** | 56–62 tok/s near the start of a chat, 48–56 deep into it. A needle at 120K is found | The KV cache is INT8. Past a window kept in VRAM it streams from RAM, and its RAM copy only grows as the conversation does |
| **8 GB laptop, reading a prompt** | About 1,000–1,400 tok/s, a tie with tuned llama.cpp | Prompts are read in chunks of 2,048 tokens |
| **Pictures** | Read by the model's own vision tower. A description took 6.7 s on the laptop | The image encoder borrows VRAM from the expert cache only while it runs, then gives it back |
| **Setup** | One command checks the PC, builds the engine, downloads and checks the model and starts the dashboard | Every setting the laptop needed is the default, and the server picks the expert cache's size at start |

Measured so far on one machine, the laptop below. Numbers from other cards are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml).

## Benchmarks

All on an HP Omen laptop: RTX 5070 Laptop GPU 8 GB (PCIe Gen5 x8, 45 W), Core Ultra 9 285H, 32 GB of RAM, Windows 11, CUDA 13.5. The model is Unsloth's Qwen4-35B-A3B UD-Q4_K_S, run with the setup's config: 64K context, MTP drafting (`--spec 2`), the adaptive tier, INT8 KV. On this laptop runs vary by 10–20% with temperature and what Windows is doing, so the arms of every comparison below ran interleaved.

### Decode, through the server

Greedy, 256-token answers, 4 interleaved cycles per arm, one warm-up thrown away, medians ([#30](https://github.com/Rccrd12/mantissa/pull/30)):

| Engine | Short prompt (36 tokens) | 2K-token prompt |
|---|---:|---:|
| **Mantissa, `main`** | **62.4 tok/s** | **61.9 tok/s** |
| Mantissa before #30 | 51.2 tok/s | 52.8 tok/s |

On creative writing at temperature 1.0 the drafts are accepted less often. 256-token stories gave 54–55 tok/s once warm, and 50–53 on the first request. Those runs also checked the rename to Mantissa: the engine before it gave the same numbers.

### A 128K context on 8 GB

`--max-context 131072 --kv int8 --kv-resident 20480`, decode in tok/s at different depths, medians of 2–3 interleaved cycles:

| Context already filled | Mantissa, `main` | Before #30 |
|---|---:|---:|
| empty (36 tokens) | **61.6** | 49.8 |
| 2K | **60.0** | 50.2 |
| 16K | **58.8** | 49.9 |
| ~64K | **48.0** | 42.0 |
| ~120K | **56.2** | 48.0 |

Prompts read at about 1,300 tok/s at every depth (1,330–1,410 from 16K to 120K), and a needle at 120K is found. At 128K a 32 GB PC has only 0.4–0.7 GB of RAM left after a long prompt. Runs where Windows trims the engine's memory slow down, which is why ~64K came out below ~120K. The setup's default context is 64K for that reason.

### Against llama.cpp

Same laptop, the same prompts, 256 greedy tokens, against llama.cpp b12966 with the best settings found for 8 GB (`-ncmoe 34 -b 4096 -ub 4096`, warm RAM). Its MoE cache and its MTP drafting didn't beat that:

| Engine | Decode | Prompt, 4K and 16K |
|---|---:|---:|
| **Mantissa** | **55–62 tok/s** (50–60 before #30) | ~1,000–1,200 tok/s |
| llama.cpp b12966, tuned | 31–33 tok/s | ~1,000–1,200 tok/s |

The llama.cpp column was measured with the engine as it was before #30, which decoded at 50–60 tok/s. It hasn't been run again since.

### When the RAM is short

The experts take 18 GiB of RAM. When the PC can't give the engine that much, it reads them from the GGUF file as needed and decodes at 21–25 tok/s, against about 51 with them all in RAM on the same PC with the user's apps open.

## Quick start

You need:
- an NVIDIA GPU from Volta (V100) on, with 8 GB of VRAM or more;
- 32 GB of RAM;
- about 37 GB of disk for the model, its pack and the picture encoder, on an NVMe SSD;
- Linux or Windows 10/11, with the CUDA toolkit (12.8, or 13.x) and a C++ compiler. On Windows that is Visual Studio 2022 Build Tools; [WINDOWS.md](../WINDOWS.md) has the steps.

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

The first run takes 20–40 minutes plus the download:
1. It checks the PC and asks which GPUs and how much context to use.
2. It builds the engine for your GPU.
3. It shows the model's files (34.2 GB in two) and downloads them only when you answer `y`, then checks each against its published sha256.
4. It builds the pack, the engine's index of the files plus the MTP drafter.
5. It offers the picture encoder.
6. It starts the dashboard on http://127.0.0.1:8080.

Later runs just start it. Every step and option is in [SETUP.md](../SETUP.md).

The server speaks the OpenAI, Anthropic and Responses APIs, with streaming, tool calls and pictures:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

Thinking has four levels: `none`, `low`, `high` (the default) and `xhigh`. The thinking counts against `max_tokens`.

## How it fits in 8 GB

Qwen4-35B-A3B has 40 layers of 256 experts, 8 of them per token. The experts are 18 GiB; an 8 GB card holds a part of them next to the dense weights and the KV cache.

1. **The experts live in RAM, read straight from the GGUF.** Nothing is converted. On Windows at most 40% of the RAM is registered with CUDA, and the rest is locked, because Windows counts registered memory against the GPU.
2. **A VRAM cache of the experts in use, which moves as the conversation goes.** Every round the adaptive tier swaps up to 24 experts towards the ones the text is using. With it off, decode falls from about 52 to 38 tok/s. Which experts start in VRAM comes from a profile written by the setup, or from your own routing traces (`tools/make_profile.py`).
3. **The CPU computes the experts that miss.** It runs them from RAM with AVX2 / AVX-VNNI kernels, bit for bit ggml's. A share goes over PCIe instead, as the engine measures at start. The GPU's own layers run as CUDA graphs.
4. **The model drafts for itself.** Its MTP block, rebuilt by the setup from the GGUF with its experts in 2 bits, drafts windows of 2 tokens. The model then checks them all at once. The drafter's output head reads only the 33,044 most useful rows of the vocabulary, and the check still scores all of it.
5. **The KV cache is INT8, and most of it can sit in RAM.** A window of recent tokens stays in VRAM (`--kv-resident`). The RAM copy of the rest only grows as the conversation reaches it, so 128K costs 0.2 GiB of RAM at start instead of 1.3.

The model is computed as the GGUF holds it, with no pruning and no requantizing: only the drafter's experts are 2-bit. Every draft is checked by the model, so drafting doesn't change the answer. The one exception is a near tie between two tokens, where the different window shapes can round the other way.

## Limits

* **One machine measured.** Every number above comes from one laptop. Desktop cards, PCIe x16 links, 12–24 GB cards and Linux haven't been benchmarked yet.
* **32 GB of RAM.** The experts need 18 GiB in RAM to run at full speed. At 128K a 32 GB PC is tight once other apps hold a few GB, so the setup defaults to 64K.
* **One quant.** The setup installs Unsloth's UD-Q4_K_S, the one these numbers come from.
* **NVIDIA only.** CUDA from Volta (V100) on; there is no AMD or Apple path.
* **One request at a time.** Concurrent requests queue.

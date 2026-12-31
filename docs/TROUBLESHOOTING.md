# Didn't work as expected?

The usual causes of slow answers, a short context, crashes, a model that won't load, answers in the wrong language
and a stuttering PC, what to do about each, and how to tell us when none of it helps. Back to the
[README](../README.md).

In the app, **Settings › Help** has the same in short: what looks wrong on this PC right now, each problem's causes with
the button that fixes it, and the report to attach.

Look at the **Monitor** first: it shows the speed of each answer, where the experts live (VRAM, RAM, disk) and how
full the GPU is. Most of what follows starts from what it shows.

## Answers are slow

What to expect: on an 8 GB RTX 5070 Laptop with 32 GB of RAM, Qwen4-35B-A3B GSQ-RCO IQ3_XXS writes code at about
152 tok/s, chats at 104 and writes prose at 95. Code is faster than prose because the drafter guesses more of it right.
`./mantissa.sh --bench` (Windows: `START-MANTISSA.bat --bench`) runs a standard test you can compare with the
[README's numbers](../README.md#speed-at-a-glance) and with other people's [speed reports](https://github.com/Rccrd12/mantissa/issues?q=label%3Aspeed-report).

| Likely cause | What to do |
| --- | --- |
| **The GPU's memory is full.** On Windows the driver moves GPU memory to system RAM instead of failing, and the decode falls to a few tok/s, often from the second answer on. | Close other programs that use the GPU (games, another model server, a browser with heavy tabs). Raise **VRAM kept free** on the Models page (Engine settings), or `--vram-reserve-mib 1500` in the config's `"args"`. |
| **The RAM is full.** The experts that don't fit on the GPU need their RAM: 11.3 GiB for Qwen4 GSQ-RCO IQ3_XXS, 16.2 GiB for UD-IQ4_XS. With UD-IQ4_XS on a 32 GB PC Windows starts paging the engine out. | Switch to GSQ-RCO IQ3_XXS on the Models page (it is what the setup recommends under 10 GB of VRAM), or close programs that hold a lot of RAM. |
| **16 GB of RAM.** Part of the experts is read from the SSD as the answer needs them. | Expected: it is slower than with 32 GB. Keep the model on an NVMe SSD, not a hard disk or a USB drive. [How it works](models/qwen4-35b-a3b.md#when-the-ram-is-short) |
| **A new topic.** The VRAM cache learns which experts the conversation uses. | Expected: it speeds up over the next answers. After a load the [warm start](SETTINGS.md#a-warm-start) already brings back the experts the last runs used. |
| **A long conversation.** Each token reads the whole context. | Expected: answers slow down as it grows. Start a new chat for a new task. |
| **Drafting off.** | Set **Drafting** to MTP on the Models page. Without it the model writes one token at a time. |
| **Someone else's GGUF** (a fine-tune, a custom quant). | Not measured by Mantissa: it may be slower, and the drafters, trained on Qwen's own weights, may guess fewer of its tokens. Compare with one of the listed quants. |
| **A laptop on battery or in a quiet power mode** caps the GPU's clock. | Plug it in and pick the best-performance power mode. |
| **The defaults are not the best for this PC.** | Measure them (below). |

**Tuning for this PC.** On the Models page, press **Tune for this PC** on the running model, next to Engine
settings (or Tune now inside them): Mantissa closes the model, measures for 5 to 12 minutes and starts again
with what it kept. It measures the settings that depend on the PC (Qwen4: the PCIe share, the drafter's floor and the
CPU threads; Gemma 4 and other mixture-of-experts models: the CPU lane; Inkling: its threads) and keeps a value only when it beats the default every time.
When it is back, the page shows what was tried, what changed and the speed against the defaults; **Undo this tuning** puts back
what it changed, and **Reset to defaults** puts every tuned setting back to the default.
The setup offers the same as its **Tuning** box, or `--setup --tune-pc` in a terminal. By hand, with Mantissa stopped:
`python tools/calibrate.py mantissa-<model>.json`. `./mantissa.sh --calibrate --no-start` (Windows:
`START-MANTISSA.bat`) measures whether the drafter makes answers faster on this PC and keeps the faster. Every flag:
[SETTINGS.md](SETTINGS.md#qwen4-35b-a3b).

## The context is short, or long prompts fail

The setup picks the context by the VRAM: 32K up to 6 GB, 64K for 8-12 GB, 128K from 16 GB.

- **To change it:** Context size in the model menu over the chat or in Settings › Chat defaults, or the Models page
  (Engine settings). The model reloads with the new size; nothing is downloaded. Past 256K it is untested.
- **A longer context costs memory** (the KV cache). Qwen4 keeps it in INT8; past 3% of the VRAM (20K tokens on 8 GB)
  the setup makes it 4-bit, Q4_0, or NVFP4 on an RTX 50, all in VRAM up to 128K on 8 GB; longer contexts stay INT8 and
  stream the older part from RAM. If a long context leaves the GPU short, choose Q4_0 or NVFP4 under **KV cache** on
  the Models page: the same decode speed and the same recall in our needle tests, prompts a little slower.
- **32 GB of RAM at 128K is tight** once other programs hold a few GB: that is why the setup offers 64K there. Close
  programs, or go back to 64K.
- **An app or agent gets "maximum context length is N tokens"**: its prompt is longer than the context. Mantissa
  never cuts a prompt; most agents compact the conversation on that error. Raise the context, or start a new
  session. A `max_tokens` larger than the room left is lowered to fit, so it does not fail by itself.
- **Inkling 2 Mini** runs 128K on an 8 GB card and switches its KV cache to FP8 by itself where it needs to.

## It crashes, or runs out of memory

| What you see | Likely cause and fix |
| --- | --- |
| **Out of memory on the GPU, on a long prompt** | The VRAM left free is too small for this PC: raise **VRAM kept free** to 1200-1500 MiB (a 128K prompt once ran an 8 GB card out of memory with 700). If it still happens, set **Prompt chunk** to 2048. |
| **Windows: it stops while loading, or the RAM tier is small** | The page file is too small: Windows counts the engine's pinned RAM and the GPU's allocations against RAM + page file. `START-MANTISSA.bat --check` says the size it needs; set at least that by hand, even if "System managed" is on, and restart Windows. [WINDOWS.md](WINDOWS.md#from-the-source) |
| **Linux: the whole terminal closes while loading** | `systemd-oomd` ended the session; the journal says `systemd-oomd killed`. Stop it for the run or exempt your sessions: [SETUP.md](SETUP.md#what-the-first-run-does). |
| **Inkling 2 Mini stops at start, saying the RAM is short** | Its experts need 14.7 GiB of RAM on 8-16 GB cards, plus room for the system. Close programs, enlarge the page file (Windows) or swap (Linux). |
| **It fails under WSL2** | WSL2 pins only about 1 GB of RAM, and Mantissa pins tens of GB: run it in Windows itself. |
| **The app won't start the engine at all** | The app needs the NVIDIA driver 580 or newer and an RTX 20 or newer GPU. `--check` lists what it found. |

After any crash the engine's log, `mantissa-<model>.log` beside the config, usually names the cause in its last lines.

## The model doesn't load

- **In the app nothing loads until you ask.** Pick the model on the Models page and press **Load**, or just send a
  message.
- **"Another version" of a file.** A file found on the PC whose sha256 does not match the published one (the
  uploader replaced it) is named and not used. Let the setup download it again.
- **The pack refuses the files.** The pack (the engine's index of the model) records the files it was built from; if
  they changed, `--setup --repack` builds it again.
- **"native dense: incompatible matrix blk.1.ple_key.weight"** with llama.cpp's own IQ4_XS or IQ3_XXS quants: fixed in
  2.0.1. Update, then set up again.
- **Someone else's GGUF.** Since 2.0.1 Mantissa takes any compatible GGUF of Qwen4-35B-A3B, Inkling 2 Mini or Gemma 4
  26B-A4B (`--qwen-gguf FILE`, `--qwen-repo ORG/NAME` and the same for `--inkling-` and `--gemma4-`, or "A file of
  anyone else's" in the setup). It reads the header first and stops, saying why, when the engine would not run it:
  another architecture, weights of a type it has no kernel for, an n-gram table, output head or embedding it cannot
  read, an Inkling file split in parts, Gemma 4's E2B and E4B. To see this before downloading anything, run
  `python tools/gguf_inspect.py hf:ORG/REPO/FILE.gguf` (or a local path). [MODELS.md](MODELS.md#files-of-anyone-elses)
- **A gated repository** (one that asks you to accept its terms): accept them on its page, then set `HF_TOKEN` or run
  `hf auth login`.
- **`--model-dir` on a read-only folder.** The pack is written next to the model: the folder must be writable.
- **Windows, a model on another drive.** Mantissa links to it; where Windows allows no link (Developer Mode off) it
  asks to copy it.

## Answers in the wrong language

- **Qwen4 sometimes slips English words or Chinese characters into answers in other languages.** It does on every
  engine, in BF16 too. Settings › Chat defaults › **Block Chinese, Japanese and Korean characters** (Qwen4 only) keeps those
  characters out of the answers. It is on unless you turned it off, and leaves alone the chats with those characters, a picture,
  one of those languages by name, or a translation. English words can still slip in.
- **Whole answers in English with that switch on**, most of all with thinking off: before 2.0.1 the switch also told
  the model to answer in English in every chat. Fixed in 2.0.1: update.
- **The language correction** (`--setup --langfix`, a 30 MB download) lowers the scripts the language being written
  never uses. It is off by default: on Italian with Qwen4 GSQ-RCO IQ3_XXS it did not lower the errors in our test and
  made the answers slower, but it may help another language. [SETTINGS.md](SETTINGS.md#qwen4-35b-a3b)
- **Say which language you want.** Settings › Global instructions (for new chats) or a chat's own instructions (its ⋯
  menu): "Always answer in Italian."
- **A model tuned for your language** runs on the same engine: see [someone else's GGUF](#the-model-doesnt-load).

## The PC stutters

| When | Likely cause and fix |
| --- | --- |
| **With the model loaded, even when idle, most of all when typing or switching apps** | The experts hold their RAM, and Windows pages other programs out to make room. Turn on **Low memory** on the Models page (Engine settings): when the free RAM runs low the experts give some of it back, and answers may slow then. Or use the smaller quant (GSQ-RCO IQ3_XXS takes 11.3 GiB, UD-IQ4_XS 16.2), lower **Experts in RAM**, or close programs. |
| **While it answers** | The CPU computes the experts that miss the GPU on almost every fast core. Leave it a few more: with Qwen4 `"--pool-workers", "N"` in the config's `"args"`, with the other models **CPU threads** on the Models page, N a few under your core count. |
| **The display is on the same GPU** | The desktop and the expert cache share the VRAM. Raise **VRAM kept free**. On a laptop that drives the screen from its integrated GPU this does not apply. |
| **You want the PC back between uses** | **Settings › Chat defaults › Free the memory when idle** unloads the model after the idle time you choose and gives back all its VRAM and RAM; the next message loads it again. [SETUP.md](SETUP.md#giving-the-gpu-back-when-idle) |

## Tell us

If none of this helps, or something looks wrong, open an issue: we read them all.

1. **Write a report file**, right after the problem, so the log has its numbers: `./mantissa.sh --report`
   (Windows: open Mantissa's folder from Settings › About › This PC › **Open folder**, then run
   `START-MANTISSA.bat --report` in a terminal there). It writes `mantissa-report.txt` with this PC's hardware, your
   setup and the engine's last log lines. Nothing is sent anywhere, API keys are left out and your home folder is
   shown as `~`.
2. **Open a [bug report](https://github.com/Rccrd12/mantissa/issues/new?template=bug_report.yml)** and attach the
   file. Say what you did, what happened and what you expected, the Mantissa version (Settings › About), the model and
   its quant, and the context. For a speed problem, add a screenshot of the Monitor; for a crash, more of
   `mantissa-<model>.log` if the cause is not in the report's lines.
3. **Slow but working?** A [speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml)
   helps us too, and so do good numbers from your card.

Questions and ideas: [Discussions](https://github.com/Rccrd12/mantissa/discussions).

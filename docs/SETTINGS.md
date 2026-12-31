# Settings

You don't need this page to use Mantissa: the setup writes a config for your PC, and each engine sizes itself at
start. It is here for when you want to change something. Back to the [README](../README.md).

## In the app

Most settings are a click away, and each one says what it does on screen:

| Where | What you can change |
| --- | --- |
| **Models** page, an open model, or the model menu over a chat | the **Quant**, **Drafting** and **Images**, each with the GB it adds, and the **Engine** (Mantissa's, or [llama.cpp in its place](MODELS.md#llamacpp-in-place-of-mantissas-engine)), loaded together with one button; a quant not on the PC is downloaded from the same list, with only the parts picked. The menu's **Context size** changes the running model's |
| **Models** page, a model's **Engine settings** | the context size, the KV cache, Drafting (Auto, MTP, DFlash 2 or Off), the expert cache and the VRAM kept free, the prompt chunk, the CPU threads, and **Low memory** for a PC you use while the model is loaded; a model on llama.cpp has [its own](#a-model-on-llamacpp) |
| **Models** page, **Tune for this PC** | 5 to 12 minutes of measurements on your hardware; it keeps only what is surely faster ([more](#qwen4-35b-a3b)) |
| **Models** page, **Benchmark** on the running model | nothing to change: about two minutes that measure the tokens written and read in a second, with the settings and the sampling you use. Four kinds of text and a long document, three rounds each after a warm-up, the median of each. A question in a chat goes first, and that round runs again. The last result stays in `<config>.benchmark` beside the run config; **Save image** and **Copy as text** make a copy of it on this PC, without names or paths |
| **Settings** › Chat defaults | the thinking level and the thinking budget, the sampling, and **Compact by itself when the context is full** (on: above 80% of the context after an answer, the chat is summed up before the next question), **Disk space for chats** (8 GB, 0 is off): long chats of Qwen4 and Mistral 5 Nano go on without being read again after a restart ([more](#long-chats-on-the-ssd)), and **Free the memory when idle** (Never): the model unloads after 5 minutes to an hour without a request, and the next message loads it again; **Keep the PC awake while it answers** (on, Windows): the PC doesn't go to sleep during an answer or in the two minutes after it, and the screen still turns off |
| **Settings** › Chat defaults › **While you chat** | **Open the Preview by itself** (on), **Turn long pasted text into a file** (on: from 4,000 characters; Ctrl Shift V pastes it as text), and **Tell me when an answer is ready** (off): a notification while you are in another window |
| **Settings** › About and updates | Mantissa's version and its update, and **Engines**: Mantissa Engine's and llama.cpp's versions, and its update when a newer stable one is out ([more](MODELS.md#models-on-llamacpp)) |
| **Settings** › Appearance | the theme, the chats' **Text size** and **Chat width** (Normal), and **Show thinking as it's written** (on) |
| **Settings** › Global instructions › **Questions** | on: when something only you can decide changes the work, the model may end its answer with up to three questions, each with options lettered A, B, C. A click answers; if you answer in words, the model says which option that was and its box lights. Off: the model isn't told how |
| **Settings** › Global instructions › **Work note** | on: in a long job with files the model keeps a short note of the goal, what not to do, what is done, what was tried and didn't work, and the next step ([more](#the-work-note)). Needs **Files** on. Off: the model gets no tool for it |
| **Settings** › Help | nothing to change: what looks wrong on this PC now, and for each usual problem the button that fixes it ([the long version](TROUBLESHOOTING.md)) |
| A chat's **+** › Permissions, or the word left of Thinking | what the model's tools may do in that chat: **Chat** reads and makes a plan, changes nothing; **Ask** (the default) works freely on the copies and asks before a command uses the internet or an MCP tool acts; **Run** asks only after suspicious text (the switch below), and never with that switch off. A copy goes back over your file only on your click, in every mode. An app that sends no `strata_permissions` keeps MCP tools as before, with no card |
| **Settings** › Use on other devices | other devices on your Wi-Fi or Tailscale, their PIN, password or API key, and **Files on this PC**: whether a chat on another device may copy this PC's files into its folder (on, but only with a PIN, a password or the API key) |
| **Settings** › Model tools, or the **+** menu | **Let the model search the web** (off): the web app's model gets `web_search` and `web_fetch`. The question goes to Bing (with Bing News; Wikipedia when neither answers), the top pages are read from the PC running Mantissa, only public addresses, and the model gets their best passages with their links. Other apps never get these tools |
| **Settings** › Model tools › under **Let the model search the web** | **Free**, **Tavily**, **Brave Search** or **Exa** (Free): with a service and its API key saved, searches go there first and the free search is the last resort. The key is kept by the server in `web-search.json` beside the run config and never sent back to a page |
| **Settings** › Model tools › **Look for suspicious text** | on: Mantissa looks for orders to the model (prompt injection) in what comes from outside: web pages, files, MCP answers, commands' output, and the text you paste or attach. The words you type are never looked at. A finding shows in the chat with its words and where they come from, and the model is told not to follow it. From then on the web, a command's internet and the MCP tools that may reach outside wait for your click, in every permission, until you press **It's safe**. It knows the usual tricks, not every one: an order written as an ordinary sentence gets through. An app that sends no `strata_guard` is left alone |
| **Settings** › Model tools › **Offline library** | **Install** first downloads the ZIM reader, libzim (GPL-3.0, so not in Mantissa's builds), from PyPI. Then .zim files already on the PC (Kiwix: Wikipedia, Stack Overflow, documentation), added by their path or from those found in Downloads, Documents and Kiwix's folder, only on the PC itself. Read in place through libzim, in `zim.json` beside the run config. **Let the model search ZIM files** (on, also in the **+** menu): with the web search off the model gets `offline_search` and `offline_read`, the sources named as "Wikipedia (ZIM)" with a link to the article on Mantissa's page; with the web search on, the library answers when the web can't be reached |
| The message box while an answer is written | **Enter** puts the message "At the next step": the model reads it after the tool round running, or it goes as soon as the answer ends when no step comes. Edit or × on its row takes it back; Stop puts it back in the box |
| The message box while another chat's answer is written | the question goes in its chat and is answered after that one; **Take back** under it, or Esc, puts it back in the box. A question left without an answer has **Answer** under it |
| Text selected in an answer | **Write a reply**, the box beside it: the question goes with that text quoted above it, and the message box keeps what it holds. Type or click to write in it, **Enter** sends, Esc closes it |
| A chat's **⋯** menu, or the model menu over it | **Compact the chat**: the model continues from a summary of the messages so far, which stay on screen. A long job's [work note](#the-work-note) goes under the summary, word for word |

## Contents

- [The config file](#the-config-file)
- [Qwen4-35B-A3B](#qwen4-35b-a3b): its flags, the language correction, drafting, tuning for your PC, several conversations at once
- [Inkling 2 Mini](#inkling-2-mini)
- [The thinking level and the thinking budget](#the-thinking-level-and-the-thinking-budget)
- [Qwen tool calls after literal backticks](#qwen-tool-calls-after-literal-backticks)
- [The loop guard](#the-loop-guard)
- [The work note](#the-work-note)
- [A warm start](#a-warm-start)
- [The Responses API](#the-responses-api)
- [For developers: the Qwen4 engine's internals](#for-developers-the-qwen4-engines-internals)
- [The MoE engine](#the-moe-engine): reading a prompt
- [Inkling-2-Small (by hand)](#inkling-2-small)

## The config file

A model's config (the JSON file the setup writes next to the engine) has three parts you can edit:

- `"args"`: the engine's command-line flags. A setup run again keeps the flags you changed.
- `"env"`: environment variables for the engine, set with `./mantissa.sh --setup --env NAME=value` or by hand.
- the server's chat defaults (`"thinking_budget"`, `"reasoning_effort"`, sampling), most of which the dashboard's
  Settings page also changes without a restart.

Each model runs on its own engine: Qwen4-35B-A3B on `mantissa` (`src/program`), the Inkling models on `mantissa-ik2`
(`src/ik2`), the models Mantissa has no engine for on [llama.cpp](MODELS.md#models-on-llamacpp). A model switched to llama.cpp on the Models page keeps its own engine's part as it is, and llama.cpp's is in `"llama"`: `"on"`, `"args"`, `"env"`, `"gpu"` and `"images"`. `build/mantissa --help` lists every flag of the first; the Inkling engine is tuned with `IK2_*` variables.

## Qwen4-35B-A3B

What the setup writes into the config's `"args"`, and why:

| Flag | Default | What it does |
| --- | --- | --- |
| `--max-context N` | by the VRAM | the context; the setup offers 16K to 256K and recommends 32K up to 6 GB of VRAM, 64K for 8-12 GB, 128K from 16 GB. Past 3% of the VRAM (20K tokens on an 8 GB card) the KV cache goes 4-bit and stays all in VRAM (`--kv q4_0 --kv-streaming off`, `--kv nvfp4` on the RTX 50 series) while that takes at most 12% of the VRAM (128K on 8 GB); a longer context keeps INT8 and streams the cells past 3% from pinned RAM (`--kv-resident`). A context changed later in the app is placed by the same rule, in the KV format the config has |
| `--kv int8` | int8 | the KV cache in INT8 with an FP16 scale every 64 values: the attention runs as fast as with FP16 and leaves half that VRAM to experts |
| `--kv q4_0` | past 20K on 8 GB | the KV cache in 4 bits after a Hadamard rotation, all in VRAM. Against INT8 streamed at 120K it leaves over 1 GB more RAM free, reads prompts a little slower (fewer expert slots) and has the same needle-in-a-haystack score (12/12, needles at 5-95% of the context) |
| `--kv nvfp4` | the 4 bits on RTX 50 | the KV cache in NVFP4, the 4-bit format Qwen4 was trained for (vLLM serves it with `--kv-cache-dtype nvfp4`): every value an E2M1 code, an E4M3 scale every 16 values, no rotation; the same VRAM as `q4_0` and the same streaming. The GPU's FP4 instructions on the RTX 50 series (an engine built with CUDA 13), the same bits in software on the other cards. Where the setup goes 4-bit it writes `nvfp4` on the RTX 50 series, `q4_0` on the others. Measured on the 8 GB laptop at 32-128K against `q4_0`: needle-in-a-haystack 9/9 both, Italian errors 10.1 vs 9.4 per 1,000 words (within the noise). |
| `--expert-cache auto` | auto | the experts kept in VRAM: the free VRAM less the reserve. The rest are computed on the CPU from RAM (`--pcie-frac N` sends a share over PCIe) |
| `--vram-reserve-mib N` | the setup writes 900 up to 7 GiB of VRAM, 700 up to 14.5 GiB, 1200 above (the engine alone: 700) | the VRAM left free beside the expert cache. On an 8 GB laptop a 128K prompt once ran the card out of memory with 700. On a 6 GB card 900 leaves ~160 more experts in VRAM (not measured yet). A new setup keeps a value set by hand, not the 1200 earlier setups wrote |
| `--expert-profile P` | the pack's `expert-profile.bin` | which experts start in VRAM; `tools/make_profile.py` writes one from your own routing traces (`--dump-routing`) |
| `--expert-profile-learned P` | the server sets it (`MANTISSA_EXPERT_PROFILE_LEARNED`): `<config>.experts-learned.bin` beside the run's config | the VRAM tier starts from P instead of `--expert-profile` when P is there and fits the model, and the engine writes what its adaptive tier learned there (the experts in VRAM first, then by the routing it counted) after requests, at most every 30 s, and when it ends: a start begins with the experts this PC's conversations use, not the pack's general profile. `MANTISSA_LEARNED_EXPERTS=0`: off |
| `--adapt-every 1 --adapt-swaps 24` | on | the adaptive tier moves the experts a conversation uses most into VRAM, a few every round, starting from the ones its prompt used. 24 a round, or up to 55 MiB of them when the RAM holds every expert (48 of the IQ3_XXS pack), and 110 MiB in an answer's first 10 rounds. `--adapt-swaps 0` leaves the experts where they are |
| `--spec 8`, `--mtp DIR` | on | the model's MTP block drafts up to 7 tokens a round when it was built from the layer Qwen updated on 2026-12-07, 1 (`--spec 2`) when it was built from the one in the model's own file (its 256 experts in 2-bit Q2_0); every draft is checked by the model, so the answer is the same with or without it. The engine drafts and checks as many as pay on the text: the chance the MTP gives each one, put right by how its last ones did, against what one more row costs on this PC. On the 8 GB laptop, eight prompts, up to 7 write 92.8 tok/s and up to 4 92.0; a long JSON 179 and 159. `--mtp-max-t 2` drafts 1 a round again; with drafting off (`--mtp-max-t 1`) prompt lookup drafts on its own, windows up to 8 tokens |
| `--spec-min-p P` | off: the engine sizes the MTP's windows (above); 0.5 with `--draft-switch` | an MTP draft is checked only when the drafter gives it, and every one before it, this chance or more. `0`: always `--spec` - 1 drafts. A request's `spec_min_p` sets its own |
| `--draft-conf C` (with `--dflash2 DIR`) | off | a DFlash 2 window ends at the first draft whose chance of holding, with the drafts before it, falls below C. `auto` sets C from the expert cache as Strata does: 0.8 under 3,000 slots, 0.7 under 7,500, 0.5 under 12,000, then 0.35. On a small card a draft that fails still loads its experts. The answer is the same |
| `--dflash2-tap output` (with `--dflash2 DIR`) | auto | what the drafter reads of each target layer: the layer's output, as Qwen3.8's drafter was trained, or `block-input`, the next layer's input, as Qwen4's was. `auto` picks by the drafter. Only the drafts change, the answer is the same |
| `--dflash2-weights q4` (with `--dflash2 DIR`) | q8 | the drafter's projections rounded to Q4_0 instead of Q8_0: about half their VRAM, which goes to the expert cache on a small card. Only the drafts can change, the answer is the same |
| `--draft-switch` (with `--dflash2 DIR`, `--spec 8`) | off: one drafter alone, the MTP by default (Drafting Auto on the Models page turns it on) | both drafters loaded, and each round drafted by the faster of the two on text as predictable as the one being written: the MTP on prose and chat, DFlash 2 on code, maths and most JSON. The share of the last guesses that held says how predictable it is; what each drafter writes on such text was measured once ([`bench/drafting-modes.md`](../bench/drafting-modes.md)) and is corrected by how long its rounds take on this PC. Both follow every committed token, so a switch costs nothing to catch up. The MTP's windows are 3 rows unless `--mtp-max-t` says. The answer is the same. Both drafters take ~0.47 GB more VRAM than one (on 8 GB, 2190 experts in the GPU's cache instead of 2590) |
| `--prefill auto` | `auto` | `auto`: prompts read in the largest chunk the expert cache can lend its buffers (16384 down to 256, in steps of 256; about 10,500 on 8 GB with Qwen4 35B IQ3_XXS, where 2,048 at 1M tokens of context became 3,328; a prompt longer than the chunk is read in equal parts and lends only their buffers), so a small card's first prompt does not run out of memory. Larger chunks read faster. A number: chunks of that many tokens |
| `--experts-from-gguf auto` | auto | the experts read straight from the GGUF into RAM (18 GiB, which a 32 GB PC holds whole) |
| `MANTISSA_SPILL` (environment; the Models page's **Low memory**) | 0 | `1`: the experts in RAM give their pages back when the free RAM falls under `MANTISSA_SPILL_LOW_GB` (default max(4, 10% of the RAM)), also while the model is idle: the ones the GPU's cache holds first, then the least used, read from the model file if routed and read back in, the most used first, once the free RAM is 1.25 GiB over that floor (until it is 1 GiB over it). With it on, a single GPU under Windows registers 20% of the RAM with CUDA instead of 40% (`MANTISSA_PIN_LIMIT_GB` still decides), since registered experts can't be given back. For a PC used for other things while the model is loaded: with every expert locked, a loaded model left the 32 GB laptop 3.3 GB free and Windows paged the user's programs out, so the PC stuttered |
| `--ple-io direct --ple-inflight 256` | on | the per-layer n-gram table (the second GGUF shard) read row by row, unbuffered, 256 rows in flight. A verify window starts while its rows are still being read and waits for them only at layer 1, which uses them |
| `MANTISSA_PLE_RAM` (environment) | auto | the n-gram table read into RAM, when the RAM left after the experts holds it with 6 GB to spare, on a thread of its own while the rows keep coming from the drive: each verify window then stops waiting for the drive. `0` never, `1` whenever the RAM can be allocated; Low memory (`MANTISSA_SPILL=1`) keeps it on the drive |
| `--ple-gguf F` | the quant's shard 2 (IQ4_NL, 11.5 GB) | the n-gram table's file. `./mantissa.sh --setup --ngram-table q8_0` downloads unsloth's Q8_0 copy (21.8 GB, relative RMSE against the BF16 original 0.0053 instead of 0.0758) and points here at it; read from the SSD row by row, it takes disk, not RAM. A setup again keeps the choice. On the 8 GB laptop it decoded as fast as IQ4_NL and its agreement with llama.cpp was the same within noise, so IQ4_NL stays the default |
| `--cuda-loading lazy` | lazy | CUDA modules loaded on first use: eager loading also loads all of cuBLAS at the first prompt (+1.9 GB of RAM and ~240 MB of VRAM on the laptop) |
| `--vision` | when the picture encoder is installed | the server takes images; the encoder borrows VRAM from the expert cache only while it runs |

**The language correction** (`"env": {"MANTISSA_LANGFIX": "<file>"}`, off by default: `./mantissa.sh --setup --langfix`
sets it, a setup again keeps it, `--no-langfix` takes it out). Qwen4-35B-A3B writes Chinese characters and English words into answers in other languages, in BF16 too
([QwenLM/Qwen4 #22](https://github.com/QwenLM/Qwen4/issues/22) for Italian). The engine applies yi-sudo's
[qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix) (Apache-2.0, ported after its
[Basalt port](https://github.com/yi-sudo/qwen4-langfix-basalt)): a linear probe on the head's input says which of 30
languages is being written, and the logits of the scripts that language practically never uses are lowered before any
sampling step, on every row the model checks. A translation asked for still works: the probe follows the text being
written. With `--langfix` the setup downloads the 30 MB file (pinned, sha256-checked) beside the models. Measured on
the 8 GB laptop (GSQ-RCO IQ3_XXS, Chinese, Japanese and Korean characters blocked, 213 Italian answers read blind) it
did not lower the errors (10.8 a thousand words against 9.2 with thinking high) and made the answers slower, so it is off
unless asked for.

**Drafting or not** (`./mantissa.sh --calibrate`, also offered at the end of the setup) measures on this PC whether the
MTP drafter decodes faster than without it, and keeps the faster. `--drafting on|off` chooses without measuring. A model on
llama.cpp is measured by [its own tuning](#a-model-on-llamacpp).

**Tuning for your PC** (the setup's "Tuning" box on its choices card, off by default, or its question at the end in a
terminal; after the setup, the Models page's Tune for this PC on the running model, in its Engine settings or its menu:
Mantissa closes the model, measures and starts again with it; `--tune-pc` without asking,
`--no-tune-pc` never; or by hand: `python tools/calibrate.py <config>.json`, with the server stopped, because it needs the
GPU) measures the decode speed with a few values of the settings that depend on the PC:
- **Qwen4:** `--pcie-frac` (the share of the experts missing from VRAM that go over PCIe instead of to the CPU) and
  `--pool-workers` (the CPU threads that compute experts: the engine's own count, about two thirds and half of it, or
  the count that stays on a hybrid CPU's fast cores or on one of a Ryzen 9's two L3 caches). From the Models page it also compares
  the drafters: DFlash 2 (or Auto) against the MTP drafter, or the other way round. Each drafter runs in an engine start
  of its own, the current one before and after the other, and Drafting switches only when the other is faster than both
  runs by more than 5%. On RTX 30 cards DFlash 2's block can cost more than it saves. Undo this tuning and Reset to
  defaults put the drafter before back.
- **Gemma 4 and other mixture-of-experts models:** the CPU lane on or off (`--cpu-threads 0`), `--mtp-min-p` and the
  lane's threads.
- **Inkling and Mistral 5 Nano:** the CPU threads (`--threads`, `--cpu-threads`).
- **A model on llama.cpp:** by itself, see [below](#a-model-on-llamacpp).

In a container with fewer CPUs than the computer, every engine counts only the container's.

Each value is measured beside the default, prompt by prompt, in both orders: the second to answer the same prompt can be
20% faster, because its experts are in VRAM already. A value is kept only when it beats the default in every
check, by more than 3%, and the gain is not noise. The defaults' side runs as the engine runs for you, its own PCIe share
included. A number of CPU threads needs a start of the engine, and two starts can differ by 10%: the best one is started
and measured again, the default after it, which takes about a minute more. One that does not start is left out, and the
rest of the tuning stays. A PC that writes under 32 tok/s gets shorter answers, so a tuning takes about 5 minutes at 60 tok/s and 12 at 8.
The setup's stops at about 8: it leaves values out, but still confirms the best of those it tried. The setup writes what it
keeps into the config, and applies it again when the setup runs again on the same PC, model and quant. Switching to another
quant takes out what was measured on the one before and brings back that quant's own tuning, if it had one. A tuning
remembers the version of Mantissa it measured: after an update the Models page says when a value it kept is from another one,
since that value stays fixed while the engine's own choices improve.

While a tuning from the Models page runs, a card at the top of that page shows each step, the time left and **Cancel
tuning**. The rest of the app stays usable: the status under the model's name says Tuning with the time left on every page,
and a question sent meanwhile waits and is answered when the tuning ends. Other apps get a 503 with `"code": "tuning"`.
Engine settings, the context, the port and an update wait for its end too.

When a tuning from the Models page ends, the page shows its result once (from another page, a note leads to it): the speed with what was kept against the
defaults' (both measured side by side in the same engine, since two starts of the engine can differ by 10% on a laptop),
what changed in the config (a value an earlier tuning kept and this one did not confirm goes back to the default), each
value tried and the final check. **See result** in the Engine settings' Tune for this PC row, or the row's Tune for this
PC button, shows it again. **Undo this tuning** in it puts back what the tuning changed, as it was before it (an
earlier tuning's value it did not confirm, for instance), while nothing was set by hand since. **Reset to defaults** there puts every setting a tuning sets back to the product default and
forgets the tuning for this PC (the setup no longer applies it again); the running model restarts with them.

**The offer.** For Gemma 4 and the other mixture-of-experts models a card in the page's corner offers the tuning, because
which side of the CPU lane is faster depends on the quant and the PC. It comes after five answers, the first time the model
has been idle for two minutes, on this PC's page only, and says about how long it takes. It does not come while another
program uses the GPU, on a laptop's battery, when every expert is in VRAM, or when the model was tuned or its settings
changed by hand. **Tune now** opens Tune for this PC on the Models page, the same as its button there. **Later** offers it
once more after a week, and a tuning cancelled while it runs is not offered again for that model. The button on the Models
page is always there. `MANTISSA_AUTO_TUNE=0` turns the offer off.

#### A model on llama.cpp

Its **Engine settings** on the Models page. An empty one is llama.cpp's own choice, and a setup run again keeps them all:

| Setting | llama-server's option | Empty, or the default |
| --- | --- | --- |
| **Context size** | `--ctx-size` | what the setup chose; for a model switched to llama.cpp, the one it had, 64K at most |
| **Images** | `--mmproj` | on, when the model has its image encoder |
| **Drafting** | `--spec-type draft-mtp`, 3 tokens a round, or `draft-dflash`, 7 | On, for a model that has [a drafter](MODELS.md#the-drafter-of-a-model-on-llamacpp). Mantissa's tuning turns it off where the model writes faster without. On an 8 GB laptop Qwen4 GSQ-RCO IQ3_XXS gained at most 5% from it and lost up to 30% after a short prompt ([measured](models/qwen4-35b-a3b.md#llamacpp-with-qwen4s-mtp-drafter)); on a cloud GPU UD-IQ4_XS gained between 6% and about 30%, most with the whole model in VRAM ([measured](models/qwen4-35b-a3b.md#on-other-card-sizes)) |
| **GPUs** | `CUDA_VISIBLE_DEVICES` | every GPU it can use |
| **VRAM kept free** | `--fit-target` | 1024 MiB, or 256 with images on or a DFlash drafter |
| **KV cache** | `--cache-type-k` and `--cache-type-v` | FP16 |
| **Expert cache** (mixture-of-experts models) | `--moe-cache-mib` | off |
| **CPU threads** | `--threads` | chosen by llama.cpp |
| **Prompt batch** | `--ubatch-size` | 512 tokens |
| **More llama.cpp options** | any other, as `llama-server --help` lists them | none |

**More llama.cpp options** refuses an option this llama.cpp doesn't have, and those Mantissa sets itself or that would
open `llama-server` to others: the model, the port, the address, the API key, its tools and its log. The same goes for
their `LLAMA_ARG_*` variables in **Environment**.

llama.cpp's own choices are the same for every PC, so Mantissa tunes each of these models by itself, once, on the PC it
runs on: when the Models page's Load has loaded it, or when it has been idle for two minutes. It waits for a download, for
another program using the GPU and for a laptop on its battery. A question, from the app or from another app, stops it and
is answered; it runs again later. **Cancel tuning** stops it for good, until you press Tune for this PC.

It starts llama.cpp with each value and measures the same answers and prompts:
- `--spec-type none`, Drafting off, for a model with a drafter. The answers are then written with the model's own sampling,
  which decides how many drafts hold. The rest is measured with what won;
- `--cpu-weights`, for a dense model larger than the VRAM: every layer on the GPU but this many MiB, the output head and
  the feed-forward matrices a CPU computes fastest. Mantissa writes them as llama.cpp's `--override-tensor`. If less
  VRAM is free at a later start and the model runs out of it, it starts again with llama.cpp's own choice;
- `--fit-target`, the VRAM llama.cpp keeps free (1024 MiB by default): 512 and 256, when part of the model is on the CPU
  and `--cpu-weights` did not help.
  With images on, or a DFlash drafter, it is 256 from the start, beside the room they need;
- `--threads`: two cores less than llama.cpp's own, two thirds and half of them, when part of the model is still on the CPU;
- `--ubatch-size`, how many tokens of a prompt it reads at once (512 by default): 1024 and 2048, kept only when prompts are
  read at least 10% faster and answers are not slower. Not with `--cpu-weights`: the VRAM it takes is needed there.

What wins is measured again against the defaults, Drafting on, and stays only when it wins both times. None of them changes what the
model writes. It takes one to five minutes. The result is kept for this PC, the context and images: a change of one of
them is measured anew, going back is not. Values put in the config by hand stay as they are. `MANTISSA_AUTO_TUNE=0`: only
when asked.

### Several conversations at once

The engine answers one request at a time and the server queues the others. Its KV cache holds one conversation, so
when agents (a coding agent and its subagents, or two apps) took turns, each read its whole conversation again at every
turn, past the system prompt they share and all of it when they don't. Now the conversation a request would overwrite
is set aside in RAM first: its KV cells, its running state and its latest two checkpoints. When it comes back it is
copied into the KV cache again and only its new text is read; the engine's log says how large it was and how long the
copy took.

| Setting | Default | What it does |
| --- | --- | --- |
| `MANTISSA_PARK_GB` (environment) or `--park-gb X` | 2 | the RAM the conversations set aside may take; when it is full the least recently used one leaves, and is read again if it returns. `0`: off, as before |
| `--park-min N` | 1024 | a conversation is set aside only when a request would overwrite N or more of its tokens |

Not with a layer split across two GPUs. `tools/park_check.py` checks that a conversation comes back as it left: the same
answer with it on and off, and only the new text read.

### Long chats on the SSD

What the model has read of a long chat is also saved on the disk, so the chat goes on after a restart, an unload or
another model with only its new message to read. Qwen4's and Mistral 5 Nano's engines do it, for the web app's chats of
4,096 tokens or more: a shorter one is read again in a few seconds. An incognito chat, a layer split across two GPUs and
other apps' requests have none.

A chat is saved when nothing has run for 30 seconds, before another request takes the engine from it, and before the model
unloads. Only the part that changed is written. A request that arrives in the middle stops the save and goes first.

| Setting | Default | What it does |
| --- | --- | --- |
| **Settings** › Chat defaults › **Disk space for chats** | 8 GB | the most all the files may take, for every model together, from 0 to 64 GB. Full, the chat unused for longest loses its file: the chat stays and is only read again. A lower limit applies at once, `0` removes them all |
| `MANTISSA_CHAT_DIR` (environment) | `chat-memory` beside the config | where the files go, to keep them on another disk |

The disk always keeps 5 GB free. A chat of 44,000 tokens takes 480 MB with Qwen4 and its NVFP4 KV cache, one of 42,000
takes 550 MB with Mistral 5 Nano. Deleting a chat deletes its file, and so does an update of the engine or of the model's
file, which could not read it. The files hold the chat's tokens unencrypted, as the rest of Mantissa's folder.
`tools/chat_file_check.py` checks on your PC that a chat comes back as it left, and times it.

### The system prompt of new chats

Every new chat opens with the same start: its system prompt, the tools and the thinking level. The server finds it,
and the Qwen engine keeps it in RAM once read, so every new chat goes on from it instead of reading it again, whatever
conversation ran in between. The app's chat start is saved next to the model's config (`.<config>.chat-start.json`) and
read while the model loads. Another system prompt, other tools or another thinking level is another start; the engine
keeps four, the least recently used leaving first.

| Setting | Default | What it does |
| --- | --- | --- |
| `MANTISSA_KEEP_PREFIX_GB` (environment) or `--keep-prefix-gb X` | 1 | the RAM the kept starts may take. `0`: off |

Qwen4 writes the thinking level in the first line of the system prompt, so changing it in the middle of a chat reads
the whole chat again: every later token depends on that line. Switching back finds the chat set aside, when it was
long enough to be.

## Inkling 2 Mini

The Inkling engine picks its own settings at load (`IK2_AUTO`): it measures the free VRAM, the PCIe link and the CPU,
then sets the expert cache, the CPU lane, FP8 KV when the context needs it, Q8 dense weights, the chunk size and the
thread count, and prints one line saying what it chose. Anything you set by hand wins, and `IK2_AUTO=0` turns it all
off. The settings and the ready-made configs are in [INKLING2-MINI.md](INKLING2-MINI.md).

## The thinking level and the thinking budget

Two config settings shape the thinking, and only one of them counts tokens:

| Setting | What it is |
|---|---|
| `"thinking_budget"` | the cap on the thinking, in tokens (0 by default: no limit). Past it the server closes the thinking at the next sentence or line end and the answer starts. Settings > Chat defaults > Thinking budget changes it without a restart |
| `"reasoning_effort"` | the thinking level a request gets when it names none: a word. Qwen4 takes `none`, `low`, `high` and `xhigh`; Inkling takes `none`, `minimal`, `low`, `medium`, `high` and `xhigh`; Mistral 5 takes `none`, `low`, `high` and `max`; Gemma 4 takes `none` or `on` (on or off only) |

A `reasoning_effort` the model does not take stops the start before the model loads, with a message that points to
`thinking_budget`.

## Qwen tool calls after literal backticks

| Run config setting | Default | Applies to |
|---|---|---|
| `"qwen_tool_call_recovery": true` | Off | Native Qwen engine, Anthropic Messages, automatic tool choice |

A .NET type name can contain a backtick followed by a number. The server can mistake that backtick for the
start of inline code and return the next tool call as text. Enable this option in the model's run config and
restart Mantissa if this happens. It requires `jsonschema`.

The server looks for a single .NET arity marker in the sentence before the call, on the same line or on the line
above. For example, a sentence could end with ``WeatherGrid`2.`` or ``WeatherGrid\`2.``. Only the possible call waits
for the turn to end: when anything follows it, it goes out as text at once, and the rest of the answer is read as usual.
The server requires native opening and closing tokens, an immediate end-of-message token and a single complete
call matching a tool schema from the request. Incomplete calls, two calls in a row, unsupported schemas and tails over
32,768 characters or tokens stay text. Requests with custom stop strings keep their usual behavior.

Use fenced code blocks for examples. These checks are a heuristic, and clients should still confirm tool actions.

## The loop guard

A quantized model, greedy above all, can fall into a loop: the same sentence, number sequence or block of code again
and again until `max_tokens`. The server watches every answer for one, in the thinking and in the answer, on both
models.

- **What counts as a loop:** the end of what was written is one block of 8-2048 tokens repeated exactly, back to back
  (4 times for a block under 32 tokens, 3 times for a longer one), over 96 tokens at least. In the thinking it takes
  more: 5 and 4 times, over 192 tokens at least (reasoning that drafts a plan again is not a loop). A table's rows,
  an array, a name used over and over or code lines alike are not exact copies of one block back to back, so they go
  on untouched. The check costs a few microseconds a token.
- **The first loop** (the first and second in the thinking): the repeats not sent yet are dropped and the model goes
  on from there with a mild repetition penalty (1.15 over the last 2 x the block's length, at least 128 tokens) for
  the next 2 x the block's length + 128 tokens; then the request's own sampling again.
- **A third loop in the thinking:** the thinking is closed (the model's own end-of-thinking token) and it answers,
  with the same short penalty at first. The thinking is never ended any other way: the answer always follows.
- **A second loop in the answer, or a fourth in all:** the answer ends there (`finish_reason` "stop"). When no answer
  text was written yet (a model without an end-of-thinking token, looping while it reasons), the answer says so in
  one line instead of ending empty.
- **Streaming:** the stream is at most 64 tokens behind the model. Tokens that repeat what came before them are held
  back only for that short tail; a block the model copies from earlier in its output (a draft written again, a
  restated plan) streams on as it is written. What was sent stays; a loop's repeats past the tail are cut from what
  follows.
- **Nothing changes without a loop:** the same engine calls with the same sampling, the same tokens.
- **Across turns (agents):** an agent can loop with every answer short and fine - the same tool call, the same result,
  the same call again. When a request ends with tool results and its last call (name, arguments and result all the
  same) is the 3rd of its kind among the last 12 calls since the user's last message, a short message follows that
  result, marked as the server's: the call gave nothing new, so use what is there, try a different approach or answer.
  Only that prompt changes; the model goes on. A command run again after an edit gives another result, so it does not
  count. The note is worded differently at the 3rd, 4th and 5th run; the last one says a block comes next. A call
  made again after those three notes is **blocked**: it never reaches the client, the server answers it in the prompt
  ("not run") with a firmer note and the model goes on in the same answer, its thinking started for it a step away from
  the call (worded differently each time). It is never stopped: if it writes the blocked call again, the same happens,
  a little hotter (temperature +0.15 a time from the 2nd, at most 1.5), until it does something else. A user's bare
  "continue" / "proceed" / "ok" does not start the count over, and the model is told at once which calls stay blocked.
  Within a row of the same call, a result that differs only in numbers or garbled bytes counts as the same (not for a
  wait with `sleep`). Blocks count in `/metrics`
  `loop_guard.tool_blocked` and `mantissa:loop_guard_tool_blocked_total`.
- **A conversation that repeats itself:** once one piece of the model's own text turns up in 3 of its messages (or
  one call with the same result has run 3 times), the prompt leaves out what the model already wrote: a sentence of
  its reasoning or a paragraph of its answer text that it wrote before, and a tool round whose calls and results all
  repeat earlier ones with nothing new said. The model then reads what it found once, not dozens of copies of the
  same thoughts to go on from (one long prompt held a sentence 543 times). Only the prompt changes, and each
  message depends only on the ones before it, so the next request's prompt starts the same and the cache holds.
  Counted in `loop_guard.collapsed` and `mantissa:loop_guard_collapsed_total`.
- **An answer that ends the turn with nothing new:** in a conversation that repeats itself a model can end its turn
  with its own words about the loop ("OK - the loop guard is right. Break out: use what I have") or with what it
  already said - and the agent stops there while the work is not done. Such an answer goes on: a short user message,
  marked as the server's, follows it ("do not stop here, the task is not done: take the next concrete step") and the
  model continues in the same answer. An answer with anything new in it - a finding, an answer to the user, one line
  of it - ends the turn as always, however short it is, and so does any answer after 3 such notes in one answer. An
  answer to the user is never kept going: when the request ends with a user message, not a tool result, the model is
  answering the user, and a sentence said again across user turns is the user asking the same kind of thing again,
  not a loop (#921). The reasoning is not re-opened: it was closed before the answer went out, so the model goes on
  in the answer's own channel (a client sees the answer continue, not its thinking rewritten, with a paragraph break
  before the continuation). Counted in `loop_guard.kept_going` and `mantissa:loop_guard_kept_going_total`.
- **A turn-end marker inside the thinking:** a model that quotes these markers, or writes about them, wrote them in its
  thinking - and there the server ended the turn (or the engine itself, at its EOS token): the thinking was cut off
  and the answer never came. Inside the thinking such a marker is the model's text, not the turn's end: the server
  skips the marker's token and the thinking goes on; at the engine's own end-of-sequence token it goes on from the
  quote with a short note as the server's (at most twice), and the thinking continues in its own channel. In the
  answer a marker other than the engine's own EOS token, written as text - quoted in inline code or a code fence, or
  inside a tool call's arguments - is text too; a marker spelled out of ordinary pieces in the answer's prose still
  ends it, and so does the engine's EOS token there (a call cut off by it is incomplete, not failed).

The server window gets a line for each loop broken (`[mantissa] loop guard: a 19-token block 5 times in the answer at
token 1,763: repeats dropped, a short repetition penalty`); the dashboard's Monitor marks that request (Loop guard,
on hover what it did) and counts the loops since the start, as do `/metrics` (`loop_guard`) and
`/metrics/prometheus` (`mantissa:loop_guard_*_total`; the notes across turns: `[mantissa] loop guard: `bash` 3 times with the
same arguments and result: a note after it`, `mantissa:loop_guard_tool_repeats_total`).

Off for the server: `MANTISSA_LOOP_GUARD=0`, or `"loop_guard": false` in the run config. A request can choose for itself
with `"loop_guard": false` (or `true`) beside its sampling fields (Chat Completions, Anthropic Messages).

## The work note

Compacting a chat keeps a summary, and in a long job a summary loses what matters most: what was already tried and what
you said not to do. With **Files** on, the model has a tool, `work_note`, for a note of the job with five parts: the goal,
what not to do, what is done, what was tried and didn't work, and the next step.

- **It opens beside the chat**, from the clipboard at the top right once there is one, or from Ctrl K. Every line can be
  changed, added or deleted, also while the model works. The model only adds lines; it can rewrite just the goal and the
  next step. A line that says all another one says, and more, takes its place. A part keeps 12 to 24 lines, and past them
  the oldest leaves.
- **Done needs a check.** A line counts as done after a command that ended well following the last change to the files,
  and says which one. Before that it stays under **Not checked yet**, and moves by itself when a command ends well.
- **It is written while the model works.** Left to themselves the models almost never write in it, so in a job of 6 tool
  calls or more Mantissa asks at the moments that matter: when something the model changed works, when what it tries has
  failed twice, after 8 rounds without a line, and once when the context is 70% full. The model's next words are then the
  line itself, without thinking about it first, and the job goes on. There are always 3 rounds or more between two
  lines, and the goal doesn't change there. A model on llama.cpp's own server is asked in words only.
- **After each answer of a job the note is brought up to date** while you read: with what the tools did, and with a rule or
  a next step you gave in your message. The model reads the note as it is and adds what is missing. A job begins at 6 tool
  calls, or at 3 when a file was changed or a command ran. A message, a summary or a question in another chat stops the
  update at once, and the next answer asks again. When two answers in a row without tools had nothing to add, it waits for
  the tools to run again.
- **What it costs**, on an RTX 5070 Laptop 8 GB on 31 December 2026, with Qwen4 35B A3B in IQ3_XXS and Mistral 5 Nano in
  Gyro-S: a line asked for while the model works took 0.8 to 3.0 s, once 10.8, and was written 19 times out of 19. The
  update after an answer took 1.3 to 3.1 s with Qwen4 and 2.6 to 5.8 s with Mistral, and the first word of the next answer
  came up to 0.4 s later. In 6 small jobs the note held 35 of the 36 facts looked for before any summary.
- **Under a summary it goes back whole**, word for word, and before compacting a job Mantissa asks for what is still
  missing. In 8 small jobs on 31 December 2026, half with Qwen4 35B A3B in IQ3_XXS and half with Mistral 5 Nano in Gyro-S,
  after three summaries more the way that had failed was still known in 8 jobs of 8 with the note, and in 1 of 8 without.
- **It doesn't make the chat be read again.** The lines asked for while the model works stay in the chat as it wrote them.
  What it is asked after an answer is left out of the chat. The note goes to the model only under a summary, or under
  your next message when it changed in a way the model hasn't seen.

The switch is **Settings** › Global instructions › **Work note**. It adds the tool's description, about 250 tokens, to the
start of the chats with Files on, so turning it on or off in the middle of a chat reads that chat again once. An app that
sends no `strata_note` gets none of this. `tools/worknote_check.py` tries it on the running model with two small jobs: what
the note holds after the job and once asked, the seconds each line took, and what the model still knows after a summary
with and without the note.

## A warm start

The first answer after the model loads used to be slower than the next ones: on Qwen4 the CUDA kernels load on first
use (`--cuda-loading lazy`) and each decode window's CUDA graph is captured the first time its size comes up, and Inkling's expert cache started empty.
Two things now happen at load:

- **A warm-up answer.** Each time the model loads (the server's start, the Windows app's first load, a load after an
  idle unload or a context change) the server has the engine answer "Say hello in five languages." (48 tokens, thinking
  off, the run's sampling) and throws the answer away: it counts nowhere. `MANTISSA_WARMUP=0`: off.
- **The experts the last runs used.** Beside the run's config, `<config>.experts-learned.bin` keeps what the expert
  cache learned (Qwen4: `--expert-profile-learned`; Inkling: `IK2_WARM` and `IK2_WARM_SAVE`; Mistral 5 Nano:
  `NEMO_PICKS`), written after requests and when the engine ends; the next start fills the VRAM with them. Delete the
  file to start again from the pack's profile (Qwen4), an empty cache (Inkling) or the experts our test texts used
  (Mistral 5 Nano, `serve/mistral5-experts.bin`). `MANTISSA_LEARNED_EXPERTS=0`: off.

## The Responses API

The `/v1/responses` cache, background queue and limits are server settings with their own page:
[RESPONSES.md](RESPONSES.md#settings-and-metrics).

## For developers: the Qwen4 engine's internals

How the engine computes each step, and the switches that turn a path off to compare it with the one it replaced. The
defaults are what measured fastest; you don't need these to use Mantissa.

**The CPU's experts, one batch a layer.** The experts of a layer missing from VRAM are computed by the CPU pool in one
batch: each expert's gate/up rows in parts, then, as soon as its own parts are done and its intermediate quantized (by
the thread that finished the last part), its down rows, with the last parts of each list a quarter of the others. Until
2.0.1 these were three steps with a wait for every thread between them, so on a CPU with fast and slow cores (P- and
E-cores) every layer waited twice for the slowest one. The results are the same bits.

**The VRAM experts, a weight row once for several tokens.** In a decode window of several tokens an expert in VRAM is
often routed by more than one of them (on JSON, windows of 8 tokens, most of them). Its gate/up and down rows are now
read and decoded once for 4, 3 or 2 of those tokens at a time instead of once per token: each block's weights decoded
once and applied to every token's activations, the IQ3_XXS grid read from shared memory, and the groups of experts
shared by at most 24 rows of thread blocks. The sums are the
same bits. A down row of 16 calls
(n_ff 512 of an i-quant) takes two a warp instead of leaving half of its warp idle, and the swiglu and the q8_1
quantize between gate/up and down are one kernel over the entries the window uses; the same bits.

**The window's size after slow rounds.** DFlash 2's window takes the size that commits the most tokens a millisecond by
each size's measured round time. A round's time moves with the experts it reads, not only with its size, so a few slow
rounds of 8 rows could price 8 rows out, and a size not chosen is not measured again. A size not measured for 32 rounds is now tried again
(while its drafts likely hold), its round replacing its old figure. Each size's figure is the lower median of its last 8 rounds, and the round that captures a
size's graph does not count: a round's time has a long tail that does not depend on its size, and a running mean carried the stalls into the figure of the size chosen most while
a size probed a few times kept its quiet rounds. `MANTISSA_WINDOW_TRACE=1` writes each window's choice to stderr (`WT` lines).

**The PCIe share of a short prompt.** A message of up to 64 tokens (`--short-read`) is read a window of 7 or 8 tokens at a
time. Without `--pcie-frac` the engine times these windows with 35% of the missing experts over PCIe and with the answer's
share, and reads the next ones the faster way.

**The PCIe share (with `--pcie-frac N`).** Of a layer's experts missing from VRAM, a share goes over PCIe only on a
layer with 4 or more of them (as Basalt does), the ones with the most rows first.
A copy kernel moves them. On an RTX 50 with DFlash 2 the dense projections on
tensor cores (below) leave the GPU waiting for the CPU's experts, and a share of 0.55 with the copy kernel (scaled
down on a link under 20 GB/s) pays where the CPU computes a missed expert slower than the link carries it: decoding
starts at 0, and every 48 windows (and 1 GB of rows) the CPU's speed over its expert rows (the `pool multi` line's
GB/s) is set against the link's probe; a light stretch reads slow (UD-IQ4_XS, chat: 16 GB/s once against 35-45), so
the share changes only when two such periods in a row agree, at most 4 times. It is taken when the CPU's best period without it
is under 1.15x the link's speed (a period slowed by something else, such as Windows paging the experts out with the
RAM full, does not turn it on: UD-IQ4_XS read 8-24 GB/s on a laptop at 99% RAM) and kept under 1.3x (the reading falls with the CPU's load: IQ3_XXS reads 23 GB/s at 0, 17-22 with the share). On the laptop the IQ3_XXS pack's rows run at 18-21 GB/s against 21-25, the UD-IQ4_XS pack's at 43-46, so the first takes it and
the second does not. The copy kernel runs on a stream of its own beside
the layer's VRAM experts, with 1 block a multiprocessor, so the link and VRAM work
at once; more blocks take SMs from the VRAM
experts; the same bits. Elsewhere it stays off, where prose and chat lose more than JSON gains.

**The drafter beside the verify.** The DFlash 2 drafter used to run after the verify. Its window attention now runs a block for each run of 64 keys, read once for
all the query rows and heads that share it, instead of a block for each row and head that read every key again; the same sums to float rounding (the `dflash2_attn_parity` test checks it against a CPU
reference). The drafter's context is committed inside the window's
graph, on a stream of its own, as soon as its last tap is written (layer 36 of 40), as Basalt does, instead of after
the window, and the host then only books the rows that hold. The answer is the same.

**A card that holds every expert: the window without the host.** In a decode window each of the 40 layers stops at
its router, hands the routed experts to the host, and waits for the host's plan of where each one runs (VRAM, PCIe or
the CPU), even on a card where all of them are in VRAM and the CPU has nothing to compute. When the residency table
has every expert in VRAM as a window starts, the window now runs a graph of its own, as Strata's and Basalt's
zero-doorbell window (MIT): each layer's plan is built on the GPU from the device's copy of the table, the VRAM
experts write their rows straight into the combine's input, and nothing waits for the host between the embedding and
the head. The same experts run on the GPU as in the window that asks the host, so the tokens are the same. The table
is read before every window, so a card that lends slots to a long prompt or to the picture encoder, or swaps an expert
in, takes the window of before until the table is whole again; a layer split keeps it always. The engine prints
`every expert in VRAM: the windows run without the host between layers` the first time, and the decode timing line
counts the windows that did. The plan built on the GPU
takes a thread an entry instead of one thread for the layer.

**The CPU's i-quant rows on AVX-VNNI.** On a CPU with AVX-VNNI (Intel Core 12th gen and Core Ultra, AMD Zen 5) the
IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S and IQ4_XS expert rows add each token's products with one `vpdpwssd`, as the K-quant
rows already did; the same bits. An IQ3_XXS expert routed by one token of the window (on JSON most of the CPU's) takes
its own one-token dot there too, as does IQ3_S, their grid rows read by one gather.
`MANTISSA_NO_AVXVNNI_IQ=1` keeps the AVX2 form.

**RTX 50: the dense projections on int8 tensor cores (on by default on an RTX 50).** A decode window's GDN qkv, z and
output projections, QSA q and output projections and the output head run with Basalt's dense kernels (MIT):
each 32-value block's integer dot for 16 rows and 8 tokens in one `mma.sync`, the weights staged in shared memory by
bulk copies. Compute capability 9.0 or newer (on consumer cards the RTX 50 series); Q4_K, Q5_K, Q6_K, Q3_K, Q8_0,
IQ4_XS and IQ3_S weights, the others keep the mat-vec. The same terms as the mat-vec added in another order, so the
logits agree to a float rounding, not in bits, so a greedy answer can take another path (the laptop's JSON test
puts a newline after its opening bracket, then writes the same items). On by
default on compute capability 12.x (the RTX 50, where it was measured); `MANTISSA_DENSE_TC=1` takes it on 9.0 and
newer, `=0` turns it off.

**Writing: the CPU rests while it waits (Qwen4 and the MoE engine, on by default on Intel CPUs since Alder Lake).** The threads that compute
the experts outside the VRAM waited for the next layer, and the engine for the GPU, by spinning. A laptop's CPU and GPU
share their power, so on an RTX 5070 Laptop the spinning left the GPU 47-50 W; now the threads sleep on the address the
next layer is written to (UMWAIT, a wake of about a microsecond) and the GPU takes about 60 W. `MANTISSA_CPU_REST=0`
makes them spin; `=1` rests them in the other models' engines too, where it isn't measured.

**Writing: the vocabulary head in two passes (on by default where its tensor cores are).** The head is the largest matrix
a word needs, 350 MB in Gyro-M-fast and 417 in IQ3_XXS, all of it read to keep one word. A first pass reads the two high
bits of each weight and scores every word roughly; the 8,192 best get their exact score, with the bits the whole head
gives them, and the others can't be picked. The best word was the same on each of 4,591 tokens. With DFlash 2 the head is
still read whole. `MANTISSA_HEAD2=0` reads it whole.

**Writing: a window's missed experts shared with the PCIe link.** With the MTP, or no drafter, the CPU computed every
expert outside the VRAM. Each window now sends some of them to the GPU, as many as let the CPU and the link end together
by what each was measured to take, and none where that would save less than sending costs, as in most prose. It needs
every expert in RAM, and is on by default with an RTX 50, and with an RTX 30 unless DFlash 2 drafts; `--pcie-frac` sets a
fixed share instead, and `MANTISSA_LINK=0` leaves them all to the CPU. On an RTX 3070 (PCIe 4 x16, IQ3_XXS, the MTP,
2026-12-31) it took 109 tok/s to 115 beside 14 threads of an EPYC 7302P, and 90 to 119 beside 5, about what a CPU of six
cores has. `MANTISSA_LINK=1` turns it on for an RTX 20 or 40 too, where it was never measured: there the CPU computes them
all by default, and Tune for this PC finds a fixed share.

**A conversation's memory grows with the text (Qwen4, in the app and its server).** With a context above 16K and the expert
cache on auto, the K/V and the indexer's keys take VRAM for the text there is instead of the whole context, and the rest
holds experts; a long chat takes it back from the expert cache as it grows. `MANTISSA_KV_GROW=0` takes it all at the start.

**RTX 50: programmatic dependent launch (Qwen4 and the MoE engine, on by default on an RTX 50).** A window is about a
thousand short kernels in a row, and each now starts its launch while the one before ends, then waits for its results: the
same bits.
`MANTISSA_PDL=0` launches them one after the other; `=1` turns it on in the other engines and on every card that has it.

**The hyper-connection weights** (`hc_*`, 240 small matrices) are read straight from the GGUF's Q8_0 blocks instead
of the pack's BF16 copy: about 320 MB of VRAM goes to the expert cache instead (on the 8 GB laptop 1354 slots instead
of 1187). Answers can differ slightly from the BF16 copy, because they use
the file's exact values.
UD-IQ4_XS and UD-IQ3_S keep the up matrices in Q6_K: those are read as they are too, each row at 8-byte steps (338 MiB of
VRAM with UD-IQ4_XS, 2,028 slots instead of 1,820 on the 8 GB laptop at 128K).
In a decode window the read's norm takes a block per token and stream instead of one per token (a window's 8 blocks
left most of the GPU idle), and its down step copies the next activation tile in while it uses this one; the same
bits.
Each weight chunk is turned into floats once for all the window's tokens (a byte permute and an add, not an I2F), the
activations sit in shared memory without bank conflicts, the up step keeps its activations in registers and reduces
the window's sums together, and both steps are built once a window size so a chunk's dots run side by side: the same bits.
Three more kernels for the same read issue a block's loads together instead of a row at a time, and write the same
bits: each down row's chunks split over a block's warps, some rows of the up step loaded ahead of their sums, and the
norm's products kept in registers. Qwen4 35B-A3B takes all three (2 rows a block up to 2 tokens, then 4; 8 rows ahead).
`fused_gr_bench` (a test target) times every choice on the card, checks the bits and prints the fastest.

**Reading a prompt: three parts from Strata** ([Strata](https://github.com/Niko1221/Strata), MIT):

* The hyper-connection read's up projection and its mix are one kernel, so the 4 x n_embd floats per token the
  projection wrote and the mix read back are never stored. Chunks under 33 tokens keep the cuBLAS projection
  and the mix.
* The GDN recurrence takes the value heads of a key head in one thread, its inputs copied in blocks of 8 tokens while
  the block before computes, and its norm a warp per head. `pf_hc_gdn_parity` checks it against the
  columns kernel, which other head counts still take: the same bits.
* The first chunk's PLE rows are read from the SSD while layer 0 runs, not before it: the same rows.

**Reading a prompt: the dense projections on int8 tensor cores, and fewer bytes a token.** The GDN qkv, gate and
output projections and the QSA q and output projections of a prompt chunk run on llama.cpp's MMQ kernels (MIT) from the
GGUF's own blocks: the chunk's 16-bit rows quantized once to q8_1, a product per weight. The keys and values (BF16) and
the shared expert keep cuBLAS, and the hyper-connection products too (on MMQ they were slower). Like the
decode window's tensor cores above, the logits move by a rounding, not further from llama.cpp: against it with an F16
K / V cache, Mantissa with its NVFP4 cache, the mean KLD is 0.0309 against 0.0311 with the FP16 projections, the same
top-1 (92.95 against 92.98 %), the prompt-read part 0.024-0.040 a text against 0.023-0.040 (`tools/kld_vs_llama.py
--kv config`; with a q4_0 cache, 0.0285 against 0.0271). The chunk's buffers take about 255 KB a token instead of 450:
where Strata's fused kernels read every streamed chunk's experts, MMQ's q8_1 rows and FP32 intermediate are sized only
for a chunk under 2,048 tokens, the FP16 layer (IQ1_M)
gathers one expert's rows at a time, and the hyper-connection read's intermediate sits in the region the halves share.
`--prefill auto` then picks the largest chunk on a 256-token grid up to 16384. Fewer, larger chunks were no faster on a 21,075-token prompt.

**Reading a short prompt: the CPU beside the GPU.** A chunk under 2,048 tokens copies the experts it picked that are not
in VRAM to the GPU after each layer's routing, and the CPU lane that computes them in decode used to wait. It now computes
the ones with the fewest tokens, since a copy costs the same for one token as for a hundred, and the GPU the others. How
many it takes is worked out for each layer from what the two sides measured on the layers before, so that they end
together. The idea is [Strata](https://github.com/niko1221/strata)'s CPU share (MIT). The CPU rounds differently from the
GPU, as in decode, so the last digits move. `MANTISSA_PREFILL_CPU=0` leaves every expert to the GPU, as before.
MMQ's tiles in a launch of several experts are as wide as suits them all, not only the one with the most tokens.

**Reading a prompt: two queries a block in the attention.** With 8 query heads a KV head (Qwen4 35B-A3B) the NVFP4
prompt attention filled 8 of its tensor-core products' 16 rows; it now takes two neighbouring queries a block over the
union of their selected cells, which they mostly share, so all 16 rows are in use and a shared cell is read and decoded
once. Every query still sees exactly its own cells; only the order of its sums changes. Against llama.cpp with an F16 K / V cache, with Mantissa's
NVFP4 cache, the prompt-read KLD is the same or lower on every text (long: 0.0246 against 0.0247).
`qsa_prompt_attn_parity` checks the pairs with
`QSA_PARITY_HEADS=16`.

**Reading a prompt: the GDN convolution normalises q and k itself.** The q/k L2 norm runs in the convolution's kernel,
so the chunk's q and k are not read and written a second time: the same bits.

`MANTISSA_PREFILL_TIMING=1` prints the GPU time of each phase per prompt, with Strata's names (`STRATA_PREFILL_TIMING`),
the hyper-connection read in its parts and its write on a line of their own.

## The MoE engine

`mantissa-gemma4` runs the mixture-of-experts models its ModelSpec composes. Gemma 4, Qwen3 MoE (`qwen3moe`) and
DeepSeek 2 (`deepseek2`: GLM-4.7-Flash) were checked against llama.cpp token by token; another architecture whose
layers are all of the kinds it composes runs too (`--arch-untested`, which the server adds), and the server checks it at
its first load: the engine scores a fixed text of about 500 tokens in English, Italian and code (`serve/arch_check.txt`,
the engine's `PPL` command, a few seconds), and a model that predicts it far worse than a working model does
(perplexity above 60, or fewer than 25 % of its tokens its best guess) is not served: a request gets "Mantissa does not
run this model correctly yet, so it was not loaded." The verdict is kept beside the run config
(`<config>.arch-check.json`) for that model file and that engine, so the check runs once; the server's log says the
numbers. `"arch_check": false` in the run config loads such a model unchecked. The thresholds are provisional, to be
calibrated with working models and deliberately broken pieces.

Its flags and switches for reading a prompt:

| Setting | Default | What it does |
| --- | --- | --- |
| `--prompt-chunk N` | `-1`: the largest that fits, at most 4096 | a prompt without pictures is read in passes of up to N tokens. Each pass copies every expert a layer needs to the GPU once, so fewer passes copy less. The pass's buffers are lent by the expert cache's last slots while it runs, so the cache keeps its size for the decode; `-1` takes the largest of 4096, 3072, 2048 ... that leaves two layers of experts in the cache. Not with `--attn-blocks`, MLA models, a model whose attention takes the shared GQA block or `--dump`. `0`: passes of `--chunk` |
| `--chunk N` | 256 | the passes of a prompt with pictures (a picture's tokens all in one pass) and of `--dump`; with `--prompt-chunk 0`, every prompt's |
| `MANTISSA_G4_MMQ` | on | a pass of 16 tokens or more multiplies its quantized weights with llama.cpp's MMQ kernels (int8 tensor cores) and its F32 / F16 / BF16 ones (the router) with cuBLAS, instead of the decode's kernels 8 tokens at a time. `0`: the decode's kernels for every pass, as before 2.0.1 |
| `MANTISSA_G4_ATTN_TC` | 2 | a pass of 16 tokens or more computes its attention on tensor cores (heads of 64 to 512, and MLA's latent space); each query is multiplied as two FP16 halves, so the scores stay as close to the FP32 kernel's as the cache's FP16 lets them. `1`: the kernel before it, two passes over the keys, for the cards older than the RTX 30 series. `0`: the FP32 kernel |
| `MANTISSA_G4_ATTN_F16` | off | `1`: that attention adds up in FP16 where it is enough. Faster in short prompts and with a window, slower in long ones and with heads of 128 values (Qwen3 MoE) |
| `MANTISSA_G4_MLA_HEADS` | on | a long prompt of a model with MLA (DeepSeek 2, GLM-4.7-Flash) reads each head's own keys and values, made again from the latents for the pass, where that takes fewer products than reading the latents. `0`: always the latents |
| `MANTISSA_G4_GROUP_DIRECT`, `MANTISSA_G4_GROUP_GLU` | on | a launch multiplies 16 experts where they are in the cache, and applies the gate's activation in the same launch. `0`: gathered side by side first, and the activation in a kernel of its own |
| `MANTISSA_G4_SWEEP` | on | while a prompt is read, an expert copied to the card takes the place of one of a layer already passed, not of one of the layers to come. `0`: of the least used of all |
| `MANTISSA_G4_LANE_ROWS` | 2048 | the longest pass, in tokens, whose least used experts the CPU computes instead of copying them: those that few tokens picked, as many as end each layer soonest by the times measured on this PC |
| `MANTISSA_G4_LINK_LEARN` | on | the link's speed from RAM to card, measured at load, is corrected with the times of a prompt's own copies: it decides how many experts the CPU computes. `0`: load's for good; `2`: what each prompt measured in the log |
| `MANTISSA_G4_LINK_GBS` | measured | that speed, in GB/s, instead of the one measured at load; a debugging aid |
| `MANTISSA_G4_COPY_BATCH` | 8 | the experts copied to the GPU with one call to the driver in a prompt, half as many while writing. `1`: one at a time |
| `MANTISSA_G4_CHECK` | off | a debugging aid, slow: every product and attention of a pass of 16 tokens or more is done again the old way and compared; the ones that differ by more than `MANTISSA_G4_CHECK_TOL` (0.02) of their largest value, or hold a NaN, are printed |

Its settings for generating:

| Setting | Default | What it does |
| --- | --- | --- |
| `MANTISSA_G4_ADMIT_MAX` | 16 | the CPU's most used experts copied into the cache after a pass, ranked over all layers. `0`, to compare two builds: the cache stops learning and the CPU lane takes no part of a prompt, since both follow measured times. With the MTP drafter a greedy run can still differ from the last one |
| `MANTISSA_PIN_LIMIT_GB` | half the RAM less 0.5 GB under Windows, no cap elsewhere | the experts kept in pinned memory, layer by layer up to this many GB, and none past a layer whose pinning took VRAM away; the rest stay in pageable memory and the CPU lane computes them. Under Windows pinned memory comes out of the GPU's shared memory, half the RAM: Flint 1.1's 20 GB of experts on a 31 GB laptop, all pinned, failed to load with CUDA out of memory. Pinned layers are faster: with none pinned GLM-4.7-Flash read prompts 2-3x slower. `0`: none pinned. A layer of a type the lane does not compute, in pageable memory, keeps the lane off |
| `MANTISSA_G4_LEARN_LATE` | on | the cache learns from a pass while the next one runs, or while the drafter does, into slots that pass does not read. `0`: before the pass, with the GPU waiting |
| `MANTISSA_G4_Q8_EARLY` | on | while writing, the int8 copy of a matrix's input is made by the kernel that computes that input. `0`: by a launch of its own |
| `MANTISSA_G4_EMBD_WARM` | on | the vocabulary's embeddings are read through once after the load, where that leaves 1 GB of RAM free, so that a new token does not wait for the disk. `0`: a row when it is needed |
| `MANTISSA_G4_WARM` | the server sets it to `<config>.experts-learned.bin` | how much each expert has been used, written after requests and at the end: the next start's cache begins with the experts this PC uses most instead of empty. `MANTISSA_LEARNED_EXPERTS=0`: off |
| `MANTISSA_G4_VRAM_MARGIN_MB` | 450 | the VRAM the cache leaves free when it is sized, before the drafter and the decode's buffers are loaded |
| `MANTISSA_G4_VRAM_KEEP_MB` | 200, or the margin above when it is set | the VRAM left free once everything is loaded: what is free past it becomes more room for the experts. With `--cache-gb` the cache keeps the size asked for |
| `MANTISSA_G4_VRAM_PAST` | on | Windows counts a few hundred MB of VRAM less than the card has: the engine takes them for the experts too, checks before each prompt that they are still in VRAM and gives them back when another program needs them. `0`: only what Windows counts |
| `MANTISSA_G4_HEAD2` | on | the vocabulary's matrix (Q8_0, Q6_K, Q5_K) read in two passes: the first reads the four high bits of each weight and scores every word roughly, the second gives the 512 best their exact score. `0`: read whole |
| `MANTISSA_G4_HEAD_RAM` | on | where a model's experts do not all fit in the VRAM, the low bits of that matrix, read for the 512 best words only, stay in RAM and leave their place to more experts (Gemma 4 26B in `UD-Q4_K_XL`: 369 MB, about 98 experts). `0`: all of it in the VRAM |
| `--attn-blocks 1` | off | every layer's attention through the shared GQA block (src/blocks). Without it the engine's own kernels run every model whose layers they take: Q / K norms or none, NEOX or NORM rope or none, V as wide as K, a learned sink a head or none (Flint, gpt-oss); another model takes the block by itself and says why at start |
| `--suffix N`, `--suffix-k K` | 3 with `--serve`, 3 (4 with `--mtp`) | the suffix drafter: when the conversation's last N tokens or more appeared earlier, the K tokens that followed them are guessed and checked in one pass with the next token. It costs nothing when there is no match, beside an MTP it takes the rounds where it is expected to keep more in the same time, and how many of the K are checked follows how often guesses after such a match held and what a round of that many tokens takes. `--suffix 0`: off; a request's `suffix=0` or `spec=1`: off for it. A `--tokens` run drafts only with `--suffix N` |
| `--mtp-nextn 0\|1\|FILE` | 1 with `--serve` | a model whose GGUF carries its own MTP block (`nextn_predict_layers`: GLM-4.7-Flash, DeepSeek V3, Ling 2) drafts with it: the block runs as one more layer, its experts in the same cache, its KV cache kept up after every pass, and its guesses are checked as the suffix drafter's are. It drafts when the suffix drafter has no match. On the 8 GB laptop GLM-4.7-Flash writes 13 to 20% faster with it (27 December). `0`, or Drafting off on the Models page: none; a request's `mtp=0` or `spec=1`: off for it. A GGUF quantized without its block, as unsloth's GLM-4.7-Flash, takes it from an MTP-only GGUF: `--mtp-nextn GLM-4.7-Flash-MTP-only-Q8_0.gguf`. GLM-4.7-Flash's (2 GB, the model's own weights in Q8_0) downloads with the model; one set up before gets it when Drafting is set to MTP on the Models page. The setup also finds one beside the model |
| `--mtp-k N` | 4 | the most guesses a round |
| `--mtp-min-p P`, `MANTISSA_G4_MTP_LOG` | 0.6, off | a guess the drafter gives less than this chance ends the round, the first aside. `MANTISSA_G4_MTP_LOG=1`: a line a round on the log, with its time, the tokens it kept and each guess's chance |
| `MANTISSA_G4_MTP_GRAPH` | on | Gemma 4's MTP drafter runs a guess as one CUDA graph instead of a launch a kernel. `0`: launched one by one |
| `MANTISSA_G4_GIVEN=N` | off | a test, for a `--tokens` run with a drafter: the last N tokens are an answer already written, taken in place of the model's choices, so that two runs guess at the same text and the guesses they keep compare |
| `MANTISSA_G4_LANE_BENCH`, `MANTISSA_G4_VRAM_INFO`, `MANTISSA_G4_TOPK_CHECK`, `MANTISSA_G4_MTP_PROF`, `MANTISSA_G4_CACHE_CHECK` | off | diagnostics: the CPU lane's speed at load, where VRAM goes, the GPU's 64 best logits against the host's, a drafter guess's GPU time and its head's share, every cached expert compared with its host copy after the load and each answer |
| `MANTISSA_G4_LANE_SKIP` | off | a timing test only, with wrong text: the CPU lane returns zeros |

The new kernels change the last bits of a prompt's sums, so a prompt's answer can change; that is the noise floor of
these models, not a loss: changing only the router's order of summation (1e-7 at layer 0) moves a 26B-A4B's logits over 512
tokens by a mean KL of 0.17, the new path by 0.20, and against llama.cpp the new path's KL is 0.16, the old one's 0.16.

## Inkling-2-Small

thinkingmachines' [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B, ~17B active) on
its own engine, `mantissa-ik2` (`src/ik2`; CUDA on Linux, Ampere on), from unsloth's GGUFs
([unsloth/Inkling-2-Small-GGUF](https://huggingface.co/unsloth/Inkling-2-Small-GGUF): UD-Q4_K_XL, UD-Q3_K_XL) read in
place. The routed experts sit in pinned host memory (~323 GiB for UD-Q4_K_XL, ~260 GiB for UD-Q3_K_XL) with a cache of
them in VRAM; one request at a time, text only. `mantissa.py` does not set it up yet: docs/INKLING2.md section 6 has the
tokenizer folder and the run config, then `python serve/server.py --engine mantissa --config ik2.json`.

**Defaults**: temperature 1.0, top-p 1.0 (its card and files name none); the thinking level Auto, the template's own
(0.9 - "high"). The template is thinkingmachines' (`tools/ik2/chat_template.jinja`), which takes every level by name:
none, low (0.2), medium (0.7), high (0.9), xhigh and max (0.99); Off is none.

Engine flags: `--max-context N` (262144), `--parallel N` (1: up to 8 concurrent requests in `--serve`, single GPU, non-managed KV; global KV is shared in 256-token pages across slots while each slot keeps its own sliding-window ring), `--cache-gb N` (60: the expert cache's most, less if VRAM is short),
`--gpus 1|2`, `--threads N` (8, 10 on a Core Ultra 9 285H with plug and play: the loading, and the CPU lane's threads plus one), `--eos a,b`. Environment:

| Variable | Default | What it does |
| --- | --- | --- |
| `IK2_KV` | `f16` | `fp8`: the KV cache in FP8 E4M3, half the bytes (the full layers' 32 KB a token -> 16 KB); against the reference it changed 5 of 48 top-1 tokens where FP16 changed none (docs/INKLING2.md 6.1) |
| `IK2_WARM` | the server sets it to `<config>.experts-learned.bin` | a profile of how often each expert is picked (written by `IK2_POP_OUT=FILE` over some prompts, or by `IK2_WARM_SAVE`): the cache filled with the most picked at load, and the prompts' prefetch seeded with the counts. The first requests then do not start from an empty cache |
| `IK2_WARM_SAVE` | the server sets it, on the same file as `IK2_WARM` | the counts the prompts' prefetch keeps (seeded from `IK2_WARM`'s file, so earlier runs count too) written in `IK2_WARM`'s format after requests (at most every 30 seconds) and when the engine ends: each start fills its cache with the experts this PC's prompts pick most instead of starting empty. Unlike `IK2_POP_OUT` it keeps the fast paths. `MANTISSA_LEARNED_EXPERTS=0` (or an `IK2_WARM` of your own): the server sets neither |
| `IK2_EP` | off | `1` with `--gpus 2`: expert parallel - each layer's experts dealt to both GPUs by how often they are picked, each GPU its own cache and link; attention and the KV cache on GPU 0. Off, `--gpus 2` splits the layers |
| `IK2_EP_SPLIT` | `0.55` | GPU 1's share of the picks under `IK2_EP` (GPU 0 also holds the dense weights and the cache of the KV) |
| `IK2_CPU` | off | `1`: in decode, a missing NVFP4 expert computed on the CPU (AVX-512) when that is sooner than its copy over PCIe; its blocks follow in the background, so it is in VRAM next time. One GPU only |
| `IK2_CPU_Q8` | off | `1`: with `IK2_CPU`, missing Q8_0 experts (UD-Q4_K_XL's layers 20 to 23) are computed on the CPU too, not only NVFP4 ones |
| `IK2_LAZY_CPU` | off | `1`: with `IK2_CPU`, an expert still arriving from a background (lazy) copy is computed on the CPU instead of the GPU waiting for it |
| `IK2_LAZY_MAX`, `IK2_LAZY_PER` | 0, 0 (no limit) | the background copies in flight (batches) and the copies started in one layer visit; past either, a miss is only computed on the CPU. For a narrow PCIe link (8 GB laptop config: 2 and 1) |
| `IK2_ROOM_MIB` | 2048 (256 when every expert stays in VRAM) | the VRAM left free beside the expert cache at load; `auto`: 256 when the cache follows the GPU's free memory (`IK2_VRAM_FOLLOW`), else 384 when a monitor is on the GPU (NVML's display active), 256 when none is |
| `IK2_VRAM_FOLLOW` | on under Windows where it can be (NVML, one GPU, one sequence, CUDA 12.5+'s virtual memory management; not when every expert stays in VRAM); off elsewhere | `0`: the expert cache keeps the size it took at load (`1` turns it on outside Windows, where no driver moves a buffer to host memory). On, before each request and every 32 tokens, it gives back chunks of its VRAM when the GPU has under `IK2_FOLLOW_FREE_MIB` - 100 MiB free (NVML's count, what nvidia-smi shows) or when Windows has put some of the engine's device buffers in host memory (the GPU Process Memory counter's Non Local Usage past its value after the first request), and takes them again, up to its size at load, once 384 MiB more than that is free and a minute has passed. A slot keeps its address (the range stays reserved); its expert is dropped as an eviction would. A NOTE line says each change |
| `IK2_KV_GROW` | on where `IK2_VRAM_FOLLOW` is, past an 8K context | `0`: every full layer's KV rows get their memory at load, as before. On, each full visit's K and V is a reserved range of addresses with memory under its first 8,192 rows; the next rows get theirs as the conversation reaches them (4,096 at least, 1,024 ahead of the write; at a request's start for its whole prompt), the expert cache giving back what the GPU lacks for them. A short chat at 128K then reads its prompt as fast as at 64K. Rows once backed stay backed until the engine ends. |
| `IK2_AUTO` | on | plug and play: where every expert, the dense weights and the K / V cache at the context fit in VRAM only with an FP8 K / V cache, the engine sets `IK2_KV=fp8` alone (NVIDIA L4, 24 GB, at 131K); where every expert fits, a looped model (Inkling-2-Mini) also gets `--chunk 4096` if its scratch fits beside them (a lent chunk would take resident experts' room); where they do not fit even so (Inkling-2-Mini on 8, 12 or 16 GB), it sets `IK2_DENSE=q8`, `IK2_ROOM_MIB=auto`, `IK2_GATE_TILE=64`, `--chunk 512`, `IK2_KV=fp8` where an FP16 K / V cache at the context would take over a quarter of the free VRAM, and `IK2_LEND_CHUNK=1024` where the GPU has less free than the dense weights and three layers of the biggest experts, `IK2_LEND_CHUNK=8192` where it has the dense weights and 5.8 such layers free or more (prompts read faster, answers a little slower; with less free the bigger rings leave too little to lend) (a 4 GB card: the sliding layers' rings sized for 4,096-token chunks took ~280 MiB of its cache; for 1,024, ~40 MiB more than for 512); where the CPU has the lane's kernels also the CPU lane: `IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1`, with `IK2_UP_MS=5` where the host -> GPU link measures under 40 GB/s, and off Windows `IK2_KV_GROW=1` with `IK2_VRAM_FOLLOW=1` and `IK2_FOLLOW_FREE_MIB=256` (Windows' defaults but 256 MiB kept free, not 400; the rows past 8K get their memory from the cache, so without the follower a 32K prompt died on an 8-16 GB card). On the cache path, on a hybrid CPU with cores outside its L3 (a Core Ultra), `--threads` the L3's cores less four, 8 at least: 9 CPU lane threads instead of 7 on a Core Ultra 9 285H, the same tokens, with the PC as responsive. Everywhere: `--threads` the physical cores where there are fewer than 8, `IK2_BATCH_PREFILL=1`, `IK2_Q8_UNROLL=1`. Each only where it was left unset (one set by hand wins); the start prints what it set. `0`: none of them |
| `IK2_RAM_CHECK` | on | where the experts go to pinned host memory (a card that cannot hold every expert: Inkling-2-Mini's 14.7 GiB on 8 to 16 GB), the start stops at once, saying what to do, where it could not work: a PC with less RAM in all than the experts, half a GiB and 2 GiB for the system, or less left to commit than the experts and half a GiB (Windows: RAM + page file left, past which the allocation fails minutes into the load; Linux: `MemAvailable` + `SwapFree`). Less RAM free than that right now is only a note: the system moves other programs' memory out to make room (an RTX 5070 Laptop with 31.4 GiB and 14.4 GiB free runs). `0`: no check |
| `IK2_LEND_CHUNK` | 4096 | a looped model's long prompt (Inkling-2-Mini) runs in chunks of up to this many tokens, their scratch lent by the expert cache for the prompt; the passes even (5,500 tokens: 2 of 2,750). Every expert not in VRAM streams in once a chunk, so fewer chunks copy less. The sliding layers' rings are sized for it at load: 4096 takes 37 of the decode cache's 763 slots, 8192 took 112 and the chunk no longer fit. Plug and play sets 8192 where the GPU has the dense weights and 5.8 layers of the biggest experts free (`IK2_AUTO`). The pool that lends the biggest chunk lends it, keeping two layers' slots and 80 for the prefetch; where no pool can, one layer's and 16 (the prompt then without the prefetch, which such a pool runs without anyway). `0`: off. Where the budget cannot give each pool a layer's experts even merged (a 4 GB card: Inkling-2-Mini's 128 experts of 8.1 MiB are 1,033 MiB), the pools go down to 32 slots and a prompt's layer runs its experts in groups that fit, a token's misses on the CPU lane |
| `IK2_FOLLOW_FREE_MIB` | 400 under Windows, 256 elsewhere | the GPU memory `IK2_VRAM_FOLLOW` keeps free (under Windows the desktop and other programs take VRAM, and WDDM moves buffers to host memory when it runs short; elsewhere no driver does: at 400 an NVIDIA L4 with 5.45 GiB free had 379 cache slots instead of 413) |
| `MANTISSA_VISION_LEND_MB` | set by the server | the on-demand image encoder's need (what `mantissa-vision --measure` found, with a `"vision"` entry that has `"gpu": true` and no `"resident"`). With `IK2_VRAM_FOLLOW` on, mantissa-ik2 lends it: before the encoder starts (`VLEND`) the expert cache gives back what the GPU lacks for it plus 128 MiB, and does not grow while it runs; after it ends (`VRECLAIM`) the cache takes those chunks again. INFO's `vision_lend` is the need when the free VRAM and the cache can hold it, else 0 (the server then keeps the encoder on the CPU). A picture that finds the GPU short at that moment is read on the CPU that once |
| `MANTISSA_VISION_CPU_MAX_TOKENS` | 1024 | the server: the image tokens a picture gets at most when the image encoder runs on the CPU and the `"vision"` entry sets no `"max_tokens"` (mtmd scales the picture down to it, keeping its shape). Inkling 2's projector allows 4096, and a full-size screenshot took ~80 s on a laptop's CPU. `0`: the projector's own limit |
| `IK2_VRAM_LOG` | off | `1`: the GPU's memory (used, free, this process's in host memory) on stderr at load, at each request's start, after its prompt, every 128 tokens and at its end |
| `MANTISSA_BALLAST_MIB` | 0 | tests only: `mantissa` (Qwen4) and `mantissa-gemma4` take this many MiB of VRAM before they load and hold them until they end, so a card acts as a smaller one (an 8 GB one with 2048 as a 6 GB one). `tools/tier_bench.py` sets it for each row; the setup, given it in `--env`, writes the settings of the card it leaves |
| `IK2_HOST` | pinned; `mmap` when every expert stays in VRAM | `mmap`: the experts read through the page cache instead of pinned (for a host without the RAM: unusably slow from network storage). With every expert in VRAM they are copied there straight from the mapped files and no pinned copy is kept (Inkling-2-Mini loads in 3 s from the page cache) |
| `IK2_GRAPH` | on | `0`: the resident path's launches one by one instead of a CUDA graph a token (for profiling: nsys does not see inside a graph) |
| `IK2_DRAFT_CTX` | the context | the positions the drafter's layer without a window sees (the last ones; its cache FP16, 4 KB a position): `65536` keeps 262144 resident on a 24 GB card |
| `IK2_SLOT_KEEP` | `8` | `--serve` (one request at a time): a conversation another request would throw away (an agent's side call: a summary, a sub-task, a picture's description) is kept in host RAM first - the full layers' KV before its last prompt's end, that point's conv histories and sliding windows, the drafter's context - and a later request that goes on from it gets it back in a copy instead of reading its prompt again (one RTX 4090, Inkling-2-Mini with the drafter: 54.5k tokens are 1.15 GiB; the answers the same). Conversations of 2048 tokens or more; at most this many, the least recently used given up first. `0`: off |
| `IK2_SLOT_RAM_GB` | half the free RAM | the most `IK2_SLOT_KEEP` holds, GiB. Unset: half of the RAM free (Windows: and commit) over a reserve (`IK2_PARK_RESERVE_GIB`), counting what is held |
| `IK2_PARK_RESERVE_GIB` | 4 (1 with pinned experts) | the RAM `IK2_SLOT_KEEP` leaves free. With pinned experts most of the engine's memory is locked: on a 31 GB laptop running the 8 GB config 1.5-5 GB are available, and 4 refused every conversation (~0.2 GiB for 5.6K tokens). Only with `IK2_HOST=mmap` does the engine trim its working set to make room (the model file's pages, which there are the experts); with pinned experts it hands back the mapped file's pages once after the load and never trims the rest (the CPU lane's memory, the heap and the snapshots would go to the pagefile) |
| `IK2_BLOCK_CHECK` | `0` | `n`: the first n verify windows through the block path and forward() both, their logits compared |
| `IK2_SLOTS_CHECK` | `0` | with `--parallel` > 1 on the resident path, run the first `n` batched decode steps through both `fast_slots()` and solo `forward()` on identical state and log max `|dlogit|`, per-row KL, and argmax differences to stderr |
| `IK2_DENSE` | FP16; `q8` when every expert stays in VRAM | `q8`: the dense weights kept as the GGUF's Q8_0 blocks (half an FP16 copy's bytes), a token's products straight over them, planar (`mv_q8p`); a prompt chunk decodes a matrix to FP16 for its GEMM. `f16`: the FP16 copy |
| `IK2_PROF`, `IK2_STATS` | off | each request's time by phase; where its experts came from (cached, prefetched, copied on a miss, the CPU) |
| `IK2_TRACE`, `IK2_POP_OUT`, `IK2_FORCE`, `IK2_LOGITS_OUT`, `IK2_MARGIN`, `IK2_VERIFY_CHECK`, `IK2_UP_MS` | off | measurement: every layer's picks to a file; the pick counts (for `IK2_WARM`); fixed tokens fed (`--tokens` runs: two builds compared on the same text, and how often each one's pick agrees); every generated token's logits to a file (with `IK2_FORCE`: two builds' logits over the same tokens); the drafter's checks (`--draft`); the CPU lane's estimate of an expert's copy time |

# Changelog

Every release is on GitHub (Releases) with these notes. Update: the dashboard's Settings › About and updates, or
`git pull`, then `./mantissa.sh` (Windows: `START-MANTISSA.bat`) - it recompiles only what changed and starts; the model is
not downloaded again.

This log starts again at the separation from Project Maya. The releases before it, and their notes, are in this
repository's git history and on Project Maya's releases page.

## Unreleased

**Drafting on llama.cpp, for every model that has a drafter, dense ones too, and on by default.** The setup finds the
drafter by itself: in the model's own file, beside it, in its repository, or in a list of 19 models. On an RTX 5070 Laptop
8 GB, Qwen3.5-9B writes at 105 tok/s with its own MTP layers and at 154 with a DFlash 2 drafter, instead of 57;
Qwen3.5-4B at 191 instead of 94. The tuning for your PC turns it off where the model is faster without, and the Models page
has the switch.

**Mistral 5 Nano can keep on the card an expert it brought in for one token**, instead of sending it over PCIe a second time.
`NEMO_STAY=1` turns it on. It is off: on an RTX 5070 Laptop it writes at the same speed, and no other card has been measured.

## 2.2.2 (2027-01-01)

**Mistral 5 Nano writes faster where its experts don't all fit in the GPU and the RAM.** On an RTX 5070 Laptop with 8 GB and
32 GB of RAM, `GSQ-RCO-IQ3_XXS`, 37 GB, goes from 40 to 56 tok/s with Drafting off and from 35 to 50 with it, and
`GSQ-RCO-IQ2_XXS` from about 79 to 85 with it off. The engine reads the experts from the SSD itself instead of leaving it to
Windows, and keeps in RAM the ones used lately. Measured on that PC only.

**GLM-4.7-Flash writes about 12% faster and Gemma 4 without Drafting about 6%**, on an RTX 5070 Laptop 8 GB: 69 to 77 tok/s
and 72 to 76 on code. Part of it is for an RTX 50 only. Not tried on another card.

**Models on llama.cpp draft too, wherever llama.cpp has a drafter for them.** It is on by default, and Tune for this PC turns
it off where the model writes faster without. On an RTX 5070 Laptop 8 GB Qwen3.5-9B goes from 57 to 105 tok/s with its own
MTP layers, and to 154 with a DFlash 2 drafter; a 4,096-token prompt is read 5 to 13% slower. The setup finds the drafter in
the model's file, beside it, in its repository or in a list of 19 models. A model already set up gets one by running its setup
again.
- **A drafter llama.cpp can't start with is left out**, where the model didn't start at all.

**GLM-4.7-Flash comes with its drafter.** Adding the model downloads its MTP layer too, 2 GB, and the page says so first. A
model already set up gets it from Models › Drafting › MTP.

**Tune for this PC keeps the gains it used to throw away on some cards.** The second to answer the same question finds its
experts in VRAM already, 20% faster on an RTX 3070, and that decided the final check instead of the setting being tried. Each
question is now asked in both orders and the two count as one. In a simulation of such a card, a PCIe share that is really
10% faster is kept in 77 to 99% of the tunings, where it was in 1 to 5%. It takes about half a minute more.

**More GGUF files open.** A file that writes four dimensions for every tensor, as NVIDIA's do, was refused. A model with the
`tekken` tokenizer now reads text as llama.cpp does, where its words were split as Qwen's.

**The setup in a terminal says what really happens.** After a no to a drafter or to the vision tower it goes on without it,
and no longer asks you to run it again. It names who publishes the model's file, and that `--import-model` links files and
moves none. The browser is mentioned only when this start opens it.
- **`Mantissa-Server-Windows.zip` writes UTF-8** to a log file or to the program that started it, instead of Windows' old
  code page.

**Inkling 2 Mini reads pictures.** The setup downloads its image encoder, 0.64 GB, with the model, and the Models page has
its Images switch. The encoder uses the GPU only while it reads a picture. A model already set up gets it from the Models
page or by running the setup again.

**Qwen3.8-Flash-Next reads pictures too**, with its own image encoder, 0.9 GB. Run its setup again to add it to a model
already set up. Its answers about a picture haven't been tried on a GPU yet.

**Long chats go on after a restart without being read again**, with Qwen4 35B A3B and Mistral 5 Nano. What the model has read
of a chat of 4,096 tokens or more is saved on the SSD, and comes back when you open it again after a restart, an unload or
another model.
- **Disk space for chats, in Settings › Chat defaults, sets how much they may take:** 8 GB, up to 64, 0 for none. When it is
  full, the chat unused for longest makes room, and is only read again.
- **Incognito chats are never saved**, and deleting a chat deletes its file.

The idea is from [nimblechonk](https://github.com/hamb1y/nimblechonk), which keeps Mistral 5 Nano's conversations on the SSD.

**Qwen4 35B A3B no longer slips Chinese characters into answers in other languages.** The switch that blocks Chinese,
Japanese and Korean characters is now on by default. A chat with those characters, a picture, one of those languages by name
or a translation keeps them. Over 12 questions in Italian no answer had a Chinese character, against 6 without the block, at
the same speed. English words can still slip in. Settings › Chat defaults turns it off; an "off" from an earlier version
isn't kept, because it was the default.
- **UD-Q2_K_XL is unsloth's Dynamic v3.5 file.** It is closer to the larger UD-Q4_K_XL than the recommended GSQ-RCO IQ3_XXS,
  and about 10% slower on code. The Models page says that its experts are in 3 and 4 bits. A copy of the file before it isn't
  downloaded again.
- **The README has the speed of six Qwen4 files**, measured in one session with this version on the 8 GB laptop, and of four
  of Mistral 5 Nano.

**Mistral 5 Nano goes on with a long chat instead of reading it again.** After a web search or a long answer the engine picks
up from a point close to the end. On an RTX 5070 Laptop 8 GB, a chat stopped by the loop guard goes on after 0.9 s where it
took 11.0, reading 815 tokens again instead of 23,038.

**Mistral 5 Nano is set up with AgentionAI's `Gyro-S` and a 64K context**, instead of `UD-IQ2_XXS` and 32K. On 12 texts its
perplexity is the lowest of the three files that fit 32 GB of RAM, 8.43 against 9.07 and 9.25, at the same speed, and it is
23.2 GB instead of 26.8. A model already set up keeps its file and its context.
- **A 256K context starts on 8 GB with Drafting on**: the drafter is left out there by itself, where the engine closed with
  an error. A 258,564-token text is read in 237 s and answered at 47.5 tok/s, 7 questions right out of 7, in one run.
- **ISTA-DASLab's `GSQ-RCO-IQ2_XXS` reads a long prompt almost twice as fast**: the first word after 6,000 tokens comes in
  3.1 s instead of 5.8.

**A folder of GGUFs can be added as it is.** Models › Add a model, the setup and `--add-model` take a folder, list every
model in it, and say why one can't run.

**The setup says what stopped it, and what to do.** An NVIDIA driver too old or missing, half a model already on the PC, no
connection, or a file that can't be read each have their own message. A file you choose is the only one set up, and only
what is missing is downloaded. Browse picks a file or a folder.

**Each model shows the thinking levels it really has.** Gemma 4 is on or off, Mistral 5 Nano has Low, High and Max, and
Inkling 2 gets Minimal. A model that doesn't think shows none, and Recommended is the model's own sampling.

**The reasoning is drawn as a trace, a bar for each step.** While the model thinks you can scroll back to its first line and
the text stays where you are; a click on a bar goes to that step.

**Tune for this PC no longer covers the app.** It runs in a card on the Models page, in the app's own colors. The status
says Tuning with the time left on every page, and a question sent meanwhile waits and is answered when it ends. It ended in
"The answer failed" before.

**After a restart you asked for, the page goes back where it was.** Saving engine settings, a model switch or Undo this
tuning left you on the empty home, with "Server not reachable" in red meanwhile; now it says Restarting. Opening the app
and F5 still start on the home.

**Clear chats and settings deletes what the PC kept for those chats too:** the copies of their files and the last day's
answers. Deleting one chat takes its answers as well. Data and privacy says what stays on the PC and for how long; it said
"The server keeps none".

**Engine settings asks before it drops changes** when Esc, × or a click outside closes it. The window keeps one height, so
its tabs no longer move under the pointer, and the GPU choice shows only with more than one GPU.

**Deleting a chat asks first**, and Undo opens it again if it was the one on screen.

**A question sent while another chat answers waits for its turn.** It shows in its chat with Take back, and is answered
when the other one ends. A question left without an answer has an Answer button.

**Select a part of an answer and reply to it there.** A small box opens beside the text; what you write goes as a question
with that text quoted above it, and the message box keeps what it holds. Quoting code keeps it as code.

**In the chat:**
- A chat is dragged onto a folder in the sidebar, or out of it.
- With a wide Preview the message box puts its text on a row of its own, where it was squeezed to a few words.
- An incognito chat says so in a line over the message box, where a note covered the first message.
- Pasting a picture into a model that doesn't read images says why nothing was added.
- A chat made with Fork has its own mark in the sidebar.

**On a phone** the chat has its ⋯ menu, with the title and the Preview, and the buttons under a message are larger.

**On the Models page:**
- The tuning that starts by itself is one line above the models; Cancel tuning says it won't start again by itself.
- The model running here shows when it was tuned and what that gained.
- A model with missing files has the button that repairs it, or this system's command.
- A tuning with nothing to try says so, where it said the defaults were already the fastest.

**In Settings:** Engines is part of About and updates, and what happens while you chat moved from Appearance to Chat
defaults. Search offers only the settings this PC and model have. The model has the same name on every page.

**Mantissa for Windows also comes without its window.** `Mantissa-Server-Windows.zip` has the same compiled engines and
server for a terminal, Open WebUI or a launcher of your own: extract it and run `START-MANTISSA.bat` with the options of
`mantissa.py`. It opens no browser and never waits for a key.
[How to use it](docs/WINDOWS.md#from-a-terminal-without-the-window).

**A benchmark in the app.** Benchmark, on the running model on the Models page, measures the tokens your PC writes and reads
in a second. It takes about two minutes: code, JSON, a chat and a story three times each, then a long document. Every mark
on the page is a token, white when the model wrote it and coral when the drafter guessed it. It runs with your own settings
and sampling, so it can be lower than the tables in the docs, which use temperature 0. A question in a chat goes first. The
result can be saved as an image or copied as text, and nothing is sent anywhere.

**Notifications in Mantissa for Windows carry its name and icon**, where they said 127.0.0.1. A click opens the chat.

**Qwen4 reads a video with the time of each frame**, and the context meter counts pictures and videos exactly.

**In a container Mantissa counts only the CPUs it may use**, in every engine. The Windows installer asks for 16 GB of RAM or
more, with 32 recommended.

**Each engine picks its CPU threads from the CPU.** Until now some numbers were those of one laptop, a Core Ultra 9 285H.
Mistral 5 Nano took 8 threads on every PC: it now takes the fast cores and a quarter of the efficiency ones, or every core
of a CPU without them. Gemma 4 and the MoE engine no longer leave half of a CPU without Hyper-Threading unused, 5 threads
instead of 3 on a Core i5-9400F. Qwen4 counts the fast cores of every hybrid CPU. The laptop keeps the counts it had; the
others are worked out from its measures, not measured.

**Tune for this PC reaches more models and PCs.**
- **Qwen4 is offered it on an RTX 20 or 40**, where its engine doesn't share the missing experts with the PCIe link by
  itself.
- **Mistral 5 Nano can be tuned**: its CPU threads, also on the Models page.

**Tune for this PC finds the right number of CPU threads more often.**
- **The fast cores alone are tried** on a Core i9 or a Core Ultra 9 285K, and one of the two L3 caches on a Ryzen 9 with 12 or
  16 cores: 5 threads on a Ryzen 9 7900, where it tried 11, 7 and 6. Not measured on those CPUs yet.
- **The best number is started and measured again** before it is kept. Two starts of the engine can differ by 10%, and in a
  simulation of such starts with every number equally fast, one won by chance in 6% of the tunings instead of 21%.
- **A number of threads that does not start is left out.** It ended the tuning, and what was already confirmed was lost.
- **After an update the Models page says when a tuning is from another version**, because a value it kept stays fixed.

The first two ideas are from [Wizza Engine](https://github.com/siriwiz/wizza-engine) (MIT).

**A file too big for the PC says so before the download** in Add a model and in the setup too, as the Models page does:
slower, much slower from a hard disk or a SATA SSD, or that it may not start, with the RAM or VRAM it needs.

**An RTX 30 writes faster**, measured on a rented RTX 3070 with 8 GB.
- **Mistral 5 Nano about twice as fast**, 40-45 tok/s to 79-86, with the path that was only on with an RTX 50. llama.cpp
  writes 51 on the same file there.
- **Qwen4 35B A3B shares the missing experts with the PCIe link**, as on an RTX 50: 109 to 115 tok/s with a server's
  processor, 90 to 119 with five of its threads, as on a CPU of six cores. With DFlash 2 the CPU still computes them alone.

On an RTX 20 or 40 both stay off until they are measured there: `NEMO_STEP=1` and `MANTISSA_LINK=1` try them, and
`.github/gpu-older-cards.sh` measures them on a rented card.

**Gemma 4 and GLM-4.7-Flash read a prompt sooner.** On an RTX 5070 Laptop 8 GB, GLM-4.7-Flash's first word after 1,600
tokens comes in 0.68 s instead of 0.82, and Gemma 4's after 400 in 0.29 s instead of 0.34. GLM's first long prompt no longer
takes longer than the next ones.

**GLM-4.7-Flash, DeepSeek V3 and other files with an MTP block of their own draft with it again.** GLM writes 13 to 20%
faster with it on an RTX 5070 Laptop 8 GB: 2.2.0 turned it off for a loss that was an error of its attention, fixed
since. The Models page has Drafting for them.

**A work note for long jobs with files.** The model keeps the goal, what not to do, what is done, what was tried and didn't
work, and the next step. When the chat is compacted the note goes under the summary, word for word. It opens beside the
chat, where you can correct it, and a line counts as done only after a command that ended well. Settings › Global
instructions › Work note turns it off.
- **It is written while the model works**: the model adds a line when a part works and when what it tries has failed twice.
  After each answer of a job the note is brought up to date, also with the rules you gave in your message, and a new message
  stops that at once. In 6 small jobs with Qwen4 and Mistral 5 Nano it held 35 of the 36 facts looked for before any summary;
  a line took 0.8 to 3.0 s, once 10.8, on an RTX 5070 Laptop 8 GB.

**`tool_choice` with a named tool opens the call in Mistral 5 Nano's own form**, where it was opened in Qwen's. An incognito
chat's summary stays out of the transcripts, like the chat.

## 2.2.1 (2026-12-29)

**Tell me when an answer is ready works in Mantissa for Windows again after a Block.** The window allows its own page's
notifications at every start, where a Block pressed once could not be undone. If Windows' settings hide them, turning the
switch on says so.

**The Models page marks the Qwen4 35B A3B quant recommended for this PC**, the same one the setup recommends: on a GPU
under 10 GB, ISTA-DASLab's GSQ-RCO IQ3_XXS. Gyro-M-fast stays in the list for speed on code. It writes 14% faster on
average on an RTX 5070 Laptop 8 GB, but on prose it is further from the full model, in Italian most of all.

**The Models page lists every quant Mantissa's own engines read, by level.** A model opens on Q1, Q2, Q3 and so on, each
with its files' sizes and whether they are too large for this PC. A level shows one file first and the others with Show
all, each with who made it and whether Mantissa has run it yet. The models to download have a list of their own.
- **New files:** 109 in all, from unsloth, ISTA-DASLab and AgentionAI, for Qwen4 35B A3B, Qwen3.8-Flash-Next, Inkling 2
  Mini, Gemma 4 26B A4B and Mistral 5 Nano. "Not tested" ones had only their header read.
- **Qwen3.8-Flash-Next is on the page** without adding it by its address first: 58 to 188 GB.

**Mistral 5 Nano in ISTA-DASLab's GSQ-RCO IQ2_XXS is on the Models page**, 28.1 GB: the file that writes code at 83 tok/s
on an RTX 5070 Laptop 8 GB, thinking included. It downloads with unsloth's MTP head and image encoder, as the other files
do. The setup takes it with `--model mistral-5-nano-gsq-rco-iq2_xxs`.

**Tune for this PC is offered where it may help.** After a few answers of Gemma 4 or another mixture-of-experts model, a card
in the corner offers the tuning and says about how long it takes on this PC. Tune now opens the Models page's tuning, and
nothing starts before you confirm it there.
- **GLM-4.7-Flash and the other mixture-of-experts models can be tuned**, as Gemma 4, whose engine they run on.
- **Mistral 5 Nano no longer shows Tune for this PC**, which ended in an error: its engine has no settings to measure.

**Qwen4 35B A3B in UD-IQ4_XS writes about 6% faster** on an RTX 5070 Laptop 8 GB: some of its weights are read as the file
has them, UD-IQ3_S's too, instead of from a copy twice the size, and the VRAM saved holds more experts.

**In the chat:**
- A text pasted or attached no longer makes the model write its answer twice when a word in it looks like a request.
- A command written on a code block's first line shows as code, where the block came out empty.
- Code inside steps takes the whole width, and a card's sentence with a colon stays a sentence.
- The messages and the message box keep the same edges when the chat scrolls.

**Qwen4 35B A3B can run a tool call that a .NET type name hid**, by [David030520](https://github.com/David030520) (#266).
In apps that use the Anthropic API, a backtick as in ``List`1`` just before a call could make the call come back as text,
and the turn ended there. It is off by default: `"qwen_tool_call_recovery": true` in the run config turns it on
([docs/SETTINGS.md](docs/SETTINGS.md#qwen-tool-calls-after-literal-backticks)).

## 2.2.0 (2026-12-24)

The speeds here are from one laptop, an RTX 5070 Laptop 8 GB with 32 GB of RAM, on 23 and 24 December 2026.

**Against llama.cpp's own expert cache**, b13654 tuned by its `moe-cache-tune.py`: Gemma 4, GLM-4.7-Flash, Inkling 2 Mini
and Mistral 5 Nano write faster on every prompt measured, and Qwen4 35B A3B on all but Italian prose with DFlash 2, where
the MTP drafter is ahead. All five read long prompts faster; llama.cpp reads some short ones faster with GLM. The tables
are on each model's page.

**Gemma 4, GLM-4.7-Flash and the other models of the MoE engine: long prompts 2.6 times as fast.** An 8,000-token prompt
reads at 2,680 tok/s with Gemma 4 instead of 1,040: the attention reads the conversation once for all its heads, and the
experts go to the GPU 16 at a time while the next layer's are copied. GLM-4.7-Flash keeps its speed after a long prompt,
46 tok/s where it fell to 9. The drafter guesses up to 4 tokens a round and stops at an unlikely one, and the guesses
taken from the conversation are as many as pay for themselves.

**The MoE engine's models write faster when their experts don't all fit the GPU, and start sooner.** On 27 December,
GLM-4.7-Flash writes 75 tok/s instead of 53 on code and 75 instead of 55 on prose, Gemma 4 with its MTP 107 instead of 86
and 93 instead of 84. A message of 400 tokens gets its first word in 0.34 s instead of 0.89 with GLM-4.7-Flash, and in
0.32 instead of 0.84 with Gemma 4; GLM-4.7-Flash reads an 8,000-token prompt in 4.3 s instead of 6.4. The CPU has faster
kernels for the experts, uses 10 threads instead of 8 on a Core Ultra 9 285H, rests while it waits and helps read messages
of up to 2,048 tokens; the GPU reads the list of possible words in two passes, as Qwen4's; and the VRAM left after
loading, with the part of the conversation's memory not reached yet, holds more experts.
`MANTISSA_G4_HEAD2=0` and `MANTISSA_CPU_REST=0` turn off the two passes and the rest.

**Mantissa for Windows runs Gemma 4 26B-A4B, GLM-4.7-Flash and the MoE engine's other models.** The setup left their
engine out until now: Gemma 4 is on the Models page, and Add a model takes the others.

**GLM-4.7-Flash and other files with an MTP block of their own no longer draft with it by default.** `--mtp-nextn 1` turns
it on.

**Mistral 5 Nano reads a long prompt faster on an RTX 50.** On an RTX 5070 Laptop, the first word after 6,000 tokens
comes in 2.75 s with `Gyro-S` instead of 6.3 with 2.1's engine, and in 2.9 s with `UD-IQ2_XXS`. The experts, the
attention and the routers of a prompt now run on the card's tensor cores. `NEMO_TILES=0`, `NEMO_ATTN_TILES=0` and
`NEMO_ROUTER_TILES=0` turn that off.

**A chat with Mistral 5 Nano and the MTP no longer starts again from the beginning**, mostly on cards other than the
RTX 50. When an answer ended on one of the drafter's guesses, or reached its token limit there, the next message read the
whole conversation again. It now goes on from the end of the previous prompt, or of the answer.

**Mistral 5 Nano leaves more RAM free in the app.** Its image encoder, 4.3 GB, runs only while it reads a picture, whose
answer then starts a few seconds later; `"resident": true` under `vision` in the model's config keeps it loaded. Experts
given back to other programs return once 3.5 GB are free, and a long prompt leaves less of the file in RAM.

**Pictures are read faster on the CPU.** The image encoder takes three in four of the cores, 4 to 16, instead of always
4: on a Core Ultra 9 285H Mistral 5 Nano's reads a photo in 26.6 s instead of 56.0, a small picture in 5.1 instead of
11.4, with the same result. `"threads"` under `vision` in the model's config sets another number.

**A photo is read while you write about it.** With an image encoder on the CPU, as Mistral 5 Nano's, the chat reads a
picture as soon as you attach it. Sent once it is read, a photo gets its first word in 1.6 s instead of 36. Take it out
of the message and the reading stops and its RAM is free again; edit a message and its picture isn't read twice. Stop
ends the reading of a picture at once.

**Add a model counts only what it downloads.** A file already on this PC is no longer in the total, and the Models page
shows its quant instead of its path.

**Inkling 2 Mini writes about 10% faster**, with the same tokens: the CPU computes the NVFP4 experts with 16-bit
integers.

**Mistral 5 Nano reads an 8,000-token prompt in 7.5 s instead of 27**, and a short one in about 0.6 s instead of 1. A
prompt is read in passes of up to 8,192 tokens (`NEMO_BATCH`), each expert crosses to the GPU once a pass, and the pass's
buffers are lent by the expert cache. On unsloth's `UD-IQ2_XXS` it writes 35 tok/s against 28 of llama.cpp tuned, and the
setup now gives the CPU part 8 threads instead of 12.

**Mistral 5 Nano writes twice as fast on an RTX 50, and its answers start sooner.** On 27 December, with MTP: 76 tok/s
instead of 32 with `Gyro-S`, 75 instead of 37 with unsloth's `UD-IQ2_XXS`. That is the engine alone: in the app, with
pictures on, `Gyro-S` writes 71 tok/s with 21 GB of RAM free at the start and 65 with 17. The first word of a short question
comes in 0.2 s instead of 0.5, after a 6,000-token prompt in 2.75 s instead of 6.3, after 60,000 in 45 s instead of 61. A
token's work goes to the GPU as one list, the experts the card can't hold wait in RAM where the GPU reads part of them
by itself, and a laptop's CPU leaves the GPU more of the power they share. Mistral now keeps those experts in RAM of its
own, leaves a sixth of the PC's free, 3 GB at least, and gives some back when other programs need it. It is ready 2 s
later than before, and the first answer comes while the RAM fills. The other cards write as before: this was only run on
an RTX 5070 Laptop.

**Qwen4 35B A3B reads a prompt of about 1,000 tokens 27% faster.** The CPU computes the experts with the fewest tokens
while the GPU computes the others, as it already did while writing. `MANTISSA_PREFILL_CPU=0` turns it off.

**Qwen4 35B A3B writes about 7% faster with DFlash 2 and 5% with the MTP**, with the same tokens: an answer starts with the
experts its prompt used already in the GPU's cache, and the cache follows the text more closely while it is written. Code
gained most, 106 to 120 tok/s; Italian prose gained nothing.

**Qwen4 35B A3B writes 10-16% faster on laptops with an RTX 50.** On an RTX 5070 Laptop Gyro-M-fast goes from 73.5 to 85.4
tok/s on prose and from 128 to 144.5 on code, IQ3_XXS from 75.1 to 82.5 and from 114.9 to 133.2; the scores Gyro-M-fast
gives a 3,500-word text are the same bits as before. The processor rests while it waits for the GPU instead of spinning,
which leaves the GPU the power it lacked; the list of possible words is read in two passes, the second only for the likely
ones; Gyro-M-fast's experts have faster kernels; and on code part of the experts outside the VRAM cross to the GPU when
that ends sooner.

**Qwen4 35B A3B writes another 21-29% faster with a 128K context**, with the same scores. On the same laptop Gyro-M-fast
with the MTP goes from 83.7 to 101.6 tok/s on prose, from 136.3 to 167.5 on code and from 111.9 to 144.4 after a
6,000-token prompt; prompts read as fast as before. The conversation's memory takes VRAM as the text grows instead of
about 1 GB from the first word, and experts use the rest; the experts, the drafter and the last step of each window have
faster kernels, and more of the GPU's work overlaps.

**Qwen4 35B A3B's MTP drafter guesses up to 7 tokens a round instead of 2**, as many as pay on the text. Eight prompts
write 92.8 tok/s on average with it, 89.9 with DFlash 2: it is ahead on prose, stories and chat, DFlash 2 on maths and long
JSON. Saving a model's settings brings an older config to it.

**Qwen4 35B A3B drafts with the MTP by default.** The two drafters are level on average, and the MTP is ahead where Qwen
writes slowest: Italian prose at 72 tok/s instead of 62. DFlash 2 stays on the Models page, and the setup's Speed test
picks it when it is at least 5% faster on the PC. A model already set up keeps the drafter it has.

**Qwen4 35B A3B reads a message of about 60 tokens 9% faster**: part of its experts can cross to the GPU while it is
read, when that is faster on the PC.

**Drafting Auto chooses by how predictable the text is.** It was 10% faster than the old rule over nine prompts. With both
drafters loaded a round still costs more than with one, so on text of one kind the right drafter alone is faster.

**With Drafting on MTP or Off, Qwen4 35B A3B's expert cache filled a step late.** An expert that had just reached the GPU
waited one more token before it was used.

**Every engine asks Windows for full speed behind other windows**, as Qwen's already did: Windows runs a program whose
windows are all in the background on the slow cores.

**A new look.** Flat dark grey panels on a near-black ground, neutral greys, tighter corners and lighter text; the light
theme follows, and so do the setup window and the app's start. The closed sidebar is a narrow rail of icons, and only the
last answer shows its buttons until the mouse is on another. Settings has three groups instead of five: "Connect your
tools" is now "Use in other apps", and "Tools" is "Model tools".

**Diagrams in the chat.** A `mermaid` block is drawn in the app's colours, with buttons for its code, a larger view and a
PNG. The small mistakes models make in one are mended first; one that still can't be drawn stays code, with a button that
asks the model for it again.

**The model can ask before it starts.** When something only you can decide changes the work, it may end its answer with
up to three questions, each with options to click. Settings › Global instructions › Questions turns it off.

**Regenerate keeps the earlier answer.** The arrows under an answer go through its versions, each with the messages after
it and the files it changed in the chat's folder.

**Drafts, and an index of the questions.** Each chat keeps what you typed and did not send, except incognito ones. At the
chat's left edge an index goes to any of your questions, a mark shows where the day changes, and Ctrl K finds settings,
pages and actions too.

**Long pasted text becomes a file**, from 4,000 characters; Ctrl Shift V pastes it as text. Settings › Appearance turns it
off, and has the chats' Text size and Chat width too.

**The PC stays awake while the model answers**, on Windows: the screen still turns off. Two more settings are off until
you turn them on: Free the memory when idle unloads the model after 5 minutes to an hour without requests, and Tell me
when an answer is ready sends a notification while you are in another window.

**AgentionAI's Gyro quants.** Qwen4 35B A3B in Gyro-M-fast and Gyro-L-fast, Inkling 2 Mini and Mistral 5 Nano in Gyro-S and
Gyro-M run as they are downloaded, from the Models page. Qwen's Gyro-M-fast leaves about 10 GB of RAM free on a PC with
32, against 6-7 with GSQ-RCO's IQ3_XXS, and is better on code by perplexity (6.58 against 7.02); neither of Qwen's is the
recommended one yet.

**Tune for this PC, four fixes.**
- **Each quant has its own tuning.** Gemma 4's and Qwen4's quants share a model name, so a setup of UD-Q6_K could get what
  was measured on UD-Q2_K_XL, where turning the CPU lane off helps. Switching Qwen4's quant takes the old values out too.
  A tuning from an earlier version is no longer applied by a new setup: tune once more.
- **On an RTX 50 with DFlash 2 or Auto, the defaults are measured as they run.** The engine sets its own PCIe share while it
  writes; the tuning held it at the share it started from and could keep a fixed one for a gain that was not there.
- **A setting changed while it runs is kept**, the thinking budget or a new API key for example.
- **It takes about as long on every PC**, 5 to 12 minutes from the Models page, which now says how long before it starts.
  At 12 tok/s or less the setup's tuning ended after 8 minutes with nothing kept.

**llama.cpp is Mantissa's second engine.** Models Mantissa has no engine for, dense ones too, can be added from the
Models page and run on llama.cpp's official release, downloaded once when the first one needs it. Chats, the API and
the tools work as with any model, the loop guard included, and pictures when the model reads them. Models with an engine
of Mantissa's start on it.

**Choose the engine.** A model with an engine of Mantissa's can run on llama.cpp instead, from the Models page or the
chat's model menu, and back: each engine keeps its settings. Mantissa's stays the default, and the Gyro quants run only
on it.

**llama.cpp's settings are on the Models page**: the VRAM kept free, the KV cache, the expert cache, the CPU threads, the
prompt batch, drafting with the MTP of Qwen4 and Gemma 4, and any other option of `llama-server`. A new setup keeps them.

**A new install gets the latest stable llama.cpp**, and v1.2.0 when that one can't be had or doesn't start.

**Settings › Engines.** Mantissa Engine and llama.cpp, each with its version. Mantissa looks for a newer stable one by
itself, says so, and installs it with a click; if the model does not start with it, the version before comes back.

**llama.cpp is tuned for your PC by itself.** The first time one of its models is loaded, or left idle, Mantissa measures
how much VRAM to use, the CPU threads and the prompt batch, and keeps only what is surely faster. A question stops it.

**The Models page says which engine runs each model.**

**Suspicious text is found before the model follows it.** A web page, a file, an MCP answer or a text you paste can hold
orders for the model, such as "ignore the previous instructions" or a line hidden from readers. Mantissa now looks for
them, shows the words and where they come from, and tells the model not to follow them. From then on the internet and MCP
tools wait for your click, in Run too, until you press It's safe. The words you type are never checked. It catches the
known tricks, not an order written as an ordinary sentence. Settings › Model tools turns it off.

**An MCP tool's card can be answered with Files off, and from a phone.** With Files off in Settings the click on its card
did nothing, and a phone without the PC's files was refused.

**Long chats stay quick.** Every key typed and every new answer drew all the messages of the chat again. Now only what
changed is drawn, and the answers away from the screen cost nothing: in a 250-question chat, on a processor slowed four
times as when the model runs on it, a letter shows in about 50 ms instead of 240, and an answer starts showing
in about 1.4 s instead of 3.

**Mistral 5 Nano no longer answers about nothing on some pictures.** A number of its image encoder could pass the largest
one 16 bits hold, and one unreadable row spoiled the whole picture. It now stays within them, with the file you already
have; the other pictures are read as before. A picture that still can't be read is refused with a message.

**A model's size counts its MTP drafter.** The Models page left it out for Mistral 5 Nano and Gemma 4: Mistral 5 Nano
showed 30 GB after a 34 GB download.

**The Models page shows every size with one decimal.** Inkling 2 Mini's Gyro-S and Gyro-M, 7.7 and 8.4 GB, both read
8 GB.

**Choose a model's quant, its drafter and its images together.** An open model on the Models page lists its quants, with
Drafting and Images beside them: only what that model has, each with the GB it adds. Under them is the sum, with one
button that loads the three at once. The model menu over the chat has the same choices, and its Context size opens on the
slider instead of the settings. A quant's own size stands alone:
Mistral 5 Nano's Gyro-S, 23.2 GB, read 30.1 with its drafter and its image encoder counted in, above a UD-IQ2_XXS of 26.8
without them.

**A quant is listed once**, even when two configs run the same files: the second one is named under it.

**A download takes only what you pick.** Mistral 5 Nano's and Gemma 4's drafter and image encoder can be left out, and
added later from the same place. One that another quant of the model already has is not downloaded again.

**On a PC with 16 GB of RAM the setup recommends Inkling 2 Mini's Gyro-S**, 7.7 GB. It recommended UD-Q4_K_XL, 17.6 GB,
which doesn't start there unless the GPU has 24 GB.

**Another quant of Gemma 4 or Inkling 2 Mini is set up beside the first**, with a config of its own. It took the first
one's place.

**60 experimental switches are gone from the engines, with the code behind them**: 18 for Qwen, 18 for Inkling, 18 for
Mistral and 6 for Gemma 4 and the models that share its engine. They were tries that stayed off because they were no
faster, or changed the answers. None was in the app or in a config the setup writes, and the answers are the same. A
config that still sets one of them starts as before: the name is ignored.

**81 more settings of the engines are now fixed at the value they already had**: 33 of Qwen, 21 of Inkling, 21 of Mistral
and 6 of Gemma 4 and the models that share its engine. They were internal sizes, waits and thresholds, measured once and
not worth changing. `--pcie-mode` goes too: a config that has it still starts, and the engine says it is ignored. Reading
a missing expert with the card's copy engine went with it. `NEMO_CKPT=0` now turns off every checkpoint of a Mistral chat.

**120 ways back to older code paths are gone too**: 72 of Qwen, 21 of Inkling, 19 of Gemma 4 and the models that share its
engine, 8 of Mistral. Each brought back what a faster path had replaced, to compare the two. The paths the engines took
are the ones that stay, and what still runs on other cards or short prompts stays with them. `NEMO_MMQ_MIN` and
`NEMO_ADMIT_ASYNC` stay for tests: with them two runs of Mistral write the same tokens.

**70 command-line options of the engines are gone too**: 62 of Qwen, 7 of Gemma 4 and the models that share its engine, 1
of Mistral. Most turned off a faster path or timed one stage of it. A config that still has one starts as before: the
engine says that the option no longer exists and ignores it. With them went the expert caches on a second, third and
fourth graphics card (`--expert-cache-device1` to `3`) and `--split-device`: a model split over more cards uses the next
visible ones. The options that check an engine's answers stay.

## 2.1.0 (2026-12-21)

**Mantissa opens on the chat.** With the model not loaded yet, or after a model switch, it opened on the Models page
or wherever the window was last; the first message loads the model, as Load does.

**Mistral 5 Nano, a first version.** Its own engine, `mantissa-nemochonk`, answers right but not fast yet, and comes
with the Windows setup; the model and its config are added by hand, as
[mistral-5-nano.md](docs/models/mistral-5-nano.md) says.

**Mistral 5 Nano on the Models page.** Download sets it up as Gemma 4 is: unsloth's `UD-IQ2_XXS`, the one that fits
32 GB of RAM, with its MTP head and its image encoder, the tokenizer and the config; unsloth's larger files, `UD-Q2_K_XL`
up to `UD-Q8_K_XL`, are listed under it for PCs with more RAM. Its Engine settings offer Images and Drafting, and no
longer the Qwen engine's settings it doesn't take.

**Mistral 5 Nano with MTP keeps the system prompt for every new chat.** With the MTP head on, no checkpoint was kept:
every new chat read its system prompt again, and an edited message went back to the start. A new chat after another
with a 1,200-token system prompt now starts its answer in 1.3 s instead of 5.6.

**Mistral 5 Nano from unsloth's GGUFs too.** `mantissa-nemochonk` stopped at load on every one of them: they keep a
few small matrices in F32 or BF16, which now run as Q8_0. Their `UD-IQ2_XXS` is the one to use with 32 GB of RAM:
perplexity 9.35 on wikitext against 14.04 for AtomicChat's `IQ2_XXS`, the same as llama.cpp's, and 20-22 tok/s against
15-17 in llama.cpp: a token's experts are now asked of the SSD by 4 threads instead of one, 4-10% faster. Their MTP file loads with `--mtp` as it is; MTP now guesses at most 2 tokens a step, and only
while the head is 85% sure (`NEMO_MTP_P`) and among the vocabulary's 32,768 first rows (`NEMO_MTP_VOCAB`), and the
head runs its experts only for the row whose output is read: on code about 9% faster than without, on prose up to 5%
faster. With `--mtp` a prompt is read as fast as without, and a prompt's embedding rows are dequantized at once: 3%
faster at 4K.

**Mistral 5 Nano answers faster after a long prompt.** The GPU's expert cache counted every pick of the prompt, so after
4K tokens it kept the prompt's experts and the answer's ran on the CPU; the counts now fade after a prompt and as the
answer goes, and 16 experts a token can take a slot instead of 8. A generated token's attention over the 2,048
positions the indexer keeps is spread over the whole GPU, 3 ms a token before. After a 4K prompt 25.3 tok/s became
29.4-29.8, after 16K 24.1 became 29.8-30.0. Prompts read at 320-370 tok/s from 4K to 32K, against 110-330 in llama.cpp. With tools, the
prompt puts them and the thinking level before the first message, as Mistral's own tokenizer does. It reads pictures
with unsloth's image encoder, a Pixtral `mmproj`: [mistral-5-nano.md](docs/models/mistral-5-nano.md#pictures).

**Coding agents on Mantissa: Claude Code, OpenCode, Codex CLI and Qwen Code tried, and a page for each.** All four ran
whole agent turns against the server, two tool calls at once included, and `serve/test_harnesses.py` replays their
requests on every push. What they showed: a tool parameter that takes a string or null (Pydantic's optional field, as
MCP servers write it) got `"42"` or `"true"` decoded into a number or a boolean, which the agent's schema check refused;
now it stays text, as do `["string", "null"]` and enums of strings, while Python's `True` and single-quoted objects are
read where the schema asks for them. A prompt over the context on `/v1/messages` is refused in Anthropic's shape and
words ("prompt is too long: N tokens > M maximum"), which Claude Code answers by compacting the conversation;
`/v1/messages/count_tokens` counts with the model's tokenizer (Claude Code's `/context`); and `parallel_tool_calls:
false` on Chat Completions, or Anthropic's `disable_parallel_tool_use`, ends the answer at the first call, as on
Responses. [HARNESSES.md](docs/HARNESSES.md).

**pip install works in the sandbox for commands.** With Python 3.12.4 or newer every pip install failed with "Permission denied": Python makes its temporary folders private to the user, and the sandbox couldn't write in them. After three commands in a row the sandbox refuses, the model stops trying and tells you what failed.

**A scanned PDF attaches before the model has loaded.** With a model that reads images but was not loaded yet, its pages
were refused as if the model read none; they now attach as pictures, as they do once it has loaded.

**A model without images does not get a scanned PDF.** The PDF is not attached, and the message says to turn images on or
to choose a model that reads them.

**The model works on copies of your files.** Each chat has a folder of its own: the model copies a file
or a folder of this PC into it, then reads, searches and changes the copies, never the originals. Under the answer each
changed copy shows its differences and **Write it over the original**, which is the only way a change reaches your file.
To see what a folder holds, the model lists it by name, sizes and dates, without copying anything; it copies only the
files it needs to read or change.
Keys, passwords, browser profiles, network paths and Mantissa's own folder are never copied. A chat on another device
copies only with Settings › Use on other devices › Files on this PC on, and a PIN, a password or the API key set. The folder
goes with its chat.

**The model runs commands, after your click.** On Windows, when it needs to run a script or a program, the chat
shows the command and asks: Deny, Allow, or Allow for this chat. It runs in a sandbox that sees only the chat's folder
of copies, without the internet unless the command needs it, and that one is asked every time: pip install, npm install, a
download or a git clone always count as needing it. The files it makes
show under the answer like the others. A command has no short time limit: while it runs its card shows Stop. It may use
the RAM free when it starts, less 2 GB kept for Windows and the model.

**Each chat has its permissions: Chat, Ask or Run.** The word left of Thinking, or **+** › Permissions, sets them for
the chat. Chat reads your files and makes a plan, never edits or runs anything; Ask, the default, works freely on the
copies and offline commands, and asks before a command uses the internet or an MCP tool acts outside the copies; Run
never asks. In every mode a copy reaches your file only when you put it back. On one row the word gives its place to
the text once the text reaches it.

**The model keeps a plan.** On a longer task it writes its steps with `update_plan`, shown at the top of its answer and
ticked off as it goes; a plan made in Chat starts with **Start with Ask** or **Start with Run**. Mantissa also puts a
turn right once when the model writes a tool call as text, says it changed a file without doing it, announces a step
and stops, or says nothing after its tools; a line in the answer says so. When it makes the same call three times with
the same result, it is told, and the chat offers to stop it. At the tool rounds' limit, **Continue** takes it on.

**Putting copies back is safer.** The original is saved first, with the date, beside the chat's folder; one edited
since the copy was made is not overwritten without asking. Two changed copies or more show **Review and put back…**:
tick them, see their changes, write them in one go.

**A Preview beside the chat.** A page or a game the model makes opens live in a panel on the right, and reloads
when its files change; pictures, SVG and Markdown show there too, and a Python script runs on **Run**, in the sandbox,
with its output and the pictures it made above its code. Open it from a file's card under the answer, from the panel
button at the top of the chat, or from a code block's Preview. A page runs in a sandbox of its own, cut off from
Mantissa's pages and its API; the globe in its bar turns off what it loads from the web. Drag its edge to make it wider.
It opens by itself when the model makes a page or a picture, unless you closed it in that chat (Settings › General
turns that off), and goes full screen inside Mantissa from its bar. The file's card it shows is marked, a page's card
has a play mark, and on this PC a card shows its folder. The model writes games and apps with a window as web pages,
so they play in the Preview; a Python window still opens on the PC itself. **Run** is a terminal: what the script
prints shows as it comes, prompts included, and a line typed at the bottom goes to its input, so a game that asks for
a number plays there. Closing the panel stops it.

**An answer written again takes its files back.** Regenerate, or an earlier message edited, undoes what the answers
removed did in the chat's folder: the files they made go, the ones they changed or deleted come back. A copy the answer took in and then changed goes
too, so the next answer's copy keeps its name instead of becoming `game (2).html`; one left behind earlier is taken back. A fork gets its own copy of the
folder, as it was at the message it starts from. Show in folder selects the file in Explorer even when its name has a
space, instead of opening Documents.
Two files of the same name in different folders show their folder on their card, so they no longer look like the same file twice.

**Delete removes one message.** Under every message, yours too, with Undo; the last answer's files go with it.
A command that ran and ended with a code other than 0, like a failing test, shows that code instead of a red Error.
When the model reads a tool's result again before going on, the answer shows how far it has read, not only the sidebar.
It says Reading only while it reads: Thinking or Writing as soon as the first token of the next round shows.
An answer with tools counts the tokens and the speed of all its rounds, not only of the last one.
When the model thinks again after it has written, its thought shows under the text as it comes, instead of a bare Writing.

**Mantissa's own instructions can be turned off.** Settings › Global instructions has a switch for them, with one for
the formulas, one for the cards and one for the files: off, the model gets no file tools and no commands.

**Cards in the answers.** The chat draws cards: checklists you tick, quizzes, bar and line charts, steps,
side-by-side comparisons, a calculator with sliders, plots and timelines, beside the tips and warnings it already drew.
The model learns them from the chat's own instructions (```mantissa-quiz and the like) and uses them unasked, in the user's language; a block it gets wrong stays as code.

**VRAM, RAM and SSD under the model's card.** The sidebar's card shows the memory in use under the context:
Mantissa's VRAM with other programs' hatched, the RAM, and, only while experts are read from the SSD, how many GB of
experts live there alone.

**A sandbox for the commands models will run (Windows).** `mantissa-sandbox.exe` runs one command in an
AppContainer: the chat's folder only, no internet unless allowed, none of the server's keys, stopped with everything it
started. `serve/sandbox.py` is the server's side.

**Long chats compact.** Compact the chat (a chat's ⋯ menu, or the model menu) has the model sum up the
conversation; from the next question on it reads that summary in place of the messages it stands for, which stay on
screen above a "Chat compacted" line that opens the summary. With the context over 80% full after an answer, the chat
compacts by itself as soon as that answer ends, a question typed meanwhile going once it is done, and before the next
question when it could not then (Settings › Chat defaults › Compact by itself, on). The system message
stays first and unchanged, so its cached prefix holds.

**The local model can search the web.** Settings › Tools › Let the model search the web (off by default, also
in the + menu) gives the chat's model `web_search` and `web_fetch` (serve/websearch.py, standard library only). A search
goes to Bing with Bing News next to it, Wikipedia when neither answers; a Bing answer that ignored the question is asked
again once. The top pages are read from the PC running Mantissa (public addresses only, never this machine or the home
network, redirects included), cut into passages, ranked against the question (BM25), and the model gets only the best
ones with their links, so a small context goes a long way. Only the web app asks for these tools. Under the switch,, a
search service with your own key (Tavily, Brave Search or Exa) can be asked first, the free search standing in when it
gives nothing, a refused key or no credits left included, and the model is told so. The key stays on the server, in
web-search.json beside the run config (owner-only on Linux); GET /api/websearch says only which keys are saved. `web_fetch` also reads a public API's JSON
or plain-text answer as it is (a forecast's numbers in one call), says when a page builds its text with JavaScript so the
model moves to another source, and cuts a long answer at 15,000 characters saying how much is left out.

**An offline library: ZIM files, an extra.** Settings › Tools › Offline library takes .zim files already on the PC
(Kiwix's Wikipedia, Stack Overflow, documentation...), by their path or from those found in Downloads, Documents and
Kiwix's folder; they are read where they are through python-libzim (its full-text index, or the titles'), nothing
extracted or copied (serve/zim.py, the list in zim.json beside the run config). With the web search off the model gets
`offline_search` and `offline_read`: the best articles' passages, ranked as the web's pages, each named by its source,
"Wikipedia (ZIM)", with a link to the article on Mantissa's own page (`/zim/...`, shown with none of its scripts). With
the web search on, the library answers `web_search` when the web can't be reached, and the model is told so. A switch
in the + menu turns it off. Files are added only from the PC itself. libzim is GPL-3.0, so Mantissa's builds don't
carry it: the Offline library's Install downloads it from PyPI on the user's click (pip in a setup's .venv; on Windows
the pinned wheel, its SHA-256 checked, into python/Lib/site-packages).

**Messages typed while an answer runs go at its next step.** Enter (or Send) puts the message over the box,
"At the next step": after the tool round that is running, the model reads it with the last result (`POST
/v1/strata/mail`, the request's `strata_mail`), and the chat shows it there, the answer going on under it. When no step
comes (no tools on, or the answer ends first) it goes as soon as the answer ends. Edit puts it back in the box, × drops
it, Stop puts every one back. A reload mid-answer takes the answer up with its parts.

**The same chats on every device, live.** Settings › Use on other devices › **Same chats everywhere** (off by
default, turned on only on the PC) keeps a copy of every chat on the PC: a phone signed in shows the chats of the PC's
window, a chat started on the phone shows on the PC, and a chat deleted on one goes from the other, within a second or
two and without reloading the page. An answer being written on one device is written live on the other too when its
chat is open there; Stop works from either, and the device that asked keeps it. The folders come along. Only this PC
and devices signed in with the PIN, the password or the API key see them, never one let in with no protection;
incognito chats are never shared. Turning it off deletes the PC's copy: each device keeps its own.

**Use on your phone is now Use on other devices.** The same page in Settings, renamed: a tablet or another PC on
your network reaches Mantissa the same way as a phone.

**Mantissa can keep running when its window closes.** Settings › Connect your tools › In the background: with
**Keep running in the background** on, closing the window hides it and the server keeps answering phones and apps
through the API; an icon by the clock opens the window again or quits Mantissa. **Start with Windows** then starts it
hidden at sign-in, the model loaded by the first request. A loaded model keeps its VRAM and RAM while hidden. Other
devices still reach it only through Settings › Use on other devices, with its protection. Needs the new Mantissa.exe of
this release. Its `/v1` address is labelled **From other apps**, since apps use it, not browsers.

**Files dragged from Explorer attach to the chat in the app.** The window's own drop handler took them before the
page, so a drop in Mantissa's window did nothing; the chat's drop, which already worked in the browser, now gets them.

**Attachments are tidy in the chat.** A scanned PDF is one card, "Documento.pdf · 2 pages", in the message box and in
the sent message, and one × removes all its pages. A sent message's pictures are a grid of thumbnails, eight at most
with "+N" for the rest, and a click opens them full screen with ← → between them. A file the server reads shows its
card with "Reading…" at once, Send waits for it, and the same file dropped again is not attached twice. Without
poppler a PDF is read in memory, with no temporary copy on disk.
A sent message with a long line of code stays inside the chat column: the line scrolls in its block instead of
cutting off the start of the message.

**The chat on a phone.** "Loading the model" and "Reading the prompt" show their percent, the message box sits on the
keyboard in Safari with no gap under it, and the chat's bar shows the model's logo and the context, as on a computer.
Monitor › Context keeps its VRAM window's label inside the card.

**Tune for this PC compares DFlash 2 with the MTP drafter.** On the Models page the tuning now measures the other
drafter too, each in an engine start of its own, the current one before and after it, and switches Drafting only when
the other is more than 5% faster than both runs: on RTX 30 cards (sm_86) DFlash 2's block can cost more than it saves.
The knobs are then measured with the drafter kept. Undo this tuning and Reset to defaults put the drafter before back.
The setup's own speed calibration is unchanged.

**Tune for this PC no longer tunes the draft floor while DFlash 2 drafts alone.** `--spec-min-p` is read by the MTP
drafter only, so with DFlash 2 alone every value was the same speed and a winner was noise. It is still measured with
the MTP drafter and with Auto.

**Less noise between rounds.** A value and the default now take turns prompt by prompt (the default first on one
prompt, the value first on the next) instead of all of one's prompts and then all of the other's, so a GPU clock that
drifts or an expert cache that has just learned the prompt favours neither side.

**The speed under an answer being written is the speed right now.** It covers the last 5 seconds, also with several
answers running at once, where it was the mean since the first token; its tooltip says so. The figure under a finished
answer is its average: "Average speed" in its details.

**DFlash 2 no longer stays stuck on its longest window after a slow minute.** The engine prices each window size by
its rounds and only re-measured sizes longer than the one it picked, so a few slow rounds at 3-4 tokens could keep 8
tokens a round for the rest of the session even when only a quarter of them held (an RTX 5070 Laptop: 47-52 tok/s
against 60-80). A smaller size whose figure is stale is now tried again too, one round every 256.

**"session state allocation failed" says what it needed.** The engine's line now gives the VRAM the session needed for
the context and the VRAM free, and what to lower. The failure in the logs came from 2.0.2 reloading an 8 GB card at a
1M-token context with every KV cell in VRAM; since 2.0.3 that context streams its KV from RAM and starts.

**A new chat no longer reads its system prompt again.** The start every new chat shares, its system prompt with the
tools and the thinking level, is read once and kept in RAM by the Qwen engine, and every new chat goes on from it,
whatever conversation ran in between. The app's own start is also read while the model loads, so the first chat finds
it ready. Another system prompt, other tools or another thinking level is another start, kept beside it (four at most,
1 GB of RAM: `--keep-prefix-gb`, `MANTISSA_KEEP_PREFIX_GB`).

**Incognito chats.** The button left of a chat's ⋯ menu keeps the chat out of the list and out of the browser's
storage: opening another chat, a new one or reloading the page deletes it. Click it again and the chat is saved like
any other. Only a new chat can be made incognito. Its answers are not written to the server's disk either (no answer file for the page to come back to, no
line in transcript.log), and one read to its end is dropped from memory at once.

**A right-click menu of Mantissa's own.** In place of the browser's, it offers what fits where you click: Cut, Copy,
Paste and Select all in a text box; Copy and Quote in the message on selected text; Open and Copy on a link; Copy and
Save on a picture; Open the file and Show in folder on a file the model made; Copy, Download, Wrap long lines and Preview on
a code block; Copy, Edit and Regenerate on a message; Try again on an error; a chat's, a folder's or a model's own items; New chat, Search chats, the sidebar, Settings and Reload elsewhere.
Shift + right click still opens the browser's menu.

**Settings › Usage replaces Usage and savings.** No more API prices and dollars: the page shows the tokens the models
read, how much of it from the cache, and wrote, the answers, the average writing and reading speed, the time spent
working, the last 30 days and each model's share and speed. The sidebar's Saved line is gone. The count is kept in
`token-usage.json` beside the configs (`MANTISSA_USAGE_PATH` names another file); the tokens of `token-savings.json`
carry over once, speeds start counting now.

**Chats are named by the model.** After the first answer the model gives the chat a short title in the language of the
conversation, in place of the first words of the question.

**Deleting a chat's last message deletes the chat.** It leaves the sidebar with Undo, instead of staying there empty
and coming back with its message at the next load.

**"Loading the model · 40%" in the chat.** A message sent while the model is not loaded shows the load's progress, from
the last load's time, instead of "Reading the prompt".

**Thinking › Hide leaves only the head.** The hidden thinking no longer keeps an empty box under it, and Hide and Show
take every click while the model thinks.

**The report's "draft switch" line is whole.** On Windows the engine and the server now append to the log through
handles that write at its end, so one line no longer cuts into another.

**Qwen3.8-Flash-Next starts with the experts it uses in VRAM.** The setup ranks another Qwen4-engine model's expert
profile by the experts its answers route to, instead of every expert in turn; the guide's table now gives the first
pass of each question, beside llama.cpp's.

**K-quant files share the misses with the PCIe link.** When the CPU reads experts faster than the link, the link still
takes its share of the missed experts instead of none: Qwen4 35B UD-Q4_K_XL on an 8 GB RTX 5070 Laptop decodes 79.6
tok/s instead of 69.0 (`tools/ab_engine.py`, 5 prompts).

**The Models page shows Mistral's and Gemma's logos.** A hand-written config of a GGUF shows the quant from the file's
name and counts only its own files in its size.

**Help in the app.** Settings › Help brings [Didn't work as expected?](docs/TROUBLESHOOTING.md) into the app, shorter:
what looks wrong on this PC right now (the RAM almost full, experts kept off the GPU by Windows' page file, a hot GPU,
drafting off, the model not loaded or never tuned), the six usual problems, each cause in a sentence with the button
that fixes it (Engine settings, Tune for this PC, Context size, the block on Chinese characters...), only the causes
that apply to this PC's system, RAM and models, and the report and GitHub's forms for when none helps. `#help` opens it.

**Fixes found in a review before this release.** A model that made the same tool call with the same result three times
ended its answer with an error instead of the note telling it to change course; with no limit on rounds, the same call
six times now stops the turn's tools (Continue goes on). A link to `/?q=...` puts the question in the box instead of
sending it: any site could otherwise have made the model read this PC's files. A junction made by a command in the
sandbox is never followed when an answer is written again or a chat is forked, so nothing outside the chat's folder is
read, deleted or written back. In `--serve`, an expert the VRAM tier swaps out leaves the GPU's table before the next
round, so it is no longer computed twice while its slot is refilled; a checkpoint that could not be saved no longer
ends the request in the server while the engine went on. Smaller: compressed web pages, RTF, XLSX and PDF streams are
unpacked with a limit; an update whose checksum file is empty fails instead of blocking every chat; messages typed
during a task on files reach the model at its next step; Undo after deleting a chat keeps its folder of copies;
`START-MANTISSA.bat` opens the browser when Mantissa is already running; thinking that starts after the answer has
written is its own block under the text; the release's engine cache follows `VERSION`.

## 2.0.4 (2026-12-16)

**Qwen4 K-quant models: Q6_K experts computed several tokens at once on AVX-2 CPUs.** The multi-token AVX-2 CPU expert path now handles `Q6_K` rows (used in `UD-Q4_K_XL` and other K-quant mixes) alongside the other i-quant and K-quant formats, reading each expert weight once per verify window instead of once per token.

**Downloads from chat save straight to Downloads and say so.** Clicking the download button on a code block or generated file in Mantissa for Windows saves the file directly into your Downloads folder and shows a toast with **Show in folder**, instead of failing silently or opening a browser popup.

**Copy report is self-sufficient and keeps private details out.** The report replaces your user folder and PC name with placeholders (`%LOCALAPPDATA%`, `%USERPROFILE%`, `~`), masks API keys and tokens, collapses repeated engine log lines, and includes drafting mode, expert tier counts, recent answer speeds, CPU expert read throughput (GB/s), decode timing breakdown, and the full expert cache policy line.

**Qwen3.8-Flash-Next from Hugging Face runs as its own model on the Qwen4 engine.** Setting up `Qwen3.8-Flash-Next` from Hugging Face or a local GGUF gives it its own name, row, config (`mantissa-qwen3.8-flash-next.json`) and MTP drafter without overwriting `Qwen4-35B-A3B`. The Models page shows its readable quant label immediately after setup and closes/clears the Add a model panel once setup finishes.

**Tune for this PC runs live over the Models page, shows every step and ETA, and can be cancelled or undone.** Clicking **Tune for this PC** unloads the model temporarily and opens a live progress overlay right over the Models page (keeping your sidebar and chats visible behind it): every step is listed from second 0 with per-step remaining time and finish estimates, live baseline vs. best `tok/s`, no artificial timeout cutoff, and a **Cancel tuning** button that stops cleanly leaving your previous settings untouched. When tuning finishes, the model reloads automatically and the Models page shows its full result: speed before and after, what changed, each value tried, and **Undo this tuning** / **Reset to defaults**.

**Code blocks keep line numbers aligned and the Writing spinner smooth.** Long code blocks in chat answers keep their line numbers lined up through the end of the block, and the **Writing** spinner in the code-block header keeps its animation phase synchronized while tokens stream.

## 2.0.3 (2026-12-15)

**A context over 128K set from the app works again on 8 GB cards.** Changing the context size in Settings or on the Models
page now places the KV cache as the setup does at that size: past what fits, the latest 20K tokens stay in VRAM and the
rest goes to RAM, and the expert cache keeps its VRAM. Before, the KV stayed all in VRAM at any size: 1M did not start,
and 256K left the expert cache 1,209 slots instead of 2,238. On an RTX 5070 Laptop 8 GB (GSQ-RCO IQ3_XXS, NVFP4 KV,
temperature 0): 256K decodes chat, code and Italian prose at 72 / 109 / 70 tok/s against 66 / 106 / 69 before and
65 / 109 / 67 at 128K; 1M at 66 / 110 / 65. The KV format you chose is kept.
## 2.0.2 (2026-12-15)

**Qwen4 decodes faster after a long prompt with DFlash 2.** The drafter's attention reads each key once for every
row and head that shares it, and its context is committed inside the verify window as soon as its last input is
ready, as Basalt does, instead of after it. On an RTX 5070 Laptop 8 GB (GSQ-RCO IQ3_XXS), 3 starts each: 95.0 tok/s
after a 2.5K-token prompt instead of 89.6 (+6%), 96.5 after 6.7K instead of 89.1 (+8%), chat and code even. The
answers are the same. [SETTINGS.md](docs/SETTINGS.md#for-developers-the-qwen4-engines-internals).

**Prompts read faster on Qwen4.** The prompt path's dense projections run on int8 tensor cores, its buffers take
about 255 KB a token instead of 450, so `--prefill auto` reads in bigger chunks (up to 16384, on a 256-token grid), its
attention reads two neighbouring queries at once, and its GDN convolution normalises q and k itself. On an RTX 5070
Laptop 8 GB, a 21K-token prompt reads at about 3,000 tok/s instead of 2,420 (+24%) and a 6K one at about 2,640 instead
of 2,110 (+25%); at 1M tokens of context the chunk goes from 2,048 to 3,328 tokens. Answers can differ by a rounding,
with the same quality: against llama.cpp the mean KLD is 0.0309 against 0.0311 before, the same top-1; `MANTISSA_PF_DENSE_MMQ=0` keeps the projections of
before, `MANTISSA_PROMPT_ATTN_PAIR=0` one query at a time. [SETTINGS.md](docs/SETTINGS.md#for-developers-the-qwen4-engines-internals).

**Qwen4 drafts with DFlash 2 by default.** Where both drafters are on the PC, the setup now picks DFlash 2 alone
instead of Drafting Auto: warm on the 8 GB laptop, Auto fell up to 10% behind the faster drafter alone on code and its
mean was under DFlash 2's, as each switch of drafter costs about a round. Code at 115 tok/s instead of 100, the mean of
chat, math and code at 109.5 instead of 105.3 ([the Qwen4 guide](docs/models/qwen4-35b-a3b.md#drafting)). The MTP
layer stays loaded, so the Models page still offers Auto.

**Big MoE models on small cards: the experts read in tiers, room left for the drafter.** A Strata pack whose
`experts.bin` the RAM cannot hold no longer loads all of it: Qwen3.8's 33 GiB of experts went into 18 GiB of free RAM
and the PC paged. Such a pack now reads its experts from the GGUF like any other, the VRAM first, then a RAM tier,
then the SSD. The expert cache leaves room for the drafter's head and the prompt's late buffers, where Qwen3.8 with
DFlash 2 ran out of memory on its third prompt on an 8 GB card. DFlash 2 also takes `--draft-conf` (a window cut where
its drafts' chance of all holding falls low), `--dflash2-weights q4` (half the drafter's VRAM) and reads the layer
each drafter was trained on (`--dflash2-tap`, Qwen3.8's drafter the target layer's output); the engine reports
Mantissa's own version. Reading the next layer's experts ahead of its routing made decode slower on the laptop
(Qwen3.8, 16.3 tok/s instead of 25.1), so it is off; `MANTISSA_EXPERT_PREFETCH=1` turns it on.
[SETTINGS.md](docs/SETTINGS.md).

**The setup window shows where it looks for the model, and you can stop it.** Mantissa for Windows' setup no longer
searches every drive by itself: it looks in the usual places (Mantissa's models folder, Hugging Face's cache, LM
Studio's folders, Downloads, Desktop and Documents), each listed on the page as it goes with what it found, and Stop
the search ends it. When the model isn't there, the page offers to search the whole PC (every drive, listed and
stoppable the same way), to choose the folder or the file, or to download it. The terminal setup searches as before.
[SETUP.md](docs/SETUP.md#what-the-first-run-does).

**Another model, from the app.** On the Models page, Add a model › From Hugging Face or a file takes a repository
(`ORG/NAME`, `ORG/NAME:QUANT`, a huggingface.co or hf.co link) or a `.gguf` on this PC, reads its header alone and says
before any download whether Mantissa runs it, on which engine, and what is missing when it doesn't; Download and set
up does the rest. The setup window's card has the same field (Other model), and the terminal `--add-model SOURCE`.
Qwen4, Gemma 4 and Inkling files go through their own setup; other mixture-of-experts models the MoE engine composes
(`qwen3moe` and `deepseek2` checked, others with a warning) get a config of their own, their tokenizer and chat
template written from the GGUF (new pre-tokenizers: Qwen2, GLM-4/5, DeepSeek-V3, Flint), text only and without a drafter, not
measured by Mantissa. A dense model is refused. `ollama pull hf.co/ORG/NAME:QUANT` against Mantissa does the same.
[MODELS.md](docs/MODELS.md#another-model).

**A new version says what changed, in the page's top right corner.** The note that a release is out is now a card there, beside the header's menu: the release's main changes, a link to all of them, Later and Update now. Later folds it into an Update button in the same place, and while Mantissa updates the card shows the download and the restart. The list is the release notes' opening sentence, or their `## Highlights` list when they have one (`serve/update.py`, `highlights`).

**Qwen4-35B-A3B on cards from 16 GB: prompts read 15-20% faster.** The setup now gives every card `--prefill auto`,
the largest prompt chunk the expert cache can lend, as it already did up to 12 GB; from 16 GB it wrote chunks of 2048.
Measured on a cloud RTX PRO 6000 acting as 16, 24 and 96 GB cards (UD-IQ4_XS, DFlash 2, before 2.0.1's fused prompt
kernels), the 2.1K and 5.3K-token prompts: 16 GB 5,639 / 6,787 tok/s against 4,760 / 5,746, 24 GB 5,623 / 6,845
against 4,890 / 5,852, 96 GB 6,148 / 8,121 against 5,384 / 6,755; decode the same. A config set up before keeps its
chunk until the setup runs again, or until Prompt chunk is set to Auto in the Models page's engine settings.

**Qwen4-35B-A3B: agents that take turns no longer read their conversations again.** The engine's KV cache holds one
conversation, so a coding agent and its subagents, each answered in turn, read their whole conversation again at
every turn. The conversation a request would overwrite is now set aside in RAM and copied back when it returns, in
about 50 ms, up to `MANTISSA_PARK_GB` (2 GB by default, `0` off). On the 8 GB laptop with 3 agents
(`tools/agent_bench.py`): 37.1 tok/s written instead of 17.5, a turn's median 10.0 s instead of 40.5, the same answers. [SETTINGS.md](docs/SETTINGS.md#several-conversations-at-once).

**Qwen4-35B-A3B: long prompts read 9-10% faster, the same answers.** Three parts of Strata's prompt path (MIT): the
GDN recurrence takes the value heads of a key head in one thread, the hyper-connection read computes its up projection
and its mix in one kernel without storing the intermediate, and the first chunk's PLE rows are read from the SSD while
layer 0 runs. On the 8 GB laptop (RTX 5070 Laptop, GSQ-RCO IQ3_XXS, the app's config), warm, three interleaved pairs,
prompt tok/s:

| | 2,535 tokens | 6,668 | 21,052 |
|---|---:|---:|---:|
| now | **1288** | **1891** | **2050** |
| before | 1186 | 1720 | 1883 |

Decode is unchanged (83.7 against 82.8 tok/s). The new kernels give the old ones' bits on the laptop
(`pf_hc_gdn_parity`: the GDN state and output, and the mix, at every chunk size), and with the expert tier frozen the
answers were the same. `MANTISSA_HC_UPMIX=0`, `MANTISSA_GDN_KEYHEAD=0` and `MANTISSA_PLE_BESIDE=0` keep each part of
before. [SETTINGS.md](docs/SETTINGS.md#for-developers-the-qwen4-engines-internals).

**Qwen4-35B-A3B on a card that holds every expert: no stop at the host between layers.** With every expert in VRAM,
the engine still asked the host at each layer of a verify window where each routed expert was, and waited for the
answer. Now such a window builds that plan on the GPU and runs from the first layer to the head without the host, as
Strata's and Basalt's engines do (ported from Strata, MIT); any expert missing from VRAM, or a layer split, and the
window runs as before. The same tokens. On a cloud A100 acting as a 24 GB card (UD-IQ4_XS, Drafting on, the client of
[docs/models](docs/models/qwen4-35b-a3b.md)): 132 tok/s on mixed prompts instead of 112 and 185 on code instead of
163 (`--bench`: 187 instead of 174), where Strata 0.2.29 decodes 158 and 183 and llama.cpp 88 and 100; on an L4
(22.5 GB, GSQ-RCO IQ3_XXS), a slower GPU, 99 instead of 95 and 142 instead of 128. `MANTISSA_VERIFY_ALL_RESIDENT=0`:
off. [SETTINGS.md](docs/SETTINGS.md).

**Qwen4-35B-A3B: the n-gram table in RAM when it fits.** Each verify window read its rows of the 11.5 GB n-gram table
from the drive and waited for them: on a slow disk 1-6 ms a window, the whole gap to Strata on mixed prompts. When the
RAM left after the experts holds the table with 6 GB to spare, the engine now reads it into RAM at the start, in the
background while the rows keep coming from the drive. The same rows, so the same tokens. On the cloud A100 as a 24 GB
card (UD-IQ4_XS, Drafting on): a window's host time 0.045 ms instead of 0.31, 167.9 tok/s on mixed prompts instead of
164.9 and 212.2 on code instead of 210.4, with that runtime's disk fast; Strata 0.2.29 decodes 158 and 183 there.
`MANTISSA_PLE_RAM=0` keeps it on the drive, `1` reads it whenever the RAM can be allocated; Low memory keeps it on
the drive. [SETTINGS.md](docs/SETTINGS.md).

**Qwen4-35B-A3B: the n-gram rows read while the window runs.** When the table stays on the drive, a verify window no
longer waits for its rows before it starts: the first layer runs while they are read, and the window waits for them
only where they are used. The same rows, so the same tokens. On the A100 as a 24 GB card (UD-IQ4_XS): 164.7 tok/s on
mixed prompts instead of 156.7 and 211.3 on code instead of 203.4, the answers identical; as a 16 GB card 129.0 and
150.0 instead of 121.9 and 139.0. `MANTISSA_PLE_OVERLAP=0` turns it off. [SETTINGS.md](docs/SETTINGS.md).

**Qwen4-35B-A3B: prompt lookup with drafting off.** With Drafting off, a window can still take the tokens that repeat
from the prompt, in windows of up to 8 tokens, verified as always, so the answer is the same. On the A100 as a 24 GB card: 112.2 tok/s on mixed
prompts instead of 108.8 and 117.9 on code instead of 114.2, the answers identical; Strata 0.2.29 with drafting off
decodes 106.2 and 127.7 there. `MANTISSA_LOOKUP_ALONE=0` turns it off. [SETTINGS.md](docs/SETTINGS.md).

**Qwen4-35B-A3B: the hyper-connection read 1.6-1.7 times faster, the same bits.** Its kernels waited on VRAM one row
at a time; now a block's loads go out together, and every sum keeps its order, so every token comes out the same. The
read alone on an A100: 22.6 us instead of 37.3 at one token a window, 38.1 instead of 65.7 at eight. On the A100 as a
24 GB card (UD-IQ4_XS, the same client): 129 tok/s on mixed prompts instead of 111 and 193 on code instead of 163,
with Drafting on; 97 instead of 88 without a drafter. `MANTISSA_HC_DOWN_QS=0 MANTISSA_HC_UP_PF=0
MANTISSA_HC_NORM_REG=0`: the kernels of before. [SETTINGS.md](docs/SETTINGS.md).

## 2.0.1 (2026-12-10)

**Qwen4-35B-A3B from anyone's files.** Besides unsloth's and ISTA-DASLab's quants, the setup now takes a fine-tune's
or anyone's own GGUF of Qwen4-35B-A3B: `--qwen-repo ORG/NAME` (any Hugging Face repository, `--qwen-quant` one of its
quants) or `--qwen-gguf FILE` (a file on this PC), and "A file of anyone else's" in the terminal's menu. Its header is
checked before the download, now with the n-gram table's, the head's and the token embedding's types too; a quant
in one file runs (the n-gram table read from it), the table may be Q4_0 or Q4_1 (llama.cpp's Q3 and lower quants), a
file may have any name, and a gated repository is read with your Hugging Face token. They are not measured by Mantissa: the setup says they may be slower
or answer worse, and that the drafters, trained on Qwen's weights, may guess fewer of their tokens.
[MODELS.md](docs/MODELS.md#files-of-anyone-elses).

**llama.cpp's own IQ4_XS and IQ3_XXS quants of Qwen4-35B-A3B start.** The pack turned every PLE key but a Q2_0 one
into BF16, while the engine reads an IQ3_XXS or IQ4_XS key from the GGUF itself: on such a file (synthetic0x's Heretic
IQ4_XS) the setup finished and the engine stopped at load ("native dense: incompatible matrix
blk.1.ple_key.weight"). The pack now leaves those keys to the engine. The MTP drafter's build from Qwen's layer is
tried twice (it died part way once on a vast.ai runner), and a model file without its own MTP layer to fall back to
stops the setup saying so. Measured on Heretic IQ4_XS: the drafters guess as many tokens as on unsloth's UD-IQ4_XS
([MODELS.md](docs/MODELS.md#files-of-anyone-elses)).

**Inkling 2 Mini from anyone's files too.** The same for Inkling 2 Mini: `--inkling-repo ORG/NAME` (with
`--inkling-quant`), `--inkling-gguf FILE`, and "A file of anyone else's" in the terminal's menu. The header is checked
first (the architecture, the experts' and the other weights' types), the file kept in a folder of its own with its own
tokenizer, and the config remembers where it came from: a setup again checks it again, and the setup window offers it
again. Not measured by Mantissa, and said so.

**Qwen's updated MTP layer for Qwen4-35B-A3B, and it drafts by default.** On 2026-12-07 Qwen updated only the weights
of the model's MTP (multi-token prediction) layer: on unsloth's bench (B200, UD-Q4_K_XL, 3 drafts) the second and third
drafted tokens hold 68% and 54% of the time instead of 49% and 16%. The setup now downloads that layer alone (unsloth's
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB, pinned and sha256-checked, shown and asked first) and builds the MTP drafter
from it, for every quant: ISTA-DASLab's GSQ-RCO IQ3_XXS too, whose file still has the layer of before. The model files
are not downloaded again. A pack set up with 2.0.0 is built again once, with its drafter, at the first setup after
the update (a few minutes, nothing downloaded): the pack records a fingerprint of the tools that wrote it, and the
tokenizer's (`tools/strata_tokenizer.py`) changed.
`--mtp-from-model` keeps the layer in the model's own file.

The new MTP drafter proposes 2 tokens a round instead of 1 (`--spec 3`) and drafts by default, in place of DFlash 2.
Measured on the 8 GB laptop (RTX 5070 Laptop, GSQ-RCO IQ3_XXS, the drafters interleaved in one process), in tokens a
second:

| | new MTP, 2 drafts | new MTP, 1 draft | DFlash 2 |
|---|---|---|---|
| code | **88.8** | 76.7 | 82.9 |
| chat | 73.3 | **73.8** | 67.1 |
| basalt-bench conversation | **78.0** | 77.2 | 74.8 |
| basalt-bench prose | 79.3 | **80.5** | 73.3 |
| basalt-bench structured output (JSON) | 107.0 | 92.8 | **171.9** |

Its second draft is verified only when the drafter gives it a 30% chance or more (`--spec-min-p 0.3`, a new setup
writes it with the new layer's drafter). Measured the same way against windows of 3 always: code 90.2 against 87.1,
chat 79.2 against 75.1, prose 79.8 against 79.3, structured output 98.9 both: code keeps the 2 drafts' gain, chat and
prose are back at 1 draft's speed or above.

DFlash 2 still writes structured output much faster (7.4 tokens a round). `--mtp-max-t 2` drafts 1 token a round
again.

**Drafting Auto: the MTP and DFlash 2 take turns by the text, by default where both are on the PC** (the engine's
`--draft-switch`; Drafting on the Models page offers Auto, DFlash 2, MTP and off). Both drafters stay loaded and follow
every committed token. The other drafter is tried for a few rounds now and then, and DFlash 2 at once when the MTP's
drafts all hold several rounds running (predictable text); the drafter changes only when a trial shows a clear lead.
On the 8 GB laptop (GSQ-RCO IQ3_XXS, tok/s, 2 runs each, interleaved):

| | new MTP | Auto | DFlash 2 |
|---|---|---|---|
| code | 79.3 | **81.1** | 68.4 |
| chat | **77.4** | 73.3 | 60.8 |
| basalt-bench conversation | 78.6 | 75.5 | **81.0** |
| basalt-bench prose | 72.7 | **79.4** | 70.7 |
| basalt-bench structured output (JSON) | 103.3 | 147.8 | **158.2** |

On JSON it switches once and drafts 94% of its rounds with DFlash 2. Where DFlash 2's rounds are short but its lead is
far it takes over too, on its second trial: JSON asked for in words (15 employees, invented names, emails and dates:
DFlash 2 3.3-4.3 tokens a round at ~0.118 tok/ms, the MTP 2.7 at 0.072) went from 59.9 tok/s, the MTP drafting the
whole answer, to 110-138 on the laptop. An answer that is JSON from its first token (`response_format` json_object or
json_schema, no reasoning first) starts on DFlash 2, and stays there while its rate over its last ~60 rounds is not
behind the MTP's, however short its rounds; it gave the answer back to the MTP at its first short rounds, 2-5 switches
and 107-112 tok/s. The two drafters read one copy of the draft head, and the 53 MiB of the
second copy go to the expert cache; together they take ~0.42 GB more VRAM than the MTP drafter alone: on 8 GB, ~2240
experts in the GPU's cache instead of 2590. Measured alone (the MTP drafter, 3 runs each), that smaller cache costs
nothing on chat and prose and ~6% on the basalt-bench conversation. The setup's measurement still compares Auto with the
MTP drafter on this PC and keeps the MTP drafter if that is 5% faster.

**Prompts read up to 29% faster: Strata's fused int8 kernels for the prompt's experts.** Reading a prompt, the
experts of every layer now run in the kernels Strata uses for them (MIT, github.com/Niko1221/Strata, commit 3c18849,
copied unchanged in `third_party/strata_fused/` with its license): the tokens grouped by expert on the GPU, their
activations in int8, gate, up and down straight from the model's i-quant blocks with no FP16 copy of the weights. They
cover experts of 2048 x 512 in IQ2_XXS ... IQ3_S, so every layer of ISTA-DASLab's GSQ-RCO IQ3_XXS but its one IQ1_M
layer, which keeps the FP16 path; any other file keeps the path it had. A long prompt is also cut in chunks of equal
size, as Strata does (5,500 tokens with chunks of 4096: two of 2,750, not 4,096 and 1,404). Measured on the 8 GB laptop
(RTX 5070 Laptop, GSQ-RCO IQ3_XXS, KV int8, chunks of 4096), prompt tok/s, with them and without:

| | 2,200 tokens | 5,500 | 16,384 |
|---|---|---|---|
| now | **1296** | **1700** | **2078** |
| without the fused kernels | 1016 | 1319 | 1677 |
| Strata (same file and settings) | 1549 | 1787 | 2477 |

Decode is unchanged. The answers change slightly, as MMQ's did: teacher-forced over 564 positions of a 4,500-token
prompt (RTX 5060), the KL to the FP16 path is 0.0134 with the fused kernels and 0.0152 with MMQ (the path of before), the
top-1 token the FP16 path's in 95.7% and 96.3% of positions. `MANTISSA_PF_FUSED=0` keeps the path of before,
`MANTISSA_PREFILL_EQUAL=0` the chunks of before.

**Prompts with the NVFP4 KV cache up to 17% faster: its attention on tensor cores.** The NVFP4 cache (the setup's
choice on RTX 50 cards past 20K tokens of context) read a prompt's attention with the decode kernel, one query at a
time: 2.4 s of a 16K prompt on the RTX 5060, against 0.5 s with an int8 cache. A new kernel reads it as the int8 one
does (each warp gathers its quarter of a row one chunk ahead), turns the 4-bit codes and their scales into FP16 in
registers, exactly (every NVFP4 value is an FP16 value), and multiplies on tensor cores: 0.8 s. On the int8 cache the
attention now runs Strata's v3 kernel (MIT, both products on INT8 tensor cores): 0.8 s to 0.5 s at 16K. The Q4_0
cache's prompt attention also moves off the decode kernel (its values rounded to FP16 as they are gathered). Measured
on the RTX 5060 (GSQ-RCO IQ3_XXS, chunks of 4096), prompt tok/s:

| | 2,200 tokens | 5,500 | 16,384 |
|---|---|---|---|
| NVFP4 cache, now | **1161** | **1495** | **2369** |
| NVFP4 cache, before | 1151 | 1474 | 2032 |
| int8 cache, now | | | 2346 |
| int8 cache, before | | | 2316 |

Decode is unchanged. Against the kernels they replace, on synthetic caches, the new ones are as close to an FP64
reference as the FP32 ones (`qsa_prompt_attn_parity`); in the model, an FP32-level change of summation order moves
the teacher-forced logits by a KL of ~0.01-0.02 whichever kernel changes. `MANTISSA_PROMPT_ATTN_FP4=0`,
`MANTISSA_PROMPT_ATTN_Q4=0` and `MANTISSA_PROMPT_ATTN_IMMA=0` keep the kernels of before.

**Qwen4-35B-A3B on a PC with 16 GB of RAM: 2-3 times faster.** With GSQ-RCO IQ3_XXS's 11.3 GiB of experts, only part
of them fits in a 16 GB PC's RAM, and the rest was read from the SSD. The RAM tier is now a cache that follows the
routing: an expert neither VRAM nor RAM holds is read into the slot of its layer's least recently routed RAM expert,
and the RAM tier takes back what the VRAM tier evicts, so the two don't hold the same expert (`MANTISSA_RAM_LRU=0`,
`MANTISSA_HANDOVER=0` turn them off). The PCIe share is on from the first window when the RAM tier is partial, instead
of after about 128 windows (`MANTISSA_PCIE_START_ON=0`). On Windows those reads go around the page cache
(FILE_FLAG_NO_BUFFERING, 16 stagers) and the mapping's pages are trimmed after a copy. Measured on the 8 GB laptop
(RTX 5070 Laptop, GSQ-RCO IQ3_XXS, DFlash 2, the experts' RAM capped as on a 16 GB PC), decode tok/s:

| Experts in RAM | conversation (greedy) | structured output |
|---|---:|---:|
| 4 GiB, before | 15-18 | 20 |
| 4 GiB | 33-38 | 71 |
| 6 GiB | 51-52 | 88-94 |
| 8 GiB | 61 | 129 |

Not measured on a real 16 GB PC yet. With 32 GB nothing changes: every expert is already in RAM.
[qwen4-35b-a3b.md](docs/models/qwen4-35b-a3b.md).

**Drafting switched from DFlash 2 to MTP on the Models page drafts in the MTP's own windows.** Before, DFlash 2's
windows of 8 stayed, and the MTP drafter proposed 7 tokens a round.

**The KV cache in NVFP4, the format Qwen4 was trained for (`--kv nvfp4`).** Qwen4-35B-A3B keeps its attention cache in
NVFP4 in its 10 sparse-attention layers (vLLM's `--kv-cache-dtype nvfp4`): every value a 4-bit float (E2M1), every 16
values an 8-bit float scale (E4M3). Mantissa now stores it that way too, as the model computed it, with no rotation:
the same VRAM as `q4_0` (576 bytes a token and layer), the same KV streaming and MTP drafter. On the RTX 50 series the
conversions run on the GPU's own FP4 instructions (the engine's Blackwell kernels are now built family-specific,
sm_120f, with CUDA 13); the other cards compute the same bits in software. Where the setup chooses a 4-bit cache (past
3% of the VRAM: 20K tokens on 8 GB) it now writes NVFP4 on the RTX 50 series, `q4_0` on the other cards. Measured on the
8 GB laptop (RTX 5070 Laptop, GSQ-RCO IQ3_XXS) against `q4_0`: needle-in-a-haystack 9/9 both at 32K, 64K and 128K,
the Italian test's errors 10.1 against 9.4 per 1,000 words (within the noise: INT8 10.6 in the same blind count),
prompts 0-2% faster, decode the same. It is also in the Models page's KV cache and in `--kv`.

**Low memory, for a PC you use while the model is loaded.** On the 32 GB laptop, with the model only loaded, the PC
stuttered, typing most of all: the experts' RAM tier (11.3 GiB for GSQ-RCO IQ3_XXS) is locked and all registered with
CUDA, so 14.7 GB free before the load became 3.3 GB after, and Windows wrote the user's programs out to the SSD (up to
61,000 pages a second) and read them back, three to four times as often as without the model, whenever they were used
again. The Models page's engine settings now have **Low memory** (off by default, `MANTISSA_SPILL=1`): when the free
RAM falls under 4 GB (10% of the RAM on a larger PC) the experts the GPU already holds, then the least used, give
their pages back and are read from the model file if they are needed; when the RAM is free again they come back. It
is watched between requests too, every 250 ms, not only while an answer is written, and so that part of the tier can
go, CUDA registers 20% of the RAM instead of 40% (the CPU reads the rest as fast). Off, every expert stays in RAM as
before. The window also stops reading the GPU through NVML once a second for numbers only the Monitor, the Models
page and Settings show: the chat page and a hidden window leave it alone (the measurement found no system hitch from
those readings, but they were work for nothing).

**A crash says where it happened (Windows).** An engine that ends on an exception nobody handles prints the exception,
the stack of the thread it happened in (read against the PDB beside the exe) and, for an access violation, where the
address lies among the experts in RAM, then writes `mantissa-crash-<pid>.dmp` beside it. Before, the server only saw
the engine end and started it again.

**Formulas are drawn, not written as plain text.** The chat page asks the model to write math as `$…$` or `$$…$$` in
standard LaTeX, with the same sentence Lumo sends every model, at the end of each chat's system message (after the
chat's own instructions). Without it the model wrote `lim(x→0) (e^x − 1)/x²`, which the page has nothing to draw from;
now it is drawn as MathML, as Lumo draws it. Only the page sends it: the API's own clients (Lumo, agents, scripts) get
nothing added. The left sides of `aligned` rows are now set right, so their `=` line up.

**Tuning for this PC: every model, and an optional last step of the setup.** `tools/calibrate.py` measured Qwen4's
settings only. Now:
- **Inkling:** its CPU threads (`--threads`); `mantissa-ik2`'s INFO line now says how many it runs (`threads=`).
- **On another card:** `.github/gpu-job.sh`'s part `pctune` sets the card up as an 8 GB one: the setup is told
  so (`MANTISSA_TEST_VRAM_GB`), and a ballast holds the rest of the card. A 16 GB RTX 4060 Ti stands in for an 8 GB
  RTX 4060. For each model it benches the defaults, runs the tuning, and benches what the tuning kept. Beside that it
  measures what the hardware allows (`tools/hw_bandwidth.cu`: the GPU's memory, PCIe and the RAM).
- **The setup:** in the app's window, the choices card has a "Tuning" box, "Tune Mantissa for this PC at the end", off
  at first, for every model (about 5 minutes, with the PC busy). In a terminal the setup asks at its end, "no" by
  default. `--tune-pc` measures without asking, `--no-tune-pc` skips it. A setup run again on the same PC and model
  applies the earlier tuning without measuring again.
- **After the setup:** the Models page has Tune for this PC on the running model, in its Engine settings and its
  menu. Mantissa closes the model, measures for about 5 minutes and starts again with what it kept; the Engine settings
  say when it was last tuned and whether anything changed. Where Mantissa can't restart by itself, the setup's box does it.
- **On an RTX 4060 Ti set up as an 8 GB card** (Ryzen 7 3700X, RAM at 20 GB/s), Qwen4 GSQ-RCO IQ3_XXS decodes at
  57-60 tok/s and reads prompts at 1,500-1,900 tok/s with the defaults; the tuning tried every value in 5.5 minutes and
  kept none (all within 1%, a PCIe share of 0.75 2.5% slower): the defaults are already right on an RTX 40.

**The hardware tuning (`tools/calibrate.py`) no longer mistakes noise for a better setting.** On an 8 GB laptop one
measurement of the same setting moves by 10-15% (the GPU at its power limit moves its clock by hundreds of MHz, the
expert cache keeps learning, greedy decoding does not always give the same text), and a code prompt decodes much faster
than prose; each value was measured once, so on a PC where the defaults are already right it still "found" a better
one (on the RTX 5070 Laptop: PCIe share 0.55 and draft floor 0.70, +4.7% in its check, then slower than the default
measured again). Now every value is measured beside the default, prompt by prompt, twice; the best is measured against
the default three times more and kept only when it wins every time and the gain is sure (Student's t); a worker count
is measured between two runs of the default. With a stand-in engine whose speed varies by 12% and whose settings are
all the same, about 1 run in 20 changes something, against 6 in 10 before. It still takes about 5 minutes, and it stops
at 8 (`MAX_SECONDS`) with the defaults kept.

**A model Mantissa does not run yet, read before it is downloaded.** `tools/gguf_inspect.py` reads a GGUF's header
(a local file, or one on Hugging Face by ranged requests: a few MB) and lists the model's blocks layer by layer with
where each is written in Mantissa, its MTP drafter if it has one, and the bytes of its experts and KV cache
([MODELS.md](docs/MODELS.md#a-model-mantissa-does-not-run-yet)).

**The Qwen4 engine reads which layers are full attention from the model file.** Before, every 4th layer was, by a
rule written in the engine; now the file's own tensors say it layer by layer (`attn_q` on a full-attention layer,
`attn_qkv` on a linear one, checked against `attention.recurrent_layers` when the file has it), so a qwen4exp model
with its full-attention layers elsewhere runs them where they are. Qwen3.8 and Qwen4 have them every 4th layer, and
run the same layers as before. `tests/core/layer_kinds_test.cpp` (no GPU) checks both.

**A quieter, more finished look, the same layout and colours.** Buttons, titles and labels are a weight lighter (no
more extra-bold), and the keycaps are flat. The open page in the sidebar and in Settings is a fill with a coral icon,
without the coral notch at its left; the running model on the Models page is a fainter wash, without its notch. The
message box no longer glows coral when you type in it: its edge lightens. The ideas of a new chat have grey icons that
turn coral on hover, and New chat and Settings show their shortcuts on hover only (Search keeps Ctrl K). Your message
is a plain rounded bubble. The answer being written ends in a thin blinking caret instead of a pulsing block, and
Turbo's flame no longer flickers or glows. Menus, dialogs, toasts and switches open on a smoother curve, and rows and
buttons fade their hover in.

**The Models page opens one model at a time.** A click on a model's line opens it (its quants, and for the running one
its live figures) and closes the one open before; a click on it again closes it. The page opens on the running model.
Every model, not only the running one, has its actions when open (Engine settings, Details, Storage, Delete; Monitor and
Unload for the running one). A model closed while one of its quants downloads shows the download's percentage on its
line.

**Shorter descriptions everywhere.** The app's descriptions (settings, page intros, notes, tooltips, toasts and
warnings) are one plain sentence now: what a setting does, not how it works inside; the technical detail moved to the
tooltips. Nothing else changed: the same settings, the same look. The rules for new text are in `CLAUDE.md`.

**The automatic PCIe share is taken on the CPU's best period, not a slow one.** It was taken after any two periods
in a row where the CPU's expert rows ran under 1.15x the link: on the laptop with UD-IQ4_XS and the RAM full, Windows
paging the experts, the CPU read them at 13.6-29.7 GB/s instead of 45, the share went to 0.55 and never came back.
Now it is taken only when the CPU's best period is under 1.15x the link; turning it off is unchanged.

**Settings › Chat defaults shows "Block Chinese, Japanese and Korean characters" again in Mantissa for Windows.** The
app opens with no model loaded, and the engine says it applies token bans only when it starts: the page read the
server's health before that and kept it, so the switch stayed hidden after the model had loaded, and a chat's
requests and the settings shared with other apps left the setting out. The page now reads the health again once the
model has loaded, and keeps the setting in requests meanwhile; the answer that loads the model gets the bans and the
note that tells the model about them, as the others.

**Italian (and every other language) no longer answered in English with the CJK block on.** With "Block Chinese,
Japanese and Korean characters" on, the model was also told "if the user writes in one of those languages, answer in
English" in every chat. With its thinking off Qwen4 applied it to other languages as well: on the 8 GB laptop, 8
Italian questions x 3 seeds, 11-13 of 24 answers came entirely in English ("I must respond in English per..."), 0 of
24 with the block off. The note now goes only to a conversation whose user wrote Chinese, Japanese or Korean; the
bans themselves stay on everywhere.

**Fixes that Project Maya made after the separation, in code Mantissa still shares with it** (each checked in
Mantissa's own code first):
- **Inkling 2 with tools: a tool's result reaches the model with the tool's name again.** The OpenAI and Anthropic
  adapters dropped a result's `tool_call_id` / `tool_use_id` and its name, so Inkling's template wrote the result as
  `<|message_tool|>` with no tool; Project Maya saw the model then answer the next turn with nothing. Other models'
  prompts are unchanged.
- **Two requests at the same moment right after a start no longer fail with a 500** (Maya #1466): the second one read
  the prompt memo while the first was still building it, as when several agent sessions resume together.
- **A small `max_tokens` keeps room for the answer with no thinking budget set** (Maya #1397), the default since 2.0.0:
  under 1,024 tokens the limit is the budget, less the reserve kept for the answer, as it already was with a budget.
  Before, a title's or a JSON reply's few hundred tokens could all go to the thinking (Qwen4-35B-A3B; Inkling's engine
  has no thinking budget yet).
- **An engine that crashes, or stops itself with its own error, is no longer explained as a lack of RAM** (Maya #1306,
  #1533): the note names the crash (`0xC0000005` on Windows, SIGSEGV) or the engine's own last line.
- **`--parallel` with every Inkling expert in VRAM:** a card with no memory left for one more CUDA graph ran on without
  graphs instead of ending the engine (Maya #1196).
- **A setup again keeps the server's settings** (Maya #1089): the port the page moved to, the model management, the idle
  unload, the loop guard, the output limit fitted to the context, the thinking budget set on the dashboard and
  Inkling's Answers at once. A `--port`, `--host` or `--api-key` given to the setup still wins.
- **A request with no messages, or a message with no role, gets a 400** in plain words instead of a closed connection
  (Maya #1290).
- **The picture folders in the temp directory (`mantissa-vision-*`) are removed** when the server ends, and the ones
  earlier runs left behind are cleaned at start (Maya #1180).
- **Linux: a SIGTERM to the server started by `mantissa.py` ends it with 0**, not an abort.
- **A model loaded from the Models page after a long idle is no longer unloaded at once** (Maya #1527): the idle time
  counts from the load. A request that arrives while the model loads or reloads waits for it (up to 10 minutes)
  instead of a 503 that agents' clients and proxies such as LiteLLM gave up on. `MANTISSA_IDLE_UNLOAD_S` sets the idle
  unload for every model, for a switch to a config that does not say it; a config's own `"idle_unload_s"` still wins.
- **Inkling 2: the relative position bias at the edge of its reach in a verify window** (maya-inkling-mini #13): a
  window's earlier tokens lost it for up to T - 1 keys at the far edge, every 16 positions; the drafts' check now
  gives each token its own, as one token at a time does. The effect on answers was small.
- **Windows: a build after a second Visual Studio was installed links again** (Maya #1367): the CMake cache kept the
  first one's compiler while the headers and libraries came from the other (LNK1120: `__std_rotate`, ...). A cache
  made with another Visual Studio or MSVC version is now cleared before configuring.
- **Inkling 2: `tool_choice: "required"` with one tool offered calls it** (Maya #1171), as naming the tool does. With
  several tools Inkling can still answer in text: holding it to a call needs a logit bias, which its engine has not.

**A language correction for Qwen4, off by default.** Qwen4-35B-A3B mixes other languages' words into its answers (in
BF16 too, on every engine). The engine can apply yi-sudo's language correction (qwen4-langfix, Apache-2.0): it reads
from the model's own state which language is being written and lowers the scripts that language practically never
uses. `--setup --langfix` downloads its 30 MB file and turns it on. On the 8 GB laptop, with Chinese, Japanese and
Korean characters already blocked, it did not lower the errors in Italian answers and cost 8% of the speed, so it is
not on unless asked for.

**Tool calls: a `</parameter>` inside a value no longer cuts it.** Writing an XML file, or code that writes the tag,
through a tool call lost everything after it (the same bug as Qwen's own parser, Qwen/Qwen4-35B-A3B #72).

**`--setup --yes` downloads Qwen's updated MTP layer and the DFlash 2 drafter.** Before, `--yes` took every other
recommended answer but left these few GB out, as the model's own download (which still needs `--download-model`): the
MTP drafter was then built from the layer of before.

**A pack built again no longer changes another quant's pack that shares its files.** Where two packs held the same
file as a hard link, the setup wrote the new one through the link into both; such a file is now removed first and
written again for this pack alone.

**The n-gram table in Q8_0, as an option.** `--setup --ngram-table q8_0` downloads unsloth's Q8_0 copy of the 20B
n-gram table (21.8 GB on disk, much closer to the original than each quant's IQ4_NL one) and uses it. On the 8 GB
laptop it decoded as fast and agreed with llama.cpp as closely as the IQ4_NL one, so that one stays the default.

## 2.0.0 (2026-12-06)

**Mantissa for Windows is an app: it opens in a window of its own, with no model loaded.** The chat, the monitor and
the models open at once in Mantissa's window (`Mantissa.exe`, built with Tauri as Lumo is, on Microsoft Edge WebView2,
part of Windows 10 and 11) instead of a browser tab, with Mantissa's icon in the taskbar, on the Models page: choose the model and its engine settings there, and Load
loads it (or just write: the first message loads the one shown). Nothing takes the GPU until then. No console opens:
Mantissa, its engine and everything they start run with no window, their output in `mantissa-output.log`.
They end with the window, even when Mantissa.exe is ended from Task Manager; a Mantissa left running another way
(a console, an older version) makes the window say so, with Close the other Mantissa.

**GSQ-RCO IQ3_XXS is the setup's choice on a GPU under 10 GB, with 32 GB of RAM too.** On the 8 GB laptop (RTX 5070
Laptop, 32 GB) unsloth's UD-IQ4_XS, with its 16 GiB of experts, left 0.5 GB of RAM free with the app open: Windows
paged about 10 GB of the engine out, the CPU's expert rows fell to 8-37 GB/s and the decode to about 50 tok/s.
GSQ-RCO IQ3_XXS decodes as fast writing code and about 7% faster on structured output, with about 4 GB more RAM free
and 5 GB less to download. On a larger GPU the recommendation is never less than UD-IQ4_XS from 32 GB of RAM. A quant
already on the PC, or set up before, still comes first.

**Faster on the RTX 50 series, closer to Basalt.** On an RTX 5070 Laptop 8 GB (Qwen4 35B GSQ-RCO IQ3_XXS, DFlash 2,
basalt-bench's JSON prompt) the decode went from 120-125 to about 173 tokens a second (Basalt 0.7.1: 191), UD-IQ4_XS to
about 154. The CPU computes a layer's missing experts in one batch instead of three steps; a VRAM expert reads a weight
row once for all the window's tokens that chose it; the dense projections and the head run on int8 tensor cores (from
Basalt, credited in the README and LICENSE: answers can differ slightly from before); the share of missing experts
sent over PCIe is decided while generating, from the CPU's measured speed against the link's, and copied beside the
VRAM experts; the window size follows the median cost of each size; and the hyper-connection kernels take 4.5 ms a
window instead of 5.4, with the same bits. Other GPUs keep their own paths.

**One Mantissa in the Start menu.** The installer makes a single entry, Mantissa (and the desktop shortcut, if
chosen), and an update removes the Start menu folder of before, with its six entries. Setting up again and Mantissa's
folder are now in the window: Settings › About › This PC, **Set up again** (the model closes and the setup runs in the
window: this PC checked again, the model and its context chosen again) and **Open folder**. Uninstall from Windows'
Settings › Apps; the speed test and the PC check alone stay as `START-MANTISSA.bat --bench` and `--check`.

**The setup shows how far each part has come.** Every long part of the setup has its bar with a percentage, in
the window and in the terminal: the download, the model found on the PC being checked (by its bytes), the search on
the drives (the share of their folders read, 100% once all are), a copy from another drive, the pack's tensors, the MTP
drafter's experts, the sha256 check after a download, and the drafter's measuring (the model loading, the warm-up and
each answer, with each drafter).

**Inkling 2 Mini in Mantissa for Windows.** The setup asks which model first: Qwen4-35B-A3B (recommended) or Inkling 2
Mini, whose engine (`mantissa-ik2.exe`, from the RTX 30 series on) now comes with Mantissa-Setup.exe. Inkling's setup
is shorter: the context (up to 1M on any card; past what the GPU holds, about 128K under 24 GB and 336K on one, the
card says that a chat that long stops the model), the folder, the model found on the PC or
downloaded after asking (17.6 GB), its tokenizer, the config; it reads text only for now. A card too small for Qwen4 gets
Inkling without the question, an RTX 20 gets Qwen4. `--model inkling-2-mini` sets it up without asking.

**A new logo.** A 1, its decimal point and the digits after it, lower and fainter as they go: a number's mantissa.
It is the app's icon (the taskbar, the Start menu, the installer, the splash) and the tab's and home screen's, and it
heads the sidebar and the sign-in page. Its source is `assets/mantissa-logo.svg`.

**The thinking box keeps one height while the model thinks.** It grew and shrank with every step (from one line to
seven and back), and the chat jumped up and down with it. Now it is as tall all along, and the reasoning scrolls
inside it, following the last line; scroll up in it to read back, and it follows again once you are at the bottom.

**The thinking budget is 0 (no limit) by default**, in the setup's configs and in Settings; a value you saved stays.

**Switching models no longer waits for an answer nobody reads.** An answer the page lost (a reload, a closed window)
runs on in Mantissa until it ends, and it kept the Models page from switching or unloading: Unload said a request was
running, and a switch waited for it (an Inkling answer can think for half an hour). Switch and Unload now stop it, and
say so when one runs; the chat marks it stopped. The page also says when the model is not loaded or loading (it said
Ready), shows Unloading while it unloads, keeps watching a switch after a reload instead of offering it again, keeps
a model you unloaded unloaded after new engine settings, and names Inkling 2 Mini as such (it said Inkling-2).

**Downloads from the Models page are safer.** A switch, saved engine settings or Turbo during a download ended it
without a word: they wait for it now (the page says so). Cancel ends the downloads themselves too (they went on
writing the files). The folder being downloaded is no longer offered under files no model uses. Another Qwen4 quant
downloads with its pack and leaves the Qwen4 config as it is (it was rewritten, its engine settings and port reset,
even while it ran): Switch to this points it there. A model downloaded does not become the one the next start opens.
After the last byte the bar no longer stays at 100 % for minutes: it says what the setup does then, with its share
(Checking the files, Preparing the model, Finishing), and the quant shows as downloaded only once it is ready. The
progress counts the whole download, the vision tower too, so its size is the one the row shows.

**Block Chinese, Japanese and Korean characters, in the answer only.** Chat settings › Answers has a switch for it
(Qwen4: Inkling's engine does not apply it yet, and the switch is not shown there). The vocabulary's CJK tokens, and the
pieces of such characters, are banned from the model's choices through the engine's logit bias; with the thinking on,
only from the end of the reasoning on (`bias_after`, the template's `</think>`), so a model that reasons a stretch in
Chinese still does, and the answer is written without them. The model is told too (a line in the system message:
asked in Chinese with its thinking off, it began with a stray fragment once those tokens were banned). Apps get it as
`"block_cjk": true` in a request, or from the Chat settings shared with them. The Qwen4 engine now applies a
request's `logit_bias` (OpenAI's field), greedy too, at no cost in speed (the recorded greedy pick reads the bias),
and says so (`INFO logit_bias=1`).

**The chat holds on to its answers better.** Stop pressed right after sending (while a picture, a video or a PDF was
still being read) now stops the answer: it ran on for nobody. An answer taken back up after a reload keeps the text
written so far until the rest arrives (it was blanked, and lost when the answer had expired). A connection that goes
dead without an error is noticed within 45 seconds and reconnected, and an unreachable Mantissa says so in plain words.

**Drafting.** The speed calibration measures three answers of 256 tokens with each drafter (two in code) and keeps
DFlash 2 unless the MTP drafter is at least 5% faster, and the window says what it chose with both speeds. When it
keeps the MTP drafter, DFlash 2 stays one of Drafting's choices on the Models page (it was dropped from the config).

**Contexts up to 1M for Qwen4-35B-A3B.** The setup offers 512K and 1M besides 16K-256K (the model's own context is
1M), each with the VRAM and RAM its memory takes on this card; the recommendation still goes by the VRAM (64K on 8-14
GB). The dashboard's Context size goes up to 1M too.

**The first setup runs in the app's window, and asks everything on one card.** After the PC check, the model
(Qwen4-35B-A3B or Inkling 2 Mini), its quant (under 10 GB of VRAM, GSQ-RCO IQ3_XXS recommended), the context,
the folder the model goes to (typed or picked with Browse, the free space checked) and the speed test are on one card,
set to what fits the PC; Install starts the rest, which asks nothing more. A quant already on the PC (the models folder,
Hugging Face's or LM Studio's) says "On this PC" and comes chosen. After Install the setup looks for every quant on the
PC at once: the one chosen is used from where it is; when only others are there, it asks whether to use one of them or
download the one chosen; when none is, it asks before downloading: show the folder where you have it (any file name)
and it is used from there, or Download. The steps on the left are five (This PC, Choices, Download,
Preparing, Speed test), Inkling's four. In a large or maximised window the page stays in one column in the middle,
a little larger. The commands, the licenses and the rest stay in `mantissa-setup.log`. A failure says why
and what to do, with Try again and the log; closing the window stops the setup, and the next start continues where it
stopped. If Mantissa stops with an error later, the window says why with the end of its output instead of a console.
`START-MANTISSA.bat` run by hand keeps the setup's screen in the console.
The server's `--start-unloaded` does the same anywhere (the Windows app passes it; `MANTISSA_START_UNLOADED=0` loads
at the start as before); the first start after the setup still loads the model it just set up. Closing the window stops Mantissa (the request in progress answers first), as closing the console did; starting it
again from the Start menu while it runs brings the window to the front. A model switch keeps the window, an update
installs silently and opens it again. The window keeps its own settings and chats, so chats written in a browser
before stay in that browser. Your phone and other programs reach the server as before, and `START-MANTISSA.bat` run by
hand opens the page in the browser.

**The first answer after a start is as fast as the next ones.** An engine that had just loaded paid, during the first
answer, for what it does only once: on Qwen4 the CUDA kernels loaded on first use and the CUDA graph of each decode
window size captured the first time it came up (a 256-token story measured 50-53 tok/s on the first request against
54-55 once warm), and Inkling's expert cache started empty, every expert of the first prompt copied over PCIe. Now:

- **A warm-up answer at load.** Each time the model loads (at the server's start, or in the Windows app when it is
  chosen or the first message asks for it, after an idle unload, after a context change), the engine answers one short
  question (48 tokens, thinking off, the run's sampling) and the answer is thrown away: it is not in the Monitor, the
  history or the savings. Loading takes a second or two more. `MANTISSA_WARMUP=0`: off.
- **The expert cache starts where the last run ended.** The engine keeps the experts this PC's conversations used in
  `<config>.experts-learned.bin`, beside the run's config, after requests (at most every 30 s) and when it ends, and the
  next start fills the VRAM with them: on Qwen4 instead of the pack's general profile (`--expert-profile-learned`,
  what the adaptive tier learned: the experts in VRAM first, then by the routing it counted), on Inkling instead of an
  empty cache (`IK2_WARM` and the new `IK2_WARM_SAVE`, the counts the prompts' prefetch keeps; the fast paths stay on,
  unlike `IK2_POP_OUT`). A file another model wrote, or a damaged one, is ignored. `MANTISSA_LEARNED_EXPERTS=0`: off.

Measured on an RTX 5070 Laptop 8 GB, GSQ-RCO IQ3_XXS with DFlash 2, a 64K context, "Write a short story about a
lighthouse keeper." at temperature 1.0, 256 tokens, three fresh starts each: with the warm-up the first request
captures no decode window (5-6 before) and reads its prompt in 340-375 ms instead of 510-590, and decodes at 58.0 tok/s
on average instead of 52.7-54.3 (the runs vary by about 5 tok/s at temperature 1.0); loading takes 1.3 s more. Started
from the learned experts, the first request's expert cache hit rate is 90.2-90.9% instead of 84.5-86.9%.

- **Ctrl+C in the console no longer kills the engine with the server.** The engine runs in a process group of its
  own, so Ctrl+C / Ctrl+Break (and a terminal's SIGINT) reach the server only, which ends the engine with QUIT as it
  meant to: the engine wraps up and writes what it keeps at its end. Before, on Windows the engine died in the same
  second ("the engine did not end within 50 s: stopped") and the learned experts were saved only by the 30-second
  saves during requests.

**The dashboard in the Windows console has no more "?" in boxes.** START-MANTISSA.bat's window, outside Windows
Terminal, draws each character in its one font, and Consolas has no quadrants, eighth blocks, braille or check mark:
the throughput's big digits, its sparkline, the logo and the spinner came out as rows of "?". The screen now asks the
console's font (GDI) which of them it has and, where it lacks them, draws with the half blocks every console font has:
the digits as wide as before, the logo a column a pixel, the sparkline in three steps, the spinner as `|/-\`. Windows
Terminal, VS Code's terminal and Linux keep the drawing as it was.

**The Models page lists each model once, its quants under it.** Every quant was a row of its own, so Qwen4-35B-A3B
appeared twice (UD-IQ4_XS and UD-Q4_K_S) beside Inkling 2 Mini. Now Qwen4-35B-A3B and Inkling 2 Mini have a row each,
with their engine settings and actions as before, and under it a **Quantization** list: the quant the model runs
(ticked, *In use*), the ones downloaded here (*Switch to this*, the engine settings kept) and, folded away, the ones the
setup can download, GSQ-RCO IQ3_XXS included, each with its size and its own Download button and progress.
Inkling 2 Mini not set up yet is there too, with its size and Download, on a PC whose GPU runs it (an RTX 30 or
newer) and in Add a model; before, only a model set up could be seen.

- **The GPUs column said "0"**, the GPU's number. It is now **GPU** and names the card (RTX 5070 Laptop) when the PC has
  one, its number when it has several (GPU 0, GPU 0, 1), the full name and VRAM in its tooltip. A config that names no
  GPU (Inkling 2 Mini's showed a dash) says the GPU 0 the engine starts on.

**A request that asks for more tokens than the context has left gets an answer, not an error.** The server rejected
any request whose prompt plus max tokens exceeded the context, with "requests are never truncated": an agent that
asks for nearly the whole context on every call (Lumo asked 122,872 of 131,072 tokens) stopped as soon as its prompt
grew past a few thousand tokens. Now the max tokens is lowered to what the prompt leaves, as llama.cpp does, and the
answer ends with `length` if it reaches the end of the context. Only a prompt that leaves no room at all is still a
400 (`context_length_exceeded`, so clients compact), and the prompt is never cut. `"fit_max_tokens": false` in the
config, or `--no-fit-max-tokens`, rejects the overshoot as before.

**The sampling presets are each model's own, as its developer publishes them.** Settings › Chat defaults offered
Precise, Balanced (temperature 0.6) and Creative (min-p 0.05), none of them Qwen4's. Qwen4-35B-A3B now has the two sets
its card recommends: **Thinking** (temperature 1.0, top-p 0.95, top-k 20, its default) and **No thinking** (thinking Off,
temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5), and **Exact** (temperature 0, the same answer every time).
Inkling 2 Mini has **Recommended** (temperature 1.0, top-p 1.0: Thinking Machines publishes none, these are Unsloth's)
and Exact. Before the server named the model's defaults (the UI dev page's mock engine names none), the page showed
0.60 as "the model's default"; now the model's own 1.00.

- **The temperature's box at 0** said "0 · exact", wider than the box: it says 0.00, as the other values do.

**Qwen4 reads long prompts 5-10% faster.** On the streamed prompt path (chunks of 2,048 tokens or more), every expert
the GPU does not hold used to be copied from RAM into a slot of VRAM and then copied again, on the card, into the group
of experts MMQ multiplies at once: 2.1 s of a 32K-token prompt's 18 s on the 8 GB laptop. Now it is copied from RAM
straight to its place in the group, and only the experts already in VRAM are gathered. On an RTX 5070 Laptop with
UD-IQ4_XS: 16K tokens at 1,856 tok/s instead of 1,712, 32K at 1,904 instead of 1,757, 4K at about 1,430-1,500 instead
of 1,350. The prompt reads as well as before: over 256 positions of an 8K-token prompt the logits differ from the
old path's less than the old path's differ from themselves read in chunks of 4,096 instead of 6,144 (mean KL 0.011
against 0.015, the same top-1 on 96%), with the same next-token loss. `MANTISSA_PREFILL_DIRECT=0` goes back to the
old path, bit for bit; `MANTISSA_PREFILL_GROUP` (8-64, default 16) sets the experts per group.

- **`--prefill N` on the command line** where N's buffers do not fit beside the expert cache now reads in the largest
  halved chunk that fits, as the server already did. On 8 GB, `--prefill 8192` fell to chunks of 256 tokens with
  buffers of its own: 16K tokens at 420-450 tok/s instead of about 1,650.

**The setup finds a model you already have.** Before it downloads Qwen4-35B-A3B (any of its quants), it looks for its files on the PC as
Lumo looks for Inkling's: Hugging Face's cache (Unsloth Studio's too), LM Studio's models folders, then every drive -
Downloads, Desktop or any other folder - by the file's name or its exact size, leaving out Windows' and programs'
folders (a few minutes at most; `--no-search` skips it). What it finds is checked against the published sha256 and used
where it is: hard-linked into the model folder (one copy on the disk), linked to from another drive, or copied after a
yes. A file of the same name that is another upload of it is named, and the published one is downloaded. The DFlash 2 drafter
is looked for the same way before it is offered for download (another Mantissa's folder already had it: found on the
first test of the Windows installer).

- **`START-UI-DEV.bat`** (`./ui-dev.sh`) opens the app with the mock engine, to work on how it looks and behaves while
  the GPU does something else: no model, no GPU, on port 8090 beside Mantissa's 8095. It opens in a window of its own
  (WebView2 through pywebview; `--browser`, or no WebView2: the browser), and closing it stops the server;
  `Mantissa.exe --start START-UI-DEV.bat` shows it in Mantissa's own app window instead. The answers are the files in `serve/fixtures/ui_demo/` in turn (headings, lists, code, a table, a formula,
  a long reasoning, none at all); a change in `serve/web` shows at the next reload. It writes nothing outside its folder
  (its own `.venv-ui` and `.ui-dev-webview`, no config, no log).
- **`--import-model`** takes files as well as folders, several at once (Lumo passes the files it found), recognises
  Inkling 2 Mini (by its name and GGUF header: no revision of it is pinned) and Qwen's vision tower, and links the
  files instead of moving them: the app or folder they came from keeps them.
- **The Windows release of Inkling 2 Mini** (`START-MANTISSA-IK2.bat`) looks for the model in the same places before
  it downloads it, also where Lumo found it, and uses it where it is.
- **The Models page lists every Qwen4 quant downloaded here.** The setup keeps one config for Qwen4, so setting up
  another quant used to leave the one before as "files no model uses". Now a quant whose files are all there with its
  pack is a card with Switch to this: the Qwen4 config is pointed at its folder, every engine setting kept (the config
  before stays beside it, `.prev`). A quant folder that holds only its pack says which quant it is and that its model
  files are missing.
- **DFlash 2** (`--dflash2 DIR` in a Qwen4 config): its drafter's folder is no longer listed as files no model uses,
  the card's Draft says DFlash 2, Drafting offers DFlash 2, MTP or Off (switched off, it waits in the config to be
  switched on again), Turbo leaves it on, and a setup again keeps it.

**Inkling 2 Mini decodes ~8% faster on a Core Ultra.** On a hybrid CPU with cores outside its L3, plug and play now
gives the CPU lane the L3's cores less five (9 threads on a Core Ultra 9 285H, 7 before): 36.6 tok/s instead of 33.8 after a
5,500-token prompt on the 8 GB laptop (median of 3 runs each, alternated), the same tokens, the PC as responsive. `--threads N` still wins. The Inkling guide also says
why its drafter and the smaller quants don't help on 8 GB.

**Qwen4-35B-A3B in any of unsloth's Q3 and Q4 GGUFs.** Besides UD-Q4_K_S, the setup now offers UD-IQ3_XXS, UD-IQ3_S,
UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_M and UD-Q4_K_XL: 28.7 to 36.2 GB, with 13.2 to 19.9 GiB of experts in RAM
([docs/MODELS.md](docs/MODELS.md#qwen4-35b-a3b)).

- **The setup asks which one**, and recommends the largest whose experts leave about 13 GiB of the RAM free, less
  the experts a GPU larger than 8 GB caches in VRAM (8 GB + 32 GB: UD-Q4_K_S, as before; 6 GB + 32 GB: UD-IQ4_XS;
  16 GB + 32 GB: UD-Q4_K_XL; 24 GB of RAM or less: UD-IQ3_XXS). `--qwen-quant` or `--model` names one without asking
  (`qwen4-35b-iq3_xxs` ... `qwen4-35b-q4_k_xl`; `qwen4-35b` is still UD-Q4_K_S). The Models page lists all eight.
- **The n-gram table is downloaded once:** it is the same 11.5 GB file in every quant, so a second quant hard-links
  it from the first one's folder and downloads only its own weights.
- **The engine** reads a token embedding stored in Q5_K (UD-IQ3_S, UD-IQ4_XS and UD-Q4_K_M), as well as Q4_K, Q6_K
  and Q8_0 (`embed_supported()`; test: `embed_kquant_parity`). Every other tensor type in these files already had a
  kernel; [bench/qwen4-quants.md](bench/qwen4-quants.md) lists them layer by layer.
- Only UD-Q4_K_S is measured so far; the others' speeds come next.

**ISTA-DASLab's GSQ-RCO IQ3_XXS of Qwen4-35B-A3B, the setup's choice on 8 GB with less than 32 GB of RAM.** On a GPU
under 10 GB the setup recommends it under 32 GB of RAM (from 32 GB, UD-IQ4_XS: above) (`qwen4-35b-gsq-iq3_xxs`, first in its menu and on the Models page) instead of UD-IQ4_XS. On the 8 GB laptop
with DFlash 2 it decodes as fast (58.7-69.9 tok/s on mixed prompts, 87.6 on code, against 56.3-68.4 and 84.4), reads
prompts 9-15% faster and leaves 4 GB more RAM free: its experts take 11.3 GiB against 16.2, and 3,053 of them fit the
VRAM cache against 1,780. Its first file is 15.5 GB; the second is unsloth's n-gram table. The engine now reads a BF16
token embedding, and uploads BF16 `attn_k` / `attn_v` as Q8_0, byte for byte the blocks llama.cpp makes from them
(`bf16_q8_0_test`). An install already set up keeps its quant ([docs/MODELS.md](docs/MODELS.md#qwen4-35b-a3b)).

**The project is now Mantissa.** Every name with "maya" in it is renamed: `./mantissa.sh` and `START-MANTISSA.bat`
(`mantissa.py`), the engines `mantissa` (Qwen4) and `mantissa-ik2` (Inkling), the image encoder `mantissa-vision`,
the settings `MANTISSA_*`, the configs `mantissa-<model>.json`. The old names still work for now, so nothing has to
change on update:

- `serve/server.py --engine maya` still works. The old launchers `./maya.sh`, `START-MAYA.bat` and `maya.py` are gone:
  use `./mantissa.sh`, `START-MANTISSA.bat` and `mantissa.py`.
- A `MAYA_X` setting (environment, a config's `"env"`, `cmake -DMAYA_X=...`) counts as `MANTISSA_X` when that one is
  not set.
- A config from before (`maya-<model>.json`) is still found, and one that names `build/maya` or `build/maya-ik2`
  runs the renamed engine once it is built. The first start after updating builds the engine again (its name changed).
- Models in `Maya-data/models` stay where they are; the dashboard keeps its chats and settings from before.

**Mantissa for Windows: one installer.** Every release now has `Mantissa-Setup.exe`: Qwen4-35B-A3B's engine and the
image encoder already compiled (RTX 20, 30, 40 and 50 series), a Python of its own, and "Mantissa" in the Start menu.
No CUDA toolkit, Visual Studio, Python or Git to install, only the NVIDIA driver 580 or newer. The first start runs the
usual setup without the build (the PC, the context, the model found on the PC or downloaded after asking, its pack),
then the chat opens in the browser; a second start while it runs just opens the page. The release holds that file
alone. `mantissa.py` treats an engine whose `build/MANTISSA-BUILD.json` says `"prebuilt"` as installed:
it asks for no toolkit, compiler or CMake and never compiles. New versions install from the page: a note in the bottom right corner
says one is out, and Update downloads its installer (checked against its sha256), closes Mantissa, installs it with no
window and opens Mantissa again; the page reloads by itself.

The engine now holds only what runs here: Inkling (Inkling 2 Mini and Inkling-2-Small, on `mantissa-ik2`) and
Qwen4-35B-A3B (on `mantissa`, with its 2-bit MTP drafter).

- **Removed:** the engines, setup paths, tools, tests and docs of GLM-5.3 and GLM-5.3-Flash, DeepSeek-V4.1-Flash,
  MiniMax-M3.1-Flash, Hy4-Flash and Qwen3.8-Flash-Next (CYBER-FROST and UD-IQ2_XS); the AMD (HIP), Apple (Metal) and
  EXL3 paths; the Docker recipe and the old quant toolchains.
- **The setup** sets up Qwen4-35B-A3B on NVIDIA GPUs from Volta on; `--backend` is gone (CUDA only).
- **The Qwen4 pack** is built again on the first start after updating (a few minutes): its tools changed. The expert
  profile is now written for the model's own 40 x 256 layout.
- **`--bench`** reads its prompts from the rewritten docs, so its prompt-reading numbers are not comparable with
  an earlier version's.
- **Docs** are rewritten for the two models: [docs/MODELS.md](docs/MODELS.md), [docs/SETUP.md](docs/SETUP.md),
  [docs/SETTINGS.md](docs/SETTINGS.md).

Qwen4-35B-A3B on smaller cards:

- **The setup chooses by the card's VRAM** the context (32K under 7 GiB, 64K up to 14.5 GiB, 128K above), the VRAM
  kept free (`--vram-reserve-mib`: 900 MiB on 6 GB cards, 1200 above) and the prompt chunk (`--prefill auto` up to
  12 GB: on 8 GB an 8192-token prompt read 27-31% faster than in chunks of 2048; 2048 from 16 GB, not measured). A config from before with the old default reserve 1200 gets the new one; a reserve set by hand stays.
  `--vram-reserve-mib` on the command line is now applied (it was read and ignored).
- **A GPU under 5.5 GiB:** the setup stops before anything is built and points to Inkling 2 Mini. Qwen4 does not
  start there (an 8 GB card acting as a 4 GB one: its fixed weights took the VRAM, the head found none).
- **The engine on a small card:** the server's prompt chunk is halved until its buffers fit the free VRAM (the start
  failed before), and so is `generate`'s, no bigger than the prompt (a 300-token prompt with a cache too small to
  lend stopped with "device buffers ... do not fit"); with no expert cache the adaptive tier stays off (it crashed) and the prompt path no longer asks
  for 1.5 GiB. When the weights do not fit, the message says how much VRAM was free.
  After a prompt that ran out of VRAM the next conversation no longer stops the engine (CUDA's error from the failed
  allocation was left set; the engine's exit then hung, 34 minutes in a field test).
- **A small expert cache lends the prompt more:** it keeps an eighth of its slots (at most 128, as before) and
  `--prefill auto` also tries chunks of 768 and 1536. A 6 GB card (318 slots) read prompts in chunks of 512 at
  491-523 tok/s; now in chunks of 1024 at 784-817 (measured on 8 GB acting as 6). 8 GB and up choose as before.
- **`tools/tier_bench.py`** measures the 8 and 6 GB rows (or any other) on one 8 GB card (`MANTISSA_BALLAST_MIB` holds the rest
  of the VRAM), and with `--ram-gib 16` in a 16 GB PC.

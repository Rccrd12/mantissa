# Qwen4-35B-A3B: the four Drafting settings, side by side

The protocol for the README's drafting chart: decode speed with each of the app's Drafting settings, on the same
laptop, quant and engine, the settings interleaved.

| Setting | What the engine runs (as `serve/models.py` writes it) | Bench arm |
|---|---|---|
| **Auto** (the default when both drafters are on the PC) | DFlash 2 and the MTP drafter, each round drafted by the one paying on the text (`--draft-switch`, `--spec 8`, the MTP's rounds at 3 with min-p 0.3) | `auto` |
| **DFlash 2** | the block drafter alone, windows up to 8 (`--dflash2`, `--spec 8`) | `df` |
| **MTP** | the MTP drafter from Qwen's updated layer, 2 drafts a round when likely (`--spec 3 --spec-min-p 0.3`) | `mtp3p` |
| **Off** | the MTP drafter loaded, its windows capped at 1 token (`--mtp-max-t 1`) | `off` |

The prompts, each with every setting in turn, five cycles (medians):

| Prompt | What | Length, sampling |
|---|---|---|
| `code` | a Python LRU cache class with tests | 384 tokens, greedy |
| `chat` | a weekend in Florence | 384 tokens, greedy |
| `math` | two trains, step by step | 384 tokens, greedy |
| `bconv`, `bprose` | basalt-bench's conversation and prose prompts (`bench/basalt-fixtures`) | up to 1,200 tokens, temperature 0.6, top-p 0.95, top-k 20, seed 1 |
| `bstruct` | basalt-bench's structured output (JSON) | up to 8,192 tokens, greedy |

Thinking is off in the three chat prompts (Qwen4's own template, as the server writes `reasoning_effort: none`).
Each run is the CLI (`mantissa generate`) with the setup config's settings, its drafting replaced by the arm's: a new
process each time, so no run inherits another's expert cache.

## Running it

On the laptop, with the engine built from the commit being measured (record it) and Mantissa's app closed: one
measurement at a time on the GPU, and the RAM watched (the expert cache and the experts in RAM are the setup's).

```
python tools\dflash2_bench.py --exe build\mantissa.exe --config <the setup's mantissa-qwen4-35b.json> ^
    --mtp <pack>\mtp --dflash2 <models>\<the DFlash 2 folder> ^
    --arms auto,df,mtp3p,off --prompts code,chat,math,bconv,bprose,bstruct --cycles 5 --out drafting-modes
python tools\draft_modes_chart.py drafting-modes\results.json --engine "Mantissa <version> (<commit>)" --date <date>
```

`--config` gives the engine its settings (the setup's quant: GSQ-RCO IQ3_XXS on 8 GB) and the tokenizer; the pack's
`mtp` folder and the DFlash 2 folder are the ones the config names. 120 runs, about 70 minutes: most of it is loading the
model, and `bstruct` writes up to 8,192 tokens. The chart is written to `assets/qwen4-drafting-modes.svg`; the
per-run logs, the drafters' acceptance and the window sizes are in `drafting-modes\`.

## The results

2026-12-10, Mantissa 2.0.1 (`763dc40`), the RTX 5070 Laptop 8 GB with 32 GB of RAM, no other GPU process and 16.8-20.4 GB
of RAM free before each run. 120 runs, none failed. Medians of 5 in tok/s, the five runs in their order:

| Prompt | Auto | MTP | DFlash 2 | Off |
|---|---:|---:|---:|---:|
| `code` | 89.6 (87.4/89.6/91.1/91.8/78.5) | **94.2** (81.7/94.2/94.7/94.2/91.5) | 88.3 (70.4/87.4/96.3/94.1/88.3) | 57.7 (48.5/57.7/56.1/58.4/59.8) |
| `chat` | 71.4 (64.7/63.8/72.3/71.4/74.7) | **74.9** (69.5/63.3/74.9/75.4/78.5) | 67.0 (61.2/71.2/63.5/67.0/71.9) | 55.5 (54.4/53.6/55.5/57.5/60.4) |
| `math` | 99.7 (87.7/102.7/98.8/99.7/106.2) | 93.8 (83.4/93.8/82.8/94.3/102.8) | **106.0** (95.8/106.0/103.0/107.2/109.0) | 58.9 (57.8/58.7/58.9/59.2/62.6) |
| `bconv` | 78.7 (78.7/82.2/78.2/78.5/86.6) | 78.4 (77.7/75.5/78.4/80.0/83.1) | **86.9** (82.2/92.5/89.9/83.9/86.9) | 56.7 (56.7/55.3/56.6/56.8/59.9) |
| `bprose` | 81.2 (82.7/78.2/78.6/81.2/86.6) | **83.7** (76.1/84.8/83.7/83.1/93.0) | 75.2 (75.2/68.5/72.7/76.0/79.9) | 59.9 (60.2/59.8/59.9/59.5/63.7) |
| `bstruct` | 165.2 (161.9/170.7/165.2/164.8/185.2) | 111.1 (114.8/110.8/111.1/111.0/119.4) | **173.1** (171.1/174.4/170.9/173.1/189.2) | 99.5 (99.5/96.9/98.3/102.4/105.3) |
| **Mean** | 97.6 | 89.3 | **99.4** | 64.7 |
| **Worst prompt against its best** | 9% (`bconv`) | 36% (`bstruct`) | 11% (`chat`) | 44% (`math`) |

* Each cycle against the medians: 0.95, 0.99, 0.99, 1.01, 1.05. The PC sped up during the run; the settings alternate,
  so they sped up alike, and the absolute numbers are uncertain by about 5%.
* `bstruct` wrote the same output in every run: 7,630 tokens with DFlash 2 alone, 7,230 with the others. In `bprose`
  the MTP drafter reached the 1,200-token limit every time, the others stopped between 885 and 1,199.
* Peak VRAM 6,680 MiB, the least free RAM 3.6 GB.
* A first run on 2026-12-09, 3 cycles, probably with a virtual machine running on the PC, gave means of 92.1 (Auto), 85.2 (MTP), 92.8
  (DFlash 2) and 61.5 (Off): the same order, every median the same or lower by up to 13.6 tok/s.

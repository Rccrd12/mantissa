# Qwen4-35B-A3B: the four Drafting settings, side by side

The protocol for the [Qwen4 guide's](../docs/models/qwen4-35b-a3b.md#drafting) drafting chart: decode speed with each of the app's Drafting settings, on the same
laptop, quant and engine, the settings interleaved.

| Setting | What the engine runs (as `serve/models.py` writes it) | Bench arm |
|---|---|---|
| **Auto** | DFlash 2 and the MTP drafter, each round drafted by the faster one on text as predictable as this (`--draft-switch`, `--spec 8`, the MTP's rounds up to 3 with min-p 0.5) | `auto` |
| **DFlash 2** (the default from 2026-12-11 to 2026-12-23) | the block drafter alone, windows up to 8 (`--dflash2`, `--spec 8`) | `df` |
| **MTP** (the default since 2026-12-24) | the MTP drafter from Qwen's updated layer, as many drafts a round as pay, up to 7 (`--spec 8`; 2 when likely, `--spec 3 --spec-min-p 0.3`, until 2026-12-23) | `mtp3p` |
| **Off** | the MTP drafter loaded, its windows capped at 1 token (`--mtp-max-t 1`) | `off` |

The prompts, each with every setting in turn, three cycles (medians):

| Prompt | What | Length, sampling |
|---|---|---|
| `code` | a Python LRU cache class with tests | 384 tokens, greedy |
| `chat` | a weekend in Florence | 384 tokens, greedy |
| `math` | two trains, step by step | 384 tokens, greedy |
| `bconv`, `bprose` | basalt-bench's conversation and prose prompts (`bench/basalt-fixtures`) | up to 1,200 tokens, temperature 0.6, top-p 0.95, top-k 20, seed 1 |
| `bstruct` | basalt-bench's structured output (JSON) | up to 8,192 tokens, greedy |

Thinking is off in the three chat prompts (Qwen4's own template, as the server writes `reasoning_effort: none`).
Every setting runs as the app runs it: through the server (`serve/server.py`), with a config written by
`serve/models.py` as the Models page writes it, and every start warm: the server answers a short question at load, and
the expert cache starts from the experts the setting's last runs used (`<config>.warm-<arm>.experts-learned.bin`).
Each setting is primed first by a start of its own on three other questions; a start whose log lacks either warm-start
line is left out and reported.

## Running it

On the laptop, with the engine built from the commit being measured (record it) and Mantissa's app closed: one
measurement at a time on the GPU, and the RAM watched (the expert cache and the experts in RAM are the setup's).

```
python tools\draft_modes_warm.py --config <the setup's mantissa-qwen4-35b.json> --out drafting-warm --cycles 3
```

`--config` is the setup's config with Drafting Auto and both drafters (the setup's quant: GSQ-RCO IQ3_XXS on 8 GB);
its `exe` is the engine measured. 4 priming starts and 12 measured ones, about 25 minutes: most of it is loading the
model, and `bstruct` writes up to 8,192 tokens. `drafting-warm\results.json` holds every run, `meta.json` the arms and
any cold start, and each start's server log is beside them.

## The results

2026-12-24, `6c480a1` (after 2.1.0: the expert cache starting from the prompt's experts, the MTP's rounds sized by the
engine, Auto's rule below), the same config, laptop and protocol, a 64K context with the NVFP4 KV cache. The MTP ran with
`--spec 9`, whose rounds are the same as the app's 8. 20 starts, every one warm, none failed; a fifth arm, the MTP held to 4
drafts a round, took turns with them. Medians of 3 in tok/s, the three runs in their order:

| Prompt | Auto | MTP | DFlash 2 | Off | MTP, up to 4 drafts |
|---|---:|---:|---:|---:|---:|
| `code` | 113.9 (113.6/113.9/117.4) | **122.0** (117.2/122.0/123.8) | 119.3 (122.0/119.3/119.2) | 61.9 (61.2/62.4/61.9) | 115.4 |
| `chat` | 81.3 (81.3/85.3/77.6) | **84.8** (86.8/84.8/84.1) | 75.3 (75.3/77.5/75.3) | 63.6 (63.6/63.0/64.0) | 85.4 |
| `math` | 132.3 (127.0/132.3/137.3) | 116.9 (116.9/116.2/123.4) | **137.2** (137.2/138.0/130.8) | 63.9 (64.3/62.7/63.9) | 125.9 |
| `bconv` | 94.9 (94.9/86.7/96.4) | 91.6 (88.6/91.6/93.1) | **95.3** (96.8/95.3/88.7) | 64.7 (64.7/61.1/64.8) | 90.9 |
| `bprose` | 82.0 (89.8/81.8/82.0) | **87.4** (86.7/87.4/88.6) | 80.9 (80.9/78.5/82.2) | 66.2 (65.2/66.2/67.2) | 87.9 |
| `bstruct` | 187.8 (193.9/184.5/187.8) | 178.7 (181.2/177.4/178.7) | **196.2** (196.2/196.2/183.7) | 91.4 (97.4/91.4/88.3) | 159.4 |
| **Mean** | 115.4 | 113.6 | **117.4** | 68.6 | 110.8 |
| **Worst prompt against its best** | 6.6% (`code`) | 15% (`math`) | 11% (`chat`) | 53% (`math`) | |

Since 2026-12-12 the MTP is 22% faster on average, Auto 11% and DFlash 2 10%. The three are now within 3% of each other:
what they differ in is the text.

### Eight more prompts, with llama.cpp beside them

2026-12-24, `6c480a1`, a 32K context, 300 greedy tokens, 3 rounds with the arms taking turns, each a new start of the
engine. llama.cpp b13654 with its own expert cache (`--moe-cache-fit`), the CPU share it does best with (0) and no MTP, which
slows it on average; and as it comes, with the model and the context alone. Medians in tok/s:

| Prompt | MTP | Auto | DFlash 2 | llama.cpp, tuned | llama.cpp as it comes |
|---|---:|---:|---:|---:|---:|
| Code | 108.9 | 105.8 | **111.4** | 62.4 | 30.6 |
| Prose, in Italian | **71.8** | 69.8 | 61.9 | 65.0 | 31.4 |
| Chat | **85.3** | 81.1 | 79.0 | 63.8 | 32.0 |
| A story | 72.4 | **72.9** | 69.8 | 65.3 | 31.4 |
| JSON | **114.6** | 111.5 | 108.3 | 64.1 | 31.2 |
| Maths | 110.3 | 108.2 | **117.3** | 63.5 | 31.3 |
| After a 6,300-token prompt | **95.9** | 91.1 | 89.1 | 60.5 | 31.8 |
| Prose, then code, then JSON | **83.0** | 78.0 | 82.7 | 63.7 | 31.8 |
| **Mean** | **92.8** | 89.8 | 89.9 | 63.5 | 31.4 |
| Reading the 6,300 tokens | 2,442 | 2,365 | 2,393 | 1,179 | 535 |
| Most VRAM used, MB | 6,334 | 6,376 | 6,310 | 7,308 | 6,196 |

Over the fourteen prompts of the two tables the MTP has the best geometric mean, 99 tok/s against 97 with the others. It is
the default from here on: level on average, and ahead where Qwen writes slowest, prose and chat.

### 2026-12-12

2026-12-12, Mantissa 2.0.2 dev (`86d3670`, main after #135), the same config, laptop and protocol. 16 starts, every one
warm, none failed. Medians of 3 in tok/s, the three runs in their order:

| Prompt | Auto | MTP | DFlash 2 | Off |
|---|---:|---:|---:|---:|
| `code` | 93.2 (92.3/93.2/97.1) | 95.9 (104.8/87.8/95.9) | **100.2** (107.2/88.3/100.2) | 59.0 (61.7/59.0/58.7) |
| `chat` | **75.9** (75.9/72.9/76.3) | 74.8 (72.4/74.8/77.2) | 70.5 (70.5/71.8/69.8) | 60.8 (60.2/61.3/60.8) |
| `math` | 117.8 (121.8/103.7/117.8) | 101.6 (101.6/105.8/101.0) | **128.3** (133.4/126.1/128.3) | 63.3 (63.3/64.6/59.7) |
| `bconv` | 83.2 (83.2/82.4/86.8) | 88.0 (88.0/89.0/87.5) | **88.2** (88.2/85.3/88.6) | 62.2 (61.6/62.2/62.2) |
| `bprose` | 80.2 (82.7/80.2/79.4) | **83.6** (83.6/84.9/76.4) | 76.6 (77.9/74.8/76.6) | 64.0 (63.6/64.6/64.0) |
| `bstruct` | 174.5 (175.3/168.2/174.5) | 115.2 (115.2/119.8/113.4) | **178.4** (179.5/174.7/178.4) | 96.8 (97.0/96.8/96.4) |
| **Mean** | 104.1 | 93.2 | **107.0** | 67.7 |
| **Worst prompt against its best** | 8.2% (`math`) | 35% (`bstruct`) | 8.4% (`bprose`) | 51% (`math`) |

Every setting is level with 2026-12-10 or a little faster; DFlash 2 still has the best mean. Auto on `code` went from
85.7 to 93.2. DFlash 2's `code` runs spread from 88 to 107 this time.

### 2026-12-10

2026-12-10, Mantissa 2.0.2 dev (`21de05a`: 2.0.1 with the prompt work of #130), the setup's config with its NVFP4 KV
cache, the RTX 5070 Laptop 8 GB with 32 GB of RAM, no other GPU process. 16 starts, every one warm, none failed.
Medians of 3 in tok/s, the three runs in their order:

| Prompt | Auto | MTP | DFlash 2 | Off |
|---|---:|---:|---:|---:|
| `code` | 85.7 (83.9/85.7/93.8) | 95.3 (96.3/93.9/95.3) | **104.2** (105.1/104.2/102.2) | 60.0 (60.8/58.4/60.0) |
| `chat` | 72.8 (71.6/72.8/76.3) | **75.6** (76.6/75.6/73.4) | 68.7 (69.0/68.4/68.7) | 57.8 (57.2/57.8/58.0) |
| `math` | 119.9 (119.9/114.3/124.3) | 101.2 (103.4/98.2/101.2) | **129.5** (123.8/133.0/129.5) | 62.2 (62.2/61.8/62.2) |
| `bconv` | 84.6 (85.7/82.9/84.6) | 85.1 (86.2/84.6/85.1) | **85.5** (88.5/85.5/77.5) | 60.8 (60.4/60.8/62.0) |
| `bprose` | 77.2 (76.5/77.2/79.4) | **83.2** (83.6/83.2/82.1) | 75.2 (77.1/75.2/73.2) | 61.3 (61.3/61.5/61.1) |
| `bstruct` | 169.4 (159.2/174.7/169.4) | 113.5 (113.0/113.5/120.7) | **177.9** (177.8/180.3/177.9) | 99.9 (100.6/99.0/99.9) |
| **Mean** | 101.6 | 92.3 | **106.8** | 67.0 |
| **Worst prompt against its best** | 18% (`code`) | 36% (`bstruct`) | 10% (`bprose`) | 52% (`math`) |

* On `code` Auto stays below both drafters alone in every run: 83.9–93.8 against 93.9–96.3 (MTP) and 102.2–105.1
  (DFlash 2).

An earlier run (2026-12-09 and 2026-12-10, `tools/dflash2_bench.py`) ran each answer as a new CLI process, so none of
its starts was warm; it is not shown.

## How Auto chooses (2026-12-24)

Nine prompts, 700 tokens each at temperature 0, answered twice by each drafter alone on the 8 GB laptop
(`MANTISSA_WINDOW_TRACE=1`: every round's size, how many guesses held and its time), then replayed under each rule: at
every step the rule says who drafts, and the round comes from that drafter's trace at the same place in the answer. What a
rule loses against the better drafter alone, prompt by prompt, on average:

| Rule | First 200 tokens | First 700 |
|---|---:|---:|
| The MTP alone | 2.4% | 3.3% |
| DFlash 2 alone | 5.7% | 6.4% |
| Auto of 2.1.0, by the two drafters' rates in the answer | 4.6% | 4.3% |
| **Auto now**, by how predictable the text is | **1.5%** | **2.4%** |
| Auto now, where DFlash 2's rounds take 25% more time | 3.7% | 2.8% |

The table the engine carries (`include/strata/spec/draft_switch.hpp`), tokens a second by the share of the last guesses
that held; the replay above leaves out of it the prompt being replayed:

| Guesses held | under 35% | 50% | 65% | 75% | 85% | 95% |
|---|---:|---:|---:|---:|---:|---:|
| MTP | 76–79 | 79 | 83 | 96 | 104 | 107 |
| DFlash 2 | 59–69 | 73 | 84 | 104 | 120 | 130 |

Correcting the table by what each drafter wrote does worse than the table alone (4.8% and 5.8%): a drafter is chosen where
its text looks best, so it always writes a little less than expected. The rounds' times have no such bias.

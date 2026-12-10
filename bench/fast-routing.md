# Fast routing: measured, and left out

Fast routing left out the light experts of a token's tail when they were missing from VRAM, so the CPU and the PCIe
share computed fewer. It was the first option of the Qwen4 engine to change the answers on purpose, so it was measured
on both sides before reaching the app, with these outcomes in mind:

* **as the default** if the answers barely moved (the thresholds below);
* **as an option in Settings, with a warning on quality**, if they moved more but the speed was worth it;
* **not at all** if they moved visibly.

**The result: not at all.** Warm, it gave no measurable speed (tail -2.4%, mass +2.4%, both inside the ±5% noise)
and it moved the answers (0.015-0.053 nats from Mantissa's own). The engine code was removed again; this page keeps
the protocol and every number. The cross-layer VRAM tier measured in the same session was removed too (slower).
Measured on 2026-12-10 on the RTX 5070 Laptop 8 GB, 32 GB RAM, the setup's GSQ-RCO IQ3_XXS, the build of commit
fb84c76 (main e071577 plus the option).

## The arms

The option was `--fast-routing` / `MANTISSA_FAST_ROUTING`:

| Arm | `MANTISSA_FAST_ROUTING` | What it leaves out |
|---|---|---|
| `off` | unset | nothing: Mantissa as it is |
| `tail` | `tail` | the 7th and 8th experts of a token under 4% of its weight, when missing from VRAM; the kept weights scaled back to a sum of 1 |
| `tailraw` | `tail/renorm=0` | the same, the kept weights as the router gave them |
| `mass` | `mass` | from the 5th expert on, the missing ones once the experts above hold 90% of the weight (a dynamic top-k) |

An expert another token of the same window needs is computed anyway, and an expert in VRAM always runs: both cost
almost nothing, so leaving them out would lose quality for no speed. The prompt's batched chunks are not affected.

## Quality: the KLD

`tools/kld_vs_llama.py` ([bench/kld.md](kld.md)) with one more Mantissa run per arm, on the setup's GSQ-RCO IQ3_XXS:

```
python tools\kld_vs_llama.py --gguf <models>\Qwen4-35B-A3B-...-00001-of-00002.gguf --dump build-kld\bin\Release\llm_logits_dump.exe ^
    --segments wiki,it,code --no-llama-q4 --out kld-fast ^
    --arm tail:MANTISSA_FAST_ROUTING=tail --arm tailraw:MANTISSA_FAST_ROUTING=tail/renorm=0 --arm mass:MANTISSA_FAST_ROUTING=mass
```

Five runs per text (llama.cpp F16 as the reference, Mantissa, the three arms), about 40 minutes on the laptop. Each
text is read 0-4K through the prompt path and 4K-8K through the decode path, where Fast routing acts; the report gives
the two apart. What to read, for each arm:

* **against `mantissa`, decode path:** how far the arm is from Mantissa's own answers. The prompt path must be 0
  there (a check that the arm changes nothing else).
* **against `ref`, decode path:** next to `mantissa` against `ref` (0.0268 nats in all on 2026-12-09): what it adds to
  the quantization's own distance.
* **the 99th percentile and the largest KLDs:** rare positions that break show there and not in the mean.

The thresholds (bench/kld.md: under ~0.005 nats is not noticeable in use, 0.01-0.05 is a good 4-bit quant's distance
from BF16):

| Against `mantissa`, decode path | And | Then |
|---|---|---|
| mean ≤ 0.005 nats | same top-1 ≥ 98%, against `ref` within ~10% of `mantissa`'s | the default can be on |
| mean 0.005-0.03 | | an option in Settings, with a warning |
| mean > 0.03, or a 99th percentile over 0.5 | | dropped |

## Speed

Every speed is measured warm, as the app runs: the server's warm-up answer first, and the VRAM starting from the
experts the app learned (`<config>.experts-learned.bin`). `tools/ab_engine.py` starts the engine as the server does
(`--serve`, the server's arguments and environment) and answers the warm-up before its five greedy prompts. One copy of
the setup's config per arm, the arm's variable in its `"env"`, and before every run a fresh copy of the app's
`experts-learned.bin` beside that config, so each run starts from the same learned state (the engine writes its own
copy after the answers, never the app's):

```
python tools\ab_engine.py --config fast\off.json  --exe build\mantissa.exe --out fast\off1.json
python tools\ab_engine.py --config fast\tail.json --exe build\mantissa.exe --out fast\tail1.json
... off, tail, off, tail (then the same with mass.json)
python tools\ab_engine.py --compare fast\off1.json fast\tail1.json fast\off2.json fast\tail2.json fast\off3.json fast\tail3.json
```

The decode speed of each arm against `off` is the gain; the engine's log has `Fast routing left out` per answer: how
many experts a layer window left out next to the ones the CPU still served. Greedy answers writing other tokens is
expected. (`tools/dflash2_bench.py --ab MANTISSA_FAST_ROUTING=tail` measures the same thing cold, a new process per
prompt with no warm-up: not the numbers to publish.)

The KLD runs warm too: `MANTISSA_EXPERT_PROFILE_LEARNED` in the config copy's `"env"`, pointing at a copy of the app's
`experts-learned.bin`, so the VRAM tier (and so which experts are missing and can be left out) starts as in the app.

## Lossless, in the same session

Three measurements that decide the lossless work after Fast routing, on the same laptop and file:

Warm as above, each a config copy with the variable in its `"env"`:

1. **Is a pinned staging ring worth building?** `MANTISSA_PIN_LIMIT_GB=6`: CUDA registers 6 GB of the experts as
   with Low memory, without giving any back. If decode is the same, the experts outside the registration lose nothing
   and the ring is not needed. Also on UD-IQ4_XS (16.2 GiB of experts, more than the 40% Windows lets CUDA register).
2. **Where the misses are, and the VRAM tier across layers.** One run with `MANTISSA_LAYER_STATS=1` (each layer's
   share of experts from VRAM, the CPU and PCIe), then `MANTISSA_ADAPT_CROSS=1` against off: the adaptive tier moving slots
   between layers.
3. **The CPU's experts: compute or memory?** The `pool multi` line's GB/s against the RAM's read speed
   (`tools/hw_bandwidth.cu`). SETTINGS.md already gives 18-21 GB/s for IQ3_XXS's rows against 43-46 for UD-IQ4_XS's
   on this laptop: the IQ3_XXS kernels are limited by their own arithmetic, not by the RAM, which is where a layout
   repacked for the CPU (or a faster IQ3_XXS kernel) could pay.

## Results

Every run warm: the warm-up answer, and the app's `experts-learned.bin` copied beside the config before each run.

**Parity with Fast routing off.** With the VRAM tier frozen (`--adapt-swaps 0`, no drafting) main and the build wrote
the same tokens on 5 answers of 5, and main agreed with itself; 35.4 against 36.1 tok/s. Without a frozen tier main
already wrote different text from one start to the next (the adaptive tier swaps by timing).

**Quality: KLD against Mantissa off, decode path** (the prompt path was 0 for every arm; a control arm, Mantissa
started a second time, measured 0.00000):

| Warm | wiki | Italian | code |
|---|---:|---:|---:|
| tail | 0.016 | 0.015 | 0.016 |
| tailraw | 0.015 | 0.015 | 0.016 |
| mass | 0.024 | 0.053 | 0.023 |

* Same top-1: 94-96% for tail, 91-94% for mass. 99th percentile: tail 0.13-0.19, mass 0.19-0.69. Perplexity -2.5% to +1%.
* Cold the numbers were close, but tail on the Italian text rose to 0.034.
* Against llama.cpp F16, tail was no further than Mantissa itself (warm 0.018 / 0.049 / 0.025 against 0.019 / 0.055
  / 0.024); mass was (0.027 against 0.019 on wiki).
* By the thresholds above: tail an option with a warning, mass dropped (Italian over 0.03).

**Speed, warm** (`tools/ab_engine.py`, five answers of 256 tokens, the app's config):

| Arm | tok/s | Runs | Left out per layer window |
|---|---:|---:|---|
| off | 90.0 | 8 (one outlier at 61.8 left out) | |
| tail | 87.8 (-2.4%) | 6 | 0.01-0.03 experts of the 3-14 the CPU computes |
| mass | 90.4 against 88.2 for off in the same series (+2.4%) | 3 | 0.9-1.8 |

Both inside the ±5% the runs move by themselves. tail leaves out almost nothing; mass leaves out more, and the
speed does not follow: the window waits for its slowest expert, not for the number of them.

**Lossless measurements, same session:**

1. Pinned staging ring: `MANTISSA_PIN_LIMIT_GB=6` against off, 82.9 against 80.5 tok/s (+3%, noise). Registering all
   the RAM buys nothing on IQ3_XXS, so the ring is not needed there. UD-IQ4_XS was not measured.
2. VRAM tier across layers (`MANTISSA_ADAPT_CROSS=1`): 62.1 against 77.4 tok/s (-20%), noisy and the laptop slower
   toward the end, but not a gain. Removed.
   Per layer, the share of experts found in VRAM went from 51% to 80%: weakest L0, L14, L18, L39 (51-53%) and L2,
   L22, L26, L35 (56-58%), best L19, L20, L24 (79-80%); PCIe 6-19%. The weak layers are not only the middle ones.
3. The CPU's experts: computed at 15-20 GB/s (18.2 on average) while the RAM reads 76 GB/s (`tools/hw_bandwidth.cu`,
   16 threads); PCIe 24.9 GB/s, GPU 261 GB/s. The CPU uses about a quarter of the RAM's bandwidth: it is limited by
   its arithmetic, so a faster IQ3_XXS kernel or a layout repacked for the CPU is where decode can still gain.

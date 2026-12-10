# Fast routing: how much faster, and how far from the model's own answers

Fast routing (`--fast-routing`, `MANTISSA_FAST_ROUTING`; [docs/SETTINGS.md](../docs/SETTINGS.md#for-developers-the-qwen4-engines-internals))
leaves out the light experts of a token's tail when they are missing from VRAM, so the CPU and the PCIe share compute
fewer. It is the first option of the Qwen4 engine that changes the answers on purpose, so it is measured on both
sides before it reaches the app:

* **as the default** if the answers barely move (the thresholds below);
* **as an option in Settings, with a warning on quality**, if they move more but the speed is worth it;
* **not at all** if they move visibly.

Not measured yet: this page is the protocol. The results go in the last section.

## The arms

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

(to be filled in)

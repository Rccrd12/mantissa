# Mistral 5 Nano on Mantissa: a first run

`mantissa-nemochonk` runs Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B parameters, 7B active) from AtomicChat's `MXFP4_MOE` GGUF. It is the first engine for this model: correct before fast, one token at a time, text only.

Back to the [README](../../README.md) · the other models: [other-models.md](other-models.md)

## What it is

40 layers held in three residual streams: 32 gated DeltaProduct layers, a recurrent state in place of a KV cache, and 8 attention layers with one KV head and a lightning indexer that reads only 2,048 past positions once the context is longer. 28 layers route each token to 10 of 512 experts that work in a 768-wide latent space. The GGUF's tokenizer is Mistral's Tekken (`tekken-num3`).

The engine follows `ref/nemochonk.py`, a reference forward pass held to llama.cpp PR 35028 on a tiny random model (`tests/nemochonk_ref_test.py`).

## Run it

1. Build `mantissa-nemochonk` as in [CONTRIBUTING.md](../../CONTRIBUTING.md): `cmake --build build --target mantissa-nemochonk`.
2. Download both parts of `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` from `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF` into `models/`.
3. Write the tokenizer: `python tools/strata_tokenizer.py --gguf models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf --out mistral5-nano`.
4. Copy [mantissa-mistral5-nano.json](../mistral5-nano/mantissa-mistral5-nano.json) to Mantissa's folder, and the model appears on the Models page.

## What to expect

On an RTX 5070 Laptop, 8 GB, with 32 GB of RAM: 4.6 GB of weights on the GPU, 1.5 GB of experts cached, 3.3 tok/s with `MXFP4_MOE`. The model is 53 GB, so the experts that don't fit in RAM are read from the SSD.

- The prompt is read one token at a time, about as fast as the answer is written.
- The thinking has three levels, low, high and max, and can't be turned off; low is the default.
- The GGUF's chat template has no tools: a conversation with tool calls still runs, but the model isn't told which tools exist.
- A changed earlier message restarts the conversation from the beginning, because the recurrent state can't go back.

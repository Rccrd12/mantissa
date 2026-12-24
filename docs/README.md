# Documentation

Every page in this folder, by what you want to do. Back to the [README](../README.md).

## The models: one full guide each

- [models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md): Qwen4-35B-A3B. Its benchmarks, setup, how it fits in 8 GB and its limits.
- [models/inkling-2-mini.md](models/inkling-2-mini.md): Inkling 2 Mini. Its benchmarks, the Windows download, building it, how it works and its limits.
- [models/mistral-5-nano.md](models/mistral-5-nano.md): Mistral 5 Nano. What to expect, its files, pictures, MTP and settings.
- [models/other-models.md](models/other-models.md): how Mantissa runs the other models. Adding one, which run, which don't and why, Qwen3.8-Flash-Next bigger than the RAM, and what happens when a new model comes out.

## The measurements

- [bench/kld.md](../bench/kld.md): how close Qwen4-35B-A3B's output is to llama.cpp's with a full-precision cache.
- [bench/drafting-modes.md](../bench/drafting-modes.md): the Drafting settings measured on fourteen prompts.
- [bench/archive](../bench/archive/README.md): the measurements of earlier engines, with their dates, and the technical report on building Mistral 5 Nano's engine.

## Start here

- [SETUP.md](SETUP.md): what the first run does, starting again and updating, the setup's options, and the fix for each build failure.
- [MODELS.md](MODELS.md): the models (Qwen4-35B-A3B and Inkling), their files, what they need and what is special about each.
- [WINDOWS.md](WINDOWS.md): installing and running on Windows 10/11.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md): didn't work as expected? Slow answers, a short context, crashes, a model that won't load, and how to tell us.

## Use it

- [PHONE.md](PHONE.md): use Mantissa from your phone, at home or over Tailscale, with a PIN or a password.
- [SETTINGS.md](SETTINGS.md): the engine flags, environment variables and config entries that tune each model.
- [HARNESSES.md](HARNESSES.md): coding agents on Mantissa (Claude Code, OpenCode, Codex CLI, Qwen Code and others), how to set each one up.
- [RESPONSES.md](RESPONSES.md): the `/v1/responses` API, its options and limits.
- [AGENT_BENCH.md](AGENT_BENCH.md): `tools/agent_bench.py`, a benchmark that loads a running server like coding agents do.

## Inkling

- [INKLING2-MINI.md](INKLING2-MINI.md): Inkling 2 Mini on a 24 GB card: building, configs and how the kernels work.
- [INKLING2.md](INKLING2.md): the Inkling engine's design notes, with the model's exact arithmetic.

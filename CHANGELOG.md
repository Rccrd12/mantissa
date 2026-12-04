# Changelog

Every release is on GitHub (Releases) with these notes. Update: the dashboard's Settings › About and updates, or
`git pull`, then `./maya.sh` (Windows: `START-MAYA.bat`) - it recompiles only what changed and starts; the model is
not downloaded again.

This log starts again at the separation from Project Maya. The releases before it, and their notes, are in this
repository's git history and on Project Maya's releases page.

## Unreleased

The engine now holds only what runs here: Inkling (Inkling 2 Mini and Inkling-2-Small, on `maya-ik2`) and
Qwen4-35B-A3B (on `maya`, with its 2-bit MTP drafter).

- **Removed:** the engines, setup paths, tools, tests and docs of GLM-5.3 and GLM-5.3-Flash, DeepSeek-V4.1-Flash,
  MiniMax-M3.1-Flash, Hy4-Flash and Qwen3.8-Flash-Next (CYBER-FROST and UD-IQ2_XS); the AMD (HIP), Apple (Metal) and
  EXL3 paths; the Docker recipe and the Maya quant toolchains.
- **The setup** sets up Qwen4-35B-A3B on NVIDIA GPUs from Volta on; `--backend` is gone (CUDA only).
- **The Qwen4 pack** is built again on the first start after updating (a few minutes): its tools changed. The expert
  profile is now written for the model's own 40 x 256 layout.
- **`--bench`** reads its prompts from the rewritten docs, so its prompt-reading numbers are not comparable with
  an earlier version's.
- **Docs** are rewritten for the two models: [docs/MODELS.md](docs/MODELS.md), [docs/SETUP.md](docs/SETUP.md),
  [docs/SETTINGS.md](docs/SETTINGS.md).

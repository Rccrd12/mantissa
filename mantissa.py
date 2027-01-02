#!/usr/bin/env python3
"""Set up and start Qwen4-35B-A3B on your own NVIDIA GPU(s): CUDA from V100 on, Linux and Windows, pictures too.

    ./mantissa.sh                 the first run sets everything up and starts the dashboard; later runs just start it
    ./mantissa.sh --setup         set up again (other GPUs, another context length, another model folder)
    ./mantissa.sh --check         only check this PC

On Windows START-MANTISSA.bat takes the same options.  Both make the private Python environment (.venv) and run this
file.  Its helpers (setup.py) do the PC checks, pip, llama.cpp's source and resumable downloads.

In Mantissa for Windows' app (Mantissa.exe) the setup runs in the app's window (tools/setup_web.py), with no console.
In a terminal the setup runs on a screen of its own (tools/setup_tui.py): the steps, what runs now with a progress
bar, and the questions as menus - then the server runs on the same screen, and every later start too: its dashboard
(the Monitor's numbers from the engine's GET /metrics), its server's output, Ctrl+C stops it.  Its library, Textual,
comes with the project (third_party/wheels) and goes into .venv from there - nothing is downloaded.  --plain or a pipe:
plain text, and the server in the terminal as before; --yes: the setup in plain text.

What the first run does (each step is skipped when it is already done):

  1. checks the PC: NVIDIA GPU(s) of compute capability 7.0+, driver, CUDA toolkit (nvcc), the C++ compiler (g++; on
     Windows Visual Studio's Build Tools - 2019/2022 always, 2026 with CUDA 13.2+), CMake, RAM, CPU
  2. asks: which GPUs (one, or several that split the layers) and how much context
  3. Python packages into .venv, llama.cpp's source at the pinned commit (it lists them and asks first)
  4. compiles the engine (`build/mantissa`) for your GPU(s): 10-30 minutes, once
  5. the model: unsloth's UD-Q4_K_S GGUF of Qwen4-35B-A3B, a download it shows you first - the exact commands and the
     size - and starts only after you answer y (or pass --download-model)
  6. builds the pack (the engine's index of the model files) and the MTP drafter inside the model folder
  7. images: compiles the vision encoder (`build-vision/bin/mantissa-vision`) and fetches the model's vision files
     (shown and asked first like the model; --no-vision skips it)
  8. writes mantissa-qwen4-35b.json and run-mantissa-qwen4-35b.sh (.bat on Windows), measures whether the MTP drafter is
     faster on this PC (or takes your choice), and starts the dashboard on http://127.0.0.1:8080

Nothing is installed system-wide: a missing tool is reported with the command that installs it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
import setup as S  # noqa: E402  Strata's installer: PC checks, pip, llama.cpp, downloads (nothing runs on import)
from setup import ask, fail, ok, run, say, step, warn  # noqa: E402
import cpu_limit  # noqa: E402  the CPUs a container leaves this process
import engine_choice as EC  # noqa: E402  a model on its own engine, or on llama.cpp picked in its place
import mantissa_import as MI  # noqa: E402  --import-model: model files downloaded some other way, found by size + sha256
import mantissa_names as N  # noqa: E402  the settings' names users see (MANTISSA_*) and the older ones the code reads
import mantissa_privacy as P  # noqa: E402  --report and --bench: no user's or PC's name, API key or token in what people post
import mantissa_quants as Q  # noqa: E402  the models' names users see and each config's family
import pc_fit as PF  # noqa: E402  the RAM, VRAM and drive a model's file wants

WIN = S.WIN
ME = "START-MANTISSA.bat" if WIN else "./mantissa.sh"      # how this is started, for the messages
UPDATE_EXIT = 75                                   # the server's exit after the dashboard updated Mantissa (serve/update.py)
RESTART_EXIT = 76                                  # ... after it saved a new port: start again on the saved one
SWITCH_FILE = ".mantissa-switch.json"                  # ... or the Models page's note: the config to start (serve/models.py)
APP_UPDATE = ".mantissa-update.json"                   # ... Mantissa for Windows: the installer to run (serve/update.py)
ROOT = S.ROOT
BUILD = ROOT / "build"
EXE = BUILD / ("mantissa.exe" if WIN else "mantissa")
STAMP = BUILD / "MANTISSA-BUILD.json"                  # what the engine in build/ was compiled from and for
VBUILD = ROOT / "build-vision"
VEXE = VBUILD / "bin" / ("mantissa-vision.exe" if WIN else "mantissa-vision")  # the image encoder (llama.cpp's mtmd)
VSTAMP = VBUILD / "MANTISSA-BUILD.json"
MIN_CC = 70                                        # Volta (V100) and newer: the kernels are validated from there
SMALL_GPU_SHARE = 0.25                             # choose_gpus: a card under this share of the biggest one's VRAM is left out
MAX_GPUS = 16                                     # the layer split's parts at most
PY_PACKAGES = list(S.PY_PACKAGES)                  # (pillow: pictures in formats other than JPEG/PNG/BMP/GIF)
HF = "https://huggingface.co/{repo}/resolve/{revision}/{path}"


QWEN_PACK_TOOLS = ("tools/iq_pack.py", "tools/strata_tokenizer.py")
QWEN_MTP_TOOLS = ("tools/mtp_from_gguf.py",)       # (the drafter's own: <pack>/mtp/source.json, Q.MTP_SOURCE)
# Until 2.0.0 a pack recorded one fingerprint of the pack's tools and the drafter's together.  A 2.0.0 pack's stands
# for the pack's own while those are still 2.0.0's (the same files and llama.cpp commit): the MTP layer of 2.0.1 then
# builds the drafter again, not the whole pack (pack_tools_match)
QWEN_PACK_TOOLS_200 = ("0f62914902281648", "39fcb7a02b757d74")   # (both tools then, the pack's alone then)
# KV format: INT8 with an FP16 scale a 64 values (--kv int8: the model card's own llama.cpp line runs q8_0 K / V; the
# attention's time the same as FP16's, half its VRAM left to experts)
QWEN_KV = "int8"
# Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B: qwen4exp at 35B, 3B active - 40 layers, 256 experts with 8 a token, GatedDeltaNet
# layers with sparse attention every 4th, hyper-connections, a per-layer n-gram table, an MTP block) in unsloth's
# UD-Q4_K_S GGUF: the same Qwen path, two shards (1 the weights with the MTP block, 2 the n-gram table alone; pinned,
# sha256-checked: tools/qwen/download_qwen4_35b.json).  Made for one 8 GB GPU: its 18 GiB of experts fit a 32 GB PC's
# RAM (the engine's resident arena: --experts-from-gguf auto), the most-routed in VRAM.  Measured on a laptop (RTX 5070
# Laptop 8 GB, Core Ultra 9 285H, 32 GB): 53-60 tok/s decoded with its MTP drafts in windows of 2 (--spec 2), prompts
# read at ~1000 tok/s; its n-gram table read unbuffered (--ple-io direct, 256 rows in flight).  Past QWEN4_KV_VRAM of
# the VRAM the KV cache goes 4-bit and stays all in VRAM (--kv q4_0 --kv-streaming off) while that fits
# QWEN4_KV_Q4_VRAM of it, else it streams from pinned RAM (--kv-resident) - qwen4_kv.
QWEN4 = "qwen4-35b"                                # (its key: --qwen-quant, the installer record's qwen_quant)
QWEN4_DIR = "Qwen4-35B-A3B-UD-Q4_K_S"              # (its folder in the models folder, the installer's "quant")
QWEN4_MANIFEST = ROOT / "tools" / "qwen" / "download_qwen4_35b.json"
QWEN4_MODEL_NAME = "qwen4-35b-a3b"
QWEN4_CONTEXTS = [16384, 32768, 65536, 131072, 262144, 524288, 1048576]   # (natively 1M: its card)
QWEN4_DEFAULT_CONTEXT = 65536
# the KV cache's bytes a token and its shares of the VRAM: tools/mantissa_quants.py (the dashboard's Context size uses them too)
QWEN4_KV_BYTES, QWEN4_KV_VRAM = Q.QWEN4_KV_BYTES, Q.QWEN4_KV_VRAM
QWEN4_KV_4BIT, QWEN4_KV_Q4_BYTES, QWEN4_KV_Q4_VRAM = Q.QWEN4_KV_4BIT, Q.QWEN4_KV_Q4_BYTES, Q.QWEN4_KV_Q4_VRAM
# the engine's settings measured best for it (on top of write_config_qwen's own, with --spec 2 and qwen4_tier's --prefill)
# (--vram-reserve-mib 1200: on the 8 GB laptop 1200 decodes like 700 - the adaptive tier makes up the ~280 slots -
# and a 128K prompt there once ran the card out of memory with 700's ~360 MB left free)
# (--adapt-every 1 --adapt-swaps 24: the adaptive tier's copies a round at a time instead of 96 every 4 rounds -
# ~2.4 ms/round faster there over 7 interleaved rounds, and it held 51+ tok/s while other programs loaded the CPU)
# (--cuda-loading lazy: the engine's default EAGER module loading also loads all of cuBLAS at the first prompt - +1.9 GB
# of RAM and ~240 MB of VRAM there; lazy kept >= 1.2 GB of RAM available at 128K, where EAGER left 0.3-0.5 GB and the
# expert pool faulting, and decoded 46.7 against 42.7 tok/s (medians of 3 interleaved pairs); images unchanged)
QWEN4_ARGS = ["--ple-io", "direct", "--ple-inflight", "256", "--experts-from-gguf", "auto",
              "--adapt-every", "1", "--adapt-swaps", "24", "--cuda-loading", "lazy"]
# The settings that depend on the card (qwen4_tier).  The engine holds ~3.0-3.4 GiB of VRAM whatever the card (the
# dense weights and the head ~2.3, the MTP drafter ~0.3, the KV cache, CUDA's context and graphs) and the expert cache
# takes what is left above the reserve - ~1.9 MB an expert in UD-Q4_K_S, 10,240 of them.  Measured on the 8 GB laptop
# acting as each card (tools/tier_bench.py, MANTISSA_BALLAST_MIB):
#   - under QWEN4_MIN_VRAM_GIB the engine does not start: a 4 GB card left 2917 MiB free, the dense weights (772), the
#     native matrices (1424) and the drafter (313) took them and the head (417 MB) found no room; with the hc weights
#     in Q8_0 (~320 MB less) it loads but leaves 0 MiB for the prompt path - the setup says so
#     and stops, pointing to Inkling 2 Mini;
#   - up to 7 GiB (6 GB cards): a 32K context (its KV cache 4-bit and all in VRAM: ~0.2 GiB), 900 MiB of reserve
#     (~160 experts more than 1200 on a card whose whole cache is ~600): 37.6 tok/s;
#   - 8-14 GB: 64K, 700 MiB: 44-45 tok/s on 8 GB
#     with 1200 and the MTP drafter; with DFlash 2 and UD-IQ4_XS 700 took the cache from 1412 to 1720 experts and a
#     code answer at temperature 1.0 from 76.3 to 81.4 tok/s, nvidia-smi showing >= 1262 MiB free while it decoded;
#     at --max-context 131072 a 126K-token prompt left the same 1262 MiB free (the KV past --kv-resident streams
#     from RAM, so the VRAM does not grow with the prompt): no longer reserve for a longer context;
#   - 15 GB and more: 128K (4-bit, ~0.9 GiB: under 6% of the card) - the cache keeps most of the experts anyway.
# --prefill auto (the largest chunk the cache can lend: 4096 on 8 GB) read an 8192-token prompt 27-31% faster than
# chunks of 2048 on 8 GB, the same decode; on a cloud RTX PRO 6000 acting as 16, 24 and 96 GB cards (2026-12-06) it read
# the 2.1K and 5.3K-token prompts 15-20% faster than 2048 on every one, the same decode, so every tier takes it.
QWEN4_MIN_VRAM_GIB = 5.5
QWEN4_RESERVE_MIB = 1200                           # (what every setup before the tiers wrote: kept only when hand-set)
QWEN4_TIERS = (   # (up to this many GiB of VRAM, the default context, --vram-reserve-mib, --prefill)
    (7.0, 32768, 900, "auto"),
    (14.5, 65536, 700, "auto"),
    (float("inf"), 131072, 1200, "auto"),
)
# DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2: a 5-layer block drafter that reads the target's hidden states at layers
# 19/23/27/31/35 and drafts 8 tokens at once; the engine's --dflash2, in place of the MTP drafter, one GPU only).  Its
# config.json and model.safetensors (pinned, sha256-checked: tools/qwen/download_qwen4_35b_dflash2.json) are the same
# for every quant, so they live in one folder of the models folder.  Measured on the 8 GB laptop with UD-IQ4_XS on a
# code prompt: 85-87 tok/s greedy against 62.6 with the MTP drafter (--spec 2), and 76-86 through the server at
# temperature 1.0; on a short chat in prose (UD-Q4_K_S) about the same as the MTP drafter.  The windows go up to QWEN4_DFLASH2_SPEC tokens (its block; the engine cuts each one by cost).
QWEN4_DFLASH2_DIR = "Qwen4-35B-A3B-Dflash2"
QWEN4_DFLASH2_MANIFEST = ROOT / "tools" / "qwen" / "download_qwen4_35b_dflash2.json"
QWEN4_DFLASH2_SPEC = Q.QWEN4_DFLASH2_SPEC
# The language correction (the engine's MANTISSA_LANGFIX, src/kernels/cuda/langfix.cu): yi-sudo's qwen4-langfix v4
# tables (Apache-2.0, 30 MB, pinned and sha256-checked: tools/qwen/download_qwen4_langfix.json), in the models folder
# beside the DFlash 2 drafter.  Qwen4-35B-A3B writes Chinese characters and English words into answers in other
# languages (5-59% of them by language, in BF16 too: Qwen/Qwen4-35B-A3B #45, QwenLM/Qwen4 #15 and #22); the
# correction lowers, from the head's own input, the scripts the language being written practically never uses
# (Basalt: 109 of 210 answers with a leak, 21 with it).  Off by default: on the 8 GB laptop (GSQ-RCO IQ3_XXS, Chinese,
# Japanese and Korean characters blocked, 213 Italian answers read blind) it did not lower the errors - 10.8 a thousand
# words against 9.2 with thinking high - and cost 8% of the speed (61.5 against 67.2 tok/s).  --langfix turns it on,
# and a setup again keeps it; --no-langfix turns it off.
QWEN4_LANGFIX_MANIFEST = ROOT / "tools" / "qwen" / "download_qwen4_langfix.json"
# The n-gram table (--ple-gguf): "iq4_nl", the one each Q3 / Q4 quant ships as its shard 2 (11.5 GB), or "q8_0",
# unsloth's engram/ copy in Q8_0 (21.8 GB: tools/qwen/download_qwen4_ngram_q8_0.json), relative RMSE against BF16
# 0.0053 against 0.0758.  The engine reads it from the SSD row by row, so a larger table costs disk, not RAM.
QWEN4_NGRAM_TABLES = ("iq4_nl", "q8_0")
QWEN4_NGRAM_Q8_MANIFEST = ROOT / "tools" / "qwen" / "download_qwen4_ngram_q8_0.json"
# Qwen's updated MTP layer (2026-12-07; tools/qwen/download_qwen4_mtp.json says what changed): one 2.0 GB file, the same
# for every quant, in one folder of the models folder; the MTP drafter is built from it instead of from the layer in
# the quant's shard 1, and drafts in windows of up to Q.QWEN4_MTP_SPEC (7 drafts) instead of 2
QWEN4_MTP_DIR = "Qwen4-35B-A3B-MTP"
QWEN4_MTP_MANIFEST = ROOT / "tools" / "qwen" / "download_qwen4_mtp.json"
# The GGUFs listed (each with its own manifest, folder and served name), by --qwen-quant key, smallest first
# (mantissa_quants.QWEN4_QUANTS): ISTA-DASLab's GSQ-RCO IQ3_XXS, AgentionAI's Gyro ones, then unsloth's UD-Q4_K_S (QWEN4, the setup's own
# before the others) and its other Q3 and Q4 quants, each in tools/qwen/download_qwen4_35b_<key>.json
# (Q.qwen4_manifest_name).  All are served under the same name; their second shard, the n-gram table, is the same file
# in all of them (one sha256: linked, not downloaded again).
QWEN_UNSLOTH = {key: (Q.QWEN4_FOLDERS.get(key, f"Qwen4-35B-A3B-{quant}"), ROOT / "tools" / "qwen" /
                      Q.qwen4_manifest_name(key), Q.qwen_model_id(key))
                for key, quant in Q.QWEN4_QUANTS.items()}
QWEN_QUANTS = tuple(QWEN_UNSLOTH)      # (the setup's menu, smallest first, and what --qwen-quant takes)
QWEN_KEYS = QWEN_QUANTS
# Inkling 2 Mini as unsloth publishes it (the Windows release downloads it; Lumo starts it): where --import-model puts it
INKLING_DIR, INKLING_FILE, INKLING_LUMO_MMPROJ = "Inkling-2-Mini", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf"
# ... and set up here when its engine is there (Mantissa for Windows: build/mantissa-ik2.exe, compiled for sm_80 on):
# the GGUF used in place (no pack), its tokenizer written from it, the engine's own settings for the card (its "auto"
# start, docs/inkling2-mini/ik2-mini-auto.json), and its image encoder (inkling_vision_step).  The context lives in VRAM:
# up to 128K under a 24 GB card (mantissa_start.py's limits: 131,072 on 8 GB, 344,064 on 24 GB).
IK2_EXE = BUILD / ("mantissa-ik2.exe" if WIN else "mantissa-ik2")
INKLING_REPO = "unsloth/Inkling-2-Mini-GGUF"
INKLING_SHOWN = "Inkling 2 Mini"
INKLING_MODEL_NAME = "inkling-2-mini"
INKLING_IDS = ("inkling-2-mini", "inkling-2", "inkling", "ik2")      # (--model)
INKLING_GB = 17.6
# its image encoder (unsloth's at the repo's root) and the vocabulary file it opens (tools/vision_vocab.py).  F16: on the
# CPU its rows were within 0.15% of the F32 file's, the BF16 one's 0.95%, for the same size and time
INKLING_MMPROJ, INKLING_MMPROJ_GB = "mmproj-F16.gguf", 0.64
INKLING_VOCAB = "inkling2-vocab.gguf"
INKLING_MIN_CC = 80
INKLING_CONTEXTS = [16384, 32768, 65536, 131072, 262144, 524288, 1048576]   # (every card: the KV rows grow with the chat)
INKLING_DEFAULT_CONTEXT = 65536
INKLING_BIG_VRAM_GB = 22                           # (a card that holds every expert: contexts past 128K)
# what the VRAM holds of the context (mantissa_start.py's limits): offered past it too, said - the engine backs the KV
# rows only as far as the chat reaches (IK2_KV_GROW, Windows' default), and stops when a chat needs more than the GPU has
INKLING_FITS, INKLING_FITS_BIG = 131072, 344064
INKLING_CONFIG = "mantissa-inkling-2-mini"
# the GGUFs the setup lists: quant -> (its file, its size in GB, what the menu says of it) - the one mantissa-ik2 was run
# on; any other of unsloth's (--inkling-quant, --model inkling-2-mini-<quant>, "Another file ...") is read from Hugging
# Face, its header checked first (hf_another), and kept in INKLING_FOUND with its download form
INKLING_QUANT = "UD-Q4_K_XL"                       # (the default: --inkling-quant, the installer record's quant)
# (unsloth's run end to end on an RTX 5060 8 GB, 63 GB of RAM: setup, --bench, a chat - decode tok/s)
INKLING_QUANTS = {
    "Gyro-S": ("Inkling-2-Mini-Gyro-S.gguf", 7.73, "AgentionAI's, as small as UD-IQ1_S (41 tok/s on an RTX 5070 Laptop 8 GB), its quality not measured"),
    "UD-IQ1_S": ("Inkling-2-Mini-UD-IQ1_S.gguf", 7.76,
                 "the smallest, for a PC short of RAM: its answers clearly worse (14 tok/s on an RTX 5060 8 GB)"),
    "UD-IQ1_M": ("Inkling-2-Mini-UD-IQ1_M.gguf", 8.02,
                 "very small, its answers clearly worse (14 tok/s on an RTX 5060 8 GB)"),
    "Gyro-M": ("Inkling-2-Mini-Gyro-M.gguf", 8.44, "AgentionAI's, as small as UD-IQ2_XXS (40 tok/s on an RTX 5070 Laptop 8 GB), its quality not measured"),
    "UD-IQ2_XXS": ("Inkling-2-Mini-UD-IQ2_XXS.gguf", 8.49, "very small, its answers worse (15 tok/s on an RTX 5060 8 GB)"),
    "UD-Q2_K_XL": ("Inkling-2-Mini-UD-Q2_K_XL.gguf", 9.14, "small, its answers worse (14 tok/s on an RTX 5060 8 GB)"),
    "UD-IQ3_XXS": ("Inkling-2-Mini-UD-IQ3_XXS.gguf", 11.66,
                   "fast on an 8 GB card (21 tok/s on an RTX 5060), its answers a little worse"),
    "UD-Q3_K_XL": ("Inkling-2-Mini-UD-Q3_K_XL.gguf", 13.63,
                   "the fastest on an 8 GB card (21 tok/s on an RTX 5060), its answers a little worse"),
    "UD-IQ4_XS": ("Inkling-2-Mini-UD-IQ4_XS.gguf", 15.73,
                  "a little smaller than UD-Q4_K_XL, its answers a little worse (13 tok/s on an RTX 5060 8 GB)"),
    "UD-Q4_K_M": ("Inkling-2-Mini-UD-Q4_K_M.gguf", 16.61, "a little smaller than UD-Q4_K_XL (19 tok/s on an RTX 5060 "
                                                          "8 GB)"),
    INKLING_QUANT: (INKLING_FILE, INKLING_GB, "the file Mantissa runs Inkling 2 Mini from: its experts NVFP4, "
                                              "IQ3_XXS / IQ4_XS and Q5_K / Q6_K"),
}
# AgentionAI's Gyro quants, at one commit.  {quant: (bytes, sha256)}
INKLING_GYRO_REPO = "agentionai/Inkling-2-Mini-Gyro-GGUF"
INKLING_GYRO_REVISION = "2c0968a9221eac6642a41785e1037db48d9253f3"
INKLING_GYRO = {
    "Gyro-S": (7732436320, "67f16623cc8c282ffc24c5c6829a6f520b28dc188336ea68f3db08309baa059d"),
    "Gyro-M": (8438455392, "a4926f08d00afca6ad4de456a2d0deec62aa0629c96c8f9c187df93984c758d3"),
}
# UD-Q4_K_XL's experts, all in RAM under a 24 GB card: the engine stops with less RAM than them and 2.5 GiB (ik2_main.cu)
INKLING_Q4_RAM_GIB = 17.5
INKLING_SMALL_RAM_QUANT = "Gyro-S"
INKLING_FOUND: dict = {}
_inkling_forms: dict = {}
# Gemma 4 26B-A4B (Google's mixture of experts, 4B active), set up the same way when its engine is there
# (build/mantissa-gemma4: src/gemma4/gemma4_main.cu): unsloth's UD-Q4_K_XL GGUF used in place, its tokenizer written
# from it with Google's chat template (tools/gemma4/chat_template.jinja), text only.  Its experts the VRAM does not
# hold are computed by the CPU from RAM (the engine's CPU lane).  Trained for 256K of context.
GEMMA4_EXE = BUILD / ("mantissa-gemma4.exe" if WIN else "mantissa-gemma4")
GEMMA4_REPO = "unsloth/gemma-4-26B-A4B-it-GGUF"
GEMMA4_DIR = "gemma-4-26B-A4B-it"
# the GGUFs the setup offers, smallest first: quant -> (its file, its size in GB, what the menu says of it).  Only files
# mantissa-gemma4 was run on are listed: on an RTX 5060 8 GB (eb417d2; -log p of a test text, llama.cpp's on UD-Q4_K_XL
# 0.0731; tokens/s on one prompt, a shared machine) - UD-IQ3_XXS 0.207, 36 tok/s; UD-IQ4_XS 0.110, 28; UD-Q4_K_XL
# 0.0740, 22-33; UD-Q5_K_XL 0.0737, 16.8 (no better than Q4_K_XL there, slower: its experts fill less of the VRAM)
GEMMA4_QUANTS = {
    "UD-IQ2_M": ("gemma-4-26B-A4B-it-UD-IQ2_M.gguf", 10.01,
                 "the smallest and fastest (84 tok/s on an RTX 5060 8 GB), its answers clearly worse - for a PC short "
                 "of RAM"),
    "UD-Q2_K_XL": ("gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf", 10.55,
                   "very small and fast (69 tok/s on an RTX 5060 8 GB), its answers clearly worse"),
    "UD-IQ3_XXS": ("gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf", 11.42,
                   "small and fast (41 tok/s on an RTX 5060 8 GB), its answers worse"),
    "UD-Q3_K_XL": ("gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf", 12.91,
                   "fast (32 tok/s on an RTX 5060 8 GB), its answers a little worse"),
    "UD-IQ4_XS": ("gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", 13.60, "faster, its answers a little worse"),
    "UD-IQ4_NL": ("gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", 13.61,
                  "as UD-IQ4_XS, a little slower (29 tok/s on an RTX 5060 8 GB)"),
    "MXFP4_MOE": ("gemma-4-26B-A4B-it-MXFP4_MOE.gguf", 16.55,
                  "MXFP4 experts, computed on the GPU only (no CPU lane): 18 tok/s on an RTX 5060 8 GB"),
    "UD-Q4_K_M": ("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16.95,
                  "a little smaller than UD-Q4_K_XL, slower on an 8 GB card (20 tok/s on an RTX 5060)"),
    "UD-Q4_K_XL": ("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17.01, "the best balance of speed and quality"),
    "UD-Q5_K_XL": ("gemma-4-26B-A4B-it-UD-Q5_K_XL.gguf", 21.22,
                   "as good as UD-Q4_K_XL, slower on a card under 12 GB; for a GPU of 12 GB or more"),
    "UD-Q6_K": ("gemma-4-26B-A4B-it-UD-Q6_K.gguf", 23.17,
                "the closest to the full model and the slowest (10 tok/s on an 8 GB card): for a GPU of 16 GB or more"),
}
GEMMA4_QUANT = "UD-Q4_K_XL"                        # (the default: --gemma4-quant, the installer record's quant)
GEMMA4_FILE = GEMMA4_QUANTS[GEMMA4_QUANT][0]
GEMMA4_SHOWN = "Gemma 4 26B-A4B"
GEMMA4_MODEL_NAME = "gemma-4-26b-a4b"
GEMMA4_IDS = ("gemma-4-26b-a4b", "gemma-4-26b", "gemma-4", "gemma4", "gemma")      # (--model)
GEMMA4_GB = GEMMA4_QUANTS[GEMMA4_QUANT][1]
GEMMA4_MMPROJ, GEMMA4_MMPROJ_GB = "mmproj-F16.gguf", 1.19   # (its vision tower: gemma4_vision_step)
GEMMA4_MTP, GEMMA4_MTP_GB = "mtp-gemma-4-26B-A4B-it.gguf", 0.46   # (its MTP drafter, unsloth's Q8_0: on unless
                                                               # --drafting off; +7.5-10.6% tok/s on an RTX 5060)
GEMMA4_IMAGE_TOKENS = 280                          # (Gemma 4's own image budget: a picture's tokens at most)
GEMMA4_VISION_CHUNK = 512                          # (--chunk with pictures: one of them in one prompt pass)
GEMMA4_MIN_CC = 75                                 # (the same kernels as the Qwen path: from the RTX 20 series on)
GEMMA4_CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144]
GEMMA4_DEFAULT_CONTEXT = 32768
GEMMA4_CONFIG = "mantissa-gemma-4-26b-a4b"
# its context's VRAM: the 5 full-attention layers keep K and V in F16 for every position (20,480 bytes a token), the 25
# sliding ones a fixed ring and the activations (~0.31 GiB, with its 256-token passes) - taken from the experts' cache,
# which has the VRAM that is left (8 GB at 32K: ~140 of ~860 slots, ~15% more experts computed by the CPU)
GEMMA4_KV_BYTES, GEMMA4_RING_GIB = 20480, 0.31
GEMMA4_KEPT_FLAGS = ("--cache-gb", "--chunk", "--cpu-threads")   # (set on the Models page: a setup again keeps them)
INKLING_STEPS = {1: "This PC", 2: "Choices", 4: "Download", 5: "Download", 6: "Preparing", 8: "Preparing"}
INKLING_STEPS_IMAGES = {**INKLING_STEPS, 6: "Download", 7: "Download"}   # (7: the image encoder; 6, seconds, not a line
# of its own between two downloads)
LLAMA_STEPS = {**INKLING_STEPS, 6: "Download"}     # (a model on llama.cpp: no tokenizer to write, 6 is its drafter)
# Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview: 95B parameters, 7B at work for each token) on its own
# engine (build/mantissa-nemochonk: src/nemochonk/nemochonk_main.cu): the GGUFs used in place, the tokenizer
# written from the file, unsloth's MTP head (--mtp) and image encoder beside it (docs/models/mistral-5-nano.md).  Its
# experts the VRAM does not hold are read from RAM, or from the SSD where the file is larger than the RAM.  Of the files
# that fit 32 GB, three were measured side by side (the doc's "Which file with 32 GB of RAM"): Gyro-S has the lowest
# perplexity on all 12 texts, at the same speed.  {quant: (file, or its first part, GB, about)}
MISTRAL5_EXE = BUILD / ("mantissa-nemochonk.exe" if WIN else "mantissa-nemochonk")
MISTRAL5_REPO = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
MISTRAL5_DIR = "NemoChonk-Nano-95B-A7B-Preview"
MISTRAL5_STEM = "NemoChonk-Nano-95B-A7B-Preview"
MISTRAL5_QUANTS = {
    "UD-IQ2_XXS": (f"{MISTRAL5_STEM}-UD-IQ2_XXS.gguf", 26.76, "fits 32 GB of RAM"),
    "UD-Q2_K_XL": (f"{MISTRAL5_STEM}-UD-Q2_K_XL.gguf", 38.33, "for 48 GB of RAM or more"),
    "UD-IQ3_XXS": (f"{MISTRAL5_STEM}-UD-IQ3_XXS.gguf", 41.40, "for 48 GB of RAM or more"),
    "UD-Q3_K_XL": (f"{MISTRAL5_STEM}-UD-Q3_K_XL.gguf", 49.91, "for 64 GB of RAM or more"),
    "UD-Q4_K_XL": (f"{MISTRAL5_STEM}-UD-Q4_K_XL-00001-of-00002.gguf", 53.38, "for 64 GB of RAM or more"),
    "UD-Q8_K_XL": (f"{MISTRAL5_STEM}-UD-Q8_K_XL-00001-of-00002.gguf", 58.02, "for 64 GB of RAM or more"),
    "Gyro-S": ("NemoChonk-Nano-95B-A7B-Gyro-S.gguf", 23.21, "the smallest and, of those that fit 32 GB of RAM, the best measured"),
    "Gyro-M": ("NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf", 27.43, "fits 32 GB of RAM"),
    "GSQ-RCO-IQ2_XXS": (f"{MISTRAL5_STEM}-GSQ-RCO-IQ2_XXS.gguf", 28.14, "for 32 GB of RAM"),
    "GSQ-RCO-IQ2_XS": (f"{MISTRAL5_STEM}-GSQ-RCO-IQ2_XS.gguf", 31.09, "for 48 GB of RAM or more"),
    "GSQ-RCO-IQ2_S": (f"{MISTRAL5_STEM}-GSQ-RCO-IQ2_S.gguf", 34.05, "for 48 GB of RAM or more"),
    "GSQ-RCO-IQ3_XXS": (f"{MISTRAL5_STEM}-GSQ-RCO-IQ3_XXS.gguf", 37.01, "for 48 GB of RAM or more"),
    "GSQ-RCO-IQ3_S": (f"{MISTRAL5_STEM}-GSQ-RCO-IQ3_S.gguf", 39.97, "for 48 GB of RAM or more"),
}
# AgentionAI's Gyro quants (trellis types, the experts' rows stored rotated), at one commit: they were encoded again
# under the same names.  {quant: (bytes, sha256)}
MISTRAL5_GYRO_REPO = "agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF"
MISTRAL5_GYRO_REVISION = "14f5e253b3d18fb6e4910a55d51ad00d29eab231"
MISTRAL5_GYRO = {
    "Gyro-S": (23206001120, "74f5f6fdc824ec2a5b07feb4f29644374f7de3b992f9c103a8313f45d1cfbed1"),
    "Gyro-M": (27433859552, "9e396ca74550438af8dccd9d83a289069b014f4eb7f125ef23521a2ebc7f9e8c"),
}
# ISTA-DASLab's GSQ-RCO quants, at one commit.  IQ2_XXS and IQ3_XXS are the ones measured in docs/models/mistral-5-nano.md;
# IQ2_XXS's tokenizer is unsloth's, token for token.  The others hold the same types, by their headers: not run
MISTRAL5_GSQ_REPO = "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
MISTRAL5_GSQ_REVISION = "e91443894077fb5c48c426c242fe05e277bf9137"
MISTRAL5_GSQ = {
    "GSQ-RCO-IQ2_XXS": (28141301344, "b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906"),
    "GSQ-RCO-IQ2_XS": (31086095968, "4ad38de37c7f537aa6ee4d23699a890f2b1fd05d9c91f53325353e8ebc15997a"),
    "GSQ-RCO-IQ2_S": (34051706464, "b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d"),
    "GSQ-RCO-IQ3_XXS": (37009231456, "2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276"),
    "GSQ-RCO-IQ3_S": (39965122144, "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409"),
}
# the files that aren't unsloth's: {quant: (repository, commit, bytes, sha256)}
MISTRAL5_PINNED = {
    **{q: (MISTRAL5_GYRO_REPO, MISTRAL5_GYRO_REVISION, *f) for q, f in MISTRAL5_GYRO.items()},
    **{q: (MISTRAL5_GSQ_REPO, MISTRAL5_GSQ_REVISION, *f) for q, f in MISTRAL5_GSQ.items()},
}
MISTRAL5_QUANT = "Gyro-S"                           # (the default: the installer record's quant)
MISTRAL5_PLAIN_QUANT = "UD-IQ2_XXS"                 # (the default up to 2.2.1: its config keeps the name without a quant)
MISTRAL5_SHOWN = "Mistral 5 Nano"
MISTRAL5_MODEL_NAME = "mistral-5-nano"
MISTRAL5_IDS = ("mistral-5-nano", "mistral-5", "mistral5", "mistral", "nemochonk")   # (--model)
MISTRAL5_MTP, MISTRAL5_MTP_GB = "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", 3.53   # (its MTP head: on unless
# --drafting off; with it code answers about 9% faster and prose no slower)
MISTRAL5_MMPROJ, MISTRAL5_MMPROJ_GB = "mmproj-F16.gguf", 3.34   # (its image encoder, a Pixtral, on the CPU)
MISTRAL5_VOCAB = "mistral5-nano-vocab.gguf"         # (tools/nemochonk_vision_vocab.py: the encoder's vocabulary file)
MISTRAL5_MIN_CC = 75
MISTRAL5_CONTEXTS = [8192, 16384, 32768, 65536]
MISTRAL5_DEFAULT_CONTEXT = 65536                    # (it finds a long text's facts again up to 256K, measured with Gyro-S)
MISTRAL5_CONFIG = "mantissa-mistral-5-nano"
MISTRAL5_ENV = {"NEMO_BATCH": "8192", "NEMO_DENSE_Q": "5"}   # (its CPU threads: the engine's own, from the CPU)
MISTRAL5_OLD_ENV = {"NEMO_CPU_THREADS": ("8", "12"), "NEMO_BATCH": ("2048",)}   # (what the setup wrote before: ours, not the user's)
QWEN_STEPS_NO_9 = {1: "This PC", 2: "Choices", 3: "Download", 4: "Download", 5: "Download", 6: "Preparing",
                   7: "Preparing", 8: "Preparing"}   # (the window's steps when the speed test is left out)
# the RAM the PC keeps besides the experts (the system, the engine's dense weights and buffers, the KV cache it streams,
# the programs open): the setup recommends the largest quant whose experts fit the RAM less this - on 32 GB (31.6 GiB)
# UD-Q4_K_S, the one measured there (18 GiB of experts; the RAM left at 120K of context was ~0.1 GB)
QWEN4_RAM_HEADROOM_GIB = 13.0
# the experts a GPU caches in VRAM are not kept in RAM: the VRAM less the engine's own ~3.3 GiB (dense weights, KV,
# buffers) and the tier's reserve for the desktop (qwen4_tier). The headroom above was measured on an 8 GB GPU with
# 1200 MiB of reserve, so the recommendation credits only the cache beyond that GPU's then (QWEN4_REF_CACHE_GIB)
QWEN4_ENGINE_VRAM_GIB = 3.3
QWEN4_REF_VRAM_GIB = 8.0
QWEN4_REF_CACHE_GIB = QWEN4_REF_VRAM_GIB - QWEN4_ENGINE_VRAM_GIB - 1200 / 1024
# (the quant recommended on a card under QWEN4_SMALL_VRAM_GIB, whatever the RAM: recommended_qwen_quant)
QWEN4_SMALL = Q.QWEN4_GSQ
QWEN4_SMALL_VRAM_GIB = 10.0
# from 32 GB of RAM (Windows reads a 32 GB PC as 31-32 GiB, less with graphics sharing it), unsloth's UD-IQ4_XS is the
# least recommended on a card from QWEN4_SMALL_VRAM_GIB.  Under it GSQ-RCO IQ3_XXS even with 32 GB: on the 8 GB laptop
# (RTX 5070 Laptop, 32 GB) UD-IQ4_XS's 16.25 GiB of experts left 0.5 GB of RAM free with the app open, Windows paged
# about 10 GB of the engine out, the CPU's expert rows fell to 8-37 GB/s and the decode to ~50 tok/s, while IQ3_XXS
# decodes about 7% faster on structured output with about 4 GB more RAM free
QWEN4_IQ4 = "qwen4-35b-iq4_xs"
QWEN4_IQ4_RAM_GIB = 29.0
QWEN_SHOWN = Q.SHOWN["qwen"]
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


ENGINE_TARGETS = ("mantissa", "mantissa-ik2", "mantissa-gemma4", "mantissa-nemochonk")   # (CMakeLists.txt: Qwen's,
# Inkling's, Gemma 4's, Mistral 5 Nano's)


def exe_for_target(target: str) -> Path:
    """The engine binary for a build target name ("mantissa", "mantissa-ik2", "mantissa-gemma4")."""
    return {"mantissa": EXE, "mantissa-ik2": IK2_EXE, "mantissa-gemma4": GEMMA4_EXE,
            "mantissa-nemochonk": MISTRAL5_EXE}.get(
        target, BUILD / (target + (".exe" if WIN else "")))


PACK_FILES = ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json", "tokenizer/merges.txt",
              "tokenizer/token_type.json", "tokenizer/chat_template.jinja")


# ------------------------------------------------------------------------------------------------ small helpers
def hf_url(repo: str, revision: str, folder: str, file: str) -> str:
    """A file's download URL on Hugging Face (folder "" = the repo's top)."""
    return HF.format(repo=repo, revision=revision, path=f"{folder}/{file}" if folder else file)


def read_json(path: Path) -> dict:
    try:
        return N.env_in(json.loads(path.read_text(encoding="utf-8-sig")))   # (a config's settings: see mantissa_names)
    except (OSError, ValueError):
        return {}


def configs() -> list:
    """The installed models' configs, the most recently used first - not the dashboard's settings the server keeps
    beside each (<config>.shared-settings.json), which a restart took for a config of the CUDA backend."""
    return sorted(N.config_files(ROOT), key=lambda p: p.stat().st_mtime, reverse=True)


def prebuilt() -> dict:
    """The engine that came compiled with Mantissa for Windows (Mantissa-Setup.exe, packaging/windows/package_app.py):
    build/MANTISSA-BUILD.json says "prebuilt" (the release), "archs" (the GPUs compiled for, e.g. [75, 86, 120]), "ptx"
    (newer GPUs run that one's PTX), "driver_min".  Nothing is compiled then, and no CUDA toolkit, compiler or CMake is
    needed; its CUDA libraries sit beside it (lib_dirs).  {} in a source checkout."""
    meta = read_json(STAMP)
    if not meta.get("prebuilt") or not EXE.exists():
        return {}
    return {**meta, "lib_dirs": [str(BUILD)], "nvcc": None, "host_compiler": None}


def server_zip() -> bool:
    """Mantissa for Windows without its window (Mantissa-Server-Windows.zip, packaging/windows/package_app.py): run from a
    terminal or another program's launcher, so a start opens no browser unless MANTISSA_OPEN=1 asks for it."""
    return read_json(STAMP).get("package") == "server"


def setup_again(model: str = "") -> str:
    """How to set up again, or set another model up, for the messages: from Mantissa for Windows' window, else the
    command."""
    if WIN and not server_zip():
        return "Set up again in Mantissa's Settings > About"
    return f"{ME} --setup" + (f" --model {model}" if model else "")


def prebuilt_runs(cc: int, meta: dict) -> bool:
    """Whether the prebuilt engine runs on a GPU of compute capability `cc` (75 = sm_75): compiled for it or for an
    older GPU of the same generation (sm_86's code runs on an 8.9 card), or newer than its PTX's (the driver compiles
    that for the card)."""
    if any(int(x) // 10 == cc // 10 and int(x) <= cc for x in meta.get("archs") or []):
        return True
    return bool(meta.get("ptx")) and cc >= int(meta["ptx"])


def zfs_arc_gb(path: str = "/proc/spl/kstat/zfs/arcstats") -> float:
    """What ZFS's ARC holds above its floor (c_min), in GiB: it gives that back under pressure, as the page cache does,
    but MemAvailable leaves it out (#89); 0 without ZFS."""
    vals = {}
    try:
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) == 3 and p[0] in ("size", "c_min") and p[2].isdigit():
                    vals[p[0]] = int(p[2])
    except OSError:
        return 0.0
    if "size" not in vals or "c_min" not in vals:
        return 0.0
    return max(0, vals["size"] - vals["c_min"]) / 2**30


def mem_gb() -> tuple:
    """(total, available) RAM in GiB - the engine sizes its RAM tier from MemAvailable and ZFS's reclaimable ARC (on
    Windows ullAvailPhys)."""
    if WIN:
        m = S._memory_status()
        return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
    if sys.platform == "darwin":             # free + inactive + speculative pages: what a new program can take
        vm, total = S.out(["vm_stat"]), S.out(["sysctl", "-n", "hw.memsize"]).strip()
        page = re.search(r"page size of (\d+) bytes", vm)
        pages = sum(int(n) for n in re.findall(r"^Pages (?:free|inactive|speculative):\s+(\d+)", vm, re.M))
        return int(total or 0) / 2**30, pages * int(page.group(1) if page else 0) / 2**30
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024 / 2**30
    except (OSError, ValueError):
        pass
    avail = info.get("MemAvailable", 0.0)
    return info.get("MemTotal", 0.0), avail + zfs_arc_gb() if avail > 0 else avail


def existing(path: Path) -> Path:
    """`path`, or its nearest folder that exists (where it would be created)."""
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def rotational(path: Path) -> bool:
    """True when `path` is on a spinning disk (best effort: tools/pc_fit.py)."""
    return PF.drive_kind(path) == "hdd"


def short_of(family: str, gb: float, gpus: list, d: Path, experts_gib: float | None = None) -> None:
    """Before a download: the warning that the file is more than this PC holds, when it is (tools/pc_fit.py)."""
    if any(g.get("unified_memory") for g in gpus):
        return
    vram = sum(g["vram_gb"] for g in gpus)
    text = PF.warning(family, gb, mem_gb()[0], vram, experts_gib)
    if text:                                           # (the drive is asked only then: about a second on Windows)
        warn(PF.warning(family, gb, mem_gb()[0], vram, experts_gib, PF.drive_kind(d)))


def tool_version(exe: str) -> tuple:
    m = re.search(r"(\d+)\.(\d+)", S.out([exe, "--version"]))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def venv_tool(name: str):
    p = Path(sys.executable).parent / (name + (".exe" if WIN else ""))
    return str(p) if p.exists() else None


def pick_cmake():
    """CMake 3.24 or newer: the one pip put into .venv first, then the system's."""
    for c in (venv_tool("cmake"), shutil.which("cmake")):
        if c and tool_version(c) >= (3, 24):
            return c
    return None


def choose(question: str, intro: list, options: list, default: int, yes: bool, outro: list = ()) -> int:
    """The answer's index among `options`, each (label, note or None, about or None): a menu on the setup's screen
    (tools/setup_tui.py; `about` shows under the highlighted one), else the numbered list and the number typed."""
    if S.UI is not None and not yes:
        pick = S.UI.choose(question, intro, options, default, outro)
        if pick is not None:
            return pick
    say()
    for line in intro:
        say("  " + line)
    for i, (label, note, _) in enumerate(options, 1):
        say(f"  {i}) {label}" + (f"   ({note})" if note else ""))
    for line in outro:
        say("     " + line)
    return int(ask(question, [str(i) for i in range(1, len(options) + 1)], str(default + 1), yes)) - 1


def in_window() -> bool:
    """The setup runs in Mantissa for Windows' window (tools/setup_web.py), not on a terminal: what it says is shorter
    there - no commands, no options to type."""
    return bool(getattr(S.UI, "in_window", False))


def gpu_label(g) -> str:
    if g.get("unified_memory"):
        return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB shared with the system)"
    return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB)"


def nvcc_range(archs) -> tuple:
    """The CUDA toolkit versions that can build for these GPUs: (lowest, first too new or None)."""
    lo = (12, 8) if max(archs) >= 100 else (12, 0)  # Blackwell needs 12.8
    hi = (13, 0) if min(archs) < 75 else None       # CUDA 13 no longer compiles for Volta (sm_70) or Pascal (sm_6x)
    return lo, hi


def find_nvcc(archs, given=None) -> tuple:
    """(nvcc, version) for these GPUs: --nvcc, else the newest toolkit that can build for them (Strata's find_nvcc
    takes the newest of all, but CUDA 13 cannot build for Volta), else the newest found (reported as unfit), else
    (None, None)."""
    if given:
        return given, S.nvcc_version(given)
    return pick_nvcc([(c, S.nvcc_version(c)) for c in dict.fromkeys(c for c in nvcc_candidates() if c and Path(c).exists())],
                     archs)


def nvcc_candidates() -> list:
    """Every place a CUDA toolkit's nvcc may be (some do not exist): PATH, CUDA_PATH, the default install folders."""
    exe = "nvcc.exe" if WIN else "nvcc"
    cands = [shutil.which("nvcc"), os.environ.get("CUDA_PATH") and str(Path(os.environ["CUDA_PATH"]) / "bin" / exe)]
    if WIN:
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        return cands + [str(p / "bin" / exe) for p in sorted(base.glob("v*"))]
    cands += [str(p / "bin" / exe) for p in sorted(Path("/usr/local").glob("cuda*"))]
    return cands + [str(p / "bin" / exe) for p in sorted(Path("/opt").glob("cuda*"))] + ["/usr/bin/nvcc"]


def pick_nvcc(found, archs) -> tuple:
    """Of [(nvcc, version)], the newest that can build for `archs`, else the newest, else (None, None)."""
    found = sorted([f for f in found if f[1]], key=lambda f: f[1], reverse=True)
    lo, hi = nvcc_range(archs)
    fit = [f for f in found if f[1] >= lo and (hi is None or f[1] < hi)]
    return (fit or found or [(None, None)])[0]


def toolkit_hint(archs) -> str:
    if WIN:
        return ("NVIDIA's CUDA Toolkit 12.8 for Windows (the driver can stay as it is): "
                "https://developer.nvidia.com/cuda-12-8-0-download-archive" +
                (" - Volta (V100) and Pascal need 12.x, CUDA 13 dropped them" if min(archs) < 75 else ""))
    if min(archs) < 75:
        return ("Volta (V100) and Pascal need CUDA 12.x - Ubuntu 24.04: sudo apt-get install -y nvidia-cuda-toolkit "
                "(CUDA 12.0), "
                "or NVIDIA's cuda-toolkit-12-8 package: https://developer.nvidia.com/cuda-12-8-0-download-archive")
    if max(archs) >= 100:
        return "NVIDIA's cuda-toolkit-12-8 (or newer) package: https://developer.nvidia.com/cuda-downloads"
    return ("Ubuntu 24.04: sudo apt-get install -y nvidia-cuda-toolkit (CUDA 12.0), or NVIDIA's packages: "
            "https://developer.nvidia.com/cuda-downloads")


def cuda_lib_dirs(nvcc: str) -> list:
    """The toolkit's library folders for the engine's LD_LIBRARY_PATH (none for a distribution's /usr/bin/nvcc); on
    Windows its DLL folders (bin, and bin\\x64 in CUDA 13) for the engine's PATH."""
    if WIN:
        b = Path(nvcc).parent
        return [str(p) for p in (b, b / "x64") if p.is_dir()]
    base = Path(nvcc).resolve().parent.parent
    if base == Path("/usr"):
        return []
    return [str(p) for p in (base / "lib64", base / "targets" / "x86_64-linux" / "lib") if p.is_dir()]


# ------------------------------------------------------------------------------------------------ 1. the PC
def choose_gpus(a, found, min_cc: int = MIN_CC, family: str = "") -> list:
    """The GPUs the model runs on: --gpu / --gpus, else asked when several can share it (all of them recommended)."""
    byid = {g["index"]: g for g in found}
    usable = [g for g in found if int(g["arch"]) >= min_cc]
    if a.gpus or a.gpu is not None:
        try:
            want = [int(x) for x in str(a.gpus).split(",") if x.strip()] if a.gpus else [a.gpu]
        except ValueError:
            fail(f"--gpus takes GPU numbers as nvidia-smi numbers them, e.g. --gpus 0,1, not {a.gpus!r}")
        if not 1 <= len(want) <= MAX_GPUS or len(set(want)) != len(want):
            fail(f"Mantissa runs on one GPU or splits the model's layers across up to {MAX_GPUS}: --gpu 0, or "
                 "--gpus 0,1,2,3 (each number once)")
        for i in want:
            if i not in byid or int(byid[i]["arch"]) < min_cc:
                fail(f"GPU {i} cannot be used" + ("" if i in byid else " (not found)"),
                     "use one of: " + ", ".join(str(g["index"]) for g in usable))
        return [byid[i] for i in want]
    if not usable:
        fail("none of the GPUs can run this model",
             f"it needs an NVIDIA GPU of compute capability {min_cc / 10:.1f} or newer (" +
             ("V100 and newer)" if min_cc < 75 else "RTX 20 / T4 and newer)" if min_cc < 80 else
              "RTX 30 / A100 and newer)"))
    best = sorted(usable, key=lambda g: (-round(g["vram_gb"]), g["index"]))
    # A card with under a quarter of the biggest one's VRAM (a 2 GB display card beside 32 GB ones) still gets whole
    # layers of the split and runs out of memory at the pack; the automatic pick leaves it out (--gpus still takes it).
    small = [g for g in best[1:] if g["vram_gb"] < SMALL_GPU_SHARE * best[0]["vram_gb"]]
    for g in small:
        say(f"    {gpu_label(g)} is left out: too little VRAM beside the others for a part of the split "
            f"(--gpus takes it anyway)")
    best = [g for g in best if g not in small]
    if len(best) == 1:
        return best
    opts = ([best[:MAX_GPUS]] if len(best) > 2 else []) + [best[:2], best[:1]]
    labels = []
    for gs in opts:
        if len(gs) > 2:
            labels.append(f"all {len(gs)} together: GPUs " + ", ".join(str(g["index"]) for g in gs) +
                          f" ({sum(g['vram_gb'] for g in gs):.0f} GB of VRAM)")
        elif len(gs) == 2:
            labels.append(f"{gpu_label(gs[0])} + {gpu_label(gs[1])} together")
        else:
            labels.append(f"{gpu_label(gs[0])} only")
    intro = ["It can run on one GPU, or split the model's layers across several: each then caches the experts of "
             "its", "own layers, so together they hold more of them."]
    pick = choose("Which GPUs?", intro,
                  [(label, "recommended" if i == 0 else None, None) for i, label in enumerate(labels)], 0,
                  a.yes or a.check,
                  ["(--gpus picks any others, e.g. --gpus 0,2,5; a model with a draft block drafts tokens on two GPUs "
                   "or more)"] if len(best) > 2 and S.UI is None else [])   # (the plain setup's; not on the screen)
    return opts[pick]


def oomd_active() -> bool:
    """Linux: systemd-oomd runs (stock Ubuntu 22.04 and newer; it ends a session's whole scope when its memory pressure
    stays over 50% for 20 s - a long load's page-cache reclaim can do that, #497)."""
    if WIN or not sys.platform.startswith("linux"):
        return False
    return S.out(["systemctl", "is-active", "systemd-oomd"]).strip() == "active"


PAGE_FILE_WHERE = "System > About > Advanced system settings > Performance > Advanced > Virtual memory"


def check_pc(a) -> dict:
    step(1, "checking this PC")
    if not (WIN or sys.platform.startswith("linux")):
        fail("it runs on Linux and Windows", "the engine needs an NVIDIA GPU and CUDA")
    min_cc = MIN_CC
    pre = prebuilt()                                   # (Mantissa for Windows: the engine came compiled)
    if pre:
        min_cc = max(MIN_CC, min(int(x) for x in pre.get("archs") or [MIN_CC]))
    if S.is_wsl():
        warn("this is WSL2, which is not supported: WSL2's driver pins only about 1 GB of RAM for the GPU, and the "
             "engine's RAM tier pins tens of GB. Use a native Linux install.")
    found = S.gpus()
    if not found:
        fail("no NVIDIA GPU found" + ("" if in_window() else " (nvidia-smi did not answer)"),
             "Mantissa needs an NVIDIA GPU. If this PC has one, install its driver " +
             ("from https://www.nvidia.com/drivers" if WIN or in_window() else "(Ubuntu: sudo ubuntu-drivers install)") +
             f", restart, and run {ME} again")
    say("  NVIDIA GPUs:")
    for g in found:
        say(f"    {gpu_label(g)} - " + ("can be used" if int(g["arch"]) >= min_cc else
                                       f"too old (this model needs compute capability {min_cc / 10:.1f} or newer)"))
    chosen = choose_gpus(a, found, min_cc)
    archs = sorted({int(g["arch"]) for g in chosen})
    vram = sum(g["vram_gb"] for g in chosen)
    ok(("GPU: " + " + ".join(f"{g['name']}, {g['vram_gb']:.0f} GB" for g in chosen)) if in_window() else
       "using " + " + ".join(gpu_label(g) for g in chosen) +
       ("" if len(chosen) < 2 else f": the model's layers are split across the {len(chosen)}"))
    if any(g.get("unified_memory") for g in chosen):
        say("  the GPU's memory is the system's RAM: the engine fills it with the most-used experts and leaves the "
            "rest to the RAM tier and the SSD, so the free RAM at the start is what the pool can take")
    problems = []                                      # (what is wrong, how to fix it): all of them at once

    nvcc, nv = (None, None) if pre else find_nvcc(archs, a.nvcc)
    vcvars = None
    lo, hi = nvcc_range(archs)
    want = f"CUDA {lo[0]}.{lo[1]} or newer" + (
        f" but older than {hi[0]}.0 (CUDA 13 dropped Volta and Pascal)" if hi else "")
    if pre:
        # nothing to compile: no CUDA toolkit, C++ compiler or CMake - the GPUs must be ones it was compiled for
        cant = [g for g in chosen if not prebuilt_runs(int(g["arch"]), pre)]
        if cant:
            problems.append((", ".join(gpu_label(g) for g in cant) + " is not one of the GPUs this prebuilt engine was "
                             "compiled for (" + ", ".join(f"sm_{x}" for x in pre.get("archs") or []) + ")",
                             "set Mantissa up from its source instead (it compiles the engine for this GPU): "
                             "https://github.com/Rccrd12/mantissa#quick-start"))
        else:
            ok(f"engine: prebuilt ({pre['prebuilt']}, CUDA {pre.get('cuda', '13')}), nothing to compile")
    elif nvcc is None:
        problems.append((f"the CUDA toolkit (nvcc) is not installed; these GPUs need {want}", toolkit_hint(archs)))
    elif nv is None:
        problems.append((f"{nvcc} does not say its version (nvcc --version)", "pass the toolkit's nvcc with --nvcc"))
    elif nv < lo or (hi is not None and nv >= hi):
        problems.append((f"nvcc {nv[0]}.{nv[1]} ({nvcc}) cannot build for these GPUs; they need {want}",
                         toolkit_hint(archs) + " (toolkits can be installed side by side: the newest that fits is "
                                                "used, or pass one with --nvcc)"))
    else:
        ok(f"CUDA toolkit {nv[0]}.{nv[1]}: {nvcc}")

    drv = min(S.driver_major(g) for g in chosen)
    need_drv = int(pre.get("driver_min") or 580) if pre else 580 if nv and nv >= (13, 0) else 525
    if drv < need_drv:
        problems.append((f"the NVIDIA driver {chosen[0]['driver']} is too old: {need_drv} or newer is needed",
                         "install the newest driver from https://www.nvidia.com/drivers, restart, and run "
                         f"{ME} again" if WIN or in_window() else
                         "Ubuntu: sudo ubuntu-drivers install, then restart; or https://www.nvidia.com/drivers"))
    else:
        ok(f"NVIDIA driver {chosen[0]['driver']}")

    if pre:
        pass
    elif WIN:
        vcvars = S.find_vcvars(nvcc=nvcc)
        if vcvars is None:
            problems.append(("the C++ compiler (Visual Studio Build Tools, 'Desktop development with C++') is "
                             "not installed", "https://visualstudio.microsoft.com/visual-cpp-build-tools/ - in the "
                             "installer tick 'Desktop development with C++' (CUDA 12.x needs 2019 or 2022; "
                             + ("CUDA 12.x does not take 2026 - install 2022 alongside it, or use CUDA 13.2+"
                                if nv and nv < (13, 2) else "2026 works with CUDA 13.2 and newer") + ")"))
        else:
            ok(f"C++ compiler: Visual Studio Build Tools ({vcvars})")
    elif a.host_compiler:
        if shutil.which(a.host_compiler) is None:
            problems.append((f"--host-compiler {a.host_compiler} is not installed",
                             f"Ubuntu/Debian: sudo apt-get install -y {Path(a.host_compiler).name}"))
        else:
            ok(f"C++ compiler for nvcc: {a.host_compiler}")
    elif shutil.which("g++") is None:
        problems.append(("the C++ compiler (g++) is not installed", "Ubuntu/Debian: sudo apt-get install -y build-essential"))
    else:
        ok("C++ compiler: " + (S.out(["g++", "--version"]).splitlines() or ["g++"])[0])

    sc = None if pre else pick_cmake() or shutil.which("cmake")
    scv = tool_version(sc) if sc else (0, 0)
    if pre:
        pass
    elif scv >= (3, 24):
        ok(f"CMake {scv[0]}.{scv[1]}")
    else:
        ok((f"CMake {scv[0]}.{scv[1]} is older than 3.24" if sc else "no CMake on PATH") +
           ": a current one goes into .venv in step 3 (pip)")
    if not in_window():                                # (its own Python, there: nothing to say)
        ok(f"Python {sys.version.split()[0]} ({sys.prefix})")

    total, avail = mem_gb()
    ok(f"RAM: {total:.0f} GB, {avail:.0f} GB available now" +
       ("" if total >= 60 or MOE_SOURCE.get("family") == "llama" else " - more RAM keeps more experts close and is faster"))
    pf = S.page_file_gb()
    need_pf = int(vram + 8.999)   # the card's memory and the pinned RAM tier are both charged to RAM + page file
    short = []                                         # (what the choices' card says of this PC, whatever the model)
    if pf is not None and pf < need_pf:
        short = [{"text": f"Answers may be slower: Windows' page file is {pf:.0f} GB. Set it to {need_pf} GB or more in "
                          "Virtual memory, then restart.", "tip": PAGE_FILE_WHERE}]
        warn(f"answers may be slower: Windows' page file is {pf:.0f} GB. Set it to {need_pf} GB or more in "
             f"{PAGE_FILE_WHERE}, then restart" if in_window() else
             f"Windows' page file is {pf:.0f} GB; set it to at least {need_pf} GB. Under Windows every allocation on "
             f"the graphics card ({vram:.0f} GB here) and the engine's pinned RAM tier are both charged to RAM + page "
             f"file, so with {pf:.0f} GB the RAM tier stays about {need_pf - pf:.0f} GB short of your free RAM and "
             "those experts are read from the SSD (issue #20: 2.4-4.1 -> 8.4-11 tokens/s on an RTX 5090). \"System "
             f"managed\" can stay small (8 GB on a 128 GB PC): set a custom size of {need_pf} GB or more - System > "
             "About > Advanced system settings > Performance > Advanced > Virtual memory - and restart")
    if oomd_active() and total >= 128:
        warn("systemd-oomd is running: while a large RAM tier loads (the page cache reclaimed for minutes), it can "
             "end the terminal's whole session with nothing in dmesg (issue #497). Stop it for the run (sudo "
             "systemctl stop systemd-oomd) or exempt your session: docs/SETUP.md, 'Linux: systemd-oomd'")
    cpu, avx2, avx512 = S.cpu_info()
    if S.ARM:
        ok(f"CPU: {cpu} (ARM64, {cpu_limit.cpus()} threads; the expert kernels use ggml-cpu's NEON paths)")
    elif not avx2:
        warn(f"the CPU ({cpu}) has no AVX2: the engine runs, its CPU expert lane on ggml's own kernels (slower)")
    else:
        ok(f"CPU: {cpu} ({'AVX-512' if avx512 else 'AVX2'}, {cpu_limit.cpus()} threads)")

    if problems and in_window():                       # (the page shows a failure alone: what is wrong, what to do)
        fail("; ".join(what for what, _ in problems),
             ". ".join(f"{how[:1].upper()}{how[1:]}" for _, how in problems))
    if problems:
        say()
        for what, how in problems:
            say(f"  [X]  {what}")
            say(f"       {how}")
        fail("something the engine needs is missing (above)",
             f"install it and run {ME} again - this script installs nothing system-wide")
    return {"backend": "cuda", "gpus": chosen, "archs": archs, "nvcc": nvcc,
            "vcvars": str(vcvars) if WIN else None, "short": short}


# ------------------------------------------------------------------------------------------------ 2. choices
def context_label(n: int) -> str:
    """A context size as the menus show it: 32768 -> "32K", 1048576 -> "1M"."""
    return f"{n // 1048576}M" if n % 1048576 == 0 else f"{n // 1024}K"


def context_about(n: int) -> str | None:
    """What to know of a small context before choosing it: the web chat's first message takes about 3,950 tokens, its
    instructions and tools."""
    return "about half goes to the chat's own instructions" if n <= 8192 else None


def qwen4_tier(vram_gib: float) -> dict:
    """Qwen4-35B-A3B's settings for a GPU with this much VRAM (GiB; a layer split: the GPUs' sum): {"context",
    "reserve_mib", "prefill", "small"} - QWEN4_TIERS; "small" when the card is under QWEN4_MIN_VRAM_GIB."""
    for top, ctx, reserve, prefill in QWEN4_TIERS:
        if vram_gib < top and (vram_gib > 0 or ctx == QWEN4_DEFAULT_CONTEXT):   # (0: not known - the measured row)
            break
    return {"context": ctx, "reserve_mib": reserve, "prefill": prefill, "small": 0 < vram_gib < QWEN4_MIN_VRAM_GIB}


def qwen4_vram_gib(gpus: list) -> float:
    """The VRAM the tiers go by: the chosen GPUs' sum (a layer split shares the model), 0 for a GPU whose memory is the
    system's (no tier: its "VRAM" is the RAM)."""
    if any(g.get("unified_memory") for g in gpus):
        return 0.0
    return sum(float(g.get("vram_gb") or 0) for g in gpus)


def ballast_gib(a) -> float:
    """GiB of VRAM a test takes away (MANTISSA_BALLAST_MIB: the engine holds it from the start, so an 8 GB card acts as a
    6 or 4 GB one): from --env, else the environment.  The tiers go by what is left."""
    v = parse_env(getattr(a, "env", None) or []).get(N.read_as("MANTISSA_BALLAST_MIB"))
    if v is None:
        v = os.environ.get("MANTISSA_BALLAST_MIB")
    try:
        return max(0.0, float(v) / 1024.0) if v else 0.0
    except ValueError:
        return 0.0


def check_small_gpu(a, vram_gib: float) -> None:
    """A card under QWEN4_MIN_VRAM_GIB: the setup stops before anything is built or downloaded - Qwen4-35B-A3B does
    not start there (measured on a 4 GB card: its fixed weights take all the VRAM, the head finds none)."""
    if not qwen4_tier(vram_gib)["small"]:
        return
    later = setup_again("inkling-2-mini")
    fail(f"this GPU has {vram_gib:.0f} GB of VRAM, and Qwen4-35B-A3B needs at least "
         f"{QWEN4_MIN_VRAM_GIB + 0.5:.0f} GB",
         f"set up Inkling 2 Mini instead, which runs on this GPU: {later}" if IK2_EXE.exists() else
         "use Inkling 2 Mini on this GPU (about 20 tok/s measured on 4 GB): docs/INKLING2-MINI.md, or the Windows "
         "download in the releases")


def choose_context(a, prev_ctx, contexts=QWEN4_CONTEXTS, recommended=QWEN4_DEFAULT_CONTEXT, memory=None) -> int:
    """The context: --context, else asked - each size with the memory its KV cache takes (memory(size) -> text), the
    one for this PC's VRAM recommended."""
    if a.context:
        return a.context
    default = prev_ctx if prev_ctx in contexts else recommended
    most = getattr(a, "context_most", None)
    if most:                                           # (another_model_route: answered already, for another model)
        return min(default, max([c for c in contexts if c <= most] or [min(contexts)]))
    pick = choose("Context?", ["How much text the model sees at once: the chat, files, tool output.",
                               "A longer one takes more memory, and answers get a little slower."],
                  [(f"{context_label(c)} tokens", "recommended" if c == recommended else None,
                    memory(c) if memory else None) for c in contexts],
                  contexts.index(default), a.yes)
    return contexts[pick]


def qwen4_kv_text(ctx: int, vram: float, quant: str = QWEN4) -> str:
    """What a context's KV cache takes on this card, as the context's menu says it."""
    kv, resident = qwen4_kv(ctx, vram)
    if resident:
        return (f"{qwen_kv_gb(resident, quant):.1f} GB of VRAM + {qwen_kv_gb(ctx - resident, quant):.1f} GB of RAM "
                "for its memory")
    return f"{qwen_kv_gb(ctx, quant, kv):.1f} GB of VRAM for its memory"


def shard_names(m: dict, pattern: str | None = None) -> list:
    """A download's files under their names on Hugging Face: a GGUF's shards, or a model's every file."""
    if "files" in m and pattern is None:
        return list(m["files"])
    return [(pattern or m["file"]).format(i=i, n=m["shards"]) for i in range(1, m["shards"] + 1)]


def old_names(m: dict) -> list:
    """The names a model's files had on Hugging Face before ("was", newest first), each as its list of shards."""
    return [shard_names(m, p) for p in m.get("was") or []]


def hf_name(m: dict, local: Path) -> str:
    """A local file's name on Hugging Face (a file under an earlier name downloads from, and checks against, it)."""
    for names in old_names(m):
        if local.name in names:
            return shard_names(m)[names.index(local.name)]
    return local.name


def config_family(cfg: dict) -> str:
    """"qwen" for a config of the `mantissa` engine's Qwen path, "ik2" for Inkling (mantissa_quants.family_of: the server
    reads configs by it too)."""
    return Q.family_of(cfg)


# each model's name on the setup's screen, under its logo (Qwen's: the model, whichever of its files - never its id)


# ------------------------------------------------------------------------------------------------ 3. tools
def tools_step(a, packages=PY_PACKAGES) -> Path:
    """The Python packages (into .venv) and llama.cpp's source at the pinned commit - listed, and asked, first."""
    step(3, "Python packages and llama.cpp's source")
    pre = prebuilt()
    if pre:   # (Mantissa for Windows: its Python came with the packages, and nothing is compiled - no CMake or Ninja)
        packages = [p for p in packages if p not in ("cmake", "ninja")]
    stamp = Path(sys.prefix) / ".strata-pip.json"          # S.pip_install's record of what it installed
    have = read_json(stamp) if stamp.exists() else []
    need = [p for p in packages if p not in (have if isinstance(have, list) else [])]
    llama = Path(a.llama_dir).expanduser().resolve() if a.llama_dir else ROOT / "third_party" / "llama.cpp"
    # (the prebuilt engine needs only gguf-py, for the pack builder: it came with it)
    llama_ok = (llama / "gguf-py").is_dir() and (bool(pre) or (llama / "ggml" / "CMakeLists.txt").exists())
    if a.llama_dir and not llama_ok:
        fail(f"{llama} is not a llama.cpp checkout (its ggml/ and gguf-py/ folders are missing)")
    downloads = []
    if need:
        downloads.append("Python packages from PyPI into .venv: " + ", ".join(need) + " (roughly 50-100 MB)")
    if not llama_ok:
        downloads.append(f"llama.cpp's source at the pinned commit {S.LLAMA_CPP_COMMIT[:10]} from GitHub, "
                         f"{S.LLAMA_CPP_ZIP} (tens of MB): ggml for the engine build, gguf-py for the pack builder")
    if downloads:
        say("  This step downloads:")
        for d in downloads:
            say("    - " + d)
        if ask("  Download them now?", ["y", "n"], "y", a.yes) != "y":
            fail("nothing was downloaded", f"run {ME} again when you are ready (or pass --llama-dir with a "
                                           f"llama.cpp checkout at commit {S.LLAMA_CPP_COMMIT[:10]})")
    S.pip_install(list(packages), "the Python packages" if in_window() else ", ".join(packages))
    if not llama_ok:
        llama = S.get_llama_cpp()
    if not in_window():
        ok(f"llama.cpp {S.LLAMA_CPP_COMMIT[:10]}: {llama}")
    return llama


# ------------------------------------------------------------------------------------------------ 4. the engine
def cached_generator():
    """The CMake generator build/ was configured with before (another one cannot be used there), or None."""
    m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", (BUILD / "CMakeCache.txt").read_text(errors="replace"), re.M) \
        if (BUILD / "CMakeCache.txt").exists() else None
    return m.group(1).strip() if m else None


def arch_setting(archs) -> str:
    """CMAKE_CUDA_ARCHITECTURES for these GPUs: the compute capabilities of the cards choose_gpus() took, by name -
    never "native", which also builds for every other card in the PC (a Quadro P400 display card beside V100s: sm_61,
    which the kernels cannot be compiled for)."""
    return ";".join(str(x) for x in archs)


def toolkit_root_defs(nvcc) -> list:
    """CUDAToolkit_ROOT for the toolkit whose nvcc builds the engine.  Without it CMake can take cudart and cuBLAS from
    another toolkit: with --nvcc /opt/cuda-13.0/bin/nvcc on Ubuntu 24.04 that also has the distribution's CUDA 12.0
    (nvidia-cuda-toolkit), the engine was compiled with the 13.0 headers but linked libcudart.so.12 from
    /usr/lib/x86_64-linux-gnu.  The distribution's own nvcc (/usr/bin) keeps CMake's search as before (Strata #1359)."""
    root = Path(nvcc).resolve().parent.parent
    return [] if root == Path("/usr") else [f"-DCUDAToolkit_ROOT={root}"]


def compile_engine(archs, gpu_ids, nvcc, host_compiler, llama: Path, src: str, soft=False,
                   target: str = "mantissa") -> dict | None:
    """cmake configure + build of the `mantissa` target in build/; the exact commands are
    printed as they run.  soft: an update's rebuild (refresh_engine) - a failure stops with the reason and says that
    the engine from before is not started (#805)."""
    def stop(what):
        msg = f"the engine build stopped while {what} (the reason is above)"
        hint = ("common causes: 'unsupported Microsoft Visual Studio version' - CUDA 12.x needs Visual Studio 2019 or "
                "2022 (its Build Tools are enough; only CUDA 13.2 and newer take 2026);" if WIN else
                "common causes: 'unsupported GNU version' - install an older g++ your CUDA accepts (e.g. g++-13) and run "
                "again (it is found by itself), or pass --host-compiler g++-13;") + (
                "\n       'Unsupported gpu architecture compute_70' (or compute_61) - CUDA 13 cannot build for Volta "
                "or Pascal, install CUDA 12.x;\n       the compiler killed (out of memory) - close programs and run it "
                "again "
                "(it continues)")
        if soft:
            # (not the engine compiled before: it is from the older source, and this version's server and config
            #  start it with settings it may not know or silently ignore - #805)
            fail("Mantissa's NVIDIA engine changed with this update, and " + msg + ": the engine from before does not "
                 "match this version, so it is not started",
                 hint + "\n       fix the reason, then start Mantissa again (it compiles again)")
        fail(msg, hint)

    cmake = pick_cmake()
    if cmake is None:
        return stop(f"looking for CMake 3.24+ (pip installs one into .venv: run {ME} --setup)")
    gen = cached_generator()
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and gen in (None, "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    cuda_archs = arch_setting(archs)
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
             "-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
             "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_BUILD_TESTS=OFF",
             f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc), f"-DSTRATA_GGML_DIR={llama}"]
    if S.ARM and S.arm_cpu_arch():
        conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    if host_compiler:
        conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(host_compiler) or host_compiler}")
    # (CMake's compiler checks see only the chosen cards, numbered as nvidia-smi numbers them)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(str(i) for i in gpu_ids))
    # nvcc takes 2-4 GB per job on the big kernels: half the threads, and no more jobs than RAM / 4 GB
    jobs = max(2, min(cpu_limit.cpus() // 2, int(mem_gb()[0] // 4) or 2))
    build = [cmake, "--build", str(BUILD), "--target", target, "-j", str(jobs)]
    say("  Compiling the engine for " + ", ".join(f"sm_{x}" for x in archs) +
        " (10-30 minutes the first time, a few minutes after an update) ...")
    stopped = cmake_steps(conf, build, env, "build-mantissa.bat", nvcc=nvcc)
    if stopped:
        return stop(stopped)
    # the targets compiled from this source for these GPUs
    old = read_json(STAMP)
    same = old.get("src") == src and old.get("archs") == archs and old.get("nvcc") == nvcc
    meta = {"src": src, "archs": archs, "gpu_ids": list(gpu_ids), "nvcc": nvcc, "host_compiler": host_compiler,
            "llama": str(llama), "lib_dirs": cuda_lib_dirs(nvcc), "date": time.strftime("%Y-%m-%d %H:%M"),
            "targets": sorted({target} | (set(old.get("targets") or ["mantissa"]) if same else set()))}
    STAMP.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    ok(f"engine compiled: {exe_for_target(target)}")
    return meta


def cmdline(cmd) -> str:
    """One command as a line of a Windows .bat."""
    return " ".join(f'"{x}"' if re.search(r'[\s;&|<>^()]', str(x)) else str(x) for x in cmd)


def shell_join(cmd) -> str:
    """One command as it is typed here: a POSIX shell, or Windows' cmd."""
    return cmdline(cmd) if WIN else shlex.join(cmd)


def path_unquoted(value: str) -> str:
    """A Windows PATH with the double quotes taken out of its entries (an entry that is quoted because it holds a ';'
    is left out: it cannot be written without them)."""
    entries, cur, quoted = [], [], False
    for ch in value:
        if ch == '"':
            quoted = not quoted
        elif ch == ";" and not quoted:
            entries.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    entries.append("".join(cur))
    return ";".join(e for e in entries if ";" not in e)


def vs_env(env=None) -> dict:
    """The environment for a .bat that calls Visual Studio's vcvars64.bat: PATH's entries without quotes.  A quoted
    entry with a parenthesis in it - "C:\\Program Files (x86)\\NVIDIA Corporation\\PhysX\\Common", as some installers
    write it - stops vcvars64.bat at once with '\\NVIDIA was unexpected at this time.' and the build or the toolkit
    probe with it (issue #251); Windows finds the same programs without the quotes."""
    env = dict(os.environ if env is None else env)
    for k in [k for k in env if k.upper() == "PATH"]:
        if '"' in env[k]:
            env[k] = path_unquoted(env[k])
    return env


def msvc_tools_dir(vcvars) -> str:
    """The MSVC toolset folder vcvars64.bat sets up (<Visual Studio>/VC/Tools/MSVC/<its default version>), or the Visual
    Studio folder when the default version cannot be read; with / and in lower case, to compare paths."""
    vcvars = Path(vcvars)
    vs = vcvars.parents[3] if len(vcvars.parents) > 3 else vcvars.parent
    try:
        ver = (vcvars.parent / "Microsoft.VCToolsVersion.default.txt").read_text(encoding="utf-8-sig").strip()
    except OSError:
        ver = ""
    tools = vs / "VC" / "Tools" / "MSVC" / ver if ver else vs
    return str(tools).replace("\\", "/").rstrip("/").lower()


def forget_other_msvc(build_dir: Path, vcvars) -> bool:
    """Clear build_dir's CMake cache when it was configured with another Visual Studio's (or another MSVC version's)
    cl.exe than vcvars sets up now: the cache keeps the compiler it found first, so after a second Visual Studio was
    installed the headers and libraries came from one toolset and cl.exe / link.exe from the other, and the link
    failed with LNK1120 (__std_rotate, __std_min_element_*: Maya #1367).  True when it was cleared."""
    cache = build_dir / "CMakeCache.txt"
    try:
        text = cache.read_text(errors="replace")
    except OSError:
        return False
    m = re.search(r"^CMAKE_CXX_COMPILER:[A-Z]+=(.*)$", text, re.M)
    cached = m.group(1).strip().replace("\\", "/").lower() if m else ""
    if not cached.endswith("/cl.exe"):              # (none recorded yet, or not MSVC's: nothing to compare)
        return False
    want = msvc_tools_dir(vcvars)
    if cached.startswith(want + "/"):
        return False
    say(f"  {build_dir.name}/ was configured with another Visual Studio's compiler ({m.group(1).strip()}); its CMake "
        "cache is cleared so this build uses the one found now")
    cache.unlink(missing_ok=True)
    shutil.rmtree(build_dir / "CMakeFiles", ignore_errors=True)
    return True


def cmake_steps(conf, build, env, bat_name: str, vcvars=None, nvcc=None) -> str | None:
    """CMake's configure, then its build (once more when that stops: it continues where it stopped).  None when both
    worked, else what stopped.  On Windows both run in a .bat that first calls Visual Studio's vcvars64.bat - the
    compiler's environment - the way Strata's setup.py builds there (cmake_build).  `nvcc` says which toolkit the
    CUDA build uses: its release decides whether a VS 2026-only PC is usable (S.find_vcvars)."""
    if not WIN:
        if run(conf, env=env, check=False).returncode != 0:
            return "configuring"
        if run(build, env=env, check=False).returncode != 0:
            say("  (the build stopped - trying it once more: it continues where it stopped)")
            if run(build, env=env, check=False).returncode != 0:
                return "compiling"
        return None
    vcvars = vcvars or S.find_vcvars(nvcc=nvcc)
    if vcvars is None:
        return "looking for Visual Studio's C++ compiler (the Build Tools with 'Desktop development with C++')"
    if "-B" in conf[:-1]:
        forget_other_msvc(Path(conf[conf.index("-B") + 1]), vcvars)
    bat = ROOT / bat_name
    bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{cmdline(conf)} || exit /b 3\r\n{cmdline(build)} && exit /b 0'
                   '\r\necho   (the build stopped - trying it once more: it continues where it stopped)\r\n'
                   f'{cmdline(build)} || exit /b 4\r\n', encoding="utf-8")
    say(f"  > {bat}   (Visual Studio's environment, then:)")
    say("  > " + cmdline(conf))
    say("  > " + cmdline(build))
    rc = run(["cmd", "/c", str(bat)], env=vs_env(env), check=False, echo=False).returncode
    return None if rc == 0 else "compiling" if rc == 4 else "configuring"


PROBE_CU ="""#include <cmath>
#include <string>
#include <vector>
__global__ void k(float* x) { x[0] = rsqrtf(x[0]) + sinf(x[1]) + expf(x[2]) + __expf(x[3]) + sqrtf(x[4]); }
int main() { std::vector<std::string> v(1); return (int) std::cos(0.0) - 1 + (int) v.size() - 1; }
"""


def toolchain_for(archs, nvcc_given: str | None, hc_given: str | None) -> tuple:
    """(nvcc, host compiler or None for the default) that compile the engine's kind of CUDA here.  Every installed
    toolkit that can build for these GPUs (newest first; --nvcc alone if given) with the default g++, then each
    installed g++-N (newest first; --host-compiler alone if given), on a small file the way the engine compiles:
    C++20 and the math functions the kernels use.  A toolkit refuses a g++ newer than it supports, and a newer
    glibc's own rsqrtf/sinpi declarations clash with older CUDA headers - nothing but trying tells which pair works
    on a given system.  On Windows the compiler is Visual Studio's (in its vcvars64.bat environment): only the
    toolkits are tried."""
    import tempfile

    if nvcc_given:
        nvccs = [nvcc_given]
    else:
        seen, found = set(), []
        for c in nvcc_candidates():
            if c and Path(c).exists() and os.path.realpath(c) not in seen:
                seen.add(os.path.realpath(c))
                found.append((c, S.nvcc_version(c)))
        lo, hi = nvcc_range(archs)
        nvccs = [c for c, v in sorted((f for f in found if f[1]), key=lambda f: f[1], reverse=True)
                 if v >= lo and (hi is None or v < hi)]
    hcs = [None] if WIN else [hc_given] if hc_given else [None] + sorted(
        {q.name for d in ("/usr/bin", "/usr/local/bin") for q in Path(d).glob("g++-[0-9]*")
         if re.fullmatch(r"g\+\+-\d+", q.name)}, key=lambda n: -int(n[4:]))
    say("  Finding a CUDA toolkit and C++ compiler that build the engine here ...")
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "probe.cu"
        src.write_text(PROBE_CU, encoding="utf-8")
        for nv in nvccs:
            vcvars = S.find_vcvars(nvcc=nv) if WIN else None   # which VS a toolkit takes is in its release (S.find_vcvars)
            for c in hcs:
                cmd = [nv, "-std=c++20", "-c", str(src), "-o", str(Path(t) / "probe.o")] + \
                      (["-ccbin", shutil.which(c) or c] if c else [])
                if vcvars:                             # cl.exe is on PATH only inside Visual Studio's environment
                    bat = Path(t) / "probe.bat"
                    bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{cmdline(cmd)}\r\n', encoding="utf-8")
                    cmd = ["cmd", "/c", str(bat)]
                if subprocess.run(cmd, capture_output=True, text=True,
                                  env=vs_env() if vcvars else None).returncode == 0:
                    ok(f"{nv} with " + ("Visual Studio's C++ compiler" if WIN else c or "the default g++"))
                    return nv, c
    warn("no installed CUDA toolkit and C++ compiler pair compiled a test file: the build will show why (" +
         toolkit_hint(archs) + ")")
    return (nvccs[0] if nvccs else nvcc_given), hc_given


def build_step(a, pc, llama: Path, target: str = "mantissa") -> dict:
    step(4, "the engine")
    pre = prebuilt()
    if pre:                                            # (Mantissa for Windows: check_pc saw it runs on these GPUs)
        exe = exe_for_target(target)
        if not exe.exists():
            fail(f"this Mantissa came without the engine {exe.name}", "install Mantissa again")
        ok("engine: ready for this GPU, nothing to compile" if in_window() else
           f"engine: prebuilt for " + ", ".join(f"sm_{x}" for x in pre.get("archs") or []) + f": {exe}")
        return pre
    src = S.source_hash(S.ENGINE_SOURCES)              # src/, include/, third_party/ggml, CMakeLists.txt
    meta = read_json(STAMP)
    exe = exe_for_target(target)
    if (exe.exists() and not a.rebuild and meta.get("src") == src and set(pc["archs"]) <= set(meta.get("archs", []))
            and target in (meta.get("targets") or ["mantissa"])
            and (not a.nvcc or a.nvcc == meta.get("nvcc"))
            and (not a.host_compiler or a.host_compiler == meta.get("host_compiler"))):
        ok(f"engine already compiled for " + ", ".join(f"sm_{x}" for x in meta["archs"]) + f": {exe}")
        return meta
    nvcc, hc = toolchain_for(pc["archs"], a.nvcc, a.host_compiler)
    pc["nvcc"] = nvcc or pc["nvcc"]
    return compile_engine(pc["archs"], [g["index"] for g in pc["gpus"]], pc["nvcc"], hc, llama, src, target=target)


def engine_step(a, pc: dict, target: str, g: dict) -> Path:
    """Inkling's and Gemma 4's step 4: their engine - the one Mantissa for Windows came with (prebuilt), else compiled
    here as Qwen's is (step 3's llama.cpp source and Python packages first, then build_step's CMake target, kept in
    build/MANTISSA-BUILD.json's "targets").  Returns llama.cpp's source (the vision encoder's build needs it)."""
    llama = ROOT / "third_party" / "llama.cpp" if prebuilt() else tools_step(a)
    build_step(a, pc, llama, target)
    ok(f"engine: {exe_for_target(target).name}, for {g['name']}")
    return llama


def refresh_engine(cfg: dict) -> None:
    """At a start: the engine's source changed since it was compiled (a git pull) - compile what changed."""
    meta = read_json(STAMP)
    exe = Path(cfg["exe"]).resolve()
    target = next((t for t in ENGINE_TARGETS if exe_for_target(t).resolve() == exe), None)
    if not meta or target is None or meta.get("prebuilt"):   # (prebuilt: a new release installs a new one)
        return
    src = S.source_hash(S.ENGINE_SOURCES)
    if meta.get("src") == src and target in (meta.get("targets") or ["mantissa"]):
        return
    say("  The engine's source changed since it was compiled (an update): compiling what changed ...")
    nvcc, llama = meta.get("nvcc"), Path(meta.get("llama") or ROOT / "third_party" / "llama.cpp")
    if not nvcc or not Path(nvcc).exists() or not (llama / "ggml" / "CMakeLists.txt").exists():
        # (the engine from before would run under this version's server and config: not started - #805)
        fail(f"the engine changed with this update, but the CUDA compiler ({nvcc}) or llama.cpp's source "
             f"({llama}) it was compiled with is gone: the engine from before does not match this version, so it is "
             "not started",
             f"{ME} --setup --rebuild finds the compiler and compiles the engine again")
    gpu_ids = meta.get("gpu_ids") or (cfg.get("gpu") if isinstance(cfg.get("gpu"), list) else [0])
    compile_engine(meta["archs"], gpu_ids, nvcc, meta.get("host_compiler"), llama, src, soft=True, target=target)


# ------------------------------------------------------------------------------------------------ 5. the model
def shard_set(first: Path) -> list:
    """All files of a split GGUF from its first one (<name>-00001-of-0000N.gguf), or just the file."""
    m = SHARD_RE.search(first.name)
    if not m:
        return [first]
    n, stem = int(m.group(2)), first.name[:m.start()]
    return [first.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def incomplete(path: Path):
    """Why this GGUF file is not whole, or None when it is: as long as its own tensor directory says (the same test
    as Strata's check_shards, without stopping).  Reads the header only."""
    if not path.exists():
        return "missing"
    from gguf_reader import GGUFFile
    try:
        g = GGUFFile(path)
    except Exception as e:                             # noqa: BLE001 - a partial header raises anything
        return f"not a whole GGUF file ({e})"
    # a shard of metadata alone (unsloth's first: the tokenizer, no tensors) is whole at its header's end - its writer
    # leaves out the alignment padding no data follows (#83), and the engine reads it so
    need = (g.data_start + max(t.offset + (t.expected_bytes() or 0) for t in g.tensors) if g.tensors
            else g.header_end)
    have = path.stat().st_size
    return None if have >= need else f"short: {have:,} of {need:,} bytes"


def file_incomplete(m: dict, path: Path):
    """Why a download's file is not whole, or None when it is: a GGUF by its own tensor directory (incomplete), an
    model's file listed by size, by its published size."""
    if "files" not in m:
        return incomplete(path)
    if not path.exists():
        return "missing"
    have, want = path.stat().st_size, m["files"][hf_name(m, path)]
    return None if have == want else f"{have:,} of {want:,} bytes"


def sha256_ok(path: Path, want, tick=None) -> bool:
    """`want`: the published sha256, or a list of them - a file published again with only its header changed (v1.0.28:
    the architecture spelled as llama.cpp spells it) keeps the earlier download valid.  tick(bytes): as it reads."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
            if tick:
                tick(len(b))
    return h.hexdigest() in [w.lower() for w in ([want] if isinstance(want, str) else want)]


def bytes_bar(shown: str, size: int):
    """tick(n): n more bytes of `size` read, written or copied - the setup's bar ("<shown>: 12.3 / 27.1 GB", its share
    in front), now and then; tick(None) ends it."""
    done, last = [0], [0.0]

    def tick(n) -> None:
        if n is None:
            S.progress(None)
            return
        done[0] += n
        if time.monotonic() - last[0] >= 0.5 or done[0] >= size:
            last[0] = time.monotonic()
            share = "" if in_window() else f" ({100 * done[0] // max(1, size)}%)"
            S.progress(f"{shown}: {done[0] / 1e9:.1f} / {size / 1e9:.1f} GB{share}", min(1.0, done[0] / max(1, size)))
    return tick


def drive_search():
    """looking(folders, where, done) for MI.search: the folders read so far, and as its bar the share of the drives'
    folders read (MI.scan's `done`: 1 once every folder was read; never behind the share of the longest the search may
    take, MI.SCAN_BUDGET)."""
    def looking(folders: int, where: Path, done: float) -> None:
        S.progress(f"looking on the drives: {folders:,} folders ({str(where)[:60]})", done)
    return looking


LOOKED: dict = {"places": [], "stopped": False}       # the window's last search: where it looked, stopped or not


def look_on_pc(wanted: list, verify, whole: bool = False, exclude=(), mine=()) -> tuple:
    """MI.search for the model's steps: (found, other) as it returns them.  On a terminal as always: where other apps
    keep the files, then every drive (a few minutes at most).  In Mantissa's window the search is on the page, place by
    place, with a button that stops it (S.UI.searching, S.UI.search_stop): by itself only the usual places
    (MI.common_places, under `mine` - Mantissa's models folders, looked at already), every drive (MI.whole_pc_places)
    only when `whole`, the user's choice.  LOOKED: the places looked in, and whether the user stopped it."""
    if not (in_window() and hasattr(S.UI, "searching")):
        found, other = MI.search(wanted, verify, progress=drive_search(), exclude=exclude)
        S.progress(None)
        return found, other
    stop = S.UI.search_stop
    stop.clear()
    places = MI.whole_pc_places() if whole else MI.common_places()
    rows = [] if whole else [{"label": "Mantissa's models", "path": str(x), "state": "none", "folders": 0} for x in mine[:1]]
    rows += [{"label": label, "path": str(next((r for r in roots if r.is_dir()), roots[0])), "state": "wait",
              "folders": 0} for label, roots in places]
    first = len(rows) - len(places)
    spec = {"whole": whole, "t0": time.time(), "places": rows, "folders": 0, "where": "", "frac": None,
            "stopping": False}
    started = time.monotonic()

    def show() -> None:
        spec["stopping"] = stop.is_set()
        S.UI.searching(spec)

    found, other = ({}, []) if whole else MI.search(wanted, verify, roots=[], exclude=exclude)   # (other apps' own places)
    try:
        for i, (label, roots) in enumerate(places):
            row = rows[first + i]
            here = [r for r in roots if r.is_dir()]
            left = [w for w in wanted if w["key"] not in found]
            if stop.is_set() or not left:
                row["state"] = "skip"
                continue
            if not here:
                row["state"] = "missing"
                continue
            row["state"], spec["where"] = "run", str(here[0])
            show()

            def tick(folders: int, where: Path, done: float, row=row, i=i) -> None:
                row["folders"], spec["where"] = folders, str(where)
                if whole:
                    spec["frac"] = min(1.0, (i + done) / len(places))
                show()

            budget = max(1.0, MI.WHOLE_BUDGET - (time.monotonic() - started)) if whole else MI.QUICK_BUDGET
            got, no = MI.search(left, verify, roots=here, budget=budget, progress=tick, exclude=exclude,
                                depth=MI.SCAN_DEPTH if whole else MI.QUICK_DEPTH, cancel=stop.is_set, others=False,
                                away=None if whole else ())
            found.update(got)
            other += no
            row["state"] = "found" if got else "stopped" if stop.is_set() else "none"
            spec["folders"] += row["folders"]
            show()
        show()                                         # (the places after a stop, or after all was found: not searched)
    finally:
        S.UI.searching(None)
    LOOKED.update(places=[r["label"] for r in rows if r["state"] in ("none", "found", "stopped")],
                  stopped=stop.is_set())
    return found, other


def looked_in() -> str:
    """Where the window's last search looked, as the card after it says it."""
    if LOOKED["stopped"]:
        return "You stopped the search."
    p = LOOKED["places"]
    return f"Mantissa looked in {', '.join(p[:-1])} and {p[-1]}." if len(p) > 1 else \
        f"Mantissa looked in {p[0]}." if p else "Mantissa looked in the usual places."


VERIFIED = ".mantissa-verified.json"                   # in a model folder: the files whose sha256 matched, by size and time


def sha256_checked(path: Path, want) -> bool:
    """sha256_ok, read once: a file that matched is remembered (VERIFIED) with its size and modification time, and not
    read again until either changes."""
    book = read_json(path.parent / VERIFIED)
    st = path.stat()
    seen = book.get(path.name) or {}
    if seen.get("size") == st.st_size and seen.get("mtime_ns") == st.st_mtime_ns:
        return True
    say(f"  checking {path.name}'s sha256 ...")
    tick = bytes_bar(f"checking {path.name}", st.st_size)
    try:
        if not sha256_ok(path, want, tick):
            return False
    finally:
        tick(None)
    book[path.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    try:
        (path.parent / VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")
    except OSError:
        pass
    return True


def import_catalog(models: Path) -> list:
    """Every published model file Mantissa's setup would put under the models folder, for --import-model: {"label": the
    model's folder, "rel": the file's place, "size": its published size (None for a GGUF the table lists by sha256
    only), "sha": the accepted sha256 values}, with the layout the setup downloads into."""
    import contextlib
    import io
    cat = []

    def add(label: str, base: str, names: dict, sizes: dict | None = None):
        for name, sha in names.items():
            cat.append({"label": label, "rel": f"{base}/{name}", "size": (sizes or {}).get(name),
                        "sha": [x.lower() for x in ([sha] if isinstance(sha, str) else sha)]})

    def entry(label: str, base: str, m: dict):
        if m.get("files"):
            add(label, base, m["sha256"], m["files"])
        else:                                          # (a GGUF: shards, the sha256 per name)
            add(label, base, {n: m["sha256"][n] for n in shard_names(m) if n in m["sha256"]})

    quiet = contextlib.redirect_stdout(io.StringIO())

    def tolerant(make, *args):                         # (a manifest that is not published yet: fail() exits)
        try:
            with quiet:
                return make(*args)
        except (SystemExit, OSError, KeyError, ValueError):
            return None
    for quant, (qdir, _, _) in QWEN_UNSLOTH.items():
        q = tolerant(qwen_entry, quant)
        if q:
            entry(qdir, qdir, q)
            v = tolerant(qwen_vision_model, quant)
            if v:
                entry(qdir, f"{qdir}/vision", v)
    # Inkling 2 Mini (the Windows release's and Lumo's): no revision pinned, so by its name and its GGUF header, in
    # <models>/Inkling-2-Mini where Lumo and the release look; its vision tower only beside it
    cat.append({"label": INKLING_DIR, "rel": f"{INKLING_DIR}/{INKLING_FILE}", "size": None, "sha": [],
                "names": [INKLING_FILE], "check": "inkling2", "least": 10 * 10**9})
    cat.append({"label": INKLING_DIR, "rel": f"{INKLING_DIR}/{INKLING_LUMO_MMPROJ}", "size": None, "sha": [],
                "names": [INKLING_LUMO_MMPROJ], "check": "", "least": 10**8, "beside": f"{INKLING_DIR}/{INKLING_FILE}"})
    return cat


def import_model(a, folders) -> int:
    """--import-model <folder or file> ...: find the published model files there by their size and sha256 (whatever
    the downloader named them, in whatever subfolders, also a Hugging Face cache's blobs/snapshots; Inkling's by name
    and header), and use them where they are: hard-linked into the models folder's layout (the same drive), linked
    to (another drive), or copied (--copy, or a yes) when no link can be made; then print what was found, what is
    missing and what did not match.  Nothing is moved or deleted.  Lumo passes the files it found this way."""
    srcs = [Path(os.path.abspath(Path(f).expanduser())) for f in ([folders] if isinstance(folders, str) else folders)]
    for f, src in zip([folders] if isinstance(folders, str) else folders, srcs):
        if not src.exists():
            fail(f"{f} is not there", f"{ME} --import-model <the folder with the downloaded files, or the files>")
    have = configs()
    inst = (read_json(have[0]).get("installer") or {}) if have else {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst["models_dir"]) if inst.get("models_dir") else
              Path(inst["data_dir"]) / "models" if inst.get("data_dir") else N.own_models_dirs(ROOT)[0])
    cat = import_catalog(models)
    say(f"  Looking in {', '.join(map(str, srcs))} for Mantissa's model files (by size and sha256, not by name); "
        f"they are used from {models}")
    files = []
    for src in srcs:
        if src.is_dir():
            files += MI.files_under(src)
        else:
            files.append((src, src.resolve(), src.stat().st_size))   # (a cache's link: found by its name)
    got = MI.find(srcs[0], cat, progress=say, files=files)
    placed, shared = MI.choose(got["found"])
    if not placed and not shared:
        warn("none of the files there is one of Mantissa's model files")
    for path, _, size, hits in placed:
        say(f"  found  {path.name}  ({size / 1e9:.2f} GB)  ->  {hits[0]['rel']}" +
            (f" (+{len(hits) - 1} more places)" if len(hits) > 1 else ""))
    for path, labels in shared:
        say(f"  shared {path.name}: used by several models ({', '.join(labels[:3])}, ...) and none of them is in this "
            "folder - left where it is (the setup downloads it with the model)")
    have_lines, missing_lines = MI.report_lines(cat, placed, models)
    for label, absent in missing_lines:
        if absent:
            say(f"  missing for {label}: " + ", ".join(absent[:6]) + (f" and {len(absent) - 6} more" if len(absent) > 6 else ""))
        else:
            say(f"  {label}: every file is here")
    skipped = [(p, s) for p, s in got["unmatched"] if s >= (1 << 20)]
    if skipped:
        say(f"  {len(skipped)} file(s) there did not match any published file and are left alone"
            + (" (a download that is not finished, another version, or another model):" if len(skipped) <= 20 else
               " - the first 20:"))
        for p, s in skipped[:20]:
            say(f"      {p}  ({s / 1e9:.2f} GB)" if s >= 1e8 else f"      {p}  ({s / 1e6:.1f} MB)")
    if not placed:
        return 1
    linked = copied = 0
    skipped_now, unlinked = [], []
    for path, real, size, hits in placed:
        r = MI.place(path, real, size, hits, models, bool(a.copy), say)
        linked, copied = linked + r["linked"], copied + r["copied"]
        skipped_now += r["skipped"]
        if r["unlinked"]:
            unlinked.append((path, real, size, r["unlinked"]))
    if unlinked and not a.copy:
        say()
        say(f"  {len(unlinked)} file(s) are on another drive than {models} and no link to them can be made there" +
            (" (Windows: that needs Developer Mode)" if WIN else "") + ": they can only be copied - the original "
            "stays, so the space is used twice.")
        if ask("  Copy them? (y/n)", ["y", "n"], "n", a.yes) == "y":
            for path, real, size, entries in unlinked:
                r = MI.place(path, real, size, entries, models, True, say)
                copied += r["copied"]
                skipped_now += r["skipped"] + [f"{path.name}: not copied to {models}" for _ in r["unlinked"]]
        else:
            skipped_now += [f"{p} is on another drive: pass --copy to copy it into {models} (the original stays)"
                            for p, _, _, _ in unlinked]
    for line in skipped_now:
        warn(line)
    ok(f"{linked} file(s) used where they are (linked), {copied} copied into {models}; they are recorded as verified "
       "(no second check)")
    say(f"  Now run {ME} --setup and pick the model (or {ME} --setup --model <name>): the files are used where they are.")
    return 0


def file_url(m: dict, name: str) -> str:
    """A download's file on Hugging Face: from the model's repo, or the one its "sources" names for it.  "hub_names": a
    file whose name on the Hub is not its name here."""
    repo, revision = (m.get("sources") or {}).get(name) or (m["repo"], m["revision"])
    folder = (m.get("source_folders") or {}).get(name, m["folder"]) if name in (m.get("sources") or {}) else m["folder"]
    return hf_url(repo, revision, folder, (m.get("hub_names") or {}).get(name, name))


def hf_token() -> str | None:
    """The user's Hugging Face token, for a gated repo's files (download_gguf.json's "gated"): HF_TOKEN (or
    HUGGING_FACE_HUB_TOKEN), else the one `hf auth login` saved (<HF_HOME, or ~/.cache/huggingface>/token)."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    try:
        t = (Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token").read_text(
            encoding="utf-8").strip()
    except OSError:
        return None
    return t or None


# curl's part of every model download: resume a file where it stopped, and give up on a connection that stalls (under
# 1 KB/s for a minute) so it is run again instead of hanging
CURL_RESUME = ["-C", "-", "--speed-limit", "1024", "--speed-time", "60", "--connect-timeout", "30"]
DL_JOBS = 4         # files fetched at once (Hugging Face sends several streams faster than one)
DL_STUCK = 30       # runs of curl in a row that add nothing to a file before the setup gives up on it
DL_QUIET = 8        # seconds without a new byte before the page says so, when no curl has failed yet


def curl_drops_auth(curl: str) -> bool:
    """Whether this curl leaves a custom Authorization header out of a redirect to another host (7.58.0 and later -
    a gated repo's files redirect to its CDN, which must not get the token); False when its version cannot be read."""
    try:
        out = subprocess.run([curl, "--version"], capture_output=True, text=True, timeout=20).stdout
        v = tuple(int(x) for x in re.match(r"curl (\d+)\.(\d+)", out).groups())
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
        return False
    return v >= (7, 58)


def download_trouble(errors: list, quiet: float) -> str:
    """What stops a download that gets no bytes, as its line says it: errors, what its curls ended with since the last
    byte ("curl: (6) Could not resolve host: ..."); quiet, the seconds since then.  "": nothing does."""
    if not errors and quiet < DL_QUIET:
        return ""
    status = next((m.group(1) for m in (re.search(r"returned error: (\d+)", e) for e in reversed(errors)) if m), None)
    if status == "429":
        return "Hugging Face is busy, trying again"
    if status:
        return f"Hugging Face answers with error {status}, trying again"
    if any("(23)" in e for e in errors):               # (curl's write error: the disk, not the network)
        return "the file can't be written, check the disk"
    return "Hugging Face doesn't answer, check the connection"


def fetch_files(m: dict, shards: list, missing: list, urls: dict) -> None:
    """The missing files with curl, DL_JOBS at a time, each resumed where it stopped and run again whenever its
    connection drops or stalls - a download stopped half way (a dropped line, Ctrl+C, a restart) loses nothing: the
    next run continues every file from its size on disk.  One line says how far the model is.  A gated repo's ("gated"):
    the token in an Authorization header, read by curl from a file only the user can read (not on its command line)."""
    want = {s: (m.get("files") or {}).get(hf_name(m, s)) for s in shards}
    auth = None
    token = hf_token() if m.get("gated") else None
    queue, running = list(missing), {}
    try:   # (from here: whatever happens, the finally removes the token's file)
        if token:
            import tempfile
            auth = Path(tempfile.mkdtemp(prefix="mantissa-hf-")) / "header"   # (mkdtemp's folder: the user's alone)
            fd = os.open(auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"Authorization: Bearer {token}\n")
        total = sum(want.values()) if all(want.values()) else m.get("download_gb", 0) * 1e9
        size = lambda s: s.stat().st_size if s.exists() else 0   # noqa: E731
        stuck, after, start_size = {s: 0 for s in missing}, {s: 0.0 for s in missing}, {}
        t0, base, last = time.time(), sum(size(s) for s in shards), 0.0
        most, grew, errors = base, t0, []              # (the most bytes seen, when, what curl said since then)
        while queue or running:
            now = time.time()
            for s in [q for q in queue if after[q] <= now][:max(0, DL_JOBS - len(running))]:
                queue.remove(s)
                start_size[s] = size(s)
                cmd = ["curl", "-sS", "-L", "--fail"] + (["-H", f"@{auth}"] if auth else []) + CURL_RESUME + \
                    ["-o", str(s), urls[s]]
                running[s] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.PIPE)
            time.sleep(1)
            for s, p in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[s]
                err = (p.communicate()[1] or b"").decode(errors="replace").strip().splitlines()
                have = size(s)
                if want[s] is not None and have > want[s]:   # (more than the file: its tail is wrong - start it over)
                    s.unlink()
                    have = 0
                if want[s] is None and rc == 0 or want[s] is not None and have == want[s]:
                    continue
                errors.append(err[-1] if err else f"curl exit code {rc}")
                stuck[s] = 0 if have > start_size[s] else stuck[s] + 1
                if stuck[s] >= DL_STUCK:
                    S.progress()
                    fail(f"the download of {s.name} keeps stopping without progress "
                         f"({err[-1] if err else f'curl exit code {rc}'})",
                         f"check the connection, then run {ME} --download-model again: it continues where it stopped")
                after[s] = time.time() + min(60, 5 * stuck[s])   # (again at once after progress, slower when stuck)
                queue.append(s)
            if time.time() - last > 2 or not (queue or running):
                last = time.time()
                have = sum(size(s) for s in shards)
                if have > most:
                    most, grew, errors = have, last, []
                trouble = download_trouble(errors, last - grew) if queue or running else ""
                rate = (have - base) / max(1e-3, last - t0)
                eta = (total - have) / rate if rate > 0 and total > have else 0
                left = (f" · {int(eta // 3600)} h {int(eta % 3600 // 60):02d} min left" if eta >= 3600 else
                        f" · {max(1, int(eta // 60))} min left" if eta else "")
                share = f" ({100 * have / total:.0f}%)" if total and not in_window() else ""   # (the window: its bar)
                S.progress(f"{have / 1e9:.1f} / {total / 1e9:.1f} GB{share} · " + (
                    trouble or f"{rate / 1e6:.0f} MB/s{left}" +
                    ("" if in_window() else f" · {len(running)} files at once")), have / total if total else None)
    finally:
        for p in running.values():   # (stopped half way: no curl keeps writing behind the setup's back)
            p.terminate()
        if auth is not None:
            auth.unlink(missing_ok=True)
            try:
                auth.parent.rmdir()
            except OSError:
                pass
        S.progress()


def disk_of(path: Path):
    """An id of the disk path is on (its st_dev)."""
    return os.stat(path).st_dev


def linked_downloads(m: dict, d: Path, missing: list) -> dict:
    """The part of a download that lands on another disk than d's: a shard that is a link (a symlink, on Windows too)
    to a file on that disk is written there, not into d.  {the folder it lands in: (GB free on that disk, GB still to
    download into it)}; only for the GGUFs whose shard sizes the manifest lists (m["files"])."""
    out: dict = {}
    if "files" not in m:
        return out
    try:
        home = disk_of(existing(d))
    except OSError:
        return out
    for s in missing:
        if not s.is_symlink():
            continue
        try:
            target = Path(os.path.realpath(s))
            where = existing(target.parent)
            if disk_of(where) == home:
                continue
            have = target.stat().st_size if target.exists() else 0
            need = max(0, m["files"].get(hf_name(m, s), 0) - have) / 1e9
            free = shutil.disk_usage(where).free / 1e9
        except (OSError, KeyError):
            continue
        prev = out.get(str(where), (free, 0.0))
        out[str(where)] = (free, prev[1] + need)
    return out


def offer_download(a, quant: str, d: Path, shards: list, m: dict | None = None, extra_gb: float = 0,
                   addon: bool = False, optional: bool = False) -> bool:
    """Shows what would be downloaded - the source, the size, the exact commands - and downloads only after a yes
    (or --download-model; or --yes for an addon: a few GB the model already here drafts with, its yes the recommended
    answer).  False: nothing was downloaded; after an addon or an optional file the setup goes on without it, and its
    step says what that means.  In Mantissa's window the question says only what, how
    much (extra_gb: what the setup downloads after it, counted in) and where - the rest goes to the log - and its yes
    is the yes of the setup's downloads after it too."""
    missing = [s for s in shards if file_incomplete(m, s)]
    urls = {s: file_url(m, hf_name(m, s)) for s in shards}
    on_disk = sum(s.stat().st_size for s in shards if s.exists()) / 1e9
    remaining = max(0.0, m["download_gb"] - on_disk)
    free = shutil.disk_usage(existing(d)).free / 1e9
    curl = shutil.which("curl")
    if curl and m.get("gated") and not curl_drops_auth(curl):   # (an old curl would send the token on to the CDN)
        curl = None
    cmds = [["mkdir"] + ([] if WIN else ["-p"]) + [str(d)]] + \
        [["curl", "-L", "--fail", "--retry", "5"] + CURL_RESUME + ["-o", str(s), urls[s]] for s in missing]
    say(f"  {quant}: {m['about']}.")
    say(f"  Source: https://huggingface.co/{m['repo']}" + (f" (folder {m['folder']}/)" if m["folder"] else "") +
        (f" (branch {m['branch']})" if m.get("branch") else "") + "; the files' own license applies.")
    for repo in dict.fromkeys(r for r, _ in (m.get("sources") or {}).values()):
        names = [n for n, (r, _) in m["sources"].items() if r == repo]
        say(f"  And from https://huggingface.co/{repo}: " + ", ".join(names))
    token = hf_token() if m.get("gated") else None
    if m.get("gated"):
        say(f"  The repo is gated: accept its terms at https://huggingface.co/{m['repo']} with your account; the download "
            "sends your Hugging Face token (" + ("found" if token else "none found here") + ").")
    say(f"  The model is {m['download_gb']:.1f} GB in {len(shards)} file{'s' if len(shards) != 1 else ''}; "
        f"{len(missing)} still to download, about "
        f"{remaining:.0f} GB, into")
    say(f"    {d}   ({free:.0f} GB free there)")
    also = float(m.get("also_gb") or 0)   # (what the setup downloads after it, beside it: the space for both)
    if also:
        say(f"  Then {m.get('also_what', 'more files')}: {also:.0f} GB more.")
    linked = linked_downloads(m, d, missing)   # (a shard that is a link to another disk lands on that disk)
    here = remaining - sum(need for _, need in linked.values())
    for where, (gb_free, need) in linked.items():
        say(f"    {need:.0f} GB of it, linked from there, into {where}   ({gb_free:.0f} GB free)")
    if free < here + also + 3:
        fail(f"not enough free space in {d}: about {here + also + 3:.0f} GB are needed (the model" +
             (f", {m.get('also_what', 'more files')}" if also else "") + " + its pack)",
             "free some space, or choose a folder on another drive: Try again asks for it" if in_window() else
             f"free some space, or put the model on another drive: {ME} --setup --models-dir " +
             (r"D:\Mantissa-models" if WIN else "/path/on/nvme"))
    for where, (gb_free, need) in linked.items():
        if gb_free < need + 3:
            fail(f"not enough free space in {where}: about {need + 3:.0f} GB of the model are linked into it from {d}",
                 "free some space there, or link the files to another drive")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads experts from these files while it answers - use an "
             "NVMe SSD (--models-dir)")
    say("  The exact commands (resumable: running them again continues an interrupted download):")
    bearer = '-H "Authorization: Bearer %HF_TOKEN%" ' if WIN else '-H "Authorization: Bearer $HF_TOKEN" '
    for c in cmds:   # (a gated repo's: the token as the shell expands it, never the token itself)
        line = shell_join(c)
        say("    " + ("curl " + bearer + line[5:] if m.get("gated") and c[0] == "curl" else line))
    if "files" in m:                                   # (--gguf-dir takes GGUF files only)
        say(f"  You can also run them yourself (or download the files any other way into that folder), then run {ME}")
        say("  again.")
    else:
        say("  You can also run them yourself (or download the files any other way into that folder, or pass")
        say(f"  --gguf-dir <folder with the files>), then run {ME} again.")
    say(f"  Files you downloaded with another program, under any names: {ME} --import-model <their folder> finds them")
    say("  by size and sha256 and links them into place; nothing is moved.")
    if not curl:
        warn("curl is not installed" + ("" if WIN else " (sudo apt-get install -y curl)") + ": if you say yes, the "
             "same URLs are downloaded with Python instead (also resumable)")
    if m.get("gated") and not token and missing:
        fail(f"{m['repo']} is gated and no Hugging Face token was found",
             f"accept its terms at https://huggingface.co/{m['repo']}, then set HF_TOKEN (a read token from "
             f"https://huggingface.co/settings/tokens) or run `hf auth login`, and run {ME} again")
    if not a.download_model and not (addon and getattr(a, "yes", False)) and not (
            window_download(a, quant, remaining + extra_gb, d, free) if in_window() else
            ask(f"  Download about {remaining:.0f} GB now with these commands? (y/n)", ["y", "n"], "n", False) == "y"):
        if not (addon or optional):
            say()
            say(f"Nothing was downloaded. When the files are in place, run {ME} again "
                f"({ME} --download-model downloads them without asking).")
        return False
    d.mkdir(parents=True, exist_ok=True)
    say(f"  Downloading {quant if quant.startswith('the ') else 'the model'} ...")
    if curl:
        fetch_files(m, shards, missing, urls)
    for s in missing:
        if not curl:
            S.download(urls[s], s, headers={"Authorization": f"Bearer {token}"} if token else None)
        why = file_incomplete(m, s)
        if why:
            fail(f"{s.name} after the download: {why}", f"delete it and run {ME} --download-model again")
        want = m["sha256"].get(hf_name(m, s))
        if want and not sha256_checked(s, want):
            s.unlink(missing_ok=True)                  # complete by size but damaged: kept, it would pass as done
            fail(f"{s.name}: the sha256 does not match the published one (the file was removed)",
                 f"run {ME} --download-model again")
        ok(f"{s.name} downloaded")
    return True


def window_download(a, what: str, gb: float, d: Path, free: float) -> bool:
    """offer_download's question in Mantissa's window: what, how much, where - Download or Not now.  A yes stands for
    the setup's other downloads (the vision tower, the drafter): they are not asked again."""
    model = not what.startswith("the ")
    name = re.sub(r"\s*\(\d+ GB\)$", "", what)
    yes = S.UI.confirm(f"Download {'the model' if model else what} now?",
                       [("Model" if model else "What", name), ("Size", f"about {max(1, round(gb))} GB"),
                        ("Folder", f"{d}  ({free:.0f} GB free)")], "Download", "Not now")
    if yes:
        a.download_model = True
    return bool(yes)


# ------------------------------------------------------------------------------------------------ 6. the pack
def pack_source(pack: Path):
    """The first .gguf file a pack indexes (native_experts.txt's header names it), or None (no pack there)."""
    try:
        with open(pack / "native_experts.txt", encoding="utf-8") as f:
            m = re.search(r"absolute offsets in ([^,)]+)", f.readline())
    except OSError:
        return None
    return m.group(1) if m else None


PACK_SOURCES = "sources.json"                      # in a pack: its model files' sizes and times when it was built


def pack_stale(pack: Path, shards: list):
    """Why a pack no longer matches its model files, or None.  The pack holds where every tensor sits in them: a file
    that changed after the pack was built leaves those places wrong (#155: a pack built while a download manager was
    still filling files it had created at full size indexed regions with no data yet, and the engine answered garbage,
    fast).  A pack from before the record (PACK_SOURCES): a model file written after the pack's index counts."""
    rec = read_json(pack / PACK_SOURCES).get("files")
    if rec:
        old = {r.get("name"): r for r in rec}
        for s in shards:
            r, st = old.get(s.name) or {}, s.stat()
            if r.get("size") != st.st_size or r.get("mtime_ns") != st.st_mtime_ns:
                return f"{s.name} changed after the pack was built"
        return None
    try:
        built = (pack / "native_experts.txt").stat().st_mtime
    except OSError:
        return None
    late = [s.name for s in shards if s.stat().st_mtime > built + 60]
    return f"{late[0]} was written after the pack was built" if late else None


def stamp_pack(pack: Path, shards: list) -> None:
    """The model files' sizes and times into the pack (PACK_SOURCES), for pack_stale."""
    files = [{"name": s.name, "size": s.stat().st_size, "mtime_ns": s.stat().st_mtime_ns} for s in shards]
    try:
        (pack / PACK_SOURCES).write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")
    except OSError:
        pass


def compile_vision(pc, meta, llama: Path, src: str) -> bool:
    """mantissa-vision: llama.cpp's mtmd at the pinned commit with what it needs changed (tools/vision/mtmd_patch.py,
    idempotent), for the same GPUs and toolkit as the engine."""
    cmake = pick_cmake()
    if cmake is None:
        return False
    run([sys.executable, str(ROOT / "tools" / "vision" / "mtmd_patch.py"), str(llama)])
    gen = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", (VBUILD / "CMakeCache.txt").read_text(errors="replace"), re.M) \
        if (VBUILD / "CMakeCache.txt").exists() else None
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and (gen is None or gen.group(1).strip() == "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    archs = meta.get("archs") or pc.get("archs") or []
    nvcc = meta.get("nvcc") or pc["nvcc"]
    conf += ["-S", str(ROOT / "tools" / "vision"), "-B", str(VBUILD), "-DCMAKE_BUILD_TYPE=Release",
             f"-DLLAMA_DIR={llama}", "-DSTRATA_VISION_CUDA=ON",
             "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(str(x) for x in archs),
             f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc)]
    if S.ARM and S.arm_cpu_arch():
        conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    if meta.get("host_compiler"):
        conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(meta['host_compiler']) or meta['host_compiler']}")
    jobs = max(2, min(cpu_limit.cpus() // 2, int(mem_gb()[0] // 4) or 2))
    say("  Compiling the vision encoder (llama.cpp's image library with ggml's CUDA kernels: 10-20 minutes, once) ...")
    if cmake_steps(conf, [cmake, "--build", str(VBUILD), "--target", "mantissa-vision", "-j", str(jobs)],
                   None, "build-mantissa-vision.bat", nvcc=nvcc):
        return False
    VSTAMP.write_text(json.dumps({"src": src, "archs": archs, "llama": str(llama), "backend": "cuda",
                                  "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")
    return VEXE.exists()


# ------------------------------------------------------------------------------------------------ 8. config + start
def parse_env(items) -> dict:
    env = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            fail(f"--env takes KEY=VALUE, e.g. --env MANTISSA_EXPERT_RAM_GB=16, not {it!r}")
        env[N.read_as(k)] = v                          # (in memory under the name the code reads; MANTISSA_ on disk)
    return env


def write_run_script(cfg_path: Path, port: int) -> Path:
    """run-<config>.sh (.bat): this config's start through mantissa.py - on its screen in a terminal (its loading and
    dashboard), else (--plain, or no terminal: a service) the server's text as it prints."""
    cmd = [sys.executable, str(HERE / "mantissa.py"), "--config", str(cfg_path), "--port", str(port)]
    if WIN:
        script = ROOT / f"run-{cfg_path.stem}.bat"
        script.write_text(f'@echo off\r\nrem starts the Mantissa dashboard and API (written by mantissa.py; {ME} does '
                          f'the same)\r\ncd /d "{ROOT}" || exit /b 1\r\n{cmdline(cmd)} %*\r\n', encoding="utf-8")
        return script
    script = ROOT / f"run-{cfg_path.stem}.sh"
    script.write_text("#!/bin/sh\n# starts the Mantissa dashboard and API (written by mantissa.py; ./mantissa.sh does the "
                      "same)\ncd " + shlex.quote(str(ROOT)) + " || exit 1\nexec " + shlex.join(cmd) + ' "$@"\n',
                      encoding="utf-8")
    script.chmod(0o755)
    return script


# The server's own settings in a config, set from the dashboard or by hand: a setup again keeps them from the config
# before (Project Maya #1089: a setup again lost the port the page had moved to, the model management, the idle
# unload, the loop guard, the output limit fitted to the context and the thinking budget) - a --port / --host /
# --api-key given to this setup wins.
SERVER_KEYS = ("host", "port", "api_key", "cors_origins", "mcp_servers", "model_management", "idle_unload_s",
               "loop_guard", "fit_max_tokens", "qwen_tool_call_recovery")


def keep_server_settings(cfg: dict, old: dict, a) -> list:
    """SERVER_KEYS of the config before into `cfg`, and the thinking budget the dashboard's field set (with its mark in
    `installer`, which a setup writes anew); a --port / --host / --api-key given now wins.  The keys kept."""
    given = {"port": getattr(a, "port", None), "host": getattr(a, "host", None),
             "api_key": getattr(a, "api_key", None)}
    kept = []
    for k in SERVER_KEYS:
        if (old or {}).get(k) is None or given.get(k):
            continue
        if cfg.get(k) != old[k]:
            kept.append(k)
        cfg[k] = old[k]
    if (old.get("installer") or {}).get("thinking_budget_set") and old.get("thinking_budget") is not None:
        cfg["thinking_budget"] = old["thinking_budget"]
        cfg.setdefault("installer", {})["thinking_budget_set"] = True
        kept.append("thinking_budget")
    return kept


def keep_args(old: list, new: list, flags: tuple) -> list:
    """The engine arguments `flags` as the old config had them (edited by hand, or written by an earlier setup):
    their values replace the new ones, or are added.  `new` is changed in place; what was kept is returned."""
    kept = []
    for flag in flags:
        if flag not in old[:-1]:
            continue
        v = old[old.index(flag) + 1]
        if flag in new[:-1]:
            if new[new.index(flag) + 1] == v:
                continue
            new[new.index(flag) + 1] = v
        else:
            new += [flag, v]
        kept.append(f"{flag} {v}")
    return kept


def speed_calibration(cfg_path: Path, why: str = "") -> bool:
    """The speed calibration: the DFlash 2 drafter against the MTP drafter when the config has both
    (qwen_dflash2_calibration), then - when the MTP drafter is the one kept - the MTP drafter or none
    (qwen_draft_calibration), measured on this PC."""
    if qwen_dflash2_calibration(cfg_path):
        return True
    return bool(qwen_draft_calibration(cfg_path) is not None)


def drafting_choice(a, drafter: str, minutes: str) -> str:
    """How a setup settles its drafter: "measure" (the speed calibration), or the user's own choice without
    measuring - "on" (draft with it) or "off".  --drafting, or --no-speed-calibration (= on), else asked; --yes
    measures."""
    if getattr(a, "drafting", None):
        return a.drafting
    if getattr(a, "no_speed_calibration", False):
        return "on"
    if in_window():
        pick = choose("Measure the drafter?", [f"{drafter[:1].upper() + drafter[1:]} guesses a few words ahead, which "
                                               "can make answers faster. Mantissa can measure whether it does on "
                                               f"this PC: {minutes} minutes."],
                      [("Measure it", "recommended", None), ("Use it without measuring", None, None),
                       ("Don't use it", None, None)], 0, a.yes)
        return ("measure", "on", "off")[pick]
    say()
    say(f"  {drafter}: Mantissa can measure on this PC whether drafting makes answers faster ({minutes} minutes, the")
    say("  model loaded twice), or you choose now and skip the measuring.")
    r = ask("  m = measure, y = draft with it, n = no drafting (m/y/n)", ["m", "y", "n"], "m", a.yes)
    return {"m": "measure", "y": "on", "n": "off"}[r]


DFLASH2_FLAGS = ("--dflash2", "--dflash2-vocab", "--dflash2-t", "--dflash2-weights", "--dflash2-tap")   # (serve/models.py's)
DRAFT_SWITCH = "--draft-switch"                    # Drafting Auto: the MTP and DFlash 2 take turns (serve/models.py's)
DRAFTER_MARGIN = 0.05                              # the other drafter replaces the config's only when this much faster


def drop_flag(args: list, name: str) -> None:
    """The flag `name` and its value out of args (in place)."""
    if name in args[:-1]:
        i = args.index(name)
        del args[i:i + 2]


def dflash2_flags(args: list) -> list:
    """The DFlash 2 flags in args, with their values (a config keeps them in "dflash2_off" while the MTP drafter or
    none drafts: the dashboard's Drafting can switch DFlash 2 on again)."""
    out = []
    for f in DFLASH2_FLAGS:
        if f in args[:-1]:
            out += [f, args[args.index(f) + 1]]
    return out


def without_dflash2(args: list) -> list:
    """args (in place) drafting with the MTP drafter instead of DFlash 2: none of its flags, the MTP drafter's windows
    (--spec: Q.qwen4_mtp_spec - 8 from Qwen's updated MTP layer, 2 from the one before), without Drafting Auto's cap."""
    if DRAFT_SWITCH in args:
        drop_flag(args, "--mtp-max-t")
    if "--dflash2" in args[:-1] and "--spec" in args[:-1]:
        mtp = args[args.index("--mtp") + 1] if "--mtp" in args[:-1] else None
        args[args.index("--spec") + 1] = str(Q.qwen4_mtp_spec(mtp))
    for f in DFLASH2_FLAGS:
        drop_flag(args, f)
    while DRAFT_SWITCH in args:                        # (Drafting Auto needs DFlash 2)
        args.remove(DRAFT_SWITCH)
    return args


def with_dflash2(args: list, flags: list) -> list:
    """args (in place) drafting with DFlash 2 instead of the MTP drafter: its flags (a config's "dflash2_off") and its
    windows."""
    drop_flag(args, "--mtp-max-t")                     # (Drafting off: the MTP's)
    if "--spec" in args[:-1]:
        args[args.index("--spec") + 1] = str(QWEN4_DFLASH2_SPEC)
    args += flags
    return args


def keep_drafting(cfg_path: Path, on: bool) -> None:
    """The user's choice instead of the speed calibration: the config drafts with its drafter (on) or not, and
    installer.mtp_calibration records the choice - so a start does not measure by itself (--calibrate measures any
    time)."""
    cfg = read_json(cfg_path)
    args = cfg.get("args") or []
    if not (on and DRAFT_SWITCH in args):              # (Drafting Auto's cap stays)
        drop_flag(args, "--mtp-max-t")
    if "--mtp" not in args[:-1]:   # (the server needs the drafter loaded either way)
        args += ["--mtp", str(Path(args[args.index("--pack") + 1]) / "mtp")]
    if not on:
        if dflash2_flags(args):                        # (kept: the dashboard's Drafting can switch it on again)
            cfg["dflash2_off"] = dflash2_flags(args)
        without_dflash2(args)
        args += ["--mtp-max-t", "1"]
    cfg.setdefault("installer", {})["mtp_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                           "skipped": "chosen", "kept": "mtp" if on else "none"}
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    drafter = "the DFlash 2 drafter" if "--dflash2" in args[:-1] else "the MTP drafter"
    ok(f"speed calibration skipped: {'drafts with ' + drafter if on else 'decodes without drafting'}, as chosen")


def server_command(cfg_path: Path, a) -> tuple:
    """The dashboard's server for an installed config: (its command, its environment, what the setup's screen shows of
    it).  The engine is compiled again first when its source changed (an update)."""
    cfg = read_json(cfg_path)
    try:
        old_env = any(str(k).startswith(N.OLD) for k in
                      json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("env") or {})
    except (OSError, ValueError, AttributeError):
        old_env = False
    if old_env:
        cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    # (Qwen's engine reads a pack; Inkling's, mantissa-ik2.exe, the GGUF itself: --model, no pack)
    gguf = next((Path(args[args.index(f) + 1]) for f in ("--model", "--gguf") if f in args[:-1]), None)
    model = (pack, "the pack") if pack is not None or gguf is None else (gguf, "the model file")
    for p, what in ((Path(cfg.get("exe", "")), "the engine"), model,
                    (Path(cfg.get("tokenizer", "")) / "vocab.json", "the tokenizer")):
        if what == "the tokenizer" and config_family(cfg) == "llama":   # (llama.cpp reads the GGUF's)
            continue
        if p is None or not p.exists():
            fail(f"{cfg_path.name}: {what} is missing ({p})", f"run {ME} --setup to repair it")
    # a model file changed after its pack was built (pack_stale, #155): the pack's places in it are wrong
    src = pack_source(pack) if pack is not None else None
    if src is not None and all(s.exists() for s in shard_set(pack.parent / src)):
        why = pack_stale(pack, shard_set(pack.parent / src))
        if why is not None:
            fail(f"{cfg_path.name}: {why}, so its index of where the tensors sit is wrong",
                 f"run {ME} --setup --repack to build it again (a few minutes)")
        if not (pack / PACK_SOURCES).exists():
            stamp_pack(pack, shard_set(pack.parent / src))
    cfg_path.touch()                                   # the most recently used model
    refresh_engine(cfg)
    port = a.port or cfg.get("port") or 8080
    host = a.host or cfg.get("host") or "127.0.0.1"
    key = a.api_key or cfg.get("api_key")
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mantissa", "--config", str(cfg_path),
           "--port", str(port)]
    if a.host:
        cmd += ["--host", a.host]
    if a.api_key:
        cmd += ["--api-key", a.api_key]
    if a.gpus or a.gpu is not None:                    # this start only, on these cards
        cmd += ["--gpu", str(a.gpus or a.gpu)]
    if (WIN or sys.platform == "darwin" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) \
            and os.environ.get("MANTISSA_OPEN", "0" if server_zip() else "1") != "0":
        cmd.append("--open")                           # a desktop: the browser opens when the model is ready (0: after
        #                                                the app's update - its page reloads by itself)
    if os.environ.get("MANTISSA_START_UNLOADED") == "1":
        cmd.append("--start-unloaded")                 # (Mantissa for Windows: the page at once, the model when chosen)
    here = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    ctx = EC.value(EC.running(cfg).get("args"), "--max-context")   # (on llama.cpp in place of its engine: llama.cpp's)
    gpus = str(a.gpus or a.gpu if a.gpus or a.gpu is not None else cfg.get("gpu", 0)).strip("[]").split(",")
    info = {"model": cfg.get("model_name", QWEN4_MODEL_NAME), "quant": (cfg.get("installer") or {}).get("quant"),
            "label": Q.config_label(cfg),                # (what the screen's card shows)
            "context": ctx, "dashboard": f"http://{here}:{port}/", "api": f"http://{here}:{port}/v1",
            "log": cfg.get("log"), "key": (key or "").split(",")[0],      # (its dashboard reads /metrics with it)
            "gpus": [int(g) for g in gpus if g.strip().isdigit()]}         # (its load: one part each, in this order)
    env = dict(os.environ, MANTISSA_RESTART_ON_UPDATE="1")  # (the dashboard may update the install)
    if S.UI is not None:                               # (the setup's screen shows the same in its card, and reads
        env["PYTHONUNBUFFERED"] = "1"                  # the server's output from a pipe)
        info["vram"] = {g["index"]: g["vram_gb"] for g in S.gpus()}   # (its load: a GPU not started yet, by its VRAM)
        return cmd, env, info
    say()
    say("  " + "-" * 100)
    say(f"  Starting {info['label'] or cfg.get('model_name', QWEN4_MODEL_NAME)} ({cfg_path.name}).")
    say(f"  Dashboard:        http://{here}:{port}/")
    say(f"  API (OpenAI):     http://{here}:{port}/v1        (any model name; the API key: "
        + ("the one you set)" if key else "any)"))
    say(f"  API (Anthropic):  http://{here}:{port}/v1/messages")
    if host not in ("127.0.0.1", "localhost", "::1"):
        say("  Other devices:    the server prints this machine's addresses when it is ready" +
            ("" if key else " - WARNING: no API key, anyone on your network can use it (--api-key KEY)"))
    say("  Loading takes a few minutes: the engine places the most-used experts in VRAM, the next ones in RAM as far")
    say("  as the free RAM goes (MANTISSA_EXPERT_RAM_GB caps it) and reads the rest from the SSD when they are routed.")
    say("  Ctrl+C (or closing this terminal) stops it. Engine log: " + str(cfg.get("log", "")))
    say("  " + "-" * 100)
    return cmd, env, info


def start(cfg_path: Path, a) -> int:
    """Mantissa's server for an installed config: on a screen of its own in a terminal (tools/setup_tui.py: its
    dashboard - the Monitor's numbers from the engine - and its log), else in the terminal as it prints."""
    if setup_screen(a, asks=False):
        import setup_tui
        rc = setup_tui.run(lambda: serve_on_screen(cfg_path, a), mantissa_version(), None, ME, steps=False)
        return after_server(rc, a)
    cmd, env, _ = server_command(cfg_path, a)
    return after_server(run_server(cmd, env=env), a)


STOP_WAIT_S = 150   # a stop's longest wait for the server: its request in progress (40 s) and the engine's QUIT (50 s)


def run_server(cmd, env=None, wait_s: float = STOP_WAIT_S) -> int:
    """Mantissa's server in this terminal until it ends: its exit code.  It ends with this process, however this one
    ends: its stdin is a pipe from here (--parent-pipe), so when this process ends - Ctrl+C, SIGTERM or SIGHUP (a
    service manager, `kill`, the terminal closed: KeyboardInterrupt here, stop_signals), a crash, even SIGKILL - the
    pipe closes and the server stops as on Ctrl+C: the request in progress answers, the engine gets QUIT and keeps its
    conversation.  On Windows a job object also ends the server and everything it started at once when this process
    ends without the time for that (setup.end_with_me: the console closed, taskkill /F).  A stop here closes the pipe
    and waits for the server (up to `wait_s` seconds, then it is ended)."""
    p = subprocess.Popen(list(cmd) + ["--parent-pipe"], env=env, stdin=subprocess.PIPE)
    S.end_with_me(p)
    deadline = None
    while True:
        try:
            return p.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() > deadline:
                say(f"  (the server did not end within {wait_s:.0f} s of the stop: ended)")
                p.kill()
                return p.wait()
        except KeyboardInterrupt:                      # (the server gets Ctrl+C itself; a signal here: the pipe says it)
            if deadline is None:
                deadline = time.monotonic() + wait_s
                try:
                    p.stdin.close()
                except OSError:
                    pass


def stop_signals() -> None:
    """SIGTERM and SIGHUP (and Windows' SIGBREAK: Ctrl+Break, the console closed) stop mantissa.py as Ctrl+C does - a
    KeyboardInterrupt - so a service manager, `kill <pid>` or a closed terminal stop the setup, or the server it runs
    (run_server), the same way.  A signal that is ignored (nohup) stays ignored."""
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, stop)
        except (OSError, RuntimeError, ValueError):     # (not the main thread: an embedding caller)
            pass


def serve_on_screen(cfg_path: Path, a) -> int:
    """Mantissa's server on the setup's screen (setup.UI): its exit code; one it did not choose stops there, with the
    last line its engine logged in this start (mostly the reason: "strata generate: pack: out of memory")."""
    S.model_named(getattr(a, "qwen_shown", None) or QWEN_SHOWN)
    cmd, env, info = server_command(cfg_path, a)
    log = Path(info["log"]) if info.get("log") else None
    seen = log.stat().st_size if log is not None and log.is_file() else 0
    rc = S.UI.serve(cmd, env, info)
    if rc not in (0, UPDATE_EXIT, RESTART_EXIT):
        last = last_line(log, seen)
        fail(f"Mantissa stopped: its server ended with exit code {rc}",
             (f"its engine's last line: {last} (the whole log: {log})" if last else "the reason is in its output")
             + f"; {ME} starts it again")
    return rc


def last_line(path: Path | None, since: int) -> str:
    """The last line written to `path` after byte `since` ("": none, or no such file)."""
    try:
        with open(path, "rb") as f:
            f.seek(max(since, f.seek(0, os.SEEK_END) - 8192))
            lines = [s.strip() for s in f.read().decode(errors="replace").splitlines() if s.strip()]
    except (OSError, TypeError):
        return ""
    return lines[-1][:200] if lines else ""


def after_server(rc: int, a) -> int:
    """The server ended: its exit code - or About > Updates moved this folder to a new release, and the new version
    starts: its mantissa.py compiles what changed in the engine and loads the same model (the most recently used, so no
    question)."""
    if rc not in (UPDATE_EXIT, RESTART_EXIT):
        return rc
    if rc == UPDATE_EXIT and (ROOT / APP_UPDATE).exists() and prebuilt():
        # (Mantissa for Windows: the dashboard downloaded the new installer - mantissa_app.py runs it once this ends)
        say()
        say("  Updated from the dashboard: Mantissa closes, installs the new version and opens again ...")
        return UPDATE_EXIT
    again = [sys.executable, str(HERE / "mantissa.py"), "--yes"]
    # (a new port from the dashboard: not this start's --port - the config's, which it saved, applies)
    port = None if rc == RESTART_EXIT else a.port
    config = getattr(a, "config", None)
    # the Models page: another model to start (a switch), or this one with its new engine settings - the server's
    # note says which config, on the port it listened on (so the page finds it again)
    note = read_json(ROOT / SWITCH_FILE) if rc == RESTART_EXIT else {}
    try:
        (ROOT / SWITCH_FILE).unlink()
    except OSError:
        pass
    why = None
    fresh = time.time() - float(note.get("time") or 0) < 600
    if note.get("why") == "setup" and fresh:
        # Settings > About's Set up again (Mantissa for Windows' window): the setup, in the window (not --yes, no
        # --config: its questions), on the same port - then the model it set up starts
        again = [sys.executable, str(HERE / "mantissa.py"), "--setup"]
        for flag, v in (("--port", note.get("port") or a.port), ("--host", a.host), ("--api-key", a.api_key),
                        ("--gpu", a.gpu), ("--gpus", a.gpus)):
            if v is not None:
                again += [flag, str(v)]
        say()
        say("  Set up again from the dashboard: the model closes and the setup starts ...")
        sys.stdout.flush()
        if WIN:
            return subprocess.call(again)
        os.execv(sys.executable, again)
        return 0
    if note.get("config") and Path(note["config"]).is_file() and fresh:
        config, why = Path(note["config"]), note.get("why")
        port = note.get("port") or port
    if why == "tune":
        # the Models page's Tune for this PC: the server has ended and given the card back - measured now with the
        # live tuning screen (all steps upfront, dynamic ETA, no time cutoff, safe Cancel), then the model starts again
        say()
        say(f"  Tuning {config.name} for this PC from the dashboard ...")
        if S.UI is not None:
            S.UI.step(10, "tuning for this PC")
        ready_note = os.environ.get("MANTISSA_APP_READY")
        if ready_note:
            import tune_web
            _, app_quit = tune_web.run_live(config, S.calibrate_config, ready_path=ready_note,
                                            app_token=os.environ.get("MANTISSA_APP_TOKEN", ""))
            if app_quit:
                return 0
        else:
            S.calibrate_config(config, budget_s=None)
    # Mantissa for Windows starts with no model loaded (--start-unloaded): one not loaded yet stays so when its settings
    # or the address changed; a switch loads the model chosen
    if os.environ.get("MANTISSA_START_UNLOADED") == "1" and not note.get("unloaded"):
        os.environ["MANTISSA_START_UNLOADED"] = "0"
    elif note.get("unloaded") and why in ("settings", "access", "tune"):   # (unloaded by the page, then a restart: it stays so)
        os.environ["MANTISSA_START_UNLOADED"] = "1"
    for flag, v in (("--port", port), ("--host", a.host), ("--api-key", a.api_key),
                    ("--gpu", a.gpu), ("--gpus", a.gpus), ("--config", config)):
        if v is not None:
            again += [flag, str(v)]
    say()
    say("  Updated from the dashboard: starting the new version ..." if rc != RESTART_EXIT else
        f"  Switching to {config.name} from the dashboard ..." if why == "switch" else
        f"  {config.name}'s engine settings changed from the dashboard: starting Mantissa again with them ..."
        if why in ("settings", "tune") else "  Phone access changed from the dashboard: starting Mantissa again on the new address ..."
        if why == "access" else "  The port changed from the dashboard: starting Mantissa again on it ...")
    sys.stdout.flush()
    if WIN:
        return subprocess.call(again)
    os.execv(sys.executable, again)
    return 0


# ------------------------------------------------------------------------------------------------ the report
# the engine log's lines that tell where the time goes: how the model was split across VRAM / RAM / the SSD, the
# prompt path's chunks, stalls, and errors
REPORT_LINES = re.compile(r"mantissa (?:serve|generate): (?:layer split|prompt chunk|the prompt path|stall report|gpu)|"
                          r"ERR|error|failed|out of memory|"
                          # the Monitor's GPU readings: a reading that failed, a reader that stopped and why
                          r"^\[mantissa\] (?:a GPU reading failed|the GPU readings)",
                          re.I)


def speed_lines(text) -> list:
    """The log lines REPORT_LINES picks, a line that comes again once, with how many times it came."""
    return P.telling(text, REPORT_LINES)


def gpu_readings_report() -> str:
    """--report: what the dashboard's Monitor reads on each NVIDIA GPU (serve/telemetry.py's NVML reader, a process of
    its own): each card's readings given or not, any that failed with its error - never an error of the report's own."""
    try:
        from serve import telemetry as TM
        return TM.readings_report()
    except Exception as e:  # noqa: BLE001 - the report goes on without this part
        return f"not read ({type(e).__name__}: {e})"


def report(version: str, cfg_path: Path | None = None) -> int:
    """--report: mantissa-report.txt in the Mantissa folder - this PC, the installed setup and the engine log's speed lines,
    for a bug or speed report.  Nothing is sent anywhere; people post it in public, so the user's folders are placeholders
    and no user's or PC's name, API key or token is in it (tools/mantissa_privacy.py)."""
    lines = []
    have = [cfg_path] if cfg_path is not None else configs()
    stamp = read_json(STAMP)

    def add(title, text=""):
        lines.append(f"## {title}")
        lines.extend(P.scrub(str(text).rstrip()).splitlines() or ["(nothing)"])
        lines.append("")

    git = S.out(["git", "-C", str(ROOT), "log", "-1", "--format=%h %cd", "--date=short"]).strip()
    add("Mantissa", f"version {version}, commit {git or '?'}, Python {sys.version.split()[0]}, "
                f"{sys.platform}{' (WSL)' if S.is_wsl() else ''}")
    import platform
    add("System", f"{platform.platform()}")
    add("GPUs", S.out(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version,"
                                     "pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,"
                                     "temperature.gpu", "--format=csv"]) or "nvidia-smi did not answer")
    add("GPU readings (the Monitor's NVML reader, read now)", gpu_readings_report())
    cpu, avx2, avx512 = S.cpu_info()
    total, avail = mem_gb()
    pf = S.page_file_gb()
    add("CPU and RAM", f"{cpu}, {cpu_limit.cpus()} threads, {'AVX-512' if avx512 else 'AVX2' if avx2 else 'no AVX2'}\n"
                       f"RAM {total:.1f} GB, {avail:.1f} GB available now" +
                       (f", page file {pf:.0f} GB" if pf is not None else ""))
    if WIN:
        disks = S.out(["powershell", "-NoProfile", "-Command", "Get-PhysicalDisk | Format-Table -AutoSize "
                                                              "FriendlyName,MediaType,BusType,Size | Out-String -Width 200"])
    else:
        disks = S.out(["lsblk", "-d", "-o", "NAME,MODEL,ROTA,TRAN,SIZE"])
    add("Disks", disks)
    keys = ("archs", "nvcc", "host_compiler", "date")
    add("Engine build", json.dumps({k: stamp.get(k) for k in keys})
        if stamp else "not compiled yet")
    if not have:
        add("Setup", f"no mantissa-*.json yet: {ME} has not finished a setup here")
    for c in have:
        cfg = read_json(c)
        args = cfg.get("args") or []
        pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
        ctx = args[args.index("--max-context") + 1] if "--max-context" in args[:-1] else "?"
        d = pack.parent if pack else None
        images = "on" if cfg.get("vision") else "off"
        where = ""
        if d is not None and d.exists():
            gb = sum(p.stat().st_size for p in d.glob("*.gguf")) / 1e9
            where = (f"\nmodel folder {d}: {gb:.1f} GB of GGUF, {shutil.disk_usage(d).free / 1e9:.0f} GB free, "
                     f"{'a spinning hard disk' if rotational(d) else 'not a hard disk'}")
        add(f"Setup {c.name}", f"model {Q.config_label(cfg) or '?'} ({Q.config_key(cfg) or '?'}), context {ctx}, "
                               f"GPUs {cfg.get('gpu')}, images {images}, "
                               f"settings {json.dumps(P.secret_env(cfg.get('env') or {}))}" + where)
        log = Path(cfg.get("log") or c.with_suffix(".log"))
        if log.exists():
            text = log.read_text(encoding="utf-8", errors="replace").splitlines()
            picked = speed_lines(text)
            add(f"Engine log {log.name}: the speed and memory lines (last 80 of {len(picked)})", "\n".join(picked[-80:]))
            add(f"Engine log {log.name}: the last 25 lines", "\n".join(text[-25:]))
        else:
            add(f"Engine log {log.name}", "not written yet (start Mantissa once and ask it something)")
    bench_txt = ROOT / "mantissa-bench.txt"
    if bench_txt.exists():
        add("Benchmark (mantissa-bench.txt, from --bench)", bench_txt.read_text(encoding="utf-8", errors="replace"))
    out = ROOT / "mantissa-report.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say()
    ok(f"written: {out}")
    say("  Attach this file to your report (GitHub issue, X, or wherever you are asking). It has this PC's hardware,")
    say("  your Mantissa setup and the engine's speed lines - no API key, and no user name or PC name in its paths.")
    say("  Best: run it right after a slow answer, so the log has that answer's numbers.")
    return 0


# ------------------------------------------------------------------------------------------------ the benchmark
# the same three questions on every machine (greedy, thinking off), after one warm-up answer, so speeds compare
BENCH_TOPICS = [
    "Write a Python function that parses a CSV file into a list of dictionaries, with type hints and a docstring.",
    "Explain how photosynthesis works, step by step, for a high-school student.",
    "Write a complete HTML page with a canvas that draws a bouncing ball animation in JavaScript.",
]


BENCH_MIN_ANSWER = 64   # an answer shorter than this (the model stopped early) is listed, not in the decode mean (#549)


def bench_chat(family: str, tokenizer_dir: Path):
    """--bench's prompt for a question in the model's own chat format, thinking off where the model has a switch for it:
    Qwen's, the think block closed; another family's, its chat template (the server's: serve/frontend.py) rendered with
    enable_thinking false."""
    if family == "qwen":
        return "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".format
    sys.path.insert(0, str(ROOT))
    from serve.frontend import ChatTemplate
    from serve.server import chat_template_path
    mark = "\ue000QUESTION\ue000"
    text = ChatTemplate(chat_template_path(tokenizer_dir)).render([{"role": "user", "content": mark}],
                                                                  enable_thinking=False)
    return lambda q: text.replace(mark, q)


def bench_gen_line(n_new: int, ids, multi: bool) -> str:
    """The GEN line --bench sends: an engine that runs several conversations (READY ... multi=<n>, a --parallel config)
    takes a request only with its id (#420, #509: 'GEN needs rid=<id>')."""
    return f"GEN {n_new} temperature=0{' rid=0' if multi else ''} " + ",".join(map(str, ids)) + "\n"


def bench_reply(line: str, multi: bool):
    """A DONE / ERR line's fields as a one-conversation engine writes them (several conversations: DONE <rid> ...,
    the id dropped); None for another request's line or one that is neither."""
    f = line.split()
    if not f or f[0] not in ("DONE", "ERR"):
        return None
    if multi and len(f) > 1 and f[1].isdigit():
        if f[1] != "0":
            return None
        f = f[:1] + f[2:]
    return f


def bench_decode_mean(results) -> tuple[float, int]:
    """The decode mean of --bench's answers and how many it covers: the answers of BENCH_MIN_ANSWER tokens or more (a
    short one - an answer the model ended early - says little about the speed, #549); all of them when none is."""
    dec = [r for r in results if r[0] == "decode"]
    full = [r for r in dec if r[3] >= BENCH_MIN_ANSWER] or dec
    return (sum(r[2] for r in full) / len(full) if full else 0.0), len(full)


def bench(cfg_path: Path, version: str) -> int:
    """--bench: a standard speed test of the installed model on this PC - decode (writing an answer) on three
    questions and prefill (reading a prompt) at 2k and 8k tokens of this folder's docs - through the engine alone, the
    way the dashboard starts it.  Writes mantissa-bench.txt (--report includes it).  A few minutes."""
    import urllib.request
    cfg = read_json(cfg_path)
    if config_family(cfg) == "llama":
        fail("--bench measures Mantissa's own engines, and this model runs on llama.cpp",
             "the Monitor shows its speed as it answers")
    port = cfg.get("port") or 8080
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
        fail(f"the server is running (port {port}): the benchmark needs the GPU memory it holds",
             "stop it (Ctrl+C in its window), then run --bench again")
    except OSError:
        pass
    sys.path.insert(0, str(ROOT))
    import serve.server as SV                      # the server's own engine command and environment
    import strata_tokenizer as ST
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    tp = Path(cfg.get("tokenizer") or (pack / "tokenizer" if pack else ""))
    if not (tp / "vocab.json").exists():
        fail(f"{cfg_path.name}: the tokenizer is missing ({tp})", f"run {ME} --setup to repair it")
    tok = ST.Tokenizer.from_dir(tp)
    ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else 32768
    text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                       for p in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")) if p.exists())
    doc = tok.encode(text)
    lens = [n for n in (2048, 8192) if n + 64 <= ctx and n <= len(doc)]
    log_path = ROOT / "mantissa-bench.log"
    step(1, f"benchmark: {cfg_path.name} (loading the model first - a minute or a few)")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env=SV.child_env(cfg),
                             cwd=cfg.get("cwd") or str(ROOT), bufsize=1)

        multi = False   # (READY ... multi=<n>: a --parallel config's engine - its requests carry an id)

        def gen(ids, n_new):
            p.stdin.write(bench_gen_line(n_new, ids, multi))
            p.stdin.flush()
            while True:
                line = p.stdout.readline()
                if not line:
                    fail("the engine stopped during the benchmark", f"its log: {log_path}")
                f = bench_reply(line, multi)
                if f is not None:
                    return f

        while True:
            line = p.stdout.readline()
            if not line:
                fail("the engine stopped while loading", f"its log: {log_path}")
            if line.startswith("READY"):
                multi = any(w.startswith("multi=") for w in line.split())
                break
        ok(f"loaded in {time.time() - t0:.0f} s")
        fmt = bench_chat(config_family(cfg), tp)   # (the model's own chat format, thinking off - #416)
        chat = lambda q: tok.encode(fmt(q), parse_special=True)   # noqa: E731
        gen(chat("Say hello in five languages."), 64)          # warm-up: the first answer after a start is slower
        results = []
        for q in BENCH_TOPICS:
            f = gen(chat(q), 256)
            if f[0] == "DONE" and float(f[4]) > 0:
                results.append(("decode", q, int(f[1]) / float(f[4]) * 1000.0, int(f[1])))
                say(f"  decode  {results[-1][2]:6.1f} tokens/s   {q[:60]} ({f[1]} tokens)")
            elif f[0] == "ERR":
                warn("the engine refused a benchmark request: " + " ".join(f[1:]))
        if lens:                                            # warm-up: the first prompt after a start is slower
            gen(doc[-lens[0]:], 1)                          # (cold caches, issue #8); its opening is not reused below
        for i, n in enumerate(lens):
            f = gen(doc[i * 997:i * 997 + n], 1)            # different openings: nothing reused between them
            if f[0] == "DONE" and float(f[3]) > 0:
                results.append(("prefill", f"{n} tokens", n / float(f[3]) * 1000.0))
                say(f"  prefill {results[-1][2]:6.0f} tokens/s   a {n}-token prompt")
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    stats = speed_lines(log_path.read_text(encoding="utf-8", errors="replace").splitlines())
    mean, n_mean = bench_decode_mean(results)
    gpus = ", ".join(f"{g['name']} {g['vram_gb']:.0f} GB" for g in S.gpus()) or "?"
    total, _ = mem_gb()
    lines = [f"v{version} benchmark, {time.strftime('%Y-%m-%d %H:%M')}",
             f"GPUs: {gpus}; RAM {total:.0f} GB; CPU {S.cpu_info()[0]}",
             f"setup: {cfg_path.name}, context {ctx}, GPUs {cfg.get('gpu')}",
             f"decode (writing the answer): mean {mean:.1f} tokens/s over {n_mean} answers of up to 256 tokens "
             f"(greedy, thinking off)"]
    lines += [f"  {r[2]:6.1f} tokens/s  {r[1]}" + (f" ({r[3]} tokens: not in the mean)" if r[3] < BENCH_MIN_ANSWER and
                                                    n_mean < sum(x[0] == "decode" for x in results) else "")
              for r in results if r[0] == "decode"]
    lines += [f"prefill (reading the prompt): {r[2]:.0f} tokens/s, {r[1]}" for r in results if r[0] == "prefill"]
    lines += ["", "engine lines:"] + [P.scrub(x) for x in stats[-40:]]
    out = ROOT / "mantissa-bench.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say()
    for x in lines[:4 + len(results)]:
        say("  " + x)
    ok(f"written: {out} - attach it (with {ME} --report) to a speed report")
    return 0


# ------------------------------------------------------------------------------------------------ the setup
TUI_WHEELS = ROOT / "third_party" / "wheels"       # the setup's screen: Textual (MIT) and what it needs, pure Python


def setup_screen(a, asks: bool = True) -> bool:
    """Whether the setup - or Mantissa, `asks` False: nothing to answer - runs on a screen of its own (tools/setup_tui.py):
    in a terminal, not with --plain (nor a setup with --yes: nobody there to answer).  Its library comes with Mantissa
    (TUI_WHEELS) and goes into .venv from there the first time: nothing is downloaded.  False: plain text, as before."""
    if getattr(a, "plain", False) or (asks and getattr(a, "yes", False)) or os.environ.get("TERM") == "dumb" or \
            not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    wheel = max(TUI_WHEELS.glob("textual-*.whl"), default=None)
    if wheel is None:
        return False
    want = wheel.name.split("-")[1]
    from importlib import invalidate_caches, metadata
    try:
        if metadata.version("textual") == want:
            return True
    except metadata.PackageNotFoundError:
        pass
    if sys.prefix == sys.base_prefix:                  # not Mantissa's .venv: nothing goes into a system Python
        return False
    say("  Preparing the setup's screen (Textual, from third_party/wheels: nothing is downloaded) ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-index",
                        "--find-links", str(TUI_WHEELS), f"textual=={want}"], capture_output=True, text=True)
    if r.returncode != 0:
        why = (r.stderr or r.stdout).strip().splitlines()
        warn("the setup's screen could not be installed, so the setup runs in plain text" +
             (f" ({why[-1]})" if why else ""))
        return False
    invalidate_caches()
    return True


def setup_in_window(a) -> bool:
    """Whether the setup runs in Mantissa for Windows' own window (tools/setup_web.py: its page, the questions as
    buttons) - Mantissa.exe started this (MANTISSA_APP=1, its note MANTISSA_APP_READY) and runs it with no console -
    rather than in a terminal; not with --plain or --yes."""
    return os.environ.get("MANTISSA_APP") == "1" and bool(os.environ.get("MANTISSA_APP_READY")) and \
        not getattr(a, "plain", False) and not getattr(a, "yes", False)


def set_up(a, prev: dict) -> Path | None:
    """Steps 1-8, then the drafter measured: the config written, or None when the model was not downloaded.  `prev`:
    the config of the setup before (its answers are the defaults).  Where Inkling 2 Mini's engine is there too (Mantissa
    for Windows), the model is asked first: Qwen4-35B-A3B or Inkling 2 Mini."""
    family = getattr(a, "family", None) or ("gemma4" if getattr(a, "gemma4_quant", None) else None) or \
        ("ik2" if getattr(a, "inkling_quant", None) else None) or \
        ("qwen" if getattr(a, "qwen_quant", None) or not (IK2_EXE.exists() or GEMMA4_EXE.exists()) else None)
    pc, choosing = None, False
    of = lambda fam: (prev if prev and config_family(prev) == fam else   # noqa: E731
                      next((c for c in map(read_json, configs()) if config_family(c) == fam), {}))
    if family is None:
        S.model_named("")                              # (named once chosen)
        pc = check_pc(a)                               # 1
        step(2, "your choices")                        # 2
        family = window_choices(a, prev, pc, of) if in_window() and not a.context and not a.model_dir else None
        family, choosing = family or choose_family(a, prev, pc), True
    while True:
        try:
            return set_up_family(a, prev, family, pc, choosing, of)
        except AnotherModel as other:                  # (the window: one of the folder's own models, picked at step 5)
            family, choosing = another_model_route(a, other.verdict, family), True


class AnotherModel(Exception):
    """(Mantissa's window, step 5) a GGUF in the folder the user showed, picked in place of the model being set up: its
    verdict (tools/model_add.py).  set_up goes on with it."""

    def __init__(self, verdict: dict):
        super().__init__(verdict.get("source"))
        self.verdict = verdict


def another_model_route(a, v: dict, family: str) -> str:
    """The model picked at step 5 (AnotherModel) in place of `family`'s, set up as --add-model would: the options of the
    one before cleared.  The context chosen for that one is not asked again: another engine's model gets its own
    recommended one, and never more than was chosen (choose_context).  Its family."""
    for k in ("qwen_quant", "qwen_repo", "qwen_gguf", "gemma4_quant", "inkling_quant", "mistral5_quant", "mistral5_file",
              "model_dir", "search_roots"):
        setattr(a, k, None)
    if v["family"] != family:
        a.context, a.context_most = None, a.context or getattr(a, "context_most", None)
        if v["family"] == "qwen":                      # (the others name their own steps)
            S.UI.plan(QWEN_STEPS_NO_9 if getattr(a, "drafting", None) in ("on", "off") else
                      {**QWEN_STEPS_NO_9, 9: "Speed test"})
    add_model_said(v)
    add_model_route(a, v)
    return a.family


def set_up_family(a, prev: dict, family: str, pc: dict | None, choosing: bool, of) -> Path | None:
    """The steps of the model chosen, by its family.  of(family): that family's config before, {} without one."""
    if family == "ik2":
        return pc_tuning(a, set_up_inkling(a, of("ik2"), pc, prev))
    if family == "gemma4":
        return pc_tuning(a, set_up_gemma4(a, of("gemma4"), pc, prev))
    if family == "mistral5":
        return pc_tuning(a, set_up_mistral5(a, of("mistral5"), pc, prev))
    if family in ("moe", "llama"):                     # (--add-model: another model - no PC tuning of its own yet)
        cfg_path = set_up_moe(a, {}, pc, prev)         # (llama.cpp's is by itself, once the model runs; --tune-pc: now)
        return pc_tuning(a, cfg_path) if family == "llama" and getattr(a, "tune_pc", False) else cfg_path
    S.model_named(getattr(a, "qwen_shown", None) or QWEN_SHOWN)
    return pc_tuning(a, set_up_qwen(a, of("qwen"), pc, choosing))


def pc_tuning(a, cfg_path: Path | None) -> Path | None:
    """The setup's last, optional step: the engine's settings that depend on the PC (tools/calibrate.py - the CPU
    threads, the CPU lane, the PCIe share, the drafter's floor) measured here, 5 to 8 minutes with the PC busy.  An
    earlier tuning of this PC and model is applied again without asking; else asked, "not now" the default (--yes:
    not now, --tune-pc: measured).  The Models page's downloads (--keep-config) skip it."""
    if cfg_path is None or getattr(a, "keep_config", False) or getattr(a, "no_tune_pc", False) or \
            not Path(cfg_path).is_file():
        return cfg_path
    cfg = read_json(Path(cfg_path))
    saved = S.saved_calibration(cfg)
    if saved is not None and not getattr(a, "tune_pc", False):
        sys.path.insert(0, str(HERE / "tools"))
        import calibrate as CAL
        cfg["args"] = CAL.apply(cfg["args"], saved.get("settings") or {}, config_family(cfg))
        Path(cfg_path).write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        ok("tuned for this PC on " + str(saved.get("date") or "an earlier setup") + ": " +
           (", ".join(f"{k} {v}" for k, v in (saved.get("settings") or {}).items()) or "the default settings"))
        return cfg_path
    if not getattr(a, "tune_pc", False):
        if in_window():                                # (the window asks on its choices card: nothing after it)
            return cfg_path
        else:
            say()
            say("  Optional: Mantissa can measure a few engine settings on this PC (the CPU threads, and for some models")
            say("  the CPU lane, the PCIe share or the drafter): 5 to 8 minutes, with the PC busy.")
            if ask("  Tune it now? (y/n)", ["y", "n"], "n", a.yes) != "y":
                return cfg_path
    if S.UI is not None:
        S.UI.step(10, "tuning for this PC")
    S.calibrate_config(Path(cfg_path))
    return cfg_path


def inkling_gpu(pc: dict) -> dict | None:
    """The GPU Inkling 2 Mini runs on (its engine takes one): the chosen one with the most VRAM that it was compiled
    for (sm_80 on), or None."""
    fit = [g for g in pc["gpus"] if int(g.get("arch") or 0) >= INKLING_MIN_CC and not g.get("unified_memory")]
    return max(fit, key=lambda g: g["vram_gb"]) if fit else None


def llama_here(pc: dict) -> bool:
    """Whether llama.cpp has a build for this PC and a GPU of it."""
    import llamacpp
    return llamacpp.unsupported() is None and any(int(g.get("arch") or 0) >= llamacpp.MIN_CC for g in pc["gpus"])


def choose_family(a, prev: dict, pc: dict) -> str:
    """Which model: Qwen4-35B-A3B (recommended) or Inkling 2 Mini.  Not asked on a card too small for Qwen4 (Inkling
    there) nor on a GPU older than Inkling's engine takes, an RTX 20 (Qwen4 there).  A setup again: the one before.
    Where Gemma 4's engine is there too (build/mantissa-gemma4), Gemma 4 26B-A4B is a third choice."""
    gem = gemma4_gpu(pc) if GEMMA4_EXE.exists() else None
    if gem is not None:
        return choose_family3(a, prev, pc)
    g = inkling_gpu(pc)
    if g is None:
        ok("Model: Qwen4-35B-A3B, since Inkling 2 Mini needs an RTX 30 or newer")
        return "qwen"
    vram = qwen4_vram_gib(pc["gpus"])
    if qwen4_tier(vram)["small"]:
        ok(f"Model: Inkling 2 Mini, since Qwen4-35B-A3B needs more than this GPU's {vram:.0f} GB")
        return "ik2"
    before = 1 if prev and config_family(prev) == "ik2" else 0
    options = [("Qwen4-35B-A3B  27-36 GB", "recommended",
                "The larger model: 35B parameters, reads pictures, contexts up to 1M. Its experts sit in RAM and the "
                "most used in VRAM."),
               (f"Inkling 2 Mini  {INKLING_GB:.1f} GB", None,
                "The smaller one: a smaller download, reads pictures. On a 24 GB card all of it fits in VRAM and it "
                "is very fast; on a smaller one its experts sit in RAM.")]
    later = setup_again()
    pick = choose("Which model?", [f"Both run on this PC's GPU. You can set up the other one later with {later}."],
                  options, before, getattr(a, "yes", False))
    return ("qwen", "ik2")[pick]


GEMMA4_ABOUT = ("Google's model: 26B parameters, 4B of them at work for each token, text only here. Its experts sit in "
                "VRAM as far as they fit, the others are computed by the CPU.")


def choose_family3(a, prev: dict, pc: dict) -> str:
    """Which model, where Gemma 4's engine is there: Qwen4-35B-A3B (recommended, where the card holds it), Inkling 2
    Mini (where its engine is there and the card is an RTX 30 or newer) and Gemma 4 26B-A4B.  One left: that one, not
    asked.  A setup again: the one before first."""
    fams = []
    if not qwen4_tier(qwen4_vram_gib(pc["gpus"]))["small"]:
        fams.append(("qwen", f"Qwen4-35B-A3B  27-36 GB", "The larger model: 35B parameters, reads pictures, contexts up "
                     "to 1M. Its experts sit in RAM and the most used in VRAM."))
    if IK2_EXE.exists() and inkling_gpu(pc) is not None:
        fams.append(("ik2", f"Inkling 2 Mini  {INKLING_GB:.1f} GB", "A smaller download, reads pictures. On a 24 GB "
                     "card all of it fits in VRAM and it is very fast; on a smaller one its experts sit in RAM."))
    fams.append(("gemma4", f"{GEMMA4_SHOWN}  {GEMMA4_GB:.0f} GB", GEMMA4_ABOUT))
    if len(fams) == 1:
        ok(f"Model: {GEMMA4_SHOWN}, the one that runs on this GPU")
        return "gemma4"
    ids = [f[0] for f in fams]
    before = ids.index(config_family(prev)) if prev and config_family(prev) in ids else 0
    later = setup_again()
    pick = choose("Which model?", [f"They all run on this PC's GPU. You can set up another one later with {later}."],
                  [(label, "recommended" if i == 0 else None, about) for i, (_, label, about) in enumerate(fams)],
                  before, getattr(a, "yes", False))
    return ids[pick]


def window_choices(a, prev: dict, pc: dict, of) -> str | None:
    """(Mantissa for Windows' window) every choice on one card: the model (Qwen4-35B-A3B where the card holds it,
    Inkling 2 Mini where its engine runs), its quant, the context, the models folder, the speed test - set to what fits
    this PC, or to the setup's before; Install starts the rest, which asks nothing more (they become --qwen-quant,
    --context, --models-dir, --download-model and --drafting).  The model chosen, or None (neither fits: the questions
    one by one, which say why)."""
    g = inkling_gpu(pc) if IK2_EXE.exists() else None
    gem = gemma4_gpu(pc) if GEMMA4_EXE.exists() else None
    card_gib = qwen4_vram_gib(pc["gpus"])
    if card_gib > 0 and ballast_gib(a) > 0:
        card_gib = max(0.5, card_gib - ballast_gib(a))
    tier = qwen4_tier(card_gib)
    if tier["small"] and g is None and gem is None:
        return None
    total, _ = mem_gb()
    short = lambda fam, gb, gpus, gib=None: [w for w in (PF.warning(fam, gb, total, sum(x["vram_gb"] for x in gpus), gib),) if w]   # noqa: E731
    models, near = [], MI.handy()
    if not tier["small"]:
        p = of("qwen")
        inst, args = p.get("installer") or {}, p.get("args") or []
        card = min(g_["vram_gb"] for g_ in pc["gpus"])
        rec = recommended_qwen_quant(total, card_gib if card_gib > 0 else sum(x["vram_gb"] for x in pc["gpus"]))
        before = str(inst.get("qwen_quant") or "").lower()
        where = Path(inst.get("models_dir") or N.own_models_dirs(ROOT)[0])
        dm = None if getattr(a, "no_dflash2", False) or len(pc["gpus"]) > 1 else qwen_dflash2_model()
        mh = None if getattr(a, "mtp_from_model", False) else qwen_mtp_model()
        quants = []
        for key in QWEN_QUANTS:
            try:
                m = qwen_entry(key)
            except (SystemExit, OSError, KeyError, ValueError):
                continue
            v = None if getattr(a, "no_vision", False) else qwen_vision_model(key)
            extra = sum(x["download_gb"] for x in (v, dm, mh) if x)
            more = sum(gb_missing(x, folder, near) for x, folder in (
                (v, where / QWEN_UNSLOTH[key][0] / "vision"), (dm, where / QWEN4_DFLASH2_DIR), (mh, where / QWEN4_MTP_DIR)) if x)
            gib = f"{m['experts_gib']:.1f} GiB of experts in RAM" if m.get("experts_gib") else ""
            about = str(read_json(QWEN_UNSLOTH[key][1]).get("about") or "")
            got = qwen_gb_here(where, key, near)
            here = got > 0 and qwen_on_pc(where, key, near)
            warns = short("qwen", float(m["download_gb"]), pc["gpus"], m.get("experts_gib"))
            quants.append({"id": key, "label": Q.OTHERS[("qwen", key)].split()[-1], "on_pc": here,
                           "size_gb": round(float(m["download_gb"]) + extra, 1),
                           "left_gb": round((0 if here else float(m["download_gb"]) - got) + more, 1),
                           "need_gb": round(float(m["download_gb"]) + float(m.get("also_gb") or 0) + extra + 3, 1),
                           "sub": QWEN_UNSLOTH[key][0],
                           "warnings": warns,
                           "note": " · ".join(x for x in ("on this PC" if here else "",
                                                          "recommended for this PC" if key == rec and not warns else
                                                          "set up now" if key == before else "") if x) or None,
                           "about": "; ".join(x for x in (gib, about) if x) + ".",
                           "memory": [qwen4_kv_text(c, card, key) for c in QWEN4_CONTEXTS]})
        if quants:                                     # (the repo's other files, not tried: read once picked)
            m0 = qwen_entry(QWEN4)
            v = None if getattr(a, "no_vision", False) else m0.get("vision") and qwen_vision_model(QWEN4)
            extra = sum(x["download_gb"] for x in (v, dm, mh) if x)
            quants += [dict(x, size_gb=round(x["size_gb"] + extra, 1), need_gb=round(x["size_gb"] + extra + 3, 1),
                            memory=[qwen4_kv_text(c, card, QWEN4) for c in QWEN4_CONTEXTS])
                       for x in window_other_quants(Q.QWEN4_HF_REPO, [Q.QWEN4_QUANTS[k] for k in QWEN_QUANTS],
                                                    "Qwen4-35B-A3B-{}")]
        keys = [x["id"] for x in quants]
        have = [x["id"] for x in quants if x["on_pc"]]
        rec = before if before in keys else rec if rec in have or not have else have[0]   # (one on this PC first)
        prev_ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else None
        ctx = prev_ctx if prev_ctx in QWEN4_CONTEXTS else tier["context"]
        if quants:
            models.append({"id": "qwen", "label": QWEN_SHOWN, "note": "recommended", "measure": True,
                           "about": "The larger model: 35B parameters, reads pictures, contexts up to 1M. Its experts "
                                    "sit in RAM and the most used in VRAM.",
                           "quants": quants,
                           "quant": keys.index(rec) if rec in keys else 0, "on_pc": bool(have),
                           "contexts": [{"value": c, "label": context_label(c), "note": "recommended for this PC"
                                         if c == tier["context"] else None} for c in QWEN4_CONTEXTS],
                           "context": QWEN4_CONTEXTS.index(ctx)})
    else:
        ok(f"Model: {INKLING_SHOWN if g is not None else GEMMA4_SHOWN}, since {QWEN_SHOWN} needs more than this GPU's "
           f"{card_gib:.0f} GB")
    if g is not None:
        p = of("ik2")
        args = p.get("args") or []
        contexts = INKLING_CONTEXTS
        fits = INKLING_FITS_BIG if g["vram_gb"] >= INKLING_BIG_VRAM_GB else INKLING_FITS
        prev_ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else None
        ctx = prev_ctx if prev_ctx in contexts else INKLING_DEFAULT_CONTEXT
        where = Path((p.get("installer") or {}).get("models_dir") or N.own_models_dirs(ROOT)[0])
        here = inkling_on_pc(where, near=near)
        before_q = str((p.get("installer") or {}).get("quant") or "")
        rec_q = recommended_inkling_quant(total, g["vram_gb"])
        iq = [{"id": k, "label": k, "size_gb": gb, "warnings": short("ik2", gb, [g]),
               "need_gb": round(gb + 1, 1), "sub": INKLING_DIR,
               "note": " · ".join(x for x in ("on this PC" if inkling_on_pc(where, k, near) else "",
                                              "recommended" if k == rec_q else "") if x) or None,
               "about": about[:1].upper() + about[1:] + ".", "memory": None, "on_pc": inkling_on_pc(where, k, near)}
              for k, (_, gb, about) in INKLING_QUANTS.items()] + window_other_quants(INKLING_REPO, INKLING_QUANTS,
                                                                                    INKLING_DIR) + \
            window_anyones(before_q, INKLING_DIR)
        models.append({"id": "ik2", "label": INKLING_SHOWN, "note": None if models else "recommended",
                       "measure": False, "on_pc": here,
                       "about": "The smaller one: a smaller download, reads pictures. On a 24 GB card all of it fits "
                                "in VRAM and it is very fast; on a smaller one its experts sit in RAM.",
                       "quants": iq, "quant": next((i for i, x in enumerate(iq) if x["id"] == before_q),
                                                   list(INKLING_QUANTS).index(rec_q)),
                       "contexts": [{"value": c, "label": context_label(c), "note": "recommended for this PC"
                                     if c == INKLING_DEFAULT_CONTEXT else None,
                                     "about": f"this GPU holds about {context_label(fits)}: a chat longer than that "
                                              "stops the model" if c > fits else None} for c in contexts],
                       "context": contexts.index(ctx)})
    elif models and IK2_EXE.exists():
        ok(f"Model: {QWEN_SHOWN}, since {INKLING_SHOWN} needs an RTX 30 or newer")
    if gem is not None:
        p = of("gemma4")
        args = p.get("args") or []
        prev_ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else None
        ctx = prev_ctx if prev_ctx in GEMMA4_CONTEXTS else GEMMA4_DEFAULT_CONTEXT
        where = Path((p.get("installer") or {}).get("models_dir") or N.own_models_dirs(ROOT)[0])
        before_q = str((p.get("installer") or {}).get("quant") or "")
        gq = [{"id": k, "label": k, "size_gb": gb, "warnings": short("gemma4", gb, [gem]),
               "need_gb": round(gb + 1, 1), "sub": GEMMA4_DIR,
               "note": " · ".join(x for x in ("on this PC" if gemma4_on_pc(where, k, near) else "",
                                              "recommended" if k == GEMMA4_QUANT else
                                              "set up now" if k == before_q else "") if x) or None,
               "about": about[:1].upper() + about[1:] + ".", "memory": [gemma4_kv_text(c) for c in GEMMA4_CONTEXTS],
               "on_pc": gemma4_on_pc(where, k, near)} for k, (_, gb, about) in GEMMA4_QUANTS.items()]
        gq += window_other_quants(GEMMA4_REPO, GEMMA4_QUANTS, GEMMA4_DIR,
                                  [gemma4_kv_text(c) for c in GEMMA4_CONTEXTS])
        gq += window_anyones(before_q, GEMMA4_DIR, [gemma4_kv_text(c) for c in GEMMA4_CONTEXTS])
        here = any(x["on_pc"] for x in gq)
        pick = before_q if before_q in GEMMA4_QUANTS else GEMMA4_QUANT
        models.append({"id": "gemma4", "label": GEMMA4_SHOWN, "note": None if models else "recommended",
                       "measure": False, "on_pc": here, "about": GEMMA4_ABOUT,
                       "quants": gq, "quant": [x["id"] for x in gq].index(before_q if before_q in [x["id"] for x in gq] else pick),
                       "contexts": [{"value": c, "label": context_label(c), "note": "recommended for this PC"
                                     if c == GEMMA4_DEFAULT_CONTEXT else None, "about": context_about(c)}
                                    for c in GEMMA4_CONTEXTS],
                       "context": GEMMA4_CONTEXTS.index(ctx)})
    first = next((i for i, m in enumerate(models) if m["id"] == config_family(prev)), 0) if prev else \
        next((i for i, m in enumerate(models) if m["on_pc"]), 0)    # (the setup's before, else one on this PC)
    first = min(first, len(models) - 1)
    before = next(((c.get("installer") or {}).get("models_dir") for c in (prev, of("qwen"), of("ik2"), of("gemma4"))
                   if (c.get("installer") or {}).get("models_dir")), None)
    folder = Path(a.models_dir).expanduser().resolve() if a.models_dir else Path(before or N.own_models_dirs(ROOT)[0])
    # (the MTP drafter of Qwen's updated MTP layer drafts when the setup can download it: write_config_qwen)
    drafter = "the DFlash 2 drafter" if not tier["small"] and dm and (getattr(a, "mtp_from_model", False) or
                                                                       qwen_mtp_model() is None) else "the MTP drafter"
    a.engines_here = (["qwen"] if not tier["small"] else []) + (["ik2"] if g is not None else []) + \
        (["gemma4", "moe"] if gem is not None else []) + (["llama"] if llama_here(pc) else []) + \
        (["mistral5"] if MISTRAL5_EXE.exists() and mistral5_gpu(pc) is not None else [])
    import setup_web                                   # (the card's texts)
    got = S.UI.choices({
        "question": "How should Mantissa be set up?",
        "intro": ["All set to what fits this PC best. Change what you like, then Install."],
        "models": models, "model": first, "path": str(folder), "warnings": pc.get("short") or [],
        "measure_label": "Measure the speed at the end",
        "measure_about": "1-2 minutes: Mantissa checks which drafter makes answers faster on this PC. Without it, "
                         f"it uses {'DFlash 2' if drafter.startswith('the DFlash') else 'the MTP drafter'}.",
        "tune_label": setup_web.TUNE_LABEL, "tune_about": setup_web.TUNE_ABOUT,
        # (another model, typed on the card: tools/model_add.py - the contexts of a MoE model, and the engines here)
        "add_contexts": [{"value": c, "label": context_label(c), "note": None, "about": context_about(c)}
                         for c in MOE_CONTEXTS],
        "pc": {"ram_gib": total, "vram_gb": max(x["vram_gb"] for x in pc["gpus"])},
        "add_context": MOE_DEFAULT_CONTEXT,
        "add_own": {"mistral5": {                      # (a family with no button on the card: its own contexts, and
            "contexts": [{"value": c, "label": context_label(c), "note": None, "about": context_about(c)}   # what a
                         for c in MISTRAL5_CONTEXTS],  # file of it here still downloads)
            "context": MISTRAL5_CONTEXTS.index(MISTRAL5_DEFAULT_CONTEXT),
            "extra_gb": round(MISTRAL5_MTP_GB + (0 if getattr(a, "no_vision", False) else MISTRAL5_MMPROJ_GB), 1)}},
        "add_families": a.engines_here})
    if not got:
        return None
    if got["model"] == "add":                          # (another model: as --add-model, its header read on the card)
        v = got.get("verdict") or add_model_look(got["quant"])
        add_model_said(v)
        add_model_route(a, v)
        a.tune_pc = bool(got.get("tune")) or getattr(a, "tune_pc", False)
        a.context, a.models_dir, a.download_model = got["context"], got["folder"], True
        return a.family
    if got["model"] == "gemma4" and got.get("quant"):
        a.gemma4_quant = got["quant"]
    if got["model"] == "ik2" and got.get("quant"):
        a.inkling_quant = got["quant"]
    if got["model"] == "qwen":
        a.qwen_quant = got["quant"]
        a.drafting = "measure" if got["measure"] else "on"
        if not got["measure"]:
            S.UI.plan(QWEN_STEPS_NO_9)
    a.tune_pc = bool(got.get("tune")) or getattr(a, "tune_pc", False)
    a.context = got["context"]
    a.models_dir = got["folder"]
    a.download_model = True
    return got["model"]


def set_up_inkling(a, prev: dict, pc: dict | None, before: dict | None = None) -> Path | None:
    """Inkling 2 Mini's steps: the PC (an NVIDIA GPU from sm_80), the context and the folder, its engine
    (build/mantissa-ik2), the GGUF (found on the PC or downloaded after asking: unsloth's UD-Q4_K_XL, used in place),
    its tokenizer, its image encoder, the config."""
    S.model_named(INKLING_SHOWN)
    if in_window():
        S.UI.plan(INKLING_STEPS if getattr(a, "no_vision", False) else INKLING_STEPS_IMAGES)
    chose = pc is not None
    pc = pc or check_pc(a)                             # 1
    g = inkling_gpu(pc)
    if g is None:
        fail("Inkling 2 Mini's engine needs an NVIDIA GPU from the RTX 30 series on (compute capability 8.0)",
             "set up Qwen4-35B-A3B instead, which runs from the RTX 20 series on")
    if not chose:
        step(2, "your choices")                        # 2
    inst = prev.get("installer") or {}
    prev_args = prev.get("args") or []
    prev_ctx = int(prev_args[prev_args.index("--max-context") + 1]) if "--max-context" in prev_args[:-1] else None
    quant = inkling_quant(a, prev, g["vram_gb"])
    gb = inkling_files(quant)[1]
    if quant != INKLING_QUANT or len(INKLING_QUANTS) > 1:
        ok(f"file: {file_label('ik2', quant)} ({gb:.1f} GB)")
    contexts = INKLING_CONTEXTS
    ctx = choose_context(a, prev_ctx, contexts, INKLING_DEFAULT_CONTEXT)
    ok(f"context: {context_label(ctx) if ctx % 1024 == 0 else ctx} tokens")
    other = (before or {}).get("installer") or {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst.get("models_dir") or other.get("models_dir") or N.own_models_dirs(ROOT)[0]))
    if in_window() and not a.models_dir:
        models = ask_models_dir(models, gb + INKLING_MMPROJ_GB + 1, INKLING_DIR)
    d = models / INKLING_DIR
    ok(f"model folder: {d}")
    short_of("ik2", gb, [g], d)
    llama = engine_step(a, pc, "mantissa-ik2", g)      # (3), 4
    gguf = inkling_model_step(a, d, quant)             # 5
    if gguf is None:
        return None
    tok = inkling_tokenizer_step(any_dir(d, quant), gguf)   # 6
    vision = inkling_vision_step(a, d, gguf, pc, llama)   # 7
    return write_config_inkling(a, g, gguf, tok, ctx, models, d, quant, vision)   # 8


def inkling_id(quant: str) -> str:
    """A quant's --model id: inkling-2-mini for the default, else inkling-2-mini-<quant without UD->, lower case."""
    return INKLING_IDS[0] if quant == INKLING_QUANT else INKLING_IDS[0] + "-" + quant.lower().removeprefix("ud-")


def inkling_quant_of(name: str | None) -> str | None:
    """The quant a --model id names (inkling-2-mini-<any quant>: looked up on Hugging Face by inkling_quant), or None."""
    n = str(name or "").strip().lower()
    hit = next((q for q in INKLING_QUANTS if q != INKLING_QUANT and inkling_id(q) == n), None)
    if hit is None and n.startswith(INKLING_IDS[0] + "-") and len(n) > len(INKLING_IDS[0]) + 1:
        hit = n[len(INKLING_IDS[0]) + 1:].upper()
    return hit


def recommended_inkling_quant(ram_gib: float, vram_gib: float) -> str:
    """The file for this PC: INKLING_QUANT, or the smallest where its experts would not fit the RAM (16 GB)."""
    small = 0 < ram_gib < INKLING_Q4_RAM_GIB and vram_gib < INKLING_BIG_VRAM_GB
    return INKLING_SMALL_RAM_QUANT if small else INKLING_QUANT


def inkling_files(quant: str) -> tuple:
    """(file, GB, about) of a listed quant or of one found on Hugging Face."""
    return INKLING_QUANTS.get(quant) or INKLING_FOUND[quant]


def inkling_another(quant: str) -> str:
    """Another of unsloth's Inkling 2 Mini files, `quant` as typed: looked up, its header checked (it fails with what
    is wrong: mantissa-ik2 has no kernel for its experts' type...), kept in INKLING_FOUND.  Its name in the repo."""
    m = hf_another(INKLING_REPO, INKLING_SHOWN, quant, INKLING_QUANTS, "mantissa-ik2")
    if isinstance(m, str):
        return m
    hit, ((name, (size, sha)),) = m["quant"], m["files"].items()
    INKLING_FOUND[hit] = (name, m["gb"], m["about"])
    _inkling_forms[hit] = {"about": f"Inkling 2 Mini in unsloth's {hit} GGUF", "repo": INKLING_REPO,
                           "revision": m["revision"], "folder": "", "files": {name: size}, "sha256": {name: sha},
                           "download_gb": size / 1e9}
    return hit


def inkling_quant(a, prev: dict, vram_gib: float = 0.0) -> str:
    """The file: --inkling-quant (or --model's), else asked - the one listed (recommended), the one set up before when
    it is another, and "Another file ..." (the repo's others, from Hugging Face); --yes: the one set up before, else
    the default."""
    q = getattr(a, "inkling_quant", None)
    if q:
        return any_pick("ik2", q)
    if getattr(a, "inkling_ask_repo", None):          # (--inkling-repo without --inkling-quant: its files listed)
        repo = hf_repo_of(a.inkling_ask_repo)
        return any_repo("ik2", repo, ask_another(repo, INKLING_SHOWN, [] if repo != INKLING_REPO else INKLING_QUANTS))
    before = str((prev.get("installer") or {}).get("quant") or "")
    keys = list(INKLING_QUANTS)
    mine = [before] if before and before not in keys else []
    rec = recommended_inkling_quant(mem_gb()[0], vram_gib)
    default = keys.index(before) if before in keys else len(keys) if mine else keys.index(rec)
    pick = choose("Which file?", [f"{INKLING_SHOWN} in unsloth's and AgentionAI's GGUFs: a smaller one leaves more VRAM for the experts, "
                                  "a larger one answers a little better."],
                  [(f"{k}  {gb:.1f} GB", "recommended" if k == rec else None, about)
                   for k, (_, gb, about) in INKLING_QUANTS.items()] +
                  [(Q.source_label(k) or k, "set up now", "Not tried by Mantissa: its header is checked again.")
                   for k in mine] +
                  [("Another file ...", None, "Another of unsloth's files for this model, read from Hugging Face: "
                                              "not tried by Mantissa, its header checked before the download.")] +
                  any_option("ik2"),
                  default, getattr(a, "yes", False))
    if pick < len(keys):
        return keys[pick]
    if pick < len(keys) + len(mine):
        return any_pick("ik2", mine[0])
    if pick == len(keys) + len(mine):
        return inkling_another(ask_another(INKLING_REPO, INKLING_SHOWN, INKLING_QUANTS))
    return any_ask("ik2")


def inkling_hf_form(quant: str) -> dict | None:
    """A listed file's download form from Hugging Face's API (no header read): the commit pinned, the file's bytes and
    sha256.  None when the API cannot be read, or it names another file than the list."""
    try:
        import hf_quant
        m = hf_quant.manifest(INKLING_REPO, quant, look=False)
    except Exception:  # noqa: BLE001 - (no network, an API change: the form by the file's own header)
        return None
    name = inkling_files(quant)[0]
    if list(m.get("files") or {}) != [name] or m.get("folder"):
        return None
    size, sha = m["files"][name]
    return {"about": f"Inkling 2 Mini in unsloth's {quant} GGUF", "repo": INKLING_REPO, "revision": m["revision"],
            "folder": "", "files": {name: size}, "sha256": {name: sha}, "download_gb": size / 1e9}


def inkling_form(quant: str = INKLING_QUANT) -> dict:
    """Inkling 2 Mini's GGUF as offer_download's form: its bytes and sha256 from Hugging Face (inkling_hf_form; a file
    found there by inkling_another has its own), else unsloth's file at the repo's head, checked by its own header."""
    if quant in INKLING_GYRO:
        name, (size, sha) = inkling_files(quant)[0], INKLING_GYRO[quant]
        return {"about": f"Inkling 2 Mini in AgentionAI's {quant} GGUF; Apache 2.0", "repo": INKLING_GYRO_REPO,
                "revision": INKLING_GYRO_REVISION, "folder": "", "files": {name: size}, "sha256": {name: sha},
                "download_gb": size / 1e9}
    form = _inkling_forms.get(quant) or inkling_hf_form(quant)
    if form is not None:
        _inkling_forms[quant] = form
        return form
    name, gb, _ = inkling_files(quant)
    return {"about": f"Inkling 2 Mini in unsloth's {quant} GGUF", "repo": INKLING_REPO, "revision": "main",
            "folder": "", "file": name, "shards": 1, "sha256": {}, "download_gb": gb}


def inkling_whole(p: Path) -> bool:
    return p.is_file() and MI.whole_gguf(p, "inkling2", 5 * 10**9) is None   # (unsloth's smallest: 7.8 GB)


def inkling_in(folder: Path, name: str = "", gb: float = 0.0) -> Path | None:
    """Inkling 2 Mini's GGUF in a folder the user showed (a minute at most), or None: any of them, or the file `name` of
    `gb` GB alone (gguf_in)."""
    return gguf_in(folder, inkling_whole, name, gb)


def gguf_in(folder: Path, whole, name: str = "", gb: float = 0.0) -> Path | None:
    """The largest GGUF in a folder that whole(path) takes, or None; with `name`: the one called so, else one of its
    size to the 10 MB its list says (a copy renamed) - another quant or a fine-tune there is not taken for it.  A file
    in place of the folder: that one alone."""
    want = lambda n, size: n.lower().endswith(".gguf") and (   # noqa: E731
        not name or n.lower() == name.lower() or abs(size / 1e9 - gb) < 0.0051)
    if folder.is_file():
        return folder if want(folder.name, folder.stat().st_size) and whole(folder) else None
    hits = MI.scan([folder], want, budget=60, away=())
    return next((p for p, _ in sorted(hits, key=lambda x: (x[0].name.lower() != name.lower(), -x[1])) if whole(p)), None)


def inkling_place(a, src: Path | None, gguf: Path) -> bool:
    """Inkling's GGUF found at src put in place (linked, or copied after a yes): whether it is there now."""
    if src is None:
        return False
    if src != gguf:
        size = src.stat().st_size
        done = MI.link_or_copy(src, gguf, size, False)
        if done is None and ask(f"  {gguf.name} is in {src.parent}, on another drive: copy it "
                                f"({size / 1e9:.1f} GB, faster than the download; the original stays)? (y/n)",
                                ["y", "n"], "y", a.yes) == "y":
            tick = bytes_bar(f"copying {gguf.name}", size)
            try:
                done = MI.link_or_copy(src, gguf, size, True, tick)
            finally:
                tick(None)
        if done is not None:
            ok(f"{gguf.name}: found in {src.parent} - {done}, not downloaded")
    return inkling_whole(gguf)


def inkling_model_step(a, d: Path, quant: str = INKLING_QUANT) -> Path | None:
    """Step 5: <d>/<the quant's file> (Inkling-2-Mini-UD-Q4_K_XL.gguf) - already there, found on this PC (Hugging Face's and LM Studio's
    folders, then every drive by its name: linked into place, or copied after a yes), else downloaded after a yes."""
    step(5, f"the model ({INKLING_SHOWN})")
    name, gb, _ = inkling_files(quant)
    mine = ANY_SOURCES.get(quant) or {}
    if mine.get("local"):                              # (a GGUF on this PC: used where it is)
        if not inkling_whole(mine["local"]):
            fail(f"{mine['local']} is not a whole {INKLING_SHOWN} GGUF", "give the whole file")
        ok(f"{INKLING_SHOWN}: {mine['local'].stat().st_size / 1e9:.1f} GB, used where it is: {mine['local']}")
        return mine["local"]
    d, repo = any_dir(d, quant), mine.get("repo") or (INKLING_GYRO_REPO if quant in INKLING_GYRO else INKLING_REPO)
    gguf = d / name
    wanted = [{"key": name, "names": [name], "size": None}]
    verify = lambda _, path: None if inkling_whole(path) else "not whole, or not Inkling 2 Mini"   # noqa: E731
    cut = []                                           # (files of its name that are not it)
    if not inkling_whole(gguf) and not getattr(a, "no_search", False):
        src = next((p for p in MI.elsewhere(name, repo) if inkling_whole(p)), None)
        if src is None:
            say("  Looking for the model on this PC ...")
            found, cut = look_on_pc(wanted, verify, exclude=[gguf], mine=[d])
            src = found.get(name)
        if src is not None and Path(src) != gguf:
            inkling_place(a, Path(src), gguf)
        elif src is None:
            say("  Not found on this PC.")
    if not inkling_whole(gguf) and in_window() and getattr(S.UI, "locate", None):
        def whole_pc() -> set:
            src = look_on_pc(wanted, verify, whole=True, exclude=[gguf])[0].get(name)
            return {"ik2"} if src is not None and inkling_place(a, Path(src), gguf) else set()
        window_not_found(INKLING_SHOWN, gb,
                         lambda root: {"ik2"} if inkling_place(a, inkling_in(root, name, gb), gguf) else set(), whole_pc,
                         engines_here(a), cut=cut_text(cut))
    if not inkling_whole(gguf):
        if not offer_download(a, f"{INKLING_SHOWN} {quant} ({gb:.0f} GB)", d, [gguf], inkling_form(quant)):
            return None
        if not inkling_whole(gguf):
            fail(f"{gguf} is not a whole Inkling 2 Mini GGUF after the download", "run the setup again: it continues")
    ok(f"{INKLING_SHOWN}: {gguf.stat().st_size / 1e9:.1f} GB" + ("" if in_window() else f" in {d}"))
    return gguf


def inkling_tokenizer_step(d: Path, gguf: Path) -> Path:
    """Step 6: the tokenizer the server reads, written from the GGUF once (<d>/ik2/tokenizer), with the chat template
    Mantissa keeps for Inkling (tools/ik2/chat_template.jinja)."""
    step(6, "the tokenizer")
    tok = d / "ik2"
    if not (tok / "tokenizer" / "vocab.json").exists():
        say("  Writing the tokenizer from the model file ...")
        import strata_tokenizer
        strata_tokenizer.extract(str(gguf), str(tok), str(ROOT / "tools" / "ik2" / "chat_template.jinja"))
    ok("tokenizer: written from the model file")
    return tok / "tokenizer"


def inkling_vision_form() -> dict:
    """Inkling 2 Mini's image encoder (unsloth's mmproj-F16.gguf at the repo's root) as offer_download's form."""
    return dict(root_form(INKLING_REPO, INKLING_MMPROJ, f"{INKLING_SHOWN}'s image encoder (it lets the model read "
                                                        "pictures)", INKLING_MMPROJ_GB), format="mmproj")


def inkling_vision_step(a, d: Path, gguf: Path, pc: dict, llama: Path) -> dict | None:
    """Step 7 (--no-vision: text only): the config's "vision" entry - mantissa-vision with unsloth's mmproj-F16.gguf and
    the vocabulary file tools/vision_vocab.py writes from the GGUF (the encoder's llama.cpp doesn't know the
    architecture) - or None (text only, said why).  On the GPU while a picture is read, in memory the expert cache lends
    it, else on the CPU: the server sees which (serve/server.py's vision_before and vision_after)."""
    if getattr(a, "no_vision", False):
        return None
    step(7, "images (the vision encoder)")
    if not vision_encoder_ready(a, pc, read_json(STAMP), llama):
        return None
    vd = d / "vision"
    f, voc = vd / INKLING_MMPROJ, vd / INKLING_VOCAB
    if MI.whole_gguf(f) is not None:
        if not offer_download(a, f"the image encoder ({INKLING_MMPROJ_GB:.1f} GB)", vd, [f], inkling_vision_form(),
                              addon=True):
            warn(f"the image encoder was not downloaded: the model reads text only ({ME} --setup asks again)")
            return None
        if MI.whole_gguf(f) is not None:
            fail(f"{f} is not whole after the download", "run the setup again: it continues")
    if MI.whole_gguf(voc) is not None:
        try:
            import vision_vocab
            vision_vocab.write_as_llama(gguf, voc, "gpt-4o")   # (Inkling 2's own pre-tokenizer splits as gpt-4o's)
        except (OSError, ValueError) as e:
            warn(f"the image encoder's vocabulary file could not be written ({e}): the model reads text only")
            return None
    ok(f"pictures: ON - the vision encoder {VEXE.name} with {f.name}; it starts only when a picture arrives")
    return {"exe": str(VEXE), "mmproj": str(f), "model": str(voc), "gpu": True}


def quant_config(stem: str, quant: str) -> tuple:
    """(the config a setup of `quant` writes, what the config before says): one config a quant, so a second quant of a
    model doesn't take the first one's place - `stem`.json for the first set up and while it runs that quant,
    `stem`-<quant>.json for another.  A quant set up for the first time starts from the model's config, but for its
    drafter switched off: this setup says whether it drafts."""
    src = ANY_SOURCES.get(quant)                       # (anyone else's: its repository or its file's name)
    tag = "-".join([src["dir"], *([quant.rpartition(":")[2]] if src.get("repo") else [])]) if src else quant
    first = ROOT / f"{stem}.json"
    own = ROOT / f"{stem}-{Q.slug(tag.lower().removeprefix('ud-'))}.json"
    model = read_json(first)
    have = (model.get("installer") or {}).get("quant")
    if not model or have == quant or (have is None and not own.is_file()):
        return first, model
    before = read_json(own)
    if before:
        return own, before
    # (nor with what Tune for this PC kept for the other quant: pc_tuning puts this one's own back, if it was tuned)
    return own, {**{k: v for k, v in model.items() if k != "mtp_off"}, "args": S.untuned_args(model)}


def write_config_inkling(a, g: dict, gguf: Path, tok: Path, ctx: int, models: Path, d: Path,
                         quant: str = INKLING_QUANT, vision: dict | None = None) -> Path:
    """mantissa-inkling-2-mini.json (and its start script), one for each quant (quant_config): the engine with its own
    settings for the card, the context, the GPU; what the config before says that this setup does not ask (the server's
    address and key, engine settings set by hand) kept."""
    step(8, "the configuration" if in_window() else "the configuration and the start script")
    port = a.port or 8080
    cfg_path, old = quant_config(INKLING_CONFIG, quant)
    inst = {"family": "ik2", "quant": quant, **({"external": True} if quant in ANY_SOURCES else {})}
    sampling, effort = Q.model_defaults({"installer": inst})
    cfg = {"exe": str(IK2_EXE), "args": ["--model", str(gguf), "--max-context", str(ctx)], "cwd": str(ROOT),
           "tokenizer": str(tok), "model_name": INKLING_MODEL_NAME, "gpu": [g["index"]],
           "sampling": sampling, "reasoning_effort": effort, "lib_dirs": [str(BUILD)], "port": port}
    if vision:                                         # (Images switched off on the Models page stays off)
        cfg["vision_off" if old.get("vision_off") and not old.get("vision") else "vision"] = vision
    keep_args(list(old.get("args") or []), cfg["args"], ("--parallel",))   # (the Models page's Answers at once)
    keep_server_settings(cfg, old, a)
    port = cfg["port"]
    env = {**(old.get("env") or {}), **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {**inst, "models_dir": str(models), "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M"),
                        **({"thinking_budget_set": True} if (cfg.get("installer") or {}).get("thinking_budget_set")
                           else {})}
    EC.carry(old, cfg)                                 # (llama.cpp's settings, where it was picked for this model)
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok("Ready" if in_window() else f"config: {cfg_path}")
    script = write_run_script(cfg_path, port)
    if not in_window():
        ok(f"start script: {script}")
    return cfg_path


# ------------------------------------------------------------------------------------- any of unsloth's files
# Besides the files the setup lists for a model (the ones Mantissa was run on), any other of its unsloth repository's
# (--gemma4-quant, --inkling-quant, --qwen-quant, "Another file ..." in the menus): read from Hugging Face
# (tools/hf_quant.py) - the commit pinned, each file's bytes and sha256 from the API, its header looked at in ranges
# before the download, and refused when the engine would not load it (an architecture it does not run, experts of a
# type it has no kernel for: gguf_inspect.ENGINE_EXPERT_TYPES).
def repo_quants(repo: str) -> dict:
    """{quant: GB} of every file `repo` has at its head, smallest first (Hugging Face's API)."""
    import hf_quant
    files = hf_quant.quants(hf_quant.tree(repo, hf_quant.commit(repo)), repo)
    return {q: round(sum(f["size"] for f in fs) / 1e9, 2) for q, fs in files.items()}


def quant_named(have, quant: str) -> str | None:
    """The quant of `have` that `quant` names, UD- or not, any case; or None."""
    want = str(quant or "").strip().lower()
    return next((q for q in have if q.lower() in (want, "ud-" + want)), None)


def hf_another(repo: str, shown: str, quant: str, listed, engine: str, one_file: bool = True):
    """Another of `repo`'s files than `listed`, `quant` as typed: looked up on Hugging Face and its header checked - it
    fails saying what is wrong.  A listed one: its name (str).  Else {"quant", "revision", "folder", "files": {name:
    [bytes, sha256]}, "gb", "types", "about", "experts_gib", "manifest" (hf_quant's)}."""
    import hf_quant
    others = ", ".join(listed)
    say(f"  Looking at {repo}'s {quant} on Hugging Face (its header only) ...")
    try:
        have = repo_quants(repo)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"Hugging Face could not be read for {shown}'s files ({e})", f"check the connection, or choose one of {others}")
    hit = quant_named(have, quant)
    if hit is None:
        fail(f"{repo} has no file {quant}", "it has: " + ", ".join(have))
    named = quant_named(listed, hit)
    if named is not None:
        return named
    try:
        m = hf_quant.manifest(repo, hit)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{repo}'s {hit} could not be looked at ({e})", "try again, or choose another file")
    c = m.get("check") or {}
    if not c.get("ok"):
        fail(f"{shown} {hit} would not run here: " + "; ".join(c.get("problems") or ["its header was not read"]),
             f"choose another file: {others}")
    if one_file and (len(m["files"]) != 1 or m.get("folder")):
        fail(f"{shown} {hit} is split in {len(m['files'])} files, and {engine} reads one", f"choose another file: {others}")
    size = sum(v[0] for v in m["files"].values())
    types = sorted(c.get("types") or {})
    ok(f"{hit}: {size / 1e9:.1f} GB, its header checked - not tried by Mantissa yet")
    return {"quant": hit, "revision": m["revision"], "folder": m.get("folder", ""), "files": m["files"],
            "gb": round(size / 1e9, 2), "types": types, "experts_gib": m.get("experts_gib"), "manifest": m,
            "about": "not tried by Mantissa: its header checked, its experts' types (" + ", ".join(types)
                     + f") are read by {engine}"}


def ask_another(repo: str, shown: str, listed) -> str:
    """("Another file ..." in a menu) the repo's other files listed from Hugging Face, one asked: its quant."""
    try:
        have = {k: gb for k, gb in repo_quants(repo).items() if quant_named(listed, k) is None}
    except (OSError, ValueError, SystemExit) as e:
        fail(f"Hugging Face could not be read for {shown}'s files ({e})", f"check the connection, or choose one of "
                                                                          f"{', '.join(listed)}")
    if not have:
        fail(f"{repo} has no other file", f"choose one of {', '.join(listed)}")
    others = list(have)
    pick = choose("Which other file?", ["Not tried by Mantissa: its header is checked before anything is downloaded."],
                  [(f"{k}  {gb:.1f} GB", None, None) for k, gb in have.items()], 0, False)
    return others[pick]


def window_other_quants(repo: str, listed, sub: str, memory=None) -> list:
    """The model card's entries for the repo's files the setup does not list (window_others), after the listed ones;
    sub their folder in the models folder ("{}": the quant's name)."""
    return [{"id": k, "label": k, "size_gb": gb, "need_gb": round(gb + 1, 1), "sub": sub.format(k), "note": "not tried",
             "about": "Not tried by Mantissa: its header is checked on Hugging Face before the download, and the "
                      "setup stops if the engine cannot read it.", "memory": memory, "on_pc": False}
            for k, gb in window_others(repo, listed).items()]


def window_anyones(before: str, sub: str, memory=None) -> list:
    """The model card's entry for a file of anyone else's set up before (Q.source_of: a repository's, or a GGUF on this
    PC): offered again, its header checked again once picked; none for unsloth's."""
    label, src = Q.source_label(before), Q.source_of(before)
    try:
        if src[0] == "local":
            import gguf_inspect as GI
            gb = sum(Path(n).stat().st_size for n in GI.shard_names(src[1])) / 1e9
        elif src[0] == "repo":
            gb = next(v for k, v in repo_quants(src[1]).items() if k == src[2])
        else:
            return []
    except Exception:  # noqa: BLE001 - (the file gone, no network: not offered)
        return []
    return [{"id": before, "label": label, "size_gb": gb, "need_gb": round(1 if src[0] == "local" else gb + 1, 1),
             "sub": sub, "note": "set up now", "memory": memory, "on_pc": src[0] == "local",
             "about": "Not one of the files Mantissa lists, and not measured by Mantissa: its header is checked again."}]


def window_others(repo: str, listed) -> dict:
    """(The setup window's model card, a few seconds) {quant: GB} of the repo's files the setup does not list, or {}
    when Hugging Face cannot be read: offered after the listed ones, their header checked once picked."""
    try:
        return {k: gb for k, gb in repo_quants(repo).items() if quant_named(listed, k) is None}
    except Exception:  # noqa: BLE001 - (no network: the listed files alone)
        return {}


# ------------------------------------------------------------------------------------------------ Gemma 4 26B-A4B
def gemma4_id(quant: str) -> str:
    """A quant's --model id (the Models page's catalog id): gemma-4-26b-a4b for the default, else
    gemma-4-26b-a4b-<quant without UD->, lower case."""
    return GEMMA4_IDS[0] if quant == GEMMA4_QUANT else GEMMA4_IDS[0] + "-" + quant.lower().removeprefix("ud-")


def gemma4_quant_of(name: str | None) -> str | None:
    """The quant a --model id names (gemma4_id: a listed one by its id; gemma-4-26b-a4b-<any quant> another of the
    repo's, looked up there by gemma4_quant), or None."""
    n = str(name or "").strip().lower()
    hit = next((q for q in GEMMA4_QUANTS if q != GEMMA4_QUANT and gemma4_id(q) == n), None)
    if hit is None and n.startswith(GEMMA4_IDS[0] + "-") and len(n) > len(GEMMA4_IDS[0]) + 1:
        hit = n[len(GEMMA4_IDS[0]) + 1:].upper()
    return hit


# another of unsloth's files than GEMMA4_QUANTS lists (--gemma4-quant, "Another file" in the menu): read from Hugging
# Face (tools/hf_quant.py) - its bytes and sha256 from the API, its header looked at in ranges before the download, and
# refused when no GPU kernel of mantissa-gemma4 takes its experts.  {quant: (file, GB, about)} once found, and its
# download form (offer_download's) by quant
GEMMA4_FOUND: dict = {}
_gemma4_forms: dict = {}
GEMMA4_PARTS: dict = {}       # (a file split in parts on Hugging Face, BF16: {quant: its parts}; the engine opens the
                              # first and the others beside it)


def gemma4_files(quant: str) -> tuple:
    """(file, GB, about) of a listed quant or of one found on Hugging Face."""
    return GEMMA4_QUANTS.get(quant) or GEMMA4_FOUND[quant]


def gemma4_repo_quants() -> dict:
    """{quant: GB} of every file the repo has at its head, smallest first (Hugging Face's API)."""
    return repo_quants(GEMMA4_REPO)


def gemma4_another(quant: str) -> str:
    """Another of the repo's files, `quant` as typed (UD- or not, any case): looked up, its header checked (it fails
    with what is wrong), kept in GEMMA4_FOUND.  Its name in the repo."""
    m = hf_another(GEMMA4_REPO, GEMMA4_SHOWN, quant, GEMMA4_QUANTS, "mantissa-gemma4", one_file=False)
    if isinstance(m, str):
        return m
    hit, names = m["quant"], sorted(m["files"])
    GEMMA4_FOUND[hit] = (names[0], m["gb"], m["about"])
    if len(names) > 1:
        GEMMA4_PARTS[hit] = names
    _gemma4_forms[hit] = {"about": f"{GEMMA4_SHOWN} in unsloth's {hit} GGUF; Gemma terms of use", "repo": GEMMA4_REPO,
                          "revision": m["revision"], "folder": m["folder"],
                          "files": {n: v[0] for n, v in m["files"].items()},
                          "sha256": {n: v[1] for n, v in m["files"].items()}, "download_gb": m["gb"]}
    return hit


def gemma4_quant(a, prev: dict) -> str:
    """The file: --gemma4-quant (or --model's: a listed one, or another of the repo's - gemma4_another), else asked
    where there are more than one (the one set up before, else the default, first; "Another file" lists the repo's
    others), else the default."""
    q = getattr(a, "gemma4_quant", None)
    if q:
        return any_pick("gemma4", q)
    if getattr(a, "gemma4_ask_repo", None):           # (--gemma4-repo without --gemma4-quant: its files listed)
        repo = hf_repo_of(a.gemma4_ask_repo)
        return any_repo("gemma4", repo, ask_another(repo, GEMMA4_SHOWN, [] if repo != GEMMA4_REPO else GEMMA4_QUANTS))
    before = str((prev.get("installer") or {}).get("quant") or "")
    keys = list(GEMMA4_QUANTS)
    mine = [before] if before and before not in keys else []     # (another file, set up before: offered again)
    default = keys.index(before) if before in keys else len(keys) if mine else keys.index(GEMMA4_QUANT)
    pick = choose("Which file?", [f"{GEMMA4_SHOWN} in unsloth's GGUFs: a smaller one leaves more VRAM for the experts, "
                                  "a larger one answers a little better."],
                  [(f"{k}  {gb:.1f} GB", "recommended" if k == GEMMA4_QUANT else None, about)
                   for k, (_, gb, about) in GEMMA4_QUANTS.items()] +
                  [(Q.source_label(k) or k, "set up now", "Not tried by Mantissa: its header is checked again.")
                   for k in mine] +
                  [("Another file ...", None, "Another of unsloth's files for this model, read from Hugging Face: "
                                              "not tried by Mantissa, its header checked before the download.")] +
                  any_option("gemma4"),
                  default, getattr(a, "yes", False))
    if pick < len(keys):
        return keys[pick]
    if pick < len(keys) + len(mine):
        return any_pick("gemma4", mine[0])
    if pick == len(keys) + len(mine):
        return gemma4_another(ask_another(GEMMA4_REPO, GEMMA4_SHOWN, GEMMA4_QUANTS))
    return any_ask("gemma4")


def gemma4_gpu(pc: dict) -> dict | None:
    """The GPU Gemma 4 runs on (mantissa-gemma4 takes one): the one with the most VRAM it was compiled for, or None."""
    fit = [g for g in pc["gpus"] if int(g.get("arch") or 0) >= GEMMA4_MIN_CC and not g.get("unified_memory")]
    return max(fit, key=lambda g: g["vram_gb"]) if fit else None


def set_up_gemma4(a, prev: dict, pc: dict | None, before: dict | None = None) -> Path | None:
    """Gemma 4 26B-A4B's steps, as Inkling's: the PC (an NVIDIA GPU), the context and the folder, its engine
    (build/mantissa-gemma4), the GGUF (found on the PC or downloaded after asking: unsloth's UD-Q4_K_XL, used in place),
    its tokenizer, the config."""
    S.model_named(GEMMA4_SHOWN)
    if in_window():
        S.UI.plan(INKLING_STEPS if getattr(a, "no_vision", False) else INKLING_STEPS_IMAGES)
    chose = pc is not None
    pc = pc or check_pc(a)                             # 1
    g = gemma4_gpu(pc)
    if g is None:
        fail(f"{GEMMA4_SHOWN}'s engine needs an NVIDIA GPU from the RTX 20 series on (compute capability 7.5)",
             "set up Qwen4-35B-A3B instead")
    if not chose:
        step(2, "your choices")                        # 2
    inst = prev.get("installer") or {}
    prev_args = prev.get("args") or []
    prev_ctx = int(prev_args[prev_args.index("--max-context") + 1]) if "--max-context" in prev_args[:-1] else None
    quant = gemma4_quant(a, prev)
    gb = gemma4_files(quant)[1]
    ok(f"file: {file_label('gemma4', quant)} ({gb:.1f} GB)")
    ctx = choose_context(a, prev_ctx, GEMMA4_CONTEXTS, GEMMA4_DEFAULT_CONTEXT, gemma4_kv_text)
    ok(f"context: {context_label(ctx) if ctx % 1024 == 0 else ctx} tokens")
    other = (before or {}).get("installer") or {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst.get("models_dir") or other.get("models_dir") or N.own_models_dirs(ROOT)[0]))
    if in_window() and not a.models_dir:
        models = ask_models_dir(models, gb + 1, GEMMA4_DIR)
    d = models / GEMMA4_DIR
    ok(f"model folder: {d}")
    short_of("gemma4", gb, [g], d)
    llama = engine_step(a, pc, "mantissa-gemma4", g)   # (3), 4
    gguf = gemma4_model_step(a, d, quant)              # 5
    if gguf is None:
        return None
    mtp = gemma4_mtp_step(a, d)                        # 5 (its drafter)
    tok = gemma4_tokenizer_step(any_dir(d, quant), gguf)   # 6
    vision = gemma4_vision_step(a, d, gguf, pc, llama)   # 7
    return write_config_gemma4(a, g, gguf, tok, ctx, models, d, quant, vision, mtp)   # 8


def gemma4_kv_text(ctx: int) -> str:
    """What a context takes on the GPU, as the context's menu says it."""
    return f"{ctx * GEMMA4_KV_BYTES / 2**30 + GEMMA4_RING_GIB:.1f} GB of VRAM for its memory, taken from the experts' cache"


def gemma4_hf_form(quant: str) -> dict | None:
    """A listed file's download form from Hugging Face's API (tools/hf_quant.py, no header read): the repo's commit
    pinned, the file's bytes and sha256 - the download checked against them.  None when the API cannot be read, or it
    names another file than the list."""
    try:
        import hf_quant
        m = hf_quant.manifest(GEMMA4_REPO, quant, look=False)
    except Exception:  # noqa: BLE001 - (no network, an API change: the form by the file's own header)
        return None
    name = gemma4_files(quant)[0]
    if list(m.get("files") or {}) != [name] or m.get("folder"):
        return None
    size, sha = m["files"][name]
    return {"about": f"{GEMMA4_SHOWN} in unsloth's {quant} GGUF; Gemma terms of use", "repo": GEMMA4_REPO,
            "revision": m["revision"], "folder": "", "files": {name: size}, "sha256": {name: sha},
            "download_gb": size / 1e9}


def gemma4_form(quant: str = GEMMA4_QUANT) -> dict:
    """Gemma 4's GGUF as offer_download's form: with its bytes and sha256 from Hugging Face (gemma4_hf_form; a file
    found there by gemma4_another has its own), else unsloth's file at the repo's head, checked by its own header."""
    form = _gemma4_forms.get(quant) or gemma4_hf_form(quant)
    if form is not None:
        _gemma4_forms[quant] = form
        return form
    name, gb, _ = gemma4_files(quant)
    return {"about": f"{GEMMA4_SHOWN} in unsloth's {quant} GGUF; Gemma terms of use", "repo": GEMMA4_REPO,
            "revision": "main", "folder": "", "file": name, "shards": 1, "sha256": {}, "download_gb": gb}


def gemma4_whole(p: Path) -> bool:
    return p.is_file() and MI.whole_gguf(p, "gemma4", 5 * 10**9) is None   # (anyone's IQ1: from ~7 GB)


def gemma4_in(folder: Path, name: str, gb: float) -> Path | None:
    """Gemma 4's file `name`, of `gb` GB, in a folder the user showed (a minute at most), or None (gguf_in)."""
    return gguf_in(folder, gemma4_whole, name, gb)


def gemma4_place(a, src: Path | None, gguf: Path) -> bool:
    """Gemma 4's GGUF found at src put in place (linked, or copied after a yes): whether it is there now."""
    if src is None:
        return False
    if src != gguf:
        size = src.stat().st_size
        done = MI.link_or_copy(src, gguf, size, False)
        if done is None and ask(f"  {gguf.name} is in {src.parent}, on another drive: copy it "
                                f"({size / 1e9:.1f} GB, faster than the download; the original stays)? (y/n)",
                                ["y", "n"], "y", a.yes) == "y":
            tick = bytes_bar(f"copying {gguf.name}", size)
            try:
                done = MI.link_or_copy(src, gguf, size, True, tick)
            finally:
                tick(None)
        if done is not None:
            ok(f"{gguf.name}: found in {src.parent} - {done}, not downloaded")
    return gemma4_whole(gguf)


def gemma4_model_step(a, d: Path, quant: str = GEMMA4_QUANT) -> Path | None:
    """Step 5: <d>/<the quant's file> (gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf) - already there, found on this PC (Hugging
    Face's and LM Studio's folders, then every drive by its name: linked into place, or copied after a yes), else
    downloaded after a yes."""
    step(5, f"the model ({GEMMA4_SHOWN})")
    name, gb, _ = gemma4_files(quant)
    mine = ANY_SOURCES.get(quant) or {}
    if mine.get("local"):                              # (a GGUF on this PC: used where it is, its shards beside it)
        if not gemma4_whole(mine["local"]):
            fail(f"{mine['local']} is not a whole {GEMMA4_SHOWN} GGUF", "give the whole file")
        ok(f"{GEMMA4_SHOWN}: used where it is: {mine['local']}")
        return mine["local"]
    d, repo = any_dir(d, quant), mine.get("repo") or GEMMA4_REPO
    gguf = d / name
    if GEMMA4_PARTS.get(quant):                        # (in parts: all of them downloaded into d, the first given)
        parts = [d / n for n in GEMMA4_PARTS[quant]]
        whole = lambda: gemma4_whole(parts[0]) and all(MI.whole_gguf(p) is None for p in parts[1:])   # noqa: E731
        if not whole():
            if not offer_download(a, f"{GEMMA4_SHOWN} {quant} ({gb:.0f} GB in {len(parts)} files)", d, parts,
                                  gemma4_form(quant)):
                return None
            if not whole():
                fail(f"{d}: {GEMMA4_SHOWN} {quant}'s {len(parts)} files are not whole after the download",
                     "run the setup again: it continues")
        ok(f"{GEMMA4_SHOWN}: {sum(p.stat().st_size for p in parts) / 1e9:.1f} GB in {len(parts)} files"
           + ("" if in_window() else f" in {d}"))
        return gguf
    wanted = [{"key": name, "names": [name], "size": None}]
    verify = lambda _, path: None if gemma4_whole(path) else f"not whole, or not {GEMMA4_SHOWN}"   # noqa: E731
    cut = []                                           # (files of its name that are not it)
    if not gemma4_whole(gguf) and not getattr(a, "no_search", False):
        src = next((p for p in MI.elsewhere(name, repo) if gemma4_whole(p)), None)
        if src is None:
            say("  Looking for the model on this PC ...")
            found, cut = look_on_pc(wanted, verify, exclude=[gguf], mine=[d])
            src = found.get(name)
        if src is not None and Path(src) != gguf:
            gemma4_place(a, Path(src), gguf)
        elif src is None:
            say("  Not found on this PC.")
    if not gemma4_whole(gguf) and in_window() and getattr(S.UI, "locate", None):
        def whole_pc() -> set:
            src = look_on_pc(wanted, verify, whole=True, exclude=[gguf])[0].get(name)
            return {"gemma4"} if src is not None and gemma4_place(a, Path(src), gguf) else set()
        window_not_found(GEMMA4_SHOWN, gb,
                         lambda root: {"gemma4"} if gemma4_place(a, gemma4_in(root, name, gb), gguf) else set(), whole_pc,
                         engines_here(a), cut=cut_text(cut))
    if not gemma4_whole(gguf):
        if not offer_download(a, f"{GEMMA4_SHOWN} {quant} ({gb:.0f} GB)", d, [gguf], gemma4_form(quant)):
            return None
        if not gemma4_whole(gguf):
            fail(f"{gguf} is not a whole {GEMMA4_SHOWN} GGUF after the download", "run the setup again: it continues")
    ok(f"{GEMMA4_SHOWN}: {gguf.stat().st_size / 1e9:.1f} GB" + ("" if in_window() else f" in {d}"))
    return gguf


def gemma4_tokenizer_step(d: Path, gguf: Path) -> Path:
    """Step 6: the tokenizer the server reads, written from the GGUF once (<d>/gemma4/tokenizer), with the chat
    template Mantissa keeps for Gemma 4 (tools/gemma4/chat_template.jinja: the GGUF's own, llama.cpp's copy)."""
    step(6, "the tokenizer")
    tok = d / "gemma4"
    if not (tok / "tokenizer" / "vocab.json").exists():
        say("  Writing the tokenizer from the model file ...")
        import strata_tokenizer
        strata_tokenizer.extract(str(gguf), str(tok), str(ROOT / "tools" / "gemma4" / "chat_template.jinja"))
    ok("tokenizer: written from the model file")
    return tok / "tokenizer"


def root_form(repo: str, name: str, about: str, gb: float) -> dict:
    """A file at the root of a model's repo (a drafter, an image encoder) as offer_download's form: its bytes and
    sha256 from Hugging Face's API at the repo's commit, else the file at the repo's head, checked by its own header."""
    try:
        import hf_quant
        sha = hf_quant.commit(repo)
        f = next(x for x in hf_quant.tree(repo, sha) if x["path"] == name and x.get("sha256"))
        return {"about": about, "repo": repo, "revision": sha, "folder": "", "files": {name: f["size"]},
                "sha256": {name: f["sha256"]}, "download_gb": f["size"] / 1e9}
    except Exception:  # noqa: BLE001 - (no network, an API change: the file by its own header)
        return {"about": about, "repo": repo, "revision": "main", "folder": "", "file": name, "shards": 1,
                "sha256": {}, "download_gb": gb}


def gemma4_root_form(name: str, about: str, gb: float) -> dict:
    return root_form(GEMMA4_REPO, name, about, gb)


def gemma4_mtp_step(a, d: Path) -> Path | None:
    """(Step 5, after the model) Gemma 4's MTP drafter - unsloth's mtp-gemma-4-26B-A4B-it.gguf (Q8_0, 0.46 GB) in the
    model's folder, the engine's --mtp: it drafts tokens the model checks, the same answers faster (+7.5-10.6% on an
    RTX 5060 8 GB, its layers taken from the expert cache) - or None: --drafting off, or not downloaded."""
    if getattr(a, "drafting", None) == "off":
        ok("drafter: off (--drafting off)")
        return None
    f = d / GEMMA4_MTP
    if MI.whole_gguf(f) is not None:
        m = gemma4_root_form(GEMMA4_MTP, f"{GEMMA4_SHOWN}'s MTP drafter (unsloth's Q8_0)", GEMMA4_MTP_GB)
        if not offer_download(a, f"its MTP drafter ({GEMMA4_MTP_GB:.1f} GB)", d, [f], m, optional=True):
            warn("the MTP drafter was not downloaded: the model answers without it (the setup asks again)")
            return None
        if MI.whole_gguf(f) is not None:
            fail(f"{f} is not whole after the download", "run the setup again: it continues")
    ok(f"drafter: {f.name}, on (the Models page turns it off)")
    return f


def gemma4_vision_form() -> dict:
    """Gemma 4's vision tower (unsloth's mmproj-F16.gguf at the repo's root) as offer_download's form."""
    return dict(gemma4_root_form(GEMMA4_MMPROJ, f"{GEMMA4_SHOWN}'s vision tower (it lets the model read pictures): "
                                                "llama.cpp's mmproj of it", GEMMA4_MMPROJ_GB), format="mmproj")


def engine_takes_vision(exe: Path) -> bool:
    """Whether this mantissa-gemma4 takes --vision (its --help lists it): an engine from before it refuses the flag."""
    try:
        r = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return "--vision" in (r.stdout or "") + (r.stderr or "")


def gemma4_vision_step(a, d: Path, gguf: Path, pc: dict | None = None, llama: Path | None = None) -> dict | None:
    """Step 7 (on by default since a chat with a picture ran end to end on an RTX 5060; --no-vision: text only): the
    config's "vision" entry - mantissa-vision with unsloth's mmproj-F16.gguf (in <model folder>/vision) and the GGUF -
    or None (text only, said why).  The server starts the encoder when a request carries a picture, mantissa-gemma4
    (--vision) places its rows at the picture's <|image|> tokens.  An engine without --vision: text only."""
    if getattr(a, "no_vision", False):
        return None
    step(7, "images (the vision encoder)")
    if not engine_takes_vision(GEMMA4_EXE):
        ok(f"pictures: not with this engine ({GEMMA4_EXE.name} reads text only; {ME} --setup after an update asks "
           "again)")
        return None
    if pc is None or llama is None:
        if not VEXE.exists():
            warn(f"this Mantissa came without the vision encoder ({VEXE}): the model reads text only")
            return None
    elif not vision_encoder_ready(a, pc, read_json(STAMP), llama):
        return None
    vd = d / "vision"
    f = vd / GEMMA4_MMPROJ
    if MI.whole_gguf(f) is not None:
        m = gemma4_vision_form()
        if not offer_download(a, f"the vision tower ({GEMMA4_MMPROJ_GB:.1f} GB)", vd, [f], m, optional=True):
            warn(f"the vision tower was not downloaded: the model reads text only ({ME} --setup asks again)")
            return None
        if MI.whole_gguf(f) is not None:
            fail(f"{f} is not whole after the download", "run the setup again: it continues")
    ok(f"pictures: ON - the vision encoder {VEXE.name} with {f.name}; it starts only when a picture arrives")
    return {"exe": str(VEXE), "mmproj": str(f), "model": str(gguf), "gpu": True, "max_tokens": GEMMA4_IMAGE_TOKENS}


def write_config_gemma4(a, g: dict, gguf: Path, tok: Path, ctx: int, models: Path, d: Path,
                        quant: str = GEMMA4_QUANT, vision: dict | None = None, mtp: Path | None = None) -> Path:
    """mantissa-gemma-4-26b-a4b.json (and its start script), one for each quant (quant_config): mantissa-gemma4 on the
    GGUF with the context, on the GPU (its expert cache, chunk and CPU lane its own: the Models page sets them); what
    the config before says that this setup does not ask (the server's address and key, engine settings set by hand)
    kept."""
    step(8, "the configuration" if in_window() else "the configuration and the start script")
    port = a.port or 8080
    cfg_path, old = quant_config(GEMMA4_CONFIG, quant)
    inst = {"family": "gemma4", "quant": quant, **({"external": True} if quant in ANY_SOURCES else {})}
    sampling, effort = Q.model_defaults({"installer": inst})
    args = ["--model", str(gguf), "--max-context", str(ctx)]
    old_args = [str(x) for x in old.get("args") or []]
    for f in GEMMA4_KEPT_FLAGS:                        # (the Models page's engine settings, kept)
        if f in old_args[:-1]:
            args += [f, old_args[old_args.index(f) + 1]]
    cfg = {"exe": str(GEMMA4_EXE), "args": args, "cwd": str(ROOT),
           "tokenizer": str(tok), "model_name": GEMMA4_MODEL_NAME, "gpu": [g["index"]],
           "sampling": sampling, "reasoning_effort": effort, "lib_dirs": [str(BUILD)], "port": port}
    if mtp is not None and old.get("mtp_off") and "--mtp" not in old_args:
        cfg["mtp_off"] = str(mtp)                      # (switched off on the Models page: kept off)
    elif mtp is not None:
        args += ["--mtp", str(mtp)]
    if vision:                                         # (the server adds --vision and caps a picture to the chunk)
        cfg["vision"] = vision
        if "--chunk" in args[:-1] and int(args[args.index("--chunk") + 1]) < GEMMA4_IMAGE_TOKENS:
            del args[args.index("--chunk"):args.index("--chunk") + 2]
        if "--chunk" not in args:                      # (a picture in one prompt pass: ~130 MB of the expert cache)
            args += ["--chunk", str(GEMMA4_VISION_CHUNK)]
    for k in ("host", "api_key", "cors_origins", "mcp_servers"):
        if old.get(k) is not None:
            cfg[k] = old[k]
    env = {**(old.get("env") or {}), **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {**inst, "models_dir": str(models), "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M")}
    EC.carry(old, cfg)                                 # (llama.cpp's settings, where it was picked for this model)
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok("Ready" if in_window() else f"config: {cfg_path}")
    script = write_run_script(cfg_path, port)
    if not in_window():
        ok(f"start script: {script}")
    return cfg_path


# ------------------------------------------------------------------------------------------- Mistral 5 Nano
def mistral5_id(quant: str) -> str:
    """A quant's --model id (and the Models page's): mistral-5-nano for the default, mistral-5-nano-q2_k_xl ..."""
    return MISTRAL5_IDS[0] if quant == MISTRAL5_QUANT else mistral5_named(MISTRAL5_IDS[0], quant)


def mistral5_named(stem: str, quant: str) -> str:
    return f"{stem}-{quant.lower().removeprefix('ud-')}"


def mistral5_quant_of(name: str | None) -> str | None:
    """The quant a --model id names (mistral5_id; the default by its own name too), or None."""
    n = str(name or "").strip().lower()
    return next((q for q in MISTRAL5_QUANTS if mistral5_named(MISTRAL5_IDS[0], q) == n), None)


def mistral5_config(quant: str) -> Path:
    """A quant's config: mantissa-mistral-5-nano.json for MISTRAL5_PLAIN_QUANT, else with its name after it."""
    return ROOT / f"{MISTRAL5_CONFIG if quant == MISTRAL5_PLAIN_QUANT else mistral5_named(MISTRAL5_CONFIG, quant)}.json"


def mistral5_gpu(pc: dict) -> dict | None:
    """The GPU Mistral 5 Nano runs on (mantissa-nemochonk takes one): the one with the most VRAM, or None."""
    fit = [g for g in pc["gpus"] if int(g.get("arch") or 0) >= MISTRAL5_MIN_CC and not g.get("unified_memory")]
    return max(fit, key=lambda g: g["vram_gb"]) if fit else None


def mistral5_parts(quant: str) -> list:
    """A quant's file names on Hugging Face, its parts in order (UD-Q4_K_XL and UD-Q8_K_XL come in two)."""
    first = MISTRAL5_QUANTS[quant][0]
    m = SHARD_RE.search(first)
    if not m:
        return [first]
    n, stem = int(m.group(2)), first[:m.start()]
    return [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def mistral5_form(quant: str) -> dict:
    """A quant's files as offer_download's form: bytes and sha256 from Hugging Face's API at the repo's commit (a split
    one in its folder), else the files at the repo's head, checked by their own headers."""
    names = mistral5_parts(quant)
    if quant in MISTRAL5_PINNED:
        repo, revision, size, sha = MISTRAL5_PINNED[quant]
        maker = Q.OTHERS[("mistral5", quant)].split(" ", 1)[0]
        return {"about": f"{MISTRAL5_SHOWN} in {maker}'s {quant} GGUF; Mistral's own license",
                "repo": repo, "revision": revision, "folder": "", "files": {names[0]: size},
                "sha256": {names[0]: sha}, "download_gb": size / 1e9}
    about = f"{MISTRAL5_SHOWN} in unsloth's {quant} GGUF; Apache 2.0"
    try:
        import hf_quant
        m = hf_quant.manifest(MISTRAL5_REPO, quant, look=False)
        if sorted(m.get("files") or {}) == sorted(names):
            return {"about": about, "repo": MISTRAL5_REPO, "revision": m["revision"], "folder": m.get("folder") or "",
                    "files": {n: m["files"][n][0] for n in names}, "sha256": {n: m["files"][n][1] for n in names},
                    "download_gb": sum(m["files"][n][0] for n in names) / 1e9}
    except (Exception, SystemExit):  # noqa: BLE001 - (no network, an API change: the files by their own headers)
        pass
    folder = quant if len(names) > 1 else ""
    return {"about": about, "repo": MISTRAL5_REPO, "revision": "main", "folder": folder, "file": names[0],
            "shards": len(names), "sha256": {}, "download_gb": MISTRAL5_QUANTS[quant][1]}


def mistral5_root_form(name: str, about: str, gb: float) -> dict:
    return root_form(MISTRAL5_REPO, name, about, gb)


def mistral5_whole(p: Path) -> bool:
    return p.is_file() and MI.whole_gguf(p, "nemochonk", 5 * 10**9) is None


def mistral5_listed(p: Path) -> str | None:
    """The quant of the Models page's list that a GGUF on this PC is - a split one by its first part -, or None: its
    name ("... (1).gguf", a browser's second copy, too), and its bytes as the list says them."""
    import gguf_inspect as GI
    try:
        size = sum(Path(x).stat().st_size for x in GI.shard_names(str(p)))
    except OSError:                                    # (a part is not there)
        return None
    name = re.sub(r" \(\d+\)(?=\.gguf$)", "", p.name, flags=re.I).lower()
    for quant, (first, gb, _) in MISTRAL5_QUANTS.items():
        same = size == MISTRAL5_PINNED[quant][2] if quant in MISTRAL5_PINNED else abs(size / 1e9 - gb) < 0.0051
        if name == first.lower() and same:
            return quant
    return None


def mistral5_own_file(a, quant: str) -> Path | None:
    """The quant's GGUF where the user keeps it, outside Mantissa's folders: the one they chose (add_model_route), or the
    one the setup before took (its config's --model); None: neither, or not whole."""
    args = [str(x) for x in read_json(mistral5_config(quant)).get("args") or []]
    for p in (getattr(a, "mistral5_file", None), args[args.index("--model") + 1] if "--model" in args[:-1] else None):
        if p and mistral5_whole(Path(p)) and mistral5_listed(Path(p)) == quant:
            return Path(p)
    return None


def mistral5_model_step(a, d: Path, quant: str) -> Path | None:
    """Step 5: the quant's file, or all its parts - where the user keeps it (mistral5_own_file: used there), in <d>,
    found on this PC (Hugging Face's and LM Studio's folders, then as look_on_pc: linked into place), else downloaded
    after a yes.  Returns the file, or the first part, the engine opens."""
    step(5, f"the model ({MISTRAL5_SHOWN})")
    mine = mistral5_own_file(a, quant)
    if mine is not None and mine.parent != d:
        ok(f"{MISTRAL5_SHOWN}: used where it is: {mine}")
        return mine
    gb = MISTRAL5_QUANTS[quant][1]
    parts = [d / n for n in mistral5_parts(quant)]
    repo = MISTRAL5_PINNED[quant][0] if quant in MISTRAL5_PINNED else MISTRAL5_REPO
    whole = lambda: mistral5_whole(parts[0]) and all(MI.whole_gguf(p) is None for p in parts[1:])   # noqa: E731
    if not whole() and not getattr(a, "no_search", False):
        left = [p for p in parts if MI.whole_gguf(p) is not None]
        size = MISTRAL5_PINNED[quant][2] if quant in MISTRAL5_PINNED else None   # (published twice under one name)

        def verify(key: str, p: Path) -> str | None:
            if size and p.stat().st_size != size:
                return "another version of it"
            return MI.whole_gguf(p) if key != parts[0].name else None if mistral5_whole(p) else \
                f"not whole, or not {MISTRAL5_SHOWN}"
        say("  Looking for the model on this PC ...")
        found, _ = look_on_pc([{"key": p.name, "names": [p.name], "size": None, "repo": repo,
                                "folder": quant if len(parts) > 1 else ""} for p in left], verify, exclude=left, mine=[d])
        for p in left:
            src = found.get(p.name)
            done = MI.link_or_copy(src, p, src.stat().st_size, False) if src is not None else None
            if done is not None:
                ok(f"{p.name}: found in {src.parent} - {done}, not downloaded")
            elif src is not None and len(parts) == 1:  # (on another drive, and no link to it can be made)
                ok(f"{MISTRAL5_SHOWN}: used where it is: {src}")
                return src
    if not whole():
        what = f"{MISTRAL5_SHOWN} {quant} ({gb:.0f} GB" + (f" in {len(parts)} files)" if len(parts) > 1 else ")")
        if not offer_download(a, what, d, parts, mistral5_form(quant)):
            return None
        if not whole():
            fail(f"{d}: {MISTRAL5_SHOWN} {quant} is not whole after the download", "run the setup again: it continues")
    ok(f"{MISTRAL5_SHOWN}: {sum(p.stat().st_size for p in parts) / 1e9:.1f} GB" + ("" if in_window() else f" in {d}"))
    return parts[0]


def mistral5_tokenizer_step(d: Path, gguf: Path) -> Path:
    """Step 6: the tokenizer the server reads, written from the GGUF once (<d>/mistral5/tokenizer)."""
    step(6, "the tokenizer")
    tok = d / "mistral5"
    if not (tok / "tokenizer" / "vocab.json").exists():
        say("  Writing the tokenizer from the model file ...")
        import strata_tokenizer
        strata_tokenizer.extract(str(gguf), str(tok))
    ok("tokenizer: written from the model file")
    return tok / "tokenizer"


def mistral5_mtp_step(a, d: Path) -> Path | None:
    """(Step 5, after the model) unsloth's MTP head (Q8_0, its experts MXFP4, 3.5 GB) in the model's folder, the
    engine's --mtp - or None: --drafting off, or not downloaded."""
    if getattr(a, "drafting", None) == "off":
        ok("drafter: off (--drafting off)")
        return None
    f = d / MISTRAL5_MTP
    if MI.whole_gguf(f) is not None:
        m = mistral5_root_form(MISTRAL5_MTP, f"{MISTRAL5_SHOWN}'s MTP head (unsloth's Q8_0)", MISTRAL5_MTP_GB)
        if not offer_download(a, f"its MTP head ({MISTRAL5_MTP_GB:.1f} GB)", d, [f], m, addon=True):
            warn("the MTP head was not downloaded: the model answers without it (the setup asks again)")
            return None
        if MI.whole_gguf(f) is not None:
            fail(f"{f} is not whole after the download", "run the setup again: it continues")
    ok(f"drafter: {f.name}, on (the Models page turns it off)")
    return f


def mistral5_vision_step(a, d: Path, gguf: Path, pc: dict | None = None, llama: Path | None = None) -> dict | None:
    """Step 7 (--no-vision: text only): the config's "vision" entry - mantissa-vision with unsloth's mmproj-F16.gguf
    and the vocabulary file tools/nemochonk_vision_vocab.py writes from the GGUF (the encoder's llama.cpp doesn't know
    the nemochonk architecture), on the CPU - or None (text only, said why)."""
    if getattr(a, "no_vision", False):
        return None
    step(7, "images (the vision encoder)")
    if pc is None or llama is None:
        if not VEXE.exists():
            warn(f"this Mantissa came without the vision encoder ({VEXE}): the model reads text only")
            return None
    elif not vision_encoder_ready(a, pc, read_json(STAMP), llama):
        return None
    vd = d / "vision"
    f = vd / MISTRAL5_MMPROJ
    if MI.whole_gguf(f) is not None:
        m = dict(mistral5_root_form(MISTRAL5_MMPROJ, f"{MISTRAL5_SHOWN}'s image encoder (it lets the model read "
                                                     "pictures)", MISTRAL5_MMPROJ_GB), format="mmproj")
        if not offer_download(a, f"the image encoder ({MISTRAL5_MMPROJ_GB:.1f} GB)", vd, [f], m, addon=True):
            warn(f"the image encoder was not downloaded: the model reads text only ({ME} --setup asks again)")
            return None
        if MI.whole_gguf(f) is not None:
            fail(f"{f} is not whole after the download", "run the setup again: it continues")
    voc = vd / MISTRAL5_VOCAB
    if MI.whole_gguf(voc) is not None:
        say("  Writing the image encoder's vocabulary file ...")
        r = run([sys.executable, str(ROOT / "tools" / "nemochonk_vision_vocab.py"), str(gguf), str(voc)], check=False)
        if r.returncode != 0 or MI.whole_gguf(voc) is not None:
            warn("the image encoder's vocabulary file could not be written: the model reads text only")
            return None
    ok(f"pictures: ON - the vision encoder {VEXE.name} with {f.name}; it starts only when a picture arrives")
    return {"exe": str(VEXE), "mmproj": str(f), "model": str(voc), "gpu": False}


def set_up_mistral5(a, prev: dict, pc: dict | None, before: dict | None = None) -> Path | None:
    """Mistral 5 Nano's steps, as Gemma 4's: the PC (an NVIDIA GPU), the context and the folder, its engine
    (build/mantissa-nemochonk), its GGUF (MISTRAL5_QUANT unless --model names another), its MTP head, its tokenizer,
    the image encoder, the config."""
    S.model_named(MISTRAL5_SHOWN)
    if in_window():
        S.UI.plan(INKLING_STEPS if getattr(a, "no_vision", False) else INKLING_STEPS_IMAGES)
    chose = pc is not None
    pc = pc or check_pc(a)                             # 1
    g = mistral5_gpu(pc)
    if g is None:
        fail(f"{MISTRAL5_SHOWN}'s engine needs an NVIDIA GPU from the RTX 20 series on (compute capability 7.5)",
             "set up Qwen4-35B-A3B instead")
    if not chose:
        step(2, "your choices")                        # 2
    inst = prev.get("installer") or {}
    prev_args = prev.get("args") or []
    prev_ctx = int(prev_args[prev_args.index("--max-context") + 1]) if "--max-context" in prev_args[:-1] else None
    quant = getattr(a, "mistral5_quant", None) or MISTRAL5_QUANT
    gb = MISTRAL5_QUANTS[quant][1]
    ok(f"file: {Q.shown('mistral5', quant).split(Q.SEP)[-1]} ({gb:.1f} GB)")
    ctx = choose_context(a, prev_ctx, MISTRAL5_CONTEXTS, MISTRAL5_DEFAULT_CONTEXT)
    ok(f"context: {context_label(ctx) if ctx % 1024 == 0 else ctx} tokens")
    other = (before or {}).get("installer") or {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst.get("models_dir") or other.get("models_dir") or N.own_models_dirs(ROOT)[0]))
    if in_window() and not a.models_dir:
        models = ask_models_dir(models, gb + MISTRAL5_MTP_GB + MISTRAL5_MMPROJ_GB + 1, MISTRAL5_DIR)
    d = models / MISTRAL5_DIR
    ok(f"model folder: {d}")
    short_of("mistral5", gb, [g], d)
    llama = engine_step(a, pc, "mantissa-nemochonk", g)   # (3), 4
    gguf = mistral5_model_step(a, d / quant if len(mistral5_parts(quant)) > 1 else d, quant)   # 5
    if gguf is None:
        return None
    mtp = mistral5_mtp_step(a, d)                      # 5 (its drafter)
    tok = mistral5_tokenizer_step(d, gguf)             # 6
    vision = mistral5_vision_step(a, d, gguf, pc, llama)   # 7
    return write_config_mistral5(a, g, gguf, tok, ctx, models, d, quant, vision, mtp)   # 8


def write_config_mistral5(a, g: dict, gguf: Path, tok: Path, ctx: int, models: Path, d: Path, quant: str,
                          vision: dict | None = None, mtp: Path | None = None) -> Path:
    """mantissa-mistral-5-nano.json (and its start script), one for each quant (-<quant> but for MISTRAL5_PLAIN_QUANT's): the
    engine on the GGUF with the context; what the config before says that this setup does not ask (the server's address
    and key, engine settings set by hand) kept."""
    step(8, "the configuration" if in_window() else "the configuration and the start script")
    port = a.port or 8080
    cfg_path = mistral5_config(quant)
    old = read_json(cfg_path)
    inst = {"family": "mistral5", "quant": quant}
    sampling, effort = Q.model_defaults({"installer": inst})
    args = ["--model", str(gguf), "--max-context", str(ctx)]
    old_args = [str(x) for x in old.get("args") or []]
    if "--cpu-threads" in old_args[:-1]:
        args += ["--cpu-threads", old_args[old_args.index("--cpu-threads") + 1]]
    cfg = {"exe": str(MISTRAL5_EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(tok),
           "model_name": MISTRAL5_MODEL_NAME, "gpu": [g["index"]], "sampling": sampling, "reasoning_effort": effort,
           "lib_dirs": [str(BUILD)], "port": port}
    if mtp is not None and old.get("mtp_off") and "--mtp" not in old_args:
        cfg["mtp_off"] = str(mtp)                      # (switched off on the Models page: kept off)
    elif mtp is not None:
        args += ["--mtp", str(mtp)]
    if vision:
        cfg["vision"] = vision
    for k in ("host", "api_key", "cors_origins", "mcp_servers"):
        if old.get(k) is not None:
            cfg[k] = old[k]
    kept = {k: v for k, v in (old.get("env") or {}).items() if v not in MISTRAL5_OLD_ENV.get(k, ())}
    cfg["env"] = {**MISTRAL5_ENV, **kept, **parse_env(a.env)}
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {**inst, "models_dir": str(models), "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M")}
    EC.carry(old, cfg)                                 # (llama.cpp's settings, where it was picked for this model)
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok("Ready" if in_window() else f"config: {cfg_path}")
    script = write_run_script(cfg_path, port)
    if not in_window():
        ok(f"start script: {script}")
    return cfg_path


def gemma4_on_pc(models: Path, quant: str = GEMMA4_QUANT, near=()) -> bool:
    """A Gemma 4 GGUF is on this PC: in the models folder, where Hugging Face or LM Studio keep it, or among `near`
    (MI.handy)."""
    name = gemma4_files(quant)[0]
    return any(gemma4_whole(p) for p in [models / GEMMA4_DIR / name] + MI.elsewhere(name, GEMMA4_REPO) +
               [p for p, _ in near if p.name.lower() == name.lower()])


# ------------------------------------------------------------------------- Gemma 4 and Inkling 2 Mini: anyone's files
# Besides unsloth's files, a Gemma 4 26B-A4B or an Inkling 2 Mini GGUF from anyone else's Hugging Face repository (a
# fine-tune, someone's own quants: --gemma4-repo / --inkling-repo, "A file of anyone else's" in the terminal's menu) or
# a GGUF on this PC (--gemma4-gguf / --inkling-gguf): the engine runs what its header says it can (tools/hf_quant.py:
# the architecture, the experts' types, the other weights'), the rest is refused before the download.  The config
# keeps where it came from in installer.quant (Q.source_of: ORG/NAME:QUANT, or the file's path); the files go in a
# folder of their own in the model's, the tokenizer written from them there; the vision tower and the MTP drafter stay
# unsloth's (a fine-tune of the text model leaves the tower, and its drafter guesses from the same vocabulary).
ANY = {"gemma4": {"shown": GEMMA4_SHOWN, "repo": GEMMA4_REPO, "engine": "mantissa-gemma4", "archs": ("gemma4",),
                  "flag": "--gemma4", "one_file": False,
                  "e.g.": "someone/gemma-4-26B-A4B-it-abliterated-GGUF"},
       "ik2": {"shown": INKLING_SHOWN, "repo": INKLING_REPO, "engine": "mantissa-ik2",
               "archs": ("inkling2", "inkling2_loop"), "flag": "--inkling", "one_file": True,
               "e.g.": "someone/Inkling-2-Mini-abliterated-GGUF"}}
ANY_SOURCES: dict = {}        # {key: {"family", "repo" (None: on this PC), "local" (its path), "dir" (its folder)}}


def any_note(family: str) -> str:
    """What a file of anyone else's may cost, said before it is set up."""
    return ("Not one of the files Mantissa lists, and not measured by Mantissa: the engine runs it because its header "
            "says it can, but it may be slower or answer worse than the listed quants" +
            (", and the MTP drafter, trained on Gemma's own weights, may guess fewer of a fine-tune's tokens."
             if family == "gemma4" else "."))


def any_tables(family: str) -> tuple:
    """(FOUND, forms, PARTS) of a family: where its files of anyone else's are kept like the others it finds."""
    return (GEMMA4_FOUND, _gemma4_forms, GEMMA4_PARTS) if family == "gemma4" else (INKLING_FOUND, _inkling_forms, {})


def any_problems(family: str, c: dict) -> list:
    """What stops the family's engine on a file of anyone else's (hf_quant's check: its own problems, then the model's)."""
    f = ANY[family]
    out = list(c.get("problems") or [])
    if c.get("architecture") not in f["archs"]:
        out.append(f"it is not {f['shown']} (its architecture: {c.get('architecture')}); {f['engine']} runs "
                   + ", ".join(f["archs"]))
    return out


def any_repo(family: str, repo: str, quant: str) -> str:
    """A file of `family` in anyone else's Hugging Face repository, `quant` as typed: looked up, its header checked (it
    fails saying what the engine would not run), the note said, kept like the files found in unsloth's.  Its key
    (ORG/NAME:QUANT); unsloth's own repository: the quant, as gemma4_another / inkling_another find it."""
    import hf_quant
    f = ANY[family]
    repo = hf_repo_of(repo)
    if repo.lower() == f["repo"].lower():
        return gemma4_another(quant) if family == "gemma4" else inkling_another(quant)
    say(f"  Looking at {repo}'s {quant} on Hugging Face (its header only) ...")
    try:
        have = repo_quants(repo)
        gated = hf_quant.gated(repo)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{repo} could not be read on Hugging Face ({e})", "check its name and the connection")
    if gated and not hf_quant.token():
        fail(f"{repo} is gated: its files are read with your Hugging Face account once you accept its terms",
             f"accept them at https://huggingface.co/{repo}, then set HF_TOKEN (or run `hf auth login`) and run "
             f"{ME} --setup again")
    hit = quant_named(have, quant)
    if hit is None:
        fail(f"{repo} has no file {quant}", "it has: " + (", ".join(have) or "no GGUF file Mantissa recognises"))
    try:
        m = hf_quant.manifest(repo, hit)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{repo}'s {hit} could not be looked at ({e})", "try again, or choose another file")
    c = m.get("check") or {}
    problems = any_problems(family, c)
    if f["one_file"] and (len(m["files"]) != 1 or m.get("folder")):
        problems.append(f"it is split in {len(m['files'])} files, and {f['engine']} reads one")
    if problems:
        fail(f"{repo}'s {hit} would not run here: " + "; ".join(problems), "choose another file")
    key = f"{repo}:{hit}"
    names, size = sorted(m["files"]), sum(v[0] for v in m["files"].values())
    org = repo.split("/", 1)[0]
    about = (f"{org}'s {Q.repo_model(repo)} {hit}: experts in " + ", ".join(sorted(c.get("types") or {})) +
             " - not made by unsloth, not measured by Mantissa")
    found, forms, parts = any_tables(family)
    found[key] = (names[0], round(size / 1e9, 2), about)
    if len(names) > 1:
        parts[key] = names
    forms[key] = {"about": f"{f['shown']} as {org} publishes it ({repo}, {hit}): not made by unsloth, not measured by "
                           "Mantissa", "repo": repo, "revision": m["revision"], "folder": m.get("folder", ""),
                  "files": {n: v[0] for n, v in m["files"].items()}, "sha256": {n: v[1] for n, v in m["files"].items()},
                  "download_gb": size / 1e9, **({"gated": True} if gated else {})}
    ANY_SOURCES[key] = {"family": family, "repo": repo, "local": None, "dir": f"{org}--{repo.split('/', 1)[1]}"}
    ok(f"{repo} {hit}: {size / 1e9:.1f} GB, its header checked - not tried by Mantissa yet")
    warn(any_note(family))
    return key


def any_local(family: str, gguf: str) -> str:
    """A GGUF of `family` on this PC (its only file, or its first shard): its header checked (it fails saying what the
    engine would not run), the note said, used where it is.  Its key (the file's path)."""
    import hf_quant
    import gguf_inspect as GI
    f = ANY[family]
    p = Path(gguf).expanduser()
    if not p.is_file():
        fail(f"{p}: no such file", "give the GGUF file itself (its first shard, when it is split)")
    first = Path(GI.shard_names(str(GI.named_path(p)))[0])
    say(f"  Looking at {first.name} (its header only) ...")
    try:
        c = hf_quant.check_local(first)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{first.name} could not be read as a GGUF ({e})", f"give a GGUF file of {f['shown']}")
    shards = [Path(n) for n in GI.shard_names(str(first))]
    problems = any_problems(family, c)
    if f["one_file"] and len(shards) > 1:
        problems.append(f"it is split in {len(shards)} files, and {f['engine']} reads one")
    if problems:
        fail(f"{first.name} would not run here: " + "; ".join(problems), "choose another file")
    key = str(first)
    size = sum(s.stat().st_size for s in shards)
    found, _forms, parts = any_tables(family)
    found[key] = (first.name, round(size / 1e9, 2), "a GGUF on this PC: experts in " +
                  ", ".join(sorted(c.get("types") or {})) + " - not measured by Mantissa")
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", first.name, flags=re.IGNORECASE)
    ANY_SOURCES[key] = {"family": family, "repo": None, "local": first, "dir": f"local--{stem}"}
    ok(f"{first.name}: {size / 1e9:.1f} GB, its header checked - not tried by Mantissa")
    warn(any_note(family))
    return key


def any_pick(family: str, q: str) -> str:
    """The file a key or a quant names (--gemma4-quant / --inkling-quant, the config's before): a GGUF on this PC, one
    of anyone else's repository (ORG/NAME:QUANT), else one of unsloth's.  Its key."""
    src = Q.source_of(q)
    if src[0] == "local":
        return any_local(family, src[1])
    if src[0] == "repo":
        return any_repo(family, src[1], src[2])
    if family == "gemma4":
        return quant_named(GEMMA4_QUANTS, q) or gemma4_another(q)
    return quant_named(INKLING_QUANTS, q) or inkling_another(q)


def any_ask(family: str) -> str:
    """("A file of anyone else's ..." in the terminal's menu) a repository or a GGUF on this PC, typed: its key."""
    f = ANY[family]
    where = typed_answer(f"A Hugging Face repository (ORG/NAME, e.g. {f['e.g.']}) or a GGUF file on this PC",
                         f"{f['flag']}-repo ORG/NAME or {f['flag']}-gguf <file>")
    if Path(where).expanduser().suffix.lower() == ".gguf" or Path(where).expanduser().is_file():
        return any_local(family, where)
    repo = hf_repo_of(where)
    return any_repo(family, repo, ask_another(repo, f["shown"], []))


def any_option(family: str) -> list:
    """The terminal's menu entry for anyone else's file (a name typed), or none in the setup window."""
    if in_window() or sys.stdin is None or not sys.stdin.isatty():
        return []
    return [("A file of anyone else's ...", None, f"A fine-tune or a quant of {ANY[family]['shown']} from another "
             "Hugging Face repository, or a GGUF on this PC: its header checked first; not measured by Mantissa, it "
             "may run slower or answer worse.")]


def any_dir(d: Path, key: str) -> Path:
    """The folder of a file of anyone else's in the model's (its files, its tokenizer), else the model's own."""
    src = ANY_SOURCES.get(key)
    return d / src["dir"] if src else d


def file_label(family: str, key: str) -> str:
    """The file as the setup's lines name it: "unsloth's UD-Q4_K_XL", "synthetic0x Heretic IQ4_XS", "local x.gguf"."""
    return Q.source_label(key) or f"unsloth's {key}"


def any_option_args(a, ap) -> None:
    """--gemma4-repo / --gemma4-gguf, --inkling-repo / --inkling-gguf: checked, and kept as the quant's key the setup
    reads (--gemma4-quant / --inkling-quant: ORG/NAME:QUANT, or the file's path; a repository without a quant: asked)."""
    for family, name in (("gemma4", "gemma4"), ("ik2", "inkling")):
        repo, gguf, quant = (getattr(a, f"{name}_repo", None), getattr(a, f"{name}_gguf", None),
                             getattr(a, f"{name}_quant", None))
        if not (repo or gguf):
            continue
        flag = ANY[family]["flag"]
        if repo and gguf:
            ap.error(f"{flag}-repo downloads from Hugging Face, {flag}-gguf takes a file on this PC: give one of them")
        if gguf and quant:
            ap.error(f"{flag}-gguf is the file itself: {flag}-quant names a quant of a repository")
        if getattr(a, "family", None) not in (None, family) or getattr(a, "qwen_quant", None) or \
                getattr(a, "qwen_repo", None) or getattr(a, "qwen_gguf", None):
            ap.error(f"{flag}-repo and {flag}-gguf are {ANY[family]['shown']}'s files")
        if repo and not quant and not (sys.stdin is not None and sys.stdin.isatty()):
            ap.error(f"{flag}-repo needs {flag}-quant (the quant of that repository) when nothing can be asked")
        if repo:
            r = repo.strip()
            setattr(a, f"{name}_quant", f"{hf_repo_of(r)}:{quant}" if quant else None)
            setattr(a, f"{name}_ask_repo", r)
        else:
            setattr(a, f"{name}_quant", str(Path(gguf).expanduser().resolve()))
        a.family, a.setup = family, True


# ------------------------------------------------------------------------- Add a model: any of them, by its address
# --add-model ORG/NAME:QUANT | ORG/NAME | FILE.gguf (the Models page's "Add a model" and the setup window run the setup
# with it): the file's header looked at first (tools/model_add.py: hf_quant's ranged read, gguf_inspect's engine), then
#   * Qwen4-35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini: their own setup, as --qwen-repo / --gemma4-repo / --inkling-repo
#     (or -gguf, or unsloth's own quant) would run it;
#   * another mixture-of-experts model the MoE engine composes (mantissa-gemma4: qwen3moe and deepseek2 checked against
#     llama.cpp, any other of its blocks with --arch-untested): set_up_moe below - downloaded pinned to the repository's
#     commit and checked by sha256 (or used where it is), its tokenizer and chat template written from it, a config of its
#     own, mantissa-<model>-<quant>.json; text only, with the model's own MTP drafter where there is one (moe_mtp_step), not measured by Mantissa;
#   * every other model llama.cpp runs (dense ones among them): the same set_up_moe, on llama.cpp's own release
#     (tools/llamacpp.py: downloaded once into build-llama/), which reads the tokenizer and the template itself;
#   * anything else: the setup stops, saying what is missing.
MOE_CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144]
MOE_DEFAULT_CONTEXT = 32768
DENSE_DEFAULT_CONTEXT = 16384   # (a dense model's layers and its context share the VRAM)
MOE_SOURCE: dict = {}          # the model --add-model looked at: tools/model_add.py's verdict
# the sampling a GGUF may carry (llama.cpp's general.sampling.*), as the config's sampling names it
GGUF_SAMPLING = {"general.sampling.temp": "temperature", "general.sampling.top_p": "top_p",
                 "general.sampling.top_k": "top_k", "general.sampling.min_p": "min_p"}


def add_model_look(source: str) -> dict:
    """--add-model's model looked at (its header only): tools/model_add.py's verdict.  A repository without a quant, or a
    folder: its files listed and asked in a terminal, else the setup stops naming them.  What will not run stops the
    setup, saying what is missing."""
    import model_add as MA
    say(f"  Looking at {source} (its header only) ...")
    try:
        v = MA.look(source)
    except ValueError as e:
        fail(str(e).rstrip("."), "check the name, or give ORG/NAME:QUANT or the path of a .gguf file or a folder")
    except OSError as e:
        fail(f"Hugging Face could not be read ({e})", "check the connection, and try again")
    if v["kind"] == "repo":
        if v.get("need_token"):
            fail(f"{v['repo']} is gated: its files are read with your Hugging Face account once you accept its terms",
                 f"accept them at https://huggingface.co/{v['repo']}, then set HF_TOKEN (or run `hf auth login`)")
        names = [q["quant"] for q in v["quants"]]
        if in_window() or sys.stdin is None or not sys.stdin.isatty():
            fail(f"{v['repo']}: which file? It has " + ", ".join(names), f"give it as {v['repo']}:QUANT")
        pick = choose("Which file?", [f"{v['repo']}'s GGUF files: a smaller one leaves more VRAM for the experts."],
                      [(f"{q['quant']}  {q['size_gb']:.1f} GB", None, None) for q in v["quants"]], 0, False)
        return add_model_look(f"{v['repo']}:{names[pick]}")
    if v["kind"] == "folder":
        for r in v["files"]:
            if r["ok"] is False:
                say(f"  {r['name']}: {'; '.join(r['problems'])}")
        runs = [r for r in v["files"] if r["ok"] is not False]
        if not runs:
            fail(f"nothing in {v['path']} would run here", "choose another folder")
        if len(runs) > 1 and (in_window() or sys.stdin is None or not sys.stdin.isatty()):
            fail(f"{v['path']}: which model? It has " + ", ".join(r["name"] for r in runs), "give the path of its .gguf file")
        pick = 0 if len(runs) == 1 else choose("Which model?", [f"The models in {v['path']}."],
                                               [(f"{r['name']}  {r['size_gb']:.1f} GB", None, None) for r in runs], 0, False)
        return add_model_look(runs[pick]["path"])
    if not v["ok"]:
        fail(f"{v['file_name']} would not run here: " + "; ".join(v["problems"]), "choose another model or file")
    return add_model_said(v)


def add_model_said(v: dict) -> dict:
    """The model added, as the setup's output says it: what it is, its warnings."""
    ok(f"{v['file_name']}" + (f" {v['quant']}" if v.get("quant") else "") + f": {v['architecture']}, "
       + (f"{v['size_gb']:.1f} GB, " if v.get("size_gb") else "") + f"its header checked - {'' if v['family'] == 'llama' else 'the '}{v['engine']} runs it")
    for w in v["warnings"]:
        warn(w)
    for n in v.get("notes") or []:
        say(f"  {n}")
    return v


def add_model_route(a, v: dict) -> None:
    """The family's own options from --add-model's verdict, as if they were given: --qwen-repo / --qwen-gguf, the Gemma 4
    and Inkling quant keys (anyone's: ORG/NAME:QUANT or the path; unsloth's own: the quant), or the MoE setup."""
    fam = v["family"]
    a.setup = True
    if fam == "mistral5":                              # (one of its listed files: downloaded, or on this PC)
        a.mistral5_quant, a.mistral5_file = v["listed"], v.get("path")
        a.family = fam
    elif fam == "qwen" and v.get("listed"):            # (one of the setup's own list, by its repository's address)
        a.qwen_quant = v["listed"]
        a.family = "qwen"
    elif fam == "qwen":
        a.qwen_shown = v["name"]                       # (Qwen4-35B-A3B, or another qwen4exp model by its own name)
        if v.get("path"):
            a.qwen_gguf = v["path"]
        else:
            a.qwen_repo, a.qwen_quant = v["repo"], v["quant"]
        a.family = "qwen"
    elif fam in ("gemma4", "ik2"):
        unsloth = GEMMA4_REPO if fam == "gemma4" else INKLING_REPO
        key = v["path"] or (v["quant"] if v["repo"].lower() == unsloth.lower() else f"{v['repo']}:{v['quant']}")
        setattr(a, "gemma4_quant" if fam == "gemma4" else "inkling_quant", key)
        a.family = fam
    else:
        MOE_SOURCE.clear()
        MOE_SOURCE.update(v)
        a.family = fam


def add_model_args(a, ap) -> None:
    """--add-model: nothing else may name the model; the model looked at and routed (add_model_route)."""
    if not getattr(a, "add_model", None):
        return
    clash = [f"--{k.replace('_', '-')}" for k in ("qwen_repo", "qwen_gguf", "qwen_quant", "gemma4_repo", "gemma4_gguf",
                                                  "gemma4_quant", "inkling_repo", "inkling_gguf", "inkling_quant",
                                                  "model", "model_dir") if getattr(a, k, None)]
    if clash:
        ap.error("--add-model names the model itself: leave out " + ", ".join(clash))
    add_model_route(a, add_model_look(a.add_model))


def moe_slug(v: dict) -> str:
    """The model's id, its config's name and its folder's: the repository's model and quant, or the file's stem."""
    return Q.slug(f"{v['file_name']}-{v['quant']}" if v.get("quant") else v["file_name"])


def moe_form(v: dict) -> dict:
    """A repository's file as offer_download's form: the commit pinned, each file's bytes and sha256 from the Hugging Face
    API (tools/hf_quant.py), checked after the download."""
    import hf_quant
    try:
        m = hf_quant.manifest(v["repo"], v["quant"], look=False)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{v['repo']}'s {v['quant']} could not be read on Hugging Face ({e})", "try again")
    org = v["repo"].split("/", 1)[0]
    return {"about": f"{v['file_name']} as {org} publishes it ({v['repo']}, {v['quant']}): not measured by Mantissa",
            "repo": v["repo"], "revision": m["revision"], "folder": m.get("folder", ""),
            "files": {n: x[0] for n, x in m["files"].items()}, "sha256": {n: x[1] for n, x in m["files"].items()},
            "download_gb": sum(x[0] for x in m["files"].values()) / 1e9, **({"gated": True} if v.get("gated") else {})}


def moe_sampling(gguf: Path, family: str = "moe") -> dict:
    """The sampling the model's file names (general.sampling.*), else its family's default."""
    try:
        from gguf_reader import GGUFFile
        md = GGUFFile(gguf).metadata
    except Exception:  # noqa: BLE001 - a header it can't read: the default
        md = {}
    own = {}
    for k, name in GGUF_SAMPLING.items():
        x = md.get(k)
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            own[name] = int(x) if name == "top_k" else round(float(x), 4)
    return own or dict(Q.MODEL_DEFAULTS[family][0])


def llama_step(a) -> None:
    """llama.cpp's step 4: its release, downloaded once and checked (tools/llamacpp.py)."""
    import llamacpp
    if not prebuilt():
        tools_step(a)
    step(4, "llama.cpp")

    def at(done, total, i, n):
        S.progress(f"llama.cpp, file {i + 1} of {n}: {done / 1e6:.0f} of {total / 1e6:.0f} MB", (i + done / total) / n if total else None)
    try:
        have = llamacpp.installed()
        b = have or llamacpp.install(progress=at)
    except llamacpp.Problem as e:
        fail(str(e), "check the connection, and try again")
    if not have:
        S.progress()
    ok(f"engine: llama.cpp {llamacpp.shown(b)}")


def llama_vision_step(a, v: dict, d: Path, gguf: Path) -> dict | None:
    """Step 7 for a model on llama.cpp (--no-vision: text only): its image encoder, the mmproj file its repository has
    (downloaded into <model folder>/vision) or beside the GGUF on this PC, as the config's "vision" entry; None: none."""
    if getattr(a, "no_vision", False):
        return None
    import hf_quant
    if v.get("path"):
        f = hf_quant.projector_beside(gguf)            # (another model's, in the same folder, is left alone)
        if f is None or MI.whole_gguf(f) is not None:
            return None
        step(7, "images (the vision encoder)")
        ok(f"pictures: ON - {f.name}, used where it is")
        return {"mmproj": str(f)}
    try:
        sha = hf_quant.commit(v["repo"])
        tree = hf_quant.tree(v["repo"], sha)
        mm = hf_quant.projector(tree, next((x["path"] for x in tree if x["path"].rsplit("/", 1)[-1] == gguf.name), ""))
    except (OSError, ValueError, SystemExit) as e:
        have = sorted((d / "vision").glob("*.gguf")) if (d / "vision").is_dir() else []
        if have and MI.whole_gguf(have[0]) is None:
            return {"mmproj": str(have[0])}
        warn(f"the vision encoder could not be looked for ({e}): the model reads text only ({ME} --setup asks again)")
        return None
    if mm is None or not mm.get("sha256"):
        return None
    step(7, "images (the vision encoder)")
    folder, _, name = mm["path"].rpartition("/")
    f = d / "vision" / name
    form = {"about": f"{v['file_name']}'s vision encoder (it lets the model read pictures)", "repo": v["repo"], "revision": sha,
            "folder": folder, "files": {name: mm["size"]}, "sha256": {name: mm["sha256"]}, "download_gb": mm["size"] / 1e9,
            "format": "mmproj", **({"gated": True} if v.get("gated") else {})}
    if file_incomplete(form, f) and not offer_download(a, f"the vision encoder ({mm['size'] / 1e9:.1f} GB)", d / "vision", [f], form, addon=True):
        warn(f"the vision encoder was not downloaded: the model reads text only ({ME} --setup asks again)")
        return None
    ok(f"pictures: ON - {name}")
    return {"mmproj": str(f)}


def moe_mtp_step(a, d: Path, gguf: Path, old: dict) -> list:
    """(Step 5, after the model) The drafter of a model the MoE engine runs, as its --mtp-nextn arguments: its GGUF's own MTP
    layer (none: the engine takes it), or the GGUF of the layer alone that the config has, or that is beside the model, or
    the checked download (tools/moe_mtp.py): with a model added now, or after a --drafting on - one set up without it finds
    it on the Models page.  Switched off there: kept off."""
    import moe_mtp
    old_args = [str(x) for x in old.get("args") or []]
    had = old_args[old_args.index("--mtp-nextn") + 1] if "--mtp-nextn" in old_args[:-1] else None
    want = getattr(a, "drafting", None)
    off = want == "off" or (want != "on" and had == "0")
    m = moe_mtp.look(gguf)
    if m is None or m["mtp"] is not None:
        return ["--mtp-nextn", "0"] if off else []
    f = next((Path(x) for x in (had, old.get("mtp_nextn_off")) if x not in (None, "0", "1") and Path(x).is_file()), None)
    f = f or moe_mtp.beside(m, gguf.parent, d)
    if f is None and not off and (want == "on" or not old) and (form := moe_mtp.published(m)):
        f = d / next(iter(form["files"]))
        if file_incomplete(form, f):
            if moe_mtp.gone(form):
                warn(f"{form['repo']} is not on Hugging Face any more: the model answers without its MTP drafter")
                return []
            if not offer_download(a, f"the MTP drafter ({form['download_gb']:.0f} GB)", d, [f], form, addon=True):
                warn("the MTP drafter was not downloaded: the model answers without it (the Models page downloads it)")
                return []
    if f is None:
        return []
    if off:
        old["mtp_nextn_off"] = str(f)                  # (kept, so Drafting can be switched on again)
        return ["--mtp-nextn", "0"]
    ok(f"drafter: {f.name}, on (the Models page turns it off)")
    return ["--mtp-nextn", str(f)]


def llama_drafter_step(a, v: dict, d: Path, gguf: Path) -> str | None:
    """Step 6 for a model on llama.cpp (--drafting off: none): the drafter that makes its answers faster
    (tools/llama_drafter.py) - beside the GGUF on this PC, else downloaded into <model folder>/drafter - as the config's
    "drafter"; None: it has none, or its own file drafts."""
    if getattr(a, "drafting", None) == "off" or EC.drafts_with({"args": ["--model", str(gguf)]}):
        return None
    import llama_drafter as LD
    from gguf_reader import GGUFFile
    try:
        md = GGUFFile(gguf).metadata
    except Exception:  # noqa: BLE001 - a header it can't read
        return None
    f = LD.in_folder(gguf.parent, md, LD.whole(gguf)) if v.get("path") else None
    f = f or LD.in_folder(d / "drafter", md, LD.whole(gguf))   # (one downloaded before)
    if f is not None and MI.whole_gguf(f) is None:
        step(6, "the drafter")
        ok(f"drafting: ON - {f.name}, used where it is")
        return str(f)
    try:
        at = None
        if v.get("repo"):
            sha = LD.hf_quant.commit(v["repo"])
            at = LD.in_repo(v["repo"], sha, LD.hf_quant.tree(v["repo"], sha), md, LD.whole(gguf))
        at = at or LD.known(md, gguf.name)
    except (OSError, ValueError, SystemExit) as e:
        warn(f"a drafter could not be looked for ({e}): the model answers without one ({ME} --setup asks again)")
        return None
    if at is None:
        return None
    step(6, "the drafter")
    folder, _, name = at["path"].rpartition("/")
    f = d / "drafter" / name
    form = {"about": f"{v['file_name']}'s drafter (it makes its answers faster)", "repo": at["repo"], "revision": at["revision"],
            "folder": folder, "files": {name: at["size"]}, "sha256": {name: at["sha256"]}, "download_gb": at["size"] / 1e9,
            "format": "drafter", **({"gated": True} if v.get("gated") and at["repo"] == v["repo"] else {})}
    if file_incomplete(form, f) and not offer_download(a, f"the drafter ({at['size'] / 1e9:.1f} GB)", d / "drafter", [f], form, addon=True):
        warn(f"the drafter was not downloaded: the model answers without one ({ME} --setup asks again)")
        return None
    ok(f"drafting: ON - {name}")
    return str(f)


def set_up_moe(a, prev: dict, pc: dict | None, before: dict | None = None) -> Path | None:
    """Another mixture-of-experts model (--add-model, MOE_SOURCE): the PC (an NVIDIA GPU from the RTX 20 series, as Gemma
    4's engine), the context (up to what it was trained for) and the folder, the engine (build/mantissa-gemma4), the
    files (downloaded and checked, or the GGUF on this PC used where it is), the tokenizer and chat template written from
    them, the config."""
    v = MOE_SOURCE
    if not v:
        fail("no model to add", f"run {ME} --setup --add-model ORG/NAME:QUANT")
    on_llama = v["family"] == "llama"                  # (llama.cpp, the second engine: no engine to compile, no
                                                       #  tokenizer to write, every GPU chosen)
    name = v["file_name"]
    S.model_named(name)
    if in_window():
        S.UI.plan(INKLING_STEPS if not on_llama else LLAMA_STEPS if getattr(a, "no_vision", False) else
                  {**LLAMA_STEPS, 7: "Download"})
    chose = pc is not None
    pc = pc or check_pc(a)                             # 1
    g = gemma4_gpu(pc)
    if g is None and on_llama:
        fail(f"{name} runs on llama.cpp, which needs an NVIDIA GPU from the RTX 20 series on (compute capability 7.5)",
             "set up Qwen4-35B-A3B instead")
    if g is None:
        fail(f"{name} runs on Mantissa's MoE engine, which needs an NVIDIA GPU from the RTX 20 series on (compute "
             "capability 7.5)", "set up Qwen4-35B-A3B instead")
    if not chose:
        step(2, "your choices")                        # 2
    slug = moe_slug(v)
    cfg_path = ROOT / f"mantissa-{slug}.json"
    old = read_json(cfg_path)                          # (this model set up before: its answers the defaults)
    inst = old.get("installer") or {}
    old_args = [str(x) for x in old.get("args") or []]
    prev_ctx = int(old_args[old_args.index("--max-context") + 1]) if "--max-context" in old_args[:-1] else None
    trained = int(v.get("context_trained") or 0)
    contexts = [c for c in MOE_CONTEXTS if not trained or c <= trained] or [min(MOE_CONTEXTS)]
    ctx = choose_context(a, prev_ctx, contexts, min(DENSE_DEFAULT_CONTEXT if on_llama and not v.get("experts_gib") else
                                                      MOE_DEFAULT_CONTEXT, contexts[-1]))
    ok(f"context: {context_label(ctx) if ctx % 1024 == 0 else ctx} tokens")
    other = (before or {}).get("installer") or {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst.get("models_dir") or other.get("models_dir") or N.own_models_dirs(ROOT)[0]))
    local = Path(v["path"]) if v.get("path") else None
    folder = (f"local--{slug}" if local else f"{v['repo'].split('/', 1)[0]}--{v['repo'].split('/', 1)[1]}")
    if in_window() and not a.models_dir and local is None:
        models = ask_models_dir(models, float(v.get("size_gb") or 0) + 1, folder)
    d = models / folder
    ok(f"model folder: {d}")
    if v.get("size_gb") and v.get("experts_gib") and g:
        short_of("moe", float(v["size_gb"]), [g], d)
    if on_llama:
        llama_step(a)                                  # (3), 4
    else:
        engine_step(a, pc, "mantissa-gemma4", g)       # (3), 4
    step(5, f"the model ({name})")                     # 5
    if local is not None:
        import gguf_inspect as GI
        shards = [Path(n) for n in GI.shard_names(str(local))]
        bad = next((s for s in shards if MI.whole_gguf(s) is not None), None)
        if bad is not None:
            fail(f"{bad}: {MI.whole_gguf(bad)}", "give the whole file, every shard beside the first")
        gguf = shards[0]
        ok(f"{name}: used where it is: {gguf}")
    else:
        form = moe_form(v)
        files = sorted(form["files"])
        shards = [d / n for n in files]
        if any(file_incomplete(form, s) for s in shards):
            more = 0 if old or getattr(a, "drafting", None) == "off" else float(v.get("drafter_gb") or 0)
            if not offer_download(a, f"{name} {v['quant']} ({form['download_gb']:.0f} GB)", d, shards, form, extra_gb=more):
                return None
        gguf = shards[0]
        ok(f"{name}: {sum(s.stat().st_size for s in shards) / 1e9:.1f} GB" + ("" if in_window() else f" in {d}"))
    draft = [] if on_llama else moe_mtp_step(a, d, gguf, old)
    tok = d / "tokenizer"
    if not on_llama:
        step(6, "the tokenizer")                       # 6
    if not on_llama and (not (tok / "vocab.json").exists() or (local is not None and pack_stale(d, shards))):
        say("  Writing the tokenizer and the chat template from the model file ...")
        import strata_tokenizer
        try:
            strata_tokenizer.extract(str(gguf), str(d))
        except (ValueError, KeyError) as e:
            fail(f"{name}'s tokenizer could not be read ({e})", "choose another model or file")
        if local is not None:
            stamp_pack(d, shards)
    if not on_llama:
        ok("tokenizer: written from the model file")
    drafter = llama_drafter_step(a, v, d, gguf) if on_llama else None   # 6
    vision = llama_vision_step(a, v, d, gguf) if on_llama else None   # 7
    step(8, "the configuration" if in_window() else "the configuration and the start script")   # 8
    port = a.port or old.get("port") or 8080
    args = ["--model", str(gguf), "--max-context", str(ctx)] + (["--arch-untested"] if v.get("untested") else [])
    if on_llama:                                       # (the Models page's engine settings, and those written by hand, kept)
        args += EC.without(old_args, "--model", "--max-context") if Q.family_of(old) == "llama" else []
        if getattr(a, "drafting", None) in ("on", "off"):
            args = EC.without(args, EC.SPEC) + ([EC.SPEC, EC.SPEC_OFF] if a.drafting == "off" else [])
    for f in () if on_llama else GEMMA4_KEPT_FLAGS:
        if f in old_args[:-1]:
            args += [f, old_args[old_args.index(f) + 1]]
    args += draft
    sampling = moe_sampling(gguf, v["family"])
    notes = {k: inst[k] for k in ("tuned", "no_auto_tune")                       # (what its tuning found)
             if k in inst and inst.get("family") == v["family"]}
    inst = {"family": v["family"], "quant": v["source"], "external": True, "shown": name,
            "architecture": v["architecture"], "untested": bool(v.get("untested")), "model_sampling": sampling,
            **notes}
    cfg = {"exe": str(GEMMA4_EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(tok), "model_name": Q.slug(name),
           "gpu": [g["index"]], "sampling": sampling, "reasoning_effort": Q.MODEL_DEFAULTS["moe"][1],
           "lib_dirs": [str(BUILD)], "port": port}
    if on_llama:
        import llamacpp
        fit = [x["index"] for x in pc["gpus"] if int(x.get("arch") or 0) >= llamacpp.MIN_CC and not x.get("unified_memory")]
        cfg = {"exe": str(llamacpp.exe()), "args": args, "cwd": str(ROOT), "model_name": Q.slug(name), "gpu": fit,
               "sampling": sampling, "port": port}
        if vision:                                      # (Images switched off on the Models page stays off)
            cfg["vision_off" if old.get("vision_off") and not old.get("vision") else "vision"] = vision
        if drafter or old.get("drafter"):               # (Drafting switched off keeps it for when it's on again)
            cfg["drafter"] = drafter or old["drafter"]
    if draft == ["--mtp-nextn", "0"] and old.get("mtp_nextn_off"):
        cfg["mtp_nextn_off"] = old["mtp_nextn_off"]
    for k in ("host", "api_key", "cors_origins", "mcp_servers"):
        if (old.get(k) if old.get(k) is not None else (before or {}).get(k)) is not None:
            cfg[k] = old.get(k) if old.get(k) is not None else before[k]
    env = {**(old.get("env") or {}), **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {**inst, "models_dir": str(models), "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M")}
    EC.carry(old, cfg)                                 # (llama.cpp's settings, where it was picked for this model)
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok("Ready" if in_window() else f"config: {cfg_path}")
    script = write_run_script(cfg_path, port)
    if not in_window():
        ok(f"start script: {script}")
    return cfg_path


# ------------------------------------------------------------------------------------------------ Qwen4-35B-A3B
def qwen_entry(quant: str = QWEN4) -> dict:
    """Qwen4-35B-A3B's download (unsloth's GGUF: tools/qwen/download_qwen4_35b.json) as offer_download's form."""
    _, path, _ = QWEN_UNSLOTH[quant]
    man = read_json(path)
    if not man.get("files") or not man.get("revision") or not man.get("ngram"):
        fail(f"{path} is missing or damaged", f"restore it (git checkout tools/qwen/{path.name})")
    src, again = man.get("sources") or {}, man.get("also_sha256") or {}   # (again: a file published twice, both taken)
    return {"about": f"{man.get('model', 'Qwen4-35B-A3B')} in {man.get('publisher', 'unsloth')}'s "
                     f"{man.get('quant', 'UD-Q4_K_S')} GGUF "
                     f"({man.get('about', '')}); {man.get('license', 'Apache License 2.0')}",
            "format": "qwen-gguf", "repo": man["repo"], "revision": man["revision"],
            "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()},
            "sha256": {k: [v[1], *again[k]] if again.get(k) else v[1] for k, v in man["files"].items()},
            "sources": {k: (v["repo"], v["revision"]) for k, v in src.items()},
            "source_folders": {k: v.get("folder", "") for k, v in src.items()},
            "hub_names": dict(man.get("hub_names") or {}),
            "ngram": man["ngram"], "mtp": man.get("mtp"),
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9,
            "ngram_gb": man["files"][man["ngram"]][0] / 1e9,
            "memory_gb": float(man.get("memory_gb") or 47),
            "experts_gib": float(man.get("experts_gib") or 0) or None,
            "contexts": man.get("contexts"), "vision": man.get("vision"),
            "external": bool(man.get("external")), "local": man.get("local"), "gated": bool(man.get("gated")),
            "publisher": man.get("publisher", "unsloth"), "license": man.get("license"),
            "model": man.get("model") or Q.QWEN4_NAME, "shape": man.get("shape"),
            "context_trained": man.get("context_trained")}


def qwen_kv_gb(ctx: int, quant: str = QWEN4, kv: str = QWEN_KV) -> float:
    """GB of VRAM the context's KV cache takes, INT8 or 4-bit (the GatedDeltaNet layers' state is fixed: ~0.1 GB)."""
    return ctx * (QWEN4_KV_Q4_BYTES if kv in QWEN4_KV_4BIT else QWEN4_KV_BYTES) / 2**30


qwen4_kv_resident = Q.qwen4_kv_resident          # (its rule: tools/mantissa_quants.py)



def qwen4_kv(ctx: int, vram: float, fp4: bool = False) -> tuple[str, int | None]:
    """Qwen4-35B-A3B's KV cache (--kv, --kv-resident): INT8 all in VRAM when it fits QWEN4_KV_VRAM; past that 4-bit
    all in VRAM while that fits QWEN4_KV_Q4_VRAM (8 GB: up to 128K - no pinned RAM copy, so the 18 GiB of experts keep
    their RAM); past that too INT8 with qwen4_kv_resident's cells in VRAM and the rest streamed from pinned RAM.
    The 4 bits are NVFP4 on cards with FP4 instructions (fp4: qwen4_fp4), q4_0 on the others."""
    resident = qwen4_kv_resident(ctx, vram)
    if resident is None:
        return QWEN_KV, None
    if ctx * QWEN4_KV_Q4_BYTES <= QWEN4_KV_Q4_VRAM * vram * 2**30:
        return ("nvfp4" if fp4 else "q4_0"), None
    return QWEN_KV, resident


def qwen4_fp4(gpus: list) -> bool:
    """The 4-bit KV cache in NVFP4 (--kv nvfp4, the format Qwen4 was trained for) when every card is a Blackwell
    (compute capability 10.x or 12.x: the RTX 50 series): their FP4 instructions convert it. Measured on the 8 GB laptop
    (RTX 5070 Laptop, IQ3_XXS, 2026-12-08) against q4_0: needle-in-a-haystack 9/9 both at 32-128K, Italian errors
    10.1 vs 9.4 per 1,000 words (within the noise), prompts 0-2% faster, decode the same."""
    return bool(gpus) and all(100 <= int(g.get("arch") or 0) < 130 for g in gpus)


def qwen_dir(a, models: Path, prev: dict, quant: str = QWEN4) -> Path:
    """The model's folder: --model-dir, else the folder of the setup before (its pack is inside it), else
    <models folder>/Qwen4-35B-A3B-UD-Q4_K_S."""
    if a.model_dir:
        return Path(a.model_dir).expanduser().resolve()
    local = qwen_entry(quant).get("local")
    if local:                                          # (a GGUF on this PC: used where it is, the pack beside it)
        return Path(local)
    args = prev.get("args") or []
    if "--native" in args[:-1] and ((prev.get("installer") or {}).get("qwen_quant") or QWEN4) == quant:
        d = Path(args[args.index("--native") + 1]).parent
        if d.is_dir():
            return d
    return models / QWEN_UNSLOTH[quant][0]


def link_published(dst: Path, size: int, sha: str, places: list) -> Path | None:
    """dst missing, the same published file (its size, then its sha256 - never assumed) whole in one of `places`:
    hard-linked from it (one copy on the disk, no second download), with its sha256 record.  The source linked, or None
    (none there, or on another drive: the download fetches it)."""
    if dst.exists():
        return None
    for src in dict.fromkeys(Path(p) for p in places):
        try:
            if src.resolve() == dst.resolve() or not src.is_file() or src.stat().st_size != size:
                continue
            if not sha256_checked(src, sha):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
        except OSError:
            continue
        seen = read_json(src.parent / VERIFIED).get(src.name)
        if seen:   # (a hard link: the same size and time - its check still holds)
            book = read_json(dst.parent / VERIFIED)
            book[dst.name] = seen
            try:
                (dst.parent / VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")
            except OSError:
                pass
        ok(f"{dst.name}: linked from {src.parent} (the same file, one copy)")
        return src
    return None


def qwen_places(models: Path, rel: str) -> list:
    """Where another Qwen setup keeps the file `rel` (relative to its model folder): the default folder in the models
    folder and the folders of the Qwen configs here."""
    dirs = [models / v[0] for v in QWEN_UNSLOTH.values()]
    for c in configs():
        cfg = read_json(c)
        if config_family(cfg) == "qwen" and (cfg.get("installer") or {}).get("model_dir"):
            dirs.append(Path(cfg["installer"]["model_dir"]))
    return [x / rel for x in dirs]


def search_form(f: Path, m: dict) -> dict:
    """The file f of the download m as mantissa_import.search looks for it: its names, its published size, where its
    repository's other copies are kept."""
    hub = hf_name(m, f)
    repo, _ = (m.get("sources") or {}).get(hub) or (m.get("repo"), m.get("revision"))
    folder = ((m.get("source_folders") or {}).get(hub, m.get("folder", "")) if hub in (m.get("sources") or {})
              else m.get("folder", ""))
    names = [f.name, hub, (m.get("hub_names") or {}).get(hub, hub)] + (qwen_same_file(m["sha256"][f.name], f.name) if m.get("format") == "qwen-gguf" else [])
    return {"key": str(f), "names": list(dict.fromkeys(names)), "size": m["files"][hub], "repo": repo,
            "folder": folder, "sha": m["sha256"][f.name], "dest": f, "loud": QWEN_SHOWN.lower() in f.name.lower()}


def qwen_gb_here(models: Path, key: str, near=()) -> float:
    """(The choices' card: a few seconds) the GB of the quant's model files this PC seems to have already - in the
    models folder, another Qwen setup's, Hugging Face's or LM Studio's folders, or among `near` (MI.handy) - by their
    published size (the setup checks their sha256 before it uses them; the drives are searched only then)."""
    m, have = qwen_entry(key), 0
    d, sizes = models / QWEN_UNSLOTH[key][0], {size for _, size in near}
    for n in m["files"]:
        w = search_form(d / n, m)
        places = [d / n] + qwen_places(models, n) + [p for x in w["names"] if w["repo"]
                                                     for p in MI.elsewhere(x, w["repo"], w["folder"])]
        if w["size"] in sizes or any(p.is_file() and p.stat().st_size == w["size"] for p in places):
            have += w["size"]
    return have / 1e9


def gb_missing(m: dict, folder: Path, near=()) -> float:
    """(The choices' card) the GB of the download `m` (offer_download's form) that are neither in its folder nor among
    `near` (MI.handy), by their published size."""
    sizes = {size for _, size in near}
    return sum(size for n, size in m["files"].items() if size not in sizes and not (
        (folder / n).is_file() and (folder / n).stat().st_size == size)) / 1e9


def qwen_on_pc(models: Path, key: str, near=()) -> bool:
    """Whether this PC seems to have all of the quant's model files already (qwen_gb_here)."""
    return qwen_gb_here(models, key, near) == sum(qwen_entry(key)["files"].values()) / 1e9


def inkling_on_pc(models: Path, quant: str = INKLING_QUANT, near=()) -> bool:
    """(The choices' card) whether Inkling 2 Mini's GGUF is in the models folder, Hugging Face's or LM Studio's, or
    among `near` (MI.handy)."""
    name = INKLING_QUANTS[quant][0] if quant in INKLING_QUANTS else f"Inkling-2-Mini-{quant}.gguf"
    return any(inkling_whole(p) for p in [models / INKLING_DIR / name] + MI.elsewhere(name, INKLING_REPO) +
               [p for p, _ in near if p.name.lower() == name.lower()])


def models_on_pc(a, models: Path, keys: list, inkling: bool, roots: list | None = None, whole: bool = False,
                 parts: dict | None = None) -> tuple:
    """(Mantissa's window, before the choices) which of Qwen's quants `keys` (and Inkling 2 Mini, when `inkling`) this
    PC has: the models folder and the other apps' first, then the usual places (look_on_pc: on the page, the user can
    stop it), every drive when `whole` (the user asked), or only `roots` (a folder the user showed); a file taken by
    its name and published size here, its sha256 checked once its quant is chosen.  Returns (the ids found - a quant's key, "ik2" -, the folders they are in: where
    the model's step looks again); parts gets {a quant's key: its files found} for one with only some of its files."""
    have, where = set(), []
    left = [k for k in keys if roots is not None or not qwen_on_pc(models, k)]
    have |= set(keys) - set(left)
    ink = inkling and (roots is not None or not inkling_on_pc(models))
    if inkling and not ink:
        have.add("ik2")
    if inkling and roots is not None:                  # (a folder shown: Inkling's GGUF there under any name)
        src = next((x for r in roots for x in [inkling_in(r)] if x), None)
        if src is not None:
            have.add("ik2")
            where.append(src.parent)
            ink = False
    if (getattr(a, "no_search", False) and roots is None and not whole) or not (left or ink):
        return have, where
    wanted, sizes = [], {}
    for key in left:
        m = qwen_entry(key)
        d = models / QWEN_UNSLOTH[key][0]
        for n in m["files"]:
            w = search_form(d / n, m)
            w["key"] = f"{key}|{n}"
            sizes[w["key"]] = w["size"]
            wanted.append(w)
    if ink:
        wanted.append({"key": "ik2|", "names": [INKLING_FILE], "size": None, "repo": INKLING_REPO, "folder": ""})

    def verify(key: str, path: Path) -> str | None:
        if key == "ik2|":
            return None if inkling_whole(path) else "not a whole Inkling 2 Mini GGUF"
        try:
            return None if path.stat().st_size == sizes[key] else "another size"
        except OSError as e:
            return str(e)

    if roots is None:
        say("  Looking for models on this PC ...")
        found, _ = look_on_pc(wanted, verify, whole=whole, mine=[models])
    else:
        found, _ = MI.search(wanted, verify, roots=roots, progress=drive_search(), away=())
        S.progress(None)
    for key in left:
        files = [k for k in sizes if k.startswith(key + "|")]
        if all(k in found for k in files):
            have.add(key)
            where += [found[k].parent for k in files]
        elif parts is not None and any(k in found for k in files):
            parts[key] = [found[k] for k in files if k in found]
    if "ik2|" in found:
        have.add("ik2")
        where.append(found["ik2|"].parent)
    return have, list(dict.fromkeys(where))


def find_on_pc(a, wanted: list) -> None:
    """The model's files not in place yet that this PC already has - another app's download (Hugging Face's cache,
    LM Studio, Unsloth Studio), a copy in Downloads or any other folder: looked for as Lumo looks for them
    (mantissa_import.search: those apps' folders, then every drive by the file's name or its exact size, Windows' and
    programs' folders left out, at most 5 minutes), checked (the published size, then the sha256) and used where they
    are - hard-linked into place (the same drive: one copy on the disk), else linked to, else copied after a yes.
    wanted: [(the file's place, its download's form m)].  A file of the same name that is another version is said, and
    not used (the download fetches the published one).  --no-search: none of it.  In Mantissa's window the usual places
    only (look_on_pc); a.search_roots (window_find_quants looked already): those folders alone."""
    need = [(f, m) for f, m in wanted if file_incomplete(m, f)]
    if getattr(a, "no_search", False) or not need:
        return
    forms = {str(f): search_form(f, m) for f, m in need}

    def verify(key: str, path: Path) -> str | None:
        w = forms[key]
        try:
            size = path.stat().st_size
        except OSError as e:
            return str(e)
        if size != w["size"]:
            return f"{size:,} bytes, the published file has {w['size']:,}"
        tick = bytes_bar(f"checking {path.name} in {str(path.parent)[:60]}", size)
        try:
            digest = MI.sha256_of(path, tick)
        finally:
            tick(None)
        want = w["sha"]
        return None if digest in [x.lower() for x in ([want] if isinstance(want, str) else want)] else \
            "another version of it (its sha256 is not the published one)"

    roots = getattr(a, "search_roots", None)
    if in_window():
        say("  Looking for the model on this PC ...")
    else:
        say(f"  Looking for {'it' if len(need) == 1 else 'them'} on this PC first (Hugging Face's and LM Studio's "
            f"folders, then every drive; a few minutes at most - {ME} --no-search skips it) ...")
    if roots is None:                                  # (the window: the usual places, on the page)
        found, other = look_on_pc(list(forms.values()), verify, exclude=[f for f, _ in need])
    else:
        found, other = MI.search(list(forms.values()), verify, progress=drive_search(), exclude=[f for f, _ in need],
                                 roots=roots, away=())
        S.progress(None)
    for path, key, why in other:
        if forms[key]["loud"]:
            warn(f"{path}: not used - {why}; the published one is downloaded")
    for key, src in found.items():
        w = forms[key]
        done = MI.link_or_copy(src, w["dest"], w["size"], False)
        if done is None:
            say(f"  {src.name} is in {src.parent}, on another drive, and no link to it can be made there" +
                (" (Windows: that needs Developer Mode)" if WIN else "") + ".")
            if ask(f"  Copy it ({w['size'] / 1e9:.1f} GB, faster than the download; the original stays)? (y/n)",
                   ["y", "n"], "y", a.yes) == "y":
                tick = bytes_bar(f"copying {src.name}", w["size"])
                try:
                    done = MI.link_or_copy(src, w["dest"], w["size"], True, tick)
                finally:
                    tick(None)
        if done is None:
            continue
        MI.record(w["dest"])
        ok(f"{w['dest'].name}: found in {src.parent} - {done}" + (" it" if done == "linked to" else "") +
           ", not downloaded" + (" (one copy on the disk)" if done == "linked" else ""))
    if not found:
        say("  Not found on this PC.")


def engines_here(a) -> list | None:
    """The families whose engine runs on this PC (window_choices'), or None when the card was not shown."""
    return getattr(a, "engines_here", None)


def models_in(where: Path, engines: list | None = None) -> dict | None:
    """(Mantissa's window) the models in a folder the user showed, or the GGUF they showed, as the "Not found" card lists
    them: {"folder", "partial", "note", "models": tools/model_add.py's rows, one whose engine is not here (engines:
    engines_here) saying so}; None without any."""
    import model_add as MA
    say(f"  Reading the models in {where} ...")
    try:
        got = MA.folder(where)
    except (ValueError, OSError):
        return None
    for r in got["files"]:
        if r["ok"] and engines is not None and r["family"] not in engines:
            r.update(ok=False, problems=[f"the {r['engine']} doesn't run on this PC's GPU"])
    got["files"].sort(key=lambda r: r["ok"] is False)
    some = any(r["ok"] is not False for r in got["files"])
    return {"folder": str(where), "partial": got["partial"], "note": MA.NOT_MEASURED if some else "",
            "models": got["files"]}


def cut_text(cut: list) -> str:
    """What a file of the model's name that is not whole says ("" for none): a download that stopped halfway."""
    for p, _, why in cut:
        m = re.match(r"short: ([\d,]+) of ([\d,]+) bytes", str(MI.whole_gguf(Path(p)) or why))
        if m:
            have, need = (int(x.replace(",", "")) / 1e9 for x in m.groups())
            return f"The file in {Path(p).parent} is incomplete, {have:.1f} GB of {need:.1f}."
    return ""


def window_not_found(what: str, gb: float, look, whole=None, engines: list | None = None, part=None, cut: str = "") -> set:
    """(Mantissa's window) the model was not found in the usual places: the user searches the whole PC - whole() ->
    what that found (empty: nothing, asked again, without it once every drive was searched) -, shows where it is - a
    folder, or the file: that file alone, never another model beside it - looked at with look(folder or file) -> what it
    found there (empty: nothing, asked again, with the other models of that folder to pick one: AnotherModel) -, or
    downloads it.  part() -> its files this PC has when others are missing: said, and only the rest is downloaded.
    cut: a file of it that is not whole (cut_text), said at first.
    Returns what was found, or an empty set for the download."""
    intro, searched, there = "", False, None
    while True:
        offer = {} if searched or whole is None else {"whole": "Search the whole PC"}
        if there:
            offer["there"] = there
        here = part() if part else []
        rest = max(1, round(gb - sum(f.stat().st_size for f in here) / 1e9))
        where = S.UI.locate(f"{what} is {'only partly' if here else 'incomplete'} on this PC" if here or cut and not intro else
                            f"{what} is not {'on this PC' if searched else 'in the usual places'}",
                            [intro or (f"{here[0].name} is in {here[0].parent}. Download the rest, or choose the folder "
                                       "it is in." if here else
                                       f"{cut} Download it again, or choose another folder." if cut else looked_in())],
                            f"Download {'the rest' if here else 'it'} ({rest} GB)", **offer)
        if where is True:                              # (Search the whole PC)
            got = whole()
            if got:
                return got
            searched = not LOOKED["stopped"]
            intro = "Mantissa searched every drive. Choose the folder it is in, or download it." if searched else \
                "You stopped the search. Search again, choose the folder, or download it."
            continue
        if not where:
            return set()
        if isinstance(where, dict):                    # (one of the folder's own models)
            import model_add as MA
            try:
                v = MA.look_file(Path(where["model"]))
            except (ValueError, OSError) as e:
                v = {"ok": False, "file_name": Path(where["model"]).name, "problems": [str(e)]}
            if v["ok"] and (engines is None or v["family"] in engines):
                raise AnotherModel(v)
            why = v["problems"] or [f"the {v['engine']} doesn't run on this PC's GPU"]
            intro = f"{v['file_name']} won't run here: {'; '.join(why).rstrip('.')}."
            continue
        p = Path(where)
        got = look(p)
        if got:
            return got
        there = models_in(p, engines)
        some = there and any(r["ok"] is not False for r in there["models"])
        if p.is_file():
            intro = f"{p.name} is " + ("another model. Use it, choose another folder, or download the one you chose." if some
                                       else "not the model you chose. Choose another folder, or download it.")
        else:
            intro = f"It is not in {p}. " + ("Use a model that is there, choose another folder, or download it." if some
                                             else "Choose another folder, or download it.")


def qwen_same_file(sha: str, name: str) -> list:
    """The names a published file has in any of the Qwen downloads (the same sha256): `name` first.  The n-gram shard
    is one file under eight names (Qwen4-35B-A3B-UD-<quant>-00002-of-00002.gguf)."""
    names = [name]
    for key in QWEN_UNSLOTH:
        try:
            man = read_json(QWEN_UNSLOTH[key][1])
        except (OSError, ValueError):
            continue
        names += [n for n, v in (man.get("files") or {}).items() if len(v) > 1 and v[1] == sha and n not in names]
    return names


def quant_with(file: Path, quant: str) -> bool:
    """Whether a file on this PC is one of a listed quant's, by its published size (its sha256 is checked later)."""
    try:
        return file.stat().st_size in qwen_entry(quant)["files"].values()
    except OSError:
        return False


def window_find_quants(a, models: Path, quant: str, gb: float) -> str:
    """(Mantissa's window, step 5) every quant this PC has, looked for at once in the usual places (models_on_pc): the
    one chosen there - it; others there instead - use one of them, or download the one chosen; none - the user searches
    the whole PC, shows where the model is (a file: that file's quant and no other), or it is downloaded.  The quant to
    set up; a.search_roots: the folders the model's files are in - all of them, or some: the rest is downloaded -, where
    step 5 checks them (their sha256) and links them."""
    parts: dict = {}
    have, a.search_roots = models_on_pc(a, models, list(QWEN_QUANTS), False, parts=parts)

    def add_roots(where: list) -> None:
        a.search_roots = list(dict.fromkeys(a.search_roots + where))

    if quant in have:
        return quant
    if not have:
        shown = []                                     # (the file the user showed)

        def look(where: Path | None) -> set:           # (None: the whole PC)
            file = where if where is not None and where.is_file() else None
            got, there = models_on_pc(a, models, list(QWEN_QUANTS), False, whole=where is None, parts=parts,
                                      roots=None if where is None else [where.parent if file else where])
            if file is not None:
                got = {k for k in got if quant_with(file, k)}
                shown[:] = [file]
            if got or file is None:
                add_roots(there)
            return got
        have = window_not_found("The model", gb, look, lambda: look(None), engines_here(a), lambda: parts.get(quant, []))
        if quant in have or not have:
            add_roots([f.parent for f in parts.get(quant, [])])
            return quant
        if shown:
            return next(k for k in QWEN_QUANTS if k in have)
    add_roots([f.parent for f in parts.get(quant, [])])
    other = [k for k in QWEN_QUANTS if k in have]
    name = lambda k: Q.OTHERS[("qwen", k)].split()[-1]   # noqa: E731
    pick = choose(f"{name(quant)} is not on this PC", [f"{'This quant is' if len(other) == 1 else 'These quants are'}"
                                                       " on this PC: use one, or download the one you chose."],
                  [(f"{name(k)}  {qwen_entry(k)['download_gb']:.1f} GB", "on this PC", None) for k in other] +
                  [(f"Download {name(quant)}  about {max(1, round(gb))} GB", None, None)], 0, a.yes)
    return other[pick] if pick < len(other) else quant


def qwen_model_step(a, d: Path, quant: str = QWEN4, models: Path | None = None, extra_gb: float = 0) -> list | str | None:
    """The model's files in d (downloaded when they are not there, then checked against their published sha256): [the
    GGUF, or unsloth's shards and MTP head - the first shard first], or None when nothing was downloaded; in Mantissa's
    window, another quant's key when the user chose one this PC has instead (window_find_quants).  A file
    another Qwen setup here already has (the same sha256) is hard-linked from it."""
    step(5, f"the model ({Q.shown('qwen', quant)})")
    m = qwen_entry(quant)
    files = [d / n for n in m["files"]]
    for f in files:
        if file_incomplete(m, f) and models is not None:
            link_published(f, m["files"][f.name], m["sha256"][f.name],
                           [p for n in qwen_same_file(m["sha256"][f.name], f.name) for p in qwen_places(models, n)])
    v = None if getattr(a, "no_vision", False) else qwen_vision_model(quant)   # (its vision tower too: one search)
    wanted = [(f, m) for f in files] + ([(d / "vision" / n, v) for n in v["files"]] if v else [])
    if in_window() and models is not None and any(file_incomplete(m, f) for f in files) and \
            getattr(a, "search_roots", None) is None and not getattr(a, "no_search", False):
        other = window_find_quants(a, models, quant, float(m["download_gb"]) + extra_gb)
        if other != quant:
            return other                               # (another quant on this PC: set_up_qwen goes on with it)
    if m.get("local"):                                 # (a GGUF on this PC: nowhere to download it from)
        gone = [f for f in files if file_incomplete(m, f)]
        if gone:
            fail(f"{gone[0]}: {file_incomplete(m, gone[0])} - it was set up from this file on this PC",
                 f"put it back, or set it up again: {ME} --setup --qwen-gguf <the file>")
    find_on_pc(a, wanted)
    missing = [f for f in files if file_incomplete(m, f)]
    if missing and not offer_download(a, Q.shown("qwen", quant, m["download_gb"]), d, files, m, extra_gb):
        return None
    for f in files:                                    # (a file that was already there: checked once, then remembered)
        if not sha256_checked(f, m["sha256"][f.name]):
            fail(f"{f.name}: the sha256 does not match the published one - still being downloaded, or damaged",
                 f"let the download finish, or delete the file and run {ME} --download-model")
    ok(f"{Q.shown('qwen', quant)}: {sum(f.stat().st_size for f in files) / 1e9:.1f} GB" +
       ("" if in_window() else f" in {d}"))
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads the n-gram table ({m.get('ngram_gb', 52):.0f} GB) from "
             "it row by row on every token, and the experts RAM cannot hold - use an NVMe SSD (--models-dir)")
    return files


QWEN4_DRAFT_VOCAB = 32768   # the drafter's head: the first 32,768 BPE ids + the special tokens (of 248,320)


def qwen4_draft_vocab(pack: Path, gguf: Path, env: dict | None = None, force: bool = False) -> None:
    """<pack>/mtp/draft_vocab.bin for Qwen4 35B-A3B: the MTP drafter scores only these rows of the head (the engine
    reads the file when the drafter binds).  Its whole 248,320-row head took 2.2 ms of a ~34 ms decode round on an
    RTX 5070 Laptop, the subset 1.1 ms, with the same tokens per round (the 65 tok/s pass, round 2).  Written when
    missing (an older pack gets it at the next setup), again with a new pack."""
    out = pack / "mtp" / "draft_vocab.bin"
    if out.exists() and not force:
        return
    r = run([sys.executable, str(ROOT / "tools" / "draft_vocab.py"), "--gguf", str(gguf), "--first",
             str(QWEN4_DRAFT_VOCAB), "--out", str(out)], env=env, check=False)
    if r.returncode != 0:   # (a pack without it drafts over the whole head: slower, not wrong)
        out.unlink(missing_ok=True)
        say("  (the drafter's head subset could not be written: it drafts over the whole head)")


def pack_tools_match(rec: dict, tools: str) -> bool:
    """Whether a pack's record (PACK_SOURCES) says the pack's tools built it (QWEN_PACK_TOOLS' fingerprint `tools`): a
    2.0.0 pack's fingerprint of its tools and the drafter's together counts while the pack's are still 2.0.0's
    (QWEN_PACK_TOOLS_200)."""
    got = rec.get("tools")
    return got == tools or (got, tools) == QWEN_PACK_TOOLS_200


def mtp_stale(pack: Path, src: Path, first: Path) -> str | None:
    """Why <pack>/mtp's drafter is to be built again from `src` (Qwen's updated MTP layer, or `first`: the quant's
    shard 1 with its own), or None.  Its record (Q.MTP_SOURCE) names the file it was built from and the drafter's
    tools; a drafter from before the record (2.0.0 and older) was built from shard 1."""
    mtp = pack / "mtp"
    if not all((mtp / f).exists() for f in ("dense.txt", "experts.bin")):
        return "not built yet"
    rec = Q.mtp_source(mtp)
    if not rec:
        return None if src == first else "Qwen's updated MTP layer is here"
    st = src.stat()
    if src != first and rec.get("refused") == [src.name, st.st_size]:
        src, st = first, first.stat()                  # (that file failed to build once: shard 1's drafter stays)
    if rec.get("file") != src.name or rec.get("size") != st.st_size or rec.get("mtime_ns") != st.st_mtime_ns:
        return "Qwen's updated MTP layer is here" if src != first else f"it was built from {rec.get('file')}"
    if rec.get("tools") != S.source_hash(QWEN_MTP_TOOLS):
        return "its tools changed"
    return None


def has_nextn(gguf: Path) -> bool:
    """Whether a Qwen4-35B-A3B GGUF carries its own MTP layer (nextn_predict_layers: unsloth's shard 1 does, a fine-tune's
    file often not - synthetic0x's Heretic publishes it apart).  True when the header cannot be read (tried as before)."""
    try:
        from gguf_reader import GGUFFile
        return bool(GGUFFile(gguf).metadata.get("qwen4exp.nextn_predict_layers"))
    except Exception:  # noqa: BLE001
        return True


def build_mtp(pack: Path, src: Path, first: Path, layer: str | None, env: dict) -> None:
    """The MTP drafter in <pack>/mtp (tools/mtp_from_gguf.py) from `src` - Qwen's updated MTP layer (`layer`: its
    date) or `first`, the quant's shard 1 with its own - and its record (Q.MTP_SOURCE).  When the updated layer's file
    cannot be read as a drafter, it is built from shard 1 (said)."""
    mtp = pack / "mtp"
    unshare_links(mtp)                                 # (another pack's drafter linked to this one stays as it is)
    (mtp / Q.MTP_SOURCE).unlink(missing_ok=True)       # (a build cut short leaves no record: built again next time)
    say("  The MTP drafter from " + ("Qwen's updated MTP layer" if src != first else "the model's NextN block") +
        " (its 256 experts requantized to 2 bits for the drafts; a few minutes) ...")
    tool = [sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py")]
    refused = None
    # (twice: on a vast.ai runner the build died once part way through and read the same file whole the next time)
    if src != first and all(run(tool + ["--gguf", str(src), "--out", str(mtp)], env=env, check=False).returncode != 0
                            for _ in range(2)):
        if not has_nextn(first):                       # (a fine-tune's file without the block: nothing to fall back to)
            fail(f"the MTP drafter could not be built from {src.name} (the messages above say why), and "
                 f"{first.name} has no MTP layer of its own", f"run {ME} --setup again: it continues")
        warn(f"{src.name} could not be read as the MTP drafter: it is built from the model's own MTP layer (the one "
             "before Qwen's update), in windows of 2")
        refused = [src.name, src.stat().st_size]       # (not tried again for the same file: mtp_stale)
        src, layer = first, None
    if src == first:
        run(tool + ["--gguf", str(first), "--out", str(mtp)], env=env)
    st = src.stat()
    rec = {"file": src.name, "path": str(src), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
           "tools": S.source_hash(QWEN_MTP_TOOLS),
           "layer": layer if src != first else None}
    if refused:
        rec["refused"] = refused
    (mtp / Q.MTP_SOURCE).write_text(json.dumps(rec, indent=1), encoding="utf-8")


def unshare_links(*paths: Path) -> int:
    """Removes, before the setup writes them again, the files under `paths` (files, or folders walked) that are hard
    links shared with another place (st_nlink above 1): written in place, the other copy - another quant's pack linked
    to this one - would change with it.  The builders then write a file of this pack's own.  How many were removed."""
    n = 0
    for p in paths:
        for f in ([p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []):
            try:
                if f.is_file() and not f.is_symlink() and f.stat().st_nlink > 1:
                    f.unlink()
                    n += 1
            except OSError:
                pass
    return n


def qwen_pack_step(a, d: Path, files: list, llama: Path, mtp_gguf: Path | None = None, quant: str = QWEN4,
                   mtp_layer: str | None = None) -> Path:
    """tools/iq_pack.py's pack in <model>/pack (the index of every tensor, the small float weights, the tokenizer with
    the GGUF's chat template), and the MTP drafter (<pack>/mtp, tools/mtp_from_gguf.py) built from Qwen's updated MTP
    layer (mtp_gguf: download_qwen4_mtp.json's file, mtp_layer its date) or else from the GGUF's own NextN block - each
    built again when its tools or its files changed: the drafter alone when only it is out of date."""
    step(6, "the pack (the engine's index of the model file) and the MTP drafter")
    pack = d / "pack"
    tools = S.source_hash(QWEN_PACK_TOOLS)
    env = dict(os.environ, MANTISSA_GGUF_PY=str(llama / "gguf-py"))
    src = mtp_gguf or files[0]
    rec = read_json(pack / PACK_SOURCES)
    if not a.repack and pack_tools_match(rec, tools) and all((pack / f).exists() for f in PACK_FILES) and \
            pack_stale(pack, files) is None:
        why = mtp_stale(pack, src, files[0])
        if why is not None:
            if not os.access(pack, os.W_OK):
                fail(f"{pack} is not writable: the MTP drafter is written in the pack")
            say(f"  The pack is ready; the MTP drafter is built again ({why}).")
            build_mtp(pack, src, files[0], mtp_layer, env)
        if rec.get("tools") != tools:                  # (a 2.0.0 pack: its record now holds the pack's own)
            rec["tools"] = tools
            unshare_links(pack / PACK_SOURCES)
            (pack / PACK_SOURCES).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        ok("pack: ready" if in_window() else f"pack already built: {pack}")
        qwen4_draft_vocab(pack, files[0], env=env)
        shape = profile_shape(pack / "expert-profile.bin")
        if shape is not None and shape != profile_dims(quant):   # (a pack of another model of the engine built as
            write_profile(pack, quant)                          # Qwen4's before 2.0.4: its own layers and experts)
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack is written next to the GGUF file")
    say("  The pack: the index of every tensor, the small float weights (about 1.5 GB) and the tokenizer; the experts")
    say("  and the n-gram table stay in the GGUF file.")
    say("  Building the pack (a few minutes) ...")
    unshare_links(pack)                                # (a file linked with another quant's pack: not written through)
    # (--compat-bf16: the projections the engine reads as BF16 - the hyper-connections' mixes, the router - are
    #  quantized in this GGUF: they are dequantized and rounded to BF16, the experts and the n-gram table unchanged)
    run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(files[0]), "--out", str(pack),
         "--compat-bf16"], env=env)
    missing = [f for f in PACK_FILES if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    build_mtp(pack, src, files[0], mtp_layer, env)
    qwen4_draft_vocab(pack, files[0], env=env, force=True)
    write_profile(pack, quant)
    stamp_pack(pack, files)
    rec = read_json(pack / PACK_SOURCES)
    rec["tools"] = tools
    (pack / PACK_SOURCES).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    ok("pack: built" if in_window() else f"pack: {pack}")
    return pack


def profile_dims(quant: str) -> tuple:
    """(layers, experts) of the model a Qwen quant is of: Qwen4-35B-A3B's 40 x 256, another's from its manifest."""
    shape = qwen_entry(quant).get("shape") or {}
    return (int(shape.get("layers") or Q.QWEN4_SHAPE["layers"]), int(shape.get("experts") or Q.QWEN4_SHAPE["experts"]))


def profile_shape(path: Path) -> tuple | None:
    """(layers, experts) an expert profile ranks (tools/make_profile.py's header), or None."""
    try:
        blob = path.read_bytes()[:16]
        return tuple(struct.unpack_from("<2I", blob, 8)) if blob[:4] == b"STRP" and len(blob) == 16 else None
    except OSError:
        return None


def write_profile(pack: Path, quant: str) -> None:
    """The pack's expert profile (tools/make_profile.py): every pair of the model's layers and experts ranked,
    interleaved across the layers (40 x 256 for Qwen4-35B-A3B: the decode windows need one)."""
    nl, ne = profile_dims(quant)
    run([sys.executable, str(ROOT / "tools" / "make_profile.py"), "--out", str(pack / "expert-profile.bin"),
         "--n-layer", str(nl), "--n-expert", str(ne)])


def write_config_qwen(a, pc: dict, meta: dict, pack: Path, gguf: Path, ctx: int, models: Path, d: Path,
                      vision: dict | None = None, quant: str = QWEN4, ple: Path | None = None,
                      kv_resident: int | None = None, kv: str = QWEN_KV, tier: dict | None = None,
                      dflash2: Path | None = None, langfix: Path | None = None) -> Path:
    """mantissa-qwen4-35b.json and its start script.  A setup again keeps what the config before says that this one does not ask: its engine settings,
    where the server listens and its key; the model's own sampling and thinking level every setup.  ple: the shard
    that holds the n-gram table (unsloth's shard 2), else the GGUF itself.  dflash2: the DFlash 2 drafter's folder -
    switched off beside an MTP drafter of Qwen's updated layer ("dflash2_off": the Models page and the speed calibration
    can put it on), drafting in place of one of the layer before.  langfix: the language
    correction's file (MANTISSA_LANGFIX in the config's env), None to run without it."""
    step(8, "the configuration" if in_window() else "the configuration and the start script")
    port = a.port or 8080
    cfg_path = ROOT / f"{Q.config_stem('qwen', quant)}.json"
    old = read_json(cfg_path)
    profile = pack / "expert-profile.bin"
    tier = tier or qwen4_tier(max(0.0, qwen4_vram_gib(pc["gpus"]) - ballast_gib(a)))
    # the Qwen path: the pack, the model file for its native weights and its n-gram table, the MTP drafter's decode
    # windows (Q.qwen4_mtp_spec: 8 tokens from Qwen's updated MTP layer, 2 from the one before) or DFlash 2's, where it
    # drafts (qwen_dflash2_calibration, qwen_draft_calibration measure them), prompts in the tier's chunks, the expert cache
    # sized from the free VRAM, the table read unbuffered, the experts all in RAM when they fit; the KV cache as
    # qwen4_kv chose it: --kv-resident, the KV cells past QWEN4_KV_VRAM of the VRAM in pinned RAM; 4-bit, all in VRAM
    # (2026-12-24: the MTP drafter drafts by default, DFlash 2 where the MTP is of the layer before.  Warm through the
    #  server on the 8 GB laptop, GSQ-RCO IQ3_XXS, tok/s, MTP / DFlash 2: Italian prose 71.8 / 61.9, chat 84.9 / 79.0,
    #  code 109.2 / 111.4, maths 109.9 / 117.3, long JSON 178.6 / 196.1; the geometric mean of 14 texts 98.8 / 97.1.  Level on
    #  average, and the MTP is ahead where Qwen writes slowest.  Until then DFlash 2 alone, since 2026-12-11: the MTP
    #  wrote 91.0 on six prompts, DFlash 2 107.2, and Auto, 105.4, lost about a round at each switch of drafter)
    updated = bool(Q.mtp_source(pack / "mtp").get("layer"))
    dflash2_on = bool(dflash2) and not updated and not old.get("dflash2_off")   # (switched off before: it stays off)
    spec = str(QWEN4_DFLASH2_SPEC if dflash2_on else Q.qwen4_mtp_spec(pack / "mtp"))
    args = ["--pack", str(pack), "--native", str(gguf), "--ple-gguf", str(ple or gguf), "--spec", spec, "--prefill",
            tier["prefill"], "--expert-cache", "auto", "--max-context", str(ctx), "--kv", kv] + QWEN4_ARGS + \
           ["--vram-reserve-mib", str(getattr(a, "vram_reserve_mib", None) if getattr(a, "vram_reserve_mib", None) is not None
                                        else tier["reserve_mib"])]
    if kv_resident:
        args += ["--kv-resident", str(kv_resident)]
    elif kv in QWEN4_KV_4BIT:
        args += ["--kv-streaming", "off"]
    if profile.exists():
        args += ["--expert-profile", str(profile)]
    # (the engine's server needs the MTP drafter loaded - the setup always builds it; drafting off is --mtp-max-t 1)
    if (pack / "mtp" / "dense.txt").exists():
        args += ["--mtp", str(pack / "mtp")]
    if dflash2_on:                                     # (it drafts in place of the MTP drafter, which stays loaded)
        args += ["--dflash2", str(dflash2)]
    if vision:                                         # (pictures: GENI requests, each image's rows at its pad tokens)
        args.append("--vision")
    # (--kv not kept: the setup picks it with the context - an INT8 kept past 20K on 8 GB would fill the VRAM)
    # (--vram-reserve-mib kept only when set by hand: a config's 1200 is what every setup before the tiers wrote, and
    #  keeping it would hold a 6 GB card at 8 GB's reserve; --vram-reserve-mib on the command line wins over both)
    old_args = list(old.get("args") or [])
    if (old.get("installer") or {}).get("qwen_quant") not in (None, quant):
        old_args = S.untuned_args(old)                 # (Tune for this PC measured them on another quant)
    if "--vram-reserve-mib" in old_args[:-1] and (getattr(a, "vram_reserve_mib", None) is not None or
                                                  old_args[old_args.index("--vram-reserve-mib") + 1] ==
                                                  str(QWEN4_RESERVE_MIB)):
        del old_args[old_args.index("--vram-reserve-mib"):old_args.index("--vram-reserve-mib") + 2]
    # (DFlash 2's block drafter, named by hand or from the Models page: the same for every quant, kept)
    kept = keep_args(old_args, args, ("--mtp-max-t", "--vram-reserve-mib", "--pool-workers",
                                      "--experts-from-gguf", "--ple-io", "--dflash2", "--dflash2-vocab",
                                      "--dflash2-t", "--dflash2-weights", "--dflash2-tap"))
    if "--dflash2" in args[:-1] and DRAFT_SWITCH in old_args:   # (Drafting Auto: kept too)
        args.append(DRAFT_SWITCH)
        kept.append(DRAFT_SWITCH)
    inst = {"family": "qwen", "quant": QWEN_UNSLOTH[quant][0], "qwen_quant": quant,
            **({"shown": Q.qwen_model(quant)} if Q.qwen_model(quant) != Q.QWEN4_NAME else {})}   # (its own name)
    sampling, effort = Q.model_defaults({"installer": inst})   # (the model's own, every setup: its card's)
    cfg = {"exe": str(EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": QWEN_UNSLOTH[quant][2],
           "gpu": [g["index"] for g in pc["gpus"]],
           "sampling": sampling, "reasoning_effort": effort,
           "lib_dirs": meta.get("lib_dirs") or old.get("lib_dirs") or [], "port": port,
           **({"vision": vision} if vision else {})}
    if dflash2 and not dflash2_on:
        cfg["dflash2_off"] = ["--dflash2", str(dflash2)]
    for k in ("layer_split", "dflash2_off"):
        if old.get(k) is not None:
            cfg[k] = old[k]
            kept.append(k)
    kept += keep_server_settings(cfg, old, a)
    port = cfg["port"]
    if "--dflash2" in args[:-1]:                       # (DFlash 2 drafts: nothing waits switched off)
        cfg.pop("dflash2_off", None)
    # (a test's MANTISSA_BALLAST_MIB lasts only as long as the setup that set it: a setup again without it gives the
    #  card its VRAM back)
    env = {k: v for k, v in (old.get("env") or {}).items() if k != N.read_as("MANTISSA_BALLAST_MIB")}
    env.pop("MANTISSA_LANGFIX", None)                  # (this setup's choice: the file it has, or none)
    if langfix:
        env["MANTISSA_LANGFIX"] = str(langfix)
    env = {**env, **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if kept and not in_window():
        ok("kept from the config before: " + ", ".join(kept))
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {**inst, "models_dir": str(models), "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M"),
                        **({"thinking_budget_set": True} if (cfg.get("installer") or {}).get("thinking_budget_set")
                           else {})}
    EC.carry(old, cfg)                                 # (llama.cpp's settings, where it was picked for this model)
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok("Ready" if in_window() else f"config: {cfg_path}")
    script = write_run_script(cfg_path, port)
    if not in_window():                                # (the window starts it by itself)
        ok(f"start script: {script}")
    return cfg_path


def phases(total: int, label):
    """now(what): the measuring's next part begins - the setup's bar: label(what), the parts done of `total`."""
    done = [0]

    def now(what: str) -> None:
        S.progress(label(what), min(1.0, done[0] / total))
        done[0] += 1
    return now


def qwen_decode_rate(cfg: dict, ids: list, extra: list, log, more: tuple = (), n_new: int = 192,
                     warm: int = 32, now=None) -> float | None:
    """The config's engine through its server protocol, as the dashboard runs it (a layer split over several GPUs
    works only there): a warm-up answer (`warm` tokens), then `ids` (and each prompt of `more`, the same load) answered
    greedily, `n_new` tokens each - its decode rate over them all, or None.  now(what): each of its 2 + 1 + len(more)
    parts as it begins (phases)."""
    now = now or (lambda what: None)
    sys.path.insert(0, str(ROOT))
    import serve.server as SV
    try:
        p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg) + extra, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env=SV.child_env(cfg),
                             cwd=cfg.get("cwd") or str(ROOT), bufsize=1)
    except OSError:
        return None

    def gen(n_new, prompt):
        p.stdin.write(f"GEN {n_new} temperature=0 " + ",".join(map(str, prompt)) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith("DONE") or line.startswith("ERR"):
                return line.split()
        return ["EOF"]

    try:
        now("loading the model")
        for line in p.stdout:
            if line.startswith("READY"):
                break
        else:
            return None
        now("a warm-up answer")
        gen(warm, ids)                                   # (warm-up: the first answer after a start is slower)
        done = []
        for i, prompt in enumerate((ids, *more)):
            now(f"answer {i + 1} of {1 + len(more)}")
            done.append(gen(n_new, prompt))
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=120)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        p.kill()
        return None
    # DONE <generated> <prompt> <prompt ms> <decode ms> ...
    if not all(f[0] == "DONE" and len(f) > 4 for f in done):
        return None
    ms = sum(float(f[4]) for f in done)
    return sum(int(f[1]) for f in done) / ms * 1000.0 if ms > 0 else None


def routing_trace(cfg: dict, arm: str) -> tuple:
    """(the engine's flags, the file) that record what the calibration's answers route, for profile_from_routing - or
    ([], None) where the pack's expert profile stays as it is: Qwen4-35B-A3B's, or a config without one.  Only another
    model of the Qwen4 engine takes it: its profile is make_profile.py's order with no traces (every expert in turn),
    and on Qwen3.8-Flash-Next, larger than the RAM, the first start then filled the VRAM with experts the answers barely
    used - 16-27% of them found there against 50% with a ranked profile, the rest waited on the SSD (12 tok/s on the 8
    GB laptop, 2.0.4)."""
    args = [str(x) for x in cfg.get("args") or []]
    if "--expert-profile" not in args[:-1]:
        return [], None
    shape = profile_shape(Path(args[args.index("--expert-profile") + 1]))   # (the model's layers and experts)
    if shape is None or shape == (Q.QWEN4_SHAPE["layers"], Q.QWEN4_SHAPE["experts"]):
        return [], None
    path = ROOT / f"mantissa-routing-{arm}.bin"
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return [], None
    return ["--dump-routing", str(path)], path


def profile_from_routing(cfg: dict, traces: list) -> bool:
    """The pack's expert profile ranked by what the calibration's answers routed (tools/make_profile.py: those pairs
    most used first, then every other one), so the first start fills the VRAM and the RAM tier with experts the model
    uses.  Run after the calibration, so both of its arms start from the same profile.  The traces are removed.  True
    when the profile was written."""
    traces = [t for t in traces if t is not None]
    try:
        have = [t for t in traces if t.exists() and t.stat().st_size > 0]
        args = [str(x) for x in cfg.get("args") or []]
        out = Path(args[args.index("--expert-profile") + 1]) if "--expert-profile" in args[:-1] else None
        shape = profile_shape(out) if out is not None else None
        if not have or shape is None:
            return False
        tmp = out.with_name(out.name + ".new")
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "make_profile.py"), *map(str, have), "--out", str(tmp),
                            "--n-layer", str(shape[0]), "--n-expert", str(shape[1])], capture_output=True, text=True)
        if r.returncode != 0 or profile_shape(tmp) != shape:
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, out)                           # (a new file: a pack linked with another one is not written through)
        return True
    except (OSError, ValueError):
        return False
    finally:
        for t in traces:
            try:
                t.unlink(missing_ok=True)
            except OSError:
                pass


def qwen_dflash2_calibration(cfg_path: Path) -> bool | None:
    """The DFlash 2 drafter against the MTP drafter on this PC: the same answers (BENCH_TOPICS: two code questions and
    one in prose, greedy, 256 tokens each after a 96-token warm-up) decoded with each, the engine's own decode rate over
    them all.  The drafter the config drafts with stays unless the other is at least DRAFTER_MARGIN faster (a single
    short measure moves by a few percent); DFlash 2's flags wait in "dflash2_off" while the MTP drafts, for the
    dashboard.  True: DFlash 2 drafts.  False: the MTP - the MTP calibration then decides between it and none.  None:
    the config has no DFlash 2 drafter, or it could not be measured (the reason said; the config is left as it was)."""
    cfg = read_json(cfg_path)
    args = list(cfg.get("args") or [])
    was_on = "--dflash2" in args[:-1]
    flags = dflash2_flags(args if was_on else list(cfg.get("dflash2_off") or []))
    if not flags:
        return None
    df_args = args if was_on else with_dflash2(list(args), flags)
    mtp_args = without_dflash2(list(args))
    drop_flag(mtp_args, "--mtp-max-t")                 # (Drafting off: measured on)
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_dir(Path(cfg["tokenizer"]))
    prompts = [tok.encode("<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                          parse_special=True) for q in BENCH_TOPICS[:3]]
    say()
    say("  Three answers written with each drafter on this PC, the model loaded twice.")
    say("  Measuring the speed on this PC (a few minutes) ...")
    which = [0]
    now = phases(2 * (2 + len(prompts)),
                 lambda what: f"{('with DFlash 2', 'with the MTP drafter')[which[0]]}: {what}")
    with open(ROOT / "mantissa-dflash2-calibration.log", "w", encoding="utf-8") as log:
        try:
            dump0, trace0 = routing_trace(cfg, "dflash2")
            df = qwen_decode_rate(dict(cfg, args=df_args), prompts[0], dump0, log, tuple(prompts[1:]), 256, 96, now)
            which[0] = 1
            dump1, trace1 = routing_trace(cfg, "mtp")
            mtp = qwen_decode_rate(dict(cfg, args=mtp_args), prompts[0], dump1, log, tuple(prompts[1:]), 256, 96, now)
        finally:
            S.progress(None)
    if profile_from_routing(cfg, [trace0, trace1]):    # (after both: each drafter measured from the same profile)
        say("  The expert profile: ranked by what these answers used.")
    if df is None or mtp is None:
        warn("the DFlash 2 drafter could not be measured (mantissa-dflash2-calibration.log says why): the config "
             f"keeps {'it' if was_on else 'the MTP drafter'}")
        return None
    use = mtp < df * (1 + DRAFTER_MARGIN) if was_on else df >= mtp * (1 + DRAFTER_MARGIN)
    cfg["args"] = df_args if use else mtp_args
    if not use:                                        # (its flags wait there: the dashboard's Drafting offers it still)
        cfg["dflash2_off"] = flags
    else:
        cfg.pop("dflash2_off", None)
    cfg.setdefault("installer", {})["dflash2_calibration"] = {"dflash2": df, "mtp": mtp, "date": time.strftime("%Y-%m-%d")}
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    name = "Auto (the MTP and DFlash 2 by the text)" if DRAFT_SWITCH in args else "DFlash 2"
    if in_window():
        ok(f"Drafter: {name}, {df:.0f} tok/s against {mtp:.0f} with the MTP drafter on this PC" if use else
           f"Drafter: the MTP drafter, {mtp:.0f} tok/s against {df:.0f} with {name} on this PC")
    else:
        ok(f"{name} drafter {'ON' if use else 'off (the MTP drafter drafts)'}: {df / mtp:.2f}x the MTP drafter's "
           "decode on this PC")
    return use


def qwen_draft_calibration(cfg_path: Path) -> bool | None:
    """The MTP drafter, measured on this PC: the same answer decoded with its drafts and without them (the engine's
    own decode rate, greedy - the same tokens either way).  The engine's server always loads the drafter (--mtp); its
    drafts are turned off with --mtp-max-t 1 (windows of one token, prompt-lookup drafts only), kept only when drafting
    is not at least 3% faster.  True / False: drafting on / off; None: not measured (the reason said)."""
    cfg = read_json(cfg_path)
    args = cfg.get("args") or []
    if "--dflash2" in args[:-1]:                       # (the DFlash 2 drafter drafts: --mtp-max-t does not turn it off)
        return None
    pack = Path(args[args.index("--pack") + 1])
    mtp = pack / "mtp"
    if not (mtp / "dense.txt").exists():
        warn("no MTP drafter in the pack: decoding without it")
        return None
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_dir(Path(cfg["tokenizer"]))
    ids = tok.encode("<|im_start|>user\n" + BENCH_TOPICS[0] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                     parse_special=True)
    for k in ("--mtp", "--mtp-max-t"):
        if k in args[:-1]:
            i = args.index(k)
            del args[i:i + 2]
    args += ["--mtp", str(mtp)]
    say()
    say("  One answer written with and without the MTP drafter on this PC, the model loaded twice.")
    say("  Measuring the speed on this PC (a few minutes) ...")
    which = [0]
    now = phases(2 * 3, lambda what: f"{('without drafting', 'with the MTP drafter')[which[0]]}: {what}")
    with open(ROOT / "mantissa-mtp-calibration.log", "w", encoding="utf-8") as log:
        try:
            dump0, trace0 = routing_trace(cfg, "off")
            off = qwen_decode_rate(dict(cfg, args=args), ids, ["--mtp-max-t", "1"] + dump0, log, now=now)
            which[0] = 1
            dump1, trace1 = routing_trace(cfg, "on")
            on = qwen_decode_rate(dict(cfg, args=args), ids, dump1, log, now=now)
        finally:
            S.progress(None)
    if profile_from_routing(cfg, [trace0, trace1]):    # (after both: with and without drafts from the same profile)
        say("  The expert profile: ranked by what these answers used.")
    if off is None or on is None:
        warn("the drafter could not be measured (mantissa-mtp-calibration.log says why): decoding without it")
        return None
    use = on >= off * 1.03
    if not use:
        args += ["--mtp-max-t", "1"]
    cfg["args"] = args
    cfg.setdefault("installer", {})["mtp_calibration"] = {"off": off, "on": on, "date": time.strftime("%Y-%m-%d")}
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    if in_window():
        ok(f"Drafter: on, {on / off:.1f}x as fast as without it on this PC" if use else
           f"Drafter: off, it measured {on / off:.1f}x the speed without it here")
    else:
        ok(f"MTP drafting {'ON' if use else 'off'}: {on / off:.2f}x the decode without it on this PC")
    return use


def qwen_vision_model(quant: str = QWEN4) -> dict | None:
    """The model's vision tower as offer_download's form (its manifest's "vision": llama.cpp's mmproj of it; another model
    of the engine: Q.QWEN_VISION_MANIFESTS's), or None when there is none for it."""
    of = read_json(QWEN_UNSLOTH[quant][1])
    model = of.get("model") or Q.QWEN4_NAME
    if model in Q.QWEN_VISION_MANIFESTS:               # (a manifest written before it had one says none)
        of = read_json(ROOT / "tools" / "qwen" / Q.QWEN_VISION_MANIFESTS[model])
    man = of.get("vision") or {}
    if not man.get("files") or not man.get("repo") or not man.get("revision"):
        return None
    return {"about": f"{model}'s vision tower (it lets the model read pictures): llama.cpp's mmproj of it",
            "format": "mmproj",
            "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def vision_encoder_ready(a, pc: dict, meta: dict, llama: Path) -> bool:
    """build-vision's mantissa-vision for this PC's GPUs, compiled when it is not there or its source changed."""
    src = S.source_hash(("tools/vision",))
    vmeta = read_json(VSTAMP)
    if vmeta.get("prebuilt") and VEXE.exists():        # (Mantissa for Windows: it came compiled with the engine)
        return True
    if prebuilt():
        warn(f"this Mantissa came without the vision encoder ({VEXE}): the model reads text only")
        return False
    if VEXE.exists() and not a.rebuild and vmeta.get("src") == src \
            and set(meta.get("archs") or pc.get("archs") or []) <= set(vmeta.get("archs", [])):
        return True
    if compile_vision(pc, meta, llama, src):
        return True
    warn("the vision encoder did not compile (the reason is above): the model reads text only - "
         f"{ME} --setup --rebuild tries again")
    return False


def qwen_vision_step(a, pc: dict, meta: dict, llama: Path, d: Path, gguf: Path,
                     models: Path | None = None, quant: str = QWEN4) -> dict | None:
    """Step 7: the config's "vision" entry - mantissa-vision with the model's mmproj (in <model folder>/vision) and the
    GGUF's vocabulary - or None (text only, said why).  The server starts the encoder when a request carries a picture;
    the engine places its rows at the <|image_pad|> tokens with their M-RoPE positions (--vision: GENI requests).
    Another Qwen setup's copy is hard-linked."""
    step(7, "images (the vision encoder)")
    if a.no_vision:
        ok("skipped (--no-vision): the model reads text only")
        return None
    m = qwen_vision_model(quant)
    if m is None:
        warn(f"{QWEN_UNSLOTH[quant][1]} names no vision tower: the model reads text only")
        return None
    vd = d / "vision"
    files = [vd / n for n in m["files"]]
    for f in files:
        if models is not None and file_incomplete(m, f):
            link_published(f, m["files"][f.name], m["sha256"][f.name], qwen_places(models, f"vision/{f.name}"))
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "the vision tower", vd, files, m,
                                                                      optional=True):
        warn(f"the vision tower was not downloaded: the model reads text only ({ME} --setup asks again)")
        return None
    for f in files:                                    # (offer_download checked the ones it fetched; these too)
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)                  # else the next run finds it complete and fails here again
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    if not vision_encoder_ready(a, pc, meta, llama):
        return None
    try:                                               # (Gyro's types stop the encoder's llama.cpp: the header alone)
        import vision_vocab
        gguf = vision_vocab.text_model(gguf, vd / Q.QWEN4_VISION_VOCAB)
    except (OSError, ValueError) as e:
        warn(f"the vision encoder's vocabulary file could not be written ({e}): the model reads text only")
        return None
    ok(f"pictures: ON - the vision encoder {VEXE} with {files[0].name} ({m['download_gb']:.1f} GB on the SSD); it "
       "starts only when a picture arrives, no VRAM kept for it")
    return {"exe": str(VEXE), "mmproj": str(files[0]), "model": str(gguf), "gpu": True}


def qwen_dflash2_model() -> dict | None:
    """The DFlash 2 block drafter as offer_download's form (QWEN4_DFLASH2_MANIFEST), or None when it is not there."""
    man = read_json(QWEN4_DFLASH2_MANIFEST)
    if not man.get("files") or not man.get("repo") or not man.get("revision"):
        return None
    return {"about": man.get("about") or "the DFlash 2 block drafter of Qwen4-35B-A3B",
            "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def qwen_dflash2_step(a, pc: dict, models: Path) -> Path | None:
    """The DFlash 2 drafter's folder (<models folder>/QWEN4_DFLASH2_DIR: config.json and model.safetensors, the same
    for every quant), found on the PC as the model is (find_on_pc), else downloaded after a yes (or --yes) like the model; None (said why) when it is skipped, on a layer split (the
    engine drafts with it on one GPU only) or not downloaded - the MTP drafter then drafts."""
    if getattr(a, "no_dflash2", False):
        ok("DFlash 2 drafter: skipped (--no-dflash2): the MTP drafter drafts")
        return None
    if len(pc["gpus"]) > 1:
        ok("DFlash 2 drafter: not on a layer split (it drafts on one GPU): the MTP drafter drafts")
        return None
    m = qwen_dflash2_model()
    if m is None:
        warn(f"{QWEN4_DFLASH2_MANIFEST} is missing: the MTP drafter drafts")
        return None
    dd = models / QWEN4_DFLASH2_DIR
    files = [dd / n for n in m["files"]]
    find_on_pc(a, [(f, m) for f in files])            # (another Mantissa's folder, Hugging Face's cache: used where it is)
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "the DFlash 2 drafter", dd, files, m,
                                                                      addon=True):
        warn(f"the DFlash 2 drafter was not downloaded: the MTP drafter drafts ({ME} --setup asks again)")
        return None
    for f in files:                                    # (offer_download checked the ones it fetched; these too)
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    ok("DFlash 2 drafter: ready" if in_window() else
       f"DFlash 2 drafter: {dd} ({m['download_gb']:.1f} GB) - windows of up to {QWEN4_DFLASH2_SPEC} tokens")
    return dd


def qwen_mtp_model(manifest: Path = QWEN4_MTP_MANIFEST) -> dict | None:
    """Qwen's updated MTP layer (QWEN4_MTP_MANIFEST, or another model's MTP layer) as offer_download's form, or None
    when it is not there."""
    man = read_json(manifest)
    if not man.get("files") or not man.get("repo") or not man.get("revision"):
        return None
    return {"about": man.get("about") or "the MTP layer of Qwen4-35B-A3B",
            "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9, "layer": man.get("layer") or "updated",
            "name": man.get("name")}


def qwen_mtp_step(a, models: Path, model: str = Q.QWEN4_NAME) -> tuple:
    """Qwen's updated MTP layer (<models folder>/QWEN4_MTP_DIR/mtp-Qwen4-35B-A3B-Q8_0.gguf, the same for every quant),
    found on the PC as the model is (find_on_pc), else downloaded after a yes (or --yes) like the model: (the file, the layer's
    date), or (None, None) - said why - when it is skipped (--mtp-from-model) or not downloaded: the MTP drafter is then
    built from the MTP layer in the quant's own shard 1, the one before Qwen's update."""
    if model != Q.QWEN4_NAME:
        return other_mtp_step(a, models, model)
    if getattr(a, "mtp_from_model", False):
        ok("MTP layer: the model's own (--mtp-from-model)")
        return None, None
    m = qwen_mtp_model()
    if m is None:
        warn(f"{QWEN4_MTP_MANIFEST} is missing: the MTP drafter is built from the model's own MTP layer")
        return None, None
    dd = models / QWEN4_MTP_DIR
    files = [dd / n for n in m["files"]]
    find_on_pc(a, [(f, m) for f in files])            # (another Mantissa's folder, Hugging Face's cache: used where it is)
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "Qwen's updated MTP layer", dd, files, m,
                                                                      addon=True):
        warn("Qwen's updated MTP layer was not downloaded: the MTP drafter is built from the model's own, the one "
             f"before ({ME} --setup asks again)")
        return None, None
    for f in files:                                    # (offer_download checked the ones it fetched; these too)
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    ok("MTP layer: Qwen's update of " + m["layer"] if in_window() else
       f"MTP layer: Qwen's update of {m['layer']}: {files[0]} ({m['download_gb']:.1f} GB)")
    return files[0], m["layer"]


def other_mtp_step(a, models: Path, model: str) -> tuple:
    """Another model of the Qwen4 engine's MTP layer (Q.QWEN_MTP_MANIFESTS: Qwen3.8-Flash-Next's, a GGUF of the layer
    alone, for quants that carry none), found on the PC or downloaded after a yes like the model: (the file, None), or
    (None, None) when the model has no such file listed - the drafter is then built from its files' own NextN block."""
    name = Q.QWEN_MTP_MANIFESTS.get(model)
    m = qwen_mtp_model(ROOT / "tools" / "qwen" / name) if name else None
    if m is None:
        return None, None
    dd = models / (m.get("name") or f"{model}-MTP")
    files = [dd / n for n in m["files"]]
    find_on_pc(a, [(f, m) for f in files])
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, f"{model}'s MTP layer", dd, files, m,
                                                                      addon=True):
        fail(f"{model}'s MTP layer was not downloaded: its drafter is built from it", f"run {ME} --setup again")
    for f in files:
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    ok(f"MTP layer: {model}'s" if in_window() else f"MTP layer: {model}'s, {files[0]} ({m['download_gb']:.1f} GB)")
    return files[0], None


def qwen_langfix_step(a, models: Path, old: dict) -> Path | None:
    """The language correction's file (<models folder>/<its name>: QWEN4_LANGFIX_MANIFEST) with --langfix, or when the
    config before had it and --no-langfix is not given: downloaded when it is not there (30 MB, sha256-checked).  None
    otherwise (off by default), or (said why) when it cannot be had - the engine then runs without it.  Never stops the
    setup."""
    want = getattr(a, "langfix", None)
    if want is None:
        want = bool((old.get("env") or {}).get("MANTISSA_LANGFIX"))
    if not want:
        return None
    man = read_json(QWEN4_LANGFIX_MANIFEST)
    if not man.get("url") or not man.get("sha256") or not man.get("name"):
        warn(f"{QWEN4_LANGFIX_MANIFEST} is missing: no language correction")
        return None
    f = models / man["name"]
    if f.exists() and f.stat().st_size == man.get("bytes") and sha256_checked(f, man["sha256"]):
        ok("language correction: ready" if in_window() else f"language correction: {f}")
        return f
    part = f.with_name(f.name + ".part")
    try:
        models.mkdir(parents=True, exist_ok=True)
        say(f"  Downloading {man['about']} ({man['bytes'] / 1e6:.0f} MB, {man['license']}) from {man['source']} ...")
        import urllib.request
        req = urllib.request.Request(man["url"], headers={"User-Agent": "mantissa-setup"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
            shutil.copyfileobj(r, out, 1 << 20)
        if part.stat().st_size != man.get("bytes") or not sha256_ok(part, man["sha256"]):
            part.unlink(missing_ok=True)
            warn("the language correction's file does not match the published one (removed): no language correction "
                 f"({ME} --setup tries again)")
            return None
        os.replace(part, f)
    except OSError as e:
        part.unlink(missing_ok=True)
        warn(f"the language correction could not be downloaded ({e}): no language correction ({ME} --setup tries again)")
        return None
    sha256_checked(f, man["sha256"])                   # (remembered: not read again)
    ok("language correction: ready" if in_window() else f"language correction: {f} downloaded")
    return f


def qwen_ngram_q8_model() -> dict | None:
    """The Q8_0 n-gram table as offer_download's form (QWEN4_NGRAM_Q8_MANIFEST), or None when it is not there."""
    man = read_json(QWEN4_NGRAM_Q8_MANIFEST)
    if not man.get("files") or not man.get("repo") or not man.get("revision"):
        return None
    return {"about": man["about"], "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "hub_names": man.get("hub_names") or {}, "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def qwen_ngram_choice(a, old: dict) -> str:
    """The n-gram table this setup uses (QWEN4_NGRAM_TABLES): --ngram-table's, else the config before's (its
    --ple-gguf the Q8_0 file), else "iq4_nl"."""
    if getattr(a, "ngram_table", None):
        return a.ngram_table
    args = list(old.get("args") or [])
    m = qwen_ngram_q8_model()
    if m and "--ple-gguf" in args[:-1] and Path(args[args.index("--ple-gguf") + 1]).name in m["files"]:
        return "q8_0"
    return "iq4_nl"


def qwen_ngram_step(a, models: Path, shard2: Path, old: dict) -> Path:
    """The n-gram table's file for --ple-gguf: the quant's own shard 2 (IQ4_NL), or with "q8_0" (qwen_ngram_choice)
    unsloth's Q8_0 copy in <models folder>/ngram/, found on the PC or downloaded after a yes like the model.  Back to
    shard 2 (said why) when the Q8_0 one is not had."""
    if qwen_ngram_choice(a, old) != "q8_0":
        return shard2
    m = qwen_ngram_q8_model()
    if m is None:
        warn(f"{QWEN4_NGRAM_Q8_MANIFEST} is missing: the n-gram table stays IQ4_NL")
        return shard2
    dd = models / "ngram"
    files = [dd / n for n in m["files"]]
    find_on_pc(a, [(f, m) for f in files])
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "the Q8_0 n-gram table", dd, files, m,
                                                                      optional=True):
        warn(f"the Q8_0 n-gram table was not downloaded: it stays IQ4_NL ({ME} --setup --ngram-table q8_0 asks again)")
        return shard2
    for f in files:
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    ok("n-gram table: Q8_0" if in_window() else f"n-gram table: {files[0]} (Q8_0, {m['download_gb']:.1f} GB)")
    return files[0]


def qwen4_cache_gib(vram_gib: float) -> float:
    """GiB of experts a GPU with this VRAM caches (the VRAM less QWEN4_ENGINE_VRAM_GIB and the desktop's reserve)."""
    return max(0.0, vram_gib - QWEN4_ENGINE_VRAM_GIB - qwen4_tier(vram_gib)["reserve_mib"] / 1024)


def recommended_qwen_quant(ram_gib: float, vram_gib: float = QWEN4_REF_VRAM_GIB) -> str:
    """The largest quant whose experts, less those the GPU caches beyond an 8 GB one's, fit this RAM with
    QWEN4_RAM_HEADROOM_GIB to spare (16 GB + 32 GB: UD-Q4_K_XL; never one of Q.QWEN4_NOT_RECOMMENDED; when none fits, the smallest: GSQ-RCO IQ3_XXS) - and
    from QWEN4_IQ4_RAM_GIB (a 32 GB PC) never less than UD-IQ4_XS.  On a card under QWEN4_SMALL_VRAM_GIB, whatever the
    RAM: ISTA-DASLab's GSQ-RCO IQ3_XXS (QWEN4_SMALL; 2.0.0, Riccardo's choice: UD-IQ4_XS on 32 GB filled the RAM and
    Windows paged the engine out, see QWEN4_IQ4): measured on the 8 GB laptop with DFlash 2 against UD-IQ4_XS, the same decode (58.7 / 67.7 / 69.9 tok/s on 65 /
    2.2K / 5.5K-token prompts against 56.3 / 68.4 / 68.1; 87.6 on code against 84.4), prompts read 9-15% faster, 3,053
    experts in the cache against 1,780 and about 4 GB more RAM free."""
    room = ram_gib - QWEN4_RAM_HEADROOM_GIB + qwen4_cache_gib(vram_gib) - QWEN4_REF_CACHE_GIB
    best = QWEN_QUANTS[0]
    for key in QWEN_QUANTS:
        if key in Q.QWEN4_NOT_RECOMMENDED:
            continue
        try:
            gib = qwen_entry(key).get("experts_gib")
        except (SystemExit, OSError, KeyError, ValueError):
            continue
        if gib and gib <= room:
            best = key
    iq4 = ram_gib >= QWEN4_IQ4_RAM_GIB and QWEN4_IQ4 in QWEN_UNSLOTH
    if 0 < vram_gib < QWEN4_SMALL_VRAM_GIB:
        if QWEN4_SMALL in QWEN_UNSLOTH:
            return QWEN4_SMALL
        if iq4:
            return QWEN4_IQ4
    if iq4 and QWEN_QUANTS.index(best) < QWEN_QUANTS.index(QWEN4_IQ4):
        return QWEN4_IQ4
    return best


def choose_qwen_quant(a, prev: dict, ram_gib: float | None = None, vram_gib: float = QWEN4_REF_VRAM_GIB) -> str:
    """Which Qwen files: --qwen-quant (or a --model id that names them); else asked - ISTA-DASLab's and unsloth's quants of
    Qwen4-35B-A3B, the one this PC's RAM and VRAM fit best recommended (recommended_qwen_quant), the setup's before the
    default; --yes: the recommended one on a first setup, else the same as before."""
    given = getattr(a, "qwen_quant", None)
    if getattr(a, "qwen_gguf", None):
        return qwen_local(a.qwen_gguf)
    repo = getattr(a, "qwen_repo", None)
    if repo and repo.strip().lower() != Q.QWEN4_HF_REPO.lower():
        return qwen_external(repo, given or ask_another(repo.strip(), QWEN_SHOWN, []))
    if given:
        return qwen_quant_key(given)
    before = str((prev.get("installer") or {}).get("qwen_quant") or "").lower()
    if ram_gib is None:
        return before if before in QWEN_UNSLOTH else QWEN4
    rec = recommended_qwen_quant(ram_gib, vram_gib)
    keys, options = [], []
    for key in QWEN_QUANTS:
        try:
            m = qwen_entry(key)
        except (SystemExit, OSError, KeyError, ValueError):
            continue
        keys.append(key)
        note = "recommended for this PC" if key == rec else ("set up now" if key == before else None)
        gib = f"{m['experts_gib']:.1f} GiB of experts in RAM" if m.get("experts_gib") else ""
        options.append((f"{Q.OTHERS[('qwen', key)].split()[-1]}  {m['download_gb']:.1f} GB", note,
                        f"{gib}; " + str(read_json(QWEN_UNSLOTH[key][1]).get("about") or "")))
    if not keys:
        return QWEN4
    default = keys.index(before) if before in keys else keys.index(rec) if rec in keys else 0
    options.append(("Another file ...", None, "Another of unsloth's files for this model, read from Hugging Face: not "
                                              "tried by Mantissa, its header checked before the download."))
    typed = not in_window() and sys.stdin is not None and sys.stdin.isatty()   # (a name typed: the terminal's setup)
    if typed:
        options.append(("A file of anyone else's ...", None, "A fine-tune or a quant of Qwen4-35B-A3B from another "
                        "Hugging Face repository, or a GGUF on this PC: its header checked first; not measured by "
                        "Mantissa, it may run slower or answer worse."))
    pick = choose("Which quant?", ["The smaller, the faster on a small GPU; the larger, the closer to the full model.",
                                   f"This PC: {ram_gib:.0f} GB of RAM, {vram_gib:.0f} GB of VRAM."],
                  options, default, a.yes)
    if pick < len(keys):
        return keys[pick]
    if pick == len(keys):
        return qwen_another(ask_another(Q.QWEN4_HF_REPO, QWEN_SHOWN, [Q.QWEN4_QUANTS[k] for k in keys]))
    where = typed_answer("A Hugging Face repository (ORG/NAME, e.g. synthetic0x/Qwen4-35B-A3B-Heretic-GGUF) or a GGUF "
                         "file on this PC")
    if Path(where).expanduser().suffix.lower() == ".gguf" or Path(where).expanduser().is_file():
        return qwen_local(where)
    repo = hf_repo_of(where)
    return qwen_external(repo, ask_another(repo, QWEN_SHOWN, []))


def qwen_sync() -> None:
    """QWEN_UNSLOTH, QWEN_QUANTS and QWEN_KEYS with every quant mantissa_quants knows (the files read from Hugging Face
    by a setup here too: Q.qwen4_hf_register)."""
    global QWEN_QUANTS, QWEN_KEYS
    for key, quant in Q.QWEN4_QUANTS.items():          # (a manifest written again: its folder and model as it says)
        QWEN_UNSLOTH[key] = (Q.QWEN4_FOLDERS.get(key, f"Qwen4-35B-A3B-{quant}"),
                             ROOT / "tools" / "qwen" / Q.qwen4_manifest_name(key), Q.qwen_model_id(key))
    QWEN_QUANTS = QWEN_KEYS = tuple(QWEN_UNSLOTH)


def qwen_quant_key(quant: str) -> str:
    """--qwen-quant (or the window's pick) as given -> the setup's key: a key, a listed file by its name (UD-IQ4_XS,
    iq4_xs), else another of unsloth's files (qwen_another: read from Hugging Face, its header checked)."""
    q = str(quant).strip()
    if q.lower() in QWEN_UNSLOTH:
        return q.lower()
    hit = next((k for k, v in Q.QWEN4_QUANTS.items() if quant_named([v], q)), None)
    return hit or qwen_another(q)


def qwen_another(quant: str) -> str:
    """Another of unsloth's Qwen4-35B-A3B files, `quant` as typed: looked up on Hugging Face, its header checked (it
    fails with what is wrong: an expert type the engine has no kernel for, a geometry it refuses), its manifest written
    beside the listed ones (tools/qwen/download_qwen4_35b_hf-<quant>.json: the commit, each file's bytes and sha256,
    the shard that holds the n-gram table, the vision tower of the listed quants) and added to the setup's quants.  Its
    key (qwen4-35b-hf-<quant>)."""
    listed = {v: k for k, v in Q.QWEN4_QUANTS.items()}
    m = hf_another(Q.QWEN4_HF_REPO, QWEN_SHOWN, quant, listed, "mantissa", one_file=False)
    if isinstance(m, str):
        return listed[m]
    hit, names = m["quant"], sorted(m["files"])
    if len(names) < 2:
        fail(f"{QWEN_SHOWN} {hit} is one file: the engine reads the n-gram table from a shard of its own",
             "choose another file")
    base = read_json(QWEN_UNSLOTH[QWEN4][1])
    table_sha = ((base.get("files") or {}).get(base.get("ngram")) or [0, None])[1]
    ngram = next((n for n in names if m["files"][n][1] == table_sha), names[-1])   # (else the last shard: unsloth's)
    hf = m["manifest"]
    man = {"_": f"Qwen4-35B-A3B in unsloth's {hit} GGUF, read by the setup from the Hugging Face API ({hf['repo']} at "
                f"{m['revision']}; each sha256 the file's LFS oid) and its header checked by tools/hf_quant.py: not "
                "tried by Mantissa.  The n-gram table: its last shard, unless one is the listed quants' table.",
           "name": f"Qwen4-35B-A3B-{hit}", "model": "Qwen4-35B-A3B", "quant": hit, "repo": hf["repo"],
           "revision": m["revision"], "folder": m["folder"], "license": base.get("license", "Apache License 2.0"),
           "about": m["about"], "memory_gb": hf.get("memory_gb"), "experts_gib": m.get("experts_gib"),
           "files": m["files"], "ngram": ngram, "vision": base.get("vision"),
           "hf_quant": {"types": m["types"], "checked": time.strftime("%Y-%m-%d")}}
    key = Q.qwen4_hf_key(hit)
    path = ROOT / "tools" / "qwen" / Q.qwen4_manifest_name(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    Q.qwen4_hf_register(path.parent)
    qwen_sync()
    return key


# ------------------------------------------------------------------ anyone else's Qwen4-35B-A3B files
# A fine-tune's GGUF (an abliterated one, synthetic0x's Heretic...) or a quant of one's own: from another Hugging Face
# repository (--qwen-repo, "A file of anyone else's" in the menu) or a GGUF on this PC (--qwen-gguf).  The engine runs
# what its header says it can (tools/hf_quant.py: the architecture, the experts' types, the n-gram table's, the head's
# and the token embedding's, the geometry the Qwen4 engine is built for), the rest is refused before the download.  The
# n-gram table is read from whichever file holds it (one file, or a shard of its own as unsloth's); the vision tower is
# unsloth's (the same tower: a fine-tune of the text model leaves it); the drafters are Qwen's own (MTP) and RadixArk's
# (DFlash 2), trained on Qwen's weights.
EXTERNAL_NOTE = ("Not one of the files Mantissa lists, and not measured by Mantissa: the engine runs it because its "
                 "header says it can, but it may be slower or answer worse than the listed quants, and the drafters "
                 "(MTP, DFlash 2), trained on Qwen's own weights, may guess fewer of a fine-tune's tokens.")


def typed_answer(question: str, flags: str = "--qwen-repo ORG/NAME or --qwen-gguf <file>") -> str:
    """(The terminal's setup) a line typed in answer, or the setup stops (flags: what to run it with instead)."""
    try:
        got = input(f"{question}: ").strip().strip('"')
    except EOFError:
        got = ""
    if not got:
        fail("nothing was given", f"run {ME} --setup again with {flags}")
    return got


def hf_repo_of(text: str) -> str:
    """ORG/NAME from what was typed: the repository itself, or its page's address (https://huggingface.co/ORG/NAME...)."""
    t = text.strip().removeprefix("hf:")
    m = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^/\s]+)/([^/\s?#]+)", t)
    repo = f"{m.group(1)}/{m.group(2)}" if m else t.strip("/")
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", repo):
        fail(f"{text}: not a Hugging Face repository", "give it as ORG/NAME, e.g. synthetic0x/Qwen4-35B-A3B-Heretic-GGUF")
    return repo


def external_problems(c: dict) -> list:
    """What stops the Qwen4 engine on a file of anyone else's (hf_quant's check: its own problems, then the model's)."""
    out = list(c.get("problems") or [])
    if c.get("architecture") != "qwen4exp":
        out.append(f"it is not Qwen4-35B-A3B (its architecture: {c.get('architecture')}); the Qwen4 engine runs qwen4exp")
    elif not c.get("ple_file"):
        out.append("its n-gram table (per_layer_token_embd.weight) is in none of its files")
    return out


def write_external(key: str, man: dict) -> str:
    """A file of anyone else's: its manifest written beside the listed ones (tools/qwen, Q.qwen4_manifest_name) and
    added to the setup's quants.  Its key."""
    path = ROOT / "tools" / "qwen" / Q.qwen4_manifest_name(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    Q.qwen4_hf_register(path.parent)
    qwen_sync()
    return key


def qwen_external(repo: str, quant: str) -> str:
    """A quant of Qwen4-35B-A3B in another Hugging Face repository than unsloth's, `quant` as typed: looked up, its
    header checked (it fails saying what the engine would not run), the note said (EXTERNAL_NOTE), its manifest written
    (key qwen4-35b-hf-<repo>-<quant>).  Its key."""
    import hf_quant
    repo = hf_repo_of(repo)
    say(f"  Looking at {repo}'s {quant} on Hugging Face (its header only) ...")
    try:
        have = repo_quants(repo)
        gated = hf_quant.gated(repo)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{repo} could not be read on Hugging Face ({e})", "check its name and the connection")
    if gated and not hf_quant.token():
        fail(f"{repo} is gated: its files are read with your Hugging Face account once you accept its terms",
             f"accept them at https://huggingface.co/{repo}, then set HF_TOKEN (or run `hf auth login`) and run "
             f"{ME} --setup again")
    hit = quant_named(have, quant)
    if hit is None:
        fail(f"{repo} has no file {quant}", "it has: " + (", ".join(have) or "no GGUF file Mantissa recognises"))
    try:
        m = hf_quant.manifest(repo, hit)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{repo}'s {hit} could not be looked at ({e})", "try again, or choose another file")
    c = m.get("check") or {}
    problems = external_problems(c)
    if problems:
        fail(f"{repo}'s {hit} would not run here: " + "; ".join(problems), "choose another file")
    org, variant = repo.split("/", 1)[0], Q.repo_model(repo)
    key = Q.qwen4_hf_key(hit, repo)
    model = Q.qwen_model_of(c)
    size = sum(v[0] for v in m["files"].values())
    types = sorted(c.get("types") or {})
    ok(f"{repo} {hit}: {size / 1e9:.1f} GB, its header checked - not tried by Mantissa yet")
    warn(EXTERNAL_NOTE)
    base = read_json(QWEN_UNSLOTH[QWEN4][1])
    qwen4 = model == Q.QWEN4_NAME
    # (another model: its folder by its repository - one set up before keeps the folder it has, its files are there)
    folder = f"Qwen4-35B-A3B-{org}-{variant}-{hit}" if qwen4 else \
        Q.QWEN4_FOLDERS.get(key) or f"{org}-{re.sub(r'[-_.]?gguf$', '', repo.split('/', 1)[1], flags=re.I)}-{hit}"
    return write_external(key, {
        "_": f"{model} as {org} publishes it ({repo}, {hit}), read by the setup from the Hugging Face API (at "
             f"{m['revision']}; each sha256 the file's LFS oid) and its header checked by tools/hf_quant.py: not made by "
             "unsloth, not tried by Mantissa.  The n-gram table: the file that holds it.  " +
             ("The vision tower: unsloth's." if qwen4 or model in Q.QWEN_VISION_MANIFESTS else
              "Its own model on the Qwen4 engine: no image encoder."),
        "key": key, "external": True, "publisher": org, "variant": variant,
        "name": folder, "model": model, "quant": hit, "repo": repo,
        "revision": m["revision"], "folder": m.get("folder", ""), **({"gated": True} if gated else {}),
        "about": f"{org}'s {variant} {hit}: experts in " + ", ".join(types) + " - not made by unsloth, not measured by "
                 "Mantissa", "memory_gb": m.get("memory_gb"), "experts_gib": m.get("experts_gib"),
        "files": m["files"], "ngram": c["ple_file"], "vision": base.get("vision") if qwen4 else None,
        **({} if qwen4 else {"shape": {"layers": c.get("layers"), "experts": c.get("experts")},
                             "context_trained": c.get("context_trained")}),
        "hf_quant": {"types": c.get("types"), "named_types": c.get("named_types"), "checked": time.strftime("%Y-%m-%d")}})


def file_sha256(path: Path) -> str:
    """A file's sha256, read once with the setup's bar, and remembered as checked (VERIFIED) for the steps after."""
    import hashlib
    h, st = hashlib.sha256(), path.stat()
    say(f"  reading {path.name}'s sha256 (once) ...")
    tick = bytes_bar(f"reading {path.name}", st.st_size)
    try:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(64 << 20), b""):
                h.update(b)
                tick(len(b))
    finally:
        tick(None)
    book = read_json(path.parent / VERIFIED)
    book[path.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    try:
        (path.parent / VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")
    except OSError:
        pass                                           # (read again next time)
    return h.hexdigest()


def qwen_local(gguf: str) -> str:
    """A Qwen4-35B-A3B GGUF on this PC (its only file, or any of its shards): its header checked (it fails saying what
    the engine would not run), the note said, its files' sha256 read once, its manifest written (key
    qwen4-35b-local-<its name>; "local": its folder, where the pack is written too).  Its key."""
    import hf_quant
    import gguf_inspect as GI
    p = Path(gguf).expanduser()
    if not p.is_file():
        fail(f"{p}: no such file", "give the GGUF file itself (its first shard, when it is split)")
    first = Path(GI.shard_names(str(GI.named_path(p)))[0])
    say(f"  Looking at {first.name} (its header only) ...")
    try:
        c = hf_quant.check_local(first)
    except (OSError, ValueError, SystemExit) as e:
        fail(f"{first.name} could not be read as a GGUF ({e})", "give a GGUF file of Qwen4-35B-A3B")
    problems = external_problems(c)
    if problems:
        fail(f"{first.name} would not run here: " + "; ".join(problems), "choose another file")
    if not os.access(first.parent, os.W_OK):
        fail(f"{first.parent} is not writable: the pack is written next to the GGUF file",
             "move the file to a folder of its own that can be written")
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", first.name, flags=re.IGNORECASE)
    quant = Q.repo_model(stem)                         # (its name past the model's: MyMix-Q4_K_M)
    key = Q.qwen4_local_key(first.name)
    shards = [Path(n) for n in GI.shard_names(str(first))]
    ok(f"{first.name}: {sum(f.stat().st_size for f in shards) / 1e9:.1f} GB, its header checked - not tried by Mantissa")
    warn(EXTERNAL_NOTE)
    base = read_json(QWEN_UNSLOTH[QWEN4][1])
    types = sorted(c.get("types") or {})
    model = Q.qwen_model_of(c)
    qwen4 = model == Q.QWEN4_NAME
    return write_external(key, {
        "_": f"{model} in a GGUF on this PC ({first}), its header checked by tools/hf_quant.py and its sha256 read "
             "by the setup: not made by unsloth, not tried by Mantissa.  " +
             ("The vision tower: unsloth's." if qwen4 or model in Q.QWEN_VISION_MANIFESTS else
              "Its own model on the Qwen4 engine: no image encoder."),
        "key": key, "external": True, "publisher": "local", "variant": "", "local": str(first.parent),
        **({} if qwen4 else {"shape": {"layers": c.get("layers"), "experts": c.get("experts")},
                             "context_trained": c.get("context_trained")}),
        "name": f"local-{stem}", "model": model, "quant": quant, "repo": None, "revision": "local",
        "folder": "", "about": f"a GGUF on this PC: experts in {', '.join(types)} - not measured by Mantissa",
        "memory_gb": round(sum(f.stat().st_size for f in shards) / 1e9), "experts_gib": c.get("experts_gib"),
        "files": {f.name: [f.stat().st_size, file_sha256(f)] for f in shards}, "ngram": c["ple_file"],
        "vision": base.get("vision") if qwen4 else None,
        "hf_quant": {"types": c.get("types"), "named_types": c.get("named_types"), "checked": time.strftime("%Y-%m-%d")}})


def ask_models_dir(models: Path, need_gb: float, sub: str) -> Path:
    """(The setup in Mantissa for Windows' window: tools/setup_web.py) where the models go - the page's folder card,
    typed or picked with Windows' folder dialog, checked for room (need_gb, less what is in <folder>/sub) - instead of
    --models-dir."""
    path = S.UI.folder("Where should the model go?",
                       ["Mantissa downloads the model into a folder of its own inside this one. Use a fast SSD: the "
                        "engine reads the experts from there while it answers."], models, need_gb, sub)
    return Path(path).expanduser().resolve() if path else models


def qwen_extras_gb(a, pc: dict, d: Path, models: Path, quant: str) -> float:
    """GB the setup downloads after the model (the vision tower, the DFlash 2 drafter, Qwen's updated MTP layer), not
    on this PC yet: Mantissa's window asks once for all of it."""
    if not in_window():
        return 0.0
    v = None if getattr(a, "no_vision", False) else qwen_vision_model(quant)
    dm = None if getattr(a, "no_dflash2", False) or len(pc["gpus"]) > 1 else qwen_dflash2_model()
    mh = None if getattr(a, "mtp_from_model", False) else qwen_mtp_model()
    return sum(x["files"][f.name] / 1e9 for x, where in ((v, d / "vision"), (dm, models / QWEN4_DFLASH2_DIR),
                                                         (mh, models / QWEN4_MTP_DIR)) if x
               for f in (where / n for n in x["files"]) if file_incomplete(x, f))


def set_up_qwen(a, prev: dict, pc: dict | None = None, choosing: bool = False) -> Path | None:
    """Qwen4-35B-A3B's steps 1-8: the PC (NVIDIA from V100), the context, the engine (build/mantissa), the files (pinned,
    sha256-checked), the pack and the MTP drafter, the config; then the drafter measured.  pc: check_pc's, when the
    model was chosen (choosing: step 2 is open already)."""
    inst = prev.get("installer") or {}
    prev_args = prev.get("args") or []
    prev_ctx = int(prev_args[prev_args.index("--max-context") + 1]) if "--max-context" in prev_args[:-1] else None
    pc = pc or check_pc(a)                             # 1
    total, _ = mem_gb()
    vram = sum(g["vram_gb"] for g in pc["gpus"])
    card_gib = qwen4_vram_gib(pc["gpus"])
    if card_gib > 0 and ballast_gib(a) > 0:            # (a test: the card as the smaller one it acts as)
        card_gib = max(0.5, card_gib - ballast_gib(a))
        ok(f"MANTISSA_BALLAST_MIB: set up as a {card_gib:.1f} GB card")
    tier = qwen4_tier(card_gib)
    check_small_gpu(a, card_gib)
    if not choosing:
        step(2, "your choices")                        # 2
    quant = choose_qwen_quant(a, prev, total, card_gib if card_gib > 0 else vram)
    m = qwen_entry(quant)
    # (another model of the Qwen4 engine, Qwen3.8-Flash-Next: its own config, drafter and contexts; Qwen4's DFlash 2
    #  drafter, language correction and Q8_0 n-gram table are Qwen4's alone)
    qwen4 = m["model"] == Q.QWEN4_NAME
    if vram + total < m["memory_gb"]:
        warn(f"{vram:.0f} GB of VRAM and {total:.0f} GB of RAM: below the ~{m['memory_gb']:.0f} GB that hold all of its "
             "experts - the engine reads the others from the SSD when they are routed (slower)")
    if m.get("external"):
        ok(f"model: {Q.shown('qwen', quant, m['download_gb']) if qwen4 else m['model'] + ' ' + m['publisher']} - "
           + (f"{m['publisher']}'s GGUF of {m['model']}" if not m.get("local") else "a GGUF on this PC")
           + (f" ({m['license']})" if m.get("license") else ""))
        warn(EXTERNAL_NOTE)
    else:
        ok(f"model: {Q.shown('qwen', quant, m['download_gb'])} - {m['publisher']}'s GGUF of {m['model']}"
           + (f", {m['license']}" if m.get("license") else ""))
    rec = tier["context"]
    card = min(g["vram_gb"] for g in pc["gpus"])
    contexts = [c for c in QWEN4_CONTEXTS if qwen4 or not m.get("context_trained") or c <= m["context_trained"]]
    rec = min(rec, contexts[-1])
    prev_ctx = prev_ctx if qwen4 or prev_ctx is None or prev_ctx <= contexts[-1] else None
    ctx = choose_context(a, prev_ctx, contexts, rec, lambda c: qwen4_kv_text(c, card, quant))
    kv, resident = qwen4_kv(ctx, card, qwen4_fp4(pc["gpus"]))
    ok(f"context: {context_label(ctx) if ctx % 1024 == 0 else ctx} tokens" +
       (" (recommended for this PC's VRAM)" if ctx == rec else "") +
       (f"; its KV cache: {qwen_kv_gb(resident, quant):.1f} GB of VRAM for the latest {resident} tokens, the rest "
        f"{qwen_kv_gb(ctx - resident, quant):.1f} GB of RAM" if resident else
        f"; its KV cache: {qwen_kv_gb(ctx, quant, kv):.1f} GB of VRAM" + (" (4-bit)" if kv in QWEN4_KV_4BIT else "")))
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst["models_dir"]) if inst.get("models_dir") else N.own_models_dirs(ROOT)[0])
    if in_window() and not a.models_dir and not a.model_dir:
        models = ask_models_dir(models, float(m["download_gb"]) + float(m.get("also_gb") or 0) + 3,  # (+ the pack)
                                QWEN_UNSLOTH[quant][0])  # (Mantissa for Windows' window: --models-dir as a question)
    d = qwen_dir(a, models, prev, quant)
    ok(f"model folder: {d}")
    llama = tools_step(a)                              # 3
    meta = build_step(a, pc, llama)                    # 4
    if vram + total >= m["memory_gb"]:                 # (far below it: said above)
        short_of("qwen", float(m["download_gb"]), pc["gpus"], d, m.get("experts_gib"))
    files = qwen_model_step(a, d, quant, models, qwen_extras_gb(a, pc, d, models, quant))   # 5
    while isinstance(files, str):                      # (another quant this PC has, chosen instead)
        quant = a.qwen_quant = files
        m = qwen_entry(quant)
        d = qwen_dir(a, models, prev, quant)
        ok(f"model: {Q.shown('qwen', quant, m['download_gb'])}")
        files = qwen_model_step(a, d, quant, models, qwen_extras_gb(a, pc, d, models, quant))
    if files is None:
        return None
    mtp_gguf, mtp_layer = qwen_mtp_step(a, models, m["model"])
    if mtp_gguf is None and m.get("mtp"):              # (a quant whose manifest names a separate MTP head of its own)
        mtp_gguf = d / m["mtp"]
    pack = qwen_pack_step(a, d, files, llama, mtp_gguf, quant, mtp_layer)   # 6
    dflash2 = qwen_dflash2_step(a, pc, models) if qwen4 else None
    old = read_json(ROOT / f"{Q.config_stem('qwen', quant)}.json")
    langfix = qwen_langfix_step(a, models, old) if qwen4 else None
    ngram = qwen_ngram_step(a, models, d / m["ngram"], old) if qwen4 else d / m["ngram"]
    vision = qwen_vision_step(a, pc, meta, llama, d, files[0], models, quant) \
        if qwen4 or qwen_vision_model(quant) else None   # 7
    # (the Models page's download: the config of the same model kept - Qwen4's, maybe the one running now)
    keep = next((c for c in configs() if config_family(read_json(c)) == "qwen" and
                 (read_json(c).get("model_name") or QWEN4_MODEL_NAME) == QWEN_UNSLOTH[quant][2]), None) \
        if getattr(a, "keep_config", False) else None
    if keep is not None:                               # (the Models page's download: the Qwen4 config, maybe the one
        ok(f"{Q.shown('qwen', quant)}: ready in {d}; {keep.name} stays as it is - "   # running now, is not rewritten;
           "switch to it on the Models page")                                       # the page's Switch points it there)
        return keep
    cfg_path = write_config_qwen(a, pc, meta, pack, files[0], ctx, models, d, vision, quant,
                                 ngram, resident, kv, tier, dflash2, langfix)  # 8
    if "mtp_calibration" not in (read_json(cfg_path).get("installer") or {}) or a.calibrate:
        written = read_json(cfg_path)
        drafts = "--dflash2" in (written.get("args") or [])[:-1]   # (DFlash 2 drafts, or waits beside the MTP)
        both = drafts or bool(written.get("dflash2_off"))
        how = drafting_choice(a, "the DFlash 2 drafter" if drafts else "the MTP drafter", "1-2")
        if how != "measure":
            keep_drafting(cfg_path, how == "on")
        else:
            if S.UI is not None:
                S.UI.step(9, "measuring the drafter" if in_window() else "speed calibration: " +
                          ("the MTP drafter, DFlash 2 or none" if both else "the MTP drafter or none"))
            speed_calibration(cfg_path)
    return cfg_path


def set_up_and_serve(a, prev: dict) -> tuple | None:
    """On the setup's screen: the setup, then Mantissa running on the same screen - its server's output there, Ctrl+C
    stops it.  (The config, the server's exit code or None when it was not started), or None when the model was not
    downloaded."""
    cfg_path = set_up(a, prev)
    if cfg_path is None or a.no_start:
        return cfg_path and (cfg_path, None)
    return cfg_path, serve_on_screen(cfg_path, a)


# ------------------------------------------------------------------------------------------------ main
def mantissa_version() -> str:
    return (HERE / "VERSION").read_text(encoding="utf-8").strip() if (HERE / "VERSION").exists() else "?"


def banner_model(a) -> str:
    """The model the first line names: the config's (--bench, --report, a start: --config, else the most recently
    used), or the one a setup was asked for (--model, --qwen-quant / --inkling-quant / --gemma4-quant); Qwen4-35B-A3B
    where it is the only one this Mantissa runs; else "your model"."""
    family = getattr(a, "family", None) or ("gemma4" if getattr(a, "gemma4_quant", None) else
                                            "ik2" if getattr(a, "inkling_quant", None) else
                                            "qwen" if getattr(a, "qwen_quant", None) else None)
    if family is None and not (getattr(a, "setup", False) or getattr(a, "model", None)):
        cfgs = [a.config] if getattr(a, "config", None) is not None else configs()
        cfg = read_json(cfgs[0]) if cfgs else {}
        family = config_family(cfg) if cfg else None
    if family is None:
        return QWEN_SHOWN if not (IK2_EXE.exists() or GEMMA4_EXE.exists()) else "your model"
    return {"qwen": QWEN_SHOWN, "ik2": INKLING_SHOWN, "gemma4": GEMMA4_SHOWN}.get(family) or \
        MOE_SOURCE.get("file_name") or "your model"


def model_option(a) -> str | None:
    """--model as typed -> what the setup reads (in place): a.qwen_quant the files it names.  The error for a name it
    does not know, or for files --qwen-quant names otherwise; else None."""
    if not a.model:
        return None
    if a.model.strip().lower() in INKLING_IDS or inkling_quant_of(a.model):
        if getattr(a, "qwen_quant", None):
            return f"--model {a.model} is Inkling 2 Mini, but --qwen-quant names Qwen4-35B-A3B's files: give one of them"
        q, given = inkling_quant_of(a.model), getattr(a, "inkling_quant", None)
        if q and given and quant_named([q], given) is None:
            return f"--model {a.model} is {INKLING_SHOWN} {q}, but --inkling-quant says {given}: give one of them"
        if q:
            a.inkling_quant = q
        a.family = "ik2"
        return None
    if a.model.strip().lower() in MISTRAL5_IDS or mistral5_quant_of(a.model):
        if getattr(a, "qwen_quant", None):
            return f"--model {a.model} is {MISTRAL5_SHOWN}, but --qwen-quant names Qwen4-35B-A3B's files: give one of them"
        a.mistral5_quant = mistral5_quant_of(a.model) or MISTRAL5_QUANT
        a.family = "mistral5"
        return None
    if a.model.strip().lower() in GEMMA4_IDS or gemma4_quant_of(a.model):
        if getattr(a, "qwen_quant", None):
            return f"--model {a.model} is {GEMMA4_SHOWN}, but --qwen-quant names Qwen4-35B-A3B's files: give one of them"
        q, given = gemma4_quant_of(a.model), getattr(a, "gemma4_quant", None)
        if q and given and given != q:
            return f"--model {a.model} is {GEMMA4_SHOWN} {q}, but --gemma4-quant says {given}: give one of them"
        if q:
            a.gemma4_quant = q
        a.family = "gemma4"
        return None
    hit = Q.resolve(a.model)
    low = a.model.strip().lower()
    if hit is None and low.startswith("qwen4-35b-") and len(low) > len("qwen4-35b-a3b-"):
        rest = low.removeprefix("qwen4-35b-").removeprefix("a3b-")   # (another of unsloth's files: on Hugging Face)
        hit = ("qwen", next((k for k, v in Q.QWEN4_QUANTS.items() if quant_named([v], rest)), None) or rest.upper())
    if hit is None:
        return f"--model {a.model}: not a model this setup knows - " + ", ".join(QWEN_KEYS)
    _family, key = hit
    given = getattr(a, "qwen_quant", None)
    if key is not None and given and given != key:
        return f"--model {a.model} is {Q.shown('qwen', key)}, but --qwen-quant says {given}: give one of them"
    if key is not None:
        a.qwen_quant = key
    return None


def main() -> int:
    N.alias_env(os.environ)   # (MANTISSA_* settings under the names the code and the engines read, for all it starts)
    stop_signals()            # (SIGTERM / SIGHUP stop it as Ctrl+C does: the server it runs with it)
    from serve.update import utf8_output
    utf8_output()             # (the server zip's, read by another program or from a file)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="store_true", help="set up again instead of starting the installed model")
    ap.add_argument("--check", action="store_true", help="only check this PC and exit")
    ap.add_argument("--no-start", action="store_true", help="set up, but do not start the dashboard")
    ap.add_argument("--keep-config", action="store_true",
                    help="Qwen4-35B-A3B: download and pack another quant, but leave the Qwen4 config as it is (the "
                         "Models page's download: its Switch points the config at the quant)")
    ap.add_argument("--yes", action="store_true",
                    help="take the recommended answers: the drafters' few GB are downloaded, the model itself "
                         "still needs --download-model")
    ap.add_argument("--plain", action="store_true",
                    help="the setup in plain text, the answers typed (not on the setup's own screen)")
    ap.add_argument("--import-model", metavar="PATH", nargs="+",
                    help="use model files downloaded some other way (a download manager, a copy from another PC, a "
                         "Hugging Face cache, Lumo's search): finds the published files in these folders or files by "
                         "size and sha256 (any names, any subfolders; Inkling 2 Mini by name) and uses them where "
                         "they are - linked into the models folder, nothing moved - or copies them with --copy when "
                         "no link can be made (another drive)")
    ap.add_argument("--copy", action="store_true",
                    help="with --import-model: copy files that cannot be linked (another drive); the originals stay")
    ap.add_argument("--no-search", action="store_true",
                    help="the setup does not look on this PC for the model's files before downloading them (it looks "
                         "where Lumo does: Hugging Face's and LM Studio's folders, then every drive, by name and size)")
    ap.add_argument("--gemma4-quant", default=None, metavar="QUANT",
                    help=f"Gemma 4 26B-A4B's file: {', '.join(GEMMA4_QUANTS)} (default {GEMMA4_QUANT}), or any other of "
                         f"{GEMMA4_REPO}'s, its header checked on Hugging Face first; implies --model {GEMMA4_IDS[0]}")
    ap.add_argument("--gemma4-vision", action="store_true",
                    help="Gemma 4: set up its vision tower (unsloth's mmproj-F16.gguf, 1.2 GB) so that it reads "
                         "pictures - the default now (--no-vision: text only)")
    ap.add_argument("--gemma4-repo", metavar="ORG/NAME",
                    help="Gemma 4 26B-A4B's file from another Hugging Face repository than unsloth's (a fine-tune, "
                         "someone's own quants), --gemma4-quant one of its quants (else asked): its header checked "
                         "first. Not measured by Mantissa: it may be slower or answer worse than the listed quants")
    ap.add_argument("--gemma4-gguf", metavar="FILE",
                    help="a Gemma 4 26B-A4B GGUF on this PC (its first shard, when split), used where it is: its header "
                         "checked first. Not measured by Mantissa")
    ap.add_argument("--inkling-quant", default=None, metavar="QUANT",
                    help=f"Inkling 2 Mini's file: {INKLING_QUANT} (the default, the one Mantissa was run on) or any other "
                         f"of {INKLING_REPO}'s, its header checked on Hugging Face first; implies --model {INKLING_IDS[0]}")
    ap.add_argument("--inkling-repo", metavar="ORG/NAME",
                    help="Inkling 2 Mini's file from another Hugging Face repository than unsloth's (a fine-tune, "
                         "someone's own quants), --inkling-quant one of its quants (else asked): its header checked "
                         "first. Not measured by Mantissa: it may be slower or answer worse than the listed quants")
    ap.add_argument("--inkling-gguf", metavar="FILE",
                    help="an Inkling 2 Mini GGUF on this PC, used where it is: its header checked first. Not measured "
                         "by Mantissa")
    ap.add_argument("--add-model", metavar="SOURCE",
                    help="add a model by its address: a Hugging Face repository's file (ORG/NAME:QUANT, or ORG/NAME to "
                         "list them), a GGUF on this PC or a folder of them. Its header is checked first (tools/model_add.py): "
                         "Qwen4-35B-A3B, Gemma 4 and Inkling 2 Mini go through their own setup, another "
                         "mixture-of-experts model the MoE engine composes gets a config of its own (text only, not "
                         "measured by Mantissa), anything else is refused saying what is missing")
    ap.add_argument("--download-model", action="store_true",
                    help="download the model without asking (the commands and the size are still printed)")
    ap.add_argument("--model", metavar="MODEL",
                    help=f"which model (default: {QWEN4}): " + ", ".join(Q.QWEN4_IDS[:2]) +
                         f", {INKLING_IDS[0]} (Inkling 2 Mini, where its engine is there: Mantissa for Windows) or "
                         f"{GEMMA4_IDS[0]} (Gemma 4 26B-A4B, where its engine is there)")
    ap.add_argument("--qwen-quant", metavar="QUANT",
                    help=f"Qwen's files: one of the GGUFs of Qwen4-35B-A3B - qwen4-35b-gsq-iq3_xxs = ISTA-DASLab's "
                         "GSQ-RCO IQ3_XXS (~27 GB with unsloth's n-gram table, the least RAM; the one for a GPU under "
                         "10 GB with less than 32 GB of RAM), qwen4-35b-iq4_xs = UD-IQ4_XS (~32 GB; the one for a GPU "
                         f"under 10 GB from 32 GB of RAM), unsloth's {QWEN4} = UD-Q4_K_S (~34 GB), qwen4-35b-iq3_xxs = "
                         "UD-IQ3_XXS (~29 GB) ... "
                         "qwen4-35b-q4_k_xl = UD-Q4_K_XL (~36 GB); the same as --model <key>.  Not given: asked, the "
                         "one this PC's GPU and RAM fit recommended")
    ap.add_argument("--qwen-repo", metavar="ORG/NAME",
                    help="Qwen4-35B-A3B's files from another Hugging Face repository than unsloth's (a fine-tune, "
                         "someone's own quants), --qwen-quant one of its quants (else asked): its header checked first. "
                         "Not measured by Mantissa: it may be slower or answer worse than the listed quants")
    ap.add_argument("--qwen-gguf", metavar="FILE",
                    help="a Qwen4-35B-A3B GGUF on this PC (its first shard, when split), used where it is: its header "
                         "checked first, the pack written beside it. Not measured by Mantissa")
    ap.add_argument("--model-dir", help="use the model's files you already have: their folder; it must be writable - "
                                        "the pack is written inside it")
    ap.add_argument("--no-vision", action="store_true", help="text only: no image encoder (saves its build and "
                                                             "its files)")
    ap.add_argument("--no-dflash2", action="store_true", help="Qwen4-35B-A3B: the MTP drafter alone, without the "
                                                              "DFlash 2 block drafter (saves its 0.8 GB download)")
    ap.add_argument("--mtp-from-model", action="store_true",
                    help="Qwen4-35B-A3B: build the MTP drafter from the MTP layer in the model's own file (the one before "
                         "Qwen's 2026-12-07 update), without downloading the updated one (2.0 GB)")


    ap.add_argument("--ngram-table", choices=QWEN4_NGRAM_TABLES, help="Qwen4-35B-A3B: the n-gram table, iq4_nl (each "
                                                                      "quant's own, 11.5 GB) or q8_0 (unsloth's, 21.8 GB "
                                                                      "more on disk, closer to the original); default: "
                                                                      "the config before's, else iq4_nl")
    ap.add_argument("--langfix", action=argparse.BooleanOptionalAction, default=None,
                    help="Qwen4-35B-A3B: the language correction, meant to curb Chinese characters and English words "
                         "in answers in other languages (a 30 MB file; off by default, as it measured no gain; "
                         "default: the config before's)")
    ap.add_argument("--models-dir", help="where downloaded models go, each in a folder named after it (default: "
                                         "Mantissa-data/models next to this folder); use a fast NVMe SSD")
    ap.add_argument("--gpu", type=int, help="run on this one GPU (nvidia-smi's numbering)")
    ap.add_argument("--gpus", help=f"split the model's layers across these GPUs (up to {MAX_GPUS}), e.g. 0,1 or "
                                   "0,1,2,3")
    ap.add_argument("--context", type=int, help="context length in tokens (default by the VRAM: 32K up to 6 GB, 64K "
                                                "8-12 GB, 128K from 16 GB; a setup "
                                                 "flag: a start of an installed config keeps its own, see --config)")
    ap.add_argument("--vram-reserve-mib", type=int, metavar="N",
                    help="VRAM in MiB the expert pool leaves free on each GPU for the driver, the desktop and other "
                         "programs, kept in the config")
    ap.add_argument("--port", type=int, help="the dashboard's and the API's port (default 8080)")
    ap.add_argument("--host", help="where the server listens: 127.0.0.1 = this machine only (default), 0.0.0.0 = also "
                                   "other devices on your network (set --api-key too)")
    ap.add_argument("--api-key", help="require this key from API clients and the dashboard")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="an engine setting kept in the config, e.g. MANTISSA_EXPERT_RAM_GB=16 (docs/SETTINGS.md)")
    ap.add_argument("--nvcc", help="the CUDA toolkit's nvcc to build with (default: the newest that fits your GPUs)")
    ap.add_argument("--host-compiler", help="the C++ compiler nvcc uses, e.g. g++-12 (when the default g++ is newer "
                                            "than your CUDA accepts)")
    ap.add_argument("--llama-dir", help="a llama.cpp checkout at the pinned commit, instead of downloading its source")
    ap.add_argument("--rebuild", action="store_true", help="compile the engine again")
    ap.add_argument("--repack", action="store_true", help="build the pack again")
    ap.add_argument("--report", action="store_true", help="write mantissa-report.txt - this PC, the setup and the engine's "
                                                          "speed lines - to attach when you report a problem or a "
                                                          "speed (nothing is sent anywhere)")
    ap.add_argument("--bench", action="store_true", help="a standard speed test of the installed model (a few "
                                                         "minutes, with the server stopped): decode on three questions "
                                                         "and prefill at 2k / 8k tokens; writes mantissa-bench.txt")
    ap.add_argument("--tune-pc", dest="tune_pc", action="store_true",
                    help="at the end of the setup, measure the engine settings that depend on this PC "
                         "(tools/calibrate.py, 5 to 8 minutes) without asking")
    ap.add_argument("--no-tune-pc", dest="no_tune_pc", action="store_true",
                    help="skip the setup's optional tuning for this PC (an earlier one is not applied again either)")
    ap.add_argument("--calibrate", "--speed-calibration", dest="calibrate", action="store_true",
                    help="measure on this PC whether the MTP drafter decodes faster than without it and keep the "
                         "faster, then start the model (with --no-start: only measure)")
    ap.add_argument("--drafting", choices=("measure", "on", "off"),
                    help="the MTP drafter: measure = the speed calibration keeps it only if it is faster on this PC "
                         "(the default with --yes; asked otherwise), on = draft with it, off = without it - both skip "
                         "the measuring.  Gemma 4, and the models on llama.cpp: their drafter is downloaded and on "
                         "unless off")
    ap.add_argument("--no-speed-calibration", action="store_true",
                    help="the same as --drafting on: draft with the drafter without measuring it")
    ap.add_argument("--config", type=Path, help="the installed JSON config to start (its run-mantissa-<model>.sh does), or "
                                              "for --bench or --report (default: most recently used). Starting an "
                                              "installed config uses the settings saved in it: setup flags such as "
                                              "--context or --model are ignored then (only the start's own apply: "
                                              "--port, --host, --api-key, --gpus); add --setup to set up again with "
                                              "them")
    a = ap.parse_args()
    why = model_option(a)
    if why:
        ap.error(why)
    add_model_args(a, ap)                              # (--add-model: the family's own options, or the MoE setup)
    if a.qwen_repo or a.qwen_gguf:                     # (anyone else's Qwen4-35B-A3B files: a setup of the Qwen4 engine)
        if a.qwen_repo and a.qwen_gguf:
            ap.error("--qwen-repo downloads from Hugging Face, --qwen-gguf takes a file on this PC: give one of them")
        if a.qwen_gguf and a.qwen_quant:
            ap.error("--qwen-gguf is the file itself: --qwen-quant names a quant of a repository")
        if getattr(a, "family", None) not in (None, "qwen") or a.inkling_quant or a.gemma4_quant:
            ap.error("--qwen-repo and --qwen-gguf are Qwen4-35B-A3B's files")
        a.family, a.setup = "qwen", True
    any_option_args(a, ap)                             # (anyone else's Gemma 4 / Inkling 2 Mini files)
    if a.vram_reserve_mib is not None and a.vram_reserve_mib < 0:
        ap.error("--vram-reserve-mib takes a number of MiB, 0 or more, e.g. --vram-reserve-mib 2048")
    if a.config is not None and not a.config.is_file():
        ap.error(f"config not found: {a.config}")
    if not WIN and sys.prefix == sys.base_prefix and not os.environ.get("MANTISSA_SH"):
        # started as `python3 mantissa.py`: a system Python takes no pip installs (PEP 668, "externally-managed-
        # environment") - mantissa.sh makes the private .venv and runs this file with its Python
        say("Starting through ./mantissa.sh, which runs it with its own Python environment (.venv) ...")
        sys.stdout.flush()
        os.execve("/bin/sh", ["/bin/sh", str(HERE / "mantissa.sh"), *sys.argv[1:]], dict(os.environ, MANTISSA_SH="1"))
    version = mantissa_version()
    say(f"v{version} - {banner_model(a)} on your own GPU(s).")
    if a.report:
        return report(version, a.config)
    if a.import_model:
        return import_model(a, a.import_model)
    if a.bench:
        have = [a.config] if a.config is not None else configs()
        if not have:
            fail("nothing is set up here yet", f"run {ME} first")
        return bench(have[0], version)

    have = configs() if a.config is None else [a.config.resolve()]   # (--config: that one, no question)
    setting_up = a.setup or a.check or a.model or a.model_dir or a.rebuild or a.repack or a.download_model
    if have and not setting_up and (a.calibrate or not a.no_start):
        pick = have[0]
        # (Mantissa for Windows starts the most recently used one, not loaded: its Models page chooses among them)
        if len(have) > 1 and os.environ.get("MANTISSA_START_UNLOADED") != "1":
            say()
            for i, c in enumerate(have, 1):
                say(f"  {i}) {c.name}")
            pick = have[int(ask("Which one?", [str(i) for i in range(1, len(have) + 1)], "1", a.yes)) - 1]
        if a.calibrate:
            refresh_engine(read_json(pick))            # (the engine it measures is the current one)
            speed_calibration(pick)
            if a.no_start:
                return 0
        return start(pick, a)
    if os.environ.get("MANTISSA_START_UNLOADED") == "1":
        os.environ["MANTISSA_START_UNLOADED"] = "0"    # (the setup chose the model: it loads straight after it)
    if not have and a.calibrate:
        say("Nothing is set up yet: the setup runs first, then the measuring.")
    prev = read_json(have[0]) if have else {}
    if a.check:
        check_pc(a)
        say()
        say(f"This PC can run it. Run {ME} without --check to set it up.")
        return 0
    rc = None                                          # the server's exit code, when it ran on the setup's screen
    if setup_in_window(a):                             # (Mantissa for Windows: in its window, no console)
        import setup_web
        cfg_path = setup_web.run(lambda: set_up(a, prev), version, ROOT / "mantissa-setup.log", ME,
                                 os.environ.get("MANTISSA_APP_READY"), os.environ.get("MANTISSA_APP_TOKEN", ""))
    elif setup_screen(a):
        import setup_tui
        cfg_path, rc = setup_tui.run(lambda: set_up_and_serve(a, prev), version, ROOT / "mantissa-setup.log",
                                     ME) or (None, None)
    else:
        cfg_path = set_up(a, prev)
    if cfg_path is None:                               # the model was not downloaded (what to do next is above)
        return 0
    if rc is not None:
        return after_server(rc, a)
    if a.no_start:
        say()
        say(f"All set. Start it with {ME} (or " + (f"run-{cfg_path.stem}.bat" if WIN else f"./run-{cfg_path.stem}.sh")
            + ").")
        return 0
    return start(cfg_path, a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nstopped.")
        sys.exit(1)

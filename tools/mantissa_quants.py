"""tools/mantissa_quants.py - the models' files by the names users see: the model first, then the files.

    on screen       "Qwen4-35B-A3B · unsloth UD-Q4_K_S"             shown(family, key), config_label(cfg)
    setup ids       --model qwen4-35b                               resolve(name)
    configs         mantissa-qwen4-35b.json                             config_stem(family, key)

Four families: "qwen" (Qwen4-35B-A3B on the `mantissa` engine's Qwen path), "ik2" (Inkling 2 on mantissa-ik2),
"gemma4" (Gemma 4 26B-A4B on mantissa-gemma4) and "moe" (any other mixture-of-experts model mantissa-gemma4 composes from
its blocks, added from a Hugging Face repository or a GGUF on this PC: tools/model_add.py, mantissa.py set_up_moe; its
name is its own, kept in the config's installer record).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FAMILIES = ("qwen", "ik2", "gemma4", "moe", "llama")
MODEL = {"qwen": "Qwen4-35B-A3B", "ik2": "Inkling-2", "gemma4": "Gemma-4-26B-A4B", "moe": "MoE", "llama": "llama.cpp"}
SHOWN = {"qwen": "Qwen4-35B-A3B", "ik2": "Inkling-2", "gemma4": "Gemma-4-26B-A4B", "moe": "MoE model",
         "llama": "llama.cpp model",
         "mistral5": "Mistral-5-Nano"}   # the model's name on screen; its ids stay
SEP = " · "

# Each model's own defaults - what its config gets (the setup, the dashboard's switch to it) and what a config without
# them runs with: its sampling as its developer publishes it (no top-k, min-p or penalties unless they name one) and the
# thinking level a request without one gets.
MODEL_DEFAULTS = {
    # Qwen4-35B-A3B: Qwen/Qwen4-35B-A3B's card, thinking mode - temperature 1.0, top_p 0.95, top_k 20, min_p 0
    # (presence and repetition penalties none); its template's default level, high (low / high / xhigh / off)
    "qwen": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, "high"),
    # Inkling-2 (mantissa-ik2, docs/INKLING2.md): thinkingmachines' card and files name no sampling (no
    # generation_config.json), so plain sampling - temperature 1.0, top_p 1.0; "auto" its template's own effort (0.9)
    "ik2": ({"temperature": 1.0, "top_p": 1.0}, "auto"),
    # Gemma-4-26B-A4B (mantissa-gemma4): Google's card - temperature 1.0, top_p 0.95, top_k 64; its thinking on (its
    # template has no levels: any level is on, "none" off)
    "gemma4": ({"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "high"),
    # any other mixture-of-experts model (mantissa-gemma4): the sampling its GGUF names (general.sampling.*, kept in the
    # config's installer.model_sampling by the setup), else this; "auto" its template's own thinking default
    "moe": ({"temperature": 0.7, "top_p": 0.95}, "auto"),
    # Mistral 5 Nano (mantissa-nemochonk): Mistral's card - temperature 0.7, top_p 0.95; its thinking levels are low /
    # high / max and none turns it off, low the lightest
    "mistral5": ({"temperature": 0.7, "top_p": 0.95}, "low"),
    # a model on llama.cpp: the sampling its GGUF names (as "moe"), else llama.cpp's own defaults
    "llama": ({"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05}, "auto"),
}
# A quant with its own sampling or thinking level, keyed by (family, tier): none today
QUANT_SAMPLING: dict = {}
QUANT_EFFORT: dict = {}


def model_defaults(cfg: dict) -> tuple:
    """(sampling, reasoning_effort): a config's model's own defaults (MODEL_DEFAULTS by its family, the quant's own
    sampling where it has one: QUANT_SAMPLING), copies."""
    key = model_key(cfg)
    sampling, effort = MODEL_DEFAULTS.get(key, MODEL_DEFAULTS["qwen"])
    own = (cfg.get("installer") or {}).get("model_sampling")
    if key in ("moe", "llama") and isinstance(own, dict) and own:   # (its file's own)
        sampling = own
    return dict(QUANT_SAMPLING.get((key, tier_of(cfg)), sampling)), QUANT_EFFORT.get((key, tier_of(cfg)), effort)


def model_key(cfg: dict) -> str:
    """The model a config runs, as MODEL_DEFAULTS and QUANT_SAMPLING are keyed: its family (family_of)."""
    return family_of(cfg)


# The thinking budget (the config's "thinking_budget": tokens, 0 = no limit; the reasoning ends there and the answer
# starts): 0 - no limit, the model thinks as long as it needs - unless a quant names its own (QUANT_THINK_BUDGET, keyed
# by (family, tier)).  Before 2.0.0 it was 32768 (OLD_THINK_BUDGET).
DEFAULT_THINK_BUDGET = 0
OLD_THINK_BUDGET = 32768
QUANT_THINK_BUDGET: dict = {}
THINK_BUDGET_MIN, THINK_BUDGET_MAX = 256, 262144


def tier_of(cfg: dict) -> str:
    """The tier of the quant a config was set up with (installer.quant: a catalog key or a tier)."""
    fam, quant = family_of(cfg), str((cfg.get("installer") or {}).get("quant") or "")
    for f, key, tier, _ in QUANTS:
        if f == fam and quant in (key, tier):
            return tier
    return quant


def default_thinking_budget(cfg: dict) -> int:
    """The thinking budget a config without one runs with: its quant's (QUANT_THINK_BUDGET), else 0 (no limit)."""
    return QUANT_THINK_BUDGET.get((model_key(cfg), tier_of(cfg)), DEFAULT_THINK_BUDGET)


def thinking_budget_for(cfg: dict) -> int | None:
    """The "thinking_budget" a setup or a switch writes into `cfg`, or None for 'leave it as it is'.  A value the user
    set (installer.thinking_budget_set, written by the dashboard's field) or any value but the old default stays; a
    config of a quant with its own default (QUANT_THINK_BUDGET) and none set, or still at the old 32768, gets it."""
    new = default_thinking_budget(cfg)
    if new == DEFAULT_THINK_BUDGET or (cfg.get("installer") or {}).get("thinking_budget_set"):
        return None
    value = cfg.get("thinking_budget")
    return new if value is None or value == OLD_THINK_BUDGET else None


def thinking_budget_is_default(cfg: dict) -> bool:
    """Whether `cfg` runs its model's default thinking budget: none set, or exactly the default
    (default_thinking_budget), and not marked as the user's own (installer.thinking_budget_set: the dashboard's
    field)."""
    if (cfg.get("installer") or {}).get("thinking_budget_set"):
        return False
    value = cfg.get("thinking_budget")
    return value is None or value == default_thinking_budget(cfg)


def check_thinking_budget(value) -> int:
    """A thinking budget from the dashboard: 0 (no limit) or 256..262144 tokens; ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ValueError("the thinking budget must be a whole number of tokens")
    value = int(value)
    if value != 0 and not THINK_BUDGET_MIN <= value <= THINK_BUDGET_MAX:
        raise ValueError(f"the thinking budget is 0 (no limit) or {THINK_BUDGET_MIN} to {THINK_BUDGET_MAX} tokens")
    return value


# Our own quants: (family, the setup's key for it, its tier, its setup id) - none published for these models yet
QUANTS: tuple = ()
# unsloth's UD-Q4_K_S of Qwen4-35B-A3B: the setup ids it is asked for by (the first: the Models page's)
QWEN4_IDS = ("qwen4-35b", "qwen4-35b-a3b", "qwen4-35b-a3b-ud-q4_k_s", "qwen4-35b-ud-q4_k_s", "qwen4")
QWEN4 = "qwen4-35b"
# Qwen4-35B-A3B's GGUFs the setup offers, smallest first: the setup's key (mantissa.QWEN_UNSLOTH) -> the quant.
# ISTA-DASLab's GSQ-RCO IQ3_XXS first (11.3 GiB of experts; the one recommended on a GPU under 10 GB: as fast as
# UD-IQ4_XS on the 8 GB laptop with DFlash 2, prompts read 9-15% faster, 4 GB more RAM free), then AgentionAI's Gyro ones, then unsloth's.
# UD-Q4_K_S keeps its key from before ("qwen4-35b": the installs and configs that name it).  Each key's manifest is
# tools/qwen/download_qwen4_35b_<the key past "qwen4-35b-">.json (qwen4_manifest_name; Lumo reads them by that name).
QWEN4_GSQ = "qwen4-35b-gsq-iq3_xxs"
QWEN4_QUANTS = {QWEN4_GSQ: "GSQ-RCO-IQ3_XXS",
                "qwen4-35b-gyro-m-fast": "Gyro-M-fast", "qwen4-35b-gyro-l-fast": "Gyro-L-fast",
                "qwen4-35b-gyro-m": "Gyro-M", "qwen4-35b-gyro-l": "Gyro-L",
                "qwen4-35b-gsq-iq2_s": "GSQ-RCO-IQ2_S", "qwen4-35b-gsq-q2_k_xl": "GSQ-RCO-Q2_K_XL",
                "qwen4-35b-gsq-q3_k_xxs": "GSQ-RCO-Q3_K_XXS", "qwen4-35b-gsq-iq3_s": "GSQ-RCO-IQ3_S",
                "qwen4-35b-gsq-q3_k": "GSQ-RCO-Q3_K", "qwen4-35b-gsq-q3_k_xl": "GSQ-RCO-Q3_K_XL",
                "qwen4-35b-gsq-q4_k_s": "GSQ-RCO-Q4_K_S",
                "qwen4-35b-iq1_s": "UD-IQ1_S", "qwen4-35b-iq1_m": "UD-IQ1_M",
                "qwen4-35b-iq2_xxs": "UD-IQ2_XXS", "qwen4-35b-iq2_xs": "UD-IQ2_XS", "qwen4-35b-iq2_s": "UD-IQ2_S",
                "qwen4-35b-iq2_m": "UD-IQ2_M",
                "qwen4-35b-q2_k_xl": "UD-Q2_K_XL",
                "qwen4-35b-iq3_xxs": "UD-IQ3_XXS", "qwen4-35b-iq3_s": "UD-IQ3_S", "qwen4-35b-q3_k_xl": "UD-Q3_K_XL",
                "qwen4-35b-iq4_xs": "UD-IQ4_XS", "qwen4-35b-iq4_nl": "UD-IQ4_NL", QWEN4: "UD-Q4_K_S",
                "qwen4-35b-q4_k_m": "UD-Q4_K_M", "qwen4-35b-q4_k_xl": "UD-Q4_K_XL", "qwen4-35b-q5_k_m": "UD-Q5_K_M"}
# offered in the menu (and by --qwen-quant) but never recommended: not measured on a PC yet (UD-Q5_K_M, 2.x: the engine
# runs it on the GPU runner; its speed and RAM on a 16/32 GB PC unmeasured)
# UD-IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ2_M / Q2_K_XL, 2026-12-09: run end to end on the GPU runner's RTX 5060
# 8 GB, 63 GB of RAM (setup, --bench, a chat: 104 / 93 / 80 / 70 / 62 / 55 / 51 tok/s), placed after GSQ-RCO so that it stays the smallest one recommended; their
# answers on a 16/32 GB PC not measured)
# Gyro-M-fast / Gyro-L-fast, 2026-12-27: M writes faster than GSQ-RCO IQ3_XXS on the 8 GB laptop but is further from
# UD-Q4_K_XL on prose (bench/kld.md: 0.223 against 0.120 nats in English, 0.407 against 0.239 in Italian), Riccardo's
# choice: GSQ-RCO stays the recommended one; L's speed and distance not measured
# UD-Q2_K_XL in Dynamic v3.5, 2026-12-29 and 31, on the 8 GB laptop with 32 GB of RAM: closer to UD-Q4_K_XL than GSQ-RCO
# IQ3_XXS (docs/MODELS.md), as fast on Italian questions and about 8% slower on code.  Riccardo's choice: GSQ-RCO stays the
# recommended one, this one is listed with a line on its bits (QWEN4_NOTES)
# GSQ-RCO Q4_K_S, 2026-12-31, there too: 10% slower than IQ3_XXS on Italian questions, 22% on code, 2.5 GiB of RAM free
# against 6.0 on an idle PC and next to none with 3 GiB more of programs open
# the other six GSQ-RCO files and Gyro-M / Gyro-L, 2026-12-28: every type in their headers has a kernel here; none run
QWEN4_NOT_RUN = frozenset({"qwen4-35b-gyro-m", "qwen4-35b-gyro-l", "qwen4-35b-gsq-iq2_s", "qwen4-35b-gsq-q2_k_xl",
                           "qwen4-35b-gsq-q3_k_xxs", "qwen4-35b-gsq-iq3_s", "qwen4-35b-gsq-q3_k", "qwen4-35b-gsq-q3_k_xl"})
QWEN4_NOT_RECOMMENDED = QWEN4_NOT_RUN | {
    "qwen4-35b-gsq-q4_k_s", "qwen4-35b-q5_k_m", "qwen4-35b-iq1_s", "qwen4-35b-iq1_m", "qwen4-35b-iq2_xxs", "qwen4-35b-iq2_xs", "qwen4-35b-iq2_s",
    "qwen4-35b-iq2_m", "qwen4-35b-q2_k_xl", "qwen4-35b-gyro-m-fast", "qwen4-35b-gyro-l-fast"}
# what the Models page says beside a quant whose name misleads: {key: a short fragment}
QWEN4_NOTES = {"qwen4-35b-q2_k_xl": "3-4 bit experts, more precise"}
# who made each quant's files (unsloth unless named here)
QWEN4_MAKERS = {key: "ISTA-DASLab" if quant.startswith("GSQ") else "AgentionAI" for key, quant in QWEN4_QUANTS.items()
                if quant.startswith(("GSQ", "Gyro"))}
# the vocabulary file mantissa-vision opens in place of a quant's own GGUF, in <model folder>/vision, when the GGUF holds
# types its llama.cpp can't read (Gyro's: tools/vision_vocab.py writes it)
QWEN4_VISION_VOCAB = "qwen4-vocab.gguf"
# the other files the setup offers, as shown after the model's name
OTHERS = {("qwen", key): f"{QWEN4_MAKERS.get(key, 'unsloth')} {quant}" for key, quant in QWEN4_QUANTS.items()}
OTHERS.update({("mistral5", q): f"AgentionAI {q}" for q in ("Gyro-S", "Gyro-M")})
MISTRAL5_GSQ = tuple(f"GSQ-RCO-{q}" for q in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"))
OTHERS.update({("mistral5", q): f"ISTA-DASLab {q}" for q in MISTRAL5_GSQ})
OTHERS.update({("ik2", q): f"AgentionAI {q}" for q in ("Gyro-S", "Gyro-M")})
# Any other of unsloth's Qwen4-35B-A3B files, once a setup read it from Hugging Face (mantissa.py qwen_another: its
# header checked, its bytes and sha256 from the API): its manifest written beside the others, as
# tools/qwen/download_qwen4_35b_hf-<quant>.json, and its key qwen4-35b-hf-<quant> (lower case, "UD-" kept: never one of
# the keys above).  Listed after them, never recommended: not measured by Mantissa.
QWEN4_HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_HF_PREFIX = "qwen4-35b-hf-"
QWEN4_MANIFESTS = Path(__file__).resolve().parent / "qwen"
# A Qwen4-35B-A3B file of anyone else's (a fine-tune's, a quant of one's own): from another Hugging Face repository
# (--qwen-repo; its key qwen4-35b-hf-<repo_slug>-<quant>) or a GGUF on this PC (--qwen-gguf; its key
# qwen4-35b-local-<its name>), its header checked as unsloth's others are, its manifest written beside them the same
# way.  Not made by unsloth nor measured by Mantissa: the setup says so (mantissa.py EXTERNAL_NOTE), the Models page
# names who made it.  {key: what users see after the model's name}, and their folders' names
QWEN4_LOCAL_PREFIX = "qwen4-35b-local-"
QWEN4_EXTERNAL: set = set()
QWEN4_FOLDERS: dict = {}
# Another model of the Qwen4 engine's architecture (qwen4exp) added the same way: Qwen3.8-Flash-Next, 48 layers of 512
# experts.  Its own model on the Models page - its config (config_stem), its served name (qwen_model_id), its drafter
# (QWEN_MTP_MANIFESTS), its image encoder (QWEN_VISION_MANIFESTS) - and never a quant of Qwen4-35B-A3B: Qwen4's drafters
# and image encoder are sized for Qwen4.
# What tells them apart is the file's shape (QWEN4_SHAPE); its manifest's "model" names it, its quants by their keys
QWEN4_NAME, QWEN4_ID = "Qwen4-35B-A3B", "qwen4-35b-a3b"
QWEN4_SHAPE = {"layers": 40, "experts": 256}       # (40 decoder layers, 256 routed experts)
QWEN4_MODELS: dict = {}
# its MTP layer where the model's files have none (tools/qwen/<manifest>: a GGUF of the layer alone), by model
QWEN_MTP_MANIFESTS = {"Qwen3.8-Flash-Next": "download_qwen38_mtp.json"}
# its image encoder, the same for every quant (tools/qwen/<manifest>), by model
QWEN_VISION_MANIFESTS = {"Qwen3.8-Flash-Next": "download_qwen38_vision.json"}


# The files of the setup's lists nobody ran with Mantissa yet: the Models page says "Not tested" on them, as on every file
# of tools/quant_list.json, whose headers alone were read
NOT_TESTED = {("mistral5", q) for q in ("UD-Q2_K_XL", "UD-IQ3_XXS", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-Q8_K_XL", "Gyro-M",
                                        "GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_S")} | {("qwen", key) for key in QWEN4_NOT_RUN}
GYRO_LEVEL = {"s": "Q1", "m": "Q2", "l": "Q3"}      # (AgentionAI's sizes, as their own names say them: TQ1_0, TQ2_0, TQ3_0)


def level(quant: str) -> str:
    """The level the Models page lists a quant under, by its name: "Q3" for UD-IQ3_XXS, GSQ-RCO-IQ3_S and TQ3_0, "Q4" for
    MXFP4_MOE, "Q2" for Gyro-M, "BF16"; "" for a name that doesn't say."""
    m = re.search(r"(?:^|[-_ ])(?:[IT]?Q|MXFP|NVFP)(\d)", quant, re.I)
    if m:
        return "Q" + m.group(1)
    m = re.search(r"Gyro-(?:[A-Za-z]+-)?([SML])(?![A-Za-z])", quant, re.I)
    if m:
        return GYRO_LEVEL[m.group(1).lower()]
    m = re.search(r"(?:^|[-_ ])(BF16|F16|F32)$", quant, re.I)
    return m.group(1).upper() if m else ""


# The files of a few publishers whose headers say an engine here runs them, past the setup's own lists: written by
# tools/quant_list.py, shown on the Models page, set up as "Add a model" does
QUANT_LIST = Path(__file__).resolve().parent / "quant_list.json"


def quant_list() -> list:
    """tools/quant_list.json's files: [{"family", "model" (its served name), "shown" (None: the model's own), "repo",
    "quant", "label" (as users see it), "by", "gb", "experts_gib"}]; [] when it can't be read."""
    try:
        return list(json.loads(QUANT_LIST.read_text(encoding="utf-8"))["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def slug(text: str) -> str:
    """`text` as a piece of a key: lower case, every run of other characters than a-z 0-9 _ . one "-"."""
    return re.sub(r"[^a-z0-9_.]+", "-", str(text).lower()).strip("-.") or "x"


def repo_model(repo: str) -> str:
    """What a repository's name says past the model's own: "Heretic" for synthetic0x/Qwen4-35B-A3B-Heretic-GGUF, the
    name itself when it says nothing more."""
    name = repo.split("/", 1)[-1]
    name = re.sub(r"[-_.]?gguf$", "", name, flags=re.IGNORECASE)
    rest = re.sub(r"^(qwen[-_.]?4[-_.]?35b[-_.]?a3b|gemma[-_.]?4[-_.]?26b[-_.]?a4b([-_.]?it)?|inkling[-_.]?2[-_.]?mini)"
                  r"[-_.]?", "", name, flags=re.IGNORECASE)
    return rest or name


def source_of(key: str | None) -> tuple:
    """Where a Gemma 4 or Inkling 2 Mini file comes from, as the setup keeps it (the config's installer.quant): ("local",
    its path) for a GGUF on this PC, ("repo", ORG/NAME, quant) for anyone else's repository ("ORG/NAME:QUANT"), else
    ("unsloth", quant) - unsloth's own files, by their quant's name."""
    k = str(key or "").strip()
    if k.lower().endswith(".gguf"):
        return ("local", k)
    head, sep, tail = k.rpartition(":")
    if sep and tail and re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", head):
        return ("repo", head, tail)
    return ("unsloth", k)


# a quant's name in a GGUF's file name: NemoChonk-Nano-95B-A7B-Preview-IQ2_S.gguf -> IQ2_S, ...-MXFP4_MOE-00001-of-00002.gguf
# -> MXFP4_MOE, ...-Gyro-S.gguf -> Gyro-S, Inkling-2-Mini-UD-Q4_K_XL.gguf -> UD-Q4_K_XL
GGUF_QUANT = re.compile(r"[-_.]((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32)|Gyro-[SML](?:-Fast)?)$", re.I)


def gguf_stem(gguf) -> str:
    """A GGUF's name without its folder, its shard's number and its extension (a Windows path read on any system)."""
    return re.sub(r"(?i)(-\d{5}-of-\d{5})?\.gguf$", "", re.split(r"[\\/]", str(gguf))[-1])


def gguf_quant(gguf) -> str | None:
    m = GGUF_QUANT.search(gguf_stem(gguf))
    return (m.group(1).title() if m.group(1).lower().startswith("gyro") else m.group(1).upper()) if m else None


def local_label(path: str) -> str:
    """A GGUF on this PC beside its model's name: its quant, else the file's name. Never its folder."""
    return gguf_quant(path) or gguf_stem(path)


def source_label(key: str | None) -> str | None:
    """A file of anyone else's as users see it: "synthetic0x Heretic IQ4_XS", "local MyMix.gguf"; None for unsloth's."""
    src = source_of(key)
    if src[0] == "local":
        return "local " + re.split(r"[\\/]", src[1])[-1]
    if src[0] == "repo":
        return f"{src[1].split('/', 1)[0]} {repo_model(src[1])} {src[2]}"
    return None


def repo_slug(repo: str) -> str:
    """A repository in a key: synthetic0x/Qwen4-35B-A3B-Heretic-GGUF -> synthetic0x-heretic."""
    org = repo.split("/", 1)[0] if "/" in repo else ""
    return slug(f"{org}-{repo_model(repo)}" if org else repo_model(repo))


def qwen_model_of(c: dict) -> str:
    """The model a qwen4exp file is, from hf_quant's check of its header: QWEN4_NAME for Qwen4-35B-A3B's shape (or a
    header that does not say), else its own base name (general.basename: "Qwen3.8-Flash-Next")."""
    if all(c.get(k) in (None, n) for k, n in QWEN4_SHAPE.items()):
        return QWEN4_NAME
    return str(c.get("basename") or c.get("name") or f"qwen4exp {c.get('layers')}x{c.get('experts')}")


def qwen_model(key: str | None) -> str:
    """The model a Qwen quant's key is of (its manifest's "model"): QWEN4_NAME unless another."""
    return QWEN4_MODELS.get(str(key or "").lower(), QWEN4_NAME)


def qwen_model_id(key: str | None) -> str:
    """The name a Qwen quant's model is served under (a config's model_name): qwen4-35b-a3b, qwen3.8-flash-next."""
    model = qwen_model(key)
    return QWEN4_ID if model == QWEN4_NAME else slug(model)


def qwen4_hf_key(quant: str, repo: str | None = None) -> str:
    """The setup's key for a file read from Hugging Face: another of unsloth's, qwen4-35b-hf-ud-q6_k; another
    repository's, qwen4-35b-hf-synthetic0x-heretic-iq4_xs."""
    if repo and repo.lower() != QWEN4_HF_REPO.lower():
        return f"{QWEN4_HF_PREFIX}{repo_slug(repo)}-{slug(quant)}"
    return QWEN4_HF_PREFIX + quant.strip().lower()


def qwen4_local_key(name: str) -> str:
    """The setup's key for a GGUF on this PC, by its file's name (the first shard's, without -00001-of-0000N):
    Qwen4-35B-A3B-MyMix-Q4_K_M.gguf -> qwen4-35b-local-mymix-q4_k_m."""
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", name, flags=re.IGNORECASE)
    return QWEN4_LOCAL_PREFIX + slug(repo_model(stem))


def qwen4_hf_register(folder=None) -> list:
    """The manifests of other files a setup read from Hugging Face or this PC (download_qwen4_35b_hf-*.json,
    download_qwen4_35b_local-*.json in tools/qwen) added to QWEN4_QUANTS, OTHERS and QWEN4_NOT_RECOMMENDED - anyone
    else's to QWEN4_EXTERNAL and QWEN4_MAKERS too -, the smallest first: their keys."""
    global QWEN4_NOT_RECOMMENDED
    found = []
    folder = Path(folder or QWEN4_MANIFESTS)
    for p in sorted([*folder.glob("download_qwen4_35b_hf-*.json"), *folder.glob("download_qwen4_35b_local-*.json")]):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            quant, gb = str(m["quant"]), sum(v[0] for v in m["files"].values())
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
        key = "qwen4-35b-" + p.stem[len("download_qwen4_35b_"):]
        if m.get("external") and key == m.get("key"):        # (anyone else's: the key it was written for)
            found.append((gb, key, quant, m))
        elif not m.get("external") and key == qwen4_hf_key(quant):
            found.append((gb, key, quant, m))
    for _, key, quant, m in sorted(found, key=lambda f: (f[0], f[1])):
        QWEN4_QUANTS[key] = quant
        if m.get("external"):
            maker = str(m.get("publisher") or "this PC")
            QWEN4_EXTERNAL.add(key)
            QWEN4_MAKERS[key] = maker
            OTHERS[("qwen", key)] = f"{maker} {m.get('variant') or ''} {quant}".replace("  ", " ")
            if m.get("name"):
                QWEN4_FOLDERS[key] = str(m["name"])
            if m.get("model") and m["model"] != QWEN4_NAME:   # (another model: its quant named without it)
                QWEN4_MODELS[key] = str(m["model"])
                rest = str(m.get("variant") or "")
                rest = rest[len(m["model"]):].strip("-_ ") if rest.lower().startswith(str(m["model"]).lower()) else rest
                OTHERS[("qwen", key)] = f"{maker} {rest} {quant}".replace("  ", " ")
            else:
                QWEN4_MODELS.pop(key, None)
        else:
            OTHERS[("qwen", key)] = f"unsloth {quant}"
    QWEN4_NOT_RECOMMENDED = QWEN4_NOT_RECOMMENDED | {f[1] for f in found}
    return [f[1] for f in sorted(found, key=lambda f: (f[0], f[1]))]


qwen4_hf_register()


# The windows the Qwen4 drafters' tokens are verified in (the engine's --spec: 1 + the drafts a round).  DFlash 2 drafts a
# block of 8 and the engine cuts each window by cost.  The MTP drafter drafts one token after another: at most 1 when it
# was built from the MTP layer in the quants' shard 1, where a second draft held 49% of the time and a third 16% on
# unsloth's bench (and their own guide found depth 3 slower than 2); up to 7 when it was built from the layer Qwen
# updated on 2026-12-07 (tools/qwen/download_qwen4_mtp.json), as many as pay on the text (strata/spec/mtp_window.hpp).
# On the 8 GB laptop, 2026-12-24, medians of 3 in tok/s, up to 7 / up to 4: eight prompts of 300 tokens 92.8 / 92.0 on
# average, basalt-bench's 7,200 tokens of JSON 179 / 159 (bench/drafting-modes.md); in an earlier series up to 2, each likely
# by half, wrote 4% less than up to 4.
QWEN4_DFLASH2_SPEC = 8
QWEN4_MTP_SPEC = 8
QWEN4_MTP_SPEC_BEFORE = 2
QWEN4_AUTO_MTP_SPEC = 3    # Drafting Auto's MTP rounds: what its choice between the drafters was measured with
MTP_SOURCE = "source.json"     # in <pack>/mtp: the file the drafter was built from (tools/mtp_from_gguf.py's input)

# Qwen4-35B-A3B's KV cache: where it goes for a context (the setup's mantissa.qwen4_kv, and the dashboard's Context size
# through serve/models.kv_for_context - so a context changed there gets the KV placement a setup at that size would).
# KV bytes a context token: 10 sparse-attention layers (every 4th of 40) x K and V (2 heads x 256) in INT8 with an FP16
# scale a 64 values, and the indexer's pooled keys
QWEN4_KV_BYTES = 10 * (2 * 2 * 256 + 2 * 2 * 256 // 64 * 2 + 128)
QWEN4_KV_VRAM = 0.03                               # (the share of the VRAM the resident KV cells may take)
# KV bytes a context token in 4 bits (--kv q4_0: K and V rotated, a Q4_0 block of 18 bytes a 32 values; the indexer's
# keys as before). --kv nvfp4 takes the same: an E4M3 scale byte a 16 values instead of an FP16 scale a 32
QWEN4_KV_4BIT = ("q4_0", "nvfp4")
QWEN4_KV_Q4_BYTES = 10 * (2 * 2 * 256 // 32 * 18 + 128)
# (the share of the VRAM a 4-bit KV cache all in VRAM may take: 128K on 8 GB.  Measured there at 120K against INT8
# streamed: decode the same (52.5/49.4 vs 52.0/49.4 tok/s), prompts 9-13% slower (fewer expert slots), the RAM left
# free >= 1 GB instead of 18-75 MB, needle-in-a-haystack 12/12 both with needles at 5-95% of the context)
QWEN4_KV_Q4_VRAM = 0.12


def qwen4_kv_resident(ctx: int, vram: float) -> int | None:
    """Qwen4-35B-A3B: the KV cells a sparse-attention layer keeps in VRAM (--kv-resident; the rest streamed from pinned
    RAM) - the most whose cache takes at most QWEN4_KV_VRAM of the VRAM, in steps of 4096 (8 GB: 20480, measured: 64K
    at 16K's decode rate), or None when the whole context fits that."""
    cells = int(QWEN4_KV_VRAM * vram * 2**30 / QWEN4_KV_BYTES) // 4096 * 4096
    return max(cells, 4096) if ctx > cells else None


def qwen4_kv_window(kv: str, ctx: int, vram: float) -> int | None:
    """The --kv-resident cells for a context in a KV format already chosen, or None to keep all of it in VRAM: a 4-bit
    cache stays in VRAM while it fits QWEN4_KV_Q4_VRAM of it (8 GB: up to 128K), any other while qwen4_kv_resident
    says so.  (2.0.2's dashboard kept the setup's all-in-VRAM flags at any context: on 8 GB, 256K in NVFP4 left the
    expert cache 1390 slots instead of 128K's 2213 - 63 tok/s instead of 89 - and 1M did not start.)"""
    if kv in QWEN4_KV_4BIT and ctx * QWEN4_KV_Q4_BYTES <= QWEN4_KV_Q4_VRAM * vram * 2**30:
        return None
    return qwen4_kv_resident(ctx, vram)


def mtp_source(mtp_dir) -> dict:
    """<pack>/mtp's record of the file its drafter was built from: {"file", "path", "size", "mtime_ns", "tools",
    "layer" (the MTP layer's date when it was the updated one, download_qwen4_mtp.json's "layer"; None: the quant's
    own)}, or {} for a drafter built before 2.0.1."""
    try:
        rec = json.loads((Path(mtp_dir) / MTP_SOURCE).read_text(encoding="utf-8"))
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def qwen4_mtp_spec(mtp_dir) -> int:
    """The windows the MTP drafter in `mtp_dir` drafts in at most (--spec): QWEN4_MTP_SPEC when it was built from Qwen's
    updated MTP layer, else QWEN4_MTP_SPEC_BEFORE."""
    return QWEN4_MTP_SPEC if mtp_dir and mtp_source(mtp_dir).get("layer") else QWEN4_MTP_SPEC_BEFORE


def qwen4_maker(key: str) -> str:
    """Who made a Qwen4 quant's files: "unsloth", "ISTA-DASLab", "AgentionAI"."""
    return QWEN4_MAKERS.get(key, "unsloth")


def qwen4_manifest_name(key: str) -> str:
    """A Qwen4 quant's manifest in tools/qwen: download_qwen4_35b.json for UD-Q4_K_S, else
    download_qwen4_35b_<key past "qwen4-35b-">.json (download_qwen4_35b_iq4_xs.json, download_qwen4_35b_gsq-iq3_xxs.json)."""
    return "download_qwen4_35b.json" if key == QWEN4 else f"download_qwen4_35b_{key[len('qwen4-35b-'):]}.json"


def qwen4_ids(key: str) -> tuple:
    """The setup ids one of Qwen4-35B-A3B's quants is asked for by, its key first ("qwen4-35b-iq3_xxs",
    "qwen4-35b-a3b-ud-iq3_xxs", "qwen4-35b-ud-iq3_xxs"); UD-Q4_K_S's are QWEN4_IDS."""
    if key == QWEN4:
        return QWEN4_IDS
    if key in QWEN4_EXTERNAL:                           # (anyone else's: its key alone - "iq4_xs" is unsloth's)
        return (key,)
    q = QWEN4_QUANTS[key].lower()                       # "ud-iq3_xxs", "gsq-rco-iq3_xxs"
    if key.startswith(QWEN4_HF_PREFIX):                 # (read from Hugging Face: its name, UD- or not)
        bare = q.removeprefix("ud-")
        return tuple(dict.fromkeys((key, f"qwen4-35b-a3b-{q}", f"qwen4-35b-{q}", f"qwen4-35b-a3b-{bare}",
                                    f"qwen4-35b-{bare}")))
    return key, f"qwen4-35b-a3b-{q}", f"qwen4-35b-{q}"


def tier(family: str, key: str | None) -> str | None:
    """One of our quants' tier, or None for any other files."""
    return next((t for f, k, t, _ in QUANTS if f == family and k == key), None)


def setup_id(family: str, key: str | None) -> str | None:
    """One of our quants' setup id, or None."""
    return next((i for f, k, _, i in QUANTS if f == family and k == key), None)


def full_name(family: str, key: str | None) -> str | None:
    """One of our quants' full name, model first, or None."""
    t = tier(family, key)
    return f"{MODEL[family]}-{t}" if t else None


def shown(family: str, key: str | None = None, gb: float | None = None) -> str:
    """The files as users see them, the model's name first: "Qwen4-35B-A3B · unsloth UD-Q4_K_S", with gb "... (21
    GB)"; no key: the model."""
    name = qwen_model(key) if family == "qwen" and key else SHOWN.get(family, family)
    src = source_of(key)
    what = (tier(family, key) or OTHERS.get((family, key)) or
            (local_label(src[1]) if src[0] == "local" else source_label(key)) or
            (f"unsloth {key}" if family in ("gemma4", "mistral5") and key else key))
    return (name + SEP + what if what else name) + (f" ({gb:.0f} GB)" if gb else "")


def config_stem(family: str, key: str | None) -> str | None:
    """A model's config name (mantissa-qwen4-35b), or None where the config keeps the name it was given."""
    if family == "qwen":                               # (another model of the Qwen4 engine: a config of its own)
        return "mantissa-qwen4-35b" if qwen_model(key) == QWEN4_NAME else f"mantissa-{qwen_model_id(key)}"
    return f"mantissa-{setup_id(family, key)}" if setup_id(family, key) else None


def resolve(name: str, downloads=()) -> tuple | None:
    """(family, the setup's key) for a model named on the command line, or None for a name we do not know: a setup id
    or a quant's full name, any case; a download by its name (downloads: the setup's keys); or a model's own name -
    key None."""
    low = (name or "").strip().lower()
    for f, k, _, i in QUANTS:
        if low in (i, full_name(f, k).lower()):
            return f, k
    for k in downloads:
        if low == k.lower():
            return "qwen", k
    for key in QWEN4_QUANTS:
        if low in qwen4_ids(key):
            return "qwen", key
    return None


def family_of(cfg: dict) -> str:
    """"ik2" for an Inkling 2 config (mantissa-ik2), "gemma4" for a Gemma 4 one (mantissa-gemma4), "moe" for another
    mixture-of-experts model set up on mantissa-gemma4 (its installer record says so), "mistral5" for Mistral 5 Nano
    (mantissa-nemochonk), "llama" for one llama.cpp runs, else "qwen" (the `mantissa` engine's Qwen path)."""
    inst = cfg.get("installer") or {}
    exe = Path(str(cfg.get("exe", ""))).name
    if inst.get("family") == "llama" or re.fullmatch(r"(?i)(?:.*[\\/])?llama-server(?:\.exe)?", str(cfg.get("exe", ""))):
        return "llama"                                  # (llama.cpp, the second engine: tools/llamacpp.py)
    if inst.get("family") == "moe":                     # (another mixture-of-experts model on mantissa-gemma4)
        return "moe"
    if inst.get("family") == "gemma4" or exe.startswith("mantissa-gemma4"):
        return "gemma4"
    if inst.get("family") == "ik2" or exe.startswith("mantissa-ik2"):   # (Inkling 2: run by hand so far, no setup)
        return "ik2"
    if inst.get("family") == "mistral5" or _nemochonk(cfg):   # (Mistral 5 Nano, set up or written by hand)
        return "mistral5"
    return "qwen"


def engine_family(family: str) -> str:
    """The family whose engine settings a family's configs take: "moe" runs on Gemma 4's engine (mantissa-gemma4)."""
    return "gemma4" if family == "moe" else family


def moe_label(key: str | None) -> str | None:
    """A MoE model's file after its name: "someone Q4_K_M" (the repository's owner and the quant), a file on
    this PC's quant (local_label); None for a key that names neither."""
    src = source_of(key)
    if src[0] == "repo":
        return f"{src[1].split('/', 1)[0]} {src[2]}"
    if src[0] == "local":
        return local_label(src[1])
    return None


def _nemochonk(cfg: dict) -> bool:
    """A config of mantissa-nemochonk, Mistral 5 Nano's engine."""
    return Path(str(cfg.get("exe", "")).replace("\\", "/")).name.startswith("mantissa-nemochonk")


def config_key(cfg: dict) -> str | None:
    """The setup's key of a config's files, from its installer record; None for a config the setup did not write."""
    inst = cfg.get("installer")
    if not isinstance(inst, dict):
        return None
    if _nemochonk(cfg):
        # (Mistral 5 Nano's engine, which the setup doesn't install: a record the Models page wrote on a save is not a
        # Qwen4 quant, and the page names its GGUF's own)
        return inst.get("quant")
    if family_of(cfg) == "qwen":   # (its keys are lower case: a hand-edited key is the same files and the same name)
        return str(inst.get("qwen_quant") or QWEN4).lower()
    return inst.get("quant")


def config_label(cfg: dict) -> str | None:
    """What a config runs, as users see it ("Qwen4-35B-A3B · unsloth UD-Q4_K_S"), or None for a config the setup did
    not write."""
    if not isinstance(cfg.get("installer"), dict):
        return None
    if _nemochonk(cfg):    # (Mistral 5 Nano: not a Qwen4 quant, so its own name, the config's model_name, as the page writes it)
        return None
    fam, key = family_of(cfg), config_key(cfg)
    if fam in ("moe", "llama"):                         # (its own name, from the setup)
        inst = cfg.get("installer") or {}
        name = str(inst.get("shown") or cfg.get("model_name") or SHOWN[fam])
        what = moe_label(key)
        return name + (SEP + what if what else "")
    if fam == "qwen":                                   # (another model on the Qwen4 engine: its own name)
        inst = cfg.get("installer") or {}
        name = str(inst.get("shown") or qwen_model(key))
        what = tier(fam, key) or OTHERS.get((fam, key)) or source_label(key) or key
        return name + (SEP + what if what else "")
    if fam == "ik2" and "mini" in str(cfg.get("model_name") or "").lower():   # (Inkling 2 Mini, not Inkling 2)
        what = tier(fam, key) or OTHERS.get((fam, key)) or source_label(key) or key
        return "Inkling-2-Mini" + (SEP + what if what else "")
    return shown(fam, key)

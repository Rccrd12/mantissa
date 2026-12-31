"""Downloading models from the Models page and the API (/api/pull).  Nothing here downloads or verifies a file
itself: the download is the setup's own (`mantissa.py --setup --model <id> --download-model --yes --plain --no-start`: curl
with resume, sha256 check, the pack, the config), run as a child process whose output is read for its progress line.
One download at a time."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mantissa_quants as Q  # noqa: E402  (tools/) the quants the setup offers
import pc_fit  # noqa: E402  (tools/) whether a file suits this PC

from serve import models  # noqa: E402
# the setup's progress line: "12.3 / 96.5 GB (13%) · 40 MB/s · 4 files at once"
PROGRESS = re.compile(r"([\d.]+) / ([\d.]+) GB(?: \((\d+)%\))?(?: · ([\d.]+) MB/s)?")
# what the setup does after the bytes are in, as its output says it: its phases ("phase" in Pull.snapshot) - a file's
# sha256 read ("checking <file>: 3.2 / 20.5 GB"), a file copied from elsewhere on the PC ("copying <file>: ..."), the
# pack and the MTP drafter built (tools/iq_pack.py's and tools/mtp_from_gguf.py's "[12/40] ..." lines), the speed
# measured on this PC; anything after a phase ended: "finish"
DOWNLOADING = re.compile(r"^Downloading .+ \.\.\.$")          # (offer_download: a download begins - the model, the vision tower...)
COUNT = re.compile(r"^\[(\d+)/(\d+)\] (.*)")
PACK_START, DRAFTER_START, MEASURE_START = "Building the pack", "The MTP drafter from", "Measuring the speed"


# The files the setup offers: (catalog id - the setup's --model id, family, the setup's key, who made them).  The
# Models page lists them under "Other quants".
# Qwen4-35B-A3B: ISTA-DASLab's GSQ-RCO IQ3_XXS, AgentionAI's Gyro ones, then unsloth's GGUFs, smallest first
# (mantissa_quants.QWEN4_QUANTS; the catalog id is the key)
OTHER = tuple((key, "qwen", key, Q.qwen4_maker(key)) for key in Q.QWEN4_QUANTS)
QWEN_MIN_CC = 70                                     # (mantissa.MIN_CC: V100 on)
# Inkling 2 Mini (unsloth's UD-Q4_K_XL): a model of its own on the Models page, offered where its engine is
# (build/mantissa-ik2: Mantissa for Windows) and a GPU it was compiled for (mantissa.INKLING_MIN_CC: sm_80 on)
INKLING = ("inkling-2-mini", "ik2", "UD-Q4_K_XL", "unsloth")
INKLING_MIN_CC = 80
INKLING_GB = 17.6                                    # (mantissa.INKLING_GB)
INKLING_OTHER = {"inkling-2-mini-gyro-s": ("Gyro-S", 7.73), "inkling-2-mini-iq1_s": ("UD-IQ1_S", 7.76),
                 "inkling-2-mini-iq1_m": ("UD-IQ1_M", 8.02), "inkling-2-mini-gyro-m": ("Gyro-M", 8.44),
                 "inkling-2-mini-iq2_xxs": ("UD-IQ2_XXS", 8.49), "inkling-2-mini-q2_k_xl": ("UD-Q2_K_XL", 9.14),
                 "inkling-2-mini-iq3_xxs": ("UD-IQ3_XXS", 11.66), "inkling-2-mini-q3_k_xl": ("UD-Q3_K_XL", 13.63),
                 "inkling-2-mini-iq4_xs": ("UD-IQ4_XS", 15.73),
                 "inkling-2-mini-q4_k_m": ("UD-Q4_K_M", 16.61)}   # {catalog id: (quant, GB)}: mantissa.INKLING_QUANTS
IK2_EXE = ROOT / "build" / ("mantissa-ik2.exe" if os.name == "nt" else "mantissa-ik2")
# Gemma 4 26B-A4B (unsloth's GGUFs): the same, where mantissa-gemma4 is (build/) and a GPU it runs on
# (mantissa.GEMMA4_MIN_CC: sm_75 on).  Its default file a model of its own, the others under it (mantissa.GEMMA4_QUANTS:
# catalog id = --model id, mantissa.gemma4_id -> GB)
GEMMA4 = ("gemma-4-26b-a4b", "gemma4", "UD-Q4_K_XL", "unsloth")
GEMMA4_MIN_CC = 75
GEMMA4_GB = 17.01                                    # (mantissa.GEMMA4_GB)
GEMMA4_OTHER = {"gemma-4-26b-a4b-iq2_m": ("UD-IQ2_M", 10.01), "gemma-4-26b-a4b-q2_k_xl": ("UD-Q2_K_XL", 10.55),
                "gemma-4-26b-a4b-iq3_xxs": ("UD-IQ3_XXS", 11.42), "gemma-4-26b-a4b-q3_k_xl": ("UD-Q3_K_XL", 12.91),
                "gemma-4-26b-a4b-iq4_xs": ("UD-IQ4_XS", 13.60), "gemma-4-26b-a4b-iq4_nl": ("UD-IQ4_NL", 13.61),
                "gemma-4-26b-a4b-mxfp4_moe": ("MXFP4_MOE", 16.55), "gemma-4-26b-a4b-q4_k_m": ("UD-Q4_K_M", 16.95),
                "gemma-4-26b-a4b-q5_k_xl": ("UD-Q5_K_XL", 21.22),
                "gemma-4-26b-a4b-q6_k": ("UD-Q6_K", 23.17)}   # {catalog id: (quant, GB)}
GEMMA4_EXE = ROOT / "build" / ("mantissa-gemma4.exe" if os.name == "nt" else "mantissa-gemma4")
# Mistral 5 Nano (unsloth's GGUFs, AgentionAI's Gyro ones, ISTA-DASLab's GSQ-RCO ones): where mantissa-nemochonk is (build/) and a GPU it runs on (mantissa.MISTRAL5_MIN_CC);
# its default, Gyro-S, a model of its own, the others under it with the RAM they want (mantissa.MISTRAL5_QUANTS)
MISTRAL5 = ("mistral-5-nano", "mistral5", "Gyro-S", "AgentionAI")
MISTRAL5_MIN_CC = 75
MISTRAL5_BEFORE = {"mistral-5-nano-gyro-s": "mistral-5-nano"}   # (its id up to 2.2.1, when UD-IQ2_XXS was the default)
MISTRAL5_EXTRA_GB = 3.53 + 3.34                      # (its MTP head and its image encoder)
MISTRAL5_GB = 23.21 + MISTRAL5_EXTRA_GB
MISTRAL5_OTHER = {"mistral-5-nano-iq2_xxs": ("UD-IQ2_XXS", 26.76),
                  "mistral-5-nano-q2_k_xl": ("UD-Q2_K_XL", 38.33), "mistral-5-nano-iq3_xxs": ("UD-IQ3_XXS", 41.40),
                  "mistral-5-nano-q3_k_xl": ("UD-Q3_K_XL", 49.91), "mistral-5-nano-q4_k_xl": ("UD-Q4_K_XL", 53.38),
                  "mistral-5-nano-q8_k_xl": ("UD-Q8_K_XL", 58.02),
                  "mistral-5-nano-gyro-m": ("Gyro-M", 27.43),
                  "mistral-5-nano-gsq-rco-iq2_xxs": ("GSQ-RCO-IQ2_XXS", 28.14),
                  "mistral-5-nano-gsq-rco-iq2_xs": ("GSQ-RCO-IQ2_XS", 31.09), "mistral-5-nano-gsq-rco-iq2_s": ("GSQ-RCO-IQ2_S", 34.05),
                  "mistral-5-nano-gsq-rco-iq3_xxs": ("GSQ-RCO-IQ3_XXS", 37.01),
                  "mistral-5-nano-gsq-rco-iq3_s": ("GSQ-RCO-IQ3_S", 39.97)}   # {catalog id: (quant, GB of the model alone)}
MISTRAL5_EXE = ROOT / "build" / ("mantissa-nemochonk.exe" if os.name == "nt" else "mantissa-nemochonk")


# what the setup sets up beside a quant's own file, one copy for every quant of the model: {family: {part: (GB, its place
# in the models folder)}} - the MTP drafter (left out with --drafting off) and the image encoder (--no-vision)
EXTRAS = {"gemma4": {"mtp": (0.46, "gemma-4-26B-A4B-it/mtp-gemma-4-26B-A4B-it.gguf"),
                     "images": (1.19, "gemma-4-26B-A4B-it/vision/mmproj-F16.gguf")},
          "mistral5": {"mtp": (3.53, "NemoChonk-Nano-95B-A7B-Preview/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"),
                       "images": (3.34, "NemoChonk-Nano-95B-A7B-Preview/vision/mmproj-F16.gguf")},
          "ik2": {"images": (0.64, "Inkling-2-Mini/vision/mmproj-F16.gguf")}}
MODEL_GB = {INKLING[0]: INKLING_GB, GEMMA4[0]: GEMMA4_GB, MISTRAL5[0]: 23.21,    # {catalog id: GB of the quant alone}
            **{i: gb for d in (INKLING_OTHER, GEMMA4_OTHER, MISTRAL5_OTHER) for i, (_, gb) in d.items()}}


def _offered(fam: str, key: str, ccs: list) -> bool:
    """Whether the setup offers these files on this PC (mantissa.py's own check: NVIDIA from V100 on; no GPU readable:
    offered, the setup's PC check says)."""
    return max(ccs) >= QWEN_MIN_CC if ccs else True


_gpus_cache: list = []


def _nvidia_gpus() -> list:
    """This PC's NVIDIA GPUs as the setup reads them (setup.gpus), asked once a minute; [] when none is readable."""
    if _gpus_cache and time.time() - _gpus_cache[0] < 60:
        return _gpus_cache[1]
    found = []
    try:
        sys.path.insert(0, str(ROOT))
        import setup as SU                             # (the project's setup.py: nvidia-smi)
        found = [{**g, "arch": int(g["arch"])} for g in SU.gpus() or []]
    except Exception:  # noqa: BLE001 - no NVIDIA tools: the setup's PC check says
        found = []
    _gpus_cache[:] = [time.time(), found]
    return found


def _nvidia_ccs() -> list:
    """This PC's NVIDIA compute capabilities (70 = V100); [] when none is readable."""
    return [g["arch"] for g in _nvidia_gpus()]


def recommended_qwen(cfg: dict | None = None) -> str | None:
    """The Qwen4 quant the setup recommends for this PC (mantissa.recommended_qwen_quant: under 10 GB of VRAM
    ISTA-DASLab's GSQ-RCO IQ3_XXS), by its RAM and the GPUs `cfg` runs on, else its largest; None when they can't be read
    or the card is too small for Qwen4."""
    gpus = _nvidia_gpus()
    own = [g for g in gpus if g["index"] in models.gpus_of(cfg or {})]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import mantissa                                    # (the setup's own rule; nothing runs on import)
        ram, vram = mantissa.mem_gb()[0], mantissa.qwen4_vram_gib(own or sorted(gpus, key=lambda g: g["vram_gb"])[-1:])
        if not ram or not vram or mantissa.qwen4_tier(vram)["small"]:
            return None
        return mantissa.recommended_qwen_quant(ram, vram)
    except (Exception, SystemExit):  # noqa: BLE001 - a nicety: no quant is marked
        return None


def short_of(family: str, gb: float | None, root: Path, cfg: dict | None = None, experts_gib: float | None = None) -> str | None:
    """What to know before downloading a file on this PC (pc_fit.warning): its RAM, the GPUs `cfg` runs on, else its
    largest, and the drive of the models folder; None when it suits, or they can't be read."""
    gpus = [g for g in _nvidia_gpus() if not g.get("unified_memory")]
    own = [g for g in gpus if g["index"] in models.gpus_of(cfg or {})] or sorted(gpus, key=lambda g: g["vram_gb"])[-1:]
    if not own or not (gb or experts_gib):
        return None
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import mantissa
        ram, vram = mantissa.mem_gb()[0], sum(g["vram_gb"] for g in own)
        if pc_fit.warning(family, gb, ram, vram, experts_gib) is None:
            return None
        where = ((cfg or {}).get("installer") or {}).get("models_dir") or next(iter(models.models_dirs(root)), root)
        return pc_fit.warning(family, gb, ram, vram, experts_gib, pc_fit.drive_kind(Path(where)))
    except (Exception, SystemExit):  # noqa: BLE001 - a nicety: the download goes on without it
        return None


def _qwen_experts(ident: str) -> float | None:
    """The GiB of experts of one of the setup's Qwen4 quants, None when its manifest doesn't say."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import mantissa
        return mantissa.qwen_entry(ident).get("experts_gib")
    except (Exception, SystemExit):  # noqa: BLE001
        return None


def catalog(root: Path, cfg: dict | None = None, ccs: list | None = None, other_sizes: dict | None = None,
            setting_up: str | None = None) -> list:
    """The models the setup can download: [{"id" (the setup's --model id), "family", "name" (as users see it), "group"
    ("other": the files the setup offers, by their makers), "by", "note" (a line beside it, or ""), "installed" (a config here runs it),
    "size_gb" (None when the setup tells it at its start), "key" (the setup's own), "choices" (the drafters and images it
    can be set up with, as models.choices says them), "parts" (GB of each: "model", "mtp", "images"), "have" (the parts
    already on this PC), "recommended" (the quant of Qwen4 the setup recommends for this PC)}].  cfg: the running model's config; ccs: the NVIDIA GPUs' compute capabilities (None: read);
    setting_up: the id the download running sets up (not installed until it ends)."""
    have = set()
    for p in models.config_paths(root):
        c = models.read(p)
        if isinstance(c.get("installer"), dict):
            have.add((Q.family_of(c), str(Q.config_key(c))))
    # (another Qwen4 quant downloaded and its pack built: installed too - the Qwen4 config switches to it)
    have |= {("qwen", q["id"]) for q in models.downloaded_quants(root) if q["ready"] and q["id"] != setting_up}
    ccs = _nvidia_ccs() if ccs is None else ccs
    extra = other_sizes if other_sizes is not None else _other_sizes()
    out = [{"id": ident, "family": fam, "name": Q.shown(fam, key),
            "quant": Q.tier(fam, key) or Q.OTHERS.get((fam, key)) or key, "group": "other", "by": by,
            "note": Q.QWEN4_NOTES.get(key, ""), "installed": (fam, key) in have, "size_gb": extra.get(ident)}
           for ident, fam, key, by in OTHER if _offered(fam, key, ccs)]
    if inkling_offered(ccs):
        ident, fam, key, by = INKLING
        out.append({"id": ident, "family": fam, "model": ident, "name": "Inkling 2 Mini", "quant": f"{by} {key}",
                    "group": "model", "by": by, "note": "", "installed": (fam, key) in have, "size_gb": INKLING_GB})
        for oid, (q, gb) in INKLING_OTHER.items():
            label = Q.OTHERS.get((fam, q)) or f"{by} {q}"
            out.append({"id": oid, "family": fam, "name": "Inkling 2 Mini", "quant": label, "group": "other",
                        "by": label.split(" ", 1)[0], "note": "", "installed": (fam, q) in have, "size_gb": gb})
    if gemma4_offered(ccs):
        ident, fam, key, by = GEMMA4
        out.append({"id": ident, "family": fam, "model": ident, "name": "Gemma 4 26B-A4B", "quant": f"{by} {key}",
                    "group": "model", "by": by, "note": "", "installed": (fam, key) in have, "size_gb": GEMMA4_GB})
        for oid, (q, gb) in GEMMA4_OTHER.items():
            out.append({"id": oid, "family": fam, "name": "Gemma 4 26B-A4B", "quant": f"{by} {q}", "group": "other",
                        "by": by, "note": "", "installed": (fam, q) in have, "size_gb": gb})
    if mistral5_offered(ccs):
        ident, fam, key, by = MISTRAL5
        out.append({"id": ident, "family": fam, "model": ident, "name": "Mistral 5 Nano", "quant": f"{by} {key}",
                    "group": "model", "by": by, "note": "", "installed": (fam, key) in have,
                    "size_gb": round(MISTRAL5_GB, 1)})
        for oid, (q, gb) in MISTRAL5_OTHER.items():
            label = Q.OTHERS.get((fam, q)) or f"unsloth {q}"
            out.append({"id": oid, "family": fam, "name": "Mistral 5 Nano", "quant": label, "group": "other",
                        "by": label.split(" ", 1)[0], "note": "", "installed": (fam, q) in have,
                        "size_gb": round(gb + MISTRAL5_EXTRA_GB, 1)})
    here = {fam: _extras_here(root, fam, cfg) for fam in EXTRAS}
    best = recommended_qwen(cfg)
    for c in out:
        c["recommended"] = c["family"] == "qwen" and c["id"] == best
        extras = EXTRAS.get(c["family"], {})
        if c["family"] == "qwen":                      # (its MTP drafter comes in the model's own files)
            c["key"], images = c["id"], _other_images.get(c["id"])
            c["parts"] = {"model": round(c["size_gb"] - (images or 0), 2) if c["size_gb"] else None, "mtp": None,
                          "images": images}
            c["choices"] = {"draft": ["mtp", "none"], "images": images is not None}
        else:
            c["key"] = c["quant"].split(" ", 1)[1]
            c["parts"] = {"model": MODEL_GB[c["id"]], **{k: extras[k][0] if k in extras else None for k in ("mtp", "images")}}
            c["choices"] = {"draft": ["mtp", "none"] if "mtp" in extras else [], "images": "images" in extras}
        c["have"] = here.get(c["family"], [])
        c["model"], c["shown"] = MODEL_ID.get(c["family"], c["id"]), None
        c["tested"] = (c["family"], c["key"]) not in Q.NOT_TESTED
    for c in out + (listed := _listed(out, have, here, ccs)):
        c["level"] = Q.level(c["quant"])
        gib = c.pop("experts_gib", None) or (_qwen_experts(c["id"]) if c["family"] == "qwen" else None)
        c["warn"] = short_of(c["family"], c["parts"]["model"], root, cfg, gib)
    return out + listed


# a model's served name, the same for each of its quants
MODEL_ID = {"qwen": Q.QWEN4_ID, "ik2": INKLING[0], "gemma4": GEMMA4[0], "mistral5": MISTRAL5[0]}
QWEN4_IMAGES_GB = 0.9                                # (its vision tower: a file of anyone else's takes unsloth's; Qwen3.8's too)


def _listed(offered: list, have: set, here: dict, ccs: list) -> list:
    """The catalog's rows for tools/quant_list.json's files that the setup's own lists don't have, on a PC their engine
    runs on.  Their id is their address, ORG/NAME:QUANT: downloading one is adding a model by its address."""
    mine = {(c["family"], c["by"].lower(), Q.slug(Q.QWEN4_QUANTS.get(c["key"], c["key"]))) for c in offered}
    out = []
    for f in Q.quant_list():
        fam, by = f["family"], f["by"]
        runs = _offered(fam, None, ccs) if fam == "qwen" else ccs and not engine_missing(fam, ccs)
        if not runs or (fam, by.lower(), Q.slug(f["label"])) in mine:
            continue
        qwen4, extras = f["model"] == Q.QWEN4_ID, EXTRAS.get(fam, {})
        source = f"{f['repo']}:{f['quant']}"
        key = (Q.qwen4_hf_key(f["quant"], f["repo"]) if fam == "qwen" else
               f["quant"] if f["repo"] == UNSLOTH.get(fam) else source)
        images = QWEN4_IMAGES_GB if qwen4 or f["shown"] in Q.QWEN_VISION_MANIFESTS else extras["images"][0] if "images" in extras else None
        name = f["shown"] or Q.SHOWN.get(fam, f["model"])
        out.append({"id": source, "family": fam, "name": name, "quant": f"{by} {f['label']}", "group": "other", "by": by,
                    "note": "", "installed": (fam, key) in have, "size_gb": round(f["gb"] + (images or 0), 1),
                    "recommended": False, "key": key, "model": f["model"], "shown": f["shown"], "tested": False,
                    "parts": {"model": f["gb"], "mtp": extras["mtp"][0] if "mtp" in extras else None, "images": images},
                    "choices": {"draft": ["mtp", "none"] if fam == "qwen" or "mtp" in extras else [], "images": images is not None},
                    "have": here.get(fam, []), "experts_gib": f.get("experts_gib")})
    return out


UNSLOTH = {"gemma4": "unsloth/gemma-4-26B-A4B-it-GGUF", "ik2": "unsloth/Inkling-2-Mini-GGUF"}   # (their quants' keys: the name alone)


def _extras_here(root: Path, fam: str, cfg: dict | None) -> list:
    """The parts of EXTRAS already whole in the models folder a download would use (setup_command's: the running
    model's; without one, any the setup downloaded into)."""
    own = ((cfg or {}).get("installer") or {}).get("models_dir")
    dirs = [Path(own)] if own else models.models_dirs(root)

    def whole(f: Path, gb: float) -> bool:             # (a download stopped halfway leaves a shorter file)
        try:
            return f.stat().st_size >= gb * 0.98e9
        except OSError:
            return False
    return [part for part, (gb, place) in EXTRAS[fam].items() if any(whole(d / place, gb) for d in dirs)]


def mistral5_offered(ccs: list) -> bool:
    """Whether the setup can set Mistral 5 Nano up here: its engine is there and a GPU it runs on (sm_75 on)."""
    return MISTRAL5_EXE.is_file() and bool(ccs) and max(ccs) >= MISTRAL5_MIN_CC


def gemma4_offered(ccs: list) -> bool:
    """Whether the setup can set Gemma 4 26B-A4B up here: its engine is there and a GPU it runs on (mantissa.py's
    gemma4_gpu: sm_75 on; no GPU readable: not offered)."""
    return GEMMA4_EXE.is_file() and bool(ccs) and max(ccs) >= GEMMA4_MIN_CC


def engine_missing(family: str, ccs: list | None = None) -> str | None:
    """Why another model of this family (tools/model_add.py's verdict) can't be set up here, or None when it can: the
    engine isn't in this Mantissa (a release without it), or this PC's GPU can't run it."""
    if family == "llama":                              # (its engine is downloaded with the first model)
        import llamacpp
        ccs = _nvidia_ccs() if ccs is None else ccs
        return llamacpp.unsupported() or (None if not ccs or max(ccs) >= llamacpp.MIN_CC else "this PC's GPU can't run its engine")
    exe, low = {"ik2": (IK2_EXE, INKLING_MIN_CC), "gemma4": (GEMMA4_EXE, GEMMA4_MIN_CC),
                "moe": (GEMMA4_EXE, GEMMA4_MIN_CC), "mistral5": (MISTRAL5_EXE, MISTRAL5_MIN_CC)}.get(family, (None, 0))
    if exe is None:
        return None
    if not exe.is_file():
        return "this Mantissa doesn't include its engine yet"
    ccs = _nvidia_ccs() if ccs is None else ccs
    return None if not ccs or max(ccs) >= low else "this PC's GPU can't run its engine"


def inkling_offered(ccs: list) -> bool:
    """Whether the setup can set Inkling 2 Mini up here: its engine is there and a GPU it runs on (mantissa.py's
    inkling_gpu: sm_80 on; no GPU readable: not offered, its setup would stop at the PC check)."""
    return IK2_EXE.is_file() and bool(ccs) and max(ccs) >= INKLING_MIN_CC


_other_gb: dict = {}
_other_bytes: dict = {}                                # (the same, in bytes: a download's whole, Pull's total)
_other_images: dict = {}                               # (GB of the vision tower in it, for the quants that have one)


def _other_sizes() -> dict:
    """GB each of OTHER's downloads takes, as the setup's list says them (its manifests, with the vision tower it
    fetches with them); read once - an entry not readable is left out."""
    if _other_gb:
        return _other_gb
    try:
        sys.path.insert(0, str(ROOT))
        import mantissa                                    # (the setup's own tables; nothing runs on import)
    except Exception:  # noqa: BLE001 - a size is a nicety
        return {}
    for ident, _fam, key, _by in OTHER:
        try:
            vision = mantissa.qwen_vision_model(key)
            gb = mantissa.qwen_entry(key)["download_gb"] + (vision["download_gb"] if vision else 0)
            _other_gb[ident] = round(float(gb), 1)
            _other_bytes[ident] = int(round(float(gb) * 1e9))
            if vision:
                _other_images[ident] = round(float(vision["download_gb"]), 2)
        except (Exception, SystemExit):  # noqa: BLE001 - a manifest not readable: no size shown
            continue
    return _other_gb


def picked(options) -> dict:
    """What a download sets up beside the quant, as the page's picker says it: {"draft" (None: the setup's own; "none":
    without its drafter), "images" (False: without its image encoder), "context" (a quant set up again: its own)}."""
    if options is None:
        return {"draft": None, "images": True, "context": None}
    if not isinstance(options, dict) or set(options) - {"draft", "images"}:
        raise ValueError('a download takes the "draft" and "images" options only')
    draft, images = options.get("draft"), options.get("images", True)
    if draft not in (None, "mtp", "none") or not isinstance(images, bool):
        raise ValueError('"draft" is "mtp" or "none", "images" is true or false')
    return {"draft": draft, "images": images, "context": None}


def setup_command(model_id: str, cfg: dict | None, keep_config: bool = False, options: dict | None = None) -> list:
    """The setup run that downloads `model_id` the way this install was set up (its models folder).  keep_config:
    another Qwen4 quant where a Qwen4 config is set up already - the files and their pack only, the config (maybe the
    one running) left as it is: the page's Switch points it at them (models.quant_config).  options: picked()'s."""
    inst, o = (cfg or {}).get("installer") or {}, options or picked(None)
    cmd = [sys.executable, str(ROOT / "mantissa.py"), "--setup", "--model", model_id, "--download-model", "--yes",
           "--plain", "--no-start"] + (["--keep-config"] if keep_config else [])
    if o["draft"] == "none" and not keep_config:
        cmd += ["--drafting", "off"]
    if not o["images"]:
        cmd += ["--no-vision"]
    if o["context"]:
        cmd += ["--context", str(o["context"])]
    if inst.get("models_dir"):
        cmd += ["--models-dir", str(inst["models_dir"])]
    return cmd


def add_command(source: str, cfg: dict | None, keep_config: bool = False, options: dict | None = None,
                drafter: bool = False) -> list:
    """The setup run that adds a model by its address (Add a model: mantissa.py --add-model, tools/model_add.py) - a
    repository's file, ORG/NAME:QUANT, or a GGUF on this PC - the way this install was set up (its models folder).
    keep_config: Qwen4-35B-A3B's files where a Qwen4 config is set up already (setup_command's).  options: picked()'s;
    drafter: with the MTP layer its GGUF leaves out (tools/moe_mtp.py)."""
    inst, o = (cfg or {}).get("installer") or {}, options or picked(None)
    cmd = [sys.executable, str(ROOT / "mantissa.py"), "--setup", "--add-model", source, "--download-model", "--yes",
           "--plain", "--no-start"] + (["--keep-config"] if keep_config else [])
    if o["draft"] == "none" and not keep_config:
        cmd += ["--drafting", "off"]
    elif drafter:
        cmd += ["--drafting", "on"]
    if not o["images"]:
        cmd += ["--no-vision"]
    if inst.get("models_dir"):
        cmd += ["--models-dir", str(inst["models_dir"])]
    return cmd


def end_tree(proc) -> None:
    """End a process and everything it started (the setup's downloads: terminate() alone left its curls writing)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                           timeout=30)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.terminate()                               # (already gone: nothing happens)
    except OSError:
        pass


class Pull:
    """One download: its child process, the last progress and the last lines of the setup's output."""

    def __init__(self, model_id: str, command: list, cwd: Path = ROOT, on_success=None, expected: int = 0):
        self.id = model_id
        self.started = time.time()
        self.state = "starting"                        # starting, downloading, success, error, cancelled
        # what "downloading" is doing: "download" (bytes coming in), then the setup's work on them - "check" (the
        # sha256 read), "copy", "prepare" (the pack and the MTP drafter), "measure" (the speed on this PC), "finish"
        self.phase = None
        self.phase_frac = None                         # (the share of the phase done, when the setup says it)
        self.expected = int(expected or 0)             # (bytes the whole download takes: the catalog's size)
        self.before = 0                                # (bytes of the downloads before this one: the vision tower after the model)
        self.seg_have = self.seg_total = 0             # (the download running now, as the setup counts it)
        self.completed = self.total = 0
        self.speed = None
        self.error = None
        self.log: list = []
        self.on_success = on_success                   # (called once the setup ended well)
        self._lock = threading.Lock()
        # (a group of its own: Cancel ends the setup and the downloads it runs - curl, several at once - together)
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)} \
            if os.name == "nt" else {"start_new_session": True}
        self.proc = subprocess.Popen(command, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}, **group)
        threading.Thread(target=self._read, daemon=True).start()

    def _line(self, text: str):
        text = text.strip()
        if not text:
            return
        m = PROGRESS.search(text)
        with self._lock:
            if self.state == "cancelled":
                return
            if m and not text.startswith(("checking ", "copying ")):
                self.state, self.phase, self.phase_frac = "downloading", "download", None
                self.seg_have, self.seg_total = int(float(m.group(1)) * 1e9), int(float(m.group(2)) * 1e9)
                self.completed = self.before + self.seg_have
                self.total = max(self.expected, self.before + self.seg_total)
                self.speed = float(m.group(4)) * 1e6 if m.group(4) else None
                return
            if m:                                      # (a file's sha256 read, or a file copied: a phase of its own)
                self.state, self.phase = "downloading", "check" if text.startswith("checking ") else "copy"
                self.phase_frac = min(1.0, float(m.group(1)) / max(1e-9, float(m.group(2))))
                self.speed = None
                return
            self.log = (self.log + [text])[-40:]
            c = COUNT.match(text)
            if DOWNLOADING.match(text):                # (another download after one: the totals carry on from it)
                if self.seg_total:
                    self.before += self.seg_total
                self.seg_have = self.seg_total = 0
                self._phase("download", None)
            elif text.startswith(PACK_START):
                self._phase("prepare", 0.0)
            elif text.startswith(DRAFTER_START):
                self._phase("prepare", 0.5)
            elif text.startswith(MEASURE_START):
                self._phase("measure", None)
            elif c and self.phase == "prepare":        # (the pack: the first half; the drafter: the second)
                share = int(c.group(1)) / max(1, int(c.group(2)))
                self._phase("prepare", (0.5 if "drafter" in c.group(3) else 0.0) + share / 2)
            elif self.phase in ("download", "check", "copy", "prepare") and self._phase_done():
                self._phase("finish", None)            # (a phase ended, what comes next not told yet)

    def _phase(self, phase: str, frac):
        self.state, self.phase, self.phase_frac, self.speed = "downloading", phase, frac, None

    def _phase_done(self) -> bool:
        if self.phase == "download":
            return self.seg_total > 0 and self.seg_have >= self.seg_total
        return self.phase_frac is not None and self.phase_frac >= 1.0

    def _read(self):
        buf = b""
        while True:
            b = self.proc.stdout.read(1)               # (the setup rewrites its progress line with \r)
            if not b:
                break
            if b in (b"\r", b"\n"):
                self._line(buf.decode("utf-8", "replace"))
                buf = b""
            else:
                buf += b
        self._line(buf.decode("utf-8", "replace"))
        rc = self.proc.wait()
        with self._lock:
            if self.state == "cancelled":
                return
            if rc == 0:
                self.state = "success"
                if self.on_success is not None:
                    try:
                        self.on_success()
                    except OSError:
                        pass
            else:
                self.state = "error"
                self.error = next((ln for ln in reversed(self.log) if ln.strip()), f"the setup stopped (code {rc})")

    def cancel(self):
        with self._lock:
            if self.state in ("success", "error", "cancelled"):
                return
            self.state = "cancelled"
        end_tree(self.proc)

    def snapshot(self) -> dict:
        with self._lock:
            pct = int(100 * self.completed / self.total) if self.total else None
            return {"model": self.id, "state": self.state, "completed": self.completed, "total": self.total,
                    "percent": pct, "bytes_per_s": self.speed, "error": self.error, "started": self.started,
                    "phase": self.phase,
                    "phase_percent": None if self.phase_frac is None else int(100 * self.phase_frac),
                    "message": self.log[-1] if self.log else "", "log": list(self.log[-12:])}

    def active(self) -> bool:
        return self.state in ("starting", "downloading")


class Puller:
    """The server's one download slot."""

    def __init__(self, root: Path, command=None, add=None):
        self.root = Path(root)
        self.command = command                         # tests: a function (model_id, cfg) -> argv
        self.add = add                                 # ... and (source, cfg, keep_config) -> argv, for start_add
        self.current: Pull | None = None
        self._lock = threading.Lock()

    def _keep_order(self):
        """What keeps the model used last the one a start picks (the setup's new config would be the newest file)."""
        newest = max(models.config_paths(self.root), key=lambda p: p.stat().st_mtime, default=None)
        stamp = newest.stat().st_mtime if newest is not None else None

        def keep_order():
            if newest is not None and newest.is_file():
                os.utime(newest, (time.time(), max(time.time(), stamp)))
        return keep_order

    def start_add(self, source: str, family: str, cfg: dict | None, size_gb=None, options=None) -> Pull:
        """Add a model by its address (tools/model_add.py's verdict: its source and family): the setup run as
        add_command, with the drafter and images picked (picked()), one download at a time.  Its id in the snapshot is the
        source."""
        options = picked(options)
        with self._lock:
            if self.current is not None and self.current.active():
                raise ValueError(f"{self.current.id} is downloading; wait for it or cancel it")
            keep = family == "qwen" and any(models.family(models.read(p)) == "qwen"
                                            for p in models.config_paths(self.root))
            more = {"drafter": True} if family == "moe" and options["draft"] == "mtp" else {}
            cmd = (self.add or add_command)(source, cfg, keep, options, **more)
            self.current = Pull(source, cmd, on_success=self._keep_order(),
                                expected=int(float(size_gb or 0) * 1e9))
            return self.current

    def start(self, ident: str, cfg: dict | None, options=None) -> Pull:
        """The download of a model of the catalog, with the drafter and images picked for it (picked()).  One installed
        already without one of them: its setup again, with the context it has."""
        options = picked(options)
        ident = str(ident or "").strip().lower()
        ident = ident.removesuffix(":latest")
        ident = MISTRAL5_BEFORE.get(ident, ident)
        entry = next((c for c in catalog(self.root, cfg, other_sizes={}) if c["id"] == ident), None)
        if entry is None:
            raise ValueError(f"{ident!r} is not in Mantissa's catalog (GET /api/catalog lists the ids)")
        with self._lock:
            if self.current is not None and self.current.active():
                raise ValueError(f"{self.current.id} is downloading; wait for it or cancel it")
            fam = entry["family"]
            configs = models.config_paths(self.root)
            keep = fam == "qwen" and any(models.family(models.read(p)) == "qwen" for p in configs)
            again = next((c for c in map(models.read, configs) if entry["installed"] and fam in EXTRAS and
                          (models.family(c), Q.config_key(c)) == (fam, entry["key"])), None)
            if again is not None:
                options["context"] = models.settings_of(again)["context"]
            # the model used last stays the one a start picks (the setup's new config would be the newest file)
            newest = max(configs, key=lambda p: p.stat().st_mtime, default=None)
            stamp = newest.stat().st_mtime if newest is not None else None

            def keep_order():
                if newest is not None and newest.is_file():
                    os.utime(newest, (time.time(), max(time.time(), stamp)))
            fn = self.command or setup_command
            import inspect
            takes = inspect.signature(fn).parameters   # (a test's command may take the id and config alone)
            cmd = fn(ident, cfg, **{k: v for k, v in (("keep_config", keep), ("options", options)) if k in takes})
            # (the whole download's size as the page says it: the quant's files and the parts picked with it that are
            #  not on this PC yet)
            if fam == "qwen":
                expected = _other_bytes.get(ident, 0) if _other_sizes() else 0
                expected -= 0 if options["images"] else int(_other_images.get(ident, 0) * 1e9)
            else:
                want = {"mtp": options["draft"] != "none", "images": options["images"]}
                gb = 0 if again is not None else entry["parts"]["model"]
                gb += sum(EXTRAS[fam][part][0] for part in EXTRAS.get(fam, {}) if want[part] and part not in entry["have"])
                expected = int(gb * 1e9)
            self.current = Pull(ident, cmd, on_success=keep_order, expected=expected)
            return self.current

    def snapshot(self) -> dict | None:
        return self.current.snapshot() if self.current is not None else None

    def busy(self) -> bool:
        return self.current is not None and self.current.active()

    def cancel(self) -> bool:
        if self.busy():
            self.current.cancel()
            return True
        return False


def ndjson_events(pull: Pull, poll: float = 1.0):
    """The /api/pull stream for `pull`: {"status": ...} lines, with total / completed while it downloads, then
    "success" (or an {"error": ...} line)."""
    yield {"status": "pulling " + pull.id}
    last = None
    while True:
        s = pull.snapshot()
        if s["state"] == "downloading" and s["total"]:
            ev = {"status": f"downloading {pull.id}", "digest": pull.id, "total": s["total"], "completed": s["completed"]}
        elif s["state"] in ("starting", "downloading"):
            ev = {"status": s["message"] or "preparing"}
        elif s["state"] == "success":
            if s["total"]:                              # (a fast one finishes between two polls: the full bar anyway)
                yield {"status": f"downloading {pull.id}", "digest": pull.id, "total": s["total"], "completed": s["total"]}
            yield {"status": "verifying sha256 digest"}
            yield {"status": "success"}
            return
        else:
            yield {"error": s["error"] or s["state"]}
            return
        if ev != last:
            yield ev
            last = ev
        time.sleep(poll)

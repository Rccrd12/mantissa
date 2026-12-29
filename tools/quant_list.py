"""tools/quant_list.py - tools/quant_list.json: the quants on Hugging Face that Mantissa's own engines run, past the ones the
setup lists by itself.  The Models page shows them, by level, and sets one up as Add a model does.

    python tools/quant_list.py            # read the repositories again and write the file (some minutes)
    python tools/quant_list.py --check    # the same, and only say what changed

Only a few publishers' repositories (REPOS), and of each file its header alone (hf_quant.check: some 13 MB, never
the weights): a file is listed when an engine reads every type in it and the setup can set it up.  Nothing here says how
fast or how good a file is: the page marks them "not tested".
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_quant  # noqa: E402
import mantissa_quants as Q  # noqa: E402
import model_add  # noqa: E402

# {a model's served name: (its family, the name shown (None: the family's), its publishers' repositories)}
REPOS = {
    # (ISTA-DASLab's GSQ-RCO and AgentionAI's Gyro ones have no n-gram table: they are in the setup's list, with unsloth's)
    "qwen4-35b-a3b": ("qwen", None, ("unsloth/Qwen4-35B-A3B-GGUF", "agentionai/Qwen4-35B-A3B-AP-GGUF")),
    "qwen3.8-flash-next": ("qwen", "Qwen3.8-Flash-Next", (
        "unsloth/Qwen3.8-Flash-Next-GGUF", "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "agentionai/Qwen3.8-Flash-Next-Gyro-GGUF",
        "agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF", "agentionai/Qwen3.8-Flash-Next-AP-GGUF")),
    "inkling-2-mini": ("ik2", None, ("unsloth/Inkling-2-Mini-GGUF", "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
                                     "agentionai/Inkling-2-Mini-Gyro-GGUF", "agentionai/Inkling-2-Mini-AP-GGUF")),
    "gemma-4-26b-a4b": ("gemma4", None, ("unsloth/gemma-4-26B-A4B-it-GGUF", "unsloth/gemma-4-26B-A4B-it-qat-GGUF")),
}
MAKERS = {"agentionai": "AgentionAI"}                  # (a publisher as the page writes it; else its name on Hugging Face)
CHUNK = 13 << 20                                       # a request's bytes: Hugging Face counts the requests, and most headers
#                                                        fit one of these


def maker(repo: str) -> str:
    org = repo.split("/", 1)[0]
    return MAKERS.get(org, org)


def label(repo: str, quant: str, model: str) -> str:
    """A file as the page names it beside its maker: "UD-Q6_K" (unsloth's), "GSQ-RCO-IQ3_S", "Gyro-Coder-TQ2_0"."""
    name = re.sub(r"[-_.]?gguf$", "", repo.split("/", 1)[1], flags=re.I)
    rest = re.sub(r"^" + r"[-_.]?".join(re.split(r"[-_.]", model)) + r"(-it)?[-_.]?", "", name, flags=re.I)
    return f"{rest}-{quant}" if rest else quant


def runs(c: dict, family: str, files: int) -> bool:
    """Whether the setup would take the file: an engine runs it, it is a whole model, and Qwen's has its n-gram table."""
    r = model_add.own_route(c, files)
    return bool(r["ok"] and r["family"] == family and c.get("experts_gib") and (family != "qwen" or c.get("ple_file")))


def polite(req, tries: int = 12):
    """hf_quant.urlopen, waiting as long as Hugging Face says when it answers 429 (each request of a header by itself: what
    was read of it stays)."""
    for n in range(tries):
        try:
            return hf_quant.urlopen(req)
        except urllib.error.HTTPError as e:
            if e.code != 429 or n == tries - 1:
                raise
            wait = re.search(r"\d+", e.headers.get("Retry-After") or "") or re.search(r"(?<=t=)\d+", e.headers.get("RateLimit") or "")
            time.sleep(min(int(wait.group()) if wait else 60, 310) + 1)


def read(say=print) -> list:
    """Every listed file: quant_list.json's "files", by model and size."""
    out = []
    for model, (family, shown, repos) in REPOS.items():
        rows, seen = [], set()
        for repo in repos:
            sha = hf_quant.commit(repo, opener=polite)
            for quant, fs in hf_quant.quants(hf_quant.tree(repo, sha, polite), repo).items():
                same = tuple(f["sha256"] for f in fs)
                if all(same) and same in seen:           # (the same file in two repositories: the first is enough)
                    continue
                seen.add(same)
                c = hf_quant.check(repo, sha, fs[0]["path"], polite, CHUNK)
                ok = runs(c, family, len(fs))
                say(f"{repo} {quant}: {'runs' if ok else 'left out: ' + ('; '.join(c['problems']) or 'not a whole model')}")
                if ok:
                    rows.append(entry(model, family, shown, repo, quant, sum(f["size"] for f in fs), c["experts_gib"]))
        out += sorted(rows, key=lambda r: (r["gb"], r["repo"], r["quant"]))
    return out


def entry(model: str, family: str, shown: str | None, repo: str, quant: str, size: int, experts_gib: float) -> dict:
    return {"family": family, "model": model, "shown": shown, "repo": repo, "quant": quant, "by": maker(repo),
            "label": label(repo, quant, model), "gb": round(size / 1e9, 2), "experts_gib": experts_gib}


def text(files: list) -> str:
    """The file's text, a line a quant."""
    return ('{"_": "Written by tools/quant_list.py: headers read on Hugging Face, none of these files run.",\n "read": "'
            + time.strftime("%Y-%m-%d") + '",\n "files": [\n  ' + ",\n  ".join(json.dumps(f) for f in files) + "\n ]}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="say what changed, write nothing")
    a = ap.parse_args(argv)
    before, now = {(f["repo"], f["quant"]) for f in Q.quant_list()}, read()
    names = {(f["repo"], f["quant"]) for f in now}
    for sign, some in (("+", names - before), ("-", before - names)):
        for repo, quant in sorted(some):
            print(sign, repo, quant)
    if not a.check:
        Q.QUANT_LIST.write_text(text(now), encoding="utf-8")
        print(f"{Q.QUANT_LIST.name}: {len(now)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

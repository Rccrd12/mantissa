#!/usr/bin/env python3
"""tools/park_check.py - does a conversation set aside in RAM come back exactly as it left? (--park-gb, Qwen4 engine)

Three requests against a running server, greedy, thinking off, the model's end tokens banned:
  A1  system prompt A + a question;
  B1  system prompt B (nothing in common with A) + a question: the engine sets A aside, or overwrites it;
  A2  A1, its answer, and a second question: the engine brings A back, or reads it all again.
Run it twice on a server started the same way, once with MANTISSA_PARK_GB=0 and once without, a fresh server each
time, then `compare`: A2's answer must be the same token for token (the verdict is A2's), and with parking on A2 reads only its new text
(`cached` close to its prompt).  For answers that repeat run to run, start the engine with `--adapt-swaps 0
--mtp-max-t 1` (the adaptive tier and the drafts' window otherwise change the last bits of the numbers).

    python tools/park_check.py run --url http://127.0.0.1:8080 --out runs/park-off.json
    python tools/park_check.py run --url http://127.0.0.1:8080 --out runs/park-on.json
    python tools/park_check.py compare runs/park-off.json runs/park-on.json

`run --unload` is the same question about the SSD (serve/chat_files.py; the Mistral engine too): the model is unloaded
after A1 instead of asking B1, so A2 brings the conversation back from its file.  Compare it with a run without it.

Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_bench as ab  # noqa: E402  (its corpus, model lookup and end-token ban)


def unload(base: str, key: str | None) -> None:
    """The Models page's Unload: the engine saves the chat, then ends; the next request loads it again."""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(base + "/models/unload", data=b"{}", headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        r.read()


def chat(base: str, model: str, msgs: list, max_tokens: int, ban: dict | None, key: str | None,
         keep: str | None = None) -> dict:
    body = {"model": model or "default", "messages": msgs, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if ban:
        body["logit_bias"] = ban
    if keep:                                             # (the web app's saved chats: a file on the SSD)
        body["strata_keep"] = keep
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        c = json.loads(r.read().decode("utf-8"))
    usage = c.get("usage") or {}
    timings = c.get("timings") or {}
    text = ((c.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {"seconds": round(time.time() - t0, 2), "prompt_tokens": usage.get("prompt_tokens"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0,
            "read_ms": timings.get("prompt_ms"), "text": text,
            "sha": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]}


def run(a) -> int:
    base = a.url.rstrip("/")
    model, _ = ab.served_model(base, a.api_key)
    ban = ab.ban_of(a.ban, model)
    corpus = ab.Corpus(Path(a.corpus) if a.corpus else None)
    rnd = random.Random(a.seed)
    sys_a, sys_b = corpus.take(rnd, a.sys_tokens), corpus.take(rnd, a.sys_tokens)
    q_a1, q_b1, q_a2 = (corpus.take(rnd, a.turn_tokens) + "\n\nSummarize the text above in a few lines." for _ in range(3))
    a1_msgs = [{"role": "system", "content": "(A)\n" + sys_a}, {"role": "user", "content": q_a1}]
    keep = f"park-check-{a.seed}-{a.sys_tokens}" if a.unload else None
    out = {"A1": chat(base, model, a1_msgs, a.max_tokens, ban, a.api_key, keep)}
    if a.unload:
        unload(base, a.api_key)
    else:
        out["B1"] = chat(base, model, [{"role": "system", "content": "(B)\n" + sys_b}, {"role": "user", "content": q_b1}],
                         a.max_tokens, ban, a.api_key)
    a2_msgs = a1_msgs + [{"role": "assistant", "content": out["A1"]["text"]}, {"role": "user", "content": q_a2}]
    out["A2"] = chat(base, model, a2_msgs, a.max_tokens, ban, a.api_key, keep)
    for k, r in out.items():
        print(f"{k}: {r['prompt_tokens']} prompt tokens, {r['cached']} reused, read {r['read_ms']} ms, "
              f"{r['seconds']} s, answer {r['sha']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"model": model, "requests": out}, indent=1), encoding="utf-8")
    return 0


def compare(paths: list) -> int:
    runs = [json.loads(Path(p).read_text(encoding="utf-8"))["requests"] for p in paths]
    same = True
    for k in ("A1", "B1", "A2"):
        if not all(k in r for r in runs):       # (--unload asks no B1)
            continue
        shas = [r[k]["sha"] for r in runs]
        ok = len(set(shas)) == 1
        if k == "A2":       # the verdict: A1 and B1 are read from token 0 either way, and B1 can differ run to run
            same = ok       # even with parking off (measured on the 8 GB laptop), so they are shown, not judged
        print(f"{k}: {'same' if ok else 'DIFFERENT'} answers; reused " +
              ", ".join(f"{r[k]['cached']}/{r[k]['prompt_tokens']}" for r in runs))
    return 0 if same else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8080")
    r.add_argument("--api-key")
    r.add_argument("--out")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--sys-tokens", type=int, default=8000)
    r.add_argument("--turn-tokens", type=int, default=2000)
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--ban", default="auto")
    r.add_argument("--corpus")
    r.add_argument("--unload", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else compare(a.runs)


if __name__ == "__main__":
    raise SystemExit(main())

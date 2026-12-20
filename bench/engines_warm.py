"""The README chart's Mantissa row again, with a chosen Drafting setting: bench/engines_client16k.py's prompts and
measures (65 / ~2.5K / ~6.2K tokens + a 70-token code prompt, 256 greedy tokens, thinking off, plus a ~21K prompt read
only), through serve/server.py with the setup's config set as the Models page sets it, every start warm.

    python engines_warm.py --repo <mantissa checkout> --config <the setup's mantissa-qwen4-35b.json> --prompt-root <dir
           holding docs/ at 21de05a> [--arms df] [--starts 3] [--reps 3] [--out readme-df]

One priming start per arm (its answers thrown away), then --starts starts per arm (arms alternated), each: the
client's warm-up thrown away, then --reps cycles of the 5 prompts. Medians over every warm start's runs.
The prompts are cut by characters (n tokens -> 4n characters), as the 2026-12-09/10 laptop runs were (no `tokenizers`
there): that gives 2,549 / 6,156 / 21,079 tokens with docs/ at 21de05a, every run since 2026-12-12; the prompt tokens are printed to check."""
import argparse, json, shutil, statistics, sys, time, urllib.request, uuid
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--config", required=True)
ap.add_argument("--prompt-root", required=True); ap.add_argument("--arms", default="df")
ap.add_argument("--starts", type=int, default=3); ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", default="readme-df"); ap.add_argument("--port", type=int, default=8097)
ap.add_argument("--python", default=sys.executable); ap.add_argument("--load-timeout", type=int, default=600)
ap.add_argument("--mock", action="store_true")
a = ap.parse_args()
repo = Path(a.repo).resolve()
sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo / "tools"))
import draft_modes_warm as dm  # noqa: E402  (Server, arm_config, ARMS: the same warm starts as the Drafting chart)

pr = Path(a.prompt_root)
doc_mid = (pr / "docs" / "SETUP.md").read_text(encoding="utf-8")
doc_long = (pr / "docs" / "SETTINGS.md").read_text(encoding="utf-8")
doc_16k = "\n\n".join(p.read_text(encoding="utf-8") for p in sorted((pr / "docs").glob("*.md")))
cut = lambda text, n: text[:n * 4]
PROMPTS = {
    "65": "I am planning a weekend in Florence in March with a friend who does not like museums. What would you "
          "suggest we do, eat and see? Keep it friendly and practical, with a short plan for each day.",
    "2.2K": cut(doc_mid, 2150) + "\n\nSummarize the document above as a numbered list of its steps, then explain "
                                 "each step in detail for a new user.",
    "5.5K": cut(doc_long, 5450) + "\n\nExplain every setting in the text above, one paragraph each, with an "
                                  "example of when to change it.",
    "code": "Write a Python class LRUCache with get and put in O(1) using a dict and a doubly linked list, with "
            "type hints, docstrings and five unittest test cases.",
}
LONG = cut(doc_16k, 16300) + "\n\nSummarize the text above in three sentences."
if a.mock: LONG = LONG[-20000:]                                # (the mock reads bytes as tokens, 32K at most)

def chat(content, max_tokens=256):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "top_k": 1, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t1 = t2 = None; n = 0; usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            try: j = json.loads(data)
            except ValueError: continue
            if j.get("usage"): usage = j["usage"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    n += 1; t2 = time.time(); t1 = t1 or t2
    pt = usage.get("prompt_tokens") or 0; ct = usage.get("completion_tokens") or n
    return dict(pt=pt, ct=ct, prefill=pt / (t1 - t0) if pt and t1 else None,
                decode=(ct - 1) / max(t2 - t1, 1e-6) if ct > 1 and t1 else None)

req_id = lambda: f"Request {uuid.uuid4().hex[:8]}.\n"
def one_start(runs):
    chat(req_id() + PROMPTS["2.2K"], 64)                          # warm-up, thrown away (as the client did)
    for _ in range(a.reps):
        for k in PROMPTS: runs[k].append(chat(req_id() + PROMPTS[k]))
        runs["16K"].append(chat(req_id() + LONG, 16))

out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
cfg_path = Path(a.config).resolve()
base = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
learned = cfg_path.with_name(cfg_path.stem + ".experts-learned.bin")
arms = [x for x in a.arms.split(",") if x]
paths = {}
for arm in arms:
    p = cfg_path.with_name(f"{cfg_path.stem}.readme-{arm}.json")
    p.write_text(json.dumps(dict(base) if a.mock else dm.arm_config(base, dm.ARMS[arm]), indent=1), encoding="utf-8")
    mine = p.with_name(p.stem + ".experts-learned.bin")
    if learned.exists() and not mine.exists(): shutil.copyfile(learned, mine)
    paths[arm] = p
meta = {"config": str(cfg_path), "arms": {k: dm.ARMS[k] for k in arms}, "starts": a.starts, "reps": a.reps,
        "started": time.strftime("%Y-%m-%d %H:%M"), "cold_starts": []}
for arm in arms:                                                # priming, answers thrown away
    s = dm.Server(a, paths[arm], out / f"{arm}-prime.log")
    try: one_start({k: [] for k in [*PROMPTS, "16K"]})
    finally: s.stop()
res = {arm: {k: [] for k in [*PROMPTS, "16K"]} for arm in arms}
for st in range(a.starts):
    for arm in (arms if st % 2 == 0 else arms[::-1]):
        s = dm.Server(a, paths[arm], out / f"{arm}-{st}.log")
        try:
            if not (a.mock or s.warm()):
                meta["cold_starts"].append(f"{arm} start {st}"); print(f"{arm} start {st}: NOT warm, left out", flush=True)
                continue
            one_start(res[arm])
        finally:
            s.stop()
        (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"{arm} start {st} done", flush=True)
summary = {}
for arm, runs in res.items():
    med = lambda k, f: round(statistics.median([r[f] for r in runs[k] if r[f]]), 1) if any(r[f] for r in runs[k]) else None
    summary[arm] = {"decode": {k: med(k, "decode") for k in PROMPTS},
                    "prefill": {k: med(k, "prefill") for k in ("2.2K", "5.5K", "16K")},
                    "prompt_tokens": {k: statistics.median([r["pt"] for r in runs[k]]) if runs[k] else None for k in runs},
                    "n": len(runs["65"])}
    print(arm, json.dumps(summary[arm]), flush=True)
meta["ended"] = time.strftime("%Y-%m-%d %H:%M"); meta["summary"] = summary
(out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

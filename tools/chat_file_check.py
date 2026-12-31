#!/usr/bin/env python3
"""tools/chat_file_check.py - does a long chat come back from the SSD as it left, and in how long?  (serve/chat_files.py,
docs/SETTINGS.md "Long chats on the SSD")  It starts a server of its own on another port, with a copy of a run config and
its own folder for the chats' files; close Mantissa first, the GPU holds one model.

    python tools/chat_file_check.py --config mantissa-qwen4-35b.json --out runs/chat-file [--tokens 45000] [--ctx 65536]
                                    [--exe <another engine>] [--picture] [--pasted] [--think] [--effort none]

1. live:   A1, A2, A3 one after the other, no file: what the chat answers when it never leaves.
2. unload: A1, Unload (saves), A2 (loads the model, the chat from its file).
3. crash:  30 s of quiet (saves by itself), the server and engine killed, started again, A3 from the file.
   crash2: the same once more, A4 from the file that was saved after coming back from a file.
   fork:   killed again, then another first question after the same system prompt: the chat parts from its file early.
4. again:  A3 with no file, on a fresh engine: how long reading it all takes.
5. limit:  Disk space for chats at 0: no file is left.
The system prompt hides five codes at different depths and A2 / A3 ask for them: right codes = the memory is right.
--pasted puts the long text in the first message instead, as a person pastes it.
"""
import argparse, base64, hashlib, json, os, random, re, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, help="the model's run config")
ap.add_argument("--out", required=True, help="a folder for the logs, the answers and the chats' files")
ap.add_argument("--exe", help="another engine than the config's")
ap.add_argument("--tokens", type=int, default=45000)
ap.add_argument("--ctx", type=int, default=65536)
ap.add_argument("--port", type=int, default=8099)
ap.add_argument("--picture", action="store_true")
ap.add_argument("--pasted", action="store_true", help="the long text in the first message, not in the system prompt")
ap.add_argument("--effort")
ap.add_argument("--think", action="store_true", help="the model may think, as in the app (its thoughts are not in the next prompt)")
ap.add_argument("--arg", default="", help="more engine arguments")
ap.add_argument("--quiet-s", type=float, default=60)
a = ap.parse_args()
repo, out = Path(__file__).resolve().parents[1], Path(a.out).resolve()
sys.path.insert(0, str(repo / "tools"))
import agent_bench as ab  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
base = f"http://127.0.0.1:{a.port}"
WIN = os.name == "nt"


def others():
    if not WIN:
        return []
    t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, errors="replace").stdout.lower()
    return sorted(set(re.findall(r'"((?:mantissa|strata|llama|ollama)[^"]*\.exe)"', t)))


# ---- the run config: the installed one with this engine, absolute paths and its own files
src = Path(a.config).resolve()
cfg = json.loads(src.read_text(encoding="utf-8"))
root = Path(cfg.get("cwd") or src.parent)
fix = lambda p: str(p) if Path(p).is_absolute() or not (root / p).exists() else str((root / p).resolve())  # noqa: E731
args = [fix(x) if not str(x).startswith("-") and ("/" in str(x) or "\\" in str(x)) else str(x) for x in cfg.get("args", [])]
if "--max-context" in args:
    args[args.index("--max-context") + 1] = str(a.ctx)
else:
    args += ["--max-context", str(a.ctx)]
args += a.arg.split()
log = out / "engine.log"
cfg.update(exe=str(Path(a.exe).resolve()) if a.exe else fix(cfg["exe"]), args=args, cwd=str(root), log=str(log), port=a.port, host="127.0.0.1")
cfg.pop("idle_unload_s", None)
cfg["env"] = {**{k: str(v) for k, v in (cfg.get("env") or {}).items()}, "MANTISSA_LEARNED_EXPERTS": "0"}
if cfg.get("tokenizer"):
    cfg["tokenizer"] = fix(cfg["tokenizer"])
if isinstance(cfg.get("vision"), dict):
    cfg["vision"] = {k: fix(v) if isinstance(v, str) else v for k, v in cfg["vision"].items()}
run = out / "check.json"
run.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
files = out / "chat-memory"

server = None


def get(path, body=None, timeout=1800):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        t = r.read().decode("utf-8")
    try:
        return json.loads(t)
    except ValueError:
        return t


def start():
    global server
    t0 = time.time()
    with open(out / "server.log", "a", encoding="utf-8") as f:
        server = subprocess.Popen([sys.executable, "-u", "-m", "serve.server", "--engine", "mantissa", "--config", str(run),
                                   "--port", str(a.port)] + (["--tokenizer", cfg["tokenizer"]] if cfg.get("tokenizer") else []),
                                  cwd=repo, stdout=f, stderr=subprocess.STDOUT)
    while time.time() - t0 < 600:
        if server.poll() is not None:
            raise SystemExit("the server ended: see server.log and engine.log")
        try:
            get("/v1/models", timeout=5)
            return round(time.time() - t0, 1)
        except OSError:
            time.sleep(0.5)
    raise SystemExit("the server did not start in 10 minutes")


def kill():
    global server
    if server is None:
        return
    if WIN:
        subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], capture_output=True)
    else:
        subprocess.run(["pkill", "-9", "-P", str(server.pid)])
        server.kill()
    server.wait()
    server = None
    time.sleep(2)


def said(at):      # the engine's own lines about the files since byte `at` of its log
    if not log.exists():
        return []
    with open(log, "rb") as f:
        f.seek(at)
        t = f.read().decode("utf-8", "replace")
    return [x.strip() for x in t.splitlines() if "disk" in x or "file is not used" in x]


def chat(msgs, keep, n=160):
    body = {"model": "default", "messages": msgs, "max_tokens": 3000 if a.think else n, "temperature": 0}
    if not a.think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if a.effort:
        body["reasoning_effort"] = a.effort
    if keep:
        body["strata_keep"] = keep
    at = log.stat().st_size if log.exists() else 0
    t0 = time.time()
    c = get("/v1/chat/completions", body)
    m = c["choices"][0]["message"]
    u, t = c.get("usage") or {}, c.get("timings") or {}
    text = m.get("content") or ""
    r = {"prompt": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or t.get("cache_n") or 0,
         "read_ms": t.get("prompt_ms"), "seconds": round(time.time() - t0, 2), "tok_s": t.get("predicted_per_second"),
         "text": text, "thought": len(m.get("reasoning_content") or ""), "sha": hashlib.sha256(text.encode()).hexdigest()[:12],
         "engine": said(at)}
    return r


def picture():     # a red disc on blue, 448 x 448
    n = 448
    rows = b"".join(b"\0" + b"".join(b"\xe0\x20\x20" if (x - 224) ** 2 + (y - 224) ** 2 < 150 ** 2 else b"\x20\x40\xc0" for x in range(n))
                    for y in range(n))
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))  # noqa: E731
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


rnd = random.Random(7)
corpus = ab.Corpus(None)
codes = [f"{rnd.randrange(1000, 9999)}" for _ in range(5)]
body = "".join(corpus.take(rnd, a.tokens // 5) + f"\n\nNOTE: the code of station {i + 1} is {c}.\n\n" for i, c in enumerate(codes))
text = "Reference text:\n" + body
sys_msg = {"role": "system", "content": "You answer briefly." + ("" if a.pasted else " " + text)}
ask = lambda q: text + "\n\n" + q if a.pasted else q  # noqa: E731  (the first message, with this question)
q1 = "In one line: what kind of text is the reference text?"
first = [{"type": "text", "text": ask(q1 + " And what does the picture show?")}, {"type": "image_url", "image_url": {"url": picture()}}] if a.picture else ask(q1)
m1 = [sys_msg, {"role": "user", "content": first}]
Q2 = "List the codes of stations 1, 2, 3, 4 and 5, one per line." + (" Then say which shape and which colours the picture had." if a.picture else "")
Q3 = "Now only the codes of stations 5, 3 and 1, in this order, on one line. Then one sentence about the reference text."
Q4 = "And the code of station 4 alone?"
Q2F = "The reference text gives a code for each of stations 1, 2, 3, 4 and 5. List the five codes, one per line."
then = lambda ms, r, q: ms + [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": q}]  # noqa: E731
right = lambda r, which: all(codes[i - 1] in r["text"] for i in which)  # noqa: E731
KEEP = "chat-file-check"
res = {"codes": codes, "args": args, "exe": cfg["exe"], "tokens": a.tokens}


def show(k, r):
    print(f"{k:14s} {r['prompt']} tokens, {r['cached']} reused, read in {r['read_ms']} ms, {r['seconds']} s in all, "
          f"{r['tok_s']} tok/s, {r['sha']}" + "".join("\n               " + x for x in r["engine"]), flush=True)


def sizes():
    return {str(f.relative_to(files)): f.stat().st_size for f in files.rglob("*.chat")} if files.exists() else {}


def quiet():       # waits for the save of a chat left alone
    at, t0 = log.stat().st_size if log.exists() else 0, time.time()
    while time.time() - t0 < a.quiet_s and not any("saved on disk" in x for x in said(at)):
        time.sleep(1)
    print(f"quiet: {time.time() - t0:.0f} s", said(at), flush=True)


busy = others()
if busy:
    raise SystemExit(f"already running: {', '.join(busy)}. Close it first; nothing was started.")
try:
    res["load_s"] = start()
    info = get("/api/chat-files")
    print("disk space for chats:", info, flush=True)
    L1 = chat(m1, None); show("live A1", L1)
    m2 = then(m1, L1, Q2)
    L2 = chat(m2, None); show("live A2", L2)
    m3 = then(m2, L2, Q3)
    L3 = chat(m3, None); show("live A3", L3)
    res["live"] = [L1, L2, L3]
    get("/models/unload", {})

    U1 = chat(m1, KEEP); show("unload A1", U1)
    at, t0 = log.stat().st_size if log.exists() else 0, time.time()
    get("/models/unload", {})
    res["unload_s"], res["save"] = round(time.time() - t0, 2), said(at)
    print("unload:", res["unload_s"], "s", res["save"], sizes(), flush=True)
    res["files"] = sizes()
    m2u = then(m1, U1, Q2)      # (its own answers from here on, as the app does)
    U2 = chat(m2u, KEEP); show("unload A2", U2)
    quiet()
    kill()
    res["reload_s"] = start()
    m3u = then(m2u, U2, Q3)
    C3 = chat(m3u, KEEP); show("crash A3", C3)
    res["unload"], res["crash"] = [U1, U2], [C3]
    quiet()
    kill()
    start()
    C4 = chat(then(m3u, C3, Q4), KEEP); show("crash2 A4", C4)
    res["crash2"] = [C4]
    quiet()
    kill()
    start()
    F1 = chat([sys_msg, {"role": "user", "content": ask(Q2F)}], KEEP); show("fork", F1)
    res["fork"] = [F1]
    kill()
    start()
    R3 = chat(m3u, None); show("again A3", R3)
    res["again"] = [R3]
    print("limit 0:", get("/api/chat-files", {"gb": 0}), sizes(), flush=True)
    res["after_zero"] = sizes()
finally:
    kill()
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

ok = True
back = lambda r: any("back from disk" in x for x in r["engine"])  # noqa: E731
for what, good in (("A1 repeats (the measure's own noise)", L1["sha"] == U1["sha"]),
                   ("A2 after Unload = live (fair only where A1 repeats)", L2["sha"] == U2["sha"]),
                   ("A3 after a kill = live (fair only where A1 and A2 repeat)", L3["sha"] == C3["sha"]),
                   ("A3 from the file = the same prompt read again, letter for letter", R3["sha"] == C3["sha"])):
    print(("same      " if good else "DIFFERENT ") + what)
for what, good in (("codes: live", right(L2, range(1, 6)) and right(L3, (5, 3, 1))), ("codes: after Unload", right(U2, range(1, 6))),
                   ("codes: after a kill", right(C3, (5, 3, 1))), ("codes: after a second kill", right(C4, (4,))),
                   ("codes: parted from its file", right(F1, range(1, 6))), ("codes: read again", right(R3, (5, 3, 1))),
                   ("A2 came from the file", back(U2)), ("A3 came from the file", back(C3)), ("A4 came from the file", back(C4)),
                   ("0 GB leaves no file", not res["after_zero"])):
    print(("ok        " if good else "WRONG     ") + what)
    ok &= bool(good)
raise SystemExit(0 if ok else 1)

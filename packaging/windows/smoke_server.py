"""packaging/windows/smoke_server.py - Mantissa-Server-Windows.zip on a real Windows without a GPU (the windows-release
workflow): what someone who extracts it and runs START-MANTISSA.bat from a terminal, or from a program of their own, gets.

    python packaging\\windows\\smoke_server.py <the extracted Mantissa-Server folder>

The engines load their DLLs with nothing but the folder; --help and --check run and end by themselves with their exit
code, their input left open as a launcher leaves it; an installed model starts, answers on /v1 as Open WebUI asks, and
ends with the program that started it.  The model is a stand-in: a small engine that writes "hello", since there is no
GPU.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = ("START-MANTISSA.bat", "mantissa.py", "setup.py", "serve/server.py", "serve/web/index.html", "python/python.exe",
        "build/mantissa.exe", "build/mantissa-ik2.exe", "build/mantissa-nemochonk.exe", "build/mantissa-sandbox.exe",
        "build-vision/bin/mantissa-vision.exe", "README-WINDOWS.txt", "THIRD-PARTY.txt", "LICENSE")
NOT_HERE = ("Mantissa.exe", "mantissa_app.py", "mantissa.ico")
LONGEST = 160                       # a path in the zip: Windows' 260 leaves the folder it is extracted into ~100
SAYS = "hello"
# the engine's side of `mantissa.exe --serve`: ready with a 4096-token context, then the end of the thinking (token 257)
# and SAYS to every request
ENGINE = """import sys
print("READY 4096 stop pause multi=1", flush=True)
for line in sys.stdin:
    f = line.split()
    if f[:1] == ["QUIT"]:
        break
    if f[:1] != ["GEN"]:
        continue
    rid = next(x[4:] for x in f if x.startswith("rid="))
    n = f[-1].count(",") + 1
    print(f"PP {rid} {n} {n} 1.0 1000.0", flush=True)
    ids = [257, *%r]
    for t in ids:
        print(f"T {rid} {t}", flush=True)
    print(f"DONE {rid} {len(ids)} {n} 1.0 1.0 stop 0 0 0", flush=True)
"""


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd, code=0, has=(), hasnt=(), timeout=180, **kw) -> str:
    """`cmd` to its end, its input an open pipe nobody writes to: a pause or a question would wait there for ever."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", **kw)
    keep, p.stdin = p.stdin, None                       # (communicate() closes it otherwise)
    try:
        out = p.communicate(timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        sys.exit(f"{cmd} did not end in {timeout} s (it waits for a key?):\n{p.communicate()[0]}")
    finally:
        keep.close()
    if (p.returncode == 0) != (code == 0) or any(x not in out for x in has) or any(x in out for x in hasnt):
        sys.exit(f"{cmd}: exit {p.returncode}, not as expected:\n{out}")
    return out


def config(d: Path, python: Path) -> Path:
    """An installed model whose engine is ENGINE, with a tokenizer of single bytes."""
    tok = d / "tokenizer"
    tok.mkdir()
    keep = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    other = [b for b in range(256) if b not in keep]
    vocab = {**{chr(b): b for b in keep}, **{chr(256 + n): b for n, b in enumerate(other)}}   # (GPT-2's byte tokens)
    vocab.update({"<|im_end|>": 256, "</think>": 257})
    (tok / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tok / "merges.txt").write_text("a b", encoding="utf-8")
    (d / "engine.py").write_text(ENGINE % list(SAYS.encode()), encoding="utf-8")
    exe = d / "engine.bat"
    exe.write_text(f'@"{python}" "{d / "engine.py"}"\r\n', encoding="utf-8")
    (d / "model.gguf").write_bytes(b"GGUF")
    cfg = d / "mantissa-smoke.json"
    cfg.write_text(json.dumps({"exe": str(exe), "args": ["--model", str(d / "model.gguf"), "--max-context", "4096"],
                               "tokenizer": str(tok), "model_name": "smoke", "log": str(d / "engine.log")}),
                   encoding="utf-8")
    return cfg


def call(port: int, path: str, body=None, host: str = "127.0.0.1") -> str:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer anything",
                                          "Host": f"{host}:{port}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        sys.exit(f"{path} answered {e.code}: {e.read().decode('utf-8', 'replace')}")


def listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def until(what, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.5)
    return False


def serves(cmd, port: int, log: Path, stop) -> None:
    """`cmd` serves the model on `port`; `stop(process)` ends it all."""
    with open(log, "wb") as f:
        p = subprocess.Popen([*cmd, "--port", str(port)], stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT)
        try:
            if not until(lambda: listening(port) or p.poll() is not None, 120) or p.poll() is not None:
                raise SystemExit(f"{cmd} does not serve (exit {p.poll()})")
            for host in ("127.0.0.1", "host.docker.internal"):       # (Open WebUI on Windows, and in Docker)
                got = json.loads(call(port, "/v1/models", host=host))["data"]
                assert [m["id"] for m in got] == ["smoke"], got
                ask = {"model": "smoke", "messages": [{"role": "user", "content": "hi"}]}
                whole = json.loads(call(port, "/v1/chat/completions", ask, host))
                assert whole["choices"][0]["message"]["content"].strip() == SAYS, whole
                parts = call(port, "/v1/chat/completions", {**ask, "stream": True}, host)
                said = "".join(json.loads(x[6:])["choices"][0]["delta"].get("content") or "" for x in parts.splitlines()
                               if x.startswith("data: {") and json.loads(x[6:])["choices"])
                assert said.strip() == SAYS and "data: [DONE]" in parts, parts
            stop(p)
            p.wait(timeout=60)
            if not until(lambda: not listening(port), 60):
                raise SystemExit(f"{cmd}: the server still listens after its end")
        except BaseException:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            say(log.read_text(encoding="utf-8", errors="replace"))
            raise
        finally:
            p.stdin.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    d = Path(sys.argv[1]).resolve()
    missing, there = [f for f in HERE if not (d / f).is_file()], [f for f in NOT_HERE if (d / f).exists()]
    if missing or there:
        sys.exit(f"missing: {missing}; the window's, and here: {there}")
    longest = max((str(p.relative_to(d.parent)) for p in d.rglob("*")), key=len)
    say(f"the longest path: {len(longest)} characters, {longest}")
    if len(longest) > LONGEST:
        sys.exit(f"over {LONGEST}: extracting it into a user's folder may fail")

    bat, python = str(d / "START-MANTISSA.bat"), d / "python" / "python.exe"
    bare = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "TEMP", "TMP", "PATHEXT", "COMSPEC",
                                                                  "USERPROFILE", "APPDATA", "LOCALAPPDATA")}
    bare["PATH"] = str(Path(os.environ["SYSTEMROOT"]) / "System32")   # (no CUDA or Python of the runner's)
    run([str(d / "build" / "mantissa.exe"), "--help"], env=bare)
    run([bat, "--help"], has=("--qwen-gguf",), env=bare, cwd=os.environ["SYSTEMROOT"])
    out = run([bat, "--check", "--plain"], code=1, has=("no NVIDIA GPU found", "START-MANTISSA.bat"),
              hasnt=("toolkit", "compiler"))
    say(out)
    run([str(python), str(d / "mantissa.py"), "--config", "\u0142.json"], code=1, has=("\u0142.json",), env=bare)   # (UTF-8)
    say("the engine, --help and --check: ok, with nothing but the folder and no key waited for")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        cfg = ["--config", str(config(Path(t), python)), "--plain", "--yes"]
        serves([bat, *cfg], free_port(), Path(t) / "bat.log",
               lambda p: subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], check=True, capture_output=True))
        say("START-MANTISSA.bat: serves the model, answers whole and streamed")
        # (the README's way for a launcher: that one process ended, nothing is left running)
        serves([str(python), str(d / "mantissa.py"), *cfg], free_port(), Path(t) / "python.log", lambda p: p.kill())
        say("python mantissa.py: the same, and the server ends with it")
    return 0


if __name__ == "__main__":
    sys.exit(main())

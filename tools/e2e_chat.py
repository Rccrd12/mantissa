#!/usr/bin/env python3
"""A chat through the real server, end to end: serve/server.py started on a setup's config (the way the dashboard
starts it), two questions asked on /v1/chat/completions, the answers and their speed printed, the server stopped.

    python tools/e2e_chat.py CONFIG.json [--port 8131] [--timeout 1800]

Exit 0 when both answers came back non-empty; 1 otherwise (the server's last lines printed)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ("What is the capital of France? Answer in one sentence.",
             "Write a Python function that returns the n-th Fibonacci number, iteratively. Only the code.")


def get(url: str, timeout: float = 5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def ask(port: int, q: str, max_tokens: int) -> tuple[str, dict, float]:
    body = {"model": "mantissa", "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "none", "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    msg = out["choices"][0]["message"]
    return (msg.get("content") or "").strip(), out.get("usage") or {}, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--port", type=int, default=8131)
    ap.add_argument("--timeout", type=float, default=1800, help="seconds for the model to load")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--log", default=None, help="the server's output (default: beside the config)")
    a = ap.parse_args()
    log_path = Path(a.log or Path(a.config).with_suffix(".e2e.log"))
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mantissa", "--config", a.config,
           "--port", str(a.port), "--host", "127.0.0.1"]
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        ok = False
        try:
            while time.time() - t0 < a.timeout:
                if p.poll() is not None:
                    print(f"the server stopped while loading (exit {p.returncode})")
                    break
                try:
                    h = get(f"http://127.0.0.1:{a.port}/health")
                    if h.get("status") == "ok":
                        print(f"loaded in {time.time() - t0:.0f} s: {h.get('model_label') or h.get('model')}, "
                              f"context {h.get('max_context')}")
                        ok = True
                        break
                except OSError:
                    pass
                time.sleep(3)
            answers = 0
            if ok:
                for q in QUESTIONS:
                    try:
                        text, usage, dt = ask(a.port, q, a.max_tokens)
                    except OSError as e:
                        print(f"Q: {q}\n   request failed: {e}")
                        continue
                    n = usage.get("completion_tokens") or 0
                    print(f"Q: {q}\nA ({n} tokens in {dt:.1f} s, {n / dt if dt else 0:.1f} tok/s with the prompt): "
                          + text.replace("\n", "\n   ")[:1200])
                    answers += bool(text)
        finally:
            p.terminate()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
    if not ok or answers < len(QUESTIONS):
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        print("the server's last lines:\n  " + "\n  ".join(lines[-25:]))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

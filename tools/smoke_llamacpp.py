#!/usr/bin/env python3
"""llama.cpp through Mantissa, for real: a small dense model from Hugging Face is looked at (tools/model_add.py must send
it to llama.cpp), downloaded with its image encoder, and answers through serve/server.py on the llama.cpp installed here - a chat, a stream, a
picture, a loop the guard cuts, a tool call, an unload and a load - then the server ends and leaves no llama-server behind.  On a PC without a GPU it
runs on the CPU.  .github/workflows/llamacpp.yml runs it on Windows and Linux.

    python tools/smoke_llamacpp.py [FOLDER]        the folder for the model and the logs (else a temporary one)"""
import base64
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_quant  # noqa: E402
import llamacpp  # noqa: E402
import model_add  # noqa: E402

REPO, QUANT = "unsloth/Qwen3.5-0.8B-GGUF", "Q4_K_M"
PORT = 8093
NONE = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}


def call(path: str, body=None, timeout: float = 300):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers={"Content-Type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def red_png(n: int = 224) -> str:
    """A red square, as a data: URL."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress((b"\0" + b"\xdc\x14\x14" * n) * n)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def chat(text, **more) -> dict:
    return json.loads(call("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 80,
                                                    **NONE, **more}))


def running() -> str:
    cmd = ["tasklist", "/FI", "IMAGENAME eq llama-server.exe"] if os.name == "nt" else ["pgrep", "-x", "llama-server"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    return out if os.name != "nt" or "llama-server" in out else ""


def main() -> int:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="llama-smoke-")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    v = model_add.look(f"{REPO}:{QUANT}")
    print("look:", v["family"], v["engine"], v["architecture"], v["notes"])
    assert v["ok"] and v["family"] == "llama" and model_add.LLAMA_IMAGES in v["notes"], v
    m = hf_quant.manifest(REPO, QUANT, look=False)
    (name, (_, sha)), = m["files"].items()
    gguf = d / name
    llamacpp._fetch(f"https://huggingface.co/{REPO}/resolve/{m['revision']}/{name}", gguf, sha)
    mm = hf_quant.projector(hf_quant.tree(REPO, m["revision"]))
    llamacpp._fetch(f"https://huggingface.co/{REPO}/resolve/{m['revision']}/{mm['path']}", d / mm["path"], mm["sha256"])
    cfg = d / "mantissa-smoke.json"
    cfg.write_text(json.dumps({
        "exe": str(llamacpp.exe()), "args": ["--model", str(gguf), "--max-context", "4096"], "cwd": str(d),
        "model_name": "smoke", "gpu": [0], "port": PORT, "log": str(d / "smoke.log"),
        "vision": {"mmproj": str(d / mm["path"])},
        "installer": {"family": "llama", "quant": v["source"], "shown": v["name"]}}), encoding="utf-8")
    out = open(d / "server.txt", "w", encoding="utf-8")
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}

    def serve(*more):
        srv = subprocess.Popen([sys.executable, str(llamacpp.ROOT / "serve" / "server.py"), "--engine", "mantissa", "--config",
                                str(cfg), "--port", str(PORT), *more], stdout=out, stderr=out, **flags)
        for _ in range(240):
            try:
                call("/health", timeout=5)
                break
            except OSError:
                assert srv.poll() is None, "the server ended"
                time.sleep(0.5)
        return srv
    srv = serve("--start-unloaded")
    try:
        assert not running(), "llama-server runs before it is asked for"
        a = chat("What is the capital of France? One word.")
        print("answer:", a["choices"][0]["message"]["content"], a["timings"]["predicted_per_second"], "tok/s")
        assert "Paris" in a["choices"][0]["message"]["content"]
        s = call("/v1/chat/completions", {"messages": [{"role": "user", "content": "Count to five."}], "max_tokens": 40,
                                          "stream": True, **NONE})
        assert s.count("data: ") > 5 and s.rstrip().endswith("[DONE]"), s[-300:]
        p = chat([{"type": "text", "text": "Which color is this picture? One word."},
                  {"type": "image_url", "image_url": {"url": red_png()}}])
        print("picture:", p["choices"][0]["message"]["content"], p["usage"]["prompt_tokens"], "prompt tokens")
        assert "red" in p["choices"][0]["message"]["content"].lower()
        r = chat("Repeat the word apple 3000 times, separated by spaces. Do not stop, do not use dots.", max_tokens=600)
        print("loop:", r["usage"]["completion_tokens"], "tokens,", r["choices"][0]["finish_reason"])
        assert r["choices"][0]["finish_reason"] == "stop" and r["usage"]["completion_tokens"] < 500
        tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        t = chat("What is the weather in Rome? Use the tool.", tools=[tool])["choices"][0]
        print("tool:", t["message"].get("tool_calls"))
        assert t["finish_reason"] == "tool_calls" and json.loads(t["message"]["tool_calls"][0]["function"]["arguments"])["city"]
        call("/models/unload", {"model": "smoke"})
        assert not running(), "llama-server still runs after the unload"
        assert "Paris" in chat("What is the capital of France? One word.")["choices"][0]["message"]["content"]
        e = json.loads(call("/api/engines"))["llama"]
        print("engine:", e["installed"], "newest:", e["latest"], e["error"])
        assert e["running"] and e["installed"]["tag"] == llamacpp.installed()["tag"]
    except BaseException:
        out.flush()
        print((d / "server.txt").read_text(encoding="utf-8", errors="replace")[-4000:])
        if (d / "smoke.log").exists():
            print((d / "smoke.log").read_text(encoding="utf-8", errors="replace")[-4000:])
        raise
    finally:
        srv.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
    time.sleep(1)
    assert not running(), "llama-server outlived the server"
    if os.name == "nt":                                 # ended from outside, as Task Manager does
        srv = serve()
        assert running(), "llama-server does not run"
        srv.kill()
        time.sleep(3)
        assert not running(), "llama-server outlived a server that was killed"
    out.close()
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

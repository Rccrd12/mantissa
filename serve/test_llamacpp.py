"""serve/llamacpp.py and server.py's LlamaService: Mantissa's API on llama.cpp - against a fake llama-server (this file run
with --fake: its endpoints and stream as b13368 answers them), no GPU, no download.  The real one: tools/smoke_llamacpp.py.

    python -m unittest serve.test_llamacpp -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ the fake llama-server
def fake(argv: list) -> int:
    """What it answers is in the last user message: "die", "slow", "tool", "refuse", else "Hello!"."""
    def opt(name):
        return argv[argv.index(name) + 1]
    if Path(opt("--model")).read_bytes() == b"bad":
        print("0.00.001 E llama_model_load: error loading model: unknown model architecture: 'bad'", flush=True)
        return 1
    if (Path(opt("--model")).parent / "broken").exists():
        return 3
    key, ctx = os.environ["LLAMA_API_KEY"], int(opt("--ctx-size"))
    seen = Path(opt("--model")).with_name("seen.jsonl")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def say(self, status, obj):
            raw = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self.say(200, {"status": "ok"})
            return self.say(200, {"default_generation_settings": {"n_ctx": ctx}, "chat_template": "{{ messages }}",
                                  "chat_template_caps": {"reasoning_effort_levels": ["low", "high"]}})

        def chunk(self, delta=None, **more):
            d = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": more.pop("finish", None)}], **more}
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
            self.wfile.flush()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.headers.get("Authorization") != f"Bearer {key}":
                return self.say(401, {"error": {"message": "Invalid API Key", "code": 401}})
            if self.path == "/apply-template":
                return self.say(200, {"prompt": "".join(m["content"] for m in body["messages"])})
            if self.path == "/tokenize":
                return self.say(200, {"tokens": list(body["content"].encode())})
            if self.path == "/detokenize":
                return self.say(200, {"content": bytes(body["tokens"]).decode()})
            with open(seen, "a") as f:
                f.write(json.dumps(body) + "\n")
            text = body["messages"][-1]["content"]
            if text == "refuse":
                return self.say(400, {"error": {"message": "no such thing", "type": "invalid_request_error", "code": 400}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"choices": [], "prompt_progress": {"processed": 1, "total": 2, "cache": 0, "time_ms": 1}}\n\n')
            if text == "die":
                self.chunk({"content": "He"})
                os._exit(9)
            if text == "slow":
                try:
                    while True:
                        self.chunk({"content": "x"})
                        time.sleep(0.05)
                except OSError:
                    with open(seen, "a") as f:
                        f.write('"hung up"\n')
                    return None
            finish = "stop"
            if text == "tool":
                self.chunk({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "weather", "arguments": '{"ci'}}]})
                self.chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'ty": "Rome"}'}}]})
                finish = "tool_calls"
            else:
                if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is not False:
                    self.chunk({"reasoning_content": "Hmm."})
                for t in ("Hel", "lo!"):
                    self.chunk({"content": t})
            self.chunk(finish=finish, timings={"cache_n": 1, "prompt_n": 4, "prompt_ms": 2.0, "predicted_n": 7,
                                               "predicted_ms": 70.0})
            self.wfile.write(b"data: [DONE]\n\n")
            return None
    ThreadingHTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()
    return 0


if __name__ == "__main__" and "--fake" in sys.argv:
    sys.exit(fake(sys.argv))

sys.path.insert(0, str(ROOT))
from serve import llamacpp as L  # noqa: E402
from serve import server as SV  # noqa: E402

THERE = SV.llama_release


class Engine(L.LlamaEngine):
    """LlamaEngine whose llama-server is this file, with no GPU memory to wait for."""
    gpu_release = staticmethod(lambda pid: None)

    @staticmethod
    def popen(cmd, **kw):
        return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--fake", *cmd[1:]], **kw)


class Bodies(unittest.TestCase):
    """What is sent to llama.cpp."""

    def test_messages(self):
        got = L.openai_messages([
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
                {"function": {"name": "f", "arguments": {"x": 1}}}, {"function": {"name": "g", "arguments": {}}}]},
            {"role": "tool", "content": "one"}, {"role": "tool", "content": "two"}])
        self.assertEqual(got[0]["content"], "ab")
        ids = [c["id"] for c in got[1]["tool_calls"]]
        self.assertEqual((got[1]["reasoning_content"], json.loads(got[1]["tool_calls"][0]["function"]["arguments"])), ("r", {"x": 1}))
        self.assertEqual([(m["tool_call_id"], m["name"]) for m in got[2:]], [(ids[0], "f"), (ids[1], "g")])
        self.assertEqual(len(set(ids)), 2)

    def test_the_effort_only_when_the_template_knows_it(self):
        caps, msgs = {"reasoning_effort_levels": ["low", "high"]}, [{"role": "user", "content": "x"}]
        self.assertEqual(L.chat_body(msgs, None, {"reasoning_effort": "high"}, caps)["reasoning_effort"], "high")
        for kw, c in (({"reasoning_effort": "medium"}, caps), ({"reasoning_effort": "high"}, {}),
                      ({"reasoning_effort": "high", "effort_name": "auto"}, caps)):
            self.assertNotIn("reasoning_effort", L.chat_body(msgs, None, kw, c))
        off = L.chat_body(msgs, None, {"reasoning_effort": "none"}, caps)
        self.assertEqual((off["chat_template_kwargs"], "reasoning_effort" in off), ({"enable_thinking": False}, False))

    def test_sampling(self):
        b = L.sampling_body({"temperature": 0, "repetition_penalty": 1.1, "seed": 0, "logit_bias": {"5": -1}}, ["END"], 3)
        self.assertEqual((b["temperature"], b["repeat_penalty"], b["stop"], b["logit_bias"], b["top_logprobs"]),
                         (0, 1.1, ["END"], [[5, -1.0]], 3))
        self.assertNotIn("seed", b)                     # (0: a new one each time)


class OnLlama(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.home = self.d / "build-llama"
        self.build(self.home, "b100", "1.0.0")
        self.gguf = self.d / "m.gguf"
        self.gguf.write_bytes(b"ok")
        self.engine = Engine(str(THERE.exe(self.home)), ["--model", str(self.gguf), "--max-context", "4096"],
                             log=str(self.d / "log"))
        self.addCleanup(self.engine.close)
        self.svc = SV.LlamaService(self.engine, model_name="m")
        self.httpd = SV.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    @staticmethod
    def build(home, tag, version):
        home.mkdir()
        THERE.exe(home).write_bytes(b"")
        (home / "BUILD.json").write_text(json.dumps({"tag": tag, "version": version}))

    def req(self, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                   headers={"Content-Type": "application/json"},
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                raw = resp.read().decode()
                return resp.status, raw if (body or {}).get("stream") else json.loads(raw)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def chat(self, text, **more):
        return self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], **more})

    def seen(self):
        return [json.loads(x) for x in (self.d / "seen.jsonl").read_text().splitlines()]

    def test_a_chat(self):
        s, b = self.chat("hi", temperature=0.3, max_tokens=50)
        m = b["choices"][0]["message"]
        self.assertEqual((s, m["content"], m["reasoning_content"], b["choices"][0]["finish_reason"]), (200, "Hello!", "Hmm.", "stop"))
        self.assertEqual((b["usage"]["prompt_tokens"], b["usage"]["completion_tokens"]), (2, 7))
        self.assertEqual((self.seen()[-1]["temperature"], self.seen()[-1]["max_tokens"]), (0.3, 50))
        s, b = self.chat("hi", reasoning_effort="none")
        self.assertFalse(b["choices"][0]["message"].get("reasoning_content"))
        self.assertEqual(self.svc.history[-1]["finish"], "stop")

    def test_a_stream_and_anthropics_api(self):
        s, raw = self.chat("hi", stream=True)
        parts = [json.loads(x[6:]) for x in raw.splitlines() if x.startswith("data: {")]
        self.assertEqual("".join(p["choices"][0]["delta"].get("content") or "" for p in parts if p["choices"]), "Hello!")
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
        s, b = self.req("/v1/messages", {"model": "m", "max_tokens": 30, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((s, b["content"][-1]["text"], b["stop_reason"]), (200, "Hello!", "end_turn"))

    def test_a_tool_call(self):
        tool = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
        s, b = self.chat("tool", tools=[tool])
        c = b["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"]["tool_calls"][0]["function"]["name"],
                          json.loads(c["message"]["tool_calls"][0]["function"]["arguments"])), ("tool_calls", "weather", {"city": "Rome"}))

    def test_what_is_refused(self):
        s, b = self.chat("refuse")
        self.assertEqual((s, "no such thing" in b["error"]["message"]), (400, True))
        s, b = self.chat("x" * 5000)
        self.assertEqual((s, "4096" in b["error"]["message"]), (400, True))
        s, b = self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
        self.assertEqual(s, 400)

    def test_it_ends_in_an_answer_and_the_next_request_starts_it_again(self):
        s, _ = self.chat("die")
        self.assertGreaterEqual(s, 500)
        self.assertEqual(self.chat("hi")[1]["choices"][0]["message"]["content"], "Hello!")

    def test_it_ends_between_two_requests(self):
        self.engine.proc.kill()
        self.engine.proc.wait()
        self.assertEqual(self.chat("hi")[0], 200)

    def test_a_client_that_leaves_stops_the_answer(self):
        cancel = threading.Event()
        got = []
        for c in self.engine.chat({"messages": [{"role": "user", "content": "slow"}]}, cancel):
            got.append(c)
            if len(got) == 3:
                cancel.set()
        for _ in range(100):
            if self.seen()[-1] == "hung up":
                break
            time.sleep(0.05)
        self.assertEqual(self.seen()[-1], "hung up")

    def test_the_key_is_not_on_the_command_line(self):
        self.assertTrue(self.engine.key)
        self.assertNotIn(self.engine.key, " ".join(self.engine.command()))
        self.assertIn("127.0.0.1", self.engine.command())

    def test_a_context_change(self):
        self.svc.set_context(8192)
        for _ in range(200):
            if self.svc.reload["state"] in ("done", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual((self.svc.reload["state"], self.engine.max_context), ("done", 8192))

    def test_a_model_it_does_not_load_says_why(self):
        self.gguf.write_bytes(b"bad")
        with self.assertRaises(RuntimeError) as e:
            self.engine.restart()
        self.assertIn("unknown model architecture", str(e.exception))

    # -------------------------------------------------------------------------------- Settings > Engines
    def update(self, fail=False):
        """POST /api/engines with 1.1.0 out; the build prepare() leaves, which loads nothing when `fail`."""
        def prepare(tag, version, home, progress=None):
            new = home.with_name("build-llama-new")
            self.build(new, tag, version)
            if fail:
                (self.d / "broken").touch()
            progress(5, 10, 0, 2)
            return new
        real = THERE.swap

        def swap(new, home, old):
            real(new, home, old)
            if (json.loads((home / "BUILD.json").read_text()))["tag"] == "b100":
                (self.d / "broken").unlink()            # (the version before loads it)
        self.svc.llama_updates = THERE.Updates(self.home)
        out = {"version": "1.1.0", "tag": "b120", "url": "u", "published": None}
        with mock.patch.object(THERE, "HOME", self.home), mock.patch.object(THERE, "latest", return_value=out), \
                mock.patch.object(THERE, "prepare", prepare), mock.patch.object(THERE, "swap", swap if fail else real), \
                mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "1"}):
            s, b = self.req("/api/engines")
            self.assertEqual((s, b["llama"]["newer"], b["llama"]["running"], b["llama"]["installed"]["shown"]), (200, True, True, "v1.0.0"))
            self.assertEqual(b["mantissa"], {"version": SV.MANTISSA_VERSION, "running": False})
            s, b = self.req("/api/engines", {"update": "llama.cpp"})
            self.assertEqual(s, 202, b)
            for _ in range(200):
                state = self.req("/api/engines")[1]["llama"]
                if state["state"]["state"] != "updating":
                    return state
                time.sleep(0.05)
        self.fail("still updating")

    def test_an_update(self):
        got = self.update()
        self.assertEqual((got["state"]["state"], got["installed"]["shown"], got["newer"]), ("done", "v1.1.0", False))
        self.assertEqual(sorted(p.name for p in self.d.glob("build-llama*")), ["build-llama"])
        self.assertTrue(self.engine.alive())
        self.assertEqual((self.engine.info["version"], self.chat("hi")[0]), ("1.1.0", 200))

    def test_an_update_the_model_does_not_load_with_is_taken_back(self):
        got = self.update(fail=True)
        self.assertEqual((got["state"]["state"], got["installed"]["shown"]), ("failed", "v1.0.0"))
        self.assertIn("the version before is back", got["state"]["error"])
        self.assertEqual(self.chat("hi")[0], 200)

    def test_nothing_newer_is_not_an_update(self):
        self.svc.llama_updates = THERE.Updates(self.home)
        with mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "0"}), mock.patch.object(THERE, "latest", side_effect=AssertionError):
            self.assertFalse(self.req("/api/engines")[1]["llama"]["enabled"])       # (off: GitHub is not asked)
            self.assertEqual(self.req("/api/engines", {"update": "llama.cpp"})[0], 400)


if __name__ == "__main__":
    unittest.main()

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
    """What it answers is in the last user message: "die", "slow", "tool", "refuse", "loop", "ponder"
    (thinking in circles), "agent" (the same call again), else "Hello!"; what continues an answer is " The end."."""
    def opt(name):
        return argv[argv.index(name) + 1]
    if Path(opt("--model")).read_bytes() == b"bad":
        print("0.00.001 E llama_model_load: error loading model: unknown model architecture: 'bad'", flush=True)
        return 1
    if "--override-tensor" in argv and (Path(opt("--model")).parent / "full").exists():
        print("0.00.001 E ggml_backend_cuda: failed to allocate CUDA0 buffer: out of memory", flush=True)
        return 1
    if "--spec-draft-model" in argv and Path(opt("--spec-draft-model")).read_bytes() == b"bad":
        print("0.00.001 E srv load_model: failed to load draft model", flush=True)
        return 1
    if (Path(opt("--model")).parent / "broken").exists():
        return 3
    if "--mmproj" in argv and Path(opt("--mmproj")).read_bytes() == b"bad":
        print("0.00.001 E srv load_model: failed to load multimodal model, '--mmproj'", flush=True)
        return 1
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
                                  "modalities": {"vision": "--mmproj" in argv},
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
                return self.say(200, {"prompt": "".join(
                    m["content"] if isinstance(m["content"], str) else "<image>" for m in body["messages"])})
            if self.path == "/tokenize":
                return self.say(200, {"tokens": list(body["content"].encode())})
            if self.path == "/detokenize":
                return self.say(200, {"content": bytes(body["tokens"]).decode()})
            if self.path.endswith("/input_tokens"):
                return self.say(200, {"input_tokens": 300})
            with open(seen, "a") as f:
                f.write(json.dumps(body) + "\n")
            text = next(m["content"] for m in body["messages"] if m["role"] == "user") if body.get("tools") else \
                next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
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
            if body.get("continue_final_message"):
                self.chunk({"content": " The end."})
            elif text in ("loop", "ponder"):
                kind = "content" if text == "loop" else "reasoning_content"
                self.chunk({kind: "Once:"})
                try:
                    for i in range(3000):
                        self.chunk({kind: (" round", " and", " round", " we", " go")[i % 5]})
                except OSError:                         # (the guard hung up)
                    return None
                finish = "length"
            elif text == "agent":
                self.chunk({"reasoning_content": "Look again."})
                self.chunk({"tool_calls": [{"index": 0, "id": "z", "function": {"name": "run", "arguments": '{"cmd": "ls"}'}}]})
                finish = "tool_calls"
            elif text == "tool":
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
        # binary "on" (e.g. Gemma 4 on llama.cpp): enables thinking without sending an unknown reasoning_effort
        on_bin = L.chat_body(msgs, None, {"reasoning_effort": "auto", "effort_name": "on"}, {})
        self.assertEqual((on_bin["chat_template_kwargs"], "reasoning_effort" in on_bin), ({"enable_thinking": True}, False))
        on_lv = L.chat_body(msgs, None, {"reasoning_effort": "auto", "effort_name": "on"}, caps)
        self.assertNotIn("chat_template_kwargs", on_lv)
        self.assertNotIn("reasoning_effort", on_lv)

    def test_thinking_levels_from_props(self):
        class FakeEng:
            def __init__(self, loaded=True, caps=None, tpl="", path=""):
                self.props_loaded, self.caps, self.chat_template, self.model_path = loaded, caps or {}, tpl, path
        self.assertIsNone(L.LlamaTemplate(FakeEng(loaded=False)).thinking_levels)
        self.assertEqual(L.LlamaTemplate(FakeEng(caps={"reasoning_effort_levels": ["low", "high"]})).thinking_levels,
                         ("none", "low", "high"))
        self.assertEqual(L.LlamaTemplate(FakeEng(caps={"reasoning_effort_levels": ["low", "high", "ultra"]})).thinking_levels,
                         ("none", "low", "high", "ultra"))
        self.assertEqual(L.LlamaTemplate(FakeEng(caps={"reasoning_effort_levels": ["low", "high"],
                                                       "reasoning_effort_rejected": ["off"]})).thinking_levels,
                         ("low", "high"))
        self.assertEqual(L.LlamaTemplate(FakeEng(caps={"reasoning_effort_levels": ["off", "low", "high", "xhigh"]})).thinking_levels,
                         ("none", "low", "high", "xhigh"))
        # Gemma 4 template on llama.cpp: probed to binary Off/On (no fake effort levels)
        g4_tpl = (ROOT / "tools" / "gemma4" / "chat_template.jinja").read_text(encoding="utf-8")
        self.assertEqual(L.LlamaTemplate(FakeEng(tpl=g4_tpl)).thinking_levels, ("none", "on"))
        # Always-thinking template that ignores enable_thinking=False: no fake Off on llama.cpp
        self.assertEqual(L.LlamaTemplate(FakeEng(tpl="{{ messages }}<think>")).thinking_levels, ())
        # Non-thinking template: empty tuple
        self.assertEqual(L.LlamaTemplate(FakeEng(tpl="{{ messages }}")).thinking_levels, ())
        # "minimal" forwarded when the template declares it, else treated as thinking off
        msgs = [{"role": "user", "content": "x"}]
        min_kw = {"enable_thinking": False, "effort_name": "minimal"}
        min_caps = {"reasoning_effort_levels": ["minimal", "low", "high"]}
        got_min = L.chat_body(msgs, None, min_kw, min_caps)
        self.assertEqual((got_min.get("reasoning_effort"), "chat_template_kwargs" in got_min), ("minimal", False))
        got_off = L.chat_body(msgs, None, min_kw, {"reasoning_effort_levels": ["low", "high"]})
        self.assertEqual((got_off.get("chat_template_kwargs"), "reasoning_effort" in got_off), ({"enable_thinking": False}, False))
        # Unloaded llama.cpp model: reads tokenizer.chat_template directly from the GGUF header
        sys.path.insert(0, str(ROOT / "tools"))
        from test_gguf_inspect import header
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gemma4.gguf"
            p.write_bytes(header({"general.architecture": "gemma4", "tokenizer.chat_template": g4_tpl}, []))
            self.assertEqual(L.LlamaTemplate(FakeEng(loaded=False, path=str(p))).thinking_levels, ("none", "on"))
            p2 = Path(d) / "plain.gguf"
            p2.write_bytes(header({"general.architecture": "llama", "tokenizer.chat_template": "{{ messages }}"}, []))
            self.assertEqual(L.LlamaTemplate(FakeEng(loaded=False, path=str(p2))).thinking_levels, ())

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
        s, h = self.req("/health")
        self.assertEqual((s, h["thinking_levels"]), (200, ["none", "low", "high"]))
        self.assertTrue(self.svc.think_budget_info()["supported"])
        # a non-thinking model on llama.cpp: empty thinking_levels and no thinking budget
        old_caps = self.engine.caps
        try:
            self.engine.caps = {}
            self.assertEqual(self.req("/health")[1]["thinking_levels"], [])
            self.assertFalse(self.svc.think_budget_info()["supported"])
        finally:
            self.engine.caps = old_caps

    def test_weights_placed_for_the_cpu(self):
        """--cpu-weights: the output head, then the feed-forward matrices, those a CPU is quick at first."""
        sys.path.insert(0, str(ROOT / "tools"))
        from test_gguf_inspect import header

        def gguf(name, tensors):
            raw = header({"general.architecture": "llama"}, tensors)
            p = self.d / name
            p.write_bytes(raw + b"\0" * (-len(raw) % 32 + (len(tensors) << 20)))     # (1 MiB each)
            return str(p)
        row = [("token_embd.weight", [64, 64], "Q4_K"), ("output.weight", [64, 64], "Q6_K")]
        for i, kind in enumerate(("Q4_K", "BF16", "Q6_K")):
            row += [(f"blk.{i}.{part}.weight", [64, 64], kind) for part in ("attn_q", "ffn_up", "ffn_down")]
        m = gguf("dense.gguf", row)
        self.assertEqual(L.on_cpu(m, 1), r"^output\.weight=CPU")
        self.assertEqual(L.on_cpu(m, 5), r"^output\.weight=CPU,blk\.(0|2)\.ffn_down\.weight=CPU,blk\.(0|2)\.ffn_up\.weight=CPU")
        self.assertIsNone(L.on_cpu(m, 50))                              # (more than there is)
        self.assertIsNone(L.on_cpu(gguf("moe.gguf", [*row, ("blk.0.ffn_up_exps.weight", [64, 64], "Q4_K")]), 1))
        self.assertIsNone(L.on_cpu(str(self.gguf), 1))
        eng = Engine(self.engine.spawn[0], ["--model", m, "--max-context", "4096", "--cpu-weights", "1", "--threads", "3"],
                     log=str(self.d / "log2"))
        self.addCleanup(eng.close)
        cmd = eng.command()
        self.assertIn(["--fit", "off", "--gpu-layers", "all", "--override-tensor", r"^output\.weight=CPU"],
                      [cmd[i:i + 6] for i in range(len(cmd))])
        self.assertNotIn("--cpu-weights", cmd)
        (self.d / "full").touch()                                       # another program took the VRAM meanwhile
        eng.lenient = False
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            eng.restart()
        eng.lenient = True
        eng.restart()
        self.assertTrue(eng.alive())
        self.assertEqual(eng.spawn[1][2:], ["--max-context", "4096", "--threads", "3"])

    def tunable(self, **installer):
        """The service with its config on disk, and a tuning that only waits to be stopped or let through."""
        import setup as SU
        p = self.d / "mantissa-m.json"
        p.write_text(json.dumps({"exe": self.engine.spawn[0], "args": self.engine.spawn[1], "model_name": "m",
                                 "installer": {"family": "llama", **installer}}))
        self.svc.config_path, self.svc.model_management = str(p), True
        self.began, self.go, self.budget = threading.Event(), threading.Event(), None

        def tune(path, on_progress=None, cancel=None, budget_s=None, drafters=False):
            self.budget = budget_s
            self.began.set()
            while not cancel.is_set() and not self.go.wait(0.02):
                pass
            if cancel.is_set():
                return False
            cfg = json.loads(path.read_text())
            cfg["args"] += ["--ubatch-size", "1024"]
            cfg["installer"]["tuned"] = {"settings": {"--ubatch-size": "1024"}, "key": "here"}
            path.write_text(json.dumps(cfg))
            return True
        for name, new in {"calibrate_config": tune, "hardware_key": lambda cfg: "here"}.items():
            m = mock.patch.object(SU, name, new)
            m.start()
            self.addCleanup(m.stop)
        for on, name, new in ((self.svc, "_pc_busy", lambda gpu: False), (SV, "wait_gpu_release", lambda pid: None)):
            m = mock.patch.object(on, name, new)
            m.start()
            self.addCleanup(m.stop)
        self.addCleanup(self.go.set)
        return p

    def tuned(self):
        for _ in range(200):
            if not self.svc.tuning() and self.engine.alive():
                return self.svc.tune_snapshot()
            time.sleep(0.05)
        self.fail("the tuning did not end")

    def test_a_model_is_tuned_when_it_loads(self):
        p = self.tunable()
        self.engine.close()
        self.assertEqual(self.req("/models/load", {})[0], 200)
        self.assertTrue(self.svc.tuning())
        self.assertTrue(self.began.wait(5))
        self.assertEqual(self.budget, SV.AUTO_TUNE_S)
        self.go.set()
        self.assertEqual(self.tuned()["phase"], "done")
        self.assertIn("--ubatch-size", self.engine.spawn[1])            # (running with what it found)
        self.svc.tune_after = 0
        self.assertFalse(self.svc.auto_tune())                          # (once)
        s, _ = self.req("/api/models/tune-reset", {"file": p.name})
        self.assertEqual(s, 200)
        self.assertEqual(json.loads(p.read_text())["args"], self.engine.spawn[1][:-2])
        self.svc.tune_after = 0
        self.assertFalse(self.svc.auto_tune())                          # (reset: only when asked)

    def test_a_request_stops_the_automatic_tuning(self):
        p = self.tunable()
        self.assertFalse(self.svc.auto_tune(3600))                      # (not idle for that long)
        self.assertTrue(self.svc.auto_tune())
        self.assertTrue(self.began.wait(5))
        s, b = self.chat("hi")
        self.assertEqual((s, b["choices"][0]["message"]["content"]), (200, "Hello!"))
        self.assertIsNone(self.tuned())
        self.assertNotIn("no_auto_tune", json.loads(p.read_text())["installer"])
        self.assertFalse(self.svc.auto_tune())                          # (not again at once)
        self.svc.tune_after = 0
        self.assertTrue(self.svc.auto_tune())

    def test_a_tuning_cancelled_or_asked_for(self):
        p = self.tunable()
        self.assertTrue(self.svc.auto_tune())
        self.assertEqual(self.req("/api/models/tune/cancel", {})[0], 200)
        self.assertEqual(self.tuned()["phase"], "cancelled")
        self.svc.tune_after = 0
        self.assertFalse(self.svc.auto_tune())
        self.began.clear()
        self.assertEqual(self.req("/api/models/tune", {"file": p.name})[0], 202)   # (asked for: it still runs)
        self.assertTrue(self.began.wait(5))
        self.assertIsNone(self.budget)
        self.assertEqual(self.chat("hi")[0], 503)
        self.go.set()
        self.assertEqual(self.tuned()["phase"], "done")

    def test_not_tuned_by_itself(self):
        for args, installer in (([], {"tuned": {"key": "here"}}), ([], {"tuned": {"failed": "x"}}), (["--threads", "4"], {})):
            p = self.tunable(**installer)
            cfg = json.loads(p.read_text())
            p.write_text(json.dumps({**cfg, "args": cfg["args"] + args}))
            self.svc.tune_after = 0
            self.assertFalse(self.svc.auto_tune(), installer)
        self.tunable(tuned={"key": "another PC"})
        self.svc.tune_after = 0
        self.assertTrue(self.svc.needs_tuning())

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

    def with_encoder(self, mm):
        exe, args, *more = self.engine.spawn
        self.engine.close()
        self.engine = self.svc.engine = Engine(exe, args + ["--mmproj", str(mm)], log=str(self.d / "log"))
        self.addCleanup(self.engine.close)

    def sent(self):
        return [json.loads(x) for x in (self.d / "seen.jsonl").read_text().splitlines()]

    def test_a_loop_in_the_answer_is_cut_and_the_answer_goes_on(self):
        ask = {"messages": [{"role": "user", "content": "loop"}], "max_tokens": 5000,
               "chat_template_kwargs": {"enable_thinking": False}}
        r = self.req("/v1/chat/completions", ask)[1]
        text = r["choices"][0]["message"]["content"]
        self.assertTrue(text.startswith("Once: round and") and text.endswith(" The end."), text)
        self.assertLess(text.count("round"), 60)
        first, then = self.sent()
        self.assertNotIn("continue_final_message", first)
        self.assertEqual((then["continue_final_message"], then["add_generation_prompt"], then["messages"][-1]["role"]),
                         ("content", False, "assistant"))
        self.assertEqual(then["messages"][-1]["content"] + " The end.", text)     # (it goes on from what the client has)
        self.assertGreater(then["repeat_penalty"], 1)
        self.assertEqual(len(self.svc.history[-1]["loop_guard"]), 1)
        # a stream sends each piece once
        raw = self.req("/v1/chat/completions", {**ask, "stream": True})[1]
        got = "".join((json.loads(x[6:])["choices"] or [{"delta": {}}])[0]["delta"].get("content") or ""
                      for x in raw.splitlines() if x.startswith("data: {"))
        self.assertEqual(got, text)
        # off, for the request
        r = self.req("/v1/chat/completions", {**ask, "loop_guard": False})[1]
        self.assertGreater(r["choices"][0]["message"]["content"].count("round"), 1000)

    def test_thinking_in_circles_is_closed(self):
        r = self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": "ponder"}], "max_tokens": 5000})[1]
        m = r["choices"][0]["message"]
        self.assertEqual(m["content"].strip(), "The end.")
        self.assertLess(m["reasoning_content"].count("round"), 200)

    def test_the_same_call_again_is_not_run(self):
        tools = [{"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}]
        call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "run", "arguments": '{"cmd": "ls"}'}}]}
        rounds = [call, {"role": "tool", "tool_call_id": "a", "content": "a.txt"}]
        ask = lambda n: self.req("/v1/chat/completions", {"tools": tools, "messages": [  # noqa: E731
            {"role": "user", "content": "agent"}] + rounds * n})[1]["choices"][0]
        self.assertEqual(ask(1)["finish_reason"], "tool_calls")
        got = ask(5)
        self.assertEqual((got["finish_reason"], got["message"].get("tool_calls"), got["message"]["content"].strip()),
                         ("stop", None, "The end."))
        self.assertEqual([m["role"] for m in self.sent()[-1]["messages"][-4:]], ["assistant", "tool", "user", "assistant"])

    PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

    def test_a_picture(self):
        ask = {"messages": [{"role": "user", "content": [{"type": "text", "text": "what is it"},
                                                         {"type": "image_url", "image_url": {"url": self.PNG}}]}]}
        self.assertEqual(self.req("/v1/chat/completions", ask)[0], 400)           # (no encoder: text only)
        self.assertFalse(self.req("/health")[1]["images"])
        mm = self.d / "mmproj.gguf"
        mm.write_bytes(b"ok")
        self.with_encoder(mm)
        self.assertTrue(self.req("/health")[1]["images"])
        status, r = self.req("/v1/chat/completions", ask)
        self.assertEqual((status, r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens"]), (200, "Hello!", 300))
        parts = self.sent()[-1]["messages"][-1]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image_url"])
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_an_encoder_that_does_not_load_leaves_the_model_text_only(self):
        mm = self.d / "mmproj.gguf"
        mm.write_bytes(b"bad")
        self.with_encoder(mm)
        self.assertFalse(self.req("/health")[1]["images"])
        self.assertEqual(self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})[0], 200)

    def test_a_drafter_that_does_not_load_leaves_the_model_without(self):
        drafter = self.d / "drafter.gguf"
        drafter.write_bytes(b"x")
        args = ["--model", str(self.gguf), "--max-context", "4096"]
        eng = Engine(self.engine.spawn[0], [*args, "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "--spec-draft-model",
                                            str(drafter)], log=str(self.d / "log3"))
        self.addCleanup(eng.close)
        self.assertIn("draft-dflash", eng.spawn[1])
        drafter.write_bytes(b"bad")
        eng.lenient = False                                             # (a tuning is told)
        with self.assertRaisesRegex(RuntimeError, "draft"):
            eng.restart()
        eng.lenient = True
        with mock.patch("builtins.print") as said:
            eng.restart()
        self.assertIn("without", said.call_args[0][0])
        self.assertEqual((eng.alive(), eng.spawn[1]), (True, args))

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

    def test_the_vram_kept_free(self):
        def target(*more):
            exe, args, *rest = self.engine.spawn
            with mock.patch.object(self.engine, "spawn", (exe, args + list(more), *rest)):
                cmd = self.engine.command()
            return cmd[cmd.index("--fit-target") + 1] if "--fit-target" in cmd else None
        self.assertIsNone(target())                                   # (text only: llama.cpp's own margin)
        self.assertEqual(target("--mmproj", "m"), "256")
        self.assertEqual(target("--mmproj", "m", "--fit-target", "2048"), "2048")   # (the config's own)
        self.assertIsNone(target("--mmproj", "m", "--fit", "off"))

    def test_a_dflash_drafter_has_its_own_vram(self):
        """llama.cpp doesn't count it: 256 MiB free beside its weights, its cache and the layers it reads."""
        from tools.test_llama_drafter import gguf
        with tempfile.TemporaryDirectory() as d:
            sizes = {"embedding_length": 2048, "block_count": 4, "context_length": 262144, "target_layers": [2, 6, 10, 14, 18, 22],
                     "attention.head_count_kv": 4, "attention.key_length": 128, "attention.value_length": 128}
            whole, near, other = Path(d) / "whole.gguf", Path(d) / "near.gguf", Path(d) / "other.gguf"
            whole.write_bytes(gguf("dflash", **sizes))
            near.write_bytes(gguf("dflash", **sizes, **{"attention.sliding_window": 2048,
                                                        "attention.sliding_window_pattern": [1, 1, 1, 0]}))
            other.write_bytes(gguf("gemma4-assistant", **sizes))

            def command(*more):
                return L.LlamaEngine("x", ["--model", "m", "--max-context", "16384", *map(str, more)], start=False).command()

            def value(cmd, name):
                return cmd[cmd.index(name) + 1] if name in cmd else None
            # (Qwen3.5-2B's: 32 MiB for each layer that sees the whole context, 4.5 for one that sees 2048 tokens, 24 read)
            for file, more, mib in ((whole, [], 4 * 32 + 24 + 1), (near, [], 32 + 3 * 4.6 + 24 + 1),
                                    (near, ["--ubatch-size", "1024"], 32 + 3 * 4.6 + 48 + 1),
                                    (near, ["--batch-size", "2048"], 32 + 3 * 4.6 + 96 + 1)):
                args = ["--max-context", "16384", "--spec-draft-model", str(file), *more]
                self.assertAlmostEqual(L.drafter_mib(args), mib, delta=1)
            took = L.drafter_mib(["--max-context", "16384", "--spec-draft-model", str(near)])
            cmd = command("--spec-type", "draft-dflash", "--spec-draft-model", near)
            self.assertEqual((value(cmd, "--fit-target"), value(cmd, "--spec-draft-n-ubatch")), (str(256 + took), "64"))
            self.assertEqual(value(cmd, "--batch-size"), "512")
            self.assertEqual(value(command("--spec-draft-model", near, "--ubatch-size", "2048"), "--batch-size"), "2048")
            self.assertNotIn("--batch-size", command())
            cmd = command("--fit-target", "1000", "--spec-draft-model", near, "--spec-draft-n-ubatch", "32")
            self.assertEqual((value(cmd, "--fit-target"), cmd.count("--fit-target")), (str(1000 + took), 1))
            self.assertEqual((value(cmd, "--spec-draft-n-ubatch"), cmd.count("--spec-draft-n-ubatch")), ("32", 1))
            self.assertIsNone(value(command("--spec-draft-model", near, "--fit", "off"), "--fit-target"))
            for file in (other, Path(d) / "gone.gguf"):
                self.assertIsNone(value(command("--spec-draft-model", file), "--fit-target"))

    def test_its_threads_in_a_container(self):
        def threads(most, *more):
            exe, args, *rest = self.engine.spawn
            with mock.patch.object(self.engine, "spawn", (exe, args + list(more), *rest)), \
                    mock.patch.object(L.cpu_limit, "threads", return_value=most):
                cmd = self.engine.command()
            return cmd[cmd.index("--threads") + 1] if "--threads" in cmd else None
        self.assertIsNone(threads(None))                              # (no limit: llama.cpp's own choice)
        self.assertEqual(threads(15), "15")
        self.assertEqual(threads(15, "--threads", "20"), "20")        # (the config's own)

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

    # -------------------------------------------------------------------------------- Settings > About and updates
    def test_picked_for_a_model_with_an_engine_of_its_own(self):
        """A config whose engine is another, with llama.cpp on: context, tuning and Reset change llama.cpp's part only."""
        p = self.tunable()
        own = {"exe": "/b/mantissa", "args": ["--pack", str(self.d / "pack"), "--native", str(self.gguf), "--kv", "int8"],
               "model_name": "m", "installer": {"family": "qwen", "tuned": {"tok_s": 90}}}
        m = mock.patch.object(THERE, "HOME", self.home)
        m.start()
        self.addCleanup(m.stop)

        def left():
            """llama.cpp's part of the config on disk; the rest is what it was."""
            cfg = json.loads(p.read_text())
            part = cfg.pop("llama")
            self.assertEqual(cfg, own)
            return part
        p.write_text(json.dumps({**own, "llama": {"on": True, "args": ["--max-context", "4096"]}}))
        self.assertEqual(self.svc.models_info()["models"][0]["engine"], "llama")
        self.svc._save_context(8192)
        self.assertEqual(left()["args"], ["--max-context", "8192"])
        self.assertTrue(self.svc.auto_tune())
        self.assertTrue(self.began.wait(5))
        self.assertEqual(self.req("/api/models/tune/cancel", {})[0], 200)
        self.assertEqual(self.tuned()["phase"], "cancelled")
        self.assertTrue(left()["installer"]["no_auto_tune"])
        part = {"on": True, "args": ["--max-context", "4096", "--ubatch-size", "1024"],
                "installer": {"tuned": {"settings": {"--ubatch-size": "1024"}, "before": {"--ubatch-size": None}, "key": "here"}}}
        p.write_text(json.dumps({**own, "llama": part}))
        self.assertEqual(self.req("/api/models/tune-reset", {"file": p.name})[0], 200)
        self.assertEqual(left()["args"], ["--max-context", "4096"])

    def test_the_first_install(self):
        """No llama.cpp here: POST /api/engines downloads the newest, the model on its own engine left alone."""
        home, asked = self.d / "new" / "build-llama", []
        home.parent.mkdir()

        def install(where, progress=None):
            asked.append(where)
            progress(5, 10, 0, 2)
            self.build(where, "b120", "1.1.0")
            return {"tag": "b120"}
        self.svc.llama_updates = THERE.Updates(home)
        with mock.patch.object(THERE, "HOME", home), mock.patch.object(THERE, "install", install), \
                mock.patch.object(self.svc, "swap_llama", side_effect=AssertionError):
            with mock.patch.object(self.svc, "pull_slot", return_value=mock.Mock(busy=lambda: True)):
                self.assertIn("downloading", self.req("/api/engines", {"update": "llama.cpp"})[1]["error"]["message"])
            s, b = self.req("/api/engines", {"update": "llama.cpp"})
            self.assertEqual((s, b["state"]["first"]), (202, True), b)
            for _ in range(200):
                state = self.svc.llama_updates.state
                if state["state"] != "updating":
                    break
                time.sleep(0.05)
            self.assertEqual((state["state"], asked), ("done", [home]))
            self.assertEqual(self.req("/api/engines")[1]["llama"]["installed"]["shown"], "v1.1.0")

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

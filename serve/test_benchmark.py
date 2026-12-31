"""serve/test_benchmark.py - the app's Benchmark (serve/benchmark.py): its rounds and their medians, the tokens the
drafter guessed, a chat that goes first, Stop, the settings it runs with, and a result that names nobody.
Against a made-up engine that drafts (no GPU, no pack).

    python -m unittest serve.test_benchmark -v
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import benchmark as B  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import MANTISSA_VERSION, ByteTokenizer, MockEngine, Service, serve  # noqa: E402

TEXT = "The lamp had been out for an hour before Marta noticed, and the sea was very still. " * 40


class DraftingEngine(MockEngine):
    """The mock with a drafter: its tokens come in steps of 1 to 4, and its DONE counts the drafts kept."""

    def __init__(self, tok, step_s=0.0015, read_tok_s=200000.0, max_context=32768):
        super().__init__(tok, TEXT, max_context=max_context)
        self.info["mtp"] = 1
        self.step_s, self.read_tok_s, self.asked, self.last, self.rnd = step_s, read_tok_s, [], {}, random.Random(4)
        self.on = True

    def alive(self):
        return self.on

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.asked.append((len(ids), max_new, dict(sampling)))
        time.sleep(len(ids) / self.read_tok_s)
        n = kept = steps = 0
        try:
            while n < max_new:
                time.sleep(self.step_s if n else 0)
                steps += 1
                k = min(self.rnd.randint(1, 4), max_new - n)
                for i in range(k):
                    if cancel.is_set():
                        return
                    n, kept = n + 1, kept + (i < k - 1)
                    yield self.script[(n - 1) % (len(self.script) - 1)]
        finally:
            self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": len(ids) / self.read_tok_s * 1000,
                         "decode_ms": steps * self.step_s * 1000, "drafts_accepted": kept, "drafts_offered": 3 * steps,
                         "reused": 0}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tok = ByteTokenizer()
        self.engine = DraftingEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                           sampling_defaults={"temperature": 0.6, "top_p": 0.95})
        self.cfg = Path(self.tmp.name) / "mantissa-test.json"
        self.cfg.write_text(json.dumps({"exe": "strata", "args": ["--pack", "/x/pack", "--max-context", "32768"]}))
        self.svc.config_path = str(self.cfg)
        self.b = self.svc.benchmark
        self.b.settle_s = 0
        self.small = mock.patch.multiple(B, WRITE_TOKENS=80, READ_TOKENS=3000)
        self.small.start()
        self.addCleanup(self.small.stop)
        self.addCleanup(self.b.close)

    def wait(self, what=lambda s: not s["running"], secs=30):
        end = time.time() + secs
        while time.time() < end:
            s = self.b.snapshot()
            if what(s):
                return s
            time.sleep(0.005)
        self.fail(f"still {s}")


class Rounds(Base):
    def test_a_run_from_start_to_result(self):
        self.engine.step_s = 0.004
        self.assertIsNone(self.b.snapshot()["result"])
        s = self.b.start()
        self.assertTrue(s["running"])
        self.assertTrue(self.svc.metrics()["live"]["measuring"])
        with self.assertRaisesRegex(ValueError, "running already"):
            self.b.start()
        seen = self.wait(lambda s: s["running"] and s["lane"] == "json" and s["live"] and s["live"]["n"] > 20)
        self.assertEqual(len(seen["lanes"]["code"]["rounds"]), 3)
        self.assertEqual(len(seen["live"]["t"]), len(seen["live"]["guessed"]))
        self.assertGreaterEqual(seen["left_s"], 1)
        s = self.wait()
        self.assertIsNone(s["error"])
        r = s["result"]
        self.assertEqual([x["id"] for x in r["lanes"]], ["code", "json", "chat", "story"])
        for x in r["lanes"]:
            self.assertEqual(len(x["rounds"]), 3)
            self.assertEqual(x["tok_s"], sorted(x["rounds"])[1])              # (the median)
            self.assertEqual(len(x["second"]), round(x["tok_s"]))             # (a mark a token of its second)
            self.assertEqual(set(x["second"]), {"0", "1"})
        self.assertAlmostEqual(r["writes"], sum(x["tok_s"] for x in r["lanes"]) / 4, delta=0.1)
        self.assertAlmostEqual(r["reads"], 200000, delta=2000)
        self.assertEqual((r["version"], r["context"], r["temperature"], r["drafters"]), (MANTISSA_VERSION, 32768, 0.6, ["MTP"]))
        self.assertGreater(r["first_doc_ms"], r["first_ms"])
        self.assertFalse(self.svc.metrics()["live"]["measuring"])

    def test_it_counts_nowhere(self):
        self.b.start()
        self.wait()
        m = self.svc.metrics(all_requests=True)
        self.assertEqual((m["requests"], m["totals"]["requests"], m["live"]["state"]), ([], 0, "idle"))

    def test_the_settings_are_the_users(self):
        # the config's sampling, over it what the page's chats send; a seed of its own for each round, and no question or
        # document asked twice
        self.b.start({"temperature": 0.3, "top_k": 0, "max_tokens": 5, "evil": 1})
        self.wait()
        writes = [s for n, k, s in self.engine.asked if k == 80]
        self.assertEqual(len(writes), 12)
        for s in writes:
            self.assertEqual({k: v for k, v in s.items() if k != "seed"}, {"temperature": 0.3, "top_p": 0.95, "top_k": 0})
        self.assertEqual(len({s["seed"] for s in writes[:3]}), 3)
        with self.assertRaisesRegex(ValueError, "temperature"):
            self.b.start({"temperature": "warm"})

    def test_the_document_is_as_long_as_it_says_and_never_the_same(self):
        with mock.patch("serve.benchmark.random.randrange", side_effect=[90000, 90000, 5]):   # (the same place drawn again)
            self.assertNotEqual(self.b._document(3000), self.b._document(3000))
        docs = [self.b._document(3000) for _ in range(4)]
        self.assertEqual(len({d[:200] for d in docs}), 4)
        for d in docs:
            self.assertAlmostEqual(len(self.svc.tok.encode(d)), 3000, delta=300)
        self.engine.max_context = 2048                                        # (a small context: a shorter document)
        self.b.start()
        s = self.wait()
        self.assertIsNone(s["error"])
        self.assertLess(s["result"]["read_tokens"], 2048)

    def test_a_chat_goes_first_and_the_round_runs_again(self):
        self.engine.step_s = 0.01
        self.b.start()
        self.wait(lambda s: s["lane"] == "code" and s["round"] == 2 and s["live"] and s["live"]["n"] > 5)
        asked, t0 = len(self.engine.asked), time.time()
        evs = list(self.svc.run(*self.svc.prepare([{"role": "user", "content": "hi"}], None, {}, 8)[:2], None, 8, {},
                                threading.Event()))
        self.assertLess(time.time() - t0, 1.5)
        self.assertEqual(evs[-1][0], "done")
        self.engine.step_s = 0.002
        s = self.wait()
        self.assertIsNone(s["error"])
        self.assertEqual([len(x["rounds"]) for x in s["result"]["lanes"]], [3, 3, 3, 3])
        self.assertGreater(len(self.engine.asked), asked + 1)
        self.assertEqual(self.svc.metrics()["totals"]["requests"], 1)          # (the chat's alone)

    def test_stop(self):
        self.engine.step_s = 0.02
        self.b.start()
        self.wait(lambda s: s["phase"] == "write")
        self.b.stop()
        s = self.wait(secs=3)
        self.assertEqual((s["error"], s["result"]), (None, None))
        self.assertTrue(self.svc.fifo.acquire(blocking=False))                # (the engine is free)
        self.svc.fifo.release()

    def test_an_engine_that_dies_is_said(self):
        self.svc.ensure_engine = lambda: None
        self.b.start()
        self.wait(lambda s: s["phase"] == "write")

        def gone(*a, **k):
            self.engine.on = False
            raise RuntimeError("the engine stopped unexpectedly")
            yield
        self.engine.generate = gone
        self.assertIn("The model stopped", self.wait()["error"])

    def test_another_context_size_ends_it(self):
        self.b.start()
        self.wait(lambda s: s["phase"] == "write")
        self.engine.max_context = 65536
        self.assertIn("context size", self.wait()["error"])

    def test_a_tuning_and_a_download_are_not_disturbed(self):
        with mock.patch.object(self.svc, "tuning", return_value=True), self.assertRaisesRegex(ValueError, "tuning"):
            self.b.start()
        self.b.start()
        self.assertFalse(self.svc._can_tune(0))
        self.assertEqual(self.svc.unload(0) if hasattr(self.engine, "close") else "unsupported", "unsupported")


class Marks(unittest.TestCase):
    def test_a_steps_last_token_is_the_models_own(self):
        r = B.Round(True)
        r.t = [0, 20, 20.1, 20.2, 41, 60, 60.3, 61.9, 80]
        r.guessed = [0] * 9
        r.last = {"drafts_accepted": 4}
        r.settle()
        self.assertEqual(r.guessed, [0, 1, 1, 0, 0, 1, 1, 0, 0])
        self.assertEqual(r.second(4), "1001")
        self.assertEqual(len(r.second(30)), 30)                               # (an answer shorter than a second)

    def test_no_drafts_no_guesses(self):
        r = B.Round(True)
        r.t, r.guessed, r.last = [0, 1, 2, 3], [1, 1, 1, 0], {"drafts_accepted": 0}
        r.settle()
        self.assertEqual(r.guessed, [0, 0, 0, 0])

    def test_the_speeds_are_the_engines_clock(self):
        r = B.Round(False)
        r.t = [0, 10, 20]
        self.assertAlmostEqual(r.writes(), 100)                               # (none: timed here)
        r.last = {"generated": 600, "decode_ms": 4000, "prompt_ms": 2000, "reused": 300}
        self.assertEqual((r.writes(), r.reads(6300)), (150, 3000))


class Result(Base):
    def test_it_is_kept_beside_the_config_and_names_nobody(self):
        self.svc.model = "/home/riccardo/models/mine"
        with mock.patch.dict(os.environ, {"HOME": "/home/riccardo", "USER": "riccardo"}):
            self.b.start()
            self.wait()
        f = Path(str(self.cfg) + ".benchmark")
        self.assertNotIn("riccardo", f.read_text())
        again = Service(self.engine, self.svc.tok, self.svc.template)
        again.config_path = str(self.cfg)
        self.assertEqual(again.benchmark.snapshot()["result"], self.b.snapshot()["result"])
        f.write_text("{not json")
        other = Service(self.engine, self.svc.tok, self.svc.template)
        other.config_path = str(self.cfg)
        self.assertIsNone(other.benchmark.snapshot()["result"])

    def test_what_may_have_slowed_it_is_on_it(self):
        with mock.patch.object(self.b, "checks", return_value={"plugged": False, "gpu_free": False}):
            self.b.start()
            r = self.wait()["result"]
        self.assertTrue(r["gpu_shared"] and r["on_battery"])

    def test_another_app_on_the_gpu_is_only_said_while_the_model_rests(self):
        self.svc.telemetry = mock.Mock(now={"gpu_util": 70}, static={})
        self.assertIs(self.b.checks()["gpu_free"], False)
        self.svc.telemetry.now = {"gpu_util": 3}
        self.assertIs(self.b.checks()["gpu_free"], True)
        self.svc.last_request_at = time.time()                                # (the load is the last answer's)
        self.assertIsNone(self.b.checks()["gpu_free"])

    def test_the_settings_word(self):
        word = self.b.settings_word
        qwen = {"exe": "x", "args": ["--pack", "p", "--max-context", "131072", "--mtp", "m"], "model_name": "qwen4-35b-a3b",
                "installer": {"model": "qwen4-35b-a3b"}}
        self.assertEqual(word(qwen), "default")
        self.assertEqual(word({**qwen, "args": qwen["args"] + ["--pool-workers", "6"]}), "custom")
        was = B.models.settings_of(qwen)
        self.assertEqual(word({**qwen, "installer": {"as_set_up": {**was, "context": 32768}}}), "default")   # (its context is said)
        self.assertEqual(word({**qwen, "installer": {"as_set_up": {**was, "kv": "fp8"}}}), "custom")
        tuned = {"changed": [{"flag": "--pool-workers", "from": None, "to": "6"}]}
        self.assertEqual(word({**qwen, "args": qwen["args"] + ["--pool-workers", "6"], "installer": {"tuned": tuned}}), "tuned")
        self.assertEqual(word({**qwen, "turbo": {"since": "x"}}), "turbo")
        self.assertIsNone(word({}))


class Routes(Base):
    def setUp(self):
        super().setUp()
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def req(self, path, body=None, headers=None):
        r = urllib.request.Request(self.base + path, headers={**({"Content-Type": "application/json"} if body is not None else {}),
                                                              **(headers or {})},
                                   data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_start_look_and_stop(self):
        self.engine.step_s = 0.02
        self.assertFalse(self.req("/api/benchmark")[1]["running"])
        self.assertEqual(self.req("/api/benchmark", {}, {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.req("/api/benchmark", {"sampling": {"temperature": "warm"}})[0], 400)
        code, s = self.req("/api/benchmark", {"sampling": {"temperature": 0}})
        self.assertEqual((code, s["running"]), (202, True))
        self.assertEqual(self.req("/api/benchmark", {})[0], 400)
        self.assertTrue(self.req("/api/benchmark")[1]["running"])
        self.assertEqual(self.req("/api/benchmark/stop", {})[0], 200)
        self.wait(secs=3)

    def test_the_key_is_asked_for(self):
        self.svc.api_key = "k"
        self.assertEqual(self.req("/api/benchmark")[0], 401)
        self.assertEqual(self.req("/api/benchmark", {}, {"Authorization": "Bearer k"})[0], 202)


class Page(unittest.TestCase):
    """benchmark-core.js, run by node: what the page and the picture draw."""

    def node(self, body):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text("const {default: _, ...c} = await import(process.argv[2] + '/benchmark-core.js');\n" + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()], capture_output=True, encoding="utf-8",
                               timeout=60, env={**os.environ, "LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8"})
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_a_mark_a_token_until_they_dont_fit(self):
        got = self.node("""
const n = (d) => (d.match(/M/g) || []).length - (d === "M0 0" ? 1 : 0), s = c.stripScale(152);
const dots = (v) => { const f = c.fieldScale(v); return [f, [...c.field(v, f).matchAll(/H(\\d+)/g)].reduce((a, m) => a + m[1] / 4, 0)]; };
console.log(JSON.stringify({scales: [9, 41, 152, 161, 241, 900].map(c.stripScale), own: n(c.marks("1101".repeat(38), s, 0)), guessed: n(c.marks("1101".repeat(38), s, 1)),
  rest: n(c.marks("0".repeat(100), s, 0, 40)), full: n(c.marks("0".repeat(500), s, 0)), two: n(c.marks("1".repeat(300), c.stripScale(300), 1)),
  dots: [dots(300), dots(2653), dots(9000)]}));""")
        self.assertEqual([(x["cols"], x["per"]) for x in got["scales"]], [(40, 1), (80, 1), (160, 1), (200, 1), (160, 2), (200, 5)])
        self.assertEqual((got["own"], got["guessed"], got["rest"], got["full"], got["two"]), (38, 114, 60, 160, 150))
        self.assertEqual([(d[0]["cols"] * d[0]["rows"], d[0]["per"], d[1]) for d in got["dots"]], [(640, 1, 300), (2720, 1, 2653), (2720, 5, 1800)])

    def test_the_round_is_played_back_as_it_was_written(self):
        got = self.node("""
const p = new c.Player(), t = Array.from({length: 300}, (_, i) => i * 10), g = "10".repeat(150);
const feed = (key, from, to, at, now) => p.feed(key, {n: to, at, t: t.slice(from, to), guessed: g.slice(from, to)}, now);
feed("code 1", 0, 100, 1000, 5000);
const a = p.frame(4900), b = p.frame(5150);          // (a token every 10 ms from 4000 on, played 400 ms late)
feed("code 1", 80, 250, 2500, 6520);                 // (a slower answer from the server moves nothing)
const d = p.frame(6500);
p.feed("code 2", {n: 0, t: [], guessed: ""}, 7000);
const e = p.frame(7100);
console.log(JSON.stringify({a: a.now.length, b: b.now.length, start: b.now.slice(0, 4), d: [d.now.length, d.before.length], e: [e.now.length, e.before.length],
  read: [c.readFrame(500, 2000, 6300), c.readFrame(1500, 2000, 6300), c.readFrame(9000, 2000, 6300)]}));""")
        self.assertEqual((got["a"], got["b"], got["start"], got["d"]), (51, 76, "1010", [11, 100]))
        self.assertEqual(got["e"][0], 0)
        self.assertEqual(got["read"], [{"now": 1000, "before": 0}, {"now": 1000, "before": 2000}, {"now": 300, "before": 2000}])

    def test_the_result_as_text(self):
        got = self.node("""
const r = {at: 1798372800, version: "2.2.0", model: "qwen4-35b-a3b", quant: "GSQ-RCO-IQ3_XXS", context: 131072, settings: "default", temperature: 0.6,
  gpu: "NVIDIA GeForce RTX 5070 Laptop GPU", gpu_gb: 8, cpu: "Intel(R) Core(TM) Ultra 9 285H", ram_gb: 32, writes: 127, reads: 2653, read_tokens: 6300,
  lanes: [["code", 152.2], ["json", 155], ["chat", 104], ["story", 97]].map(([id, tok_s]) => ({id, tok_s})), first_ms: 171, first_doc_ms: 2445};
console.log(JSON.stringify([c.resultText(r), c.resultText({...r, gpu_shared: true, settings: null, engine: "llama.cpp", quant: null, cpu: null}),
  [c.gpuShort("NVIDIA RTX 4090"), c.cpuShort("AMD Ryzen 7 7800X3D 8-Core Processor"), c.gpuShort("NVIDIA GeForce RTX 3060 + NVIDIA GeForce RTX 3060")]]));""")
        self.assertEqual(got[0].splitlines(), [
            "Mantissa 2.2.0 benchmark, 27 Dec 2026", "Qwen4 35B A3B, GSQ-RCO-IQ3_XXS", "RTX 5070 Laptop 8 GB, Core Ultra 9 285H, 32 GB RAM",
            "Default settings, 128K context, temperature 0.6", "",
            "Writes  127.0 tok/s  code 152, JSON 155, chat 104, story 97", "Reads   2,653 tok/s  6,300 tokens",
            "First word  0.2 s after a question, 2.4 s after a document"])
        self.assertEqual(got[1].splitlines()[1:5], ["Qwen4 35B A3B, on llama.cpp", "RTX 5070 Laptop 8 GB, 32 GB RAM", "128K context, temperature 0.6",
                                                    "Another app was using the GPU, so these may be low"])
        self.assertEqual(got[2], ["RTX 4090", "Ryzen 7 7800X3D", "RTX 3060 + RTX 3060"])

    def test_the_page_is_there(self):
        web = ROOT / "serve" / "web"
        page = (web / "index.html").read_text(encoding="utf-8")
        self.assertIn("web/benchmark.css", re.findall(r'<link rel="stylesheet" href="([^"]+)">', page))
        js = (web / "benchmark.js").read_text(encoding="utf-8")
        for lane in B.LANES:
            self.assertIn(f'id: "{lane}"', (web / "benchmark-core.js").read_text(encoding="utf-8"))
        self.assertNotIn("http", js)                                          # (the picture and the text go nowhere)


class Llama(Base):
    def test_a_llama_cpp_model(self):
        # llama.cpp's stream: a chunk a token with its timings, None while it is quiet
        ids = type("Prompt", (list,), {})(range(30))
        ids.body = {"messages": []}
        sent = []

        def chat(body, cancel):
            sent.append(body)
            yield None
            yield {"prompt_progress": {"processed": 30, "total": 30, "cache": 0, "time_ms": 1}}
            for i in range(body["max_tokens"]):
                yield {"choices": [{"delta": {"content": "a "}}],
                       "timings": {"cache_n": 0, "prompt_n": 30, "prompt_ms": 10, "predicted_n": i + 1, "predicted_ms": 5 * (i + 1),
                                   "draft_n": i, "draft_n_accepted": i // 2}}
        self.engine.chat = chat
        with mock.patch.object(self.svc, "prepare", return_value=(ids, False, 80)):
            self.b.start({"temperature": 0.8})
            r = self.wait()["result"]
        self.assertEqual((r["engine"], r["writes"], r["reads"]), ("llama.cpp", 200, 3000))
        self.assertEqual(sent[-4]["temperature"], 0.8)
        self.assertTrue(sent[-4]["timings_per_token"])


if __name__ == "__main__":
    unittest.main()

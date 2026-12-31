"""serve/test_dashboard.py - what the web app's Settings and Monitor ask the server for: the context size (its range, a
reload, the 503 while it reloads, the run config it is saved into), the engine's measured context cost, and the report.
Against the mock engine (no GPU, no pack).

    python -m unittest serve.test_dashboard -v
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (CONTEXT_MIN, MANTISSA_VERSION, ByteTokenizer, MockEngine, Service, StrataEngine, serve)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Dashboard(unittest.TestCase):
    def setUp(self):
        os.environ["MANTISSA_MOCK_RELOAD_S"] = "0.3"
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "</think>\n\nhello", max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Path(self.tmp.name) / "mantissa-test.json"
        self.cfg.write_text(json.dumps({"exe": "strata", "args": ["--pack", "/x/pack", "--max-context", "32768"],
                                        "env": {"MANTISSA_KV_GB": "20", "MY_API_KEY": "secret"}}, indent=1))
        self.svc.config_path = str(self.cfg)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                raw = resp.read()
                return resp.status, resp.headers, raw
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, e.read()

    def wait_reload(self):
        for _ in range(100):
            s, _, b = self.req("GET", "/api/context")
            rl = json.loads(b)["reload"]
            if rl and rl["state"] in ("done", "failed"):
                return json.loads(b)
            time.sleep(0.05)
        self.fail("the reload did not end")

    def test_health_has_the_version(self):
        s, _, b = self.req("GET", "/health")
        self.assertEqual(json.loads(b)["version"], MANTISSA_VERSION)

    def test_health_history_thinking(self):
        """A Qwen template keeps past thinking: the web chat is told to send it back (Inkling's: not)."""
        s, _, b = self.req("GET", "/health")
        self.assertIs(json.loads(b)["history_thinking"], True)
        self.svc.template = ChatTemplate(ROOT / "tools/ik2/chat_template.jinja")
        s, _, b = self.req("GET", "/health")
        self.assertIs(json.loads(b)["history_thinking"], False)

    def test_health_thinking_levels(self):
        """/health reports the exact thinking levels each template acts on, and normalizes defaults.reasoning_effort."""
        # Qwen3.8 (serve/chat_template.jinja): Off + low / medium / xhigh
        self.svc.default_effort = "high"
        h = json.loads(self.req("GET", "/health")[2])
        self.assertEqual(h["thinking_levels"], ["none", "low", "medium", "xhigh"])
        self.assertEqual(h["defaults"]["reasoning_effort"], "medium")
        # Qwen4: Off + low / high / xhigh
        self.svc.template = ChatTemplate(ROOT / "serve/fixtures/qwen4_35b/chat_template.jinja")
        self.svc.default_effort = "xhigh"
        h = json.loads(self.req("GET", "/health")[2])
        self.assertEqual(h["thinking_levels"], ["none", "low", "high", "xhigh"])
        self.assertEqual(h["defaults"]["reasoning_effort"], "xhigh")
        # Inkling 2: Off + minimal / low / medium / high / xhigh (deduplicating max == xhigh)
        self.svc.template = ChatTemplate(ROOT / "tools/ik2/chat_template.jinja")
        self.svc.default_effort = "auto"
        h = json.loads(self.req("GET", "/health")[2])
        self.assertEqual(h["thinking_levels"], ["none", "minimal", "low", "medium", "high", "xhigh"])
        self.assertEqual(h["defaults"]["reasoning_effort"], "auto")
        # Gemma 4: binary Off / On (a config's "high" becomes "on", "none" stays "none")
        self.svc.template = ChatTemplate(ROOT / "tools/gemma4/chat_template.jinja")
        self.svc.default_effort = "high"
        h = json.loads(self.req("GET", "/health")[2])
        self.assertEqual(h["thinking_levels"], ["none", "on"])
        self.assertEqual(h["defaults"]["reasoning_effort"], "on")
        self.svc.default_effort = "none"
        self.assertEqual(json.loads(self.req("GET", "/health")[2])["defaults"]["reasoning_effort"], "none")
        # Proprietary thinking tag without <think> or reasoning_effort: discovered via enable_thinking probe
        prop = Path(self.tmp.name) / "prop.jinja"
        prop.write_text("{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<reason>{% endif %}",
                        encoding="utf-8")
        self.svc.template = ChatTemplate(prop)
        self.assertEqual(json.loads(self.req("GET", "/health")[2])["thinking_levels"], ["none", "on"])
        # Future model with a custom effort name ("ultra"): discovered by probe, accepted in chat & /settings
        ultra = Path(self.tmp.name) / "ultra.jinja"
        ultra.write_text(
            "{% set e = reasoning_effort if reasoning_effort in ('low', 'high', 'ultra') else 'high' %}"
            "{% if enable_thinking is not defined or enable_thinking %}EFF={{ e }}|{% endif %}"
            "{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")
        self.svc.template = ChatTemplate(ultra)
        self.svc.default_effort = "ultra"
        h = json.loads(self.req("GET", "/health")[2])
        self.assertEqual(h["thinking_levels"], ["none", "low", "high", "ultra"])
        self.assertEqual(h["defaults"]["reasoning_effort"], "ultra")
        s, _, b = self.req("POST", "/v1/chat/completions",
                           {"model": "m", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "ultra"})
        self.assertEqual(s, 200)
        s, _, _ = self.req("POST", "/v1/chat/completions",
                           {"model": "m", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "bogus"})
        self.assertEqual(s, 400)
        # Non-thinking template: empty list and no reasoning_effort default
        plain = Path(self.tmp.name) / "plain.jinja"
        plain.write_text("{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")
        self.svc.template = ChatTemplate(plain)
        self.svc.default_effort = "high"
        h = json.loads(self.req("GET", "/health")[2])
        self.assertEqual(h["thinking_levels"], [])
        self.assertNotIn("reasoning_effort", h["defaults"])

    def test_context_range(self):
        s, _, b = self.req("GET", "/api/context")
        j = json.loads(b)
        self.assertEqual((s, j["context"], j["min"]), (200, 32768, CONTEXT_MIN))
        self.assertGreaterEqual(j["max"], 32768)
        self.assertEqual(j["tested"], 262144)                   # (the engine's tested top: the dashboard warns past it)

    def test_reload_changes_the_context_and_saves_it(self):
        s, _, b = self.req("POST", "/api/context", {"max_context": 65536})
        self.assertEqual(s, 202)
        j = self.wait_reload()
        self.assertEqual((j["reload"]["state"], j["context"]), ("done", 65536))
        args = json.loads(self.cfg.read_text())["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "65536")
        self.assertEqual(json.loads(self.cfg.read_text())["env"]["MANTISSA_KV_GB"], "20")   # the rest kept
        self.assertGreaterEqual(j["load_s"], 0.3)       # (how long that load took: the page's estimate of the next)
        # the setup's own size is kept for the Models page's "Reset to the setup's values", through later reloads
        self.assertEqual(json.loads(self.cfg.read_text())["installer"]["as_set_up"]["context"], 32768)
        self.req("POST", "/api/context", {"max_context": 16384})
        self.wait_reload()
        self.assertEqual(json.loads(self.cfg.read_text())["installer"]["as_set_up"]["context"], 32768)

    def test_metrics_list_the_drafters_that_run(self):
        # the Monitor's Speculation: the drafters this engine runs with, per model engine; empty = drafting is off
        from serve.server import speculation_modes
        cases = [
            ({"engine_kind": "qwen", "mtp": 1, "lookup": 3}, {}, ["MTP", "Lookup"]),
            ({"engine_kind": "qwen", "mtp": 1, "lookup": 0}, {}, ["MTP"]),
            ({"engine_kind": "qwen", "mtp": 0, "lookup": 0}, {}, []),
            ({"engine_kind": "qwen", "mtp": 0}, {"lookup": True}, ["Lookup"]),
            # the Qwen engine loads its MTP block either way: the command says which drafter drafts
            ({"mtp": 1}, {"args": ["--mtp", "m", "--dflash2", "d"]}, ["DFlash 2"]),
            ({"mtp": 1}, {"args": ["--mtp", "m", "--mtp-max-t", "1"]}, []),            # (Drafting off)
            ({"mtp": 1, "lookup": 3}, {"args": ["--mtp", "m", "--mtp-max-t", "1"]}, ["Lookup"]),
            ({"mtp": 1}, {"args": ["--mtp", "m", "--mtp-max-t", "3"]}, ["MTP"]),
            ({"mtp": 1}, {"args": ["--mtp", "m", "--dflash2", "d", "--draft-switch"]}, ["MTP", "DFlash 2"]),
            ({}, {"args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]}, ["MTP"]),            # (llama.cpp's)
            ({}, {"args": ["--spec-type", "draft-dflash,ngram-mod"]}, ["DFlash", "ngram-mod"]),
            ({}, {"args": ["--spec-type", "none"]}, []),
        ]
        for info, kw, want in cases:
            with self.subTest(info=info, kw=kw):
                self.assertEqual(speculation_modes(info, **kw), want)
        s, _, b = self.req("GET", "/metrics")
        self.assertEqual(json.loads(b)["engine"]["speculation"], [])               # (the mock engine drafts nothing)
        self.engine.info.update(mtp=1)
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["engine"]["speculation"], ["MTP"])

    def test_a_page_that_shows_no_hardware_is_no_look(self):
        """`?hw=0` (the chat page's poll): the readings come, but the sampler is not woken to read the GPU again."""
        from types import SimpleNamespace
        looks = []
        self.svc.telemetry = SimpleNamespace(snapshot=lambda look=True: looks.append(look) or
                                             {"now": {"gpu_util": 3}, "history": {}, "static": {}})
        for path in ("/metrics", "/metrics?hw=0", "/metrics?requests=all&hw=0", "/metrics?requests=all"):
            s, _, b = self.req("GET", path)
            self.assertEqual((s, json.loads(b)["hardware"]["gpu_util"]), (200, 3))
        self.assertEqual(looks, [True, False, False, True])

    def test_stat_lines_carry_the_draft_counts_and_the_ssd_bytes(self):
        # the engine's STAT lines: live draft_acc / draft_off and disk_gb reach the
        # Monitor's tiers.now as numbers
        class Stub:
            pass
        eng = Stub()
        StrataEngine._parse_stat(eng, "STAT tok_s=31.20 vram_hit=0.9100 vram_used=300 ram_used=500 ram_gb=20.3 "
                                      "vram_gb=12.5 disk_gb=31.4 draft_acc=124 draft_off=200")
        self.assertEqual((eng.stat["draft_acc"], eng.stat["draft_off"], eng.stat["disk_gb"]), (124.0, 200.0, 31.4))
        self.engine.stat = dict(eng.stat)
        now = json.loads(self.req("GET", "/metrics")[2])["tiers"]["now"]
        self.assertEqual((now["draft_acc"], now["draft_off"], now["disk_gb"]), (124.0, 200.0, 31.4))

    def test_requests_carry_the_drafts_offered_and_kept(self):
        # the page's last-answer acceptance: the engine's DONE counts reach the request row, None when it reported none
        self.engine.last = None
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        row = json.loads(self.req("GET", "/metrics")[2])["requests"][0]
        self.assertIn("drafts_offered", row)
        self.assertIn("spec_off", row)
        self.assertFalse(row["spec_off"])

    def test_chat_gets_503_while_reloading(self):
        os.environ["MANTISSA_MOCK_RELOAD_S"] = "1.5"
        self.req("POST", "/api/context", {"max_context": 16384})
        s, h, b = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 503)
        self.assertEqual(h.get("Retry-After"), "30")
        self.assertIn("reloading", json.loads(b)["error"]["message"])
        s, _, b = self.req("GET", "/health")
        self.assertEqual(json.loads(b)["status"], "reloading")
        self.wait_reload()
        s, _, _ = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)

    def test_out_of_range_and_foreign_pages_are_refused(self):
        s, _, _ = self.req("POST", "/api/context", {"max_context": 100})
        self.assertEqual(s, 400)
        s, _, _ = self.req("POST", "/api/context", {"max_context": 65536}, {"Origin": "http://evil.example"})
        self.assertEqual(s, 403)
        r = urllib.request.Request(self.base + "/api/context", method="POST", data=b"max_context=65536",
                                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=10)
        self.assertEqual(cm.exception.code, 415)
        cm.exception.close()

    def test_report_leaves_secrets_out(self):
        s, h, b = self.req("GET", "/api/report")
        text = b.decode()
        self.assertEqual(s, 200)
        self.assertIn("Mantissa", text)
        self.assertIn("MANTISSA_KV_GB", text)   # (a config's settings under the names users see)
        self.assertNotIn("secret", text)

    def test_report_says_where_the_time_goes(self):
        """One paste is enough: the drafting on, the last answers' speeds, and the engine's start-up facts once each."""
        import tempfile
        log = Path(tempfile.mkdtemp()) / "engine.log"
        log.write_text("\n".join(
            ["mantissa generate: expert cache auto: 4.10 GiB free, 700 MiB reserved -> 2100 slots",
             "mantissa generate: PCIe probe: 6.2 GB/s host->device (best of 3) -> pcie_frac 0.00 (default 0.55)",
             "mantissa generate: this CPU has no AVX-512: the expert kernels run on AVX-2 (multi-token)",
             "mantissa generate: CPU expert kernels: AVX-2 yes, AVX-512 no, AVX-VNNI no",
             "mantissa decode timing: 40 windows, avg T 8.00, 3.10 tokens/window, 61.20 ms/window = verify 50.10 "
             "(GPU-reach wait 30.20 + per-layer host 9.90 [plan 1.00 actq 0.50 jobs 0.40 CPU 8.00] + stage 0.10) + "
             "commit/emit 6.00 + draft 5.10; per layer-window: CPU experts 30.00 (40.00 entries), VRAM hits 9.00, PCIe 0.00; "
             "CPU expert reads 14.2 GB/s"] +
            ["mantissa verify: captured the 8-token window (upload no error, sync no error)"] * 50 +
            ["mantissa serve: decode expert cache hit rate: 20.1% (10 hits / 50 lookups)",
             "mantissa serve: decode expert cache hit rate: 22.4% (12 hits / 53 lookups)"]), encoding="utf-8")
        old_log, old_hist = getattr(self.svc.engine, "log_path", None), list(self.svc.history)
        self.svc.engine.log_path = str(log)
        self.svc.history.append({"prompt_tokens": 2500, "reused": 0, "prefill_tok_s": 900.0, "output_tokens": 256,
                                 "decode_tok_s": 49.6, "hit_rate": 0.21, "drafts_offered": 700, "drafts_accepted": 350,
                                 "spec_off": False})
        try:
            _, _, b = self.req("GET", "/api/report")
        finally:
            if old_log is None:
                del self.svc.engine.log_path
            else:
                self.svc.engine.log_path = old_log
            self.svc.history.clear()
            self.svc.history.extend(old_hist)
        text = b.decode()
        self.assertIn("Drafting: ", text)
        self.assertIn("2500 / 0 / 900.0 -> 256 / 49.6 / 0.210 / 350 of 700", text)
        self.assertIn("2100 slots", text)
        self.assertIn("PCIe probe: 6.2 GB/s", text)
        self.assertIn("no AVX-512", text)
        self.assertIn("AVX-VNNI no", text)
        self.assertIn("40 windows, avg T 8.00", text)
        self.assertIn("CPU expert reads 14.2 GB/s", text)
        self.assertIn("22.4%", text)
        self.assertNotIn("20.1%", text)                 # (the same line again: only the latest)
        facts = text.split("Engine facts")[1].split("\n\n")[0]
        self.assertNotIn("captured the 8-token window", facts)

    def test_report_names_no_user_and_shows_a_repeat_once(self):
        """People paste the report in public: the user's folders as placeholders, the log's lines once each."""
        home = str(Path.home())
        cfg = json.loads(self.cfg.read_text())
        cfg["args"] = ["--pack", str(Path(home) / "models" / "q" / "pack"), "--api-key", "k3y"]
        self.cfg.write_text(json.dumps(cfg))
        log = Path(self.tmp.name) / "engine.log"
        arena = "mantissa generate: expert arena: large pages refused (VirtualAlloc error 1450)"
        log.write_text("\n".join(["mantissa verify: captured the 2-token window (upload no error, sync no error)",
                                  arena] * 5 + [f"opened {home}/models/q/x.gguf: failed"]) + "\n")
        self.engine.log_path = str(log)
        try:
            s, _, b = self.req("GET", "/api/report")
        finally:
            del self.engine.log_path
        text = b.decode()
        self.assertEqual(s, 200)
        self.assertNotIn(home, text)
        self.assertNotIn("k3y", text)
        self.assertIn("models/q/pack", text)
        self.assertIn(arena + "  (5 times)", text)
        self.assertNotIn("captured the", text)
        self.assertIn("/models/q/x.gguf: failed", text)

    def test_token_count_matches_the_prompt(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello there"},
                {"role": "assistant", "content": "Hi! How can I help?"}, {"role": "user", "content": "count me"}]
        s, _, b = self.req("POST", "/api/tokens", {"messages": msgs, "reasoning_effort": "high"})
        j = json.loads(b)
        from serve.frontend import openai_to_messages
        m, tools, kw = openai_to_messages({"messages": msgs, "reasoning_effort": "high"})
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, j["tokens"], j["approximate"]), (200, len(ids), False))
        s, _, b = self.req("POST", "/api/tokens", {"messages": msgs + [{"role": "user", "content": [
            {"type": "text", "text": "and this"}, {"type": "image_url", "image_url": {"url": "data:,"}}]}]})
        self.assertTrue(json.loads(b)["approximate"])

    def test_a_files_text_is_counted_alone(self):
        """{"text": ...}: a file's tokens before the page attaches it (its special tokens' text read as text), with the
        context it is measured against."""
        text = "\\section{Fisica} \u00e8 <|im_end|>" * 50
        s, _, b = self.req("POST", "/api/tokens", {"text": text})
        j = json.loads(b)
        self.assertEqual((s, j["tokens"], j["max_context"]),
                         (200, len(ByteTokenizer().encode(text, parse_special=False)), self.svc.engine.max_context))

    def test_tokenize_and_detokenize(self):
        """POST /tokenize and /detokenize in llama.cpp's and vLLM's forms: a text's ids (its special tokens' text as
        those tokens unless parse_special is false), a chat request's prompt as prepare() makes it, and the text back."""
        tok = ByteTokenizer()
        s, _, b = self.req("POST", "/tokenize", {"content": "hi<|im_end|>"})
        self.assertEqual((s, json.loads(b)["tokens"]), (200, tok.encode("hi<|im_end|>", parse_special=True)))
        s, _, b = self.req("POST", "/tokenize", {"model": "m", "prompt": "hi<|im_end|>", "parse_special": False})
        j = json.loads(b)
        self.assertEqual((j["tokens"], j["count"]), (tok.encode("hi<|im_end|>"), len("hi<|im_end|>")))
        self.assertEqual(j["max_model_len"], self.svc.engine.max_context)
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "count me"}]
        s, _, b = self.req("POST", "/tokenize", {"messages": msgs, "reasoning_effort": "high"})
        from serve.frontend import openai_to_messages
        m, tools, kw = openai_to_messages({"messages": msgs, "reasoning_effort": "high"})
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, json.loads(b)["tokens"]), (200, ids))
        s, _, b = self.req("POST", "/detokenize", {"tokens": ids})
        j = json.loads(b)
        self.assertEqual((s, j["content"]), (200, tok.decode(ids)))
        self.assertEqual(j["prompt"], j["content"])
        for path, body in (("/tokenize", {"content": 3}), ("/tokenize", {}), ("/detokenize", {"tokens": [1, -1]}),
                           ("/detokenize", {"tokens": "1,2"})):
            s, _, _ = self.req("POST", path, body)
            self.assertEqual(s, 400, (path, body))

    def test_peak_decode_speed(self):
        # the Monitor's peak decode: the fastest answer since the server started, of PEAK_MIN_TOKENS tokens or more
        from serve.server import PEAK_MIN_TOKENS
        s, _, b = self.req("GET", "/metrics")
        self.assertIsNone(json.loads(b)["totals"]["peak_decode"])
        end = self.engine.script[-1:]                                  # (its end-of-turn token)
        self.engine.script = self.engine.scripts[0] = ByteTokenizer().encode("</think>\n\n" + "a long enough answer " * 3) + end
        self.engine.tok_s = 4000
        rows = []
        for _ in range(3):
            self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            rows.append(json.loads(self.req("GET", "/metrics")[2])["requests"][0])
        peak = json.loads(self.req("GET", "/metrics")[2])["totals"]["peak_decode"]
        top = max(rows, key=lambda r: r["decode_tok_s"])
        self.assertEqual((peak["tok_s"], peak["tokens"], peak["time"]), (top["decode_tok_s"], top["output_tokens"], top["time"]))
        self.assertGreaterEqual(peak["tokens"], PEAK_MIN_TOKENS)
        _, _, b = self.req("GET", "/metrics/prometheus")
        self.assertIn(f"mantissa:decode_peak_tokens_seconds {peak['tok_s']}", b.decode())
        # a short answer, however fast, is not the peak
        self.engine.tok_s = 400000
        self.req("POST", "/v1/chat/completions", {"model": "m", "max_tokens": 5,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["totals"]["peak_decode"], peak)

    def test_peak_decode_follows_the_live_figure(self):
        # a live Decode reading above the peak is the peak in the same /metrics answer (the owner's screenshot: 30.0
        # live, peak 27.8), rounded as shown; a reading before PEAK_MIN_TOKENS tokens is not
        from serve.server import PEAK_MIN_TOKENS, RequestStat
        svc, now = self.svc, time.time()
        svc.totals["peak_decode"] = {"tok_s": 27.8, "tokens": 400, "time": now - 60}
        r = RequestStat()
        r.first_token = now - 10
        with svc.status_lock:
            svc.status.update(busy=True, generated=PEAK_MIN_TOKENS - 1)
            svc.current_requests.add(r)
            svc.latest_request = r
        try:
            r.base = (now - 1, 0); r.samples.append((now, PEAK_MIN_TOKENS - 1))   # 31 tok/s, but only 31 tokens
            m = json.loads(self.req("GET", "/metrics")[2])
            self.assertEqual(m["totals"]["peak_decode"]["tok_s"], 27.8)
            for k, n in enumerate((300, 330, 310)):                   # 300, 330, 310 tok/s live, one a reading
                r.samples.clear(); r.base = (time.time() - 1, 1000 * k); r.samples.append((time.time(), 1000 * k + n))
                m = json.loads(self.req("GET", "/metrics")[2])
                self.assertGreaterEqual(m["totals"]["peak_decode"]["tok_s"], m["live"]["tok_s"])
            self.assertAlmostEqual(m["totals"]["peak_decode"]["tok_s"], 330, delta=2)
            self.assertEqual(m["totals"]["peak_decode"]["tokens"], 1330)
            self.assertEqual(round(m["totals"]["peak_decode"]["tok_s"], 1), m["totals"]["peak_decode"]["tok_s"])
        finally:
            with svc.status_lock:
                svc.status.update(busy=False)
                svc.current_requests.discard(r)

    def test_requests_record_their_api(self):
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        s, _, b = self.req("GET", "/metrics")
        self.assertEqual(json.loads(b)["requests"][0]["api"], "openai")


class Port(unittest.TestCase):
    """The dashboard's Port: saved into the config and Mantissa's start script for it; a busy, a reserved or the same port is
    refused with nothing saved; only Mantissa's own page may move the server.  (No restart here: mantissa.py did not start this
    server, so the port applies from the next start - the restart itself is mantissa.py's RESTART_EXIT, tested there.)"""

    def setUp(self):
        os.environ.pop("MANTISSA_RESTART_ON_UPDATE", None)
        Dashboard.setUp(self)
        self.script = Path(self.tmp.name) / "run-mantissa-test.bat"
        self.script.write_bytes(b"@echo off\r\npython mantissa.py --config " + str(self.cfg).encode() + b" --port 8080 %*\r\n")

    tearDown = Dashboard.tearDown
    req = Dashboard.req

    @staticmethod
    def free_port():
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def test_saved_and_reported(self):
        s, _, b = self.req("GET", "/api/port")
        info = json.loads(b)
        self.assertEqual((s, info["port"], info["restarts"]), (200, self.httpd.server_address[1], False))
        n = self.free_port()
        s, _, b = self.req("POST", "/api/port", {"port": n})
        self.assertEqual((s, json.loads(b)), (202, {"port": n, "restarts": False}))
        self.assertEqual(json.loads(self.cfg.read_text())["port"], n)
        self.assertEqual(json.loads(self.cfg.read_text())["args"][-1], "32768")   # (the rest kept)
        self.assertIn(f"--port {n} %*\r\n".encode(), self.script.read_bytes())   # (CR LF kept)

    def test_refused_with_nothing_saved(self):
        import socket
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        try:
            for port in (busy.getsockname()[1], 80, self.httpd.server_address[1], "x"):
                s, _, b = self.req("POST", "/api/port", {"port": port})
                self.assertEqual(s, 400, port)
        finally:
            busy.close()
        s, _, _ = self.req("POST", "/api/port", {"port": self.free_port()}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        self.assertNotIn("port", json.loads(self.cfg.read_text()))
        self.assertIn(b"--port 8080 %*", self.script.read_bytes())


class ContextCost(unittest.TestCase):
    """A context change rewrites the engine's command."""

    def test_set_context_rewrites_the_command(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.spawn = ("strata", ["--pack", "p", "--max-context", "32768"], None, None, None)
        eng.set_context(131072)
        self.assertEqual(eng.spawn[1], ["--pack", "p", "--max-context", "131072"])

    def test_a_reload_quits_the_engine_before_it_starts_again(self):
        # the reload ends the engine with QUIT (close: it frees its GPU memory and saves what it learned), not with a
        # request's STOP, after which restart() killed it; an engine already gone is not asked
        from types import SimpleNamespace
        from serve.server import Service
        for alive in (True, False):
            with self.subTest(alive=alive):
                calls = []
                eng = SimpleNamespace(alive=lambda: alive, close=lambda: calls.append("close"),
                                      stop=lambda: calls.append("stop"), set_context=lambda n: calls.append(f"ctx {n}"),
                                      restart=lambda: calls.append("restart"))
                Service._restart_with(SimpleNamespace(engine=eng, warm_up=lambda: calls.append("warm"),
                                                      _fit_kv=lambda n: calls.append(f"kv {n}")), 65536)
                self.assertEqual(calls, (["close"] if alive else []) + ["ctx 65536", "kv 65536", "restart", "warm"])
                self.assertTrue(eng.ended)
        self.assertNotIn("timeout", __import__("inspect").signature(StrataEngine.stop).parameters)   # (one stop())

    def test_a_reload_places_the_kv_for_the_new_size(self):
        # Qwen4 on an 8 GB card at 1M: the next start streams its KV from RAM (2.0.2 kept --kv-streaming off, and the
        # engine did not start), in the command and in the run config the next start reads
        from types import SimpleNamespace
        from unittest import mock
        from serve import models as M
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mantissa-qwen4-35b.json"
            args = ["--pack", "p", "--max-context", "131072", "--kv", "nvfp4", "--kv-streaming", "off"]
            p.write_text(json.dumps({"exe": "mantissa", "args": args, "gpu": [0], "model_name": "qwen4-35b-a3b",
                                     "installer": {"family": "qwen", "qwen_quant": "qwen4-35b-gsq-iq3_xxs"}}))
            eng = StrataEngine.__new__(StrataEngine)
            eng.spawn = ("mantissa", list(args), None, None, None)
            svc = SimpleNamespace(engine=eng, config_path=str(p))
            with mock.patch.object(M, "machine_gpus", return_value=[{"index": 0, "vram_gb": 8.0}]):
                eng.set_context(1048576)
                Service._fit_kv(svc, 1048576)
                Service._save_context(svc, 1048576)
            want = ["--pack", "p", "--max-context", "1048576", "--kv", "nvfp4", "--kv-resident", "20480"]
            self.assertEqual(eng.spawn[1], want)
            self.assertEqual(json.loads(p.read_text())["args"], want)


GB = 2**30
# one 24 GB card with a drafter, as its start measured it (CUDA0 VRAM before the expert pool ...)
LINE = ("VRAM dev=0 pci=0000:01:00.0 total=25296896000 free=751828992 weights=6678575104 kv=665719603 kv_ram=0 "
        "act=107374182 drafter=751828992 window=246415360 pool=15536793108 tail=7945689497 borrow=7945689497 "
        "vision=0 slots=1231 ctx=32768 layers=0-45\n")


class GpuMap(unittest.TestCase):
    """What fills each GPU: the engine's VRAM lines, joined with NVML's cards and processes (serve/gpu_map.py)."""

    def setUp(self):
        from serve import gpu_map
        self.gm = gpu_map
        self.r = gpu_map.parse(LINE)

    def card(self, used, procs, index=0, pci="0000:01:00"):
        return {"index": index, "pci": pci, "name": "NVIDIA GeForce RTX 3090", "used": used, "total": 25296896000,
                "procs": procs}

    def test_parse(self):
        self.assertEqual((self.r["dev"], self.r["pci"], self.r["layers"], self.r["slots"]), (0, "0000:01:00", [0, 45], 1231))
        self.assertEqual(self.r["pool"], 15536793108)
        self.assertIsNone(self.gm.parse("INFO context=32768"))
        self.assertEqual(self.gm.pci_key("00000000:0A:00.0"), "0000:0a:00")

    def test_helper_pool_is_accounted_separately_from_drafter_and_rest(self):
        helper = 20_000_000_000
        r = self.gm.parse(f"VRAM dev=2 pci=0000:0f:00.0 total={32 * GB} free={5 * GB} "
                          f"weights=0 kv=0 act=0 drafter={4 * GB} pool=0 helper={helper} slots=0 layers=-1--1")
        (g,) = self.gm.view([r], [], engine_pid=100)
        self.assertEqual(g["parts"]["helper"], helper)
        self.assertEqual(g["parts"]["drafter"], 4 * GB)
        self.assertEqual(g["parts"]["rest"], 23 * GB - helper)
        self.assertIsNone(g["layers"])
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])
        merged = self.gm.merge([r, dict(dev=2, helper=1024, free=5 * GB)])
        self.assertEqual(merged[0]["helper"], helper + 1024)

    def test_helper_pool_and_primary_pool_on_one_card_do_not_overlap(self):
        r = dict(self.r, helper=2 * GB)
        engine = sum(r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool", "helper"))
        card = dict(self.card(engine + GB, {100: engine + GB}), total=32 * GB)
        (g,) = self.gm.view([r], [card], engine_pid=100)
        self.assertEqual(g["parts"]["helper"], 2 * GB)
        self.assertEqual(g["parts"]["pool"], r["pool"])
        self.assertEqual(g["parts"]["rest"], GB)
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])

    def test_nvml_tells_the_engine_from_other_programs(self):
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own, other = engine + 400 * 2**20, 600 * 2**20
        (g,) = self.gm.view([self.r], [self.card(own + other, {100: own, 200: other})], engine_pid=100)
        self.assertEqual((g["index"], g["measured"]), (0, "nvml"))
        self.assertEqual(g["parts"]["rest"], 400 * 2**20)        # the CUDA context and the small buffers
        self.assertEqual(g["parts"]["other"], other)
        self.assertEqual(g["parts"]["drafter"], self.r["drafter"] + self.r["window"])
        self.assertEqual(g["free"], g["total"] - own - other)
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])

    def test_the_drivers_reserve_is_not_another_program(self):
        # (9 GPUs, the engine alone on each: NVML's used memory ~0.58 GB beyond its process - the driver's reserve)
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own, reserve = engine + 500 * 2**20, 590 * 2**20
        (g,) = self.gm.view([self.r], [self.card(own + reserve, {100: own})], engine_pid=100)
        self.assertEqual((g["parts"]["other"], g["parts"]["rest"]), (0, 500 * 2**20 + reserve))

    def test_found_by_pci_not_by_place(self):
        cards = [self.card(1 * GB, {}, index=0, pci="0000:02:00"), self.card(23 * GB, {100: 22 * GB}, index=1)]
        (g,) = self.gm.view([self.r], cards, engine_pid=100)
        self.assertEqual(g["index"], 1)

    def test_without_nvml_the_start_measurement(self):
        (g,) = self.gm.view([self.r], [], engine_pid=100)
        start = self.r["total"] - self.r["free"]
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        self.assertEqual((g["measured"], g["parts"]["rest"], g["parts"]["other"]), ("start", start - engine, 0))
        self.assertEqual(g["free"], self.r["free"])

    def test_the_vision_encoder_has_the_tail(self):
        r = dict(self.r, vision=self.r["tail"])
        engine = sum(r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool")) - r["tail"]
        own, enc = engine + 400 * 2**20, r["tail"] - 50 * 2**20
        (g,) = self.gm.view([r], [self.card(own + enc, {100: own, 300: enc})], 100, vision_pid=300, vision_lent=True)
        self.assertTrue(g["vision_lent"])
        self.assertEqual((g["parts"]["pool"], g["parts"]["vision"]), (r["pool"] - r["tail"], enc))
        self.assertEqual(g["parts"]["other"], 0)

    def test_a_vision_tower_in_the_engines_process(self):
        # (the tower on the first GPU inside the engine - vision_own, not a pool tail lent to another process)
        r = dict(self.r, vision_own=318 * 2**20)
        engine = sum(r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own = engine + r["vision_own"] + 400 * 2**20
        (g,) = self.gm.view([r], [self.card(own, {100: own})], engine_pid=100)
        self.assertEqual((g["parts"]["vision"], g["vision_own"]), (r["vision_own"], r["vision_own"]))
        self.assertEqual((g["parts"]["rest"], g["parts"]["other"]), (400 * 2**20, 0))   # the CUDA context, not vision
        (s,) = self.gm.view([r], [], engine_pid=100)             # (no NVML: the start's measurement)
        self.assertEqual(s["parts"]["vision"], r["vision_own"])
        self.assertEqual(sum(s["parts"].values()) + s["free"], s["total"])

    def test_an_engine_run_through_a_launcher(self):
        # (the engine's command a script that runs `nsys launch` (pid 63), which starts the engine (85) as a grandchild:
        # NVML lists 85 - found among the launcher's tree; the launcher's pid alone found nothing, and the engine's own
        # growth since the start's measurement was drawn as other programs)
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own, reserve, other = engine + 500 * 2**20, 128 * 2**20, 600 * 2**20
        tree = {63, 84, 85}
        (g,) = self.gm.view([self.r], [self.card(own + reserve, {85: own})], engine_pid=tree)
        self.assertEqual((g["measured"], g["parts"]["other"], g["parts"]["rest"]), ("nvml", 0, 500 * 2**20 + reserve))
        (g,) = self.gm.view([self.r], [self.card(own + reserve + other, {85: own, 200: other})], engine_pid=tree)
        self.assertEqual((g["parts"]["other"], g["parts"]["rest"]), (other, 500 * 2**20 + reserve))   # a real one
        r = dict(self.r, vision=self.r["tail"])                  # (the on-demand encoder, run through one too)
        enc = r["tail"] - 50 * 2**20
        own = engine - r["tail"] + 400 * 2**20
        (g,) = self.gm.view([r], [self.card(own + enc, {85: own, 301: enc})], tree, vision_pid={300, 301},
                            vision_lent=True)
        self.assertEqual((g["parts"]["vision"], g["parts"]["other"], g["parts"]["rest"]), (enc, 0, 400 * 2**20))

    def test_the_engine_not_listed_the_start_measurement(self):
        # (NVML lists the engine under a pid the server can't name - a pid namespace it does not share: the card is
        # drawn from the start's measurement, as without NVML)
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        (g,) = self.gm.view([self.r], [self.card(engine + GB, {450462: engine + GB})], engine_pid=65)
        start = self.r["total"] - self.r["free"]
        self.assertEqual((g["measured"], g["parts"]["rest"]), ("start", start - engine))

    def test_never_more_than_the_card(self):
        (g,) = self.gm.view([self.r], [self.card(26 * GB, {100: 25 * GB, 200: 2 * GB})], engine_pid=100)
        self.assertLessEqual(sum(g["parts"].values()), g["total"])
        self.assertEqual(g["free"], 0)

    def test_prompt_buffers_and_tensor_parallel(self):
        # (--tp 8: a 5060 Ti of the group of 8 - its prompt chunks' buffers and tensor parallel's copies told apart,
        # lines without them read as none)
        r = self.gm.parse("VRAM dev=3 pci=0000:05:00.0 total=16610951168 free=301989888 weights=268435456 kv=33554432 "
                          "kv_ram=0 act=134217728 drafter=0 window=0 pool=13421772800 tail=0 borrow=0 vision=0 "
                          "vision_own=0 prompt=1610612736 tp=805306368 tp_n=8 slots=3343 ctx=262144 layers=3-39")
        (g,) = self.gm.view([r], [], engine_pid=100)
        self.assertEqual((g["parts"]["prompt"], g["parts"]["tp"], g["tp_n"]), (1610612736, 805306368, 8))
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])
        (h,) = self.gm.view([self.r], [], engine_pid=100)
        self.assertEqual((h["parts"]["prompt"], h["parts"]["tp"], h["tp_n"]), (0, 0, 0))

    def test_tensor_parallel_room_is_the_groups_least_free(self):
        # (a --tp 2 pair holds the same expert slots: the 8 GB GPU 1 has beyond GPU 0's 1 GB give no expert more)
        def line(dev, free, layers):
            return self.gm.parse(f"VRAM dev={dev} pci=0000:0{dev + 1}:00.0 total={24 * GB} free={free} weights={GB} "
                                 f"kv=0 kv_ram=0 act=0 drafter=0 window=0 pool={10 * GB} tail=0 borrow=0 vision=0 "
                                 f"vision_own=0 prompt=0 tp=0 tp_n=2 slots=2000 ctx=65536 layers={layers}")
        a, b, c, d = self.gm.view([line(0, GB, "0-20"), line(1, 9 * GB, "0-20"), line(2, 5 * GB, "21-42"),
                                   line(3, 3 * GB, "21-42")], [], engine_pid=100)
        self.assertEqual((a["tp_group"], b["tp_group"], c["tp_group"], d["tp_group"]), (0, 0, 2, 2))
        self.assertEqual((a["tp_room"], b["tp_room"]), (a["free"], a["free"]))
        self.assertGreater(b["free"] - b["tp_room"], 7 * GB)
        self.assertEqual((c["tp_room"], d["tp_room"]), (d["free"], d["free"]))
        (h,) = self.gm.view([self.r], [], engine_pid=100)        # (no group: as before)
        self.assertNotIn("tp_room", h)

    def test_two_parts_on_one_card_add_up(self):
        a = dict(self.r, layers=[0, 20], slots=500)
        b = dict(self.r, layers=[20, 45], slots=700, free=self.r["free"] - GB)
        (m,) = self.gm.merge([a, b])
        self.assertEqual((m["layers"], m["slots"], m["pool"], m["free"]), ([0, 45], 1200, 2 * self.r["pool"], b["free"]))

    def test_metrics_carry_it(self):
        from types import SimpleNamespace
        tok = ByteTokenizer()
        eng = MockEngine(tok, "hi", max_context=32768)
        eng.vram, eng.proc = [self.r], SimpleNamespace(pid=100)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        card = self.card(24 * GB, {100: 23 * GB})
        svc.telemetry = SimpleNamespace(snapshot=lambda look=True: {"now": {"gpu_mem_used": 24 * GB, "vram": [card]},
                                                          "history": {}, "static": {}})
        m = svc.metrics()
        self.assertNotIn("vram", m["hardware"])                  # (the processes stay in the server)
        self.assertEqual(m["gpu_map"][0]["slots"], 1231)
        json.dumps(m)
        eng.vram = []
        self.assertIsNone(svc.metrics()["gpu_map"])             # (an engine without VRAM lines: no card)

    def test_later_lines_follow_a_picture(self):
        """The engine prints its VRAM lines again when a picture's room is lent to its vision tower and when it is given
        back: the map of that GPU follows them, the others stay."""
        from types import SimpleNamespace
        from serve.server import StrataEngine
        other = dict(self.r, dev=1, pci="0000:02:00")
        eng = SimpleNamespace(vram=[self.r, other])
        lent = LINE.replace("vision=0", "vision=0 vision_own=334495744").replace("pool=15536793108", "pool=15202297364")
        StrataEngine._vram_line(eng, lent)
        self.assertEqual((eng.vram[0]["vision_own"], eng.vram[0]["pool"], eng.vram[1]), (334495744, 15202297364, other))
        StrataEngine._vram_line(eng, LINE)
        self.assertEqual(eng.vram, [self.r, other])
        StrataEngine._vram_line(eng, "VRAM nonsense\n")      # (not a GPU's line: nothing changes)
        self.assertEqual(eng.vram, [self.r, other])


class GpuRelease(unittest.TestCase):
    """A reload starts the new engine only once the GPUs have dropped the old one (its memory is freed after it ends)."""

    def test_waits_until_no_gpu_lists_the_engine(self):
        from unittest import mock
        from serve import server as SV, telemetry as T
        seen = [{4242, 7}, {4242, 7}, {7}]
        with mock.patch.object(T, "gpu_pids", side_effect=lambda: seen.pop(0) if len(seen) > 1 else seen[0]), \
                mock.patch.object(SV.time, "sleep") as sleep, \
                mock.patch.object(SV.sys, "platform", "linux"):
            SV.wait_gpu_release(4242, timeout=30)
        self.assertEqual(seen, [{7}])
        self.assertEqual(sleep.call_count, 2)

    def test_without_nvml_a_short_wait(self):
        from unittest import mock
        from serve import server as SV, telemetry as T
        with mock.patch.object(T, "gpu_pids", return_value=None), mock.patch.object(SV.time, "sleep") as sleep, \
             mock.patch.object(SV.sys, "platform", "linux"):
            SV.wait_gpu_release(4242)
        sleep.assert_called_once()


class NvmlPids(unittest.TestCase):
    """The GPU map finds an engine run through a launcher: NVML lists a process the launcher started, not it."""

    def test_its_own_pid_when_listed_or_nothing_is(self):
        from unittest import mock
        from serve import server as SV
        with mock.patch.dict(sys.modules, {"psutil": None}):     # (nothing is looked up then)
            self.assertEqual(SV.nvml_pids(85, {85, 200}), {85})
            self.assertEqual(SV.nvml_pids(63, set()), {63})
            self.assertEqual(SV.nvml_pids(None, {85}), set())
            self.assertEqual(SV.nvml_pids(63, {85}), {63})        # (no psutil: the pid alone)

    def test_the_processes_a_launcher_started(self):
        try:
            import psutil
        except ImportError:
            self.skipTest("psutil is not installed")
        import subprocess
        from serve import server as SV
        # (a launcher that does not exec: python starting python, which sleeps)
        launcher = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; subprocess.run([sys.executable, "
                                     "'-c', 'import sys, time; print(flush=True); time.sleep(60)'])"],
                                    stdout=subprocess.PIPE, text=True)
        try:
            launcher.stdout.readline()                           # (the grandchild runs)
            pids = SV.nvml_pids(launcher.pid, {1 << 30})
            self.assertIn(launcher.pid, pids)
            self.assertGreater(len(pids), 1)                     # (and the grandchild: a venv's on Windows, more)
        finally:
            for p in psutil.Process(launcher.pid).children(recursive=True):
                p.kill()
            launcher.kill()
            launcher.wait()
            launcher.stdout.close()


class Offline(unittest.TestCase):
    """The page works without the internet: its scripts, styles, fonts and icons are all in serve/web (Preact, htm,
    Mermaid and Lucide vendored with their notices) - nothing is loaded from another host."""
    WEB = ROOT / "serve" / "web"

    def test_nothing_loaded_from_the_network(self):
        import re
        remote = re.compile(r"""(?:\b(?:src|href|action)\s*=\s*|\burl\(\s*|\bfrom\s+|\bimport\s*\(\s*|"""
                            r"""\bfetch\(\s*|@import\s+|new\s+(?:WebSocket|EventSource|Worker)\(\s*)["'`]?(?:https?:)?//""",
                            re.I)
        found = []
        for p in sorted(self.WEB.rglob("*")):
            if p.suffix not in (".js", ".css", ".html", ".svg", ".webmanifest"):
                continue
            # (a library's licence notices name where its parts come from: a comment loads nothing)
            text = re.sub(r"/\*!.*?\*/", lambda m: "\n" * m[0].count("\n"), p.read_text(encoding="utf-8"), flags=re.S)
            for n, line in enumerate(text.splitlines(), 1):
                if remote.search(line) and "w3.org/" not in line:
                    found.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()[:120]}")
        self.assertEqual(found, [])

    def test_the_vendored_code_keeps_its_notices(self):
        self.assertIn("The MIT License", (self.WEB / "preact.js").read_text(encoding="utf-8")[:3000])
        self.assertIn("Apache License, Version 2.0", (self.WEB / "preact.js").read_text(encoding="utf-8")[:3000])
        self.assertIn("ISC License", (self.WEB / "LICENSE.lucide.txt").read_text(encoding="utf-8"))
        self.assertTrue((self.WEB / "fonts" / "OFL.txt").is_file())
        index = (self.WEB.parent / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("fonts.googleapis", index)


# the page's own modules in Node (skipped without it), the browser's few globals they touch at load stubbed out
PAGE_STUBS = """
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
globalThis.document = {documentElement: el, body: el, head: el, addEventListener: noop, querySelector: () => null,
                       createElement: () => el};
globalThis.window = globalThis; globalThis.addEventListener = noop;
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
const web = process.argv[2];
const st = await import(web + "/state.js"), sv = await import(web + "/server.js");
"""


@unittest.skipUnless(__import__("shutil").which("node"), "Node.js is not installed")
class PageLogic(unittest.TestCase):
    def node(self, body):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(PAGE_STUBS + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()], capture_output=True,
                               encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_the_poll_asks_the_hardware_only_where_it_is_shown(self):
        got = self.node("""
const out = {};
out.chat = sv.looksAtHardware({view: "chat", settings: null}, false);
out.monitor = sv.looksAtHardware({view: "monitor", settings: null}, false);
out.models = sv.looksAtHardware({view: "models", settings: null}, false);
out.settings = sv.looksAtHardware({view: "chat", settings: "about"}, false);
out.hidden = sv.looksAtHardware({view: "monitor", settings: null}, true);
out.urls = [sv.metricsUrl(false, true), sv.metricsUrl(false, false), sv.metricsUrl(true, false), sv.metricsUrl(true, true)];
console.log(JSON.stringify(out));""")
        self.assertEqual({k: got[k] for k in ("chat", "monitor", "models", "settings", "hidden")},
                         {"chat": False, "monitor": True, "models": True, "settings": True, "hidden": False})
        self.assertEqual(got["urls"], ["metrics", "metrics?hw=0", "metrics?requests=all&hw=0", "metrics?requests=all"])

    def test_the_update_card_offers_then_folds_and_shows_progress(self):
        got = self.node("""
const kept = {};
localStorage.getItem = (k) => (k in kept ? kept[k] : null); localStorage.setItem = (k, v) => { kept[k] = v; };
const uc = await import(web + "/update-card.js");
const out = {};
const u = {newer: true, can_update: true, app: true, current: "2.0.1",
           latest: {version: "2.1.0", published: "2026-12-10T03:38:46Z", highlights: ["Faster"]}};
st.S.update = u; sv.announceUpdate(u); out.first = st.S.updateShow;
sv.updateLater(); out.later = [st.S.updateShow, kept["mantissa.update-later"]];
st.S.updateWatch = {to: "2.1.0", down: false, st: {phase: "downloading", got: 85 * 1048576, total: 202 * 1048576}};
out.down = sv.updateProgress(st.S.updateWatch, true);
out.inst = sv.updateProgress({to: "2.1.0", down: true}, true).text;
out.git = sv.updateProgress({to: "2.1.0", down: false}, false);
out.day = [uc.releaseDay("2026-12-10T03:38:46Z", new Date("2026-12-12")), uc.releaseDay("2025-03-02T10:00:00Z", new Date("2026-12-12")),
           uc.releaseDay("")];
out.lead = uc.firstSentence("**Mantissa 2.1.0: faster.** All of it is in the [CHANGELOG](https://x).");
console.log(JSON.stringify(out));""")
        self.assertEqual(got["first"], "card")
        self.assertEqual(got["later"], ["pill", '"2.1.0"'])          # (the next page shows the pill for that version)
        self.assertEqual(got["down"], {"text": "Downloading the update", "pct": 42, "size": "85 of 202 MB"})
        self.assertEqual(got["inst"], "Installing")
        self.assertEqual(got["git"], {"text": "Starting the update", "pct": None, "size": ""})
        self.assertEqual(got["day"], ["10 December", "2 March 2025", ""])
        self.assertEqual(got["lead"], "Mantissa 2.1.0: faster.")

    def test_the_tuning_card_says_how_long(self):
        got = self.node("""
const tc = await import(web + "/tune-card.js");
console.log(JSON.stringify([{seconds: 441}, {seconds: 50}, {seconds: null}].map((t) => tc.tuneLead(t, "Gemma 4 26B-A4B"))));""")
        self.assertEqual(got, [f"Gemma 4 26B-A4B may answer faster after {t} of measuring."
                               for t in ("about 7 minutes", "about 1 minute", "a few minutes")])

    def test_a_reply_quotes_the_text_selected(self):
        got = self.node("""
const r = await import(web + "/reply.js");
const q = [r.quoted("one\\n\\n\\n\\ntwo\\n"), r.quoted("a = 1\\n  b = 2", true), r.quoted("len(x)", true), r.quoted("a `b` c", true),
           r.quoted("```\\nx\\n```", true)];
console.log(JSON.stringify({q, said: [...q.map((x) => r.said(x + "\\n\\nwhy?")), r.said("> only a quote"), r.said("plain\\n> later"), r.said("")]}));""")
        self.assertEqual(got["q"], ["> one\n>\n> two", "```\na = 1\n  b = 2\n```", "> `len(x)`", "> `` a `b` c ``",
                                    "````\n```\nx\n```\n````"])
        self.assertEqual(got["said"], ["why?"] * 5 + ["> only a quote", "plain\n> later", ""])

    def test_a_reply_leaves_the_message_box_as_it_is(self):
        got = self.node("""
const {S} = await import(web + "/state.js");
const ch = await import(web + "/chats.js");
document.getElementById = () => null;
const out = {}, wait = () => new Promise((ok) => setTimeout(ok, 5));
const other = {id: "o", title: "Other", messages: []};
S.current = {id: "c", title: "T", messages: [{id: "1", role: "user", text: "q"}, {id: "2", role: "assistant", text: "a"}]};
S.chats = [S.current, other];
S.draft = "mine";
S.busy = {chat: other};                             // (another chat answers: it waits, and a second one joins it)
out.sent = [ch.sendReply("> a\\n\\none")]; await wait();
out.sent.push(ch.sendReply("> b\\n\\ntwo")); await wait();
out.waits = [S.waits.length, S.current.messages.length, S.current.messages[2].text, S.draft];
S.waits = []; S.current.messages.pop();
S.busy = {chat: S.current};                         // (this chat answers: at the next step)
out.sent.push(ch.sendReply("> a\\n\\nthree")); await wait();
out.queue = [ch.queueOf().map((x) => x.text), S.current.messages.length, S.draft];
S.busy.stopping = true;
out.refused = [ch.sendReply("x")];
S.busy = null; S.compacting = {chat: S.current};
out.refused.push(ch.sendReply("x"));
S.compacting = null; S.reload = {}; out.refused.push(ch.sendReply("x"));
S.reload = null; S.editIndex = 0; out.refused.push(ch.sendReply("x"));
console.log(JSON.stringify(out));
process.exit(0);""")
        self.assertEqual(got["sent"], [True, True, True])
        self.assertEqual(got["waits"], [1, 3, "> a\n\none\n\n> b\n\ntwo", "mine"])
        self.assertEqual(got["queue"], [["> a\n\nthree"], 2, "mine"])
        self.assertEqual(got["refused"], [False] * 4)

    def test_the_model_names_a_chat_from_its_start(self):
        got = self.node("""
const cn = await import(web + "/chat-names.js");
const u = (text) => ({role: "user", text}), a = (text, x = {}) => ({role: "assistant", text, ...x});
const out = {};
out.clean = ["Build che fallisce con link.exe", '"Carbonara per 4 persone".', "«Mail a Giulia»", "**Title:** Trip to Lisbon",
             "Titolo: Ricette veloci", "  # Weekend plans  ", "Viaggio in Italia 🇮🇹 ❤️",
             "<think>The user asks about pasta.</think>\\n\\nPasta for four", "Sure!\\n\\nBudget for March\\n", "", "🍝🍝",
             "Una conversazione molto lunga su come configurare la build del motore su Windows con link.exe"].map(cn.cleanTitle);
out.none = cn.namingExchanges([u("Scrivi uno script python per un gioco")]);
out.one = cn.namingExchanges([u("Scrivi uno script python per un gioco"), a("Ecco lo script.")]);
out.short = cn.namingExchanges([u("ciao"), a("Ciao! Come posso aiutarti?")]);
out.second = cn.namingExchanges([u("ciao"), a("Ciao!"), u("idee per il compleanno di Marta"), a("Ecco alcune idee.")]);
out.failed = cn.namingExchanges([u("Scrivi uno script python per un gioco"), a("", {error: "HTTP 500"})]);
out.late = cn.namingExchanges([u("uno due tre"), a("1"), u("quattro"), a("2"), u("cinque"), a("3")]);
const long = "x".repeat(5000);
out.prompt = cn.titlePrompt([["ciao", "Ciao!"], ["idee", long], ["third", "never sent"]]);
console.log(JSON.stringify(out));""")
        self.assertEqual(got["clean"], ["Build che fallisce con link.exe", "Carbonara per 4 persone", "Mail a Giulia",
                                        "Trip to Lisbon", "Ricette veloci", "Weekend plans", "Viaggio in Italia",
                                        "Pasta for four", "Budget for March", "", "",
                                        "Una conversazione molto lunga su come configurare la build"])
        self.assertIsNone(got["none"])
        self.assertEqual(got["one"], [["Scrivi uno script python per un gioco", "Ecco lo script."]])
        self.assertIsNone(got["short"])                    # (a word or two: the name waits for the second answer)
        self.assertEqual(len(got["second"]), 2)
        self.assertIsNone(got["failed"])
        self.assertIsNone(got["late"])                     # (named at its start, never later)
        self.assertIn("<user>\nciao\n</user>", got["prompt"])
        self.assertNotIn("never sent", got["prompt"])
        self.assertIn("x" * 800 + "…", got["prompt"])
        self.assertNotIn("x" * 801, got["prompt"])

    def test_presets_are_each_models_published_sampling(self):
        # Qwen4: its card's two sets (thinking on, off) and Exact; Inkling: its own (Unsloth's) and Exact; the built-in
        # defaults before the server names any are the model's own, not another's
        got = self.node("""
const out = {};
st.setFamily("qwen4-35b-a3b"); st.loadPrefs();
out.qwen = {names: st.PRESET_NAMES, temp: st.DEFAULTS.temperature, now: st.presetOf(st.P)};
st.savePrefs(st.presetPatch("instant"));
out.instant = {p: [st.P.temperature, st.P.top_p, st.P.top_k, st.P.presence_penalty, st.P.thinking], now: st.presetOf(st.P)};
st.savePrefs(st.presetPatch("thinking"));
out.back = {p: [st.P.temperature, st.P.top_p, st.P.presence_penalty, st.P.thinking], now: st.presetOf(st.P)};
st.savePrefs({thinking: "xhigh"}); st.savePrefs(st.presetPatch("thinking"));
out.keeps = st.P.thinking;
st.savePrefs(st.presetPatch("exact"));
out.exact = st.presetOf(st.P);
st.setFamily("inkling-2-mini"); st.loadPrefs();
out.ink = {names: st.PRESET_NAMES, d: [st.DEFAULTS.temperature, st.DEFAULTS.top_p, st.DEFAULTS.top_k], now: st.presetOf(st.P)};
console.log(JSON.stringify(out));
""")
        self.assertEqual(got["qwen"], {"names": {"thinking": "Thinking", "instant": "No thinking", "exact": "Exact"},
                                       "temp": 1.0, "now": "thinking"})
        self.assertEqual(got["instant"], {"p": [0.7, 0.8, 20, 1.5, "none"], "now": "instant"})
        self.assertEqual(got["back"], {"p": [1.0, 0.95, "", "high"], "now": "thinking"})
        self.assertEqual(got["keeps"], "xhigh")
        self.assertEqual(got["exact"], "exact")
        self.assertEqual(got["ink"], {"names": {"recommended": "Recommended", "exact": "Exact"}, "d": [1.0, 1.0, 0],
                                      "now": "recommended"})

    def test_each_family_keeps_its_own_chat_defaults(self):
        # Qwen4 and Inkling each keep their own chat settings: a temperature set on the one is not the other's
        got = self.node("""
const mem = new Map();
globalThis.localStorage = {getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)),
                           removeItem: (k) => mem.delete(k), key: (i) => [...mem.keys()][i], get length() { return mem.size; }};
const read = (k) => JSON.parse(mem.get("mantissa." + k) || "null");
const out = {};
st.S.health = {model: "qwen4-35b-a3b"};
out.keyQwen = st.prefsKey();
st.loadPrefs(); st.savePrefs({temperature: 0.9});
st.S.health = {model: "inkling-2"};
out.keyInk = st.prefsKey();
st.loadPrefs(); st.savePrefs({temperature: 0.4});
out.qwen = read("sampling_qwen4").temperature; out.ink = read("sampling").temperature;
console.log(JSON.stringify(out));""")
        self.assertEqual((got["keyQwen"], got["keyInk"]), ("sampling_qwen4", "sampling"))
        self.assertEqual((got["qwen"], got["ink"]), (0.9, 0.4))

    def test_block_cjk_once_the_model_has_loaded(self):
        # Mantissa for Windows opens with no model loaded: the health the page read then had no "block_cjk" (the engine
        # says it applies a bias when it starts), and Settings' switch stayed hidden after the model loaded.  The page
        # reads the health again once it has loaded, and keeps the setting in requests and the shared defaults meanwhile
        got = self.node("""
const before = {model: "qwen4-35b-a3b", unloaded: true, block_cjk: false}, after = {model: "qwen4-35b-a3b", unloaded: false, block_cjk: true};
const out = {
  again: [["unloaded", false], ["reading", true], ["generating", false], ["idle", false], ["idle", true]].map(
    ([state, loading]) => sv.healthBeforeLoad(before, {state, loading})),
  loaded: sv.healthBeforeLoad(after, {state: "idle", loading: false}),
  idleUnload: sv.healthBeforeLoad({unloaded: true, block_cjk: true}, {state: "unloaded", loading: false}),
  none: [sv.healthBeforeLoad(null, {state: "idle"}), sv.healthBeforeLoad(before, null)],
  counts: [sv.cjkCounts(before), sv.cjkCounts(after), sv.cjkCounts({unloaded: false, block_cjk: false}), sv.cjkCounts(null)],
};
st.S.health = before;
out.shared = sv.sharedDefaults({thinking: "high", temperature: 1, top_p: 0.95, block_cjk: true}).block_cjk;
st.S.health = {unloaded: false, block_cjk: false};
out.sharedNot = sv.sharedDefaults({thinking: "high", temperature: 1, top_p: 0.95, block_cjk: true}).block_cjk;
console.log(JSON.stringify(out));""")
        self.assertEqual(got["again"], [False, False, True, True, False])
        self.assertFalse(got["loaded"])
        self.assertFalse(got["idleUnload"])
        self.assertEqual(got["none"], [False, False])
        self.assertEqual(got["counts"], [True, True, False, False])
        self.assertIs(got["shared"], True)
        self.assertIsNone(got.get("sharedNot"))

    def test_block_cjk_is_on_unless_turned_off(self):
        got = self.node("""
let kept = {};
globalThis.localStorage = {getItem: (k) => k in kept ? kept[k] : null, setItem: (k, v) => { kept[k] = String(v); }, removeItem: noop};
st.S.health = {model: "qwen4-35b-a3b"};
const at = (v) => { kept = {["mantissa." + st.prefsKey()]: JSON.stringify(v)}; return st.loadPrefs().block_cjk; };
const out = [at({}), at({prefs_v: 3, block_cjk: false}), at({block_cjk: false})];
st.savePrefs({temperature: 0.5}); out.push(st.loadPrefs().block_cjk);
st.savePrefs({block_cjk: false}); out.push(st.loadPrefs().block_cjk);
st.savePrefs({temperature: 0.6}); out.push(st.loadPrefs().block_cjk);
st.savePrefs({block_cjk: true}); out.push(st.loadPrefs().block_cjk);
console.log(JSON.stringify(out));""")
        # (an "off" stored up to 2.2.1 was the default then, saved with the rest: not a choice)
        self.assertEqual(got, [True, True, True, True, False, False, True])

    def test_thinking_pill_covers_the_chosen_level_only(self):
        # the owner's phone: Low chosen, the fill spanned Off and Low.  Every model's levels, every level: the pill sits
        # on that level's segment alone
        got = self.node("""
const out = {};
for (const model of ["qwen4-35b-a3b", "inkling-2"]) {
  st.setFamily(model);
  out[model] = st.LEVELS.map((l) => [l.id, st.thinkPill(l.id)]);
}
console.log(JSON.stringify(out));""")
        self.assertEqual([lv for lv, _ in got["qwen4-35b-a3b"]], ["none", "low", "high", "xhigh"])
        self.assertEqual(len(got["inkling-2"]), 6)
        for model, levels in got.items():
            n = len(levels)
            for i, (lv, pill) in enumerate(levels):
                with self.subTest(model=model, level=lv):
                    self.assertEqual((pill["i"], pill["n"]), (i, n))
                    self.assertAlmostEqual(pill["at"], 100 * i / n)
                    self.assertAlmostEqual(pill["width"], 100 / n)      # (one segment wide: not from 0 up to it)
        self.assertEqual(got["qwen4-35b-a3b"][1][1]["at"], 25)            # Low: the second quarter only

    def test_free_room_a_tensor_parallel_partner_cannot_use_promises_no_experts(self):
        # a --tp 2 pair: GPU 1 has 9 GB free, GPU 0 (with the drafter) 1 GB - the members hold the same expert slots, so
        # a restart gives none more; the room is idle
        got = self.node("""
const {freeAdvice} = await import(web + "/monitor.js");
const G = 2 ** 30, more = (g, b) => Math.max(0, Math.floor(b / (g.parts.pool / g.slots)));
const where = (gs) => gs.map((g) => "GPU " + g.index).join(" and "), pools = () => "the pools";
const m = (index, free, room, drafter) => ({index, dev: index, free, tp_room: room, tp_group: 0, slots: 1000,
                                           parts: {pool: 10 * G, drafter}});
const pair = [m(0, G, G, G), m(1, 9 * G, G, 0)], both = [m(0, 5 * G, 5 * G, 0), m(1, 7 * G, 5 * G, 0)];
const plain = [{index: 0, dev: 0, free: 5 * G, slots: 1000, parts: {pool: 10 * G}}];
console.log(JSON.stringify({
  pair: freeAdvice([pair[1]], pair, {engine_kind: "qwen"}, where, pools, more),
  both: freeAdvice(both, both, {engine_kind: "qwen"}, where, pools, more),
  plain: freeAdvice(plain, plain, {engine_kind: "qwen"}, where, pools, more)}));""")
        self.assertNotIn("Restart for about", got["pair"])
        self.assertIn("GB of GPU 1 sit idle", got["pair"])
        self.assertTrue(got["pair"].endswith("so a restart adds no experts there."), got["pair"])
        # (both have room: 5 GB each grows the pair's slots once - 400 experts, not 800; GPU 1's other 2 GB idle)
        self.assertIn("are free. Restart for about 400 more experts.", got["both"])
        self.assertIn("GB of GPU 1 sit idle", got["both"])
        self.assertTrue(got["plain"].endswith("GB of GPU 0 are free. Restart for about 400 more experts."))

    def test_speculation_says_off_waiting_or_the_acceptance(self):
        # the Monitor's Speculation, three states: off (no drafter, or the request asked for none: "off" in the field and
        # in the figure), drafting on with nothing drafted yet ("-", never a fake 0%), drafting on with drafts (accepted of
        # drafted, %) - live from the STAT draft counts, else the last answer's
        got = self.node("""
const now = 1000;
const eng = (modes) => ({speculation: modes});
const live = (o) => ({state: "generating", elapsed_s: 5, ...o});
const stat = (o) => ({now: {time: now - 1, ...o}});
const v = (m) => sv.speculationView(m, now);
const out = {
  none: v({engine: eng([]), live: {state: "idle"}, requests: []}),
  noneLive: v({engine: eng([]), live: live({}), tiers: stat({draft_acc: 0, draft_off: 0}), requests: []}),
  specOne: v({engine: eng(["MTP"]), live: live({spec_off: true}), tiers: stat({draft_acc: 0, draft_off: 0}), requests: []}),
  lastSpecOne: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{spec_off: true, drafts_offered: 0, drafts_accepted: 0}]}),
  idleNever: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: []}),
  idleZero: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{drafts_offered: 0, drafts_accepted: 0}]}),
  idleNull: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{drafts_offered: null, drafts_accepted: null}]}),
  liveNone: v({engine: eng(["MTP"]), live: live({}), tiers: stat({draft_acc: 0, draft_off: 0}), requests: []}),
  liveNoKeys: v({engine: eng(["Lookup"]), live: live({}), tiers: stat({vram_hit: 1}), requests: []}),
  liveOld: v({engine: eng(["MTP"]), live: live({elapsed_s: 5}), tiers: {now: {time: now - 100, draft_acc: 9, draft_off: 10}}, requests: []}),
  beforeThis: v({engine: eng(["MTP"]), live: live({elapsed_s: 2}), tiers: {now: {time: now - 20, draft_acc: 9, draft_off: 10}}, requests: []}),
  live: v({engine: eng(["MTP"]), live: live({}), tiers: stat({draft_acc: 124, draft_off: 200}), requests: []}),
  liveAllKept: v({engine: eng(["MTP", "Lookup"]), live: live({}), tiers: stat({draft_acc: 50, draft_off: 50}), requests: []}),
  liveRatio: v({engine: eng(["MTP"]), live: live({}), tiers: stat({drafts: 0.5}), requests: []}),
  zeroKept: v({engine: eng(["MTP"]), live: live({}), tiers: stat({draft_acc: 0, draft_off: 40}), requests: []}),
  last: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{drafts_offered: 1200, drafts_accepted: 600}]}),
  oldServer: v({engine: {}, live: {state: "idle"}, requests: []}),
};
console.log(JSON.stringify(out));""")
        for k in ("none", "noneLive", "specOne"):                              # state 1: off, in the field and the figure
            self.assertEqual((got[k]["state"], got[k]["name"], got[k]["text"]), ("off", "off", "off"), k)
        self.assertEqual((got["lastSpecOne"]["state"], got["lastSpecOne"]["name"], got["lastSpecOne"]["text"]),
                         ("off", "MTP", "off"))                                # (idle: the engine's drafter, the last answer had none)
        for k in ("idleNever", "idleZero", "idleNull", "liveNone", "liveNoKeys", "liveOld", "beforeThis"):
            self.assertEqual((got[k]["state"], got[k]["text"]), ("waiting", "\u2014"), k)   # state 2: on, nothing drafted yet
        self.assertEqual(got["idleNever"]["name"], "MTP")
        self.assertEqual(got["idleNull"]["name"], "MTP")
        self.assertEqual((got["live"]["state"], got["live"]["text"], got["live"]["name"]), ("kept", "62% (124 of 200)", "MTP"))
        self.assertEqual(got["liveAllKept"]["text"], "100% (50 of 50)")
        self.assertEqual(got["liveAllKept"]["name"], "MTP + Lookup")
        self.assertEqual(got["liveRatio"]["text"], "50%")                       # (an engine that gives the share only)
        self.assertEqual(got["zeroKept"]["text"], "0% (0 of 40)")                  # a real 0%: drafted, none kept
        self.assertEqual(got["last"]["text"], "50% (600 of 1,200)")
        self.assertEqual(got["oldServer"]["state"], "none")

    def test_the_drafter_is_named_from_the_server_s_speculation(self):
        # Settings' About and the Monitor's GPU map name the drafter that drafts (engine.speculation), not INFO mtp=,
        # which says only that the MTP block is loaded - it is with DFlash 2 drafting and with Drafting off too
        got = self.node("""
const t = (s, mtp) => ({text: sv.speculationText({speculation: s, mtp}), name: sv.gpuDrafter({speculation: s, mtp})});
console.log(JSON.stringify({df: t(["DFlash 2"], 1), off: t([], 1), mtp: t(["MTP", "Lookup"], 1), both: t(["MTP", "DFlash 2"], 1),
  old: t(undefined, 1), oldOff: t(undefined, 0), none: t(undefined, undefined)}));""")
        self.assertTrue(got["df"]["text"].startswith("DFlash 2: a block drafter"), got["df"])
        self.assertEqual(got["df"]["name"], "DFlash 2")
        self.assertEqual((got["off"]["text"], got["off"]["name"]), ("off", ""))
        self.assertTrue(got["mtp"]["text"].startswith("MTP + Lookup: the model's draft block"), got["mtp"])
        self.assertEqual(got["mtp"]["name"], "MTP")
        self.assertIn("take turns", got["both"]["text"])
        self.assertEqual(got["both"]["name"], "MTP + DFlash 2")
        self.assertEqual((got["old"]["text"], got["old"]["name"]), ("MTP", "MTP"))      # (a server that does not say)
        self.assertEqual((got["oldOff"]["text"], got["oldOff"]["name"]), ("off", ""))
        self.assertIsNone(got["none"]["text"])

    def test_a_decimal_comma_is_a_point(self):
        # Settings' penalties: "1,1" (an Italian keyboard's decimal key) was 11; the prices refused it
        got = self.node("""
const lib = await import(web + "/lib.js");
console.log(JSON.stringify(["1,1", "1.1", "0,3", ",5", "1.2.3", "1,2,3", "a1b", "", "2"].map(lib.decimalText)));""")
        self.assertEqual(got, ["1.1", "1.1", "0.3", ".5", "1.23", "1.23", "1", "", "2"])

    def test_chats_indexeddb_refused_come_back_from_localstorage(self):
        # a save IndexedDB refused goes to localStorage too; the next load takes back what is only there or newer there
        # (the pictures from IndexedDB's copy) - before, one refused save switched the page to localStorage for good
        # and the next load, reading IndexedDB, lost the chats saved since
        got = self.node("""
const ch = await import(web + "/chats.js");
const pic = [{name: "a.png", url: "data:image/png;base64,AAAA"}];
const idb = [{id: "a", updated: 5, messages: [{id: "m1", role: "user", text: "hi", images: pic}]},
             {id: "b", updated: 9, messages: [{id: "m2", role: "user", text: "kept"}]}];
const ls = [{id: "a", updated: 7, messages: [{id: "m1", role: "user", text: "hi", images: [{name: "a.png"}]},
                                             {id: "m3", role: "assistant", text: "newer"}]},
            {id: "b", updated: 3, messages: [{id: "m2", role: "user", text: "older"}]},
            {id: "c", updated: 4, messages: [{id: "m4", role: "user", text: "only here"}]}, null, {id: "d"}];
const [all, taken] = ch.mergeFallback(idb, ls);
console.log(JSON.stringify({ids: all.map((c) => c.id), taken: taken.map((c) => c.id),
  a: all.find((c) => c.id === "a"), b: all.find((c) => c.id === "b").messages[0].text}));""")
        self.assertEqual(sorted(got["ids"]), ["a", "b", "c"])
        self.assertEqual(sorted(got["taken"]), ["a", "c"])
        self.assertEqual(len(got["a"]["messages"]), 2)                      # (the newer copy, with its answer)
        self.assertEqual(got["a"]["messages"][0]["images"][0]["url"], "data:image/png;base64,AAAA")   # (its picture back)
        self.assertEqual(got["b"], "kept")                                    # (IndexedDB's is newer: it stays)

    def test_an_answer_from_another_device_is_followed_live_not_taken_over(self):
        # Same chats everywhere: the open chat comes from the PC with an answer another page is writing (m.by): this page
        # reads the same stream (watch) and saves nothing of it; its own answer cut off by a reload is still taken up
        got = self.node("""
globalThis.sessionStorage = {getItem: () => "me", setItem: () => {}};
globalThis.requestAnimationFrame = (f) => setTimeout(f, 0);
const ch = await import(web + "/chats.js");
const lib = await import(web + "/lib.js");
const sy = await import(web + "/sync.js");
const asked = [], posted = [];
lib.db.put = async () => {}; lib.db.del = async () => {};
const enc = new TextEncoder();
const chunk = (o) => "data: " + JSON.stringify(o) + "\\n\\n";
const remote = {id: "c1", updated: 9e15, edited: 9e15, messages: [{id: "u", role: "user", text: "hi"},
  {id: "a", role: "assistant", text: "", reasoning: "", pending: true, job: "j1", by: "phone"}]};
globalThis.fetch = async (url, o = {}) => {
  url = String(url); asked.push(url);
  if (o.method === "POST") posted.push(url);
  const json = (x) => ({ok: true, status: 200, json: async () => x});
  if (url === "api/sync") return json({on: true, chats: {c1: {updated: 9e15}}});
  if (url.startsWith("api/sync/chat?")) return json({chat: JSON.parse(JSON.stringify(remote))});
  if (url.startsWith("v1/strata/stream")) {
    const body = chunk({id: "j1", choices: [{delta: {content: "Hello"}}]}) + chunk({choices: [{delta: {content: " there"}}]}) + "data: [DONE]\\n\\n";
    let sent = false;
    return {ok: true, status: 200, body: {getReader: () => ({read: async () => sent ? {done: true} : (sent = true, {value: enc.encode(body), done: false}),
                                                            cancel: async () => {}})}};
  }
  return json({});
};
st.S.health = {model: "m"};
st.S.chats = [];
st.S.current = ch.newChatObj();
st.S.current.id = "c1";
st.S.chats.push(st.S.current);
const out = {};
await sy.pull();
out.watch = st.S.busy && st.S.busy.watch;
for (let i = 0; i < 50 && st.S.busy; i++) await new Promise((r) => setTimeout(r, 10));
const m = st.S.current.messages[1];
out.text = m.text; out.pending = !!m.pending; out.followed = asked.some((u) => u.startsWith("v1/strata/stream?id=j1"));
out.savedDuring = posted.filter((u) => u === "api/sync/chat").length;
// this page's own answer, cut off by a reload: taken up as its own
m.pending = true; m.job = "j2"; m.by = "me"; m.text = "";
ch.resumePending(true);
out.own = st.S.busy && st.S.busy.watch;
console.log(JSON.stringify(out));
process.exit(0);""")
        self.assertTrue(got["watch"])
        self.assertTrue(got["followed"])
        self.assertEqual(got["text"], "Hello there")
        self.assertFalse(got["pending"])
        self.assertEqual(got["savedDuring"], 0)            # (the page that asked saves it)
        self.assertFalse(got["own"])

    def test_an_incognito_chat_is_never_saved_and_goes_when_left(self):
        # the header's incognito switch: the chat stays out of the list and out of IndexedDB; leaving it deletes it;
        # turned off, it is saved like any other
        got = self.node("""
const ch = await import(web + "/chats.js");
const lib = await import(web + "/lib.js");
const puts = [];
document.getElementById = () => null;
lib.db.put = async (c) => { puts.push(c.id); };
lib.db.del = async () => {};
st.S.chats = [];
const c = ch.newChatObj();
st.S.current = c;
await ch.setIncognito(c, true);
c.messages.push({id: "u1", role: "user", text: "secret"});
ch.saveChat(c);
const out = {listed: st.S.chats.includes(c), puts: [...puts], newChatLeaves: null};
await ch.setIncognito(c, false);
out.savedOff = st.S.chats.includes(c) && puts.includes(c.id);
await ch.setIncognito(c, true);
out.startedStays = !c.incognito && st.S.chats.includes(c);              // a chat already started can't become one
const d = ch.newChatObj();
ch.openChat(d);
await ch.setIncognito(d, true);
d.messages.push({id: "u2", role: "user", text: "again"});
ch.newChat();
out.newChatLeaves = st.S.current !== d && d.messages.length === 0 && !st.S.current.incognito && !st.S.chats.includes(d);
console.log(JSON.stringify(out));""")
        self.assertFalse(got["listed"])
        self.assertEqual(got["puts"], [])
        self.assertTrue(got["savedOff"])
        self.assertTrue(got["startedStays"])
        self.assertTrue(got["newChatLeaves"])

    def test_experts_on_the_ssd_have_their_bytes_like_the_other_tiers(self):
        got = self.node("""
const n = {vram_used: 300, ram_used: 500, vram_gb: 12.5, ram_gb: 20.25, disk_gb: 31.4};
console.log(JSON.stringify({q: sv.tierShares(n, {experts: 2000}), none: sv.tierShares({vram_used: 5, ram_used: 5}, {experts: 10}),
  full: sv.tierShares({vram_used: 10, ram_used: 0, disk_gb: 0}, {experts: 10})}));""")
        self.assertEqual((got["q"]["vu"], got["q"]["ru"], got["q"]["disk"]), (300, 500, 1200))
        self.assertEqual((got["q"]["vramGb"], got["q"]["ramGb"], got["q"]["diskGb"]), (12.5, 20.25, 31.4))
        self.assertIsNone(got["none"]["diskGb"])                                   # (an engine that reports no bytes: the count alone)
        self.assertEqual((got["full"]["disk"], got["full"]["diskGb"]), (0, 0))

    def test_qwen_file_reads_are_named_for_what_they_count_and_the_ssd_tip_needs_ssd_only_experts(self):
        # a Qwen MoE with every expert in VRAM or pinned RAM, none on the SSD alone - but 8.23 experts a token read from
        # the model file: the card names them "From the model file" and advises more RAM only for experts on the SSD alone
        got = self.node("""
const m = await import(web + "/monitor.js");
const q = {engine_kind: "qwen", experts: 24576}, n = {vram_used: 13199, ram_used: 11377, disk: 8.23, vram_hit: 0.93};
console.log(JSON.stringify({set: m.tierSet(q).find((x) => x.key === "disk"),
  homes: m.tierTip(n, q, {disk: sv.tierShares(n, q).disk}),
  ssdOnly: m.tierTip({...n, ram_used: 9000}, q, {disk: sv.tierShares({...n, ram_used: 9000}, q).disk}),
  stale: m.tierTip({...n, ram_used: 9000}, q, {disk: 2377, stale: true}),
  cpu: m.tierTip({vram_used: 100, ram_used: 24476, disk: 0, vram_hit: 0.3}, q, {disk: 0})}));""")
        self.assertEqual(got["set"]["label"], "From the model file")
        self.assertIn("page cache or SSD", got["set"]["sub"])
        self.assertEqual(got["homes"], "")                                      # every expert has a home: no "more RAM"
        self.assertTrue(got["ssdOnly"].startswith("Experts are read from the SSD"))   # 2,377 on the SSD alone
        self.assertEqual(got["stale"], "")
        self.assertTrue(got["cpu"].startswith("Most experts run on the CPU"))

    def test_qwen4_its_own_levels_and_settings(self):
        # Qwen4-35B-A3B ("qwen4-35b-a3b"): Off and its template's low / high / xhigh (no Medium: its template refuses
        # it), High its default; chat settings of its own; another model's level goes to the nearest of its own
        got = self.node("""
const lib = await import(web + "/lib.js");
const out = {family: st.familyOf("qwen4-35b-a3b"), ink: st.familyOf("inkling-2")};
st.setFamily("qwen4-35b-a3b");
st.S.health = {model: "qwen4-35b-a3b"};
out.levels = st.LEVELS.map((l) => l.id); out.dflt = st.DEFAULTS.thinking; out.titles = Object.keys(st.thinkTitles());
out.key = st.prefsKey(); out.nearest = ["none", "auto", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l));
out.logo = lib.modelLogo("qwen4-35b-a3b");
out.logos = ["inkling-2-mini", "mistral-5-nano", "gemma-4-26b-a4b", "other"].map((n) => lib.modelLogo(n));
console.log(JSON.stringify(out));""")
        self.assertEqual((got["family"], got["ink"]), ("qwen4", "inkling"))
        self.assertEqual(got["levels"], ["none", "low", "high", "xhigh"])
        self.assertEqual((got["dflt"], got["key"]), ("high", "sampling_qwen4"))
        self.assertEqual(sorted(got["titles"]), ["high", "low", "none", "xhigh"])
        self.assertEqual(got["nearest"], ["none", None, "low", "high", "high", "xhigh", "xhigh"])
        self.assertEqual(got["logo"]["src"], "web/logo-qwen.svg")
        self.assertEqual(got["logos"], [None,                                           # (Inkling: no mark, the chip)
                                        {"src": "web/logo-mistral.svg", "mono": False},
                                        {"src": "web/logo-gemma.svg", "mono": False}, None])
        for n in ("mistral", "gemma"):                                    # (each one there to be served)
            self.assertTrue((Path(__file__).parent / "web" / f"logo-{n}.svg").is_file())

    def test_one_name_for_the_model_on_every_page(self):
        # the model as Models writes it, and its files' quant; a file of this PC keeps its whole name
        got = self.node("""
const lib = await import(web + "/lib.js");
const say = (h) => [lib.nameOf(h), lib.quantOf(h), lib.fullNameOf(h)];
console.log(JSON.stringify([say({model: "qwen4-35b-a3b", model_label: "Qwen4-35B-A3B · unsloth UD-Q4_K_S"}),
  say({model: "glm-4.7-flash", model_shown: "GLM-4.7-Flash", model_label: "GLM-4.7-Flash · someone Q4_K_M"}),
  say({model: "qwen4-35b-a3b", model_label: "Qwen4-35B-A3B · local My Mix.gguf"}), say({model: "inkling-2", model_label: null})]));""")
        self.assertEqual(got, [["Qwen4 35B A3B", "UD-Q4_K_S", "Qwen4 35B A3B · UD-Q4_K_S"],
                               ["GLM-4.7-Flash", "Q4_K_M", "GLM-4.7-Flash · Q4_K_M"],
                               ["Qwen4 35B A3B", "My Mix.gguf", "Qwen4 35B A3B · My Mix.gguf"], ["Inkling 2", "", "Inkling 2"]])

    def test_the_search_offers_only_the_settings_there_are(self):
        # the window's own settings in the window, the thinking budget with a model that has one; the moved ones where they are
        got = self.node("""
const cm = await import(web + "/commands.js"), S = st.S;
S.current = {messages: []};
const find = (q) => { const f = cm.findCommands(q); return [...f.named, ...f.others].map((x) => [x.label, x.sub]); };
const out = {browser: [find("keep running"), find("thinking budget")]};
S.app = {window: true}; S.thinkBudget = {supported: true, budget: 0};
out.window = [find("keep running"), find("thinking budget")];
out.moved = [find("open the preview"), find("long pasted"), find("llama")];
console.log(JSON.stringify(out));""")
        self.assertEqual(got["browser"], [[], []])
        self.assertEqual([[x[0] for x in f] for f in got["window"]], [["Keep running in the background"], ["Thinking budget"]])
        self.assertEqual(got["moved"], [[["Open the Preview by itself", "Chat defaults"]],
                                        [["Turn long pasted text into a file", "Chat defaults"]], [["llama.cpp", "About and updates"]]])

    def test_a_tuning_with_nothing_to_try_says_so(self):
        got = self.node("""
const m = await import(web + "/models.js");
const t = {time: 1, tried: [], settings: {}, date: "Dec 31"};
console.log(JSON.stringify([m.nothingToTune(t), m.nothingToTune({...t, tried: [{}]}), m.nothingToTune({...t, failed: true}), m.nothingToTune(null)]));""")
        self.assertEqual(got, [True, False, False, False])

    def test_inkling_its_five_efforts(self):
        # Inkling 2 ("inkling-2"): Off and the efforts minimal / low / medium / high / xhigh, High its default; the
        # fastest Turbo level is Off; its name as people write it
        got = self.node("""
const lib = await import(web + "/lib.js"), tc = await import(web + "/turbo-core.js");
st.setFamily("inkling-2");
st.S.health = {model: "inkling-2"};
const out = {levels: st.LEVELS.map((l) => l.id), dflt: st.DEFAULTS.thinking, titles: Object.keys(st.thinkTitles()),
             nearest: ["none", "auto", "minimal", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l)),
             fastest: tc.fastestThinking(st.THINKING), name: lib.modelName("inkling-2"), qwen: lib.modelName("qwen4-35b-a3b")};
console.log(JSON.stringify(out));""")
        self.assertEqual(got["levels"], ["none", "minimal", "low", "medium", "high", "xhigh"])
        self.assertEqual(got["dflt"], "high")
        self.assertEqual(sorted(got["titles"]), ["high", "low", "medium", "minimal", "none", "xhigh"])
        self.assertEqual(got["nearest"], ["none", None, "minimal", "low", "medium", "high", "xhigh", "xhigh"])
        self.assertEqual(got["fastest"], "none")
        self.assertEqual((got["name"], got["qwen"]), ("Inkling 2", "Qwen4 35B A3B"))

    def test_gemma4_mistral5_and_server_thinking_levels(self):
        # Gemma 4 has only Off / On, Mistral 5 has Off / Low / High / Max, and /health thinking_levels overrides the
        # fallback (including [] for non-thinking models)
        got = self.node("""
const mem = new Map();
globalThis.localStorage = {getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)),
                           removeItem: (k) => mem.delete(k), key: (i) => [...mem.keys()][i], get length() { return mem.size; }};
const out = {};
st.S.health = {model: "gemma-4-26b-a4b"};
st.setFamily("gemma-4-26b-a4b"); st.loadPrefs();
out.gemma = {
  family: st.familyOf("gemma-4-26b-a4b"),
  levels: st.LEVELS.map((l) => l.id),
  binary: st.isBinaryThinking(),
  dflt: st.DEFAULTS.thinking,
  key: st.prefsKey(),
  presets: st.PRESET_NAMES,
  presetNow: st.presetOf(st.P),
  topK: st.DEFAULTS.top_k,
  nearest: ["none", "auto", "low", "medium", "high", "xhigh", "max", "on"].map((l) => st.levelFor(l)),
  titles: Object.keys(st.thinkTitles()),
};
st.S.health = {model: "mistral-5-nano"};
st.setFamily("mistral-5-nano"); st.loadPrefs();
out.mistral = {
  family: st.familyOf("mistral-5-nano"),
  levels: st.LEVELS.map((l) => l.id),
  binary: st.isBinaryThinking(),
  dflt: st.DEFAULTS.thinking,
  key: st.prefsKey(),
  presetNow: st.presetOf(st.P),
  nearest: ["none", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l)),
};
st.S.health = {model: "llama-3-8b"};
// server-supplied levels: custom subset and non-thinking []
st.setFamily("llama-3-8b", []); st.loadPrefs();
out.nonThink = {levels: st.LEVELS, binary: st.isBinaryThinking(), pill: st.thinkPill("none"),
                shared: sv.sharedDefaults({thinking: "none", temperature: 0.7, top_p: 0.9})};
st.setFamily("custom-model", ["none", "low", "high", "ultra"]); st.loadPrefs();
out.custom = {levels: st.LEVELS.map((l) => [l.id, l.name]), dflt: st.DEFAULTS.thinking,
              titles: st.thinkTitles(), pill: st.thinkPill("ultra")};
// loadHealth applies /health thinking_levels and refreshes the Recommended preset
globalThis.fetch = async () => ({ok: true, status: 200, json: async () => ({
  status: "ok", model: "gemma-4-26b-a4b", model_label: "Gemma-4-26B-A4B · UD-Q4_K_XL",
  thinking_levels: ["none", "on"],
  defaults: {temperature: 1.0, top_p: 0.95, top_k: 64, reasoning_effort: "high"},
})});
await sv.loadHealth();
out.health = {levels: st.LEVELS.map((l) => l.id), dflt: st.DEFAULTS.thinking, p: st.P.thinking,
              presetNow: st.presetOf(st.P), recTopK: st.PRESETS.recommended.top_k};
console.log(JSON.stringify(out));""")
        self.assertEqual(got["gemma"]["family"], "gemma4")
        self.assertEqual(got["gemma"]["levels"], ["none", "on"])
        self.assertTrue(got["gemma"]["binary"])
        self.assertEqual((got["gemma"]["dflt"], got["gemma"]["key"]), ("on", "sampling_qwen4"))
        self.assertEqual(got["gemma"]["presets"], {"recommended": "Recommended", "exact": "Exact"})
        self.assertEqual((got["gemma"]["presetNow"], got["gemma"]["topK"]), ("recommended", 64))
        self.assertEqual(got["gemma"]["nearest"], ["none", None, "on", "on", "on", "on", "on", "on"])
        self.assertEqual(got["gemma"]["titles"], ["none", "on"])
        self.assertEqual(got["mistral"]["family"], "mistral5")
        self.assertEqual(got["mistral"]["levels"], ["none", "low", "high", "max"])
        self.assertFalse(got["mistral"]["binary"])
        self.assertEqual((got["mistral"]["dflt"], got["mistral"]["key"], got["mistral"]["presetNow"]),
                         ("low", "sampling_qwen4", "recommended"))
        self.assertEqual(got["mistral"]["nearest"], ["none", "low", "high", "high", "max", "max"])
        self.assertEqual(got["nonThink"]["levels"], [])
        self.assertFalse(got["nonThink"]["binary"])
        self.assertEqual(got["nonThink"]["pill"]["n"], 0)
        self.assertNotIn("reasoning_effort", got["nonThink"]["shared"])
        self.assertEqual(got["custom"]["levels"], [["none", "Off"], ["low", "Low"], ["high", "High"], ["ultra", "Ultra"]])
        self.assertEqual(got["custom"]["dflt"], "low")
        self.assertEqual(got["custom"]["titles"]["ultra"], "Reasoning effort ultra")
        self.assertEqual((got["custom"]["pill"]["i"], got["custom"]["pill"]["n"]), (3, 4))
        self.assertEqual(got["health"], {"levels": ["none", "on"], "dflt": "on", "p": "on",
                                         "presetNow": "recommended", "recTopK": 64})

    def test_qwen38_is_a_qwen4_model(self):
        # Qwen3.8-Flash-Next (served as "qwen3.8-flash-next") runs on Qwen4's engine and template: its levels, default
        # and Thinking / No thinking presets; an older Qwen's 8B is not one
        got = self.node("""
st.S.health = {model: "qwen3.8-flash-next"};
st.setFamily("qwen3.8-flash-next", ["none", "low", "high", "xhigh"]); st.loadPrefs();
console.log(JSON.stringify({family: st.familyOf(), dflt: st.DEFAULTS.thinking, presets: Object.keys(st.PRESETS),
                            now: st.presetOf(st.P), older: ["qwen3-8b", "qwen3-30b-a3b"].map((m) => st.familyOf(m))}));""")
        self.assertEqual(got, {"family": "qwen4", "dflt": "high", "presets": ["thinking", "instant", "exact"],
                               "now": "thinking", "older": ["other", "other"]})

    def test_saved_chat_settings_stay_with_every_model(self):
        # what a user of 2.2.1 saved is still there after the update, on every model; at a switch the instructions, the
        # web search and the compacting stay, the sampling and the level are the new model's own
        got = self.node("""
const mem = new Map();
globalThis.localStorage = {getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)),
                           removeItem: (k) => mem.delete(k), key: (i) => [...mem.keys()][i], get length() { return mem.size; }};
const own = {system: "Answer in Italian", web_search: true, auto_compact: false, temperature: 0.6, thinking: "low", prefs_v: 3};
const see = () => [st.P.system, st.P.web_search, st.P.auto_compact, st.P.temperature, st.P.thinking];
const load = (model, levels) => { st.S.health = {model}; st.setFamily(model, levels); const sw = st.newModelCheck(); st.loadPrefs(); return sw; };
const MODELS = [["gemma-4-26b-a4b", ["none", "on"]], ["mistral-5-nano", ["none", "low", "high", "max"]],
                ["qwen3.8-flash-next", ["none", "low", "high", "xhigh"]], ["glm-4.7-flash", ["none", "on"]]];
const out = {updated: {}, switched: {}};
for (const [m, lv] of MODELS) {
  mem.clear(); mem.set("mantissa.sampling_qwen4", JSON.stringify(own)); mem.set("mantissa.model", JSON.stringify(m + "|"));
  out.updated[m] = [load(m, lv), ...see()];
}
for (const [m, lv] of MODELS) {
  mem.clear(); mem.set("mantissa.sampling_qwen4", JSON.stringify(own)); mem.set("mantissa.model", JSON.stringify("qwen4-35b-a3b|"));
  out.switched[m] = [load(m, lv), ...see()];
}
console.log(JSON.stringify(out));""")
        kept = ["Answer in Italian", True, False]
        self.assertEqual(got["updated"], {"gemma-4-26b-a4b": [False, *kept, 0.6, "on"],
                                          "mistral-5-nano": [False, *kept, 0.6, "low"],
                                          "qwen3.8-flash-next": [False, *kept, 0.6, "low"],
                                          "glm-4.7-flash": [False, *kept, 0.6, "on"]})
        self.assertEqual(got["switched"], {"gemma-4-26b-a4b": [True, *kept, 1.0, "on"],
                                           "mistral-5-nano": [True, *kept, 0.7, "low"],
                                           "qwen3.8-flash-next": [True, *kept, 1.0, "high"],
                                           "glm-4.7-flash": [True, *kept, 0.8, "on"]})

    def test_no_sponsor_link_and_the_mantissa_look(self):
        # Mantissa (2026-12-04): no link to the upstream project's sponsors anywhere in the page (About, the sidebar), and
        # mantissa.css is the last stylesheet, so its look wins over the base ones
        web = ROOT / "serve" / "web"
        for name in ("settings.js", "sidebar.js", "lib.js"):
            js = (web / name).read_text(encoding="utf-8")
            for gone in ("SupportLine", "SUPPORT_URL", "heart-link", "sponsors"):
                self.assertNotIn(gone, js, f"{name}: {gone}")
        page = (web / "index.html").read_text(encoding="utf-8")
        sheets = re.findall(r'<link rel="stylesheet" href="web/([^"]+)">', page)
        self.assertEqual(sheets[-1], "mantissa.css")
        self.assertIn("<title>Mantissa</title>", page)
        self.assertTrue((ROOT / "serve" / "web" / "fonts" / "manrope-latin-wght.woff2").is_file())
        self.assertTrue((ROOT / "serve" / "web" / "fonts" / "OFL-manrope.txt").is_file())

    def test_a_tuning_or_a_restart_is_said_as_such_everywhere(self):
        # (2026-12-31) the sidebar's status: a restart the user asked for is not a server that is gone, and Tune for this
        # PC says its time left instead of Not loaded; the answer being written before either comes first
        got = self.node("""
const {status} = await import(web + "/sidebar.js"), S = st.S;
const say = (live, more = {}) => { Object.assign(S, {conn: "ok", restart: null, turbo: null, metrics: {live}}, more); const s = status(); return [s.tone, s.text]; };
const out = {
  gone: say({state: "idle"}, {conn: "down"}),
  restart: say({state: "idle"}, {conn: "down", restart: {why: "settings"}}),
  turbo: say({state: "idle"}, {conn: "down", turbo: {restarting: true}}),
  finishing: say({state: "reading"}, {restart: {why: "settings"}}),
  tuning: say({state: "unloaded", tuning: {left_s: 250, auto: false}}),
  almost: say({state: "unloaded", tuning: {left_s: 20, auto: false}}),
  start: say({state: "unloaded", tuning: {left_s: null, auto: true}}),
  before: say({state: "reading", tuning: {left_s: null, auto: false}}),
};
// a question waits for the one the user started, not for one a question stops
S.metrics = {live: {tuning: {left_s: 9, auto: false}}}; out.waits = !!sv.tuningNow();
S.metrics = {live: {tuning: {left_s: 9, auto: true}}}; out.auto = !!sv.tuningNow();
S.metrics = {live: {tuning: {left_s: 9, auto: false}}}; S.conn = "down"; out.lost = !!sv.tuningNow();
console.log(JSON.stringify(out));
""")
        self.assertEqual(got, {"gone": ["danger", "Server not reachable"], "restart": ["info", "Restarting"],
                               "turbo": ["info", "Restarting"], "finishing": ["info", "Reading"],
                               "tuning": ["info", "Tuning · 4 min left"], "almost": ["info", "Tuning · under 1 min left"],
                               "start": ["info", "Tuning"], "before": ["info", "Reading"],
                               "waits": True, "auto": False, "lost": False})

    def test_only_a_reload_the_page_asked_for_goes_back_where_it_was(self):
        # (2026-12-31) after Save and restart or a model switch the page reopens where it was; F5 and a new start stay on
        # the home (one use, a minute at most)
        got = self.node("""
const kept = {}, S = st.S; let loads = 0;
globalThis.sessionStorage = {getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; }};
globalThis.location.reload = () => { loads++; };
const out = {none: st.takePlace()};
Object.assign(S, {view: "models", settings: null, current: {id: "c1", messages: [{}]}});
st.reloadHere(); const p = st.takePlace(); out.back = [p.view, p.chat, p.settings]; out.again = st.takePlace();
S.current = {id: "c2", messages: [{}], incognito: true}; st.reloadHere(); out.incognito = st.takePlace().chat;
st.reloadHere(); const k = Object.keys(kept)[0]; kept[k] = JSON.stringify({...JSON.parse(kept[k]), at: Date.now() - 61000});
out.late = st.takePlace(); out.loads = loads;
console.log(JSON.stringify(out));
""")
        self.assertEqual(got, {"none": None, "back": ["models", "c1", None], "again": None, "incognito": None, "late": None,
                               "loads": 3})

    def test_help_says_what_looks_wrong_and_only_the_fixes_that_apply(self):
        # Settings' Help (2026-12-11): the checks say only what the numbers show - a full RAM, the page file, a hot GPU,
        # drafting off, the model unloaded, never tuned; nothing for a server that says nothing - and a problem's fixes
        # are only the ones for this PC: Windows' page file on Windows, systemd-oomd on Linux, Inkling's RAM where it is set up
        got = self.node("""
const h = await import(web + "/help.js");
const G = 1073741824;
const fine = {engine: {speculation: ["MTP"], mtp: 1}, hardware: {ram_used: 10 * G, ram_total: 32 * G, gpu_temp: 60}, live: {state: "idle"}};
const bad = {engine: {speculation: [], mtp: 1, gpu_commit_capped_gb: 3, pagefile_hint_gb: 48},
             hardware: {ram_used: 31 * G, ram_total: 32 * G, gpu_temp: 90}, live: {state: "unloaded"}};
const labels = (xs) => xs.map((x) => x.label);
const c = (o) => ({os: "linux", fam: "qwen", models: ["qwen"], ram: 32, cjk: true, setup: false, ...o});
const crash = h.PROBLEMS.find((p) => p.id === "crash"), slow = h.PROBLEMS.find((p) => p.id === "slow");
console.log(JSON.stringify({
  fine: labels(h.helpChecks(fine, {tuned: true, restarts: true})),
  none: labels(h.helpChecks(null, {})),
  down: labels(h.helpChecks(fine, {conn: "down"})),
  bad: labels(h.helpChecks(bad, {tuned: false, restarts: true})),
  untuned: labels(h.helpChecks(fine, {tuned: false, restarts: true})),
  untunedNoRestart: labels(h.helpChecks(fine, {tuned: false, restarts: false})),
  inklingNoDrafter: labels(h.helpChecks({engine: {speculation: []}, hardware: {}, live: {}}, {})),
  win: labels(h.fixesFor(crash, c({os: "windows"}))),
  linux: labels(h.fixesFor(crash, c({models: ["qwen", "inkling"]}))),
  slow16: labels(h.fixesFor(slow, c({ram: 16}))).includes("16 GB of RAM"),
  slow32: labels(h.fixesFor(slow, c({}))).includes("16 GB of RAM"),
  inklingDraft: labels(h.fixesFor(slow, c({fam: "inkling"}))).includes("Drafting is off"),
}));""")
        self.assertEqual(got["fine"], [])
        self.assertEqual(got["none"], [])
        self.assertEqual(got["down"], ["Mantissa isn't answering"])
        self.assertEqual(got["bad"], ["The model isn't loaded", "3 GB of the model stay off the GPU", "The RAM is almost full",
                                      "The GPU is at 90 °C", "Drafting is off"])
        self.assertEqual(got["untuned"], ["Not tuned for this PC yet"])
        self.assertEqual(got["untunedNoRestart"], [])
        self.assertEqual(got["inklingNoDrafter"], [])
        self.assertIn("It stops while loading", got["win"])
        self.assertNotIn("The terminal closes while loading", got["win"])
        self.assertNotIn("Inkling 2 Mini says the RAM is short", got["win"])
        self.assertIn("The terminal closes while loading", got["linux"])
        self.assertIn("Inkling 2 Mini says the RAM is short", got["linux"])
        self.assertNotIn("It stops while loading", got["linux"])
        self.assertEqual((got["slow16"], got["slow32"], got["inklingDraft"]), (True, False, False))

    def test_answers_are_drawn_by_lumos_renderer(self):
        # Mantissa (2026-12-04): an answer's Markdown and TeX are Lumo's (serve/text, built into web/text.js), its math
        # in Latin Modern Math; Lumo's own tests of it pass on the build (serve/text/test)
        import subprocess
        web = ROOT / "serve" / "web"
        md = (web / "md.js").read_text(encoding="utf-8")
        self.assertIn('import {hydrateCards, markdownHtml, setCodeBlock} from "./text.js";', md)
        built = (web / "text.js").read_text(encoding="utf-8")
        self.assertTrue(built.startswith("// Mantissa's text renderer"))
        for name in ("markdownHtml", "setCodeBlock", "renderMath", "hydrateCards"):
            self.assertRegex(built, rf"export \{{[^}}]*\b{name}\b")
        page = (web / "index.html").read_text(encoding="utf-8")
        sheets = re.findall(r'<link rel="stylesheet" href="web/([^"]+)">', page)
        self.assertEqual(sheets[-3:], ["cards.css", "text.css", "mantissa.css"])   # (Lumo's cards, built with text.js)
        self.assertTrue((web / "cards.css").read_text(encoding="utf-8").startswith("/* serve/web/cards.css"))
        # (a page-wide :has() is looked for through the whole chat at every change: a long chat lagged)
        for sheet in web.glob("*.css"):
            self.assertNotRegex(sheet.read_text(encoding="utf-8"), r"(?m)(^|[\s,{])(body|html|\.shell):has\(", sheet.name)
        # (the last answer always at its real height: one that ended took a guessed one, and the chat stopped above its end)
        self.assertRegex((web / "app.css").read_text(encoding="utf-8"),
                         r"\.answer__body:not\(\.is-streaming, \.is-last\) \{ content-visibility: auto;")
        self.assertTrue((web / "fonts" / "latinmodern-math.woff2").is_file())
        self.assertTrue((web / "fonts" / "GUST-FONT-LICENSE-latinmodern.txt").is_file())
        tests = sorted(str(p) for p in (ROOT / "serve" / "text" / "test").glob("*.test.mjs"))
        self.assertEqual(len(tests), 2)
        r = subprocess.run(["node", "--test", *tests], capture_output=True, encoding="utf-8", timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-2000:])

    def test_context_slider_reaches_each_models_own_top(self):
        # the Models page's Context size: Settings > Model's stops over each model's range (its trained context, up to
        # 1M), the size a config has kept as a stop of its own
        got = self.node("""
const r1m = {min: 4096, max: 1048576}, r256 = {min: 4096, max: 262144};
st.S.ctxInfo = {...r1m, context: 131072};
console.log(JSON.stringify({m1: sv.ctxStopsIn(r1m, 131072), m256: sv.ctxStopsIn(r256, 131072, 100000),
                            settings: sv.ctxStops(), none: sv.ctxStopsIn(null, 1),
                            vram: sv.ctxHint(262144, {now: 131072, vram: 11840})}));""")
        self.assertEqual((got["m1"][0], got["m1"][-1]), (4096, 1048576))
        self.assertEqual(got["m1"], got["settings"])                     # (the same stops as Settings > Model's)
        self.assertEqual(got["m256"][-1], 262144)
        self.assertIn(100000, got["m256"])
        self.assertEqual(got["none"], [])
        self.assertTrue(got["vram"].startswith("≈ 2.9 GB of GPU memory for the context, taken from the experts"), got["vram"])
        self.assertTrue(got["vram"].endswith("GB more than now."), got["vram"])

    def test_video_preview_tile_is_bounded_and_light_messages_send_media_hash(self):
        css = (ROOT / "serve" / "web" / "app.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"\.pics--one \.pics__tile \{[^}]*max-width: min\(260px, 100%\);[^}]*max-height: 260px;")
        got = self.node("""
const ch = await import(web + "/chats.js");
const chat = {system: "", messages: []};
const msgs = [{role: "user", text: "watch", images: [
  {kind: "video", url: "data:video/mp4;base64,AAAA", hash: "0123456789abcdef0123456789abcdef"},
  {kind: "image", url: "data:image/png;base64,BBBB"},
]}];
const light = ch.apiMessages(chat, msgs, true), full = ch.apiMessages(chat, msgs, false);
console.log(JSON.stringify({light: light[light.length - 1].content, full: full[full.length - 1].content}));""")
        self.assertEqual(got["light"][1], {"type": "video_url", "video_url": {"url": "data:mantissa-sha256,0123456789abcdef0123456789abcdef"}})
        self.assertEqual(got["light"][2], {"type": "image_url", "image_url": {"url": "data:,"}})
        self.assertEqual(got["full"][1]["video_url"]["url"], "data:video/mp4;base64,AAAA")

    def test_a_message_read_at_a_step_goes_back_where_the_model_read_it(self):
        # after the result and its note, before the reminder of the language: test_mail.py has the server's own order
        got = self.node("""
const ch = await import(web + "/chats.js");
const tool = {id: "t1", name: "web_search", arguments: {query: "x"}, round: 1, at: 0, rat: 0, state: "done", result: "results"};
const m = {role: "assistant", text: "", reasoning: "", tools: [tool]};
ch.onTool(m, {event: "note", id: "t1", note: "(a note)"});
const out = ch.apiMessages({system: "", messages: []}, [{role: "user", text: "q"}, m,
  {role: "user", text: "in euro", mail: "b1"}, {role: "assistant", text: "Done.", reasoning: ""}]);
console.log(JSON.stringify({roles: out.map((x) => x.role), read: out[3].content, block: ch.mailBlock(["in euro"])}));""")
        from serve.server import LANGUAGE_AGAIN, mail_block
        self.assertEqual(got["roles"], ["system", "user", "assistant", "tool", "assistant"])
        self.assertEqual(got["block"], mail_block(["in euro"]))
        self.assertEqual(got["read"], f"results\n\n(a note)\n\n{got['block']}{LANGUAGE_AGAIN}")


if __name__ == "__main__":
    unittest.main()

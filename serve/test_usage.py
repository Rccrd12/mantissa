"""serve/test_usage.py - Settings > Usage: each request's tokens and the engine's clock counted per model and per day,
kept across starts, token-savings.json's tokens carried over once - against the mock engine, no GPU.

    python -m unittest serve.test_usage -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import usage as U  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QWEN, INK = "qwen4-35b-a3b", "inkling-2"
DAY = 86400


class Counting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / U.FILE

    def tearDown(self):
        self.tmp.cleanup()

    def test_kept_across_starts_and_per_model(self):
        a = U.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN, "unsloth UD-Q4_K_S")
        a.add(10_000, 9_000, 500, prompt_ms=500, decode_ms=10_000, generated=500)
        a.add(2_000, 0, 100, prompt_ms=1_000, decode_ms=2_500, generated=100)
        b = U.Ledger(self.path, "mantissa-ik2.json", INK)                              # (another model starts)
        b.add(1_000, 0, 50)
        r = b.report()
        self.assertEqual([m["key"] for m in r["models"]], ["mantissa-ik2.json", "mantissa-qwen4-35b.json"])  # (running first)
        q = r["models"][1]
        self.assertEqual((q["requests"], q["input"], q["cached"], q["output"]), (2, 3_000, 9_000, 600))
        self.assertEqual(q["decode_tok_s"], 600 / 12.5)
        self.assertEqual(q["prefill_tok_s"], 3_000 / 1.5)
        self.assertEqual(q["busy_s"], 14.0)
        self.assertIsNone(r["models"][0]["decode_tok_s"])                             # (no clock: no speed)
        self.assertEqual((r["total"]["requests"], r["total"]["output"]), (3, 650))
        self.assertEqual((r["start"]["model"], r["start"]["requests"]), (INK, 1))
        self.assertEqual(b.summary(), {"requests": 3, "tokens": 3_000 + 9_000 + 600 + 1_050})

    def test_days(self):
        a = U.Ledger(self.path, "k.json", QWEN)
        noon = 1_797_508_800                                          # (2026-12-17, about noon wherever the test runs)
        a.add(100, 0, 10, now=noon)
        a.add(100, 50, 10, now=noon)
        a.add(300, 0, 30, now=noon - 2 * DAY)
        r = a.report(days=7, today=date.fromtimestamp(noon))
        self.assertEqual(len(r["days"]), 7)
        self.assertEqual(r["days"][-1], {"date": date.fromtimestamp(noon).isoformat(), "requests": 2, "read": 200,
                                         "wrote": 20})
        self.assertEqual(r["days"][-3]["requests"], 1)
        self.assertEqual(r["days"][0]["requests"], 0)
        self.assertEqual(r["active_days"], 2)

    def test_reused_never_above_the_prompt(self):
        q = U.Ledger(self.path, "x.json", QWEN)
        q.add(100, 500, 10)
        self.assertEqual((q.report()["models"][0]["cached"], q.report()["models"][0]["input"]), (100, 0))

    def test_reset(self):
        a = U.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)
        a.add(1_000_000, 0, 10)
        a.reset()
        b = U.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)
        self.assertEqual(b.summary(), {"requests": 0, "tokens": 0})
        self.assertEqual(sum(d["requests"] for d in b.report()["days"]), 0)

    def test_the_old_savings_file_carries_over(self):
        (Path(self.tmp.name) / U.OLD_FILE).write_text(json.dumps({
            "since": 1_765_000_000, "prices": {QWEN: {"input": 1, "cached": 0.1, "output": 2}},
            "models": {"mantissa-qwen4-35b.json": {"model": QWEN, "quant": "Q4", "since": 1_765_000_000, "bands": {
                "base": {"input": 2_000_000, "cached": 122_000_000, "output": 953_000, "requests": 40},
                "peak": {"input": 1, "cached": 0, "output": 0, "requests": 1}}}}}), encoding="utf-8")
        a = U.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)
        r = a.report()
        self.assertEqual(r["since"], 1_765_000_000)
        m = r["models"][0]
        self.assertEqual((m["requests"], m["input"], m["cached"], m["output"]), (41, 2_000_001, 122_000_000, 953_000))
        self.assertNotIn("prices", a.doc)
        a.add(10, 0, 1)
        self.assertTrue(self.path.exists())
        U.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)                          # (read once: the new file now)
        self.assertEqual(U.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN).summary()["requests"], 42)


class LedgerPath(unittest.TestCase):
    def test_default_is_beside_the_config(self):
        self.assertEqual(U.ledger_path(Path("/a/b/run.json"), {}), Path("/a/b") / U.FILE)

    def test_env_names_the_file_and_off_keeps_none(self):
        self.assertEqual(U.ledger_path(Path("/a/b/run.json"), {"MANTISSA_USAGE_PATH": "/w/s.json"}), Path("/w/s.json"))
        self.assertEqual(U.ledger_path(Path("/a/b/run.json"), {"MANTISSA_SAVINGS_PATH": "/w/o.json"}), Path("/w/o.json"))
        for v in ("off", "OFF", "none"):
            self.assertIsNone(U.ledger_path(Path("/a/b/run.json"), {"MANTISSA_USAGE_PATH": v}))

    def test_a_failed_save_is_logged_once(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as d:
            led = U.Ledger(Path(d) / "no-such-folder" / U.FILE, "k.json", "m")
            out = io.StringIO()
            with redirect_stdout(out):
                for _ in range(3):
                    led.add(10, 0, 5)
            self.assertEqual(out.getvalue().count("could not save"), 1)


class Page(unittest.TestCase):
    """A request through the server is counted; /metrics carries the totals, /api/usage the rest."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=32768), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name=QWEN)
        self.tmp = tempfile.TemporaryDirectory()
        self.svc.usage = U.Ledger(Path(self.tmp.name) / U.FILE, "mantissa-qwen4-35b.json", QWEN, "unsloth UD-Q4_K_S")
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
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_a_request_is_counted(self):
        s, b = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/usage")
        m = r["models"][0]
        self.assertEqual((m["requests"], m["input"] + m["cached"], m["output"]),
                         (1, b["usage"]["prompt_tokens"], b["usage"]["completion_tokens"]))
        self.assertEqual(r["days"][-1]["requests"], 1)
        s, met = self.req("GET", "/metrics")
        self.assertEqual(met["usage"]["requests"], 1)
        self.assertTrue(json.loads((Path(self.tmp.name) / U.FILE).read_text())["models"]["mantissa-qwen4-35b.json"])

    def test_reset_only_from_the_page(self):
        self.svc.usage.add(1_000_000, 0, 0)
        s, _ = self.req("POST", "/api/usage/reset", {}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, r = self.req("POST", "/api/usage/reset", {})
        self.assertEqual((s, r["total"]["requests"]), (200, 0))


if __name__ == "__main__":
    unittest.main()

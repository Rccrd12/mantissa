"""serve/test_savings.py - the sidebar's "Saved": each request's tokens counted per model (new prompt, prompt reused
from the cache, output), kept across starts, and priced at the prices the page sets for the model - against the mock
engine, no GPU.

    python -m unittest serve.test_savings -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import savings as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QWEN, INK = "qwen4-35b-a3b", "inkling-2"
PRICE = {"input": 0.15, "cached": 0.03, "output": 0.60}


class Prices(unittest.TestCase):
    def test_no_built_in_prices(self):
        for model in (QWEN, INK, "Qwen4-35B-A3B", None):
            self.assertIsNone(SV.reference(model))

    def test_cost(self):
        b = SV.zero()
        b["base"].update(input=1_000_000, cached=10_000_000, output=1_000_000)
        self.assertAlmostEqual(SV.cost(b, PRICE), 0.15 + 0.30 + 0.60)
        b["peak"].update(input=1_000_000)                             # (an older file's peak band: its plain price)
        self.assertAlmostEqual(SV.cost(b, PRICE), 0.15 + 0.30 + 0.60 + 0.15)
        self.assertIsNone(SV.cost(b, None))


class Counting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE

    def tearDown(self):
        self.tmp.cleanup()

    def test_kept_across_starts_and_per_model(self):
        a = SV.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN, "unsloth UD-Q4_K_S")
        a.set_price(QWEN, PRICE)
        a.add(1_000_000, 900_000, 500_000)
        a.add(1_000_000, 0, 0)
        self.assertAlmostEqual(a.summary()["usd"], 1.1 * 0.15 + 0.9 * 0.03 + 0.5 * 0.60, places=6)
        b = SV.Ledger(self.path, "mantissa-ik2.json", INK)                              # (another model starts)
        self.assertEqual((b.summary()["usd"], b.summary()["start_usd"]), (a.summary()["usd"], 0.0))
        b.set_price(INK, {"input": 1, "cached": 0.1, "output": 2})
        b.add(2_000_000, 1_000_000, 100_000)
        ink = 1 + 0.1 + 0.2
        r = b.report()
        self.assertAlmostEqual(r["usd"], a.summary()["usd"] + ink, places=6)
        self.assertEqual([m["key"] for m in r["models"]], ["mantissa-ik2.json", "mantissa-qwen4-35b.json"])   # (running first)
        self.assertEqual(r["models"][1]["tokens"], {"input": 1_100_000, "cached": 900_000, "output": 500_000, "requests": 2})
        self.assertAlmostEqual(r["start"]["usd"], ink, places=6)
        self.assertEqual({p["model"] for p in r["prices"]}, {QWEN, INK})

    def test_reused_never_above_the_prompt_and_unknown_models(self):
        q = SV.Ledger(self.path, "x.json", QWEN)
        q.add(100, 500, 10)
        self.assertEqual(q.report()["models"][0]["tokens"]["cached"], 100)
        self.assertEqual(q.summary(), {"usd": 0.0, "start_usd": 0.0, "priced": False})

    def test_reset(self):
        a = SV.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)
        a.add(1_000_000, 0, 0)
        a.set_price(QWEN, {"input": 1, "cached": 0.1, "output": 2})
        a.reset()
        b = SV.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)
        self.assertEqual(b.summary()["usd"], 0.0)
        self.assertEqual(b.ref["input"], 1.0)                          # (the page's prices stay)

    def test_own_prices_count_every_total_again(self):
        a = SV.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN)
        a.add(1_000_000, 0, 1_000_000)
        self.assertEqual(a.summary()["usd"], 0.0)                     # (no price: tokens only)
        a.set_price(QWEN, PRICE)
        self.assertAlmostEqual(a.summary()["usd"], 0.75, places=6)
        a.set_price(QWEN, {"input": 0.30, "cached": 0.06, "output": 1.20})
        self.assertAlmostEqual(a.summary()["usd"], 1.50, places=6)
        p = SV.Ledger(self.path, "mantissa-qwen4-35b.json", QWEN).price_list()[0]   # (kept in the file)
        self.assertEqual((p["custom"], p["input"]), (True, 0.30))
        for bad in ({"input": -1, "cached": 0, "output": 0}, {"input": "1", "cached": 0, "output": 0}, {"input": 1}):
            with self.assertRaises(ValueError, msg=bad):
                a.set_price(QWEN, bad)
        self.assertAlmostEqual(a.summary()["usd"], 1.50, places=6)    # (nonsense refused, nothing changed)
        a.set_price(QWEN, None)                                       # (back to none)
        self.assertEqual(a.summary()["usd"], 0.0)


class LedgerPath(unittest.TestCase):
    def test_default_is_beside_the_config(self):
        self.assertEqual(SV.ledger_path(Path("/a/b/run.json"), {}), Path("/a/b") / SV.FILE)

    def test_env_names_the_file_and_off_keeps_none(self):
        self.assertEqual(SV.ledger_path(Path("/a/b/run.json"), {"MANTISSA_SAVINGS_PATH": "/w/s.json"}), Path("/w/s.json"))
        for v in ("off", "OFF", "none"):
            self.assertIsNone(SV.ledger_path(Path("/a/b/run.json"), {"MANTISSA_SAVINGS_PATH": v}))

    def test_a_failed_save_is_logged_once(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as d:
            led = SV.Ledger(Path(d) / "no-such-folder" / SV.FILE, "k.json", "m")
            out = io.StringIO()
            with redirect_stdout(out):
                for _ in range(3):
                    led.add(10, 0, 5)
            self.assertEqual(out.getvalue().count("could not save"), 1)


class Page(unittest.TestCase):
    """A request through the server is counted; /metrics carries the sidebar's line, /api/savings the breakdown."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=32768), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name=QWEN)
        self.tmp = tempfile.TemporaryDirectory()
        self.svc.savings = SV.Ledger(Path(self.tmp.name) / SV.FILE, "mantissa-qwen4-35b.json", QWEN, "unsloth UD-Q4_K_S")
        self.svc.savings.set_price(QWEN, PRICE)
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
        s, r = self.req("GET", "/api/savings")
        t = r["models"][0]["tokens"]
        self.assertEqual((t["requests"], t["input"], t["output"]),
                         (1, b["usage"]["prompt_tokens"], b["usage"]["completion_tokens"]))
        self.assertGreater(r["usd"], 0)
        s, m = self.req("GET", "/metrics")
        self.assertEqual((m["savings"]["usd"], m["savings"]["priced"]), (r["usd"], True))
        self.assertIsNone(m["live"]["prompt_reused"])                     # (the Monitor's Context bar: idle now)
        self.assertTrue(json.loads((Path(self.tmp.name) / SV.FILE).read_text())["models"]["mantissa-qwen4-35b.json"])

    def test_prices_from_the_page(self):
        self.svc.savings.add(1_000_000, 0, 0)
        s, r = self.req("POST", "/api/savings/prices", {"model": QWEN,
                                                        "price": {"input": 1, "cached": 0.1, "output": 2}})
        self.assertEqual((s, r["usd"], r["price_list"][0]["custom"]), (200, 1.0, True))
        s, _ = self.req("POST", "/api/savings/prices", {"model": QWEN, "price": {"input": "x"}})
        self.assertEqual(s, 400)
        s, _ = self.req("POST", "/api/savings/prices", {"model": QWEN, "price": None},
                        {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, r = self.req("POST", "/api/savings/prices", {"model": QWEN, "price": None})
        self.assertEqual((s, r["usd"]), (200, 0.0))

    def test_reset_only_from_the_page(self):
        self.svc.savings.add(1_000_000, 0, 0)
        s, _ = self.req("POST", "/api/savings/reset", {}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, r = self.req("POST", "/api/savings/reset", {})
        self.assertEqual((s, r["usd"]), (200, 0.0))


if __name__ == "__main__":
    unittest.main()

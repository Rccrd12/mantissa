"""serve/test_turbo.py - the Turbo button: the per-model settings map, the engine config's snapshot and restore
(serve/models.py), the server's /api/turbo, and the page's request-level snapshot (serve/web/turbo-core.js, under node).

    python -m unittest serve.test_turbo -v
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import models as M  # noqa: E402
from serve.test_models import ik2_cfg, qwen_cfg  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"


def qwen_drafting_off(d: Path, name="mantissa-qwen4-35b.json") -> Path:
    """Qwen4's config with its MTP drafter loaded but its drafts off (--mtp-max-t 1): what Turbo switches on."""
    p = qwen_cfg(d, name)
    cfg = json.loads(p.read_text())
    cfg["args"] += ["--mtp-max-t", "1"]
    p.write_text(json.dumps(cfg, indent=1))
    return p


class TurboMap(unittest.TestCase):

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_qwen_drafts_with_its_mtp(self):
        self.assertEqual(M.turbo_patch(M.read(qwen_drafting_off(self.d))), {"draft": "mtp"})
        self.assertEqual(M.turbo_patch(M.read(qwen_cfg(self.d, "mantissa-b.json"))), {})        # (drafting already)
        (self.d / "bare").mkdir()
        self.assertEqual(M.turbo_patch(M.read(qwen_cfg(self.d / "bare", mtp=False))), {})   # (no drafter in its pack)

    def test_inkling_one_answer_at_a_time(self):
        cfg = M.read(ik2_cfg(self.d))
        self.assertEqual(M.turbo_patch(cfg), {})
        cfg["args"] += ["--parallel", "3"]
        self.assertEqual(M.turbo_patch(cfg), {"parallel": 1})


class TurboSnapshot(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.p = qwen_drafting_off(self.d)
        self.before = json.loads(self.p.read_text())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_on_then_off_is_exact(self):
        out = M.turbo_enable(self.p)
        self.assertTrue(out["changed"])
        on = M.read(self.p)
        self.assertTrue(M.turbo_on(on))
        self.assertEqual(M.settings_of(on)["draft"], "mtp")
        self.assertIsNone(M.flag(on["args"], "--mtp-max-t"))
        self.assertTrue(M.turbo_info(on)["on"])
        out = M.turbo_disable(self.p)
        self.assertTrue(out["changed"])
        back = M.read(self.p)
        for k in ("args", "env", "gpu", "vision", "port", "sampling"):
            self.assertEqual(back.get(k), self.before.get(k), k)
        self.assertNotIn("turbo", back)

    def test_twice_and_off_without_on(self):
        M.turbo_enable(self.p)
        with self.assertRaises(ValueError):
            M.turbo_enable(self.p)
        M.turbo_disable(self.p)
        with self.assertRaises(ValueError):
            M.turbo_disable(self.p)

    def test_other_edits_in_turbo_survive_the_restore(self):
        M.turbo_enable(self.p)
        M.save(self.p, {"context": 131072, "reserve_mib": 1234})   # (allowed: edited without leaving Turbo)
        self.assertTrue(M.turbo_on(M.read(self.p)))
        M.turbo_disable(self.p)
        s = M.settings_of(M.read(self.p))
        self.assertEqual((s["context"], s["reserve_mib"], s["draft"]), (131072, 1234, "none"))
        self.assertEqual(M.read(self.p)["env"], self.before["env"])

    def test_nothing_to_change_needs_no_restart(self):
        p = qwen_cfg(self.d, "mantissa-drafting.json")
        args = M.read(p)["args"]
        self.assertFalse(M.turbo_enable(p)["changed"])        # (the marker is written, the engine runs as it is)
        self.assertTrue(M.turbo_on(M.read(p)))
        self.assertFalse(M.turbo_disable(p)["changed"])
        self.assertEqual(M.read(p)["args"], args)

    def test_models_page_save_is_unchanged(self):
        self.assertTrue(M.save(self.p, {"context": 131072})["changed"])
        self.assertFalse(M.save(self.p, {"context": 131072})["changed"])


class TurboServer(unittest.TestCase):
    def setUp(self):
        from serve.server import ByteTokenizer, MockEngine, Service, serve
        self.d = Path(tempfile.mkdtemp())
        self.p = qwen_drafting_off(self.d)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "hello", max_context=32768), tok, None)
        self.svc.config_path = str(self.p)
        self.httpd = serve(self.svc, port=0)
        import threading
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        shutil.rmtree(self.d, ignore_errors=True)

    def call(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    def test_info_on_off(self):
        info = self.call("/api/turbo")
        self.assertFalse(info["on"])
        self.assertTrue(info["engine"])
        self.assertEqual(info["plan"]["draft"], {"from": "none", "to": "mtp"})
        out = self.call("/api/turbo", {"on": True})           # (no MANTISSA_RESTART_ON_UPDATE here: saved, no restart)
        self.assertTrue(out["on"])
        self.assertFalse(out.get("restarting_now"))
        self.assertTrue(self.call("/api/turbo")["on"])
        self.assertFalse(self.call("/api/turbo", {"on": False})["on"])
        self.assertEqual(M.read(self.p)["args"], json.loads(self.p.read_text())["args"])

    def test_bad_body(self):
        import urllib.error
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/turbo", {"on": "yes"})
        self.assertEqual(e.exception.code, 400)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TurboPageSide(unittest.TestCase):
    def run_js(self, code):
        src = (WEB / "turbo-core.js").as_uri()
        out = subprocess.run(["node", "--input-type=module", "-e", f'import * as T from "{src}";\n{code}'],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_fastest_thinking(self):
        r = self.run_js('console.log(JSON.stringify([T.fastestThinking(["none","low","high","max"]),'
                        'T.fastestThinking(["none","on"]),T.fastestThinking(["low","medium","xhigh"]),'
                        'T.fastestThinking([])]))')
        self.assertEqual(r, ["none", "none", "low", None])

    def test_non_thinking_model_leaves_thinking_unset(self):
        r = self.run_js('console.log(JSON.stringify(T.turboEnter({temperature: 0.8}, [])))')
        self.assertEqual(r["next"]["temperature"], 0)
        self.assertNotIn("thinking", r["next"])

    def test_enter_and_leave_restore_exactly(self):
        r = self.run_js('''const own = {temperature: 0.9, top_k: 40, thinking: "max", prefs_v: 3, system: "be brief"};
const e = T.turboEnter(own, ["none","low","high","max"], "high");
const l = T.turboLeave(e.snapshot, "none");
console.log(JSON.stringify({next: e.next, back: l.stored, chat: l.chatThinking, untouched: own}));''')
        self.assertEqual(r["next"]["temperature"], 0)
        self.assertEqual(r["next"]["thinking"], "none")
        self.assertEqual(r["next"]["top_k"], 40)                # (the rest of the user's settings is kept while on)
        self.assertEqual(r["back"], r["untouched"])             # (and comes back as it was)
        self.assertEqual(r["chat"], "high")

    def test_nothing_chosen_before(self):
        r = self.run_js('''const e = T.turboEnter(null, ["low","medium","xhigh"], null);
const l = T.turboLeave(e.snapshot, "low");
console.log(JSON.stringify({thinking: e.next.thinking, back: l.stored, chat: l.chatThinking ?? null}));''')
        self.assertEqual((r["thinking"], r["back"], r["chat"]), ("low", {}, None))

    def test_chat_level_changed_in_turbo_is_not_overwritten(self):
        r = self.run_js('''const e = T.turboEnter({}, ["none","low"], "low");
console.log(JSON.stringify({chat: T.turboLeave(e.snapshot, "none").chatThinking ?? null}));''')
        self.assertEqual(r["chat"], "low")                      # (the chat still at Turbo's level: back to what it had)
        r = self.run_js('''const e = T.turboEnter({}, ["none","low"], "high");
console.log(JSON.stringify({chat: T.turboLeave(e.snapshot, "low").chatThinking ?? null}));''')
        self.assertIsNone(r["chat"])                            # (the user picked "low" meanwhile: kept)

    def test_coding_ideas(self):
        r = self.run_js('console.log(JSON.stringify(T.CODING_IDEAS.map(i => /code|Python|bug|three\\.js|HTML/i.test(i.q + i.label))))')
        self.assertTrue(r and all(r))


if __name__ == "__main__":
    unittest.main()

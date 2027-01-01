"""serve/test_model_api.py - Mantissa's model API: /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/pull,
/api/delete, the swap on request and keep_alive - against the mock engine, no GPU.

    python -m unittest serve.test_model_api -v
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import model_api, model_pull, models  # noqa: E402
from serve.server import Service  # noqa: E402
from serve.test_models import Served, quant_cfg  # noqa: E402


class Pure(unittest.TestCase):
    def test_keep_alive(self):
        k = model_api.parse_keep_alive
        self.assertEqual((k(None), k(""), k(0), k(-1), k("-1"), k("0")), (None, None, 0.0, -1.0, -1.0, 0.0))
        self.assertEqual((k("5m"), k("1h30m"), k(30), k("90s"), k("-5m")), (300.0, 5400.0, 30.0, 90.0, -1.0))
        for bad in ("soon", "5x", True, [1]):
            with self.assertRaises(ValueError):
                k(bad)

    def test_requests_translate(self):
        o = model_api.chat_to_openai({"messages": [{"role": "user", "content": "hi", "images": ["QUJD"]}],
                                   "options": {"temperature": 0.2, "num_predict": 7, "stop": ["x"], "repeat_penalty": 1.1},
                                   "stream": False, "format": "json"})
        self.assertEqual((o["stream"], o["temperature"], o["max_tokens"], o["stop"], o["repetition_penalty"]),
                         (False, 0.2, 7, ["x"], 1.1))
        self.assertEqual(o["response_format"], {"type": "json_object"})
        self.assertEqual(o["messages"][0]["content"][1]["image_url"]["url"], "data:image/png;base64,QUJD")
        g = model_api.generate_to_openai({"prompt": "p", "system": "s"})
        self.assertEqual([m["role"] for m in g["messages"]], ["system", "user"])
        self.assertTrue(g["stream"])                      # (streamed unless told not to)

    def test_translator(self):
        t = model_api.Translator("m:latest", "chat")
        ch = lambda d, **k: {"choices": [{"delta": d, "finish_reason": k.get("fin")}], **k.get("x", {})}   # noqa: E731
        out = t.feed(ch({"content": "he"})) + t.feed(ch({"reasoning_content": "hm"})) + t.feed(None)
        self.assertEqual([o["message"].get("content") or o["message"].get("thinking") for o in out], ["he", "hm"])
        t.feed(ch({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{\"a\":"}}]}))
        t.feed(ch({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}, fin="tool_calls",
                  x={"usage": {"prompt_tokens": 3, "completion_tokens": 2}}))
        calls = t.finish_calls()[0]["message"]["tool_calls"]
        self.assertEqual(calls, [{"function": {"name": "f", "arguments": {"a": 1}}}])
        d = t.done()
        self.assertEqual((d["done"], d["prompt_eval_count"], d["eval_count"]), (True, 3, 2))

    def test_names(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p = quant_cfg(d, "Q5")
            self.assertEqual(model_api.public_name(p), p.stem)
            for n in (p.stem, p.stem + ":latest", p.name, p.stem.removeprefix("mantissa-")):
                self.assertEqual(model_api.find_config(d, n), p, n)
            for n in ("", None, "../x", "nope", "mantissa-"):
                self.assertIsNone(model_api.find_config(d, n), n)


class Api(Served):
    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.run_name = model_api.public_name(self.cfg)

    def raw(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.read().decode(), resp.headers
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode(), e.headers

    def test_tags_ps_show(self):
        s, b = self.req("GET", "/api/tags")
        names = {m["name"] for m in b["models"]}
        self.assertEqual((s, names), (200, {self.run_name + ":latest", model_api.public_name(self.other) + ":latest"}))
        s, b = self.req("GET", "/api/ps")
        self.assertEqual([m["name"] for m in b["models"]], [self.run_name + ":latest"])
        s, b = self.req("POST", "/api/show", {"model": self.run_name, "verbose": True})
        self.assertEqual((s, b["mantissa"]["file"]), (200, self.cfg.name))
        self.assertIn("delete_plan", b["mantissa"])
        self.assertEqual(self.req("POST", "/api/show", {"model": "nope"})[0], 404)

    def test_chat_and_generate(self):
        s, b = self.req("POST", "/api/chat", {"model": self.run_name, "stream": False,
                                              "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((s, b["done"], b["message"]["role"]), (200, True, "assistant"))
        self.assertIn("hello", b["message"]["content"])
        s, body, h = self.raw("POST", "/api/chat", {"model": self.run_name + ":latest",
                                                    "messages": [{"role": "user", "content": "hi"}]})
        lines = [json.loads(x) for x in body.splitlines()]
        self.assertTrue(lines[-1]["done"])
        self.assertIn("hello", "".join(x["message"]["content"] for x in lines[:-1]))
        self.assertTrue(h["Content-Type"].startswith("application/x-ndjson"))
        s, b = self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False})
        self.assertEqual((s, b["done"]), (200, True))
        self.assertIn("hello", b["response"])
        self.assertEqual(self.req("POST", "/api/chat", {"model": "nope", "messages": [{"role": "user", "content": "x"}]})[0], 404)

    def test_think_false_turns_thinking_off(self):
        """"think": false reaches the template as enable_thinking False, also over the web app's shared thinking level;
        true or no "think" leave thinking on (v1.1.56 dropped the false: thinking stayed on)."""
        seen, real = [], Service.prepare

        def spy(svc, messages, tools, kw, *a, **k):
            r = real(svc, messages, tools, dict(kw), *a, **k)
            seen.append((kw.get("enable_thinking"), r[1]))
            return r
        bodies = (("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}), ("/api/generate", {"prompt": "hi"}))
        with mock.patch.object(Service, "prepare", spy):
            for shared in ({}, {"reasoning_effort": "high"}):
                self.svc.shared = shared
                for path, body in bodies:
                    for think in (False, True, None):
                        b = {"model": self.run_name, "stream": False, **body}
                        if think is not None:
                            b["think"] = think
                        self.assertEqual(self.req("POST", path, b)[0], 200, (path, think, shared))
        self.assertEqual(seen, [(False, False), (None, True), (None, True)] * 4)

    def test_keep_alive(self):
        self.svc.idle_unload_s = 600.0
        self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False, "keep_alive": "5m"})
        self.assertEqual(self.svc.idle_limit(), 300.0)
        self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False, "keep_alive": -1})
        self.assertEqual(self.svc.idle_limit(), 0.0)           # (for ever: never unloaded)
        self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False})
        self.assertEqual(self.svc.idle_limit(), 600.0)         # (none given: the config's own)
        s, b = self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "x", "keep_alive": "soon"})
        self.assertEqual(s, 400)
        with mock.patch.object(Service, "unload", return_value="unloaded") as un:
            s, b = self.req("POST", "/api/generate", {"model": self.run_name, "keep_alive": 0})
            self.assertEqual((s, b["done_reason"]), (200, "unload"))
            un.assert_called_once()

    def test_swap_on_request(self):
        other = model_api.public_name(self.other)
        msg = [{"role": "user", "content": "hi"}]
        s, b = self.req("POST", "/api/chat", {"model": other, "messages": msg})
        self.assertEqual(s, 409)                                 # (not started by mantissa.sh: cannot switch itself)
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        with mock.patch.object(Service, "_restart_into") as restart:
            s, body, h = self.raw("POST", "/api/chat", {"model": other, "messages": msg})
            self.assertEqual((s, h["Retry-After"]), (503, "30"))
            self.assertIn("loading", json.loads(body))
            restart.assert_called_once()
            s, body, _ = self.raw("POST", "/models/load", {"model": other})   # (llama.cpp's load names it too)
        self.assertEqual(s, 503)

    def test_delete_keeps_what_another_model_runs_from(self):
        l = quant_cfg(self.d, "Q5")
        m = quant_cfg(self.d, "Q6", folder=l.parent / "Qwen4-35B-A3B" / "Q5", pack_name="pack2")
        folder = self.d / "Qwen4-35B-A3B" / "Q5"
        s, b = self.req("DELETE", "/api/delete", {"model": model_api.public_name(m)})
        self.assertEqual(s, 200)
        self.assertFalse(m.exists())
        self.assertTrue((folder / "pack" / "index.txt").exists())            # the other model's pack stays
        self.assertTrue((folder / "vision" / "mmproj.gguf").exists())        # a file both run from stays
        self.assertTrue(l.exists())
        # not the running model; not a name that is not here
        self.assertEqual(self.req("DELETE", "/api/delete", {"model": self.run_name})[0], 409)
        self.assertTrue(self.cfg.exists())
        self.assertEqual(self.req("DELETE", "/api/delete", {"model": "nope"})[0], 404)

    def test_delete_with_files_linked_from_another_model(self):
        """A file hard linked (or symlinked) between model folders: a hard link frees nothing and the other folder keeps
        its data; a symlink into this folder keeps the file it points at."""
        l = quant_cfg(self.d, "Q5")
        m = quant_cfg(self.d, "Q6")
        lf, mf = self.d / "Qwen4-35B-A3B" / "Q5", self.d / "Qwen4-35B-A3B" / "Q6"
        shard = lf / "Qwen4-35B-A3B-Q5-00001-of-00003.gguf"
        try:
            os.link(shard, mf / "tables-hard.bin")
            os.symlink(lf / "Qwen4-35B-A3B-Q5-00002-of-00003.gguf", mf / "tables-sym.bin")
        except (OSError, NotImplementedError):
            self.skipTest("this file system cannot link")
        from serve import models as M
        plan = M.delete_plan(self.d, l)
        total = sum(f.stat().st_size for f in lf.rglob("*") if f.is_file())
        self.assertTrue(plan["ok"])
        self.assertIn(total - 1000, [plan["bytes"], sum(i["bytes"] for i in plan["items"])])   # (the hard link not counted)
        s, b = self.req("DELETE", "/api/delete", {"model": model_api.public_name(l)})
        self.assertEqual(s, 200)
        self.assertEqual((mf / "tables-hard.bin").read_bytes(), b"g" * 1000)                 # the link's data is intact
        self.assertEqual((mf / "tables-sym.bin").read_bytes(), b"g" * 1000)                  # the symlink still reads
        self.assertTrue((lf / "Qwen4-35B-A3B-Q5-00002-of-00003.gguf").exists())          # what it points at stayed
        self.assertTrue(m.exists())

    def test_api_key(self):
        self.svc.api_key = "k"
        for method, path in (("GET", "/api/tags"), ("POST", "/api/pull"), ("DELETE", "/api/delete"),
                             ("POST", "/api/chat")):
            self.assertEqual(self.raw(method, path, {} if method != "GET" else None)[0], 401, path)
        self.assertEqual(self.raw("GET", "/api/tags", None, {"Authorization": "Bearer k"})[0], 200)

    def test_off_when_model_management_is_off(self):
        self.svc.model_management = False
        self.assertEqual(self.raw("GET", "/api/tags")[0], 404)


class Pull(Api):
    SCRIPT = ("import sys,time\n"
              "for i in (1,2,3):\n"
              "    sys.stdout.write('\\r  %d.0 / 3.0 GB (%d%%) · 10 MB/s · 4 files at once   ' % (i, i*33)); "
              "sys.stdout.flush(); time.sleep(0.1)\n"
              "print('\\n  done {model}')\n")

    def hook(self, script=None, code=0):
        script = (script or self.SCRIPT) + (f"sys.exit({code})\n" if code else "")
        os.environ["MANTISSA_PULL_COMMAND"] = json.dumps([sys.executable, "-c", script])
        self.addCleanup(os.environ.pop, "MANTISSA_PULL_COMMAND", None)

    def test_catalog_and_pull_stream(self):
        s, b = self.req("GET", "/api/catalog")
        self.assertEqual({m["id"] for m in b["models"] if "/" not in m["id"]}, set(model_pull.Q.QWEN4_QUANTS))   # (then quant_list.json's)
        quants = {m["id"]: m["quant"] for m in b["models"]}       # (the Models page lists them under the model, by quant)
        self.assertEqual((quants["qwen4-35b"], quants["qwen4-35b-gsq-iq3_xxs"]), ("unsloth UD-Q4_K_S", "ISTA-DASLab GSQ-RCO-IQ3_XXS"))
        self.hook()
        s, body, _ = self.raw("POST", "/api/pull", {"model": "qwen4-35b"})
        ev = [json.loads(x) for x in body.splitlines()]
        self.assertEqual(ev[-1], {"status": "success"})
        down = [e for e in ev if e.get("total")]
        # (the whole download as the page's row says it: the model's files and its vision tower)
        self.assertTrue(down and down[-1]["total"] == max(3 * 10 ** 9, self.svc.pull_slot().current.expected))
        self.assertEqual(self.req("GET", "/api/pull/status")[1]["pull"]["state"], "success")

    def test_pull_not_in_catalog_and_failure(self):
        self.assertEqual(self.req("POST", "/api/pull", {"model": "llama3"})[0], 400)
        self.hook("import sys\nprint('the disk is full')\n", code=3)
        s, body, _ = self.raw("POST", "/api/pull", {"model": "qwen4-35b", "stream": False})
        self.assertEqual(s, 500)
        self.assertIn("disk is full", body)

    def test_one_download_at_a_time_and_cancel(self):
        self.hook("import time\ntime.sleep(30)\n")
        first = self.svc.pull_slot().start("qwen4-35b", None)
        s, b = self.req("POST", "/api/pull", {"model": "qwen4-35b:latest", "detach": True})
        self.assertEqual(s, 202)                                  # (the same model: its download, not a second)
        self.assertIs(self.svc.pull_slot().current, first)
        with mock.patch.object(model_pull, "OTHER", model_pull.OTHER + (("other-35b", "qwen", "qwen4-35b", "x"),)):
            s, b = self.req("POST", "/api/pull", {"model": "other-35b", "stream": False})
        self.assertEqual(s, 409)
        s, b = self.req("DELETE", "/api/delete", {"model": model_api.public_name(self.other)})
        self.assertEqual(s, 409)                                  # (no deleting while a download runs)
        self.assertEqual(self.req("POST", "/api/pull/cancel", {})[1], {"cancelled": True})
        first.proc.wait(10)
        self.assertEqual(first.snapshot()["state"], "cancelled")

    def test_no_restart_and_no_leftovers_while_a_model_downloads(self):
        """A restart (switch, saved settings, Turbo) ended the setup that downloads (its output pipe closed); the
        folder being downloaded showed as files no model uses, with Delete."""
        self.hook("import time\ntime.sleep(30)\n")
        p = self.svc.pull_slot().start("qwen4-35b", None)
        self.addCleanup(p.cancel)
        part = self.d / "Qwen4-35B-A3B-Q4_K_M"
        part.mkdir()
        (part / "x.gguf").write_bytes(b"x" * (2 << 20))
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
        self.assertEqual(s, 400)
        self.assertIn("downloading", b["error"]["message"])
        self.assertEqual(self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"context": 32768}})[0], 400)
        self.assertEqual(self.req("GET", "/api/models")[1]["leftovers"]["items"], [])
        s, b = self.req("POST", "/api/models/leftovers", {"path": str(part)})
        self.assertEqual(s, 400)
        self.assertTrue(part.is_dir())

    @unittest.skipIf(os.name == "nt", "a process group on POSIX; Windows ends the tree with taskkill /T")
    def test_cancel_ends_what_the_setup_started(self):
        """Cancel ended the setup but not the curls it runs, which went on writing the files."""
        pidfile = self.d / "child.pid"
        self.hook("import subprocess,sys,time\n"
                  f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                  f"open({str(pidfile)!r}, 'w').write(str(c.pid))\ntime.sleep(60)\n")
        p = self.svc.pull_slot().start("qwen4-35b", None)
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text():
                break
            time.sleep(0.05)
        child = int(pidfile.read_text())
        p.cancel()
        p.proc.wait(10)
        for _ in range(100):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            try:                                          # (a zombie of the setup's: reaped by nobody here)
                if open(f"/proc/{child}/stat").read().split()[2] == "Z":
                    break
            except OSError:
                break
            time.sleep(0.05)
        else:
            self.fail("the setup's child process outlived Cancel")

    def test_a_downloaded_model_does_not_take_over_the_next_start(self):
        """The setup's new config was the newest file: the next start picked it instead of the model in use."""
        self.hook("print('ok')\n")
        os.utime(self.other, (time.time() - 100, time.time() - 100))
        os.utime(self.cfg, (time.time() - 50, time.time() - 50))
        script = f"import os\nopen({str(self.d / 'mantissa-new.json')!r}, 'w').write('{{}}')\n"
        self.hook(script)
        p = self.svc.pull_slot().start("qwen4-35b", None)
        p.proc.wait(10)
        for _ in range(100):
            if p.state == "success":
                break
            time.sleep(0.05)
        self.assertGreaterEqual(self.cfg.stat().st_mtime, (self.d / "mantissa-new.json").stat().st_mtime)

    def test_what_the_setup_does_after_the_bytes(self):
        """The bar stayed at "32 GB of 32 GB · 100% · 195 MB/s" with Cancel for minutes while the setup read the files'
        sha256 and built the pack and the MTP drafter; and it said 32 GB beside the row's 33 (the vision tower after)."""
        p = model_pull.Pull("qwen4-35b", [sys.executable, "-c", "import time; time.sleep(30)"], expected=33_000_000_000)
        self.addCleanup(p.cancel)
        snap = lambda: {k: p.snapshot()[k] for k in ("state", "phase", "phase_percent", "completed", "total", "percent")}  # noqa: E731
        p._line("=== Step 5: the model's files ===")
        self.assertEqual((p.state, p.phase), ("starting", None))
        p._line("Downloading the model ...")
        self.assertEqual((p.state, p.phase), ("downloading", "download"))
        p._line("16.0 / 32.0 GB (50%) · 195 MB/s · 2 files at once")
        self.assertEqual(snap(), {"state": "downloading", "phase": "download", "phase_percent": None,
                                  "completed": 16_000_000_000, "total": 33_000_000_000, "percent": 48})
        p._line("32.0 / 32.0 GB (100%) · 195 MB/s · 0 files at once")
        p._line("checking Qwen4-UD-IQ4_XS-00001-of-00002.gguf's sha256 ...")
        self.assertEqual(snap()["phase"], "finish")
        p._line("checking Qwen4-UD-IQ4_XS-00001-of-00002.gguf: 5.1 / 20.5 GB")
        self.assertEqual((snap()["phase"], snap()["phase_percent"], p.snapshot()["bytes_per_s"]), ("check", 24, None))
        p._line("checking Qwen4-UD-IQ4_XS-00001-of-00002.gguf: 20.5 / 20.5 GB")
        p._line("[ok] Qwen4-UD-IQ4_XS-00001-of-00002.gguf downloaded")
        self.assertEqual(snap()["phase"], "finish")
        p._line("=== Step 6: the pack ===")
        p._line("Building the pack (a few minutes) ...")
        p._line("[20/40] tensors of the pack")
        self.assertEqual((snap()["phase"], snap()["phase_percent"]), ("prepare", 25))
        p._line("The MTP drafter from the model's NextN block (its 256 experts requantized to 2 bits; a few minutes) ...")
        p._line("[128/256] the MTP drafter's experts (40 s)")
        self.assertEqual((snap()["phase"], snap()["phase_percent"]), ("prepare", 75))
        p._line("[256/256] the MTP drafter's experts (80 s)")
        p._line("[ok] pack: built")
        self.assertEqual(snap()["phase"], "finish")
        p._line("Downloading the vision tower ...")                # (after the model: its total carries on)
        p._line("0.5 / 0.9 GB (55%) · 90 MB/s")
        self.assertEqual(snap(), {"state": "downloading", "phase": "download", "phase_percent": None,
                                  "completed": 32_500_000_000, "total": 33_000_000_000, "percent": 98})
        p._line("Measuring the speed on this PC (a few minutes) ...")
        self.assertEqual((snap()["phase"], snap()["phase_percent"]), ("measure", None))
        self.assertTrue(p.active())
        p.cancel()
        p._line("12.0 / 32.0 GB")                                # (after Cancel: nothing changes it)
        self.assertEqual(snap()["state"], "cancelled")

    def test_the_quant_being_set_up_is_not_a_downloaded_one_yet(self):
        """The quant's files were whole before the setup checked them and built its pack: it showed among the downloaded
        quants ("Not set up") and its row with the progress and Cancel went away."""
        from serve.test_models import qwen_cfg
        qwen_cfg(self.d)
        key = "qwen4-35b-iq4_xs"
        whole = [{"id": key, "model": "qwen4-35b-a3b", "quant": "unsloth UD-IQ4_XS", "folder": str(self.d / "IQ4_XS"),
                  "bytes": 1, "ready": True, "why": None, "can_switch": True}]
        with mock.patch.object(model_pull.models, "downloaded_quants", return_value=whole):
            self.assertEqual([q["id"] for q in self.req("GET", "/api/models")[1]["quants"]], [key])
            installed = {c["id"]: c["installed"] for c in self.req("GET", "/api/catalog")[1]["models"]}
            self.assertTrue(installed[key])                     # (its pack built: the Qwen4 config switches to it)
            self.hook("import time\ntime.sleep(30)\n")
            p = self.svc.pull_slot().start(key, None)
            self.addCleanup(p.cancel)
            self.assertEqual(self.req("GET", "/api/models")[1]["quants"], [])
            installed = {c["id"]: c["installed"] for c in self.req("GET", "/api/catalog")[1]["models"]}
            self.assertFalse(installed[key])
        self.assertGreater(p.expected, 30e9)                    # (the row's size: the model and its vision tower)

    def test_progress_line(self):
        m = model_pull.PROGRESS.search("  12.3 / 96.5 GB (13%) · 40 MB/s · 4 files at once")
        self.assertEqual((m.group(1), m.group(2), m.group(3), m.group(4)), ("12.3", "96.5", "13", "40"))
        cmd = model_pull.setup_command("qwen4-35b", {"installer": {"models_dir": "/m"}})
        self.assertIn("--download-model", cmd)
        self.assertEqual(cmd[cmd.index("--models-dir") + 1], "/m")
        self.assertNotIn("--backend", cmd)


class AddModel(Pull):
    """Add a model by its address (the Models page; /api/pull with hf.co/ORG/NAME:QUANT): its header looked at
    (tools/model_add.py, faked here), then the setup run with --add-model - or refused, saying what is missing."""
    V = {"kind": "file", "ok": True, "family": "moe", "untested": False, "engine": "MoE engine",
         "name": "Qwen3-30B-A3B-Instruct-2507", "file_name": "Qwen3-30B-A3B-Instruct-2507", "architecture": "qwen3moe",
         "repo": "someone/Qwen3-30B-A3B-Instruct-2507-GGUF", "quant": "Q4_K_M", "path": None,
         "source": "someone/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M", "size_gb": 3.0, "files": 1,
         "problems": [], "warnings": ["Not measured by Mantissa: it may run slower or answer worse than the listed files."]}

    def look(self, v=None, engine=True):
        import model_add
        got = []

        def look(source, quant=None, opener=None, folders=True):
            got.append((source, quant))
            return dict(v or self.V)
        p = mock.patch.object(model_add, "look", look)
        p.start()
        self.addCleanup(p.stop)
        if engine:
            e = mock.patch.object(model_pull, "engine_missing", lambda family, ccs=None: None)   # (its engine here)
            e.start()
            self.addCleanup(e.stop)
        return got

    def test_inspect_then_add(self):
        asked = self.look()
        s, b = self.req("POST", "/api/models/inspect", {"source": " someone/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M "})
        self.assertEqual((s, b["family"], b["ok"]), (200, "moe", True))
        self.hook()
        s, b = self.req("POST", "/api/models/add", {"source": self.V["source"]})
        self.assertEqual((s, b["pull"]["model"]), (202, self.V["source"]))
        self.assertEqual(len(asked), 1)                           # (the verdict kept: not looked at again)
        p = self.svc.pull_slot().current
        p.proc.wait(10)
        for _ in range(100):
            if p.snapshot()["state"] == "success":
                break
            time.sleep(0.05)
        self.assertEqual(p.snapshot()["state"], "success")
        self.assertEqual(p.expected, 3 * 10 ** 9)

    def test_a_file_on_this_pc_is_not_a_download(self):
        """Its size is not in the total: only its drafter and image encoder come in."""
        self.look(dict(self.V, repo=None, quant=None, path="/models/mine.gguf", source="/models/mine.gguf", size_gb=17.0))
        self.hook()
        s, _ = self.req("POST", "/api/models/add", {"source": "/models/mine.gguf"})
        self.assertEqual(s, 202)
        p = self.svc.pull_slot().current
        p.proc.wait(10)
        self.assertEqual(p.expected, 0)

    def test_the_drafter_that_comes_with_a_model_counts_in_its_download(self):
        for options, gb in ((None, 5), ({"draft": "none"}, 3)):
            self.look(dict(self.V, drafter_gb=2.0))
            self.hook()
            s, _ = self.req("POST", "/api/models/add", {"source": self.V["source"], "options": options})
            self.assertEqual(s, 202)
            p = self.svc.pull_slot().current
            p.proc.wait(10)
            self.assertEqual(p.expected, gb * 10 ** 9)

    def test_a_drafter_added_to_a_model_set_up_without_one(self):
        """Its MTP layer is a file of its own: the setup is asked for it, and the download is that file alone."""
        self.look()
        self.hook()
        slot, got = self.svc.pull_slot(), []
        add = slot.add
        slot.add = lambda *a, **k: got.append((a[0], k)) or add(*a[:3])
        cfg = json.loads(self.other.read_text())
        cfg["installer"] = {**(cfg.get("installer") or {}), "quant": "x"}
        self.other.write_text(json.dumps(cfg))
        with mock.patch.object(models, "mtp_to_get", lambda c: {"gb": 2.0, "here": False}), \
                mock.patch("mantissa_quants.config_key", lambda c: self.V["source"]):
            s, _ = self.req("POST", "/api/models/add", {"source": self.V["source"], "options": {"draft": "mtp"}})
        self.assertEqual(s, 202)
        slot.current.proc.wait(10)
        self.assertEqual((got, slot.current.expected), ([(self.V["source"], {"drafter": True})], 2 * 10 ** 9))

    def test_what_will_not_run_is_refused_saying_why(self):
        self.look(dict(self.V, ok=False, family=None, problems=["no Mantissa engine runs the architecture llama"]))
        s, b = self.req("POST", "/api/models/add", {"source": "x/y:Q"})
        self.assertEqual(s, 400)
        self.assertIn("architecture llama", b["error"]["message"])
        self.assertIsNone(self.svc.pull_slot().current)
        s, b = self.req("POST", "/api/models/inspect", {"source": ""})
        self.assertEqual(s, 400)

    def test_without_its_engine_it_is_refused(self):
        self.look(engine=False)
        with mock.patch.object(model_pull, "GEMMA4_EXE", Path(tempfile.gettempdir()) / "none.exe"):
            s, b = self.req("POST", "/api/models/inspect", {"source": self.V["source"]})
            self.assertEqual((s, b["ok"], b["problems"]), (200, False, ["this Mantissa doesn't include its engine yet"]))
            s, b = self.req("POST", "/api/models/add", {"source": self.V["source"]})
            self.assertEqual(s, 400)
        self.assertIsNone(self.svc.pull_slot().current)
        with mock.patch.object(model_pull, "GEMMA4_EXE", Path(__file__)):
            self.assertEqual(model_pull.engine_missing("moe", [61]), "this PC's GPU can't run its engine")
            self.assertIsNone(model_pull.engine_missing("moe", [89]))
            self.assertIsNone(model_pull.engine_missing("moe", []))      # (no GPU readable: the setup's check says)
        self.assertIsNone(model_pull.engine_missing("qwen", [61]))

    def test_a_folder_on_this_pc_lists_its_models(self):
        """Those to pick first, then the ones in the list already, then what can't run: refused by its header, or by
        this PC's GPU."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from test_model_add import dense, qwen3moe, whole
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            whole(d / "a-moe.gguf", *qwen3moe())
            mine = whole(d / "b-listed.gguf", *dense())
            whole(d / "c-new.gguf", *dense())
            meta, t = dense()
            whole(d / "d-unknown.gguf", dict(meta, **{"general.architecture": "newthing"}), t)
            stop = lambda family, ccs=None: "this PC's GPU can't run its engine" if family == "moe" else None  # noqa: E731
            with mock.patch.object(model_pull, "engine_missing", stop), \
                    mock.patch.object(models, "files_here", lambda root: {models.file_id(mine)}):
                s, b = self.req("POST", "/api/models/inspect", {"source": str(d)})
            self.assertEqual((s, b["kind"]), (200, "folder"))
            self.assertEqual([(f["name"], f["here"], f["ok"]) for f in b["files"]],
                             [("c-new", False, True), ("b-listed", True, True), ("a-moe", False, False),
                              ("d-unknown", False, False)])
            self.assertEqual(b["files"][2]["problems"], ["this PC's GPU can't run its engine"])
            self.assertIn("newthing", b["files"][3]["problems"][0])

    def test_browse_opens_this_pcs_dialog(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import pick_path
        with mock.patch.object(pick_path, "can_pick", return_value=True), \
                mock.patch.object(pick_path, "model", lambda start: start + "/m.gguf"):
            self.assertEqual(self.req("POST", "/api/models/pick", {"start": "/x"}), (200, {"path": "/x/m.gguf"}))
        with mock.patch.object(pick_path, "can_pick", return_value=False):
            s, b = self.req("POST", "/api/models/pick", {})
        self.assertEqual((s, b["error"]["message"]), (400, "This system has no file picker. Paste the path instead."))
        s, _, _ = self.raw("POST", "/api/models/pick", {}, {"Origin": "http://evil.example"})
        self.assertEqual(s, 403)

    def test_no_connection_is_said_plainly(self):
        import model_add
        with mock.patch.object(model_add, "look", side_effect=OSError("<urlopen error [Errno 11001]>")):
            s, b = self.req("POST", "/api/models/inspect", {"source": "x/y"})
        self.assertEqual((s, b["error"]["message"]), (400, "Hugging Face doesn't answer. Check the connection."))

    def test_a_folder_is_listed_only_on_this_pc(self):
        import model_add
        got = []
        with mock.patch.object(model_add, "folder", lambda p: got.append(p)), \
                self.assertRaisesRegex(ValueError, "only on the PC Mantissa runs on"):
            self.svc.inspect_model(tempfile.gettempdir())                 # (as another device's request asks it)
        self.assertEqual(got, [])

    def test_the_files_of_the_models_in_the_list(self):
        """Known by the file itself, whatever name or link leads to it."""
        gguf = self.d / "mine" / "m.gguf"
        gguf.parent.mkdir()
        gguf.write_bytes(b"x")
        cfg = json.loads(self.other.read_text())
        cfg["args"] = [str(gguf) if str(x).endswith(".gguf") else x for x in cfg["args"]]
        self.other.write_text(json.dumps(cfg))
        os.link(gguf, self.d / "same.gguf")
        (self.d / "not-it.gguf").write_bytes(b"x")
        here = models.files_here(self.d)
        self.assertEqual([models.file_id(self.d / n) in here for n in ("mine/m.gguf", "same.gguf", "not-it.gguf")],
                         [True, True, False])

    def test_only_from_the_apps_own_page(self):
        self.look()
        s, _, _ = self.raw("POST", "/api/models/inspect", {"source": "x/y"}, {"Origin": "http://evil.example"})
        self.assertEqual(s, 403)

    def test_ollamas_hf_co_address_adds_it(self):
        asked = self.look()
        self.hook()
        s, body, _ = self.raw("POST", "/api/pull", {"model": "hf.co/someone/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M"})
        self.assertEqual(json.loads(body.splitlines()[-1]), {"status": "success"})
        self.assertEqual(asked, [("someone/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M", None)])

    def test_the_setup_command(self):
        cmd = model_pull.add_command("o/n:Q4_K_M", {"installer": {"models_dir": "/m"}})
        self.assertEqual(cmd[2:], ["--setup", "--add-model", "o/n:Q4_K_M", "--download-model", "--yes", "--plain",
                                   "--no-start", "--models-dir", "/m"])
        self.assertIn("--keep-config", model_pull.add_command("o/n:Q", None, keep_config=True))
        self.assertNotIn("--drafting", cmd)
        self.assertEqual(model_pull.add_command("o/n:Q", None, drafter=True)[-2:], ["--drafting", "on"])


class OtherQuantsTest(unittest.TestCase):
    """The Models page's "Other quants": the files the setup offers, each through the setup's own flags."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def cat(self, ccs=(86,)):
        return model_pull.catalog(self.root, {}, list(ccs), other_sizes={})

    def test_the_setup_lists_match(self):
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        self.assertEqual({key for _, _, key, _ in model_pull.OTHER}, set(mantissa.QWEN_QUANTS))
        self.assertEqual(model_pull.QWEN_MIN_CC, mantissa.MIN_CC)

    def test_offered_from_v100_on(self):
        self.assertEqual([m["id"] for m in self.cat(ccs=(61,))], [])         # (Pascal: before the Qwen path's kernels)
        every = list(model_pull.Q.QWEN4_QUANTS)                              # (smallest first, UD-Q4_K_S among them)
        self.assertEqual(len(every), 28)                       # (ISTA-DASLab's 8 GSQ-RCO, AgentionAI's 4 Gyro, unsloth's 16)
        self.assertEqual(every[0], "qwen4-35b-gsq-iq3_xxs")
        self.assertEqual([by for _, _, _, by in model_pull.OTHER][:13],
                         ["ISTA-DASLab"] + ["AgentionAI"] * 4 + ["ISTA-DASLab"] * 7 + ["unsloth"])
        self.assertIn("qwen4-35b", every)
        self.assertEqual([m["id"] for m in self.cat(ccs=(70,)) if "/" not in m["id"]], every)
        self.assertEqual([m["id"] for m in self.cat(ccs=(61, 89)) if "/" not in m["id"]], every)
        self.assertEqual([m["id"] for m in self.cat(ccs=()) if "/" not in m["id"]], every)  # (no GPU readable: the setup's check says)

    def test_the_recommended_quant_is_the_setups(self):
        """One quant marked, the one the setup recommends for this PC's RAM and the GPU the model runs on: on 8 GB
        ISTA-DASLab's GSQ-RCO IQ3_XXS, never the faster Gyro-M-fast."""
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        gsq, q4 = model_pull.Q.QWEN4_GSQ, "qwen4-35b-q4_k_xl"
        gpu = lambda i, gb, unified=False: {"index": i, "vram_gb": gb, "arch": 120, "unified_memory": unified}  # noqa: E731
        for ram, gpus, cfg, want in ((31.6, [gpu(0, 7.96)], None, [gsq]), (15.6, [gpu(0, 7.96)], None, [gsq]),
                                     (31.6, [gpu(0, 16.0)], None, [q4]),
                                     (31.6, [gpu(0, 16.0), gpu(1, 8.0)], {"gpu": [1]}, [gsq]),   # (the one it runs on)
                                     (31.6, [gpu(0, 8.0), gpu(1, 16.0)], None, [q4]),            # (none said: the largest)
                                     (31.6, [gpu(0, 4.0)], None, []),                            # (Qwen4 doesn't start there)
                                     (31.6, [], None, []), (0.0, [gpu(0, 8.0)], None, []),       # (not readable)
                                     (31.6, [gpu(0, 31.6, True)], None, [])):
            with self.subTest(ram=ram, gpus=gpus, cfg=cfg), mock.patch.object(mantissa, "mem_gb", return_value=(ram, ram)), \
                    mock.patch.object(model_pull, "_nvidia_gpus", return_value=gpus):
                got = [m["id"] for m in model_pull.catalog(self.root, cfg, [120], other_sizes={}) if m["recommended"]]
                self.assertEqual(got, want)

    def test_a_file_too_big_for_the_pc_is_said_before_the_download(self):
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        card = lambda gb, i=0, unified=False: {"index": i, "vram_gb": gb, "arch": 86, "unified_memory": unified}   # noqa: E731
        for ram, gpus, cfg, drive, want in ((31.6, [card(8.0)], None, "nvme", None),
                                            (15.7, [card(8.0)], None, "nvme", "Slower on this PC: it needs 32 GB of RAM."),
                                            (15.7, [card(8.0)], None, "hdd", "Much slower on this PC: it needs 32 GB of RAM, or an NVMe SSD."),
                                            (15.7, [card(24.0), card(8.0, 1)], {"gpu": [1]}, "", "Slower on this PC: it needs 32 GB of RAM."),
                                            (15.7, [], None, "", None), (15.7, [card(15.7, 0, True)], None, "", None)):
            with self.subTest(ram=ram, gpus=gpus, drive=drive), mock.patch.object(mantissa, "mem_gb", return_value=(ram, ram)), \
                    mock.patch.object(model_pull, "_nvidia_gpus", return_value=gpus), \
                    mock.patch.object(model_pull.pc_fit, "drive_kind", return_value=drive):
                self.assertEqual(model_pull.short_of("qwen", 21.0, self.root, cfg, 19.9), want)
                warns = {m["id"]: m["warn"] for m in model_pull.catalog(self.root, cfg, [86], other_sizes={})}
                self.assertEqual(warns["qwen4-35b-q4_k_xl"], want)

    def test_inkling_where_its_engine_and_gpu_are(self):
        """Inkling 2 Mini: a model of its own (not under Qwen4's quants), offered with its engine and an RTX 30 on."""
        exe = self.root / "mantissa-ik2"
        with mock.patch.object(model_pull, "IK2_EXE", exe):
            self.assertNotIn("inkling-2-mini", [m["id"] for m in self.cat(ccs=(120,))])   # (no engine: Linux)
            exe.write_bytes(b"x")
            ink = [m for m in self.cat(ccs=(120,)) if m["id"] == "inkling-2-mini"]
            self.assertEqual(len(ink), 1)
            self.assertEqual((ink[0]["family"], ink[0]["group"], ink[0]["model"], ink[0]["installed"]),
                             ("ik2", "model", "inkling-2-mini", False))
            self.assertNotIn("inkling-2-mini", [m["id"] for m in self.cat(ccs=(75,))])   # (an RTX 20: Qwen4 only)
            self.assertNotIn("inkling-2-mini", [m["id"] for m in self.cat(ccs=())])      # (no GPU readable)
            self.assertIn("inkling-2-mini", [m["id"] for m in self.cat(ccs=(75, 86))])
            (self.root / "mantissa-inkling-2-mini.json").write_text(json.dumps(
                {"exe": "mantissa-ik2", "installer": {"family": "ik2", "quant": "UD-Q4_K_XL"}}))
            with mock.patch.object(model_pull.models, "config_paths",
                                   return_value=[self.root / "mantissa-inkling-2-mini.json"]):
                ink = [m for m in self.cat(ccs=(86,)) if m["id"] == "inkling-2-mini"]
            self.assertTrue(ink[0]["installed"])

    def test_inkling_as_the_setup_has_it(self):
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        ident, fam, key, _ = model_pull.INKLING
        self.assertIn(ident, mantissa.INKLING_IDS)
        self.assertEqual((model_pull.INKLING_MIN_CC, model_pull.INKLING_GB), (mantissa.INKLING_MIN_CC, mantissa.INKLING_GB))
        self.assertEqual(model_pull.IK2_EXE, mantissa.IK2_EXE)
        cmd = model_pull.setup_command(ident, None)
        a = argparse.Namespace(model=cmd[cmd.index("--model") + 1], qwen_quant=None)
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.family, "ik2")

    def test_gemma4_where_its_engine_and_gpu_are(self):
        """Gemma 4 26B-A4B: a model of its own, offered with its engine and an RTX 20 on."""
        exe = self.root / "mantissa-gemma4"
        with mock.patch.object(model_pull, "GEMMA4_EXE", exe):
            self.assertNotIn("gemma-4-26b-a4b", [m["id"] for m in self.cat(ccs=(120,))])   # (no engine)
            exe.write_bytes(b"x")
            gem = [m for m in self.cat(ccs=(75,)) if m["id"] == "gemma-4-26b-a4b"]
            self.assertEqual([(m["family"], m["group"], m["name"], m["installed"]) for m in gem],
                             [("gemma4", "model", "Gemma 4 26B-A4B", False)])
            self.assertNotIn("gemma-4-26b-a4b", [m["id"] for m in self.cat(ccs=(61,))])
            self.assertNotIn("gemma-4-26b-a4b", [m["id"] for m in self.cat(ccs=())])
            (self.root / "mantissa-gemma-4-26b-a4b.json").write_text(json.dumps(
                {"exe": "mantissa-gemma4", "installer": {"family": "gemma4", "quant": "UD-Q4_K_XL"}}))
            with mock.patch.object(model_pull.models, "config_paths",
                                   return_value=[self.root / "mantissa-gemma-4-26b-a4b.json"]):
                gem = [m for m in self.cat(ccs=(86,)) if m["id"] == "gemma-4-26b-a4b"]
            self.assertTrue(gem[0]["installed"])

    def test_a_line_beside_a_name_that_misleads(self):
        """UD-Q2_K_XL's experts are in 3 and 4 bits: its row says so, the others' rows say nothing."""
        said = {m["id"]: m["note"] for m in self.cat() if m["note"]}
        self.assertEqual(said, model_pull.Q.QWEN4_NOTES)
        self.assertEqual(list(said), ["qwen4-35b-q2_k_xl"])

    def test_gemma4_as_the_setup_has_it(self):
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        ident, fam, key, _ = model_pull.GEMMA4
        self.assertIn(ident, mantissa.GEMMA4_IDS)
        self.assertEqual((model_pull.GEMMA4_MIN_CC, model_pull.GEMMA4_GB), (mantissa.GEMMA4_MIN_CC, mantissa.GEMMA4_GB))
        self.assertEqual(model_pull.GEMMA4_EXE, mantissa.GEMMA4_EXE)
        cmd = model_pull.setup_command(ident, None)
        a = argparse.Namespace(model=cmd[cmd.index("--model") + 1], qwen_quant=None)
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.family, "gemma4")
        # its other files: the setup's own, by the same ids and sizes
        self.assertEqual({mantissa.gemma4_id(q): (q, gb) for q, (_, gb, _) in mantissa.GEMMA4_QUANTS.items()
                          if q != mantissa.GEMMA4_QUANT}, model_pull.GEMMA4_OTHER)
        self.assertEqual(mantissa.GEMMA4_QUANT, key)

    def test_the_parts_beside_a_quant_as_the_setup_has_them(self):
        """What the page adds to a quant's weight: the setup's own files and sizes, in the folder it puts them in."""
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        for fam, name in (("gemma4", "GEMMA4"), ("mistral5", "MISTRAL5")):
            v = {k: getattr(mantissa, f"{name}_{k}") for k in ("DIR", "MTP", "MTP_GB", "MMPROJ", "MMPROJ_GB")}
            self.assertEqual(model_pull.EXTRAS[fam], {"mtp": (v["MTP_GB"], f"{v['DIR']}/{v['MTP']}"),
                                                      "images": (v["MMPROJ_GB"], f"{v['DIR']}/vision/{v['MMPROJ']}")})
        self.assertEqual(model_pull.EXTRAS["ik2"], {"images": (mantissa.INKLING_MMPROJ_GB,
                                                               f"{mantissa.INKLING_DIR}/vision/{mantissa.INKLING_MMPROJ}")})
        self.assertEqual(model_pull.MODEL_GB[model_pull.MISTRAL5[0]], mantissa.MISTRAL5_QUANTS[mantissa.MISTRAL5_QUANT][1])

    def test_a_download_is_weighed_by_its_parts(self):
        """Each quant to download with its key, its weight alone, and which of the parts beside it are here already."""
        with mock.patch.object(model_pull, "MISTRAL5_EXE", self.root / "nemo"):
            (self.root / "nemo").write_bytes(b"x")
            cfg = {"installer": {"models_dir": str(self.root / "m")}}
            cat = lambda: {c["id"]: c for c in model_pull.catalog(self.root, cfg, [120], other_sizes={"qwen4-35b": 35.1})}  # noqa: E731
            gyro = cat()["mistral-5-nano"]
            self.assertEqual((gyro["key"], gyro["parts"], gyro["have"]), ("Gyro-S", {"model": 23.21, "mtp": 3.53, "images": 3.34}, []))
            self.assertEqual(gyro["choices"], {"draft": ["mtp", "none"], "images": True})
            mtp = self.root / "m" / model_pull.EXTRAS["mistral5"]["mtp"][1]
            mtp.parent.mkdir(parents=True)
            with open(mtp, "wb") as f:
                f.truncate(1_000_000_000)                  # (a download stopped halfway)
            self.assertEqual(cat()["mistral-5-nano"]["have"], [])
            with open(mtp, "wb") as f:
                f.truncate(3_530_000_000)
            self.assertEqual(cat()["mistral-5-nano"]["have"], ["mtp"])
            self.assertEqual((cat()["qwen4-35b"]["key"], cat()["qwen4-35b"]["choices"]["draft"]), ("qwen4-35b", ["mtp", "none"]))

    def test_a_download_with_what_was_picked(self):
        """The drafter and images picked reach the setup's command and the download's size; a quant set up already keeps
        its context when its setup runs again for one of them."""
        got = []
        with mock.patch.object(model_pull, "MISTRAL5_EXE", self.root / "nemo"), \
                mock.patch.object(model_pull, "_nvidia_ccs", return_value=[120]):
            (self.root / "nemo").write_bytes(b"x")
            slot = model_pull.Puller(self.root, lambda ident, cfg, options=None: got.append(options) or
                                     [sys.executable, "-c", "print('ok')"])

            def pull(options):
                p = slot.start("mistral-5-nano-gyro-s", None, options)
                p.proc.wait(10)
                for _ in range(100):
                    if not p.active():
                        break
                    time.sleep(0.05)
                return p.expected / 1e9
            self.assertAlmostEqual(pull(None), 23.21 + 3.53 + 3.34, places=2)
            self.assertAlmostEqual(pull({"draft": "none", "images": False}), 23.21, places=2)
            self.assertEqual(got[-1], {"draft": "none", "images": False, "context": None})
            (self.root / "mantissa-mistral-5-nano-gyro-s.json").write_text(json.dumps(
                {"exe": "mantissa-nemochonk", "args": ["--model", "m.gguf", "--max-context", "131072"], "model_name": "mistral-5-nano",
                 "installer": {"family": "mistral5", "quant": "Gyro-S"}}))
            self.assertAlmostEqual(pull({"draft": "mtp", "images": False}), 3.53, places=2)
            self.assertEqual(got[-1]["context"], 131072)
            for bad in ({"draft": "dflash2"}, {"images": 1}, {"context": 4096}, "mtp"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    slot.start("mistral-5-nano-gyro-s", None, bad)
        cmd = model_pull.setup_command("mistral-5-nano-gyro-s", None, False, {"draft": "none", "images": False, "context": 131072})
        self.assertEqual(cmd[cmd.index("--drafting"):], ["--drafting", "off", "--no-vision", "--context", "131072"])
        for word in ("--drafting", "--no-vision", "--context"):
            self.assertNotIn(word, model_pull.setup_command("mistral-5-nano-gyro-s", None))
            self.assertIn(f'ap.add_argument("{word}"', (model_pull.ROOT / "mantissa.py").read_text(encoding="utf-8"))

    def test_inkling_s_quants_are_the_setup_s(self):
        """Every quant of Inkling 2 Mini the setup offers, by the same ids and sizes."""
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        self.assertEqual({mantissa.inkling_id(q): (q, gb) for q, (_, gb, _) in mantissa.INKLING_QUANTS.items()
                          if q != mantissa.INKLING_QUANT}, model_pull.INKLING_OTHER)

    def test_the_listed_quants(self):
        """tools/quant_list.json's files: after the setup's own and never twice, by their address, with their level, and
        "not tested"; one set up here is installed under the key its setup gives it."""
        def f(family, model, repo, quant, label, shown=None):
            return {"family": family, "model": model, "shown": shown, "repo": repo, "quant": quant, "label": label,
                    "by": {"agentionai": "AgentionAI"}.get(repo.split("/")[0], repo.split("/")[0]), "gb": 20.0, "experts_gib": 15.0}
        heretic = f("gemma4", "gemma-4-26b-a4b", "ISTA-DASLab/G-GGUF", "IQ3_S", "GSQ-RCO-IQ3_S")
        files = [f("qwen", "qwen4-35b-a3b", "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_S", "UD-Q4_K_S"),      # (the setup's own)
                 f("qwen", "qwen4-35b-a3b", "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q6_K", "UD-Q6_K"),
                 f("qwen", "qwen3.8-flash-next", "agentionai/Q-GGUF", "TQ1_0", "Gyro-TQ1_0", "Qwen3.8-Flash-Next"), heretic]
        with mock.patch.object(model_pull.Q, "quant_list", return_value=files), \
                mock.patch.object(model_pull, "GEMMA4_EXE", Path(__file__)):
            got = {c["id"]: c for c in self.cat(ccs=(120,)) if "/" in c["id"]}
            self.assertEqual(list(got), ["unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K", "agentionai/Q-GGUF:TQ1_0", "ISTA-DASLab/G-GGUF:IQ3_S"])
            self.assertEqual([(c["level"], c["tested"], c["model"], c["quant"], c["key"]) for c in got.values()], [
                ("Q6", False, "qwen4-35b-a3b", "unsloth UD-Q6_K", "qwen4-35b-hf-ud-q6_k"),
                ("Q1", False, "qwen3.8-flash-next", "AgentionAI Gyro-TQ1_0", "qwen4-35b-hf-agentionai-q-tq1_0"),
                ("Q3", False, "gemma-4-26b-a4b", "ISTA-DASLab GSQ-RCO-IQ3_S", "ISTA-DASLab/G-GGUF:IQ3_S")])
            self.assertEqual([c["choices"]["images"] for c in got.values()], [True, True, True])
            self.assertEqual(got["agentionai/Q-GGUF:TQ1_0"]["parts"]["images"], 0.9)
            self.assertEqual([m for m in self.cat(ccs=(70,)) if m["id"] == "ISTA-DASLab/G-GGUF:IQ3_S"], [])   # (no GPU its engine runs on)
            p = self.root / "mantissa-gemma.json"
            p.write_text(json.dumps({"exe": "mantissa-gemma4", "installer": {"family": "gemma4", "quant": "ISTA-DASLab/G-GGUF:IQ3_S"}}))
            with mock.patch.object(model_pull.models, "config_paths", return_value=[p]):
                self.assertTrue(next(c for c in self.cat(ccs=(120,)) if c["id"] == "ISTA-DASLab/G-GGUF:IQ3_S")["installed"])

    def test_the_list_as_it_ships(self):
        """Each file of tools/quant_list.json: one of the models of the page, from a publisher quant_list.py reads, with a
        level, and the name its publisher and quant make."""
        import quant_list
        files = model_pull.Q.quant_list()
        self.assertTrue(files)
        for f in files:
            with self.subTest(file=f"{f['repo']}:{f['quant']}"):
                family, shown, repos = quant_list.REPOS[f["model"]]
                self.assertEqual((f["family"], f["shown"], f["by"], f["label"]),
                                 (family, shown, quant_list.maker(f["repo"]), quant_list.label(f["repo"], f["quant"], f["model"])))
                self.assertIn(f["repo"], repos)
                self.assertRegex(model_pull.Q.level(f"{f['by']} {f['label']}"), r"^(Q[1-8]|BF16)$")
                self.assertGreater(f["gb"], 1)

    def test_what_a_file_runs_into_on_this_pc(self):
        """A quant whose experts this PC's RAM can't hold says so before its download; one that fits says nothing."""
        import mantissa
        gpus = [{"index": 0, "arch": 120, "vram_gb": 8.0}]
        with mock.patch.object(model_pull, "MISTRAL5_EXE", Path(__file__)), mock.patch.object(mantissa, "mem_gb", return_value=(31.4, 20.0)), \
                mock.patch.object(model_pull, "_nvidia_gpus", return_value=gpus), \
                mock.patch.object(model_pull.pc_fit, "drive_kind", return_value="nvme"):
            warn = {c["id"]: c["warn"] for c in self.cat(ccs=(120,))}
        self.assertIsNone(warn["mistral-5-nano"])
        self.assertEqual(warn["mistral-5-nano-q8_k_xl"], "Slower on this PC: it needs 64 GB of RAM.")
        self.assertIsNone(warn["qwen4-35b-gsq-iq3_xxs"])

    def test_levels(self):
        for quant, level in {"UD-IQ3_XXS": "Q3", "GSQ-RCO-IQ3_S": "Q3", "MXFP4_MOE": "Q4", "Gyro-M-fast": "Q2", "Gyro-S": "Q1",
                             "Gyro-S-TQ1_0": "Q1", "AP-Q8_0": "Q8", "UD-Q2_0": "Q2", "BF16": "BF16", "my-mix": ""}.items():
            with self.subTest(quant=quant):
                self.assertEqual(model_pull.Q.level(quant), level)

    def test_another_qwen_quant_leaves_the_qwen_config_as_it_is(self):
        """The page's download of another Qwen4 quant rewrote the Qwen4 config (maybe the one running): its settings
        reset, its port 8080 again, the drafter measured beside the model running.  Now only the files and the pack:
        the page's Switch points the config at them."""
        got = []
        slot = model_pull.Puller(self.root, lambda ident, cfg, keep_config=False: got.append(keep_config) or
                                 [sys.executable, "-c", "print('ok')"])
        slot.start("qwen4-35b", None).proc.wait(10)
        self.assertEqual(got, [False])                     # (no Qwen4 config yet: the setup writes it)
        from serve.test_models import qwen_cfg
        qwen_cfg(self.root)
        slot.start("qwen4-35b-q4_k_m", None).proc.wait(10)
        self.assertEqual(got, [False, True])
        self.assertIn("--keep-config", model_pull.setup_command("qwen4-35b-q4_k_m", None, True))
        self.assertIn('ap.add_argument("--keep-config"', (model_pull.ROOT / "mantissa.py").read_text(encoding="utf-8"))

    def test_setup_commands(self):
        cmd = model_pull.setup_command("qwen4-35b", {"installer": {"models_dir": "/m"}})
        self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")], ["--model", "qwen4-35b"])
        self.assertEqual(cmd[cmd.index("--models-dir") + 1], "/m")
        self.assertNotIn("--models-dir", model_pull.setup_command("qwen4-35b", None))

    def test_the_setup_takes_the_commands(self):
        """mantissa.py's own argument check takes each command's --model."""
        sys.path.insert(0, str(model_pull.ROOT))
        import mantissa
        for ident, fam, key, _ in model_pull.OTHER:
            cmd = model_pull.setup_command(ident, None)
            a = argparse.Namespace(model=cmd[cmd.index("--model") + 1], qwen_quant=None)
            self.assertIsNone(mantissa.model_option(a), ident)
            self.assertEqual(a.qwen_quant, key)

    def test_pull_takes_an_other_id(self):
        slot = model_pull.Puller(self.root, lambda ident, cfg: [sys.executable, "-c", "print('ok')"])
        p = slot.start("qwen4-35b", None)
        p.proc.wait(10)
        with self.assertRaises(ValueError):
            model_pull.Puller(self.root, lambda i, c: []).start("some-other-model", None)

    def test_qwen4_35b(self):
        """Qwen4-35B-A3B in unsloth's UD-Q4_K_S: by unsloth, its setup id on the command line, its size (its two shards
        and its own vision tower), installed by its own config."""
        c = {m["id"]: m for m in self.cat()}
        q4 = c["qwen4-35b"]
        self.assertEqual((q4["family"], q4["group"], q4["by"], q4["note"]), ("qwen", "other", "unsloth", ""))
        self.assertEqual(q4["name"], "Qwen4-35B-A3B · unsloth UD-Q4_K_S")
        model_pull._other_gb.clear()
        try:
            self.assertAlmostEqual(model_pull._other_sizes()["qwen4-35b"], 35.1, delta=0.1)   # (34.2 + the 0.9 GB mmproj)
        finally:
            model_pull._other_gb.clear()
        self.assertFalse(q4["installed"])
        (self.root / "mantissa-qwen4-35b.json").write_text(json.dumps(
            {"exe": "x", "args": ["--pack", "p", "--ple-gguf", "g"],
             "installer": {"family": "qwen", "quant": "Qwen4-35B-A3B-UD-Q4_K_S", "qwen_quant": "qwen4-35b"}}))
        self.assertTrue({m["id"]: m for m in self.cat()}["qwen4-35b"]["installed"])


if __name__ == "__main__":
    unittest.main()

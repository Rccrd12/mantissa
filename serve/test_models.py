"""serve/test_models.py - the web app's Models page: the run configs listed with their engine settings, the settings
written back into a config (checked first, its other keys kept), and a switch to another model - against the mock
engine, no GPU.

    python -m unittest serve.test_models -v
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import models as M  # noqa: E402
import mantissa_quants  # noqa: E402  (tools/, on the path once serve.models is imported)
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
import serve.server as SV  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def qwen_cfg(d: Path, name="mantissa-qwen4-35b.json", mtp=True, **extra) -> Path:
    """Qwen4-35B-A3B's config as mantissa.py's setup writes it (write_config_qwen): its pack with the MTP drafter in it."""
    model = d / "Qwen4-35B-A3B"
    pack = model / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    if mtp:
        (pack / "mtp").mkdir(exist_ok=True)
        (pack / "mtp" / "dense.txt").write_text("d\n")
    gguf = model / "Qwen4-35B-A3B-UD-Q4_K_S.gguf"
    gguf.write_bytes(b"x" * 1000)
    args = ["--pack", str(pack), "--native", str(gguf), "--ple-gguf", str(gguf), "--spec", "2", "--prefill", "2048",
            "--expert-cache", "auto", "--max-context", "65536", "--kv", "int8", "--vram-reserve-mib", "1200"]
    args += (["--mtp", str(pack / "mtp")] if mtp else []) + ["--vision"]
    cfg = {"exe": "/b/mantissa", "args": args, "tokenizer": str(pack / "tokenizer"), "model_name": "qwen4-35b-a3b",
           "gpu": [0, 1], "port": 8080, "vision": {"mmproj": "/v/mmproj.gguf"}, "env": {"MANTISSA_EXPERT_RAM_GB": "20"},
           "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, "reasoning_effort": "high",
           "installer": {"family": "qwen", "quant": "unsloth UD-Q4_K_S", "qwen_quant": "qwen4-35b", "models_dir": str(d),
                         "model_dir": str(model), "written": "2026-11-20 09:00"},
           **extra}
    p = d / name
    p.write_text(json.dumps(cfg, indent=1))
    return p


def ik2_cfg(d: Path, name="mantissa-ik2.json", vision=True) -> Path:
    """Inkling 2's config as its own start writes it (mantissa-ik2: --model, its drafter by --draft)."""
    model = d / "Inkling-2"
    model.mkdir(parents=True, exist_ok=True)
    gguf = model / "Inkling-2-UD-Q4_K_XL.gguf"
    gguf.write_bytes(b"i" * 1000)
    cfg = {"exe": "/b/mantissa-ik2", "args": ["--model", str(gguf), "--max-context", "262144"],
           "env": {"IK2_KV": "fp8"}, "tokenizer": "ik2/tokenizer", "model_name": "inkling-2", "gpu": [0],
           "sampling": {"temperature": 1.0, "top_p": 1.0}, "reasoning_effort": "auto",
           "installer": {"family": "ik2", "written": "2026-11-21 10:00"}}
    if vision:
        cfg["vision"] = {"mmproj": str(model / "mmproj-BF16.gguf"), "model": str(gguf)}
    p = d / name
    p.write_text(json.dumps(cfg, indent=1))
    return p


class Settings(unittest.TestCase):
    """A config's engine arguments as the page's settings, and back."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_qwen_read(self):
        s = M.settings_of(M.read(qwen_cfg(self.d)))
        self.assertEqual(s, {"context": 65536, "gpus": [0, 1], "env": {"MANTISSA_EXPERT_RAM_GB": "20"}, "images": True,
                             "reserve_mib": 1200, "draft": "mtp", "expert_cache": None, "prefill": 2048, "kv": "int8",
                             "ram_gb": 20, "low_memory": False})

    def test_qwen_low_memory_is_the_spill(self):
        """Low memory: MANTISSA_SPILL=1 in the config's env (under any of its names when read), dropped when off; a page
        that does not send it leaves the config as it is."""
        cfg = M.read(qwen_cfg(self.d))
        on = M.apply(cfg, {"low_memory": True})
        self.assertEqual(on["env"], {"MANTISSA_EXPERT_RAM_GB": "20", "MANTISSA_SPILL": "1"})
        self.assertTrue(M.settings_of(on)["low_memory"])
        self.assertEqual(M.apply(on, {"ram_gb": 20})["env"], on["env"])         # (not sent: kept)
        off = M.apply(on, {"low_memory": False, "ram_gb": 20})
        self.assertEqual(off["env"], {"MANTISSA_EXPERT_RAM_GB": "20"})
        self.assertFalse(M.settings_of(off)["low_memory"])
        old = dict(cfg, env={"STRATA_SPILL": "1"})
        self.assertTrue(M.settings_of(old)["low_memory"])                       # (an old name counts)
        self.assertEqual(M.apply(old, {"low_memory": False})["env"] if "env" in M.apply(old, {"low_memory": False})
                         else {}, {})
        with self.assertRaises(ValueError):
            M.apply(cfg, {"low_memory": "yes"})

    def test_qwen_written_back_with_the_rest_kept(self):
        cfg = M.read(qwen_cfg(self.d))
        new = M.apply(cfg, {"context": 131072, "reserve_mib": 1024, "expert_cache": 1200, "prefill": 4096, "kv": "fp16",
                            "gpus": [1], "env": {"A": "1"}, "ram_gb": None, "images": False, "draft": "none"})
        a = new["args"]
        for f, v in (("--max-context", "131072"), ("--vram-reserve-mib", "1024"), ("--expert-cache", "1200"),
                     ("--prefill", "4096"), ("--kv", "fp16"), ("--mtp-max-t", "1")):
            self.assertEqual(M.flag(a, f), v, f)
        self.assertEqual(M.flag(a, "--native"), M.flag(cfg["args"], "--native"))   # (what the page does not set: kept)
        self.assertNotIn("--vision", a)
        self.assertEqual((new["gpu"], new["env"], new["sampling"], new["port"]),
                         ([1], {"A": "1"}, cfg["sampling"], 8080))
        self.assertNotIn("vision", new)                       # (Images off: the encoder's entry kept aside ...)
        self.assertEqual(M.flag(M.apply(cfg, {"kv": "nvfp4"})["args"], "--kv"), "nvfp4")   # (NVFP4: kv_nvfp4.hpp)
        back = M.apply(new, {"images": True, "reserve_mib": None, "draft": "mtp", "env": {}, "ram_gb": 24})
        self.assertEqual(back["vision"], {"mmproj": "/v/mmproj.gguf"})   # (... and back when it is switched on)
        self.assertIn("--vision", back["args"])
        self.assertIsNone(M.flag(back["args"], "--vram-reserve-mib"))
        self.assertIsNone(M.flag(back["args"], "--mtp-max-t"))
        self.assertEqual(back["env"], {"MANTISSA_EXPERT_RAM_GB": "24"})
        self.assertEqual(M.settings_of(back)["draft"], "mtp")

    def test_qwen_drafting_only_with_its_drafter(self):
        cfg = M.read(qwen_cfg(self.d, mtp=False))
        self.assertEqual(M.choices(cfg)["draft"], ["none"])
        self.assertEqual(M.settings_of(cfg)["draft"], "none")
        with self.assertRaisesRegex(ValueError, "MTP drafter"):
            M.apply(cfg, {"draft": "mtp"})
        (self.d / "Qwen4-35B-A3B" / "pack" / "mtp").mkdir()
        (self.d / "Qwen4-35B-A3B" / "pack" / "mtp" / "dense.txt").write_text("d\n")
        new = M.apply(cfg, {"draft": "mtp"})
        self.assertEqual(M.flag(new["args"], "--mtp"), str(self.d / "Qwen4-35B-A3B" / "pack" / "mtp"))

    def test_checked_before_anything_changes(self):
        cfg = M.read(qwen_cfg(self.d))
        for bad in ({"context": "lots"}, {"gpus": []}, {"gpus": ["0"]}, {"reserve_mib": -1}, {"parallel": 2},
                    {"env": {"not a name": "1"}}, {"tp": 2}, {"prefill": 1.5}, {"kv": "fp8"}, {"ram_gb": -1}):
            with self.assertRaises(ValueError, msg=bad):
                M.apply(cfg, bad)

    def test_loader_variables_not_from_the_page(self):
        """LD_PRELOAD, PATH and the like change what the engine's process loads: refused, a config's own kept."""
        cfg = M.read(qwen_cfg(self.d))
        for k in ("LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "PATH", "Path", "PYTHONPATH", "BASH_ENV"):
            with self.assertRaises(ValueError, msg=k):
                M.apply(cfg, {"env": {k: "/tmp/x"}})
        own = dict(cfg, env={"LD_LIBRARY_PATH": "/opt/cuda/lib"})
        kept = M.apply(own, {"env": {"LD_LIBRARY_PATH": "/opt/cuda/lib", "MANTISSA_X": "1"}})
        self.assertEqual(kept["env"], {"LD_LIBRARY_PATH": "/opt/cuda/lib", "MANTISSA_X": "1"})
        with self.assertRaises(ValueError):
            M.apply(own, {"env": {"LD_LIBRARY_PATH": "/tmp/evil"}})

    def test_ik2_read_and_written_with_its_own_flags(self):
        cfg = M.read(ik2_cfg(self.d))
        self.assertEqual(M.settings_of(cfg), {"context": 262144, "gpus": [0], "env": {"IK2_KV": "fp8"}, "images": True,
                                              "parallel": 1, "cache_gb": None, "prefill_chunk": None,
                                              "cpu_threads": None})
        self.assertEqual(M.choices(cfg), {"draft": [], "images": True})
        self.assertEqual(M.apply(cfg, {"context": 131072})["args"], [cfg["args"][0], cfg["args"][1], "--max-context",
                                                                     "131072"])   # (an unchanged setting: no flag)
        new = M.apply(cfg, {"parallel": 4, "cache_gb": 12.5, "prefill_chunk": 512, "cpu_threads": 16})
        for f, v in (("--parallel", "4"), ("--cache-gb", "12.5"), ("--chunk", "512"), ("--threads", "16")):
            self.assertEqual(M.flag(new["args"], f), v, f)
        s = M.settings_of(new)
        self.assertEqual((s["parallel"], s["cache_gb"], s["prefill_chunk"], s["cpu_threads"]), (4, 12.5, 512, 16))
        back = M.apply(new, {"parallel": 1, "cache_gb": None, "prefill_chunk": None, "cpu_threads": None})
        self.assertEqual((M.flag(back["args"], "--parallel"), M.flag(back["args"], "--cache-gb"),
                          M.flag(back["args"], "--chunk"), M.flag(back["args"], "--threads")), ("1", None, None, None))
        two = M.apply(cfg, {"gpus": [0, 1]})
        self.assertEqual((two["gpu"], M.flag(two["args"], "--gpus")), ([0, 1], "2"))
        self.assertIsNone(M.flag(M.apply(two, {"gpus": [1]})["args"], "--gpus"))
        with self.assertRaisesRegex(ValueError, "single GPU"):
            M.apply(two, {"parallel": 2})
        for bad in ({"parallel": 0}, {"parallel": 9}, {"cache_gb": "x"}, {"prefill_chunk": 8}, {"kv": "int8"},
                    {"draft": "mtp"}):
            with self.assertRaises(ValueError, msg=bad):
                M.apply(cfg, bad)

    def test_hand_written_gguf_config(self):
        # a config written by hand for a GGUF in Downloads, beside other models: its quant from the file's name, its size
        # its own GGUF's parts alone (a model of 29 GB shown as 82 was the whole folder)
        dl = self.d / "Downloads"
        dl.mkdir()
        (dl / "Other-Model-Q4_K_M.gguf").write_bytes(b"o" * 5000)
        (dl / "Nano-IQ2_S.gguf").write_bytes(b"a" * 300)
        for i in (1, 2):
            (dl / f"Nano-MXFP4_MOE-0000{i}-of-00002.gguf").write_bytes(b"b" * 200)
        for name, gguf in (("mantissa-nano-iq2.json", "Nano-IQ2_S.gguf"),
                           ("mantissa-nano.json", "Nano-MXFP4_MOE-00001-of-00002.gguf")):
            (self.d / name).write_text(json.dumps({"exe": "/b/mantissa-nemochonk", "model_name": "nano",
                                                   "args": ["--model", str(dl / gguf), "--max-context", "8192"]}))
        with mock.patch.object(M, "machine_gpus", return_value=[]):
            got = {m["file"]: (m["quant"], m["size"]) for m in M.listing(self.d, None)["models"]}
        self.assertEqual(got, {"mantissa-nano-iq2.json": ("IQ2_S", 300), "mantissa-nano.json": ("MXFP4_MOE", 400)})

    def test_ik2_images_off_and_on(self):
        cfg = M.read(ik2_cfg(self.d))
        off = M.apply(cfg, {"images": False})
        self.assertEqual((off.get("vision"), off["vision_off"]), (None, cfg["vision"]))
        self.assertEqual(M.apply(off, {"images": True})["vision"], cfg["vision"])
        with self.assertRaisesRegex(ValueError, "without its image encoder"):
            M.apply(M.read(ik2_cfg(self.d, "mantissa-ik2-text.json", vision=False)), {"images": True})

    def test_listing(self):
        q, ik = qwen_cfg(self.d), ik2_cfg(self.d)
        (self.d / "mantissa-qwen4-35b.shared-settings.json").write_text("{}")
        os.utime(q, (time.time() - 100, time.time() - 100))
        with mock.patch.object(M, "machine_gpus", return_value=[{"index": 0, "name": "RTX 3090", "vram_gb": 24.0}]):
            out = M.listing(self.d, str(q))
        self.assertEqual([m["file"] for m in out["models"]], [ik.name, q.name])   # (the most recently used first)
        qm, im = out["models"][1], out["models"][0]
        self.assertEqual((qm["running"], qm["quant"], qm["family"]), (True, "unsloth UD-Q4_K_S", "qwen"))
        self.assertEqual((im["running"], im["quant"], im["family"], im["size"]), (False, "UD-Q4_K_XL", "ik2", 1000))
        self.assertEqual(qm["key"], "qwen4-35b")              # (the setup's key: the page matches the catalog's quants by it)
        self.assertEqual((qm["contexts"], im["contexts"]), (M.QWEN_CONTEXTS, M.CONTEXTS))
        self.assertEqual([x["index"] for x in out["gpus"]], [0, 1])               # (GPU 1: named by a config only)

    def test_context_range_per_model(self):
        # the Engine settings' Context size slider: Settings > Model's range for each model - up to what the model was
        # trained for (Inkling: its GGUF's header; Qwen4-35B-A3B: 1M, its card), else 256K, never below the config's own
        q, ik = qwen_cfg(self.d), ik2_cfg(self.d)
        M._trained.clear()
        with mock.patch.object(M, "machine_gpus", return_value=[]):
            got = {m["family"]: m["context_range"] for m in M.listing(self.d, None)["models"]}
        self.assertEqual(got["qwen"], {"min": 4096, "max": 1048576, "trained": 1048576, "tested": 262144})
        self.assertEqual(got["ik2"], {"min": 4096, "max": 262144, "trained": None, "tested": 262144})
        cfg = json.loads(q.read_text())
        cfg["args"][cfg["args"].index("--max-context") + 1] = "2097152"
        q.write_text(json.dumps(cfg))
        self.assertEqual(M.describe(q, None)["context_range"]["max"], 2097152)   # (never below the config's own)
        # Inkling: the GGUF header beside --model (the server's own reading), kept once read
        with mock.patch.object(M, "trained_context", return_value=1048576) as tc:
            for _ in range(2):
                self.assertEqual(M.describe(ik, None)["context_range"]["max"], 1048576)
        tc.assert_called_once_with(str((self.d / "Inkling-2").resolve()))
        M._trained.clear()

    def test_kv_placed_for_the_context(self):
        """A new context places Qwen4's KV as a setup at that size would: an 8 GB card keeps NVFP4 all in VRAM up to
        128K and streams it past that (2.0.2 kept --kv-streaming off at any size: 256K shrank the expert cache, 1M did
        not start); INT8 streams past ~20K.  The KV format is kept."""
        cfg = M.read(qwen_cfg(self.d, gpu=[0]))
        card = [{"index": 0, "vram_gb": 8.0}]
        fp4 = M.set_flag(cfg["args"], "--kv", "nvfp4") + ["--kv-streaming", "off"]
        for ctx, window in ((65536, None), (131072, None), (262144, "20480"), (1048576, "20480")):
            with self.subTest(ctx=ctx):
                a = M.kv_for_context(cfg, fp4, ctx, card)
                self.assertEqual((M.flag(a, "--kv"), M.flag(a, "--kv-resident"), M.flag(a, "--kv-streaming")),
                                 ("nvfp4", window, None if window else "off"))
        back = M.kv_for_context(cfg, M.kv_for_context(cfg, fp4, 262144, card), 65536, card)   # (and back again)
        self.assertEqual((M.flag(back, "--kv-resident"), M.flag(back, "--kv-streaming")), (None, "off"))
        self.assertEqual(M.flag(M.kv_for_context(cfg, cfg["args"], 65536, card), "--kv-resident"), "20480")   # (INT8)
        self.assertEqual(M.flag(M.kv_for_context(cfg, fp4, 262144, [{"index": 0, "vram_gb": 16.0}]), "--kv-streaming"),
                         "off")                                                  # (16 GB: 256K fits)
        # left as they are: a layer split, --kv k8v4, a card nvidia-smi does not list, another model
        same = [(M.read(qwen_cfg(self.d, name="split.json")), fp4, card),
                (cfg, M.set_flag(fp4, "--kv", "k8v4"), card), (cfg, fp4, []),
                (M.read(ik2_cfg(self.d)), ["--model", "m", "--max-context", "262144"], card)]
        for c, args, gpus in same:
            with self.subTest(args=args, gpus=gpus):
                self.assertEqual(M.kv_for_context(c, args, 1048576, gpus), args)
        # the Models page: a new size places it, a change of something else leaves the flags as they are
        cfg["args"] = fp4
        with mock.patch.object(M, "machine_gpus", return_value=card):
            big = M.apply(cfg, {"context": 262144})
            self.assertEqual(M.flag(big["args"], "--kv-resident"), "20480")
            self.assertNotIn("--kv-streaming", big["args"])
            hand = M.set_flag(big["args"], "--kv-resident", 32768)           # (a window set by hand, kept)
            self.assertEqual(M.flag(M.apply(dict(big, args=hand), {"reserve_mib": 700})["args"], "--kv-resident"),
                             "32768")

    def test_the_qwen_models_label(self):
        """The Qwen4 config's quant shows as unsloth's UD-Q4_K_S beside the model's name; the label the server reports
        is "Qwen4-35B-A3B · unsloth UD-Q4_K_S"."""
        cfg = M.read(qwen_cfg(self.d))
        self.assertEqual(M.quant_label(cfg, Path("mantissa-qwen4-35b.json")), "unsloth UD-Q4_K_S")
        self.assertEqual(M.mantissa_quants.config_label(cfg), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")


class Served(unittest.TestCase):
    """The server on the mock engine, its config beside another model's."""

    def setUp(self):
        os.environ.pop("MANTISSA_RESTART_ON_UPDATE", None)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=32768), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg, self.other = qwen_cfg(self.d), ik2_cfg(self.d)
        self.svc.config_path = str(self.cfg)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.gpus = mock.patch.object(M, "machine_gpus", return_value=[])
        self.gpus.start()

    def tearDown(self):
        self.gpus.stop()
        os.environ.pop("MANTISSA_RESTART_ON_UPDATE", None)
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


class Page(Served):
    """GET /api/models, POST /api/models/settings and /api/models/switch."""

    def test_listed(self):
        s, b = self.req("GET", "/api/models")
        self.assertEqual((s, b["running"], b["restarts"], len(b["models"])), (200, self.cfg.name, False, 2))
        self.assertTrue(next(m for m in b["models"] if m["file"] == self.cfg.name)["running"])

    def test_secrets_in_the_environment_stay_on_this_pc(self):
        """A config's HF_TOKEN / *_API_KEY reach the page masked (as the report leaves them out); a save that sends the
        mask back keeps the value, a new value replaces it."""
        cfg = json.loads(self.cfg.read_text())
        cfg["env"] = {"HF_TOKEN": "hf_secret", "MANTISSA_X": "4"}
        self.cfg.write_text(json.dumps(cfg))
        s, b = self.req("GET", "/api/models")
        self.assertNotIn("hf_secret", json.dumps(b))
        mine = next(m for m in b["models"] if m["file"] == self.cfg.name)
        self.assertEqual((mine["settings"]["env"]["HF_TOKEN"], mine["command"]["env"]["HF_TOKEN"]), (M.MASK, M.MASK))
        s, b = self.req("POST", "/api/models/settings", {"file": self.cfg.name, "dry_run": True,
                                                         "settings": {"env": mine["settings"]["env"]}})
        self.assertNotIn("hf_secret", json.dumps(b))
        s, _ = self.req("POST", "/api/models/settings", {"file": self.cfg.name,
                                                         "settings": {"context": 32768, "env": mine["settings"]["env"]}})
        self.assertEqual(json.loads(self.cfg.read_text())["env"]["HF_TOKEN"], "hf_secret")
        self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"env": {"HF_TOKEN": "hf_new"}}})
        self.assertEqual(json.loads(self.cfg.read_text())["env"], {"HF_TOKEN": "hf_new"})

    def test_dry_run_saves_nothing(self):
        before = self.cfg.read_text()
        s, b = self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"context": 32768},
                                                         "dry_run": True})
        self.assertEqual((s, M.flag(b["command"]["args"], "--max-context")), (200, "32768"))
        self.assertEqual(self.cfg.read_text(), before)

    def test_another_models_settings_leave_which_one_starts_next(self):
        old = time.time() - 1000
        os.utime(self.other, (old, old))
        s, b = self.req("POST", "/api/models/settings", {"file": self.other.name, "settings": {"parallel": 2}})
        self.assertEqual((s, b["changed"], b["running"], b["restarts"]), (202, True, False, False))
        self.assertEqual(M.flag(json.loads(self.other.read_text())["args"], "--parallel"), "2")
        self.assertAlmostEqual(self.other.stat().st_mtime, old, delta=1)   # (still the one used longest ago)

    def test_saved_without_a_restart_here(self):
        s, b = self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"context": 32768}})
        self.assertEqual((s, b["changed"], b["running"], b["restarts"]), (202, True, True, False))
        cfg = json.loads(self.cfg.read_text())
        self.assertEqual(M.flag(cfg["args"], "--max-context"), "32768")
        self.assertEqual(cfg["installer"]["as_set_up"]["context"], 65536)       # (the page's Reset)
        self.assertEqual(M.flag(json.loads((self.d / (self.cfg.name + ".prev")).read_text())["args"], "--max-context"),
                         "65536")
        s, b = self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"context": "x"}})
        self.assertEqual(s, 400)

    def test_running_one_starts_again_with_its_new_settings(self):
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        with mock.patch.object(SV.os, "_exit") as ex, mock.patch.object(self.svc, "close_for_restart"):
            s, b = self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"context": 32768}})
            self.assertEqual((s, b["restarts"]), (202, True))
            for _ in range(50):
                if ex.called:
                    break
                time.sleep(0.05)
        ex.assert_called_once_with(SV.RESTART_EXIT)
        note = json.loads((self.d / M.SWITCH_FILE).read_text())
        self.assertEqual((note["why"], Path(note["config"]).name, note["port"]),
                         ("settings", self.cfg.name, self.httpd.server_address[1]))

    def test_switch(self):
        old = time.time() - 1000
        os.utime(self.other, (old, old))
        s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
        self.assertEqual((s, b["to"], b["restarts"]), (202, self.other.name, False))
        self.assertGreater(self.other.stat().st_mtime, old + 900)            # (the next start picks it)
        self.assertFalse((self.d / M.SWITCH_FILE).exists())                   # (no restart: no note for mantissa.py)
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        with mock.patch.object(SV.os, "_exit") as ex, mock.patch.object(self.svc, "close_for_restart"):
            s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
            for _ in range(50):
                if ex.called:
                    break
                time.sleep(0.05)
        self.assertEqual((s, b["restarts"]), (202, True))
        ex.assert_called_once_with(SV.RESTART_EXIT)
        self.assertEqual(json.loads((self.d / M.SWITCH_FILE).read_text())["why"], "switch")
        s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
        self.assertEqual(s, 400)                                              # (already starting again)

    def test_tune_runs_live_in_process_and_cancels(self):
        """Tune for this PC runs in-process, shown on the Models page: only the running model, reports live status with
        pre-populated steps from second 0, returns 503 on /v1/* while tuning, refuses a second tune, and cancels cleanly."""
        import threading
        import setup as SU
        s, b = self.req("POST", "/api/models/tune", {"file": self.other.name})
        self.assertEqual(s, 400)                                              # (not the model running)

        entered = threading.Event()
        def fake_cancel_cal(p, on_progress=None, cancel=None, budget_s="default", drafters=False):
            self.assertIsNone(budget_s)
            self.assertTrue(drafters)                                         # (the page's tuning compares drafters)
            if on_progress:
                on_progress({"phase": "running", "step_index": 2, "step_count": 7, "frac": 0.2, "eta_s": 120})
            entered.set()
            assert cancel is not None
            cancel.wait(5.0)
            return False

        with mock.patch.object(SU, "calibrate_config", side_effect=fake_cancel_cal):
            s, b = self.req("POST", "/api/models/tune", {"file": self.cfg.name})
            self.assertEqual((s, b["live"], b["restarts"]), (202, True, False))
            self.assertEqual(len(b["tuning"]["steps"]), 6)                    # (all Qwen steps shown from second 0)
            self.assertTrue(entered.wait(5.0))
            s2, st = self.req("GET", "/api/models/tune/status")
            self.assertEqual((s2, st["phase"], st["step_index"]), (200, "running", 2))
            s3, _ = self.req("POST", "/api/models/tune", {"file": self.cfg.name})
            self.assertEqual(s3, 400)                                         # (already tuning)
            s4, e4 = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(s4, 503)
            self.assertIn("tuning", e4["error"]["message"].lower())
            self.assertEqual(e4["error"]["code"], "tuning")                   # (the web app's question waits for its end)
            now = self.req("GET", "/metrics")[1]["live"]["tuning"]            # (every page's status says it)
            self.assertFalse(now["auto"])
            self.assertTrue(110 <= now["left_s"] <= 120, now)
            self.assertNotIn("_at", self.req("GET", "/api/models/tune/status")[1])
            for change in (lambda: self.svc.set_context(65536), lambda: self.svc.set_port(9099)):   # (no restart in it)
                with self.assertRaisesRegex(ValueError, "tuning"):
                    change()
            s5, c5 = self.req("POST", "/api/models/tune/cancel", {})
            self.assertEqual((s5, c5["cancelling"]), (200, True))
            for _ in range(50):
                _, st = self.req("GET", "/api/models/tune/status")
                if st["phase"] == "cancelled":
                    break
                time.sleep(0.05)
            self.assertEqual(st["phase"], "cancelled")

        # A completed run transitions cleanly to phase="done"
        with mock.patch.object(SU, "calibrate_config", return_value=True):
            s, b = self.req("POST", "/api/models/tune", {"file": self.cfg.name})
            self.assertEqual((s, b["live"]), (202, True))
            for _ in range(50):
                _, st = self.req("GET", "/api/models/tune/status")
                if st["phase"] == "done":
                    break
                time.sleep(0.05)
            self.assertEqual((st["phase"], st["frac"]), ("done", 1.0))
            self.assertIsNone(self.req("GET", "/metrics")[1]["live"]["tuning"])

    def test_how_long_a_tuning_takes_here(self):
        self.assertIsNone(self.svc.tune_estimate())                           # (no answer yet)
        for v in (9.0, 40.0, 41.0, 39.0):
            self.svc.history.append({"decode_tok_s": v, "output_tokens": 200})
        self.svc.history.append({"decode_tok_s": 500.0, "output_tokens": 3})  # (too short to say)
        with mock.patch.object(self.svc, "expected_load_s", return_value=20.0):
            s, b = self.req("GET", "/api/models")
        self.assertTrue(5 * 60 < b["tune_s"] < 9 * 60, b["tune_s"])

    def test_the_last_tuning_is_listed(self):
        import threading
        import setup as SU
        with mock.patch.object(SU, "saved_calibration", return_value={"settings": {"--pool-workers": "5"},
                                                                      "tok_s": 62.0, "date": "2026-12-09"}):
            s, b = self.req("GET", "/api/models")
        self.assertEqual((s, b["tuned"]["date"]), (200, "2026-12-09"))

    def test_the_tuning_in_the_config_is_listed(self):
        """The config's own record of its last tuning (setup.calibrate_config) comes first, with whether the config runs
        the defaults for what a tuning sets."""
        cfg = json.loads(self.cfg.read_text())
        cfg["args"] += ["--pcie-frac", "0.35"]
        cfg.setdefault("installer", {})["tuned"] = {"date": "2026-12-15", "time": 1, "settings": {"--pcie-frac": "0.35"},
                                                    "tok_s": 82.1, "default_tok_s": 76.0, "gain": 1.08}
        self.cfg.write_text(json.dumps(cfg))
        s, b = self.req("GET", "/api/models")
        self.assertEqual((s, b["tuned"]["tok_s"], b["tuned"]["at_defaults"]), (200, 82.1, False))
        self.assertIn({"flag": "--pcie-frac", "label": "PCIe share", "value": "0.35"}, b["tuned"]["current"])
        # what it kept was measured on another version, or on one that did not say; not a tuning of this one, nor one whose
        # values are gone, nor one that kept nothing (the value is one set by hand)
        kept = cfg["installer"]["tuned"]
        for version, args, more, want in (
                (None, cfg["args"], {}, True), ("2.0.0", cfg["args"], {}, True), (SV.MANTISSA_VERSION, cfg["args"], {}, False),
                ("2.0.0", cfg["args"][:-2], {}, False), ("2.0.0", cfg["args"], {"settings": {}}, False)):
            cfg["args"], cfg["installer"]["tuned"] = args, {**kept, "version": version, **more}
            self.cfg.write_text(json.dumps(cfg))
            self.assertIs(self.req("GET", "/api/models")[1]["tuned"]["older"], want, (version, more))

    def test_reset_tuning(self):
        """Reset to defaults: what a tuning sets back to the product defaults, its record dropped and forgotten for this
        PC; the running model starts again with them where Mantissa can restart by itself."""
        import threading
        import setup as SU
        cfg = json.loads(self.cfg.read_text())
        cfg["args"] += ["--pcie-frac", "0.35", "--pool-workers", "5"]
        cfg.setdefault("installer", {})["tuned"] = {"date": "2026-12-15", "time": 1, "settings": {"--pcie-frac": "0.35"}}
        self.cfg.write_text(json.dumps(cfg))
        with mock.patch.object(SU, "forget_calibration", return_value=True) as forget:
            s, b = self.req("POST", "/api/models/tune-reset", {"file": self.cfg.name})
        self.assertEqual((s, b["changed"], b["restarts"]), (200, True, False))   # (this server can't restart by itself)
        forget.assert_called_once()
        after = json.loads(self.cfg.read_text())
        self.assertNotIn("--pcie-frac", after["args"])
        self.assertNotIn("--pool-workers", after["args"])
        self.assertIsNone(M.flag(after["args"], "--spec-min-p"))
        self.assertNotIn("tuned", after["installer"])
        self.assertTrue((self.d / (self.cfg.name + ".prev")).is_file())         # (the one before kept beside it)
        with mock.patch.object(SU, "forget_calibration", return_value=False):
            s, b = self.req("POST", "/api/models/tune-reset", {"file": self.cfg.name})
        self.assertEqual((s, b["changed"]), (200, False))                        # (already the defaults)
        # the running model, on a server that restarts by itself: Mantissa starts again with them
        self.cfg.write_text(json.dumps(cfg))
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        with mock.patch.object(SU, "forget_calibration", return_value=True), \
                mock.patch.object(SV.os, "_exit") as ex, mock.patch.object(self.svc, "close_for_restart"):
            s, b = self.req("POST", "/api/models/tune-reset", {"file": self.cfg.name})
            for _ in range(50):
                if ex.called:
                    break
                time.sleep(0.05)
        self.assertEqual((s, b["restarts"]), (202, True))
        ex.assert_called_once_with(SV.RESTART_EXIT)
        self.assertEqual(json.loads((self.d / M.SWITCH_FILE).read_text())["why"], "settings")

    def test_undo_tuning(self):
        """Undo this tuning: what the last tuning changed goes back as it was before it (an earlier tuning's PCIe share
        it did not confirm), remembered so for this PC; not once the settings changed since."""
        import threading
        import setup as SU
        cfg = json.loads(self.cfg.read_text())
        cfg.setdefault("installer", {})["tuned"] = {
            "date": "2026-12-15", "time": 1, "settings": {},
            "changed": [{"flag": "--pcie-frac", "label": "PCIe share", "from": "0.35", "to": None}]}
        self.cfg.write_text(json.dumps(cfg))
        s, b = self.req("GET", "/api/models")
        self.assertTrue(b["tuned"]["can_undo"])
        with mock.patch.object(SU, "remember_calibration") as remember:
            s, b = self.req("POST", "/api/models/tune-undo", {"file": self.cfg.name})
        self.assertEqual((s, b["changed"], b["restarts"]), (200, True, False))
        self.assertEqual(remember.call_args[0][1], {"--pcie-frac": "0.35"})
        after = json.loads(self.cfg.read_text())
        self.assertEqual(M.flag(after["args"], "--pcie-frac"), "0.35")
        self.assertNotIn("tuned", after["installer"])
        s, b = self.req("POST", "/api/models/tune-undo", {"file": self.cfg.name})
        self.assertEqual(s, 400)                                              # (nothing left to undo)
        # a PCIe share set by hand since the tuning: not undone over it
        cfg["args"] += ["--pcie-frac", "0.75"]
        self.cfg.write_text(json.dumps(cfg))
        s, b = self.req("GET", "/api/models")
        self.assertFalse(b["tuned"]["can_undo"])
        s, b = self.req("POST", "/api/models/tune-undo", {"file": self.cfg.name})
        self.assertEqual(s, 400)

    def test_undo_a_drafter_switch(self):
        """A tuning that switched Drafting from DFlash 2 to MTP: listed as not the defaults, undone back to DFlash 2."""
        import setup as SU
        df = self.d / "Qwen4-35B-A3B-Dflash2"
        df.mkdir(exist_ok=True)
        cfg = json.loads(self.cfg.read_text())
        cfg["gpu"] = [0]
        cfg["dflash2_off"] = ["--dflash2", str(df)]
        cfg.setdefault("installer", {})["tuned"] = {
            "date": "2026-12-16", "time": 1, "settings": {},
            "changed": [{"flag": "drafting", "label": "Drafting", "from": "dflash2", "to": "mtp"}]}
        self.cfg.write_text(json.dumps(cfg))
        s, b = self.req("GET", "/api/models")
        self.assertEqual((b["tuned"]["can_undo"], b["tuned"]["at_defaults"]), (True, False))
        with mock.patch.object(SU, "remember_calibration"):
            s, b = self.req("POST", "/api/models/tune-undo", {"file": self.cfg.name})
        self.assertEqual((s, b["changed"]), (200, True))
        after = json.loads(self.cfg.read_text())
        self.assertEqual(M.flag(after["args"], "--dflash2"), str(df))
        self.assertEqual(M.settings_of(after)["draft"], "dflash2")
        self.assertNotIn("tuned", after["installer"])

    def test_switch_writes_the_models_own_defaults(self):
        """A switch to a config without its model's sampling and level (an older setup's), or with another model's,
        writes the model's own into it (the setup's MODEL_DEFAULTS), the config before kept beside it."""
        cfg = json.loads(self.other.read_text())                             # (Inkling's)
        cfg.pop("reasoning_effort", None)
        cfg["sampling"] = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}      # (not Inkling's)
        self.other.write_text(json.dumps(cfg))
        s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
        self.assertEqual(s, 202, b)
        got = json.loads(self.other.read_text())
        self.assertEqual((got["sampling"], got["reasoning_effort"]), ({"temperature": 1.0, "top_p": 1.0}, "auto"))
        self.assertTrue((self.d / (self.other.name + ".prev")).exists())
        self.assertFalse(M.own_defaults(self.other))                         # (its own already: nothing written)

    def _long_answer(self):
        """An answer running on the server that nobody reads any more (the web app's strata_resume: a reload, a closed
        window) - the case where the page said nothing ran and the model would not switch or unload."""
        self.svc.engine.delay = 0.05                                          # (hello at 20 tok/s, repeated: ~minutes)
        self.svc.engine.script = self.svc.engine.scripts[0] = self.svc.engine.script[:-1] * 200
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True,
                           "strata_resume": True}).encode()
        r = urllib.request.urlopen(urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                                          headers={"Content-Type": "application/json"}), timeout=30)
        r.readline()                                                          # (it has started)
        r.close()                                                             # ... and nobody reads it now
        for _ in range(100):
            if self.svc.answering():
                break
            time.sleep(0.02)
        self.assertEqual(self.req("GET", "/api/models")[1]["answering"], 1)

    def test_a_switch_stops_the_answer_nobody_reads(self):
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        self._long_answer()
        t0 = time.time()
        with mock.patch.object(SV.os, "_exit") as ex, mock.patch.object(self.svc, "close_for_restart"):
            s, b = self.req("POST", "/api/models/switch", {"file": self.other.name})
            self.assertEqual((s, b["restarts"]), (202, True))
            for _ in range(200):
                if ex.called:
                    break
                time.sleep(0.05)
        ex.assert_called_once_with(SV.RESTART_EXIT)
        self.assertLess(time.time() - t0, 8)                                 # (not the minutes the answer had left)
        self.assertEqual(self.svc.answering(), 0)

    def test_stop_answers(self):
        self._long_answer()
        self.assertEqual(self.svc.stop_answers(wait_s=5), 1)
        self.assertEqual((self.svc.answering(), self.svc.status["busy"]), (0, False))
        self.assertEqual(self.svc.stop_answers(), 0)                         # (nothing left to stop)

    def test_refused(self):
        for f in (self.cfg.name, "../mantissa-x.json", "mantissa-none.json", "mantissa-qwen4-35b.shared-settings.json", None):
            s, _ = self.req("POST", "/api/models/switch", {"file": f})
            self.assertEqual(s, 400, f)
        s, _ = self.req("POST", "/api/models/switch", {"file": self.other.name}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)

    def test_files_gone(self):
        # a config whose model was deleted: listed as such, and no switch to it (mantissa.py would stop there, no model
        # running)
        gone = qwen_cfg(self.d, "mantissa-gone.json")
        cfg = json.loads(gone.read_text())
        cfg["args"] = M.set_flag(cfg["args"], "--pack", str(self.d / "deleted" / "pack"))
        gone.write_text(json.dumps(cfg))
        s, b = self.req("GET", "/api/models")
        m = next(x for x in b["models"] if x["file"] == gone.name)
        self.assertEqual((m["ok"], m["missing"]), (False, f"its model files are not on this PC ({self.d / 'deleted'})"))
        self.assertTrue(next(x for x in b["models"] if x["file"] == self.other.name)["ok"])
        s, b = self.req("POST", "/api/models/switch", {"file": gone.name})
        self.assertEqual(s, 400)
        self.assertIn("its model files are not on this PC", json.dumps(b))
        s, _ = self.req("POST", "/api/models/settings", {"file": self.cfg.name, "settings": {"context": 8192}},
                        {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        self.assertEqual(M.flag(json.loads(self.cfg.read_text())["args"], "--max-context"), "65536")



def quant_cfg(d: Path, quant: str, folder: Path | None = None, pack_name="pack", shards=3, draft=False,
              models: Path | None = None) -> Path:
    """A config as the setup writes it for `quant`: its GGUF shards and pack in <folder> (<models>/<quant>), the
    image encoder in vision/, a drafter outside the folder (--draft) in <models>/Drafter when it drafts with one."""
    models = models or d
    folder = folder or models / "Qwen4-35B-A3B" / quant
    pack = folder / pack_name
    pack.mkdir(parents=True, exist_ok=True)
    names = [f"Qwen4-35B-A3B-{quant}-{i:05d}-of-{shards:05d}.gguf" for i in range(1, shards + 1)]
    for n in names:
        (folder / n).write_bytes(b"g" * 1000)
    (pack / "index.txt").write_bytes(b"i" * 100)
    (pack / "sources.json").write_text(json.dumps({"files": [{"name": n, "size": 1000} for n in names]}))
    (folder / "vision").mkdir(exist_ok=True)
    (folder / "vision" / "mmproj.gguf").write_bytes(b"v" * 200)
    args = ["--pack", str(pack), "--max-context", "65536"]
    if draft:
        drafter = models / "Drafter" / "drafter-Q4_K_M.gguf"
        drafter.parent.mkdir(parents=True, exist_ok=True)
        drafter.write_bytes(b"f" * 700)
        args += ["--draft", str(drafter)]
    cfg = {"exe": "/b/mantissa", "args": args, "model_name": "qwen4-35b-a3b", "gpu": [0],
           "vision": {"mmproj": str(folder / "vision" / "mmproj.gguf")},
           "installer": {"family": "qwen", "models_dir": str(models), "quant": quant}}
    p = d / f"mantissa-{quant.lower()}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


class Delete(unittest.TestCase):
    """A model off the list, and with its files: what its setup downloaded for it and the pack Mantissa built - never what
    another model runs from, nor a GGUF of your own."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_its_own_folder_and_drafter(self):
        m = quant_cfg(self.d, "Q4")
        l = quant_cfg(self.d, "Q5", draft=True)
        (self.d / f"run-{l.stem}.sh").write_text("#!/bin/sh\n")
        plan = M.delete_plan(self.d, l)
        folder = self.d / "Qwen4-35B-A3B" / "Q5"
        self.assertTrue(plan["ok"])
        self.assertEqual([(Path(i["path"]).name, i["what"]) for i in plan["items"]],
                         [("Q5", "folder"), ("drafter-Q4_K_M.gguf", "drafter")])
        self.assertEqual((plan["gguf"], plan["pack"], plan["vision"], plan["drafter"], plan["drafter_users"]),
                         (3, True, True, 700, []))
        self.assertEqual(plan["bytes"], 3 * 1000 + 100 + len((folder / "pack" / "sources.json").read_bytes()) + 200 + 700)
        out = M.delete(self.d, l, files=True)
        self.assertEqual((out["deleted"], out["freed"]), (l.name, plan["bytes"]))
        self.assertFalse(folder.exists() or l.exists() or (self.d / f"run-{l.stem}.sh").exists())
        self.assertFalse((self.d / "Drafter").exists())       # (its folder, empty now)
        self.assertTrue(m.exists() and (self.d / "Qwen4-35B-A3B" / "Q4" / "pack").is_dir())

    def test_off_the_list_only(self):
        l = quant_cfg(self.d, "Q5")
        prev, shared = l.with_name(l.name + ".prev"), l.with_name(l.stem + ".shared-settings.json")
        prev.write_text("{}")
        shared.write_text("{}")
        out = M.delete(self.d, l)
        self.assertEqual((out["freed"], out["files"]), (0, False))
        self.assertFalse(l.exists() or prev.exists() or shared.exists())
        self.assertTrue((self.d / "Qwen4-35B-A3B" / "Q5" / "pack").is_dir())

    def test_a_folder_another_model_runs_from(self):
        # two quants' files in one folder (the setup's pack-<model>/ beside pack/): only its own pack and GGUF files
        folder = self.d / "Qwen4-35B-A3B"
        quant_cfg(self.d, "Q4", folder=folder)
        l = quant_cfg(self.d, "Q5", folder=folder, pack_name="pack-q5")
        plan = M.delete_plan(self.d, l)
        self.assertEqual(sorted(i["what"] for i in plan["items"]), ["gguf", "gguf", "gguf", "pack"])
        self.assertFalse(plan["vision"])                    # (vision/: Q4's too)
        M.delete(self.d, l, files=True)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         [f"Qwen4-35B-A3B-Q4-{i:05d}-of-00003.gguf" for i in (1, 2, 3)] + ["pack", "vision"])

    def test_your_own_gguf_stays(self):
        # a GGUF folder of your own, outside the models folders: nothing in it is deleted, the pack Mantissa built in it too
        own = self.d / "elsewhere"
        (self.d / "models").mkdir()
        l = quant_cfg(self.d, "Q5", folder=own, models=self.d / "models")
        plan = M.delete_plan(self.d, l)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["items"], [])
        self.assertIn("Your own model files", plan["kept"][0])
        self.assertIn("outside Mantissa's models folders", plan["kept"][1])
        out = M.delete(self.d, l, files=True)
        self.assertEqual(out["freed"], 0)
        self.assertEqual(len(list(own.glob("*.gguf"))), 3)
        self.assertTrue((own / "pack" / "index.txt").exists())
        self.assertFalse(l.exists())                        # (off the list all the same)

    def test_a_drafter_another_model_drafts_with(self):
        # the drafter both quants draft with: it stays, the other model keeps drafting with it
        m = quant_cfg(self.d, "Q4", draft=True)
        l = quant_cfg(self.d, "Q5", draft=True)
        os.utime(m, (1_700_000_000, 1_700_000_000))
        plan = M.delete_plan(self.d, l)
        drafter = self.d / "Drafter" / "drafter-Q4_K_M.gguf"
        self.assertEqual(plan["drafter_users"], [m.name])
        self.assertEqual(plan["drafter"], None)
        self.assertEqual([(Path(s["path"]).name, s["what"], s["users"]) for s in plan["shared"]],
                         [(drafter.name, "drafter", [m.name])])
        self.assertNotIn("drafter", [i["what"] for i in plan["items"]])
        out = M.delete(self.d, l, files=True)
        self.assertEqual(out["drafter_users"], [])
        self.assertTrue(drafter.is_file())
        self.assertIn("--draft", json.loads(m.read_text())["args"])
        self.assertEqual(m.stat().st_mtime, 1_700_000_000)  # (its config untouched)
        self.assertFalse((self.d / "Qwen4-35B-A3B" / "Q5").exists())

    def test_an_mtp_drafter_beside_the_gguf(self):
        # Mistral 5 Nano (Gemma 4 too): --model a GGUF, --mtp its drafter's file, the image encoder: all in its size,
        # with Drafting off too ("mtp_off"); another quant's config in the folder keeps the drafter
        folder = self.d / "NemoChonk"
        folder.mkdir()
        for n, size in (("m-UD-IQ2_XXS.gguf", 1000), ("mtp.gguf", 300), ("mmproj.gguf", 200)):
            (folder / n).write_bytes(b"g" * size)
        cfg = {"exe": "/b/mantissa-nemochonk", "args": ["--model", str(folder / "m-UD-IQ2_XXS.gguf"),
                                                        "--mtp", str(folder / "mtp.gguf")],
               "vision": {"mmproj": str(folder / "mmproj.gguf")},
               "installer": {"family": "mistral5", "quant": "UD-IQ2_XXS", "models_dir": str(self.d)}}
        off = {**cfg, "args": cfg["args"][:2], "mtp_off": str(folder / "mtp.gguf")}
        self.assertEqual([M.folder_size(c) for c in (cfg, off)], [1500, 1500])
        self.assertIn((folder / "mtp.gguf").resolve(), M.runs_from(off))
        p, other = self.d / "mantissa-a.json", self.d / "mantissa-b.json"
        p.write_text(json.dumps(cfg))
        other.write_text(json.dumps(off))
        self.assertEqual(M.delete_plan(self.d, p)["drafter_users"], [other.name])
        # (Qwen's --mtp: a folder of its pack, counted with it)
        self.assertIsNone(M.drafter_of({"args": ["--pack", "/m/pack", "--mtp", "/m/pack/mtp"]}))

    def test_what_another_model_shares_stays_and_is_named(self):
        # Q5's pack built in Q4's folder: the folder, Q4's GGUFs and the vision encoder both use stay
        folder = self.d / "Qwen4-35B-A3B"
        m = quant_cfg(self.d, "Q4", folder=folder)
        l = quant_cfg(self.d, "Q5", folder=folder, pack_name="pack-q5")
        plan = M.delete_plan(self.d, l)
        got = {(s["what"], Path(s["path"]).name, tuple(s["users"])) for s in plan["shared"]}
        self.assertIn(("folder", "Qwen4-35B-A3B", (m.name,)), got)
        self.assertIn(("vision", "mmproj.gguf", (m.name,)), got)
        self.assertEqual(plan["bytes"], sum(i["bytes"] for i in plan["items"]))

    def test_never_outside_the_models_folders(self):
        # a pack that is a link to a folder elsewhere, a vision file linked out: the real paths are outside - kept
        outside = self.d / "outside"
        (outside / "pack").mkdir(parents=True)
        (outside / "pack" / "index.txt").write_text("i")
        (outside / "mmproj.gguf").write_bytes(b"v" * 10)
        l = quant_cfg(self.d, "Q5", models=self.d / "models")
        folder = self.d / "models" / "Qwen4-35B-A3B" / "Q5"
        cfg = json.loads(l.read_text())
        try:
            os.symlink(outside / "pack", folder / "pack-link", target_is_directory=True)
            os.symlink(outside / "mmproj.gguf", folder / "vision" / "linked.gguf")
        except (OSError, NotImplementedError):
            self.skipTest("this file system cannot link")
        cfg["args"][1] = str(folder / "pack-link")
        cfg["vision"]["mmproj"] = str(folder / "vision" / "linked.gguf")
        l.write_text(json.dumps(cfg))
        plan = M.delete_plan(self.d, l)
        self.assertTrue(all(not Path(i["path"]).resolve().is_relative_to(outside.resolve()) for i in plan["items"]))
        M.delete(self.d, l, files=True)
        self.assertTrue((outside / "pack" / "index.txt").is_file() and (outside / "mmproj.gguf").is_file())

    def test_a_models_folder_mantissa_does_not_know(self):
        # a config naming a models folder that is not one (a drive's root, gone): nothing of its files is deleted
        l = quant_cfg(self.d, "Q5")
        cfg = json.loads(l.read_text())
        cfg["installer"]["models_dir"] = Path(self.d).anchor
        l.write_text(json.dumps(cfg))
        plan = M.delete_plan(self.d, l)
        self.assertEqual((plan["ok"], plan["items"]), (False, []))
        self.assertIn("not one Mantissa downloads into", plan["why"])

    def test_hard_links_are_counted(self):
        m = quant_cfg(self.d, "Q4")
        l = quant_cfg(self.d, "Q5")
        shard = self.d / "Qwen4-35B-A3B" / "Q5" / "Qwen4-35B-A3B-Q5-00001-of-00003.gguf"
        try:
            os.link(shard, self.d / "Qwen4-35B-A3B" / "Q4" / "tables.bin")
        except (OSError, NotImplementedError):
            self.skipTest("this file system cannot hard link")
        plan = M.delete_plan(self.d, l)
        self.assertEqual(plan["linked"], 1)
        self.assertEqual(plan["items"][0]["linked"], 1)
        self.assertTrue(m.exists())

    def test_without_the_setups_record(self):
        p = qwen_cfg(self.d)                                # (no models_dir: which files are its own is not known)
        cfg = json.loads(p.read_text())
        del cfg["installer"]["models_dir"]
        p.write_text(json.dumps(cfg))
        plan = M.delete_plan(self.d, p)
        self.assertEqual((plan["ok"], plan["items"]), (False, []))
        with self.assertRaises(ValueError):
            M.delete(self.d, p, files=True)
        self.assertTrue(p.exists())


class Leftovers(unittest.TestCase):
    """The files in the models folder no model here runs from: a whole folder, or one quant's beside another's."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.models = self.d / "models"
        self.big = mock.patch.object(M, "LEFTOVER_MIN", 500)       # (the fixtures' files are small)
        self.big.start()

    def tearDown(self):
        self.big.stop()
        self.tmp.cleanup()

    def test_what_no_model_uses(self):
        quant_cfg(self.d, "Q4", models=self.models)
        l = quant_cfg(self.d, "Q5", models=self.models)
        self.assertEqual(M.leftovers(self.d)["items"], [])     # (both quants are on the list)
        old = self.models / "DSV4"                            # (a model whose config was deleted by hand)
        (old / "pack").mkdir(parents=True)
        (old / "pack" / "tensors.txt").write_text("t blk.0.x\n")
        (old / "model-00001-of-00002.safetensors").write_bytes(b"s" * 2000)
        (old / ".cache" / "huggingface").mkdir(parents=True)
        (self.models / "download.log").write_text("small\n")
        l.unlink()
        out = M.leftovers(self.d)
        self.assertEqual(out["folders"], [str(self.models.resolve())])
        got = {Path(i["path"]).name: (i["folder"], i["pack"], i["hub"]) for i in out["items"]}
        self.assertEqual(got, {"DSV4": (True, True, True), "Q5": (True, True, False)})
        self.assertEqual(out["bytes"], sum(i["bytes"] for i in out["items"]))
        gone = M.delete_leftover(self.d, out["items"][0]["path"])
        self.assertFalse(Path(gone["deleted"]).exists())
        self.assertTrue((self.models / "Qwen4-35B-A3B" / "Q4" / "pack").is_dir())

    def test_never_a_folder_a_model_reads_through_its_pack(self):
        # the image encoder and a calibration file beside Qwen's pack in its model folder: no config names them, the
        # model's folder is its setup's
        self.models.mkdir(parents=True, exist_ok=True)
        qwen_cfg(self.models, "x.json")
        p = qwen_cfg(self.d)
        cfg = json.loads(p.read_text())
        cfg["args"] = M.set_flag(cfg["args"], "--pack", str(self.models / "Qwen4-35B-A3B" / "pack"))
        cfg["installer"]["models_dir"] = str(self.models)
        cfg["installer"]["model_dir"] = str(self.models / "Qwen4-35B-A3B")
        p.write_text(json.dumps(cfg))
        (self.models / "x.json").unlink()
        for side in ("vision", "calibration"):
            (self.models / "Qwen4-35B-A3B" / side).mkdir()
            (self.models / "Qwen4-35B-A3B" / side / f"{side}.bin").write_bytes(b"d" * 2000)
        self.assertEqual(M.leftovers(self.d)["items"], [])

    def test_only_what_is_listed_is_deleted(self):
        m = quant_cfg(self.d, "Q4", models=self.models)
        with self.assertRaisesRegex(ValueError, "not a file no model uses"):
            M.delete_leftover(self.d, str(self.models / "Qwen4-35B-A3B" / "Q4"))
        with self.assertRaisesRegex(ValueError, "not a file no model uses"):
            M.delete_leftover(self.d, str(self.d))
        self.assertTrue(m.exists() and (self.models / "Qwen4-35B-A3B" / "Q4").is_dir())


class DeletePage(Served):
    """POST /api/models/delete: not the model running, the app's own page only, dry_run deletes nothing."""

    def test_delete(self):
        l = quant_cfg(self.d, "Q5", draft=True)
        s, b = self.req("POST", "/api/models/delete", {"file": l.name, "files": True, "dry_run": True})
        self.assertEqual((s, b["file"], b["ok"], b["gguf"]), (200, l.name, True, 3))
        self.assertTrue(l.exists())
        s, _ = self.req("POST", "/api/models/delete", {"file": l.name, "files": True},
                        {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, b = self.req("POST", "/api/models/delete", {"file": l.name, "files": True})
        self.assertEqual((s, b["deleted"], b["freed"] > 3000), (200, l.name, True))
        s, b = self.req("GET", "/api/models")
        self.assertNotIn(l.name, [m["file"] for m in b["models"]])
        self.assertFalse((self.d / "Qwen4-35B-A3B" / "Q5").exists())

    def test_not_while_a_model_downloads(self):
        l = quant_cfg(self.d, "Q5")
        with mock.patch.object(type(self.svc.pull_slot()), "busy", return_value=True):
            s, b = self.req("POST", "/api/models/delete", {"file": l.name, "files": True})
            self.assertEqual(s, 400)
            self.assertIn("downloading", b["error"]["message"])
            s, _ = self.req("POST", "/api/models/delete", {"file": l.name, "files": True, "dry_run": True})
            self.assertEqual(s, 200)                          # (what it would free: shown all the same)
        self.assertTrue(l.exists() and (self.d / "Qwen4-35B-A3B" / "Q5").is_dir())

    def test_not_the_one_running(self):
        for f in (self.cfg.name, "../mantissa-x.json", "mantissa-none.json", None):
            s, _ = self.req("POST", "/api/models/delete", {"file": f})
            self.assertEqual(s, 400, f)
        # the running one with a model to switch to: only where Mantissa can start again by itself
        s, b = self.req("POST", "/api/models/delete", {"file": self.cfg.name, "then": self.other.name})
        self.assertEqual(s, 400)
        self.assertIn("cannot switch", b["error"]["message"])
        self.assertTrue(self.cfg.exists())
        self.assertFalse((self.d / M.DELETE_FILE).exists())

    def test_the_running_one_after_a_switch(self):
        os.environ["MANTISSA_RESTART_ON_UPDATE"] = "1"
        with mock.patch.object(Service, "_restart_into") as restart:
            s, b = self.req("POST", "/api/models/delete", {"file": self.cfg.name, "dry_run": True})
            self.assertEqual((s, b["running"]), (200, True))
            s, b = self.req("POST", "/api/models/delete", {"file": self.cfg.name})       # (no model to switch to)
            self.assertEqual(s, 400)
            s, b = self.req("POST", "/api/models/delete", {"file": self.cfg.name, "then": self.cfg.name})
            self.assertEqual(s, 400)                                                     # (not itself)
            self.assertFalse((self.d / M.DELETE_FILE).exists())
            s, b = self.req("POST", "/api/models/delete", {"file": self.cfg.name, "then": self.other.name})
        self.assertEqual((s, b["deleting"], b["to"]), (202, self.cfg.name, self.other.name))
        self.assertEqual(restart.call_args[0][0].name, self.other.name)
        self.assertTrue(self.cfg.exists())                    # (it runs until the switch)
        # the next server, on the other model: it deletes it, once
        self.svc.config_path = str(self.other)
        self.svc.finish_delete()
        self.assertFalse(self.cfg.exists() or (self.d / M.DELETE_FILE).exists())
        self.assertEqual((self.svc.deleted["deleted"], self.svc.deleted["model"]), (self.cfg.name, "qwen4-35b-a3b"))
        s, b = self.req("GET", "/api/models")
        self.assertEqual((b["deleted"]["deleted"], [m["file"] for m in b["models"]]), (self.cfg.name, [self.other.name]))

    def test_a_switch_that_did_not_happen_deletes_nothing(self):
        note = {"config": str(self.cfg.resolve()), "files": True, "time": time.time()}
        (self.d / M.DELETE_FILE).write_text(json.dumps(note))
        self.svc.finish_delete()                              # (the same model runs again)
        self.assertTrue(self.cfg.exists())
        self.assertIn("running now", self.svc.deleted["error"])
        (self.d / M.DELETE_FILE).write_text(json.dumps(dict(note, time=time.time() - 3600)))
        self.svc.config_path = str(self.other)
        self.svc.finish_delete()                              # (a stale note: an hour old)
        self.assertTrue(self.cfg.exists())
        self.assertFalse((self.d / M.DELETE_FILE).exists())

    def test_leftovers_from_the_page_only(self):
        models = self.d / "models"
        quant_cfg(self.d, "Q3", models=models)            # (the folder stays known: a config downloaded into it)
        quant_cfg(self.d, "Q5", models=models).unlink()
        with mock.patch.object(M, "LEFTOVER_MIN", 500):
            s, b = self.req("GET", "/api/models")
            [item] = b["leftovers"]["items"]
            s, _ = self.req("POST", "/api/models/leftovers", {"path": item["path"]}, {"Origin": "http://elsewhere.example"})
            self.assertEqual(s, 403)
            s, out = self.req("POST", "/api/models/leftovers", {"path": item["path"]})
        self.assertEqual((s, out["freed"]), (200, item["bytes"]))
        self.assertFalse(Path(item["path"]).exists())
        s, _ = self.req("POST", "/api/models/leftovers", {"path": item["path"]})
        self.assertEqual(s, 400)


def stamp(folder: Path, names) -> None:
    """A pack built for these files, as the setup leaves it (its sources.json: their sizes and times)."""
    pack = folder / "pack"
    for f in M.QWEN_PACK_NEEDS + ("expert-profile.bin",):
        (pack / f).parent.mkdir(parents=True, exist_ok=True)
        (pack / f).write_text("x\n")
    st = {n: (folder / n).stat() for n in names}
    (pack / "sources.json").write_text(json.dumps({"files": [{"name": n, "size": st[n].st_size,
                                                              "mtime_ns": st[n].st_mtime_ns} for n in names]}))


class TuneOffer(Served):
    """The card that offers Tune for this PC (Service.offer_tuning), and the tuning it leads to."""

    def setUp(self):
        super().setUp()
        import setup as SU
        self.p = self.d / "mantissa-glm.json"
        self.put()
        svc, eng = self.svc, self.svc.engine
        svc.config_path, svc.started_at = str(self.p), time.time() - 3600
        eng.up, eng.info = True, {"cpu_lane": 9, "mtp": 0, "tune": "cpu_lane,mtp_min_p"}
        eng.alive, eng.close = (lambda: eng.up), (lambda: setattr(eng, "up", False))
        eng.restart = lambda *a, **kw: setattr(eng, "up", True)
        svc.history.extend({"decode_tok_s": 40.0, "output_tokens": 200} for _ in range(SV.TUNE_OFFER_ANSWERS))
        self.began, self.go = threading.Event(), threading.Event()
        for m in (mock.patch.dict(os.environ, {"MANTISSA_RESTART_ON_UPDATE": "1"}), mock.patch.object(SU, "calibrate_config", self.tune),
                  mock.patch.object(SU, "saved_calibration", return_value=None), mock.patch.object(SV, "wait_gpu_release"),
                  mock.patch.object(svc, "expected_load_s", return_value=20.0),
                  mock.patch.object(svc, "_pc_busy", side_effect=lambda gpu: self.busy(gpu))):
            m.start()
            self.addCleanup(m.stop)
        self.busy = lambda gpu: False
        self.addCleanup(self.go.set)

    def put(self, *args, **installer):
        self.p.write_text(json.dumps({"exe": "x", "args": ["--model", "g.gguf", *args], "model_name": "glm-4.7-flash-q4_k_m",
                                      "installer": {"family": "moe", "quant": "Q4_K_M", **installer}}))

    def tune(self, path, on_progress=None, cancel=None, budget_s=None, drafters=False):
        self.began.set()
        while not cancel.is_set() and not self.go.wait(0.02):
            pass
        if cancel.is_set():
            return False
        self.put("--cpu-threads", "0", tuned={"time": 5, "settings": {"--cpu-threads": "0"}})
        return True

    def offered(self):
        self.svc.offer_tuning()
        return self.svc.tune_offer is not None

    def card(self):
        return self.req("GET", "/metrics")[1]["tune"]

    def ended(self):
        for _ in range(200):
            if not self.svc.tuning() and self.svc.engine.up:
                return
            time.sleep(0.02)
        self.fail("the tuning did not end")

    def test_offered_after_a_few_answers_when_idle(self):
        self.assertIsNone(self.card())
        self.assertTrue(self.offered())
        c = self.card()
        self.assertEqual(c["file"], self.p.name)
        self.assertTrue(3 * 60 < c["seconds"] < 12 * 60, c)
        self.svc.last_request_at = time.time()                        # (a chat goes on: the card stays)
        self.assertTrue(self.offered())
        self.busy = lambda gpu: not gpu                               # (off its charger: gone, and not back while in use)
        self.assertFalse(self.offered())
        self.busy = lambda gpu: False
        self.assertFalse(self.offered())

    def test_not_offered(self):
        svc = self.svc
        for what, args, installer in (("tuned", (), {"tuned": {"time": 1, "settings": {}}}), ("failed", (), {"tuned": {"failed": "x"}}),
                                      ("cancelled", (), {"no_auto_tune": True}), ("by hand", ("--cpu-threads", "4"), {}),
                                      ("Inkling", (), {"family": "ik2"}), ("Mistral", (), {"family": "mistral5"})):
            self.put(*args, **installer)
            self.assertFalse(self.offered(), what)
        self.put()
        with mock.patch.dict(os.environ, {"MANTISSA_AUTO_TUNE": "0"}):
            self.assertFalse(self.offered())
        with mock.patch.dict(svc.engine.info, {"cpu_lane": 0}):       # (every expert in VRAM)
            self.assertFalse(self.offered())
        svc.usage = mock.Mock(**{"answers.return_value": SV.TUNE_OFFER_ANSWERS - 1})
        self.assertFalse(self.offered())
        svc.usage = None
        svc.last_request_at = time.time()
        self.assertFalse(self.offered())
        svc.last_request_at = None
        self.assertTrue(self.offered())

    def test_qwen_is_offered_where_its_engine_leaves_the_link_alone(self):
        """It shares the missing experts with the PCIe link by itself on an RTX 50, and with the MTP on an RTX 30: on the
        others the tuning finds the share."""
        self.put(family="qwen")
        info = {"engine_kind": "qwen", "vram_slots": 900, "experts": 6144}
        card = lambda arch: mock.patch.object(SV.model_pull, "_nvidia_gpus", return_value=[{"index": 0, "arch": arch, "vram_gb": 8.0}])   # noqa: E731
        with mock.patch.dict(self.svc.engine.info, info, clear=True):
            for arch, want in ((75, True), (86, False), (89, True), (120, False)):
                with card(arch):
                    self.assertEqual(self.offered(), want, arch)
                self.svc.tune_offer = None
            with card(89), mock.patch.dict(self.svc.engine.info, {"vram_slots": 6144}):      # (every expert in VRAM)
                self.assertFalse(self.offered())
            self.put("--dflash2", "d", family="qwen")
            with card(86):
                self.assertTrue(self.offered())

    def test_later_is_a_week_and_twice_is_never(self):
        self.assertTrue(self.offered())
        self.assertEqual(self.req("POST", "/api/models/tune-later", {}), (200, {"times": 1}))
        self.assertIsNone(self.card())
        self.assertFalse(self.offered())
        now = time.time()
        with mock.patch.object(SV.time, "time", lambda: now + SV.TUNE_OFFER_AGAIN_S + 60):
            self.assertTrue(self.offered())
            self.req("POST", "/api/models/tune-later", {})
        with mock.patch.object(SV.time, "time", lambda: now + 99 * SV.TUNE_OFFER_AGAIN_S):
            self.assertFalse(self.offered())

    def start(self):
        self.assertTrue(self.offered())
        self.assertEqual(self.req("POST", "/api/models/tune", {"file": self.p.name})[0], 202)
        self.assertTrue(self.began.wait(5))
        self.assertIsNone(self.card())
        self.assertFalse(self.offered())

    def test_tuned_it_is_not_offered_again(self):
        self.start()
        self.assertEqual(self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})[0], 503)
        self.go.set()
        self.ended()
        self.assertEqual(self.req("GET", "/api/models")[1]["tuned"]["settings"], {"--cpu-threads": "0"})
        self.assertFalse(self.offered())

    def test_cancelled_it_is_not_offered_again(self):
        self.start()
        self.assertEqual(self.req("POST", "/api/models/tune/cancel", {})[0], 200)
        self.ended()
        self.assertTrue(json.loads(self.p.read_text())["installer"]["no_auto_tune"])
        self.assertFalse(self.offered())


class Quants(Served):
    """Qwen4's other quants downloaded here: listed as models, switched to by pointing the Qwen config at them; DFlash 2's
    drafter counted as used, and shown as the draft."""

    def setUp(self):
        super().setUp()
        self.models = self.d / "models"
        cfg = json.loads(self.cfg.read_text())
        cfg["installer"]["models_dir"] = str(self.models)
        self.df = self.models / "Qwen4-35B-A3B-Dflash2"
        self.df.mkdir(parents=True)
        (self.df / "model.safetensors").write_bytes(b"d" * 2000)
        cfg["args"] += ["--dflash2", str(self.df), "--dflash2-t", "4"]
        self.cfg.write_text(json.dumps(cfg))
        self.small = mock.patch.object(M, "LEFTOVER_MIN", 500)
        self.small.start()
        self.names = ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"]
        man = {"files": {self.names[0]: [3000, "a" * 64], self.names[1]: [1500, "b" * 64]}, "ngram": self.names[1]}
        (self.d / "tools" / "qwen").mkdir(parents=True)
        (self.d / "tools" / "qwen" / "download_qwen4_35b_iq4_xs.json").write_text(json.dumps(man))
        (self.d / "tools" / "qwen" / "download_qwen4_35b_q4_k_m.json").write_text(json.dumps(
            {"files": {"Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": [4000, "c" * 64]}, "ngram": "x"}))
        self.iq4 = self.models / "Qwen4-35B-A3B-UD-IQ4_XS"
        (self.iq4 / "vision").mkdir(parents=True)
        (self.iq4 / self.names[0]).write_bytes(b"q" * 3000)
        (self.iq4 / self.names[1]).write_bytes(b"n" * 1500)
        (self.iq4 / "vision" / "mmproj.gguf").write_bytes(b"v" * 10)
        stamp(self.iq4, self.names)
        self.km = self.models / "Qwen4-35B-A3B-UD-Q4_K_M"           # (its pack alone: its model files are gone)
        (self.km / "pack").mkdir(parents=True)
        (self.km / "pack" / "index.txt").write_bytes(b"i" * 2000)

    def tearDown(self):
        self.small.stop()
        super().tearDown()

    def test_listed_as_a_model_and_the_pack_alone_said_so(self):
        s, b = self.req("GET", "/api/models")
        self.assertEqual([(q["id"], q["ready"], q["can_switch"], q["quant"]) for q in b["quants"]],
                         [("qwen4-35b-iq4_xs", True, True, "unsloth UD-IQ4_XS")])
        left = {Path(i["path"]).name: i for i in b["leftovers"]["items"]}
        self.assertEqual(set(left), {"Qwen4-35B-A3B-UD-Q4_K_M"})      # (not the DFlash 2 drafter, not IQ4_XS)
        self.assertEqual((left["Qwen4-35B-A3B-UD-Q4_K_M"]["quant"], left["Qwen4-35B-A3B-UD-Q4_K_M"]["files_missing"]),
                         ("unsloth UD-Q4_K_M", True))
        mine = next(m for m in b["models"] if m["file"] == self.cfg.name)
        self.assertEqual(mine["settings"]["draft"], "dflash2")
        self.assertIn("dflash2", mine["choices"]["draft"])

    def test_a_pack_built_for_other_files_is_not_ready(self):
        (self.iq4 / self.names[0]).write_bytes(b"r" * 3000)        # (written again after the pack)
        os.utime(self.iq4 / self.names[0], ns=(1, 1))
        q = M.downloaded_quants(self.d)[0]
        self.assertEqual((q["ready"], q["can_switch"]), (False, False))
        s, b = self.req("POST", "/api/models/switch", {"quant": "qwen4-35b-iq4_xs"})
        self.assertEqual(s, 400)
        self.assertIn("pack", b["error"]["message"])

    def test_switch_takes_the_old_quants_tuning_out(self):
        import setup as SU
        cfg = json.loads(self.cfg.read_text())
        cfg["args"] = M.set_flag(M.set_flag(M.drop_flag(cfg["args"], "--pcie-frac"), "--pool-workers", "4"),
                                 "--pcie-frac", "0.35")
        cfg["installer"]["tuned"] = {"date": "x", "time": 1, "settings": {"--pcie-frac": "0.35"}, "changed": []}
        self.cfg.write_text(json.dumps(cfg))
        with mock.patch.object(SU, "saved_calibration", return_value=None):
            s, _ = self.req("POST", "/api/models/switch", {"quant": "qwen4-35b-iq4_xs"})
        self.assertEqual(s, 202)
        now = json.loads(self.cfg.read_text())
        self.assertEqual((M.flag(now["args"], "--pcie-frac"), M.flag(now["args"], "--pool-workers")), (None, "4"))
        self.assertNotIn("tuned", now["installer"])
        # one tuned here before: its own values come back, and those set by hand stay
        self.cfg.write_text(json.dumps(cfg))
        with mock.patch.object(SU, "saved_calibration",
                               return_value={"settings": {"--pcie-frac": "0.55", "--pool-workers": "6"}}):
            self.req("POST", "/api/models/switch", {"quant": "qwen4-35b-iq4_xs"})
        now = json.loads(self.cfg.read_text())
        self.assertEqual((M.flag(now["args"], "--pcie-frac"), M.flag(now["args"], "--pool-workers")), ("0.55", "4"))

    def test_switch_points_the_config_at_it_and_keeps_every_setting(self):
        before = json.loads(self.cfg.read_text())
        s, b = self.req("POST", "/api/models/switch", {"quant": "qwen4-35b-iq4_xs"})
        self.assertEqual((s, b["restarts"], b["quant"]), (202, False, "Qwen4-35B-A3B-UD-IQ4_XS"))
        cfg = json.loads(self.cfg.read_text())
        a = cfg["args"]
        self.assertEqual((M.flag(a, "--pack"), M.flag(a, "--native"), M.flag(a, "--ple-gguf"), M.flag(a, "--mtp")),
                         (str(self.iq4 / "pack"), str(self.iq4 / self.names[0]), str(self.iq4 / self.names[1]),
                          str(self.iq4 / "pack" / "mtp")))
        for f in ("--max-context", "--kv", "--vram-reserve-mib", "--dflash2", "--dflash2-t"):
            self.assertEqual(M.flag(a, f), M.flag(before["args"], f), f)
        self.assertEqual((cfg["env"], cfg["gpu"], cfg["tokenizer"]), (before["env"], before["gpu"],
                                                                     str(self.iq4 / "pack" / "tokenizer")))
        self.assertEqual(cfg["vision"]["model"], str(self.iq4 / self.names[0]))
        self.assertEqual((cfg["installer"]["qwen_quant"], cfg["installer"]["model_dir"]),
                         ("qwen4-35b-iq4_xs", str(self.iq4)))
        self.assertTrue((self.d / (self.cfg.name + ".prev")).is_file())
        s, b = self.req("GET", "/api/models")                      # (IQ4_XS is the config's now: not listed twice)
        self.assertEqual(b["quants"], [])

    def flash_next(self, model="Qwen3.8-Flash-Next"):
        """Add a model's Qwen3.8-Flash-Next IQ2_XS here: its manifest (model: what the setup wrote) in tools/qwen, as
        the setup writes it from another process, its folder by the manifest's name, its pack built."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from test_gguf_inspect import header, qwen4exp
        key, name = "qwen4-35b-hf-ista-daslab-qwen3.8-flash-next-gsq-rco-iq2_xs", \
            "Qwen4-35B-A3B-ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS"
        meta, t = qwen4exp(n_layers=48, n_embd=2560, n_ff=640, ne=512)
        meta.update({"general.basename": "Qwen3.8-Flash-Next", "qwen4exp.context_length": 131072})
        first = header(meta, t)
        names = [f"Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-0000{i}-of-00002.gguf" for i in (1, 2)]
        (self.d / "tools" / "qwen" / f"download_qwen4_35b_{key[len('qwen4-35b-'):]}.json").write_text(json.dumps(
            {"key": key, "external": True, "publisher": "ISTA-DASLab", "variant": "Qwen3.8-Flash-Next-GSQ-RCO",
             "name": name, "model": model, "quant": "IQ2_XS", "ngram": names[1],
             "files": {names[0]: [len(first), "a" * 64], names[1]: [1500, "b" * 64]}}))
        folder = self.models / name
        folder.mkdir(parents=True)
        (folder / names[0]).write_bytes(first)
        (folder / names[1]).write_bytes(b"n" * 1500)
        stamp(folder, names)
        self.addCleanup(lambda: [d.pop(key, None) for d in (mantissa_quants.QWEN4_QUANTS, mantissa_quants.QWEN4_FOLDERS,
                                                            mantissa_quants.QWEN4_MODELS)])
        return key, folder, names

    def test_another_model_of_the_qwen4_engine_is_a_model_of_its_own(self):
        """Qwen3.8-Flash-Next added from Hugging Face: listed under its own name, not as a quant of Qwen4 - the Qwen4
        config can't switch to it (Qwen4's drafters are sized for Qwen4); its own config can."""
        key, folder, names = self.flash_next()
        q = next(x for x in M.downloaded_quants(self.d) if x["id"] == key)
        self.assertEqual((q["model"], q["shown"], q["quant"], q["ready"], q["can_switch"], q["folder"]),
                         ("qwen3.8-flash-next", "Qwen3.8-Flash-Next", "ISTA-DASLab GSQ-RCO IQ2_XS", True, False,
                          str(folder)))
        s, b = self.req("POST", "/api/models/switch", {"quant": key})
        self.assertEqual(s, 400)
        self.assertIn("no config of this model", b["error"]["message"])
        self.assertEqual(M.flag(json.loads(self.cfg.read_text())["args"], "--dflash2"), str(self.df))   # (untouched)
        own = json.loads(self.cfg.read_text())                          # (its own config, as the setup writes it)
        own.update(model_name="qwen3.8-flash-next", log=str(self.d / "flash.log"),
                   args=M.set_flag(own["args"], "--native", folder / names[0]))
        own["installer"] = {**own["installer"], "qwen_quant": "x", "shown": "Qwen3.8-Flash-Next"}
        (self.d / "mantissa-qwen3.8-flash-next.json").write_text(json.dumps(own))
        q = next(x for x in M.downloaded_quants(self.d) if x["id"] == key)
        self.assertTrue(q["can_switch"])
        s, b = self.req("GET", "/api/models")
        mine = next(m for m in b["models"] if m["file"] == "mantissa-qwen3.8-flash-next.json")
        self.assertEqual((mine["shown"], max(mine["contexts"])), ("Qwen3.8-Flash-Next", 131072))   # (its header's)

    def test_one_set_up_as_a_qwen4_quant_before_is_said_to_be_set_up_again(self):
        """2.0.3 set Qwen3.8-Flash-Next up as a quant of Qwen4 (its manifest says Qwen4-35B-A3B, its pack has Qwen4's
        drafter): its header says what it is, and it is not offered as a switch until it is set up again."""
        key, folder, _ = self.flash_next(model="Qwen4-35B-A3B")
        q = next(x for x in M.downloaded_quants(self.d) if x["id"] == key)
        self.assertEqual((q["model"], q["ready"], q["can_switch"]), ("qwen3.8-flash-next", False, False))
        self.assertIn("set it up again", q["why"])

    def test_dflash2_switched_off_and_on_again(self):
        cfg = json.loads(self.cfg.read_text())
        off = M.apply(cfg, {"draft": "mtp"})
        self.assertIsNone(M.flag(off["args"], "--dflash2"))
        self.assertEqual(off["dflash2_off"], ["--dflash2", str(self.df), "--dflash2-t", "4"])
        self.assertEqual(M.settings_of(off)["draft"], "mtp")
        self.assertIn(self.df.resolve(), M.runs_from(off))       # (still counted as used: Drafting can bring it back)
        on = M.apply(off, {"draft": "dflash2"})
        self.assertEqual((M.flag(on["args"], "--dflash2"), M.flag(on["args"], "--dflash2-t")), (str(self.df), "4"))
        self.assertNotIn("dflash2_off", on)
        none = M.apply(cfg, {"draft": "none"})
        self.assertEqual((M.flag(none["args"], "--mtp-max-t"), M.settings_of(none)["draft"]), ("1", "none"))
        self.assertEqual(M.turbo_patch(cfg), {})                 # (Turbo leaves DFlash 2 as it is)

    def test_the_windows_follow_the_drafter(self):
        """2.0.1: Drafting to and from DFlash 2 sets the windows - its 8, the MTP drafter's 2, or 5 when the drafter
        was built from Qwen's updated MTP layer (its record in <pack>/mtp); the file it was built from counts as used."""
        cfg = json.loads(self.cfg.read_text())
        cfg["args"] = M.set_flag(cfg["args"], "--spec", 8)
        self.assertEqual(M.flag(M.apply(cfg, {"draft": "mtp"})["args"], "--spec"), "2")
        self.assertEqual(M.flag(M.apply(cfg, {"draft": "none"})["args"], "--spec"), "2")
        head = self.models / "Qwen4-35B-A3B-MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
        head.parent.mkdir(parents=True)
        head.write_bytes(b"m" * 3000)
        mtp = Path(M.flag(cfg["args"], "--mtp"))
        (mtp / "source.json").write_text(json.dumps({"file": head.name, "path": str(head), "layer": "2026-12-07"}))
        off = M.apply(cfg, {"draft": "mtp"})
        self.assertEqual(M.flag(off["args"], "--spec"), "8")
        self.assertEqual(M.flag(M.apply(off, {"draft": "dflash2"})["args"], "--spec"), "8")
        hand = M.set_flag(off["args"], "--spec", 4)              # (a hand-set window stays while the drafter does)
        self.assertEqual(M.flag(M.apply({**off, "args": hand}, {"context": 32768})["args"], "--spec"), "4")
        old = {**off, "args": M.set_flag(M.set_flag(off["args"], "--spec", 3), "--spec-min-p", 0.3)}
        new = M.apply(old, {"context": 32768})["args"]           # (what an earlier setup wrote: the engine sizes the windows now)
        self.assertEqual((M.flag(new, "--spec"), M.flag(new, "--spec-min-p")), ("8", None))
        self.assertIn(head.resolve(), M.runs_from(off))
        self.assertNotIn(str(head.parent), [i["path"] for i in M.leftovers(self.d)["items"]])

    def test_auto_drafting_keeps_both_drafters(self):
        """Drafting Auto (both drafters loaded, the engine's --draft-switch): offered only with DFlash 2 and the MTP on
        this PC; DFlash 2's 8 rows, the MTP's rounds at its own window; the other choices take the switch away."""
        cfg = json.loads(self.cfg.read_text())
        self.assertIn("auto", M.choices(cfg)["draft"])
        mtp = Path(M.flag(cfg["args"], "--mtp"))
        (mtp / "source.json").write_text(json.dumps({"file": "mtp.gguf", "layer": "2026-12-07"}))
        auto = M.apply(M.apply(cfg, {"draft": "mtp"}), {"draft": "auto"})
        a = auto["args"]
        self.assertEqual(M.settings_of(auto)["draft"], "auto")
        self.assertIn(M.DRAFT_SWITCH, a)
        self.assertEqual((M.flag(a, "--spec"), M.flag(a, "--mtp-max-t")), ("8", "3"))
        self.assertTrue(M.flag(a, "--dflash2") and M.flag(a, "--mtp"))
        self.assertNotIn("dflash2_off", auto)
        df = M.apply(auto, {"draft": "dflash2"})
        self.assertNotIn(M.DRAFT_SWITCH, df["args"])
        self.assertEqual((M.flag(df["args"], "--spec"), M.flag(df["args"], "--mtp-max-t")), ("8", None))
        self.assertEqual(M.settings_of(df)["draft"], "dflash2")
        back = M.apply(auto, {"draft": "mtp"})
        self.assertNotIn(M.DRAFT_SWITCH, back["args"])
        self.assertEqual((M.flag(back["args"], "--spec"), M.flag(back["args"], "--dflash2")), ("8", None))
        self.assertTrue(back["dflash2_off"])
        self.assertEqual(M.settings_of(M.apply(back, {"draft": "auto"}))["draft"], "auto")
        self.assertEqual(M.flag(M.apply(auto, {"draft": "none"})["args"], "--mtp-max-t"), "1")
        self.assertEqual(M.turbo_patch(auto), {})                 # (Turbo leaves Auto as it is)
        cfg.pop("dflash2_off", None)
        cfg["args"] = [x for x in M.drop_flag(M.drop_flag(cfg["args"], "--dflash2"), "--dflash2-vocab")]
        self.assertNotIn("auto", M.choices(cfg)["draft"])
        with self.assertRaisesRegex(ValueError, "DFlash 2"):
            M.apply(cfg, {"draft": "auto"})

    def test_a_file_on_this_pc_shows_its_quant_not_its_path(self):
        for fam, exe, f, want in (("gemma4", "mantissa-gemma4.exe", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
                                  ("moe", "mantissa-gemma4.exe", "GLM-4.7-Flash-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
                                  ("llama", "llama-server.exe", "Qwen3.5-9B-Q4_K_M.gguf", "Q4_K_M"),
                                  ("ik2", "mantissa-ik2.exe", "MyMix.gguf", "MyMix")):
            key = "C:\\Users\\someone\\models\\" + f
            cfg = {"exe": exe, "args": ["--model", key], "installer": {"family": fam, "quant": key}}
            self.assertEqual(M.quant_label(cfg, Path(f"mantissa-{fam}.json")), want)
            self.assertNotIn("someone", M.mantissa_quants.config_label(cfg))

    def test_quant_label_reads_manifest_written_after_start(self):
        """A Qwen model added by the setup subprocess writes its manifest into tools/qwen after the server started:
        listing() and quant_label() register it immediately instead of showing the raw qwen4-35b-hf-... key."""
        key = "qwen4-35b-hf-testorg-qwen3.8-flash-next-gsq-rco-iq2_xs"
        qdir = self.d / "tools" / "qwen"
        qdir.mkdir(parents=True, exist_ok=True)
        man = qdir / f"download_qwen4_35b_{key[len('qwen4-35b-'):]}.json"
        man.write_text(json.dumps({
            "key": key, "external": True, "publisher": "TestOrg",
            "variant": "Qwen3.8-Flash-Next-GSQ-RCO", "name": "TestOrg-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS",
            "model": "Qwen3.8-Flash-Next", "quant": "IQ2_XS",
            "files": {"a.gguf": [1000, "00"]}, "ngram": "a.gguf",
        }), encoding="utf-8")
        p = qwen_cfg(self.d, name="mantissa-qwen3.8-flash-next.json", model_name="qwen3.8-flash-next")
        cfg = json.loads(p.read_text())
        cfg["installer"].update(qwen_quant=key, shown="Qwen3.8-Flash-Next")
        p.write_text(json.dumps(cfg, indent=1))
        try:
            with mock.patch.object(M, "machine_gpus", return_value=[]):
                found = next(m for m in M.listing(self.d, None)["models"] if m["file"] == p.name)
            self.assertEqual(found["quant"], "TestOrg GSQ-RCO IQ2_XS")
            self.assertEqual(found["shown"], "Qwen3.8-Flash-Next")
            self.assertEqual(mantissa_quants.shown("qwen", key), "Qwen3.8-Flash-Next · TestOrg GSQ-RCO IQ2_XS")
            self.assertEqual(mantissa_quants.config_label(cfg), "Qwen3.8-Flash-Next · TestOrg GSQ-RCO IQ2_XS")
        finally:
            mantissa_quants.QWEN4_QUANTS.pop(key, None)
            mantissa_quants.QWEN4_EXTERNAL.discard(key)
            mantissa_quants.QWEN4_MAKERS.pop(key, None)
            mantissa_quants.QWEN4_FOLDERS.pop(key, None)
            mantissa_quants.QWEN4_MODELS.pop(key, None)
            mantissa_quants.OTHERS.pop(("qwen", key), None)

    def test_a_file_of_this_pc_without_its_manifest_is_named_by_its_quant(self):
        """The setup's manifest of a GGUF used where it is goes with a new version's files: its key was the quant shown."""
        cfg = M.read(qwen_cfg(self.d, name="mantissa-qwen3.8-flash-next.json", model_name="qwen3.8-flash-next"))
        cfg["installer"].update(qwen_quant="qwen4-35b-local-qwen3.8-flash-next-gsq-rco-iq2_xs", shown="Qwen3.8-Flash-Next",
                                quant="local-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS")
        self.assertEqual(M.quant_label(cfg, self.d / "mantissa-qwen3.8-flash-next.json"), "GSQ-RCO-IQ2_XS")
        cfg["installer"].update(quant="local-MyMix-IQ2_XS")
        self.assertEqual(M.quant_label(cfg, self.d / "mantissa-qwen3.8-flash-next.json"), "MyMix-IQ2_XS")

    def test_a_downloaded_quant_says_what_it_can_be_loaded_with(self):
        """Each quant downloaded here with the drafters, images and weights the picker offers, as its model's config runs
        it; one picked with others is loaded with them, in one switch."""
        q = self.req("GET", "/api/models")[1]["quants"][0]
        self.assertEqual((q["choices"]["draft"], q["settings"]["draft"]), (["auto", "dflash2", "mtp", "none"], "dflash2"))
        self.assertEqual(q["parts"]["dflash2"], 2000)
        self.assertGreaterEqual(q["parts"]["model"], 4500)
        s, b = self.req("POST", "/api/models/switch", {"quant": "qwen4-35b-iq4_xs", "settings": {"context": 4096}})
        self.assertEqual(s, 400)
        self.assertNotIn("UD-IQ4_XS", self.cfg.read_text())       # (refused: nothing written)
        s, b = self.req("POST", "/api/models/switch", {"quant": "qwen4-35b-iq4_xs", "settings": {"draft": "none"}})
        self.assertEqual((s, b["quant"]), (202, "Qwen4-35B-A3B-UD-IQ4_XS"))
        cfg = json.loads(self.cfg.read_text())
        self.assertEqual(M.settings_of(cfg)["draft"], "none")
        self.assertIn(str(self.iq4), M.flag(cfg["args"], "--pack"))
        with mock.patch.object(M, "qwen_manifest", return_value={}):   # (its manifest not readable: no choices, no error)
            q = {"id": "qwen4-35b-iq4_xs", "model": "qwen4-35b-a3b", "bytes": 5, "can_switch": True}
            self.assertEqual(M.quant_options(self.d, q)["parts"], {"model": 5})


class OnLlamaCpp(Served):
    """The picker's Engine: a model with an engine of its own switched to llama.cpp and back, each engine's settings kept."""

    def setUp(self):
        super().setUp()
        from tools import test_engine_choice as TE
        TE.llama_here(self, self.d, options={"--mlock"})
        self.make = lambda name, **kw: TE.qwen(self.d / "models", name, **kw)
        self.TQ = TE.TQ2_T
        self.mine = self.config("mantissa-qwen4-mine.json", "Qwen4-Q4_K_S")

    def config(self, file, name, **kw):
        p = self.d / file
        p.write_text(json.dumps(self.make(name, **kw)))
        M.own_defaults(p)                                       # (its sampling, which a switch would write)
        return p

    def listed(self, p):
        return next(m for m in self.req("GET", "/api/models")[1]["models"] if m["file"] == p.name)

    def test_there_and_back(self):
        was, plan = json.loads(self.mine.read_text()), M.delete_plan(self.d, self.mine)
        m = self.listed(self.mine)
        self.assertEqual((m["engine"], m["engines"]["llama"]["why"], m["settings"]["draft"]), ("mantissa", None, "mtp"))
        s, b = self.req("POST", "/api/models/switch", {"file": self.mine.name, "settings": {"engine": "llama", "draft": "mtp",
                                                                                            "images": False}})
        self.assertEqual((s, b["to"]), (202, self.mine.name), b)
        cfg = json.loads(self.mine.read_text())
        self.assertEqual({k: v for k, v in cfg.items() if k != "llama"}, was)
        self.assertEqual((cfg["llama"]["on"], cfg["llama"]["images"]), (True, False))
        m = self.listed(self.mine)
        self.assertEqual((m["family"], m["engine"], m["choices"]["experts"], m["choices"]["draft"]), ("qwen", "llama", True, ["mtp", "none"]))
        self.assertEqual((m["settings"]["draft"], m["settings"]["images"], m["settings"]["context"]), ("mtp", False, 65536))
        self.assertIn("draft-mtp", m["command"]["args"])
        s, b = self.req("POST", "/api/models/settings", {"file": self.mine.name, "settings": {"kv": "q8_0", "more": "--mlock"}})
        self.assertEqual(s, 202, b)
        self.assertEqual(M.settings_of(json.loads(self.mine.read_text()))["more"], "--mlock")
        for bad in ({"more": "--mlok"}, {"more": "--port 1"}, {"cache_gb": 3}):
            self.assertEqual(self.req("POST", "/api/models/settings", {"file": self.mine.name, "settings": bad})[0], 400, bad)
        self.assertEqual(M.delete_plan(self.d, self.mine), plan)
        s, _ = self.req("POST", "/api/models/switch", {"file": self.mine.name, "settings": {"engine": "mantissa"}})
        cfg = json.loads(self.mine.read_text())
        self.assertEqual((s, {k: v for k, v in cfg.items() if k != "llama"}), (202, was))
        m = self.listed(self.mine)
        self.assertEqual((m["engine"], m["settings"]["kv"], m["engines"]["llama"]["now"]), ("mantissa", "int8", {"draft": "mtp", "images": False}))

    def test_what_it_cannot_run_is_refused(self):
        gyro = self.config("mantissa-qwen4-gyro.json", "Qwen4-Gyro-S", types=self.TQ)
        was = gyro.read_text()
        self.assertIn("Gyro", self.listed(gyro)["engines"]["llama"]["why"])
        for engine in ("llama", "vllm"):
            s, _ = self.req("POST", "/api/models/switch", {"file": gyro.name, "settings": {"engine": engine}})
            self.assertEqual((s, gyro.read_text()), (400, was))


class Picked(Served):
    """The model picker (serve/web/picker.js): what each part of a model weighs, a quant listed once however many configs
    run it, and a quant loaded with the drafter and images picked for it."""

    def setUp(self):
        super().setUp()
        self.md = self.d / "models" / "NemoChonk"
        (self.md / "vision").mkdir(parents=True)
        self.mtp, self.mm = self.md / "mtp.gguf", self.md / "vision" / "mmproj-F16.gguf"
        self.vocab = self.md / "vision" / "vocab.gguf"
        for f, n in ((self.mtp, 35), (self.mm, 33), (self.vocab, 2)):
            f.write_bytes(b"x" * n)
        self.exe = self.d / "mantissa-nemochonk"
        self.exe.write_bytes(b"x")
        self.whole = self.mistral("mantissa-mistral-5-nano.json", "UD-IQ2_XXS", 268)
        self.bare = self.mistral("mantissa-mistral-5-nano-gyro-s.json", "Gyro-S", 232, mtp=False, vision=False)

    def mistral(self, name, quant, size, mtp=True, vision=True, where=None):
        gguf = (where or self.md) / f"NemoChonk-{quant}.gguf"
        gguf.parent.mkdir(exist_ok=True)
        gguf.write_bytes(b"g" * size)
        p = self.d / name
        p.write_text(json.dumps({
            "exe": str(self.exe), "args": ["--model", str(gguf), "--max-context", "65536"] + (["--mtp", str(self.mtp)] if mtp else []),
            "tokenizer": "t", "model_name": "mistral-5-nano", "gpu": [0], "sampling": {}, "reasoning_effort": "high",
            **({"vision": {"exe": "v", "mmproj": str(self.mm), "model": str(self.vocab)}} if vision else {}),
            "installer": {"family": "mistral5", "quant": quant, "models_dir": str(self.d / "models"), "model_dir": str(self.md)}}))
        return p

    def listed(self):
        return {m["file"]: m for m in self.req("GET", "/api/models")[1]["models"]}

    def test_each_part_weighed_on_its_own(self):
        """The page added the MTP drafter and the image encoder to a quant's weight without a word: Gyro-S set up with both
        looked heavier than UD-IQ2_XXS set up without."""
        got = self.listed()
        self.assertEqual(got[self.whole.name]["parts"], {"model": 268, "mtp": 35, "dflash2": None, "images": 33})
        self.assertEqual(got[self.bare.name]["parts"], {"model": 232, "mtp": 35, "dflash2": None, "images": 33})
        qwen = got[self.cfg.name]
        self.assertIsNone(qwen["parts"]["mtp"])                    # (in the model's own files: part of its weight)

    def test_the_same_files_are_one_quant(self):
        """A GGUF run by two configs, its copies in two places: the page lists the quant once."""
        twin = self.mistral("mantissa-mistral5-by-hand.json", "UD-IQ2_XXS", 268, mtp=False, vision=False, where=self.d / "mine")
        got = self.listed()
        self.assertEqual(got[twin.name]["weights"], got[self.whole.name]["weights"])
        self.assertNotEqual(got[self.bare.name]["weights"], got[self.whole.name]["weights"])
        self.assertNotEqual(got[self.cfg.name]["weights"], got[self.other.name]["weights"])

    def test_the_drafter_and_images_of_another_quant_can_be_picked(self):
        """Set up without them, a quant takes the files the model's other quant has: offered as off, saved once on."""
        m = self.listed()[self.bare.name]
        self.assertEqual((m["choices"]["draft"], m["choices"]["images"]), (["mtp", "none"], True))
        self.assertEqual((m["settings"]["draft"], m["settings"]["images"]), ("none", False))
        s, _ = self.req("POST", "/api/models/settings", {"file": self.bare.name, "settings": {"context": 32768}})
        cfg = json.loads(self.bare.read_text())
        self.assertEqual((s, "mtp_off" in cfg, "vision_off" in cfg), (202, False, False))
        s, b = self.req("POST", "/api/models/switch", {"file": self.bare.name, "settings": {"draft": "mtp", "images": True}})
        self.assertEqual((s, b["to"]), (202, self.bare.name))
        cfg = json.loads(self.bare.read_text())
        self.assertEqual((M.flag(cfg["args"], "--mtp"), cfg["vision"]["mmproj"], cfg["vision"]["model"]),
                         (str(self.mtp), str(self.mm), str(self.vocab)))
        self.mtp.unlink()                                          # (a file that is gone is not offered)
        self.whole.write_text(self.whole.read_text())
        self.assertEqual(M.with_shared_parts({"exe": str(self.exe), "args": [], "model_name": "mistral-5-nano",
                                              "installer": {"family": "mistral5"}}, self.d).get("mtp_off"), None)

    def test_inklings_images_of_another_quant(self):
        """Inkling 2 Mini set up twice, once without images: the second takes the first's encoder, never its drafter (one
        given by hand to --draft)."""
        cfg = json.loads(ik2_cfg(self.d).read_text())
        (self.d / "d.gguf").write_bytes(b"d")
        cfg["args"] += ["--draft", str(self.d / "d.gguf")]
        cfg["vision"]["mmproj"] = str(self.mm)
        (self.d / "mantissa-ik2.json").write_text(json.dumps(cfg))
        got = M.with_shared_parts(M.read(ik2_cfg(self.d, "mantissa-ik2-text.json", vision=False)), self.d)
        self.assertEqual((got["vision_off"]["mmproj"], got.get("mtp_off")), (str(self.mm), None))

    def test_the_encoder_reads_the_quants_own_gguf(self):
        """An encoder that took the vocabulary from its quant's GGUF takes it from the GGUF of the quant it is lent to."""
        cfg = json.loads(self.whole.read_text())
        cfg["vision"]["model"] = M.flag(cfg["args"], "--model")
        self.whole.write_text(json.dumps(cfg))
        lent = M.with_shared_parts(json.loads(self.bare.read_text()), self.d)
        self.assertEqual(lent["vision_off"]["model"], M.flag(lent["args"], "--model"))

    def test_loaded_with_what_was_picked(self):
        s, b = self.req("POST", "/api/models/switch", {"file": self.whole.name, "settings": {"draft": "none", "images": False}})
        self.assertEqual((s, b["to"]), (202, self.whole.name))
        now = M.settings_of(json.loads(self.whole.read_text()))
        self.assertEqual((now["draft"], now["images"], now["context"]), ("none", False, 65536))
        # the one running now: only with something else picked
        self.svc.config_path = str(self.whole)
        for settings, want in ((None, 400), ({"draft": "none"}, 400), ({"draft": "mtp"}, 202)):
            with self.subTest(settings=settings):
                body = {"file": self.whole.name, **({"settings": settings} if settings else {})}
                self.assertEqual(self.req("POST", "/api/models/switch", body)[0], want)
        # nothing else than the two, and nothing written for a drafter it doesn't have
        before = self.whole.read_text()
        for bad in ({"context": 4096}, {"images": "yes"}, {"draft": "dflash2"}, ["mtp"]):
            with self.subTest(bad=bad):
                self.assertEqual(self.req("POST", "/api/models/switch", {"file": self.whole.name, "settings": bad})[0], 400)
        self.assertEqual(self.whole.read_text(), before)


if __name__ == "__main__":
    unittest.main()

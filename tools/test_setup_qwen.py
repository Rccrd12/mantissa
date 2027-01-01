"""tools/test_setup_qwen.py - Qwen4-35B-A3B in the setup and the dashboard: its name everywhere ("Qwen4-35B-A3B ·
unsloth UD-Q4_K_S"), the setup ids, its configs recognised, the pinned download manifest, the drafting choice written
into the config, the Models page's settings, pictures, and its template's thinking (thinking off closes the block as
Qwen writes it).  No GPU, no network.

    python -m unittest tools.test_setup_qwen -v
"""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402

TEMPLATE = ("{%- set enable_thinking = true %}{%- for m in messages %}"
            "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}"
            "{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}")
Q4 = "qwen4-35b"
Q4_SHARDS = [f"Qwen4-35B-A3B-UD-Q4_K_S-0000{i}-of-00002.gguf" for i in (1, 2)]
Q4_REV = "85a51187d937d87d799be9a10fa30732ee31432c"


def qwen_cfg(d: Path, mtp: bool = True) -> dict:
    pack = d / "Qwen4-35B-A3B-UD-Q4_K_S" / "pack"
    (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
    if mtp:
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
    g1, g2 = (str(pack.parent / n) for n in Q4_SHARDS)
    return {"exe": "/b/mantissa", "args": ["--pack", str(pack), "--native", g1, "--ple-gguf", g2, "--spec", "2",
                                       "--prefill", "2048", "--max-context", "65536"],
            "model_name": "qwen4-35b-a3b", "gpu": [0], "tokenizer": str(pack / "tokenizer"),
            "installer": {"family": "qwen", "quant": "Qwen4-35B-A3B-UD-Q4_K_S", "qwen_quant": Q4}}


class Names(unittest.TestCase):
    def test_shown(self):
        self.assertEqual(Q.shown("qwen", Q4, 34.18), "Qwen4-35B-A3B · unsloth UD-Q4_K_S (34 GB)")
        self.assertEqual(Q.config_stem("qwen", Q4), "mantissa-qwen4-35b")
        self.assertEqual(mantissa.QWEN_SHOWN, Q.SHOWN["qwen"])

    def test_ids(self):
        for name in ("qwen4-35b", "Qwen4-35B-A3B", "qwen4-35b-a3b-ud-q4_k_s", "qwen4"):
            self.assertEqual(Q.resolve(name), ("qwen", Q4), name)
        a = type("A", (), {"model": "qwen4-35b-a3b", "qwen_quant": None})()
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.qwen_quant, Q4)

    def test_family(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            self.assertEqual(Q.family_of(cfg), "qwen")
            cfg.pop("installer")                       # (a hand-written config of the `mantissa` engine: Qwen's too)
            self.assertEqual(Q.family_of(cfg), "qwen")
            self.assertEqual(Q.config_label(qwen_cfg(Path(t) / "b")), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")


class Setup(unittest.TestCase):
    def test_drafting_chosen(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "mantissa-qwen4-35b.json"
            p.write_text(json.dumps(qwen_cfg(Path(t))))
            with patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                mantissa.keep_drafting(p, True)
                args = json.loads(p.read_text())["args"]
                self.assertEqual(Path(args[args.index("--mtp") + 1]).name, "mtp")
                self.assertNotIn("--mtp-max-t", args)
                mantissa.keep_drafting(p, False)
            cfg = json.loads(p.read_text())
            self.assertIn("--mtp", cfg["args"])            # (the server always loads the drafter)
            self.assertEqual(cfg["args"][cfg["args"].index("--mtp-max-t") + 1], "1")
            self.assertEqual(cfg["installer"]["mtp_calibration"]["kept"], "none")

class Dashboard(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_web_apps_names(self):
        """serve/web/lib.js's modelName: the model's id as people write it, the same short."""
        js = ("import {modelName} from './serve/web/lib.js';"
              "const ids = ['qwen4-35b-a3b', 'inkling-2'];"
              "console.log(JSON.stringify(ids.map((i) => [modelName(i), modelName(i, true)])));")
        out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), [["Qwen4 35B A3B", "Qwen4 35B A3B"], ["Inkling 2", "Inkling 2"]])
        head = (ROOT / "serve/web/chat-view.js").read_text(encoding="utf-8")
        self.assertIn("const name = nameOf(S.health);", head)   # (the header's button: the name alone, without the quant)

    def test_models_page(self):
        from serve import models as M
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            self.assertEqual(M.choices(cfg), {"draft": ["mtp", "none"], "images": False})
            s = M.settings_of(cfg)
            self.assertEqual((s["draft"], s["expert_cache"]), ("none", None))
            out = M.apply(cfg, {"draft": "mtp", "kv": "int8", "ram_gb": 40, "context": 131072})
            self.assertEqual(out["args"][out["args"].index("--kv") + 1], "int8")
            self.assertTrue(out["args"][out["args"].index("--mtp") + 1].endswith("mtp"))
            self.assertNotIn("--mtp-max-t", out["args"])
            off = M.apply(out, {"draft": "none"})
            self.assertIn("--mtp", off["args"])
            self.assertEqual(off["args"][off["args"].index("--mtp-max-t") + 1], "1")
            self.assertEqual(M.settings_of(off)["draft"], "none")
            self.assertEqual(out["env"], {"MANTISSA_EXPERT_RAM_GB": "40"})
            with self.assertRaises(ValueError):             # (a config set up without the encoder)
                M.apply(cfg, {"images": True})
            with self.assertRaises(ValueError):
                M.apply(qwen_cfg(Path(t) / "b", mtp=False), {"draft": "mtp"})

    def test_models_page_images(self):
        """Images on a config with the setup's encoder: on, off (kept as vision_off, the engine's --vision dropped) and
        on again."""
        from serve import models as M
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            cfg["args"].append("--vision")
            cfg["vision"] = {"exe": "/b/mantissa-vision", "mmproj": "/m/vision/mmproj-F16.gguf", "model": "/m/x.gguf",
                             "gpu": True}
            self.assertEqual(M.choices(cfg)["images"], True)
            self.assertTrue(M.settings_of(cfg)["images"])
            off = M.apply(cfg, {"images": False})
            self.assertNotIn("--vision", off["args"])
            self.assertEqual((off.get("vision"), off["vision_off"]), (None, cfg["vision"]))
            self.assertFalse(M.settings_of(off)["images"])
            self.assertTrue(M.choices(off)["images"])          # (it can be switched on again)
            on = M.apply(off, {"images": True})
            self.assertEqual((on["vision"], on.get("vision_off")), (cfg["vision"], None))
            self.assertEqual(on["args"].count("--vision"), 1)

    def test_thinking_always_on_and_off_form(self):
        from serve.frontend import ChatTemplate
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "chat_template.jinja"
            p.write_text(TEMPLATE, encoding="utf-8")
            tpl = ChatTemplate(p)
            self.assertTrue(tpl.forced_thinking)
            msgs = [{"role": "user", "content": "hi"}]
            self.assertTrue(tpl.render(msgs, reasoning_effort="max").endswith("<|im_start|>assistant\n<think>\n"))
            self.assertTrue(tpl.render(msgs, enable_thinking=False).endswith("<think>\n\n</think>\n\n"))




class Vision(unittest.TestCase):
    """Pictures: the model's vision tower as a pinned mmproj, on by default."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def a(self, **kw):
        return type("A", (), dict(dict(no_vision=False, rebuild=False, download_model=False, yes=False), **kw))()

    def test_manifest_pinned(self):
        m = mantissa.qwen_vision_model()
        self.assertEqual((m["repo"], m["revision"], list(m["files"])),
                         ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, ["mmproj-F16.gguf"]))
        self.assertEqual(m["sha256"]["mmproj-F16.gguf"],
                         "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")
        self.assertEqual(mantissa.file_url(m, "mmproj-F16.gguf"), "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/"
                         f"resolve/{Q4_REV}/mmproj-F16.gguf")

    def test_no_vision(self):
        self.assertIsNone(mantissa.qwen_vision_step(self.a(no_vision=True), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_download_declined(self):
        with patch.object(mantissa, "offer_download", lambda *a, **k: False):
            self.assertIsNone(mantissa.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_on_by_default(self):
        mm = self.d / "vision" / "mmproj-F16.gguf"
        with patch.object(mantissa, "file_incomplete", lambda *a: None), patch.object(mantissa, "sha256_checked", lambda *a: True), \
                patch.object(mantissa, "vision_encoder_ready", lambda *a: True):
            v = mantissa.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf")
        self.assertEqual(v, {"exe": str(mantissa.VEXE), "mmproj": str(mm), "model": str(self.d / "m.gguf"), "gpu": True})
        with patch.object(mantissa, "file_incomplete", lambda *a: None), patch.object(mantissa, "sha256_checked", lambda *a: True), \
                patch.object(mantissa, "vision_encoder_ready", lambda *a: False):   # (the encoder did not compile: said)
            self.assertIsNone(mantissa.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_vocabulary_file(self):
        """A GGUF with types llama.cpp can't read (Gyro's): the encoder opens a copy of its metadata without tensors;
        any other GGUF is opened itself."""
        import struct
        import vision_vocab
        from gguf_reader import GGUFFile
        s = lambda t: struct.pack("<Q", len(t)) + t.encode()   # noqa: E731

        def gguf(name, type_id):
            p = self.d / name
            p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 2) +
                          s("general.architecture") + struct.pack("<I", 8) + s("qwen4exp") +
                          s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("b") +
                          s("blk.0.ffn_up_exps.weight") + struct.pack("<IQQIQ", 2, 128, 1, type_id, 0) + bytes(256))
            return p
        voc = self.d / "vision" / Q.QWEN4_VISION_VOCAB
        plain, gyro = gguf("plain.gguf", 8), gguf("gyro.gguf", 144)
        self.assertEqual(vision_vocab.text_model(plain, voc), plain)
        self.assertFalse(voc.exists())
        self.assertEqual(vision_vocab.text_model(gyro, voc), voc)
        got = GGUFFile(voc)
        self.assertEqual((got.metadata, got.tensors), (GGUFFile(gyro).metadata, []))
        self.assertEqual(voc.stat().st_size % 32, 0)
        # (the first part of a split file: the copy says it is whole, else llama.cpp looks for the others)
        parts = self.d / "parts.gguf"
        b = plain.read_bytes()
        parts.write_bytes(b[:16] + struct.pack("<Q", 3) + s("split.count") + struct.pack("<IH", 2, 3) + b[24:])
        vision_vocab.write(parts, voc)
        self.assertEqual(GGUFFile(voc).metadata, {**GGUFFile(plain).metadata, "split.count": 1})

    def test_config(self):
        """The config: "vision" and the engine's --vision with the encoder, neither without; a setup again writes them
        from this setup's step 7 (an earlier text-only config turns pictures on)."""
        pack = self.d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        v = {"exe": "/b/mantissa-vision", "mmproj": "/m/vision/mmproj-F16.gguf", "model": "/m/x.gguf", "gpu": True}
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            old = self.d / (mantissa.Q.config_stem("qwen", Q4) + ".json")
            old.write_text(json.dumps({"args": ["--pack", str(pack)], "vision_off": v}))
            for vision in (v, None):
                p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, self.d / "x.gguf", 65536,
                                           self.d, self.d, vision, Q4, self.d / "y.gguf")
                c = json.loads(p.read_text())
                self.assertEqual((c.get("vision"), "--vision" in c["args"]), (vision, vision is not None))

    def test_shared_file_one_copy(self):
        """A file another setup has (the same mmproj in another models folder) is hard-linked by its size and
        sha256 - never by its name alone - with its sha256 record."""
        import hashlib
        body = b"mmproj" * 1000
        sha = hashlib.sha256(body).hexdigest()
        src = self.d / "Qwen4-35B-A3B-old" / "vision" / "mmproj-F16.gguf"
        src.parent.mkdir(parents=True)
        src.write_bytes(body)
        dst = self.d / "Qwen4-35B-A3B-UD-Q4_K_S" / "vision" / "mmproj-F16.gguf"
        other = self.d / "mantissa-other.json"                # (another Qwen config, its model in another folder)
        other.write_text(json.dumps({"exe": "/b/mantissa", "args": ["--pack", "/p"],
                                     "installer": {"family": "qwen", "model_dir": str(src.parent.parent)}}))
        with patch.object(mantissa, "configs", lambda: [other]):
            places = mantissa.qwen_places(self.d, "vision/mmproj-F16.gguf")
            self.assertIsNone(mantissa.link_published(dst, len(body), "0" * 64, places))   # (another file: not linked)
            self.assertFalse(dst.exists())
            self.assertEqual(mantissa.link_published(dst, len(body), sha, places), src)
        self.assertTrue(dst.exists())
        self.assertTrue(os.path.samefile(src, dst))
        self.assertIn("mmproj-F16.gguf", json.loads((dst.parent / mantissa.VERIFIED).read_text()))


NGRAM_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
# unsloth's Q3 / Q4 GGUFs of Qwen4-35B-A3B: key -> (quant, shard 1's size, its sha256, experts GiB), from the files'
# headers and the Hugging Face API at Q4_REV (bench/qwen4-quants.md)
GSQ = "qwen4-35b-gsq-iq3_xxs"   # ISTA-DASLab's GSQ-RCO IQ3_XXS: tested on its own (test_gsq_rco)
Q2 = "qwen4-35b-q2_k_xl"        # unsloth's UD-Q2_K_XL in Dynamic v3.5: tested on its own (test_q2_k_xl)
GYRO = ("qwen4-35b-gyro-m-fast", "qwen4-35b-gyro-l-fast")   # AgentionAI's: tested on their own (test_gyro)
GSQ_Q4 = "qwen4-35b-gsq-q4_k_s"   # ISTA-DASLab's largest: run, not recommended
OTHERS = tuple(k for k in Q.QWEN4_QUANTS if k in Q.QWEN4_NOT_RUN or k == GSQ_Q4)   # ISTA-DASLab's and AgentionAI's other files: tested on their own (test_the_other_files)
Q5 = "qwen4-35b-q5_k_m"          # unsloth's UD-Q5_K_M: at another revision, tested on its own (test_q5_k_m)
SMALL = ("qwen4-35b-iq1_s", "qwen4-35b-iq1_m", "qwen4-35b-iq2_xxs", "qwen4-35b-iq2_xs", "qwen4-35b-iq2_s",
         "qwen4-35b-iq2_m", "qwen4-35b-q2_k_xl")                    # unsloth's smallest, tested on the GPU
QUANTS = {
    "qwen4-35b-iq3_xxs": ("UD-IQ3_XXS", 17214963808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb", 13.2),
    "qwen4-35b-iq3_s": ("UD-IQ3_S", 18288935008, "63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74", 14.5),
    "qwen4-35b-q3_k_xl": ("UD-Q3_K_XL", 19360743520, "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967", 15.0),
    "qwen4-35b-iq4_xs": ("UD-IQ4_XS", 20516282464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", 16.2),
    "qwen4-35b-iq4_nl": ("UD-IQ4_NL", 21581766752, "0a424f33976fab7bd827b2234482eb53e1b330bda3fc8a9c2d0fdb0c8c67c71b", 17.0),
    Q4: ("UD-Q4_K_S", 22655508576, "2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df", 18.0),
    "qwen4-35b-q4_k_m": ("UD-Q4_K_M", 23664328800, "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76", 18.8),
    "qwen4-35b-q4_k_xl": ("UD-Q4_K_XL", 24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8", 19.9),
}


class Langfix(unittest.TestCase):
    """The language correction (the engine's MANTISSA_LANGFIX): off by default; with --langfix (or kept from the config
    before) its pinned file, fetched by the setup and checked, named in the config's env; never a reason for the setup
    to stop."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def a(self, **kw):
        return type("A", (), dict(dict(langfix=True, port=None, env=[], host=None, api_key=None), **kw))()

    def manifest(self, body: bytes, sha: str | None = None) -> Path:
        import hashlib
        src = self.d / "src" / "langfix.bin"
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(body)
        man = self.d / "langfix.json"
        man.write_text(json.dumps({"name": "qwen4-langfix-v4.bin", "url": src.as_uri(), "bytes": len(body),
                                   "sha256": sha or hashlib.sha256(body).hexdigest(), "license": "Apache License 2.0",
                                   "source": "https://example.invalid", "about": "the language correction"}))
        return man

    def test_manifest_pinned(self):
        man = json.loads(mantissa.QWEN4_LANGFIX_MANIFEST.read_text())
        self.assertIn(man["revision"], man["url"])
        self.assertEqual((man["bytes"], len(man["sha256"])), (30044808, 64))

    def test_downloaded_checked_and_kept(self):
        models = self.d / "models"
        with patch.object(mantissa, "QWEN4_LANGFIX_MANIFEST", self.manifest(b"LFX1" * 100)):
            f = mantissa.qwen_langfix_step(self.a(), models, {})
            self.assertEqual((f, f.read_bytes()), (models / "qwen4-langfix-v4.bin", b"LFX1" * 100))
            (self.d / "src" / "langfix.bin").unlink()      # (a second setup finds it and fetches nothing)
            self.assertEqual(mantissa.qwen_langfix_step(self.a(), models, {}), f)

    def test_off_by_default_kept_from_the_config_before(self):
        models = self.d / "models"
        had = {"env": {"MANTISSA_LANGFIX": str(models / "qwen4-langfix-v4.bin")}}
        with patch.object(mantissa, "QWEN4_LANGFIX_MANIFEST", self.manifest(b"LFX1" * 100)):
            self.assertIsNone(mantissa.qwen_langfix_step(self.a(langfix=None), models, {}))
            self.assertFalse(models.exists())                 # (nothing downloaded)
            self.assertIsNone(mantissa.qwen_langfix_step(self.a(langfix=False), models, had))
            self.assertEqual(mantissa.qwen_langfix_step(self.a(langfix=None), models, had),
                             models / "qwen4-langfix-v4.bin")

    def test_off_damaged_or_unreachable(self):
        models = self.d / "models"
        with patch.object(mantissa, "QWEN4_LANGFIX_MANIFEST", self.manifest(b"LFX1" * 100)):
            self.assertIsNone(mantissa.qwen_langfix_step(self.a(langfix=False), models, {}))
            self.assertFalse(models.exists())
        with patch.object(mantissa, "QWEN4_LANGFIX_MANIFEST", self.manifest(b"LFX1" * 100, "0" * 64)):
            self.assertIsNone(mantissa.qwen_langfix_step(self.a(), models, {}))
            self.assertEqual(list(models.iterdir()), [])     # (neither the file nor its .part stays)
        man = self.manifest(b"x")
        (self.d / "src" / "langfix.bin").unlink()
        with patch.object(mantissa, "QWEN4_LANGFIX_MANIFEST", man):
            self.assertIsNone(mantissa.qwen_langfix_step(self.a(), models, {}))   # (no network: the setup goes on)

    def test_config_env(self):
        pack = self.d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        lf = self.d / "qwen4-langfix-v4.bin"
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            old = self.d / (mantissa.Q.config_stem("qwen", Q4) + ".json")
            old.write_text(json.dumps({"args": ["--pack", str(pack)], "env": {"MANTISSA_X": "1"}}))
            for langfix, want in ((lf, str(lf)), (None, None)):
                p = mantissa.write_config_qwen(self.a(), {"gpus": [{"index": 0}]}, {}, pack, self.d / "x.gguf", 65536,
                                               self.d, self.d, None, Q4, self.d / "y.gguf", langfix=langfix)
                env = json.loads(p.read_text()).get("env") or {}
                self.assertEqual((env.get("MANTISSA_LANGFIX"), env.get("MANTISSA_X")), (want, "1"))


class AddonDownloads(unittest.TestCase):
    """--yes takes the recommended answer for the few GB the model drafts with (Qwen's updated MTP layer, the DFlash 2
    drafter): downloaded without a question; the model itself still waits for a yes or --download-model."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def offer(self, yes: bool, addon: bool, optional: bool = False):
        import hashlib
        body = b"MTP" * 1000
        m = {"about": "the MTP layer", "repo": "unsloth/x", "revision": "0" * 40, "folder": "MTP",
             "files": {"mtp.gguf": len(body)}, "sha256": {"mtp.gguf": hashlib.sha256(body).hexdigest()},
             "download_gb": len(body) / 1e9}
        f = self.d / "mtp" / "mtp.gguf"
        asked = []

        def fetch(m, shards, missing, urls):
            for s in missing:
                s.write_bytes(body)

        a, self.said = types.SimpleNamespace(yes=yes, download_model=False), []
        with patch.object(mantissa, "in_window", lambda: False), patch.object(mantissa, "rotational", lambda d: False), \
                patch.object(mantissa, "say", lambda msg="": self.said.append(msg)), \
                patch.object(mantissa, "fetch_files", fetch), patch.object(mantissa.shutil, "which", lambda n: "curl"), \
                patch.object(mantissa, "ask", lambda q, c, default, yes: asked.append(q) or (default if yes else "n")):
            got = mantissa.offer_download(a, "Qwen's updated MTP layer", f.parent, [f], m, addon=addon, optional=optional)
        return got, f.exists(), asked

    def test_yes_downloads_an_addon(self):
        self.assertEqual(self.offer(yes=True, addon=True), (True, True, []))

    def test_yes_alone_does_not_download_the_model(self):
        got, there, asked = self.offer(yes=True, addon=False)
        self.assertEqual((got, there, len(asked)), (False, False, 1))

    def test_no_yes_asks_for_an_addon(self):
        got, there, asked = self.offer(yes=False, addon=True)
        self.assertEqual((got, there, len(asked)), (False, False, 1))

    def test_a_no_stops_the_setup_only_for_the_model(self):
        """After a no to the model the setup ends and says how to go on; after a no to the rest it goes on without it."""
        for kw, stops in (({"addon": False}, True), ({"addon": True}, False), ({"addon": False, "optional": True}, False)):
            self.assertFalse(self.offer(yes=False, **kw)[0])
            self.assertEqual(any("Nothing was downloaded" in x for x in self.said), stops, kw)

    def test_what_the_setup_goes_on_without_is_optional(self):
        """Every offer whose no ends in a warning, not in the setup's end."""
        src = (ROOT / "mantissa.py").read_text(encoding="utf-8")
        calls = [m.start() for m in re.finditer(r"not offer_download\(a, ", src)]
        after = [src[i:i + 400].split(":\n", 1) for i in calls]
        goes_on = [head for head, body in after if body.lstrip().startswith("warn(")]
        self.assertGreaterEqual(len(goes_on), 9)
        for head in goes_on:
            self.assertRegex(head, r"(addon|optional)=True\)$")

    def test_drafters_are_addons(self):
        src = (ROOT / "mantissa.py").read_text(encoding="utf-8")
        for what in ('"the DFlash 2 drafter"', '"Qwen\'s updated MTP layer"'):
            i = src.index(f"offer_download(a, {what}")
            self.assertIn("addon=True", src[i:src.index(")", src.index("addon", i)) + 1])


class SharedLinks(unittest.TestCase):
    """A pack built again never writes through a hard link into another quant's pack."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def two_packs(self):
        mine, other = self.d / "Q3" / "pack", self.d / "IQ4_XS" / "pack"
        for p in (mine / "mtp", other / "mtp"):
            p.mkdir(parents=True)
        (other / "mtp" / "dense.bin").write_bytes(b"theirs")
        (other / "extra.bin").write_bytes(b"theirs too")
        try:
            os.link(other / "mtp" / "dense.bin", mine / "mtp" / "dense.bin")
            os.link(other / "extra.bin", mine / "extra.bin")
        except OSError:
            self.skipTest("no hard links here")
        (mine / "index.tsv").write_text("mine")
        return mine, other

    def test_unshare_links(self):
        mine, other = self.two_packs()
        self.assertEqual(mantissa.unshare_links(mine), 2)
        self.assertEqual(sorted(p.name for p in mine.rglob("*") if p.is_file()), ["index.tsv"])
        self.assertEqual(((other / "mtp" / "dense.bin").read_bytes(), (other / "extra.bin").read_bytes()),
                         (b"theirs", b"theirs too"))
        self.assertEqual(mantissa.unshare_links(self.d / "none", mine / "index.tsv"), 0)

    def test_build_mtp_leaves_the_other_pack(self):
        mine, other = self.two_packs()

        def run(cmd, env=None, check=True):
            out = Path(cmd[cmd.index("--out") + 1])
            with open(out / "dense.bin", "wb") as f:      # (written in place, as the tool does)
                f.write(b"mine")
            return types.SimpleNamespace(returncode=0)

        with patch.object(mantissa, "run", run), patch.object(mantissa, "say", lambda *a, **k: None), \
                patch.object(mantissa, "warn", lambda *a, **k: None), \
                patch.object(mantissa.Q, "mtp_source", lambda *a, **k: {}, create=True):
            try:
                mantissa.build_mtp(mine, self.d / "x.gguf", self.d / "x.gguf", None, {})
            except Exception:
                pass                                       # (the record after it is not what this checks)
        self.assertEqual(((mine / "mtp" / "dense.bin").read_bytes(), (other / "mtp" / "dense.bin").read_bytes()),
                         (b"mine", b"theirs"))


class NgramTable(unittest.TestCase):
    """The n-gram table: each quant's own IQ4_NL shard 2, or unsloth's Q8_0 copy with --ngram-table q8_0 (kept by a
    setup again)."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def a(self, **kw):
        return type("A", (), dict(dict(ngram_table=None), **kw))()

    def test_manifest_pinned(self):
        m = mantissa.qwen_ngram_q8_model()
        self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, "engram"))
        self.assertEqual(m["files"], {"Qwen4-35B-A3B-engram-Q8_0.gguf": 21760487616})
        self.assertTrue(mantissa.file_url(m, "Qwen4-35B-A3B-engram-Q8_0.gguf").endswith(
            f"/resolve/{Q4_REV}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"))

    def test_choice(self):
        q8 = str(self.d / "ngram" / "Qwen4-35B-A3B-engram-Q8_0.gguf")
        self.assertEqual(mantissa.qwen_ngram_choice(self.a(), {}), "iq4_nl")
        self.assertEqual(mantissa.qwen_ngram_choice(self.a(), {"args": ["--ple-gguf", q8]}), "q8_0")
        self.assertEqual(mantissa.qwen_ngram_choice(self.a(ngram_table="iq4_nl"), {"args": ["--ple-gguf", q8]}),
                         "iq4_nl")
        self.assertEqual(mantissa.qwen_ngram_choice(self.a(), {"args": ["--ple-gguf", "/m/x-00002-of-00002.gguf"]}),
                         "iq4_nl")

    def test_step(self):
        shard2 = self.d / "q" / "x-00002-of-00002.gguf"
        models = self.d / "models"
        self.assertEqual(mantissa.qwen_ngram_step(self.a(), models, shard2, {}), shard2)
        with patch.object(mantissa, "find_on_pc", lambda *x: None), \
                patch.object(mantissa, "offer_download", lambda *x, **k: False):   # (a no: the IQ4_NL one stays)
            self.assertEqual(mantissa.qwen_ngram_step(self.a(ngram_table="q8_0"), models, shard2, {}), shard2)
        f = models / "ngram" / "Qwen4-35B-A3B-engram-Q8_0.gguf"
        with patch.object(mantissa, "find_on_pc", lambda *x: None), \
                patch.object(mantissa, "file_incomplete", lambda *x: None), \
                patch.object(mantissa, "sha256_checked", lambda *x: True):
            self.assertEqual(mantissa.qwen_ngram_step(self.a(ngram_table="q8_0"), models, shard2, {}), f)


class Qwen4Quants(unittest.TestCase):
    """unsloth's eight Q3 / Q4 GGUFs of Qwen4-35B-A3B: one pinned manifest each, smallest first, the n-gram shard one
    file under eight names (linked, not downloaded again), the ids, the quant the RAM recommends and the choice."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_manifests(self):
        self.assertEqual(mantissa.QWEN_QUANTS, (GSQ, *GYRO, *OTHERS, *SMALL, *QUANTS, Q5))   # (smallest first: the setup's menu order)
        for key, (quant, size, sha, gib) in QUANTS.items():
            m = mantissa.qwen_entry(key)
            s1, s2 = (f"Qwen4-35B-A3B-{quant}-0000{i}-of-00002.gguf" for i in (1, 2))
            self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, quant))
            self.assertEqual(list(m["files"]), [s1, s2], key)
            self.assertEqual((m["files"][s1], m["sha256"][s1]), (size, sha), key)
            self.assertEqual((m["files"][s2], m["sha256"][s2], m["ngram"]), (11520258240, NGRAM_SHA, s2), key)
            self.assertEqual((m["experts_gib"], m["memory_gb"]), (gib, round(size / 1e9)), key)
            self.assertEqual(mantissa.QWEN_UNSLOTH[key][0], f"Qwen4-35B-A3B-{quant}")
            self.assertEqual(mantissa.QWEN_UNSLOTH[key][2], "qwen4-35b-a3b")   # (one served name: clients unchanged)
            self.assertEqual(mantissa.qwen_vision_model(key)["sha256"], mantissa.qwen_vision_model(Q4)["sha256"])
            self.assertEqual(Q.shown("qwen", key), f"Qwen4-35B-A3B · unsloth {quant}")
            self.assertEqual(Q.config_stem("qwen", key), "mantissa-qwen4-35b")

    def test_ids(self):
        for key, (quant, *_r) in QUANTS.items():
            for name in (key, f"qwen4-35b-a3b-{quant.lower()}", f"Qwen4-35B-{quant}"):
                self.assertEqual(Q.resolve(name), ("qwen", key), name)
                a = type("A", (), {"model": name, "qwen_quant": None})()
                self.assertIsNone(mantissa.model_option(a))
                self.assertEqual(a.qwen_quant, key)
        a = type("A", (), {"model": "qwen4-35b-iq3_xxs", "qwen_quant": "qwen4-35b-q4_k_xl"})()
        self.assertIn("give one of them", mantissa.model_option(a))

    def test_ngram_shard_one_file(self):
        """The n-gram shard of any quant is found, by its sha256, under another quant's name in that quant's folder."""
        names = mantissa.qwen_same_file(NGRAM_SHA, "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf")
        self.assertEqual(names[0], "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf")
        # unsloth's eight, its seven smallest, and ISTA-DASLab's GSQ-RCO IQ3_XXS, AgentionAI's Gyro ones and unsloth's
        # UD-Q5_K_M, whose shard 2 is the table under their own names
        self.assertEqual(len(names), len(QUANTS) + len(SMALL) + len(GYRO) + len(OTHERS) + 2)
        self.assertIn("Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf", names)
        self.assertIn("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf", names)
        self.assertEqual(mantissa.qwen_same_file(QUANTS[Q4][2], "x.gguf"), ["x.gguf", Q4_SHARDS[0]])

    def test_gsq_rco(self):
        """ISTA-DASLab's GSQ-RCO IQ3_XXS: first in the menu (the smallest), its shard 1 from ISTA-DASLab's repo, its
        shard 2 unsloth's n-gram table, fetched under unsloth's name; its manifest named after its key (Lumo's rule)."""
        self.assertEqual(mantissa.QWEN_QUANTS[0], GSQ)
        self.assertEqual(Q.resolve("qwen4-35b-a3b-gsq-rco-iq3_xxs"), ("qwen", GSQ))
        self.assertEqual(Q.shown("qwen", GSQ), "Qwen4-35B-A3B · ISTA-DASLab GSQ-RCO-IQ3_XXS")
        self.assertEqual(mantissa.QWEN_UNSLOTH[GSQ][1].name, "download_qwen4_35b_gsq-iq3_xxs.json")
        m = mantissa.qwen_entry(GSQ)
        s1, s2 = m["files"]
        self.assertEqual((m["files"][s1], m["sha256"][s1]),   # (and as published again, with the updated MTP layer)
                         (15537914144, ["187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d",
                                        "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"]))
        self.assertEqual((m["ngram"], m["sha256"][s2], m["experts_gib"]), (s2, NGRAM_SHA, 11.3))
        self.assertIn("/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/", mantissa.file_url(m, s1))
        self.assertTrue(mantissa.file_url(m, s2).endswith(
            "/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/"
            "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"))
        self.assertEqual(mantissa.QWEN_UNSLOTH[GSQ][0], "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS")
        self.assertEqual(mantissa.qwen_vision_model(GSQ)["sha256"], mantissa.qwen_vision_model(Q4)["sha256"])

    def test_q2_k_xl(self):
        """unsloth's UD-Q2_K_XL: the Dynamic v3.5 file, the one measured; the file published before it named too.  Offered,
        never recommended."""
        m = mantissa.qwen_entry(Q2)
        s1, s2 = m["files"]
        old = json.loads(mantissa.QWEN_UNSLOTH[Q2][1].read_text(encoding="utf-8"))["also_sha256"][s1]
        self.assertEqual((m["revision"], m["files"][s1], m["experts_gib"]),
                         ("e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda", 16161538144, 12.4))
        self.assertIn("ba1ed0ef5fb65487e798b3cda07960e525329a6de4f99370507962f0cf124e70", m["sha256"][s1])
        self.assertEqual(old, ["f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406"])
        self.assertEqual((m["ngram"], m["sha256"][s2]), (s2, NGRAM_SHA))
        self.assertIn(Q2, Q.QWEN4_NOT_RECOMMENDED)

    def test_gyro(self):
        """AgentionAI's Gyro GGUFs: one file without the n-gram table, kept as shard 1 under the other quants' naming,
        shard 2 unsloth's table; offered, never recommended (not measured on every PC)."""
        want = {"qwen4-35b-gyro-m-fast": ("Gyro-M-fast", 11422104672, 8.0,
                                          "006fd77c56cbfbcbbf437f88b8f1c8b22752dae14493c95418d362a181a8a8a4"),
                "qwen4-35b-gyro-l-fast": ("Gyro-L-fast", 16119725152, 12.3,
                                          "6e8686be9788dc389834053fcdc8ce2bcd6e641255d210cba9ebc8376c051bb1")}
        self.assertEqual(set(want), set(GYRO))
        for key, (quant, size, gib, sha) in want.items():
            self.assertEqual(Q.resolve(f"qwen4-35b-a3b-{quant.lower()}"), ("qwen", key))
            self.assertEqual(Q.shown("qwen", key), f"Qwen4-35B-A3B · AgentionAI {quant}")
            self.assertIn(key, Q.QWEN4_NOT_RECOMMENDED)
            m = mantissa.qwen_entry(key)
            s1, s2 = m["files"]
            self.assertEqual((m["files"][s1], m["sha256"][s1], m["experts_gib"]), (size, sha, gib))
            self.assertEqual((m["ngram"], m["sha256"][s2]), (s2, NGRAM_SHA))
            self.assertEqual(mantissa.file_url(m, s1), "https://huggingface.co/agentionai/Qwen4-35B-A3B-Gyro-GGUF/resolve/"
                             f"7daf302bfc4341d38de7fe7c797c3801a103ce98/Qwen4-35B-A3B-{quant}-noPLE.gguf")
            self.assertIn("/unsloth/Qwen4-35B-A3B-GGUF/resolve/", mantissa.file_url(m, s2))
            self.assertIn(f"Qwen4-35B-A3B-{quant}-noPLE.gguf", mantissa.search_form(self.d / s1, m)["names"])
            self.assertEqual(mantissa.qwen_vision_model(key)["sha256"], mantissa.qwen_vision_model(Q4)["sha256"])

    def test_the_other_files(self):
        """ISTA-DASLab's other GSQ-RCO files and AgentionAI's other Gyro ones: shard 1 theirs, shard 2 unsloth's n-gram
        table; offered, never recommended, "not tested" on the Models page but the one that was run."""
        self.assertEqual(len(OTHERS), 9)
        for key in OTHERS:
            quant = Q.QWEN4_QUANTS[key]
            gyro = quant.startswith("Gyro")
            self.assertEqual(Q.resolve(f"qwen4-35b-a3b-{quant.lower()}"), ("qwen", key))
            self.assertEqual(Q.shown("qwen", key), f"Qwen4-35B-A3B · {'AgentionAI' if gyro else 'ISTA-DASLab'} {quant}")
            self.assertIn(key, Q.QWEN4_NOT_RECOMMENDED)
            self.assertEqual(("qwen", key) in Q.NOT_TESTED, key != GSQ_Q4)
            m = mantissa.qwen_entry(key)
            s1, s2 = m["files"]
            self.assertEqual((m["ngram"], m["files"][s2], m["sha256"][s2]), (s2, 11520258240, NGRAM_SHA))
            self.assertRegex(m["sha256"][s1], r"^[0-9a-f]{64}$")
            self.assertEqual(len({m["sha256"][next(iter(m["files"]))] for m in map(mantissa.qwen_entry, OTHERS)}), 9)
            self.assertLess(m["experts_gib"], m["files"][s1] / 2**30)
            theirs = "agentionai/Qwen4-35B-A3B-Gyro-GGUF" if gyro else "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
            name = f"Qwen4-35B-A3B-{quant}-noPLE.gguf" if gyro else f"Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
            self.assertRegex(mantissa.file_url(m, s1), rf"/{theirs}/resolve/[0-9a-f]{{40}}/{re.escape(name)}$")
            self.assertTrue(mantissa.file_url(m, s2).endswith("/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"))
            self.assertEqual(mantissa.qwen_vision_model(key)["sha256"], mantissa.qwen_vision_model(Q4)["sha256"])

    def test_q5_k_m(self):
        """unsloth's UD-Q5_K_M: last in the menu (the largest), shard 1 at the revision with Qwen's MTP update, shard 2
        the IQ4_NL n-gram table every quant shares (not unsloth's Q5 one), fetched from UD-IQ4_XS under unsloth's name."""
        self.assertEqual(mantissa.QWEN_QUANTS[-1], Q5)
        self.assertEqual(Q.resolve("qwen4-35b-a3b-ud-q5_k_m"), ("qwen", Q5))
        self.assertEqual(Q.shown("qwen", Q5), "Qwen4-35B-A3B · unsloth UD-Q5_K_M")
        m = mantissa.qwen_entry(Q5)
        s1, s2 = (f"Qwen4-35B-A3B-UD-Q5_K_M-0000{i}-of-00002.gguf" for i in (1, 2))
        self.assertEqual(list(m["files"]), [s1, s2])
        self.assertEqual((m["revision"], m["files"][s1], m["sha256"][s1]),
                         ("252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c", 27017822816,
                          "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d"))
        self.assertEqual((m["files"][s2], m["sha256"][s2], m["ngram"]), (11520258240, NGRAM_SHA, s2))
        self.assertEqual(m["memory_gb"], round(27017822816 / 1e9))
        self.assertTrue(mantissa.file_url(m, s2).endswith(
            "/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/"
            "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"))
        self.assertEqual(mantissa.qwen_vision_model(Q5)["sha256"], mantissa.qwen_vision_model(Q4)["sha256"])

    def test_ngram_shard_linked(self):
        """A second quant's set-up links the n-gram shard from the first one's folder (same size and sha256, another
        name) and downloads only its own first shard.  (The search of the PC is off: this one is about the setups here.)"""
        import hashlib
        body = b"ngram" * 1000
        sha = hashlib.sha256(body).hexdigest()
        q4 = self.d / "Qwen4-35B-A3B-UD-Q4_K_S"
        q4.mkdir()
        (q4 / Q4_SHARDS[1]).write_bytes(body)
        iq3 = self.d / "Qwen4-35B-A3B-UD-IQ3_XXS"
        s1, s2 = (f"Qwen4-35B-A3B-UD-IQ3_XXS-0000{i}-of-00002.gguf" for i in (1, 2))
        entry = {"files": {s1: 10, s2: len(body)}, "sha256": {s1: "0" * 64, s2: sha}, "download_gb": 1.0}
        same = lambda h, n: [n, Q4_SHARDS[1]] if h == sha else [n]   # noqa: E731
        asked = []

        def offer(a, label, d, files, m, extra_gb=0):
            asked.append([f.name for f in files if mantissa.file_incomplete(m, f)])
            return False
        with patch.object(mantissa, "qwen_entry", lambda k: entry), patch.object(mantissa, "qwen_same_file", same), \
                patch.object(mantissa, "configs", lambda: []), patch.object(mantissa, "offer_download", offer):
            self.assertIsNone(mantissa.qwen_model_step(type("A", (), {"no_search": True})(), iq3, "qwen4-35b-iq3_xxs", self.d))
        self.assertTrue(os.path.samefile(q4 / Q4_SHARDS[1], iq3 / s2))
        self.assertEqual(asked, [[s1]])

    def test_the_setup_names_who_publishes_the_file(self):
        class Enough(Exception):
            pass
        pc = {"gpus": [{"index": 0, "vram_gb": 8.0}]}
        for key, who in ((GSQ, "ISTA-DASLab"), (Q4, "unsloth")):
            said = []
            with patch.object(mantissa, "mem_gb", lambda: (31.6, 20.0)), patch.object(mantissa, "ok", said.append), \
                    patch.object(mantissa, "warn"), patch.object(mantissa, "check_small_gpu"), \
                    patch.object(mantissa, "qwen4_vram_gib", lambda gpus: 8.0), \
                    patch.object(mantissa, "choose_qwen_quant", lambda *a: key), \
                    patch.object(mantissa, "choose_context", side_effect=Enough), self.assertRaises(Enough):
                mantissa.set_up_qwen(types.SimpleNamespace(), {}, pc, choosing=True)
            self.assertIn(f" - {who}'s GGUF of Qwen4-35B-A3B, Apache License 2.0 (", said[-1])

    def test_recommended(self):
        """On a card under 10 GiB ISTA-DASLab's GSQ-RCO IQ3_XXS, whatever the RAM; on a
        larger one the largest quant whose experts, less the VRAM cache beyond an 8 GB GPU's, leave
        QWEN4_RAM_HEADROOM_GIB of the RAM (never less than UD-IQ4_XS from 32 GB), else the smallest."""
        rec = mantissa.recommended_qwen_quant
        for ram, vram in ((23.6, 8.0), (15.6, 8.0), (28.0, 8.0), (23.6, 6.0), (28.9, 7.96),
                          (31.6, 8.0), (31.6, 7.96), (29.5, 8.0), (63.0, 8.0), (31.6, 6.0), (31.6, 4.0)):
            self.assertEqual(rec(ram, vram), GSQ, (ram, vram))
        self.assertEqual(rec(31.6, 10.0), "qwen4-35b-q4_k_xl")   # (a larger card: the largest that fits, IQ4_XS or more)
        self.assertEqual(rec(63.0, 16.0), "qwen4-35b-q4_k_xl")
        self.assertEqual(rec(31.6, 16.0), "qwen4-35b-q4_k_xl")
        self.assertEqual(rec(15.6, 16.0), GSQ)
        self.assertEqual(rec(23.6, 16.0), Q4)
        for ram, vram in ((63.0, 16.0), (127.0, 24.0), (127.0, 32.0)):   # (UD-Q5_K_M: offered, never recommended)
            self.assertNotEqual(rec(ram, vram), Q5, (ram, vram))
        self.assertEqual(mantissa.qwen4_cache_gib(3.0), 0.0)

    def test_choice(self):
        """--qwen-quant wins; --yes takes the recommended one on a first setup and the one set up before otherwise;
        no RAM reading (an older caller): the one before, else UD-Q4_K_S; 8 GB with 32 or 24 GB recommends GSQ-RCO
        IQ3_XXS."""
        pick = mantissa.choose_qwen_quant
        yes = lambda q=None: type("A", (), {"qwen_quant": q, "yes": True})()   # noqa: E731
        before = {"installer": {"qwen_quant": "qwen4-35b-iq4_xs"}}
        self.assertEqual(pick(yes("qwen4-35b-q4_k_m"), before, 31.6), "qwen4-35b-q4_k_m")
        with patch.object(mantissa, "ask", lambda q, opts, default, y: default):
            self.assertEqual(pick(yes(), {}, 31.6), GSQ)
            self.assertEqual(pick(yes(), {}, 23.6), GSQ)
            self.assertEqual(pick(yes(), {}, 31.6, 16.0), "qwen4-35b-q4_k_xl")
            self.assertEqual(pick(yes(), before, 31.6), "qwen4-35b-iq4_xs")
        self.assertEqual(pick(yes(), before), "qwen4-35b-iq4_xs")
        self.assertEqual(pick(yes(), {}), Q4)


class Qwen4(unittest.TestCase):
    """Qwen4-35B-A3B in unsloth's UD-Q4_K_S: its names and ids, the pinned manifest (two shards: the weights with the
    MTP block, the n-gram table), its config's measured settings and the KV cells kept in VRAM."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_names_and_ids(self):
        self.assertEqual(Q.shown("qwen", Q4, 34.18), "Qwen4-35B-A3B · unsloth UD-Q4_K_S (34 GB)")
        self.assertEqual(Q.config_stem("qwen", Q4), "mantissa-qwen4-35b")
        for name in ("qwen4-35b", "Qwen4-35B-A3B", "qwen4-35b-a3b-ud-q4_k_s", "qwen4"):
            self.assertEqual(Q.resolve(name), ("qwen", Q4), name)

    def test_updated_mtp_layer_pinned(self):
        """2.0.1: Qwen's updated MTP layer, one Q8_0 file for every quant at a pinned commit (not a quant: its manifest
        is not named download_qwen4_35b*.json, which Lumo lists as quants); the drafter built from it drafts in windows
        of up to 8 by default, with DFlash 2 on the PC too (its flags wait in "dflash2_off": the Models page offers it).
        A setup again keeps the drafter the config had; with the drafter of the layer before, DFlash 2 drafts."""
        m = mantissa.qwen_mtp_model()
        self.assertEqual((m["repo"], m["revision"], m["folder"], m["layer"]),
                         ("unsloth/Qwen4-35B-A3B-GGUF", "400b9113d44de8dfb8541a690aebbeaf8f597d3b", "MTP", "2026-12-07"))
        self.assertEqual(m["files"], {"mtp-Qwen4-35B-A3B-Q8_0.gguf": 2006805984})
        self.assertEqual(m["sha256"]["mtp-Qwen4-35B-A3B-Q8_0.gguf"],
                         "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6")
        self.assertEqual(mantissa.file_url(m, "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
                         "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
                         "400b9113d44de8dfb8541a690aebbeaf8f597d3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertFalse(mantissa.QWEN4_MTP_MANIFEST.name.startswith("download_qwen4_35b"))
        d = self.d / "Qwen4-35B-A3B-UD-IQ4_XS"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
        (pack / "mtp" / Q.MTP_SOURCE).write_text(json.dumps({"file": "mtp-Qwen4-35B-A3B-Q8_0.gguf",
                                                             "layer": "2026-12-07"}))
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / "g1.gguf", 65536, self.d, d,
                                           None, Q4, d / "g2.gguf", None, "int8")
            args = json.loads(p.read_text())["args"]
            self.assertEqual(args[args.index("--spec") + 1], "8")
            self.assertNotIn("--spec-min-p", args)                          # (the engine sizes the windows)
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / "g1.gguf", 65536, self.d, d,
                                           None, Q4, d / "g2.gguf", None, "int8", dflash2=self.d / "df")
        cfg = json.loads(p.read_text())
        args = cfg["args"]
        self.assertEqual((args[args.index("--spec") + 1], "--dflash2" in args, mantissa.DRAFT_SWITCH in args,
                          "--mtp" in args), ("8", False, False, True))
        self.assertEqual(cfg["dflash2_off"], ["--dflash2", str(self.d / "df")])

        def again(change, dflash2=self.d / "df"):        # (the config changed on the Models page, then the setup again)
            c = json.loads(p.read_text())
            change(c)
            p.write_text(json.dumps(c))
            with patch.object(mantissa, "ROOT", self.d), \
                    patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
                mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / "g1.gguf", 65536, self.d, d,
                                           None, Q4, d / "g2.gguf", None, "int8", dflash2=dflash2)
            c = json.loads(p.read_text())
            v = c["args"]
            return ("--dflash2" in v, mantissa.DRAFT_SWITCH in v, v[v.index("--spec") + 1],
                    v[v.index("--mtp-max-t") + 1] if "--mtp-max-t" in v else None, bool(c.get("dflash2_off")))
        self.assertEqual(again(lambda c: c["args"].extend(["--mtp-max-t", "1"])), (False, False, "8", "1", True))   # Off
        self.assertEqual(again(lambda c: mantissa.with_dflash2(c["args"], c.pop("dflash2_off"))),
                         (True, False, "8", None, False))                                                       # DFlash 2
        self.assertEqual(again(lambda c: c["args"].extend([mantissa.DRAFT_SWITCH, "--mtp-max-t", "3"])),
                         (True, True, "8", "3", False))                                                         # Auto
        p.unlink()
        self.assertEqual(mantissa.without_dflash2(["--mtp", str(pack / "mtp"), "--spec", "8", "--dflash2", "x",
                                                   mantissa.DRAFT_SWITCH]),
                         ["--mtp", str(pack / "mtp"), "--spec", "8"])
        (pack / "mtp" / Q.MTP_SOURCE).unlink()       # (the drafter of the model's own layer: windows of 2, no min-p)
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            args = json.loads(mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / "g1.gguf", 65536,
                                                         self.d, d, None, Q4, d / "g2.gguf", None, "int8").read_text())["args"]
        self.assertEqual((args[args.index("--spec") + 1], "--spec-min-p" in args), ("2", False))
        self.assertEqual(again(lambda c: None), (True, False, "8", None, False))   # (DFlash 2 is faster than that one)

    def test_another_model_of_the_engine(self):
        """Qwen3.8-Flash-Next added from Hugging Face (its manifest's model): its own MTP layer pinned (unsloth's, the
        file measured on the laptop), its own config beside Qwen4's, served under its own name."""
        m = mantissa.qwen_mtp_model(mantissa.ROOT / "tools" / "qwen" / Q.QWEN_MTP_MANIFESTS["Qwen3.8-Flash-Next"])
        self.assertEqual((m["repo"], m["revision"], m["folder"], m["name"]),
                         ("unsloth/Qwen3.8-Flash-Next-GGUF", "d96201194f103c906994f283f504209dc8d2a10c", "",
                          "Qwen3.8-Flash-Next-MTP"))
        self.assertEqual(m["sha256"], {"mtp-Qwen3.8-Flash-Next-Q8_0.gguf":
                                       "58a47d6a216307e9b97172d5bfdc3436a8994b632f5e436b9bb6edf8951da8d1"})
        key = "qwen4-35b-hf-ista-daslab-qwen3.8-flash-next-gsq-rco-iq2_xs"
        man = self.d / "tools" / "qwen" / Q.qwen4_manifest_name(key)
        man.parent.mkdir(parents=True)
        man.write_text(json.dumps({"key": key, "external": True, "publisher": "ISTA-DASLab", "quant": "IQ2_XS",
                                   "variant": "Qwen3.8-Flash-Next-GSQ-RCO", "model": "Qwen3.8-Flash-Next",
                                   "name": "ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS", "repo": "x/y",
                                   "revision": "r", "ngram": "g2.gguf", "shape": {"layers": 48, "experts": 512},
                                   "files": {"g1.gguf": [1, "a"], "g2.gguf": [1, "b"]}}))
        for table in (Q.QWEN4_QUANTS, Q.OTHERS, Q.QWEN4_MAKERS, Q.QWEN4_FOLDERS, Q.QWEN4_MODELS, mantissa.QWEN_UNSLOTH):
            self.addCleanup(lambda t=table, c=dict(table): (t.clear(), t.update(c)))
        ext, nr, qq = set(Q.QWEN4_EXTERNAL), Q.QWEN4_NOT_RECOMMENDED, mantissa.QWEN_QUANTS
        self.addCleanup(lambda: (Q.QWEN4_EXTERNAL.clear(), Q.QWEN4_EXTERNAL.update(ext)))
        self.addCleanup(lambda: setattr(Q, "QWEN4_NOT_RECOMMENDED", nr))
        self.addCleanup(lambda: (setattr(mantissa, "QWEN_QUANTS", qq), setattr(mantissa, "QWEN_KEYS", qq)))
        Q.qwen4_hf_register(man.parent)
        with patch.object(mantissa, "ROOT", self.d):
            mantissa.qwen_sync()
            self.assertEqual(mantissa.profile_dims(key), (48, 512))
        # (its own image encoder, also where the manifest was written before it had one: Qwen4's is 2048 wide, not 2560)
        v = mantissa.qwen_vision_model(key)
        self.assertEqual((v["repo"], v["revision"], v["files"]), ("unsloth/Qwen3.8-Flash-Next-GGUF", m["revision"],
                                                                  {"mmproj-F16.gguf": 904004000}))
        self.assertEqual(v["sha256"], {"mmproj-F16.gguf": "1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980"})
        self.assertTrue(v["about"].startswith("Qwen3.8-Flash-Next's vision tower"))
        d = self.d / "ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / "g1.gguf", 65536, self.d, d,
                                           None, key, d / "g2.gguf", None, "int8")
        c = json.loads(p.read_text())
        self.assertEqual((p.name, c["model_name"], c["installer"]["shown"]),
                         ("mantissa-qwen3.8-flash-next.json", "qwen3.8-flash-next", "Qwen3.8-Flash-Next"))
        self.assertNotIn("--dflash2", c["args"])
        self.assertNotIn("vision", c)
        self.assertFalse((self.d / "mantissa-qwen4-35b.json").exists())     # (Qwen4's config is not this one)
        prof = self.d / "profile.bin"
        prof.write_bytes(b"STRP" + __import__("struct").pack("<5I", 1, 48, 512, 0, 0))
        self.assertEqual(mantissa.profile_shape(prof), (48, 512))
        self.assertIsNone(mantissa.profile_shape(self.d / "none.bin"))

    def test_manifest_pinned(self):
        m = mantissa.qwen_entry(Q4)
        self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, "UD-Q4_K_S"))
        self.assertEqual(list(m["files"]), Q4_SHARDS)
        for name, sha in m["sha256"].items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        self.assertEqual((m["ngram"], m["mtp"]), (Q4_SHARDS[1], None))   # (the MTP block: inside shard 1)
        self.assertEqual(m["files"][Q4_SHARDS[1]], 11520258240)
        self.assertAlmostEqual(m["download_gb"], 34.18, delta=0.01)
        u = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + Q4_REV
        self.assertEqual(mantissa.file_url(m, Q4_SHARDS[0]), f"{u}/UD-Q4_K_S/{Q4_SHARDS[0]}")
        self.assertEqual(mantissa.qwen_dir(type("A", (), {"model_dir": None})(), self.d, {}, Q4),
                         self.d / "Qwen4-35B-A3B-UD-Q4_K_S")
        v = mantissa.qwen_vision_model(Q4)
        self.assertEqual((v["repo"], v["revision"], list(v["files"])),
                         ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, ["mmproj-F16.gguf"]))
        self.assertEqual(v["sha256"]["mmproj-F16.gguf"],
                         "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")

    def test_kv_resident(self):
        """An 8 GB GPU keeps 20480 cells a layer in VRAM (measured: 64K decodes as fast as 16K), a 16 GB one 40960;
        a context that fits needs none."""
        self.assertEqual(mantissa.qwen4_kv_resident(65536, 8.0), 20480)
        self.assertEqual(mantissa.qwen4_kv_resident(65536, 16.0), 40960)
        self.assertIsNone(mantissa.qwen4_kv_resident(16384, 8.0))
        self.assertIsNone(mantissa.qwen4_kv_resident(65536, 32.0))

    def test_kv_choice(self):
        """INT8 in VRAM up to the resident window; past it 4-bit all in VRAM while that fits 12% of the VRAM (8 GB: up
        to 128K, measured at 120K); past that INT8 streamed (8 GB at 256K, 6 GB at 128K)."""
        vram = 8151 / 1024                                 # (the laptop's RTX 5070 as nvidia-smi reports it)
        self.assertEqual(mantissa.qwen4_kv(16384, vram), ("int8", None))
        for ctx in (32768, 65536, 131072):
            self.assertEqual(mantissa.qwen4_kv(ctx, vram), ("q4_0", None))
        self.assertEqual(mantissa.qwen4_kv(262144, vram), ("int8", 20480))
        self.assertEqual(mantissa.qwen4_kv(131072, 6.0), ("int8", 12288))
        self.assertEqual(mantissa.qwen4_kv(262144, 16.0), ("q4_0", None))
        # NVFP4 in place of q4_0 on the RTX 50 series (Blackwell's FP4 instructions); INT8 where INT8 was
        self.assertEqual(mantissa.qwen4_kv(131072, vram, fp4=True), ("nvfp4", None))
        self.assertEqual(mantissa.qwen4_kv(16384, vram, fp4=True), ("int8", None))
        self.assertEqual(mantissa.qwen4_kv(262144, vram, fp4=True), ("int8", 20480))
        self.assertTrue(mantissa.qwen4_fp4([{"arch": "120"}]))
        self.assertTrue(mantissa.qwen4_fp4([{"arch": 120}, {"arch": 121}]))
        self.assertFalse(mantissa.qwen4_fp4([{"arch": 120}, {"arch": 89}]))   # (one card without FP4: q4_0)
        self.assertFalse(mantissa.qwen4_fp4([{"arch": 86}]))
        self.assertFalse(mantissa.qwen4_fp4([]))
        self.assertAlmostEqual(mantissa.qwen_kv_gb(131072, kv="q4_0"), 0.86, places=2)
        # NVFP4 (an E4M3 scale a 16 values instead of an FP16 one a 32): the same bytes a token
        self.assertEqual(mantissa.qwen_kv_gb(131072, kv="nvfp4"), mantissa.qwen_kv_gb(131072, kv="q4_0"))

    def test_config(self):
        """Its measured settings: windows of 2 with the MTP drafter, prompts in the chunks the cache lends, the n-gram table read
        unbuffered with 256 rows in flight, the experts all in RAM when they fit, INT8 KV with the resident cells; the
        card's thinking-mode sampling and its template's default effort, high."""
        d = self.d / "Qwen4-35B-A3B-UD-Q4_K_S"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 65536, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1], 20480)
        self.assertEqual(p.name, "mantissa-qwen4-35b.json")
        c = json.loads(p.read_text())
        args = c["args"]
        val = lambda k: args[args.index(k) + 1]   # noqa: E731
        self.assertEqual((val("--native"), val("--ple-gguf")), (str(d / Q4_SHARDS[0]), str(d / Q4_SHARDS[1])))
        self.assertEqual([val(k) for k in ("--spec", "--prefill", "--ple-io", "--ple-inflight", "--experts-from-gguf",
                                           "--kv", "--kv-resident", "--max-context", "--mtp", "--vram-reserve-mib",
                                           "--adapt-every", "--adapt-swaps", "--cuda-loading")],
                         ["2", "auto", "direct", "256", "auto", "int8", "20480", "65536", str(pack / "mtp"), "700",
                          "1", "24", "lazy"])
        self.assertEqual(args.count("--vram-reserve-mib"), 1)
        self.assertEqual(args.count("--spec"), 1)
        self.assertEqual(c["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual((c["reasoning_effort"], c["model_name"]), ("high", "qwen4-35b-a3b"))
        self.assertEqual((c["installer"]["qwen_quant"], c["installer"]["quant"]), (Q4, "Qwen4-35B-A3B-UD-Q4_K_S"))
        self.assertEqual(Q.config_label(c), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")
        # no --kv-resident when the context fits
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 16384, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1])
        self.assertNotIn("--kv-resident", json.loads(p.read_text())["args"])
        self.assertNotIn("--kv-streaming", json.loads(p.read_text())["args"])
        # 4-bit all in VRAM: --kv q4_0 with streaming off, whatever --kv the config before had
        old = json.loads(p.read_text())
        old["args"][old["args"].index("--kv") + 1] = "int8"
        p.write_text(json.dumps(old))
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 131072, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1], None, "q4_0")
        args = json.loads(p.read_text())["args"]
        self.assertEqual((val("--kv"), val("--kv-streaming"), args.count("--kv")), ("q4_0", "off", 1))
        self.assertNotIn("--kv-resident", args)
        # NVFP4, the other 4-bit format: all in VRAM too
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 131072, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1], None, "nvfp4")
        args = json.loads(p.read_text())["args"]
        self.assertEqual((val("--kv"), val("--kv-streaming"), args.count("--kv")), ("nvfp4", "off", 1))

    def test_dflash2(self):
        """The DFlash 2 drafter: its pinned manifest (both files at one revision, sha256-checked), its folder in the
        config beside the MTP drafter (whose draft vocabulary it reads) with windows of 8, the reserve the same at 128K
        (measured: the VRAM does not grow with the prompt); off, the MTP drafter's windows of 2 again."""
        m = mantissa.qwen_dflash2_model()
        self.assertEqual((m["repo"], m["revision"], m["folder"]),
                         ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7", ""))
        self.assertEqual(m["files"], {"config.json": 2072, "model.safetensors": 790326352})
        for name, sha in m["sha256"].items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        self.assertAlmostEqual(m["download_gb"], 0.79, delta=0.01)
        d = self.d / "Qwen4-35B-A3B-UD-IQ4_XS"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
        df = self.d / mantissa.QWEN4_DFLASH2_DIR
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / "g1.gguf", 131072, self.d, d,
                                           None, Q4, d / "g2.gguf", None, "q4_0", dflash2=df)
        args = json.loads(p.read_text())["args"]
        val = lambda k: args[args.index(k) + 1]   # noqa: E731
        self.assertEqual([val(k) for k in ("--spec", "--dflash2", "--mtp", "--vram-reserve-mib")],
                         ["8", str(df), str(pack / "mtp"), "700"])
        self.assertEqual(mantissa.without_dflash2(list(args))[args.index("--spec") + 1], "2")
        self.assertNotIn("--dflash2", mantissa.without_dflash2(list(args)))
        self.assertEqual(mantissa.without_dflash2(["--spec", "2"]), ["--spec", "2"])
        # the calibration keeping the MTP drafter: DFlash 2's flags wait in "dflash2_off", so the dashboard's Drafting
        # still offers it (they were dropped before: Drafting showed MTP and Off only)
        tok = type("T", (), dict(encode=lambda self, t, parse_special=False: [1, 2, 3]))()
        st = type(sys)("strata_tokenizer")
        st.Tokenizer = type("Tok", (), dict(from_dir=staticmethod(lambda d: tok)))
        for rates, kept in (([50.0, 60.0], False), ([70.0, 60.0], True), ([60.0, 62.0], True)):   # (within 5%: DFlash 2)
            with patch.object(mantissa, "ROOT", self.d), patch.dict(sys.modules, {"strata_tokenizer": st}), \
                    patch.object(mantissa, "qwen_decode_rate", side_effect=list(rates)), \
                    patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                self.assertEqual(mantissa.qwen_dflash2_calibration(p), kept)
            c = json.loads(p.read_text())
            self.assertEqual("--dflash2" in c["args"], kept)
            self.assertEqual(c.get("dflash2_off"), None if kept else ["--dflash2", str(df)])
            if not kept:
                c["args"] += c.pop("dflash2_off")         # (as the dashboard switches it on again)
                p.write_text(json.dumps(c))
        # the MTP drafting, DFlash 2 waiting: it takes its place only when it is 5% faster
        for rates, kept in (([62.0, 60.0], False), ([50.0, 60.0], False), ([66.0, 60.0], True)):
            c = json.loads(p.read_text())
            c["dflash2_off"] = mantissa.dflash2_flags(c["args"]) or c["dflash2_off"]
            c["args"] = mantissa.without_dflash2(c["args"])
            p.write_text(json.dumps(c))
            with patch.object(mantissa, "ROOT", self.d), patch.dict(sys.modules, {"strata_tokenizer": st}), \
                    patch.object(mantissa, "qwen_decode_rate", side_effect=list(rates)), \
                    patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                self.assertEqual(mantissa.qwen_dflash2_calibration(p), kept)
            c = json.loads(p.read_text())
            self.assertEqual(("--dflash2" in c["args"], c["args"][c["args"].index("--spec") + 1], "dflash2_off" in c),
                             (kept, "8" if kept else "2", not kept))


class RoutingProfile(unittest.TestCase):
    """Another model of the Qwen4 engine: the calibration's answers record what they route, and the pack's expert
    profile is ranked by it after both arms, so the first start fills the VRAM with experts the model uses (Qwen3.8 at
    12 tok/s on its first start in 2.0.4, 16-27% of its experts in the VRAM).  Qwen4-35B-A3B's profile stays."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def profile(self, nl, ne):
        p = self.d / "pack" / "expert-profile.bin"
        p.parent.mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_profile.py"), "--out", str(p), "--n-layer", str(nl),
                        "--n-expert", str(ne)], check=True, capture_output=True)
        return p

    def trace(self, path, routes):
        import struct
        with open(path, "wb") as f:
            for layer, ids in routes:
                f.write(struct.pack("<ii", layer, len(ids)) + struct.pack(f"<{len(ids)}i", *ids) +
                        struct.pack(f"<{len(ids)}f", *([0.0] * len(ids))))

    def test_qwen38_ranked_by_its_routes(self):
        import make_profile as MP
        prof = self.profile(48, 512)
        cfg = {"args": ["--pack", str(prof.parent), "--expert-profile", str(prof)]}
        with patch.object(mantissa, "ROOT", self.d):
            flags, t0 = mantissa.routing_trace(cfg, "off")
            _, t1 = mantissa.routing_trace(cfg, "on")
        self.assertEqual(flags, ["--dump-routing", str(self.d / "mantissa-routing-off.bin")])
        self.trace(t0, [(47, [511, 300]), (3, [7, 511])])
        self.trace(t1, [(47, [511]), (3, [7])])
        with patch.object(mantissa, "ROOT", ROOT):
            self.assertTrue(mantissa.profile_from_routing(cfg, [t0, t1]))
        ranked = MP.read_profile(prof, 512, 48)
        self.assertEqual(len(ranked), 48 * 512)
        self.assertEqual(sorted(ranked[:2]), [(3, 7), (47, 511)])   # (each routed twice: first)
        self.assertEqual(set(ranked[2:4]), {(47, 300), (3, 511)})
        self.assertFalse(t0.exists() or t1.exists())               # (the traces removed)

    def test_qwen4_and_no_profile_left_alone(self):
        prof = self.profile(40, 256)
        before = prof.read_bytes()
        cfg = {"args": ["--expert-profile", str(prof)]}
        with patch.object(mantissa, "ROOT", self.d):
            self.assertEqual(mantissa.routing_trace(cfg, "off"), ([], None))
            self.assertEqual(mantissa.routing_trace({"args": ["--spec", "2"]}, "off"), ([], None))
            self.assertFalse(mantissa.profile_from_routing(cfg, [None, None]))
        self.assertEqual(prof.read_bytes(), before)

    def test_no_trace_keeps_the_profile(self):
        prof = self.profile(48, 512)
        before = prof.read_bytes()
        cfg = {"args": ["--expert-profile", str(prof)]}
        empty = self.d / "mantissa-routing-on.bin"
        empty.write_bytes(b"")
        self.assertFalse(mantissa.profile_from_routing(cfg, [self.d / "missing.bin", empty]))
        self.assertEqual(prof.read_bytes(), before)
        self.assertFalse(empty.exists())


class Tiers(unittest.TestCase):
    """The settings by the card's VRAM (qwen4_tier): 6 GB a 32K context, 900 MiB of reserve and the prompt chunk
    the cache can lend; 8-12 GB 64K, also with that chunk (measured on the 8 GB laptop); 16 GB and more 128K, with that
    chunk too (measured on 16-96 GB cloud cards); under 5.5 GiB the setup stops."""

    def test_rows(self):
        row = lambda v: (lambda t: (t["context"], t["reserve_mib"], t["prefill"], t["small"]))(mantissa.qwen4_tier(v))  # noqa: E731
        self.assertEqual(row(4.0), (32768, 900, "auto", True))
        self.assertEqual(row(6.0), (32768, 900, "auto", False))
        self.assertEqual(row(8151 / 1024), (65536, 700, "auto", False))
        self.assertEqual(row(12.0), (65536, 700, "auto", False))
        self.assertEqual(row(16.0), (131072, 1200, "auto", False))
        self.assertEqual(row(24.0), (131072, 1200, "auto", False))
        self.assertEqual(row(0.0), (65536, 700, "auto", False))       # (not known: the measured row)

    def test_vram(self):
        self.assertEqual(mantissa.qwen4_vram_gib([{"vram_gb": 8.0}, {"vram_gb": 6.0}]), 14.0)
        self.assertEqual(mantissa.qwen4_vram_gib([{"vram_gb": 64.0, "unified_memory": True}]), 0.0)

    def test_ballast(self):
        """MANTISSA_BALLAST_MIB (a test: the engine holds that much VRAM) counts as a smaller card, from --env or the
        environment."""
        a = type("A", (), dict(env=["MANTISSA_BALLAST_MIB=2048"]))()
        self.assertEqual(mantissa.ballast_gib(a), 2.0)
        with patch.dict(os.environ, {"MANTISSA_BALLAST_MIB": "4096"}):
            self.assertEqual(mantissa.ballast_gib(type("A", (), dict(env=[]))()), 4.0)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MANTISSA_BALLAST_MIB", None)
            self.assertEqual(mantissa.ballast_gib(type("A", (), dict(env=[]))()), 0.0)

    def test_small_gpu(self):
        """A 6 GB card goes on; under QWEN4_MIN_VRAM_GIB (a 4 GB card, where the engine does not start) it stops."""
        with patch.object(mantissa, "fail", side_effect=SystemExit):
            mantissa.check_small_gpu(None, 6.0)
            mantissa.check_small_gpu(None, 0.0)                         # (unknown: not stopped)
            with self.assertRaises(SystemExit):
                mantissa.check_small_gpu(None, 3.96)

    def test_config(self):
        """A 6 GB card's config: --prefill auto and 900 MiB; a config before with the old default 1200 does not hold
        it there, a reserve set by hand is kept, --vram-reserve-mib on the command line wins."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        pack = d / "m" / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        A = lambda r=None: type("A", (), dict(port=None, env=[], host=None, api_key=None, vram_reserve_mib=r))()  # noqa: E731
        pc = {"gpus": [{"index": 0, "vram_gb": 6.0}]}

        def write(a):
            with patch.object(mantissa, "ROOT", d), patch.object(mantissa, "write_run_script", lambda *x: d / "run"), \
                    patch.object(mantissa, "ok"):
                p = mantissa.write_config_qwen(a, pc, {}, pack, d / "x.gguf", 32768, d, d / "m", None, Q4, d / "y.gguf")
            args = json.loads(p.read_text())["args"]
            return p, args[args.index("--prefill") + 1], args[args.index("--vram-reserve-mib") + 1]

        p, prefill, reserve = write(A())
        self.assertEqual((prefill, reserve), ("auto", "900"))
        c = json.loads(p.read_text())
        c["args"][c["args"].index("--vram-reserve-mib") + 1] = "1200"     # (an older setup's default)
        p.write_text(json.dumps(c))
        self.assertEqual(write(A())[2], "900")
        c["args"][c["args"].index("--vram-reserve-mib") + 1] = "1500"     # (set by hand)
        p.write_text(json.dumps(c))
        self.assertEqual(write(A())[2], "1500")
        self.assertEqual(write(A(700))[2], "700")


class OnThisPC(unittest.TestCase):
    def test_a_quant_already_here_is_seen_in_a_moment(self):
        """The choices' card marks a quant whose files are in the models folder at their published sizes (sparse files
        here: nothing is read, the sha256 is checked later)."""
        key = mantissa.QWEN_QUANTS[0]
        m = mantissa.qwen_entry(key)
        with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa, "configs", return_value=[]), \
                patch.object(mantissa.MI, "elsewhere", return_value=[]):
            models = Path(tmp)
            self.assertFalse(mantissa.qwen_on_pc(models, key))
            d = models / mantissa.QWEN_UNSLOTH[key][0]
            d.mkdir()
            for n in m["files"]:
                with open(d / n, "wb") as f:
                    f.truncate(m["files"][mantissa.hf_name(m, d / n)])
            self.assertTrue(mantissa.qwen_on_pc(models, key))
            with open(d / n, "r+b") as f:                  # (one cut short: not there)
                f.truncate(10)
            self.assertFalse(mantissa.qwen_on_pc(models, key))

    def test_every_quant_looked_for_at_once(self):
        """Step 5's search in the window: a quant's files anywhere under the folders searched, under their names, at
        their published sizes - its key and their folder; a quant with one file missing is not there."""
        key, two = mantissa.QWEN_QUANTS[0], mantissa.QWEN_QUANTS[1]
        a = types.SimpleNamespace(no_search=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(mantissa, "configs", return_value=[]), \
                patch.object(mantissa.MI, "elsewhere", return_value=[]), patch.object(mantissa, "say"):
            got = Path(tmp) / "Downloads" / "x"
            got.mkdir(parents=True)
            for k, cut in ((key, False), (two, True)):
                m = mantissa.qwen_entry(k)
                names = list(m["files"])
                for n in names[1:] if cut else names:     # (its first shard missing)
                    with open(got / n, "wb") as f:
                        f.truncate(m["files"][mantissa.hf_name(m, got / n)])
            have, where = mantissa.models_on_pc(a, Path(tmp) / "models", [key, two], False, roots=[Path(tmp)])
            self.assertEqual((have, where), ({key}, [got]))


class OtherQuants(unittest.TestCase):
    def test_the_quants_this_pc_has_are_offered(self):
        """Mantissa's window, step 5: the quant chosen is not on this PC but others are - use one of them, or download
        the one chosen; none - the user shows a folder (another quant there: offered too), or downloads."""
        q = list(mantissa.QWEN_QUANTS)
        a = types.SimpleNamespace(yes=False)
        seen = {}

        def choose(question, intro, options, default, yes, outro=()):
            seen.update(question=question, labels=[o[0] for o in options], default=default)
            return seen["pick"]

        def on_pc(found, shown=(), everywhere=()):
            def f(a, models, keys, inkling, roots=None, whole=False, parts=None):
                return (set(everywhere), [Path("/d")]) if whole else (set(shown), [Path("/x")]) if roots else \
                    (set(found), [Path("/m")])
            return f
        with patch.object(mantissa, "choose", choose):
            with patch.object(mantissa, "models_on_pc", on_pc({q[0], q[6]})):
                self.assertEqual(mantissa.window_find_quants(a, Path("/m"), q[0], 29), q[0])   # (the one chosen)
                seen["pick"] = 1
                self.assertEqual(mantissa.window_find_quants(a, Path("/m"), q[2], 29), q[6])
                self.assertEqual(len(seen["labels"]), 3)                   # (two found, and the download)
                self.assertTrue(seen["labels"][-1].startswith("Download "))
                seen["pick"] = 2
                self.assertEqual(mantissa.window_find_quants(a, Path("/m"), q[2], 29), q[2])
            ui = types.SimpleNamespace(locate=lambda question, intro, download, whole="": "/x")
            with patch.object(mantissa, "models_on_pc", on_pc(set(), {q[4]})), patch.object(mantissa.S, "UI", ui):
                seen["pick"] = 0
                self.assertEqual(mantissa.window_find_quants(a, Path("/m"), q[0], 29), q[4])
                self.assertEqual(a.search_roots, [Path("/m"), Path("/x")])
            ui = types.SimpleNamespace(locate=lambda question, intro, download, whole="": None)
            with patch.object(mantissa, "models_on_pc", on_pc(set())), patch.object(mantissa.S, "UI", ui):
                self.assertEqual(mantissa.window_find_quants(a, Path("/m"), q[0], 29), q[0])    # (downloaded)
            ui = types.SimpleNamespace(locate=lambda question, intro, download, whole="": True if whole else None)
            with patch.object(mantissa, "models_on_pc", on_pc(set(), everywhere={q[0]})), \
                    patch.object(mantissa.S, "UI", ui):                  # (Search the whole PC: found on a drive)
                self.assertEqual(mantissa.window_find_quants(a, Path("/m"), q[0], 29), q[0])
                self.assertEqual(a.search_roots, [Path("/m"), Path("/d")])


class SomeOfItHere(unittest.TestCase):
    """Some of the chosen quant's files on this PC, or a file the user shows: files of the published size, empty."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        for target, name, value in ((mantissa.MI, "elsewhere", lambda *a, **k: []), (mantissa, "configs", lambda: []),
                                    (mantissa.MI, "common_places", lambda *a, **k: [("Downloads", [self.d / "Downloads"])])):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def put(self, folder: str, key: str, n: int) -> Path:
        name, size = list(mantissa.qwen_entry(key)["files"].items())[n]
        p = self.d / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(size)
        return p

    def ask(self, quant: str, *answers) -> tuple:
        asked = []

        class UI:
            in_window, search_stop = True, threading.Event()
            say = ok = warn = searching = progress = lambda self, *a: True

            def locate(self, question, intro, download, whole="", there=None):
                asked.append((question, intro[0], download, there))
                return answers[len(asked) - 1]
        a = types.SimpleNamespace(yes=False, no_search=False)
        with patch.object(mantissa.S, "UI", UI()):
            got = mantissa.window_find_quants(a, self.d / "models", quant, 27.1)
        return got, a.search_roots, asked

    def test_only_the_missing_file_is_downloaded(self):
        first = self.put("Downloads", GSQ, 0)
        got, roots, asked = self.ask(GSQ, "")
        self.assertEqual((got, roots), (GSQ, [first.parent]))              # (step 5 finds the first file there)
        question, intro, download, _ = asked[0]
        self.assertEqual((question, download), ("The model is only partly on this PC", "Download the rest (12 GB)"))
        self.assertTrue(intro.startswith(f"{first.name} is in {first.parent}. Download the rest"), intro)

    def test_the_file_shown_is_the_model_set_up_and_no_other(self):
        """The folder has the chosen quant and other files: a file of another model is never taken for it."""
        self.put("messy", GSQ, 0), self.put("messy", GSQ, 1)
        other = self.d / "messy" / "someone-else.gguf"
        other.write_bytes(b"GGUF")
        got, roots, asked = self.ask(GSQ, str(other), "")
        self.assertEqual((len(asked), roots), (2, []))
        self.assertIn("someone-else.gguf is ", asked[1][1])
        got, roots, asked = self.ask(GSQ, str(self.d / "messy" / list(mantissa.qwen_entry(GSQ)["files"])[0]))
        self.assertEqual((got, roots), (GSQ, [self.d / "messy"]))

    def test_the_card_knows_what_is_in_downloads(self):
        near = lambda: mantissa.MI.handy(self.d)            # noqa: E731
        with patch.object(mantissa.MI, "common_places", lambda *a, **k: [
                ("Downloads", [self.d / "Downloads"]), ("Desktop", []), ("Documents", [])]):
            self.put("Downloads/qwen", GSQ, 0)
            self.assertAlmostEqual(mantissa.qwen_gb_here(self.d / "models", GSQ, near()), 15.54, 2)
            self.assertFalse(mantissa.qwen_on_pc(self.d / "models", GSQ, near()))
            self.put("Downloads", GSQ, 1)
            self.assertTrue(mantissa.qwen_on_pc(self.d / "models", GSQ, near()))
            self.assertFalse(mantissa.qwen_on_pc(self.d / "models", GSQ))    # (the step's own check, as before)


class DownloadTrouble(unittest.TestCase):
    """What a download that gets no bytes says on its line."""

    def test_what_stops_it(self):
        t = mantissa.download_trouble
        self.assertEqual(t([], 2), "")
        no = "Hugging Face doesn't answer, check the connection"
        self.assertEqual(t(["curl: (6) Could not resolve host: huggingface.co"], 0), no)
        self.assertEqual(t([], mantissa.DL_QUIET), no)
        self.assertEqual(t(["curl: (22) The requested URL returned error: 429"], 0), "Hugging Face is busy, trying again")
        self.assertEqual(t(["curl: (22) The requested URL returned error: 503"], 0),
                         "Hugging Face answers with error 503, trying again")
        self.assertEqual(t(["curl: (23) Failure writing output to destination"], 0), "the file can't be written, check the disk")


class Contexts(unittest.TestCase):
    """The context's menu: up to 1M (Qwen4-35B-A3B's own), each size with the memory its KV cache takes on this card,
    the one for the VRAM recommended."""

    def test_menu(self):
        seen = {}

        def choose(question, intro, options, default, yes, outro=()):
            seen["options"], seen["default"] = options, default
            return len(options) - 1

        a = type("A", (), dict(context=None, yes=False))()
        with patch.object(mantissa, "choose", choose):
            got = mantissa.choose_context(a, None, mantissa.QWEN4_CONTEXTS, 65536,
                                          lambda c: mantissa.qwen4_kv_text(c, 8.0))
        self.assertEqual(got, 1048576)
        labels = [o[0] for o in seen["options"]]
        self.assertEqual(labels[-3:], ["256K tokens", "512K tokens", "1M tokens"])
        self.assertEqual([o[1] for o in seen["options"]], [None, None, "recommended", None, None, None, None])
        self.assertEqual(seen["default"], 2)
        self.assertEqual(seen["options"][2][2], "0.4 GB of VRAM for its memory")              # (4-bit, all in VRAM)
        self.assertRegex(seen["options"][-1][2], r"^0\.\d GB of VRAM \+ 1\d\.\d GB of RAM for its memory$")
        a.context = 4096                                                                     # (--context: not asked)
        self.assertEqual(mantissa.choose_context(a, None), 4096)


class TierBench(unittest.TestCase):
    def test_tier_config(self):
        """tools/tier_bench.py: an 8 GB card's config acting as a 6 and a 4 GB one - the tier's settings, the KV for
        that card and the ballast that holds the rest; as itself, the config as it is (an old ballast dropped)."""
        import tier_bench
        cfg = {"args": ["--native", "x", "--max-context", "65536", "--vram-reserve-mib", "1200", "--prefill", "2048",
                        "--kv", "int8", "--kv-resident", "20480"], "env": {"MANTISSA_BALLAST_MIB": "512", "A": "1"}}
        six = tier_bench.tier_config(cfg, 5.96, 7.96)
        a = six["args"]
        val = lambda k: a[a.index(k) + 1] if k in a[:-1] else None  # noqa: E731
        t = mantissa.qwen4_tier(5.96)
        kv, resident = mantissa.qwen4_kv(t["context"], 5.96)
        self.assertEqual((val("--max-context"), val("--vram-reserve-mib"), val("--prefill"), val("--kv")),
                         (str(t["context"]), str(t["reserve_mib"]), t["prefill"], kv))
        self.assertEqual(val("--kv-resident"), str(resident) if resident else None)
        self.assertEqual(a.count("--max-context"), 1)
        self.assertEqual(six["env"], {"A": "1", "MANTISSA_BALLAST_MIB": "2048"})
        same = tier_bench.tier_config(cfg, 7.96, 7.96)
        self.assertEqual(same["args"], cfg["args"])
        self.assertEqual(same["env"], {"A": "1"})
        self.assertEqual(cfg["env"]["MANTISSA_BALLAST_MIB"], "512")     # (the installed config untouched)


if __name__ == "__main__":
    unittest.main()

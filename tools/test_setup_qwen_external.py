"""Anyone else's Qwen4-35B-A3B files (mantissa.py qwen_external, qwen_local): a fine-tune's or someone's own quant from
another Hugging Face repository, or a GGUF on this PC - its header checked first (the n-gram table's, the head's and the
token embedding's types too), its manifest written beside the listed ones, named after who made it.  No network: the
repository is tools/hf_quant.py faked, the GGUF on this PC a header written here.

    python -m unittest tools.test_setup_qwen_external
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402
import gguf_inspect as GI  # noqa: E402
import hf_quant as H  # noqa: E402
from test_gguf_inspect import TYPE, header, qwen4exp  # noqa: E402

HERETIC = "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF"
FILES = {"IQ4_XS": 33578446560, "Q4_K_S": 34703928960, "SMX4_L": 41191042688}
TYPE.update({"Q5_0": 6, "IQ4_NL": 20, "Q2_K": 10, "Q4_0": 2})


def qwen_file(ple="Q8_0", head="Q6_K", arch="qwen4exp"):
    """A one-file Qwen4-35B-A3B GGUF's header: the model's tensors, its n-gram table among them."""
    meta, t = qwen4exp()
    meta = {**meta, "general.architecture": arch}
    t = [(n, s, head if n == "output.weight" else ty) for n, s, ty in t]
    if ple:
        t.append(("per_layer_token_embd.weight", [128, 4096], ple))
    return header(meta, t)


def fake_hf(check: dict | None = None, gated=False, token=None):
    """tools/hf_quant.py as Hugging Face would answer for synthetic0x's repository: one file a quant."""
    hf = types.ModuleType("hf_quant")
    hf.commit = lambda repo, revision="main", opener=None: "beef"
    hf.tree = lambda repo, sha, opener=None: [{"path": f"Qwen4-35B-A3B-Heretic-{q}.gguf", "size": b, "sha256": q.lower() * 4}
                                              for q, b in FILES.items()]
    hf.quants = lambda tree, repo=None: {H.quant_of(f["path"]): [f] for f in tree}

    def manifest(repo, quant, revision="main", opener=None, look=True):
        name = f"Qwen4-35B-A3B-Heretic-{quant}.gguf"
        return {"repo": repo, "revision": "beef", "folder": "", "files": {name: [FILES[quant], quant.lower() * 4]},
                "memory_gb": round(FILES[quant] / 1e9), "experts_gib": 16.1,
                "check": {"ok": True, "problems": [], "architecture": "qwen4exp", "ple_file": name,
                          "types": {"IQ4_XS": 120}, "named_types": {"per_layer_token_embd.weight": "Q8_0"},
                          **(check or {})}}
    hf.manifest = manifest
    hf.check_local = H.check_local
    hf.gated = lambda repo, opener=None: gated
    hf.token = lambda: token
    return hf


class Inspector(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def report(self, **kw):
        p = self.d / "m.gguf"
        p.write_bytes(qwen_file(**kw))
        return H.check_local(p)

    def test_a_publisher_own_mix_is_a_quant(self):
        self.assertEqual(H.quant_of("Qwen4-35B-A3B-Heretic-SMX4_L.gguf"), "SMX4_L")
        self.assertEqual(H.quant_of("Qwen4-35B-A3B-Heretic-SMX3_XL.gguf"), "SMX3_XL")
        self.assertEqual(H.quant_of("Qwen4-35B-A3B-Heretic-IQ4_XS.gguf"), "IQ4_XS")
        self.assertIsNone(H.quant_of("imatrix-Qwen4-35B-A3B-Heretic.gguf"))
        self.assertIsNone(H.quant_of("Qwen4-35B-A3B.gguf"))

    def test_the_table_in_the_same_file_is_found(self):
        c = self.report()
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual(c["ple_file"], "m.gguf")
        self.assertEqual(c["named_types"]["per_layer_token_embd.weight"], "Q8_0")

    def test_a_table_the_engine_cannot_read_is_refused(self):
        c = self.report(ple="Q4_K")
        self.assertFalse(c["ok"])
        self.assertIn("the n-gram table (per_layer_token_embd.weight) is Q4_K", " ".join(c["problems"]))
        for ple in ("IQ4_NL", "Q5_0", "Q8_0", "BF16"):
            self.assertTrue(self.report(ple=ple)["ok"], ple)

    def test_a_head_the_engine_cannot_read_is_refused(self):
        TYPE.setdefault("TQ2_0", 35)
        self.assertIn("the output head (output.weight) is TQ2_0", " ".join(self.report(head="TQ2_0")["problems"]))
        self.assertTrue(self.report(head="Q2_K")["ok"])

    def test_no_table(self):
        self.assertIsNone(self.report(ple=None)["ple_file"])

    def test_llama_cpp_low_quants_table_reads(self):
        # (Heretic's IQ1_M ... Q3_K_L keep the table in Q4_0: the reader decodes it since tests/ple_types_test.cpp)
        for ple in ("Q4_0", "Q4_1"):
            TYPE.setdefault("Q4_1", 3)
            self.assertTrue(self.report(ple=ple)["ok"], ple)

    def test_anyone_elses_names(self):
        orca = "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
        files = [{"path": p, "size": b, "sha256": "x"} for p, b in (
            ("Qwen4-35B-A3B-abliterated-Mix-33G.gguf", 33), ("Qwen4-35B-A3B-abliterated-Mix-31G.gguf", 31),
            ("imatrix-Qwen4-35B-A3B-abliterated.gguf", 1), ("mmproj-BF16.gguf", 1))]
        self.assertEqual(list(H.quants(files, orca)), ["Mix-31G", "Mix-33G"])
        self.assertEqual(list(H.quants(files)), [])                    # (unsloth's way: a quant's name only)
        self.assertEqual(list(H.quants(files, Q.QWEN4_HF_REPO)), [])
        self.assertEqual(H.loose_quant("my-model.gguf", "me/whatever"), "my-model")
        self.assertEqual(H.loose_quant("Qwen4-35B-A3B-Heretic-IQ4_XS.gguf", HERETIC), "IQ4_XS")

    def test_the_token_goes_to_hugging_face_only(self):
        import urllib.request
        with patch.dict("os.environ", {"HF_TOKEN": "hf_x"}), patch.object(urllib.request, "urlopen") as op:
            for url in ("https://huggingface.co/api/models/a/b", "https://cdn-lfs.hf.co/x"):
                req = urllib.request.Request(url)
                H.urlopen(req)
                self.assertEqual(req.unredirected_hdrs.get("Authorization"),
                                 "Bearer hf_x" if "//huggingface.co/" in url else None)
                self.assertNotIn("Authorization", req.headers)          # (never carried on to a redirect)


class Names(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(Q.qwen4_hf_key("IQ4_XS", HERETIC), "qwen4-35b-hf-synthetic0x-heretic-iq4_xs")
        self.assertEqual(Q.qwen4_hf_key("IQ3_XXS", "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"),
                         "qwen4-35b-hf-orcarouter-abliterated-iq3_xxs")
        self.assertEqual(Q.qwen4_hf_key("UD-Q6_K", Q.QWEN4_HF_REPO), "qwen4-35b-hf-ud-q6_k")   # (unsloth's: as before)
        self.assertEqual(Q.qwen4_hf_key("UD-Q6_K"), "qwen4-35b-hf-ud-q6_k")
        self.assertEqual(Q.qwen4_local_key("Qwen4-35B-A3B-MyMix-Q4_K_M-00001-of-00002.gguf"),
                         "qwen4-35b-local-mymix-q4_k_m")
        self.assertEqual(Q.repo_model("someone/my-quants"), "my-quants")

    def test_a_repository_as_typed(self):
        for typed in (HERETIC, f"https://huggingface.co/{HERETIC}", f"https://huggingface.co/{HERETIC}/tree/main",
                      f"hf.co/{HERETIC}", f"hf:{HERETIC}"):
            self.assertEqual(mantissa.hf_repo_of(typed), HERETIC, typed)
        with patch.object(mantissa, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            mantissa.hf_repo_of("not a repository")
        self.assertIn("not a Hugging Face repository", fail.call_args[0][0])


class Setup(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "tools" / "qwen").mkdir(parents=True)
        shutil.copy(mantissa.QWEN_UNSLOTH[Q.QWEN4][1], self.d / "tools" / "qwen")
        for table in (Q.QWEN4_QUANTS, Q.OTHERS, Q.QWEN4_MAKERS, Q.QWEN4_FOLDERS, Q.QWEN4_MODELS, mantissa.QWEN_UNSLOTH):
            self.addCleanup(lambda t=table, c=dict(table): (t.clear(), t.update(c)))
        ext, nr, qq = set(Q.QWEN4_EXTERNAL), Q.QWEN4_NOT_RECOMMENDED, mantissa.QWEN_QUANTS
        self.addCleanup(lambda: (Q.QWEN4_EXTERNAL.clear(), Q.QWEN4_EXTERNAL.update(ext)))
        self.addCleanup(lambda: setattr(Q, "QWEN4_NOT_RECOMMENDED", nr))
        self.addCleanup(lambda: (setattr(mantissa, "QWEN_QUANTS", qq), setattr(mantissa, "QWEN_KEYS", qq)))
        self.warned = []
        for p in (patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "say"), patch.object(mantissa, "ok"),
                  patch.object(mantissa, "warn", side_effect=self.warned.append)):
            p.start()
            self.addCleanup(p.stop)

    def test_another_repository_by_flags(self):
        a = types.SimpleNamespace(qwen_quant="iq4_xs", qwen_repo=f"https://huggingface.co/{HERETIC}", qwen_gguf=None,
                                  yes=False)
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}):
            key = mantissa.choose_qwen_quant(a, {})
        self.assertEqual(key, "qwen4-35b-hf-synthetic0x-heretic-iq4_xs")
        self.assertEqual(self.warned, [mantissa.EXTERNAL_NOTE])            # (the disclaimer, before the download)
        path = self.d / "tools" / "qwen" / "download_qwen4_35b_hf-synthetic0x-heretic-iq4_xs.json"
        man = json.loads(path.read_text())
        self.assertEqual((man["key"], man["external"], man["publisher"], man["variant"], man["repo"], man["folder"]),
                         (key, True, "synthetic0x", "Heretic", HERETIC, ""))
        self.assertEqual(man["ngram"], "Qwen4-35B-A3B-Heretic-IQ4_XS.gguf")  # (the table in the model's one file)
        self.assertEqual(man["vision"]["repo"], Q.QWEN4_HF_REPO)          # (unsloth's vision tower)
        # a quant of the setup's now, named after who made it, never recommended, its own folder
        self.assertEqual(Q.shown("qwen", key), "Qwen4-35B-A3B · synthetic0x Heretic IQ4_XS")
        self.assertEqual(Q.qwen4_maker(key), "synthetic0x")
        self.assertIn(key, Q.QWEN4_NOT_RECOMMENDED)
        self.assertEqual(mantissa.QWEN_UNSLOTH[key][0], "Qwen4-35B-A3B-synthetic0x-Heretic-IQ4_XS")
        self.assertEqual(Q.resolve(key), ("qwen", key))
        self.assertIsNone(Q.resolve("qwen4-35b-iq4_xs-heretic"))
        e = mantissa.qwen_entry(key)
        self.assertTrue(e["external"])
        self.assertEqual((e["publisher"], e["ngram"]), ("synthetic0x", man["ngram"]))
        self.assertTrue(mantissa.file_url(e, man["ngram"]).endswith(f"/{HERETIC}/resolve/beef/{man['ngram']}"))
        # "IQ4_XS" alone still names unsloth's UD-IQ4_XS
        self.assertEqual(Q.resolve("qwen4-35b-iq4_xs"), ("qwen", "qwen4-35b-iq4_xs"))
        # read again by a later run
        for t in (Q.QWEN4_QUANTS, Q.OTHERS):
            t.pop(key if t is Q.QWEN4_QUANTS else ("qwen", key))
        self.assertEqual(Q.qwen4_hf_register(path.parent), [key])
        self.assertEqual(Q.OTHERS[("qwen", key)], "synthetic0x Heretic IQ4_XS")

    def test_another_model_of_the_engine_is_its_own_model(self):
        """Qwen3.8-Flash-Next from ISTA-DASLab's repository: the same architecture as Qwen4-35B-A3B, another model (48
        layers of 512 experts) - its manifest says so, and the setup gives it a config, a name, an expert profile and
        no image encoder of its own, never Qwen4's."""
        repo, name = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS.gguf"
        hf = fake_hf({"layers": 48, "experts": 512, "basename": "Qwen3.8-Flash-Next", "context_trained": 262144})
        hf.tree = lambda r, sha, opener=None: [{"path": name, "size": 68000, "sha256": "f" * 64}]
        made = hf.manifest
        hf.manifest = lambda r, quant, revision="main", opener=None, look=True: {
            **made(r, "IQ4_XS"), "files": {name: [68000, "f" * 64]},
            "check": {**made(r, "IQ4_XS")["check"], "ple_file": name}}
        with patch.dict(sys.modules, {"hf_quant": hf}):
            key = mantissa.qwen_external(repo, "IQ2_XS")
        self.assertEqual(key, "qwen4-35b-hf-ista-daslab-qwen3.8-flash-next-gsq-rco-iq2_xs")
        man = json.loads((self.d / "tools" / "qwen" / Q.qwen4_manifest_name(key)).read_text())
        self.assertEqual((man["model"], man["name"], man["vision"], man["shape"], man["context_trained"]),
                         ("Qwen3.8-Flash-Next", "ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS", None,
                          {"layers": 48, "experts": 512}, 262144))
        self.assertEqual((Q.qwen_model(key), Q.qwen_model_id(key), Q.config_stem("qwen", key)),
                         ("Qwen3.8-Flash-Next", "qwen3.8-flash-next", "mantissa-qwen3.8-flash-next"))
        self.assertEqual(Q.OTHERS[("qwen", key)], "ISTA-DASLab GSQ-RCO IQ2_XS")   # (its quant, the model's name apart)
        self.assertEqual(mantissa.QWEN_UNSLOTH[key][0::2], ("ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS",
                                                            "qwen3.8-flash-next"))
        self.assertEqual(mantissa.profile_dims(key), (48, 512))
        self.assertEqual(mantissa.profile_dims(Q.QWEN4), (40, 256))
        self.assertEqual((Q.config_stem("qwen", Q.QWEN4), Q.qwen_model_id(Q.QWEN4)),
                         ("mantissa-qwen4-35b", "qwen4-35b-a3b"))
        # set up before as a quant of Qwen4 (2.0.3): the same key keeps its folder, the files there
        Q.QWEN4_FOLDERS[key] = "Qwen4-35B-A3B-ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS"
        with patch.dict(sys.modules, {"hf_quant": hf}):
            mantissa.qwen_external(repo, "IQ2_XS")
        self.assertEqual(mantissa.QWEN_UNSLOTH[key][0], "Qwen4-35B-A3B-ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS")
        self.assertEqual(Q.qwen_model_of({"layers": 40, "experts": 256, "basename": "Qwen4-35B-A3B"}), Q.QWEN4_NAME)
        self.assertEqual(Q.qwen_model_of({}), Q.QWEN4_NAME)                # (a header that does not say: as before)

    def test_another_repository_asks_its_quant(self):
        asked = []

        def choose(question, intro, options, default, yes, outro=()):
            asked.append([o[0] for o in options])
            return [o[0] for o in options].index("SMX4_L  41.2 GB")

        a = types.SimpleNamespace(qwen_quant=None, qwen_repo=HERETIC, qwen_gguf=None, yes=False)
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), patch.object(mantissa, "choose", choose):
            self.assertEqual(mantissa.choose_qwen_quant(a, {}, 32.0, 8.0), "qwen4-35b-hf-synthetic0x-heretic-smx4_l")
        self.assertEqual(asked, [["IQ4_XS  33.6 GB", "Q4_K_S  34.7 GB", "SMX4_L  41.2 GB"]])

    def test_refused_before_the_download(self):
        cases = ((fake_hf({"ok": False, "problems": ["the Qwen4 engine refuses it: the n-gram table ... is Q4_K"]}),
                  "is Q4_K"),
                 (fake_hf({"ple_file": None}), "n-gram table (per_layer_token_embd.weight) is in none of its files"),
                 (fake_hf({"architecture": "gemma4"}), "it is not Qwen4-35B-A3B"))
        for hf, said in cases:
            with self.subTest(said=said), patch.dict(sys.modules, {"hf_quant": hf}), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
                mantissa.qwen_external(HERETIC, "IQ4_XS")
            self.assertIn(said, fail.call_args[0][0])
        self.assertEqual(self.warned, [])
        self.assertEqual([p.name for p in (self.d / "tools" / "qwen").glob("*_hf-*")], [])

    def test_a_gated_repository(self):
        with patch.dict(sys.modules, {"hf_quant": fake_hf(gated=True)}), \
                patch.object(mantissa, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            mantissa.qwen_external(HERETIC, "IQ4_XS")
        self.assertIn("is gated", fail.call_args[0][0])
        self.assertIn("HF_TOKEN", fail.call_args[0][1])
        with patch.dict(sys.modules, {"hf_quant": fake_hf(gated=True, token="hf_x")}):
            key = mantissa.qwen_external(HERETIC, "IQ4_XS")
        self.assertTrue(mantissa.qwen_entry(key)["gated"])                # (the download sends the token too)

    def test_a_gguf_on_this_pc(self):
        folder = self.d / "my models"
        folder.mkdir()
        body = qwen_file(ple="IQ4_NL")
        f = folder / "Qwen4-35B-A3B-MyMix-Q4_K_M.gguf"
        f.write_bytes(body)
        a = types.SimpleNamespace(qwen_quant=None, qwen_repo=None, qwen_gguf=str(f), yes=False)
        key = mantissa.choose_qwen_quant(a, {}, 32.0, 8.0)
        self.assertEqual(key, "qwen4-35b-local-mymix-q4_k_m")
        self.assertEqual(self.warned, [mantissa.EXTERNAL_NOTE])
        man = json.loads((self.d / "tools" / "qwen" / "download_qwen4_35b_local-mymix-q4_k_m.json").read_text())
        self.assertEqual(man["files"], {f.name: [len(body), hashlib.sha256(body).hexdigest()]})
        self.assertEqual((man["local"], man["ngram"], man["quant"]), (str(folder.resolve()), f.name, "MyMix-Q4_K_M"))
        self.assertEqual(Q.shown("qwen", key), "tiny qwen4exp · local MyMix-Q4_K_M")
        # used where it is: the pack beside it, its sha256 not read again
        a = types.SimpleNamespace(model_dir=None)
        self.assertEqual(mantissa.qwen_dir(a, self.d / "models", {}, key), folder.resolve())
        self.assertTrue(mantissa.sha256_checked(folder.resolve() / f.name, man["files"][f.name][1]))
        e = mantissa.qwen_entry(key)
        self.assertIsNone(mantissa.file_incomplete(e, folder.resolve() / f.name))

    def test_a_gguf_on_this_pc_refused(self):
        f = self.d / "Qwen4-35B-A3B-Bad-Q4_K_M.gguf"
        f.write_bytes(qwen_file(ple="Q4_K"))
        with patch.object(mantissa, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            mantissa.qwen_local(str(f))
        self.assertIn("is Q4_K", fail.call_args[0][0])
        with patch.object(mantissa, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            mantissa.qwen_local(str(self.d / "nothing.gguf"))
        self.assertIn("no such file", fail.call_args[0][0])

    def test_the_menu_offers_anyone_elses_in_a_terminal(self):
        seen = []

        def choose(question, intro, options, default, yes, outro=()):
            seen.append([o[0] for o in options])
            return len(options) - 1

        a = types.SimpleNamespace(qwen_quant=None, qwen_repo=None, qwen_gguf=None, yes=False)
        tty = types.SimpleNamespace(isatty=lambda: True)
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), patch.object(mantissa, "choose", choose), \
                patch.object(mantissa.sys, "stdin", tty), patch("builtins.input", side_effect=[HERETIC]):
            mantissa.choose_qwen_quant(a, {}, 32.0, 8.0)
        self.assertEqual(seen[0][-2:], ["Another file ...", "A file of anyone else's ..."])
        with patch.object(mantissa.sys, "stdin", types.SimpleNamespace(isatty=lambda: False)), \
                patch.object(mantissa, "choose", side_effect=lambda q, i, o, d, y, outro=(): seen.append([x[0] for x in o]) or 0):
            mantissa.choose_qwen_quant(a, {}, 32.0, 8.0)
        self.assertEqual(seen[-1][-1], "Another file ...")                 # (the setup's window: no line to type)


if __name__ == "__main__":
    unittest.main()

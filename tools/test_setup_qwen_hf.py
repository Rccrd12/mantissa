"""Any other of unsloth's Qwen4-35B-A3B files than the listed ones (mantissa.py qwen_another): read from Hugging Face,
its header checked first, its manifest written beside the listed ones and added to the setup's quants.  No network:
tools/hf_quant.py is a fake that answers as Hugging Face would."""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402

TABLE_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"   # (the listed quants' n-gram table)
SIZES = {"UD-Q3_K_M": (11876524128, 11520258240), "UD-Q6_K": (29186981984, 21760487616),
         "UD-Q4_K_S": (22655508576, 11520258240)}


def fake_hf(check_ok=True, one_file=False, calls=None, problem="no GPU expert kernel for IQ1_S"):
    """tools/hf_quant.py as Hugging Face would answer it for unsloth/Qwen4-35B-A3B-GGUF (no network)."""
    hf = types.ModuleType("hf_quant")

    def files(q):
        a, b = SIZES[q]
        if one_file:
            return {f"Qwen4-35B-A3B-{q}.gguf": [a + b, "aa" * 32]}
        return {f"Qwen4-35B-A3B-{q}-00001-of-00002.gguf": [a, "11" * 32],
                f"Qwen4-35B-A3B-{q}-00002-of-00002.gguf": [b, TABLE_SHA if b == 11520258240 else "22" * 32]}

    hf.commit = lambda repo, revision="main", opener=None: "c0ffee"
    hf.tree = lambda repo, sha, opener=None: [{"path": f"{q}/{n}", "size": v[0], "sha256": v[1]}
                                              for q in SIZES for n, v in files(q).items()]
    hf.quants = lambda tree, repo=None: {q: [f for f in tree if f["path"].startswith(q + "/")]
                              for q in sorted(SIZES, key=lambda q: sum(SIZES[q]))}

    def manifest(repo, quant, revision="main", opener=None, look=True):
        (calls if calls is not None else []).append((repo, quant, look))
        fs = files(quant)
        m = {"repo": repo, "revision": "c0ffee", "folder": "" if one_file else quant, "files": fs,
             "memory_gb": round(sum(v[0] for v in fs.values()) / 1e9), "experts_gib": 24.6}
        if look:
            m["check"] = {"ok": check_ok, "problems": [] if check_ok else [problem], "types": {"Q6_K": 80, "Q8_0": 40}}
        return m
    hf.manifest = manifest
    return hf


class AnotherQwen(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "tools" / "qwen").mkdir(parents=True)
        # (the quants' tables as they were: whatever a test registers is taken out again)
        for table in (Q.QWEN4_QUANTS, Q.OTHERS, mantissa.QWEN_UNSLOTH):
            self.addCleanup(lambda t=table, c=dict(table): (t.clear(), t.update(c)))
        nr, qq = Q.QWEN4_NOT_RECOMMENDED, mantissa.QWEN_QUANTS
        self.addCleanup(lambda: setattr(Q, "QWEN4_NOT_RECOMMENDED", nr))
        self.addCleanup(lambda: (setattr(mantissa, "QWEN_QUANTS", qq), setattr(mantissa, "QWEN_KEYS", qq)))
        for p in (patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "say"), patch.object(mantissa, "ok")):
            p.start()
            self.addCleanup(p.stop)

    def test_by_flag(self):
        calls = []
        with patch.dict(sys.modules, {"hf_quant": fake_hf(calls=calls)}):
            key = mantissa.choose_qwen_quant(types.SimpleNamespace(qwen_quant="q6_k", yes=False), {})
        self.assertEqual(key, "qwen4-35b-hf-ud-q6_k")
        self.assertEqual(calls, [("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q6_K", True)])
        path = self.d / "tools" / "qwen" / "download_qwen4_35b_hf-ud-q6_k.json"
        man = json.loads(path.read_text())
        self.assertEqual((man["quant"], man["revision"], man["folder"], man["ngram"]),
                         ("UD-Q6_K", "c0ffee", "UD-Q6_K", "Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf"))   # (the last)
        self.assertEqual(man["vision"]["files"], {"mmproj-F16.gguf": [899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b"
                                                                      "00050c1f3e78b3793be77ac6"]})
        self.assertIn("not tried by Mantissa", man["about"])
        # a quant of the setup's now: its folder, its download form, never recommended
        self.assertEqual(mantissa.QWEN_UNSLOTH[key][:2], ("Qwen4-35B-A3B-UD-Q6_K", path))
        self.assertIn(key, mantissa.QWEN_QUANTS)
        self.assertIn(key, Q.QWEN4_NOT_RECOMMENDED)
        e = mantissa.qwen_entry(key)
        self.assertEqual((round(e["download_gb"], 1), e["sha256"][man["ngram"]], e["experts_gib"]), (50.9, "22" * 32, 24.6))
        self.assertEqual(Q.shown("qwen", key), "Qwen4-35B-A3B · unsloth UD-Q6_K")
        self.assertEqual(Q.resolve("qwen4-35b-q6_k"), ("qwen", key))
        # read again by a later run (mantissa_quants at import): the same key, nothing asked of Hugging Face
        Q.QWEN4_QUANTS.pop(key)
        self.assertEqual(Q.qwen4_hf_register(path.parent), [key])

    def test_the_listed_table_found_by_its_sha256(self):
        with patch.dict(sys.modules, {"hf_quant": fake_hf()}):
            key = mantissa.qwen_quant_key("Q3_K_M")
        self.assertEqual(json.loads(mantissa.QWEN_UNSLOTH[key][1].read_text())["ngram"],
                         "Qwen4-35B-A3B-UD-Q3_K_M-00002-of-00002.gguf")

    def test_a_listed_one_by_its_name(self):
        calls = []
        with patch.dict(sys.modules, {"hf_quant": fake_hf(calls=calls)}):
            self.assertEqual(mantissa.qwen_quant_key("UD-IQ4_XS"), "qwen4-35b-iq4_xs")
            self.assertEqual(mantissa.qwen_quant_key("q4_k_s"), "qwen4-35b")
            self.assertEqual(mantissa.qwen_quant_key("qwen4-35b-iq4_xs"), "qwen4-35b-iq4_xs")
        self.assertEqual(calls, [])                     # (Hugging Face not asked)

    def test_refused(self):
        for hf, said in ((fake_hf(check_ok=False), "no GPU expert kernel for IQ1_S"),
                         (fake_hf(one_file=True), "is one file"), (fake_hf(), "has no file")):
            with self.subTest(said=said), patch.dict(sys.modules, {"hf_quant": hf}), \
                    patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
                with self.assertRaises(SystemExit):
                    mantissa.qwen_quant_key("UD-Q6_K" if said != "has no file" else "TQ1_0")
                self.assertIn(said, fail.call_args[0][0])
        self.assertEqual(list((self.d / "tools" / "qwen").iterdir()), [])

    def test_from_the_menu(self):
        asked = []

        def choose(question, intro, options, default, yes, outro=()):
            asked.append((question, [o[0] for o in options]))
            return len(options) - 1 if question == "Which quant?" else 1      # Another file ..., then UD-Q6_K

        with patch.dict(sys.modules, {"hf_quant": fake_hf()}), patch.object(mantissa, "choose", choose):
            key = mantissa.choose_qwen_quant(types.SimpleNamespace(qwen_quant=None, yes=False), {}, 32.0, 8.0)
        self.assertEqual(key, "qwen4-35b-hf-ud-q6_k")
        self.assertEqual(asked[0][1][-1], "Another file ...")
        self.assertEqual(asked[1], ("Which other file?", ["UD-Q3_K_M  23.4 GB", "UD-Q6_K  51.0 GB"]))   # (not the listed)

    def test_by_model_id(self):
        a = types.SimpleNamespace(model="qwen4-35b-a3b-ud-q6_k", qwen_quant=None, family=None)
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.qwen_quant, "UD-Q6_K")
        a = types.SimpleNamespace(model="qwen4-35b-iq4_xs", qwen_quant=None, family=None)
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.qwen_quant, "qwen4-35b-iq4_xs")

    def test_a_manifest_not_named_for_its_quant_is_left_out(self):
        (self.d / "tools" / "qwen" / "download_qwen4_35b_hf-ud-q6_k.json").write_text(json.dumps(
            {"quant": "UD-Q8_0", "files": {"a.gguf": [1, "x"]}}))
        self.assertEqual(Q.qwen4_hf_register(self.d / "tools" / "qwen"), [])


if __name__ == "__main__":
    unittest.main()

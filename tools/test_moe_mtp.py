"""tools/moe_mtp.py: which GGUFs carry an MTP layer, which one is another model's, and the checked downloads.

    python -m unittest tools.test_moe_mtp
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import model_add as MA  # noqa: E402
import moe_mtp as T  # noqa: E402
from test_model_add import whole  # noqa: E402


def glm(name="Glm-4.7-Flash", base="GLM 4.7 Flash", layers=47, embd=2048, blocks=None, nextn=False, **more):
    """GLM-4.7-Flash's header as unsloth's quants write it, or with its MTP layer."""
    a = "deepseek2."
    meta = {"general.architecture": "deepseek2", "general.name": name, "general.base_model.count": 1,
            "general.base_model.0.name": base, a + "block_count": layers + nextn, a + "embedding_length": embd,
            a + "expert_count": 64, **({a + "nextn_predict_layers": 1} if nextn else {}), **more}
    t = [("token_embd.weight", [embd, 1000], "Q8_0")]
    for i in blocks if blocks is not None else range(layers + nextn):
        t += [(f"blk.{i}.attn_q_a.weight", [embd, 768], "Q8_0")]
        if nextn and i == layers:
            t += [(f"blk.{i}.nextn.eh_proj.weight", [2 * embd, embd], "Q8_0")]
    return meta, t


class MoeMtp(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def look(self, *a, name="m.gguf", **kw):
        return T.look(whole(self.d / name, *glm(*a, **kw)))

    def test_a_model_with_its_own_and_the_layer_alone(self):
        plain, own = self.look(), self.look(nextn=True)
        layer = self.look(name="mtp.gguf", nextn=True, blocks=[47])
        self.assertEqual([m["mtp"] for m in (plain, own, layer)], [None, 47, 47])
        self.assertEqual([m["layers"] for m in (plain, own, layer)], [47, 47, 47])
        self.assertEqual([T.alone(m) for m in (plain, own, layer)], [False, False, True])
        self.assertTrue(T.goes_with(plain, layer))
        self.assertFalse(T.goes_with(plain, own))
        self.assertFalse(T.goes_with(self.look(layers=46), layer))
        self.assertIsNone(T.look(self.d / "nothing.gguf"))

    def test_the_one_that_names_the_model_first(self):
        whole(self.d / "a-mtp.gguf", *glm("Another", "Another", nextn=True, blocks=[47]))
        f = whole(self.d / "glm-mtp.gguf", *glm(nextn=True, blocks=[47]))
        m = self.look()
        self.assertEqual(T.beside(m, self.d, self.d), f)
        f.unlink()
        self.assertEqual(T.beside(m, self.d), self.d / "a-mtp.gguf")
        self.assertIsNone(T.beside(m, self.d / "no such folder"))

    def test_glm_flash_and_what_is_made_from_it_have_a_download(self):
        for name, base in (("Glm-4.7-Flash", "GLM 4.7 Flash"), ("Mine", "GLM 4.7 Flash"), ("GLM 4.7 Flash Derestricted", "x")):
            got = T.published(self.look(name, base))
            self.assertEqual((got["repo"], list(got["files"])),
                             ("jacek2024/GLM-4.7-Flash-MTP-GGUF", ["GLM-4.7-Flash-MTP-only-Q8_0.gguf"]))
        self.assertIsNone(T.published(self.look("Other", "Other")))
        self.assertIsNone(T.published(self.look(layers=61)))

    def test_the_page_says_that_it_downloads_with_the_model(self):
        plain = T.layers_of([T.GGUFFile(whole(self.d / "m.gguf", *glm()))])
        own = T.layers_of([T.GGUFFile(whole(self.d / "own.gguf", *glm(nextn=True)))])
        at = str(self.d / "m.gguf")
        self.assertEqual([round(MA.drafter_gb({"blocks_in": m}, p), 1) for m, p in ((plain, None), (plain, at), (own, None), (None, None))],
                         [2.0, 2.0, 0.0, 0.0])
        whole(self.d / "glm-mtp.gguf", *glm(nextn=True, blocks=[47]))              # (beside the file: used)
        self.assertEqual(MA.drafter_gb({"blocks_in": plain}, at), 0.0)

    def test_a_file_that_hugging_face_no_longer_has(self):
        form, asked = T.published(self.look()), []

        def answers(e):
            def f(req):
                asked.append((req.get_method(), req.full_url))
                raise e
            return f
        for code, want in ((404, True), (401, True), (503, False)):
            self.assertEqual(T.gone(form, answers(urllib.error.HTTPError("u", code, "", {}, None))), want)
        self.assertFalse(T.gone(form, answers(OSError("no route"))))
        self.assertEqual(asked[0], ("HEAD", "https://huggingface.co/jacek2024/GLM-4.7-Flash-MTP-GGUF/resolve/"
                                            "06c258bde4d7bb935cd29153eca37ecfac444692/GLM-4.7-Flash-MTP-only-Q8_0.gguf"))

    def test_every_download_is_pinned_and_whole(self):
        for p in T.MANIFESTS.glob("*.json"):
            m = json.loads(p.read_text(encoding="utf-8"))
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
            for size, sha in m["files"].values():
                self.assertGreater(size, 0)
                self.assertRegex(sha, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()

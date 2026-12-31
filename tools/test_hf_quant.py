"""tools/hf_quant.py against a Hugging Face faked here: the API's revision and tree pages, and a GGUF header served in
ranges.  No network.

    python -m unittest tools.test_hf_quant
"""
from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hf_quant as H  # noqa: E402
from test_gguf_inspect import TYPE, header, qwen4exp  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
SHA = "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"


def lfs(path, size, oid):
    return {"type": "file", "path": path, "size": 134, "lfs": {"oid": oid, "size": size}}


TREE = [
    {"type": "directory", "path": "UD-Q6_K"},
    lfs("UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", 29186981984, "a" * 64),
    lfs("UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf", 21760487616, "b" * 64),
    lfs("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144, "c" * 64),
    lfs("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240, "d" * 64),
]
PAGE2 = [lfs("Qwen4-35B-A3B-Q8_0.gguf", 37000000000, "e" * 64), lfs("mmproj-F16.gguf", 900000000, "f" * 64),
         {"type": "file", "path": "README.md", "size": 10}]


class Resp(io.BytesIO):
    def __init__(self, body: bytes, status=200, headers=None):
        super().__init__(body)
        self.status, self.headers = status, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeHub:
    """The API pages, and GGUF headers (padded with weights the reader must never ask for) at their resolve URLs."""

    def __init__(self, blobs: dict[str, bytes]):
        self.blobs, self.asked = blobs, []

    def __call__(self, req):
        url = req.full_url
        self.asked.append((url, req.get_header("Range")))
        if url == f"{H.API}/{REPO}/revision/main":
            return Resp(json.dumps({"sha": SHA}).encode())
        if url == f"{H.API}/{REPO}/tree/{SHA}?recursive=true":
            return Resp(json.dumps(TREE).encode(), headers={"Link": f'<{H.API}/{REPO}/tree/{SHA}?cursor=x>; rel="next"'})
        if url == f"{H.API}/{REPO}/tree/{SHA}?cursor=x":
            return Resp(json.dumps(PAGE2).encode())
        for path, blob in self.blobs.items():
            if url == f"https://huggingface.co/{REPO}/resolve/{SHA}/{path}":
                lo, hi = map(int, req.get_header("Range")[6:].split("-"))
                return Resp(blob[lo:hi + 1], status=206)
        if "/resolve/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        raise AssertionError("not served: " + url)


def shards(expert_type="Q6_K"):
    """UD-Q6_K's two shards: the metadata and half the tensors in the first, the rest in the second."""
    meta, t = qwen4exp()
    t = [(n, s, expert_type if "_exps" in n else ty) for n, s, ty in t]
    half = len(t) // 2
    pad = b"\0" * (3 << 20)
    return {"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf": header({**meta, "split.count": 2}, t[:half]) + pad,
            "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf": header({"split.count": 2}, t[half:]) + pad}


class Names(unittest.TestCase):
    def test_quant_of(self):
        self.assertEqual(H.quant_of("UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf"), "UD-Q6_K")
        self.assertEqual(H.quant_of("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL")
        self.assertEqual(H.quant_of("gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf"), "UD-IQ3_XXS")
        self.assertEqual(H.quant_of("gemma-4-26B-A4B-it-Q8_0.gguf"), "Q8_0")
        self.assertEqual(H.quant_of("gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf"), "BF16")
        self.assertEqual(H.quant_of("gemma-4-26B-A4B-it-MXFP4_MOE.gguf"), "MXFP4_MOE")
        self.assertIsNone(H.quant_of("mmproj-BF16.gguf"))
        self.assertIsNone(H.quant_of("mtp-gemma-4-26B-A4B-it.gguf"))
        self.assertIsNone(H.quant_of("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"))
        self.assertIsNone(H.quant_of("dspark-Inkling-2-Mini-Q8_0.gguf"))
        self.assertIsNone(H.quant_of("dspark/dspark-Inkling-2-Mini-Q8_0_Old.gguf"))
        self.assertIsNone(H.quant_of("model.gguf"))


class Hub(unittest.TestCase):
    def test_list_reads_every_page_and_groups_by_quant(self):
        hub = FakeHub({})
        by = H.quants(H.tree(REPO, SHA, hub))
        self.assertEqual(list(by), ["UD-Q4_K_XL", "Q8_0", "UD-Q6_K"])            # (smallest first)
        self.assertEqual([f["path"].rsplit("/", 1)[-1] for f in by["UD-Q6_K"]],
                         ["Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf"])
        self.assertEqual(by["UD-Q6_K"][0]["size"], 29186981984)                  # (the LFS size, not the pointer's)

    def test_manifest_pins_the_commit_and_checks_the_header_in_ranges(self):
        hub = FakeHub(shards())
        m = H.manifest(REPO, "ud-q6_k", opener=hub)
        self.assertEqual((m["repo"], m["revision"], m["folder"], m["quant"]), (REPO, SHA, "UD-Q6_K", "UD-Q6_K"))
        self.assertEqual(m["name"], "Qwen4-35B-A3B-UD-Q6_K")
        self.assertEqual(m["files"], {"Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf": [29186981984, "a" * 64],
                                      "Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf": [21760487616, "b" * 64]})
        self.assertEqual(m["memory_gb"], 51)
        c = m["check"]
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual((c["architecture"], c["types"]), ("qwen4exp", {"Q6_K": 15}))
        self.assertTrue(c["engine"].startswith("mantissa"))
        ranges = [r for u, r in hub.asked if "/resolve/" in u]
        self.assertEqual(ranges, ["bytes=0-1048575", "bytes=0-1048575"])         # (one MB of each shard, no weights)
        self.assertEqual(c["fetched_bytes"], 2 << 20)

    def test_an_expert_type_without_a_kernel_is_said_before_the_download(self):
        TYPE.setdefault("TQ2_0", 35)
        hub = FakeHub(shards("TQ2_0"))
        m = H.manifest(REPO, "UD-Q6_K", opener=hub)
        self.assertFalse(m["check"]["ok"])
        self.assertEqual(m["check"]["types_without_gpu_kernel"], ["TQ2_0"])
        self.assertEqual(m["check"]["problems"], ["Mantissa can't read its TQ2_0 weights, so pick another quant"])

    def test_no_check_reads_no_header(self):
        hub = FakeHub({})
        m = H.manifest(REPO, "Q8_0", opener=hub, look=False)
        self.assertEqual((m["folder"], list(m["files"])), ("", ["Qwen4-35B-A3B-Q8_0.gguf"]))
        self.assertNotIn("check", m)
        self.assertFalse([u for u, _ in hub.asked if "/resolve/" in u])

    def test_survey_checks_every_quant_and_says_what_failed(self):
        hub = FakeHub(shards())
        rows = H.survey(REPO, opener=hub)
        self.assertEqual([r["quant"] for r in rows], ["UD-Q4_K_XL", "Q8_0", "UD-Q6_K"])
        by = {r["quant"]: r for r in rows}
        self.assertTrue(by["UD-Q6_K"]["check"]["ok"])
        self.assertFalse(by["Q8_0"]["check"]["ok"])            # (no header served for it here)
        text = H.survey_text(REPO, rows)
        self.assertIn("| UD-Q6_K | 50.9 | 2 | Q6_K:15 | BF16:20 Q4_K:15 Q8_0:10 F32:8 Q6_K:1 |", text)
        self.assertIn("| Q8_0 | 37.0 | 1 |  |  |  | header: HTTP Error 404", text)

    def test_an_unknown_quant_names_the_ones_there(self):
        with self.assertRaises(SystemExit) as e:
            H.manifest(REPO, "Q3_K_M", opener=FakeHub({}), look=False)
        self.assertIn("UD-Q4_K_XL, Q8_0, UD-Q6_K", str(e.exception))


if __name__ == "__main__":
    unittest.main()

"""Mantissa's guard against a pack whose model files changed after it was built (#155: built while a download manager was
still filling preallocated files): the record in the pack, the check of packs from before it, the sha256 a model file
is checked against once, and the setup building such a pack again; no GPU, network or model downloads required.

    python -m unittest tools.test_mantissa_pack_guard
"""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mantissa


class PackGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.shards = [self.d / f"Qwen4-35B-A3B-test-0000{i}-of-00002.gguf" for i in (1, 2)]
        for s in self.shards:
            s.write_bytes(b"GGUF" + bytes(1024))
        self.pack = self.d / "pack"
        for f in mantissa.PACK_FILES:
            (self.pack / f).parent.mkdir(parents=True, exist_ok=True)
            (self.pack / f).write_text("")
        (self.pack / "native_experts.txt").write_text(
            f"# native experts (absolute offsets in {self.shards[0].name}, ...)\n")

    def age(self, path: Path, seconds: float):
        t = path.stat().st_mtime + seconds
        os.utime(path, (t, t))

    def test_recorded_pack_sees_a_changed_file(self):
        mantissa.stamp_pack(self.pack, self.shards)
        self.assertIsNone(mantissa.pack_stale(self.pack, self.shards))
        with open(self.shards[1], "ab") as f:          # the download manager wrote more of it
            f.write(b"x")
        self.assertIn(self.shards[1].name, mantissa.pack_stale(self.pack, self.shards))

    def test_recorded_pack_sees_a_rewritten_file_of_the_same_size(self):
        mantissa.stamp_pack(self.pack, self.shards)
        self.age(self.shards[0], 5)
        self.assertIn(self.shards[0].name, mantissa.pack_stale(self.pack, self.shards))

    def test_pack_from_before_the_record(self):
        for s in self.shards:                            # the files older than the pack: fine
            self.age(s, -3600)
        self.assertIsNone(mantissa.pack_stale(self.pack, self.shards))
        self.age(self.shards[1], 3600 + 600)             # a file written after the pack
        self.assertIn(self.shards[1].name, mantissa.pack_stale(self.pack, self.shards))

    def test_sha256_is_read_once(self):
        import hashlib
        want = hashlib.sha256(self.shards[0].read_bytes()).hexdigest()
        self.assertTrue(mantissa.sha256_checked(self.shards[0], want))
        with patch.object(mantissa, "sha256_ok", side_effect=AssertionError("read again")):
            self.assertTrue(mantissa.sha256_checked(self.shards[0], want))
        with open(self.shards[0], "ab") as f:            # changed: read again, and no longer the published file
            f.write(b"x")
        self.assertFalse(mantissa.sha256_checked(self.shards[0], want))

    def test_setup_builds_a_stale_pack_again(self):
        built = []

        def fake_run(cmd, **kw):
            built.append(cmd)
            if any(str(c).endswith("draft_vocab.py") for c in cmd):   # (the drafter's head subset: written)
                out = Path(cmd[cmd.index("--out") + 1])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"")
            return SimpleNamespace(returncode=0)

        for f in ("mtp/dense.txt", "mtp/experts.bin"):
            (self.pack / f).parent.mkdir(parents=True, exist_ok=True)
            (self.pack / f).write_text("")
        a = SimpleNamespace(repack=False)
        with patch.object(mantissa, "run", side_effect=fake_run), patch.object(mantissa, "say"), \
                patch.object(mantissa, "ok"), patch.object(mantissa, "warn"), patch.object(mantissa, "step"):
            self.assertEqual(mantissa.qwen_pack_step(a, self.d, self.shards, self.d), self.pack)   # (no record: built)
            self.assertTrue(built)
            built.clear()
            self.assertEqual(mantissa.qwen_pack_step(a, self.d, self.shards, self.d), self.pack)
            self.assertEqual(built, [])                  # unchanged: kept
            with open(self.shards[0], "ab") as f:
                f.write(b"x")
            mantissa.qwen_pack_step(a, self.d, self.shards, self.d)
            self.assertTrue(built)                       # changed: built again
            self.assertIsNone(mantissa.pack_stale(self.pack, self.shards))   # and recorded anew


class MtpLayerTests(unittest.TestCase):
    """2.0.1: the MTP drafter built from Qwen's updated MTP layer (a file of its own) - the drafter alone built again on
    a ready pack, a 2.0.0 pack's record taken for the pack's own, and shard 1's layer when the file cannot be read."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.shards = [self.d / f"Qwen4-35B-A3B-test-0000{i}-of-00002.gguf" for i in (1, 2)]
        for s in self.shards:
            s.write_bytes(b"GGUF" + bytes(1024))
        self.head = self.d / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
        self.head.parent.mkdir()
        self.head.write_bytes(b"GGUF" + bytes(64))
        self.pack = self.d / "pack"
        for f in mantissa.PACK_FILES + ("mtp/dense.txt", "mtp/experts.bin", "mtp/draft_vocab.bin"):
            (self.pack / f).parent.mkdir(parents=True, exist_ok=True)
            (self.pack / f).write_text("")
        mantissa.stamp_pack(self.pack, self.shards)
        self.calls = []
        self.fail_head = False

    def fake_run(self, cmd, **kw):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        if cmd[1].endswith("mtp_from_gguf.py") and self.fail_head and cmd[cmd.index("--gguf") + 1] == str(self.head):
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    def step(self, src=None, layer=None):
        a = SimpleNamespace(repack=False)
        with patch.object(mantissa, "run", side_effect=self.fake_run), patch.object(mantissa, "say"), \
                patch.object(mantissa, "ok"), patch.object(mantissa, "warn"), patch.object(mantissa, "step"):
            return mantissa.qwen_pack_step(a, self.d, self.shards, self.d, src, mantissa.QWEN4, layer)

    def tools_run(self):
        return [Path(c[1]).name for c in self.calls]

    def test_a_200_pack_builds_only_the_drafter_from_the_new_layer(self):
        rec = mantissa.read_json(self.pack / mantissa.PACK_SOURCES)
        rec["tools"] = mantissa.QWEN_PACK_TOOLS_200[0]
        (self.pack / mantissa.PACK_SOURCES).write_text(mantissa.json.dumps(rec))
        with patch.object(mantissa.S, "source_hash", side_effect=lambda parts: mantissa.QWEN_PACK_TOOLS_200[1]
                          if tuple(parts) == mantissa.QWEN_PACK_TOOLS else "mtp-tools"):
            self.step(self.head, "2026-12-07")
            self.assertEqual(self.tools_run(), ["mtp_from_gguf.py"])        # (not iq_pack.py: the pack stays)
            self.assertEqual(self.calls[0][self.calls[0].index("--gguf") + 1], str(self.head))
            rec = mantissa.Q.mtp_source(self.pack / "mtp")
            self.assertEqual((rec["file"], rec["layer"], rec["tools"]), (self.head.name, "2026-12-07", "mtp-tools"))
            self.assertEqual(mantissa.Q.qwen4_mtp_spec(self.pack / "mtp"), mantissa.Q.QWEN4_MTP_SPEC)
            self.assertEqual(mantissa.read_json(self.pack / mantissa.PACK_SOURCES)["tools"],
                             mantissa.QWEN_PACK_TOOLS_200[1])                 # (the record now the pack's own)
            self.calls.clear()
            self.step(self.head, "2026-12-07")
            self.assertEqual(self.calls, [])                                   # built: kept
            self.step(None, None)                                              # (the layer not downloaded this time)
            self.assertEqual(self.tools_run(), ["mtp_from_gguf.py"])
            self.assertEqual(mantissa.Q.qwen4_mtp_spec(self.pack / "mtp"), mantissa.Q.QWEN4_MTP_SPEC_BEFORE)

    def test_a_200_record_with_other_pack_tools_builds_the_pack(self):
        rec = mantissa.read_json(self.pack / mantissa.PACK_SOURCES)
        rec["tools"] = mantissa.QWEN_PACK_TOOLS_200[0]
        (self.pack / mantissa.PACK_SOURCES).write_text(mantissa.json.dumps(rec))
        with patch.object(mantissa.S, "source_hash", return_value="changed"):
            self.step(self.head, "2026-12-07")
        self.assertIn("iq_pack.py", self.tools_run())

    def test_a_drafter_from_before_the_record_is_kept_without_the_new_layer(self):
        rec = mantissa.read_json(self.pack / mantissa.PACK_SOURCES)
        rec["tools"] = mantissa.S.source_hash(mantissa.QWEN_PACK_TOOLS)
        (self.pack / mantissa.PACK_SOURCES).write_text(mantissa.json.dumps(rec))
        self.step(None, None)
        self.assertEqual(self.calls, [])
        self.assertEqual(mantissa.Q.qwen4_mtp_spec(self.pack / "mtp"), mantissa.Q.QWEN4_MTP_SPEC_BEFORE)

    def test_an_unreadable_layer_falls_back_to_shard_1_once(self):
        rec = mantissa.read_json(self.pack / mantissa.PACK_SOURCES)
        rec["tools"] = mantissa.S.source_hash(mantissa.QWEN_PACK_TOOLS)
        (self.pack / mantissa.PACK_SOURCES).write_text(mantissa.json.dumps(rec))
        self.fail_head = True
        with patch.object(mantissa, "has_nextn", return_value=True):
            self.step(self.head, "2026-12-07")
        # (the layer tried twice: a build that dies part way once reads the same file whole the next time)
        self.assertEqual([c[c.index("--gguf") + 1] for c in self.calls],
                         [str(self.head), str(self.head), str(self.shards[0])])
        rec = mantissa.Q.mtp_source(self.pack / "mtp")
        self.assertEqual((rec["file"], rec["layer"]), (self.shards[0].name, None))
        self.assertEqual(mantissa.Q.qwen4_mtp_spec(self.pack / "mtp"), mantissa.Q.QWEN4_MTP_SPEC_BEFORE)
        self.calls.clear()
        self.step(self.head, "2026-12-07")
        self.assertEqual(self.calls, [])                 # (the same file is not tried again)

    def test_an_unreadable_layer_and_a_file_without_its_own(self):
        """(a fine-tune's file without the MTP layer, as synthetic0x's Heretic: the setup stops saying why, to be run
        again, instead of a bare error from the fallback)"""
        rec = mantissa.read_json(self.pack / mantissa.PACK_SOURCES)
        rec["tools"] = mantissa.S.source_hash(mantissa.QWEN_PACK_TOOLS)
        (self.pack / mantissa.PACK_SOURCES).write_text(mantissa.json.dumps(rec))
        self.fail_head = True
        with patch.object(mantissa, "has_nextn", return_value=False), \
                patch.object(mantissa, "fail", side_effect=SystemExit) as fail:
            with self.assertRaises(SystemExit):
                self.step(self.head, "2026-12-07")
        self.assertIn("has no MTP layer of its own", fail.call_args[0][0])
        self.assertEqual([c[c.index("--gguf") + 1] for c in self.calls], [str(self.head), str(self.head)])


if __name__ == "__main__":
    unittest.main()

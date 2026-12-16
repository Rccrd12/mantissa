"""tools/test_mantissa_models.py - the setup's downloads and starts: a file matches any published hash, a shard is whole,
a restart after an update or a switch, the run script.  No GPU, no network."""
from pathlib import Path
import os
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mantissa  # noqa: E402


class Hashes(unittest.TestCase):
    def test_a_download_matches_any_published_hash(self):
        import hashlib
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.gguf"
            p.write_bytes(b"mantissa")
            good = hashlib.sha256(b"mantissa").hexdigest()
            self.assertTrue(mantissa.sha256_ok(p, good))
            self.assertTrue(mantissa.sha256_ok(p, ["0" * 64, good.upper()]))
            self.assertFalse(mantissa.sha256_ok(p, ["0" * 64]))


class WholeShards(unittest.TestCase):
    """incomplete(): a shard is whole as far as its own tensor directory says - and a shard of metadata alone
    (unsloth's first: the tokenizer, no tensors) at its header's end, without the alignment padding (#83)."""

    @staticmethod
    def gguf(n_tensors: int, pad: bool) -> bytes:
        import struct

        def s(t):
            b = t.encode()
            return struct.pack("<Q", len(b)) + b
        kv = s("general.architecture") + struct.pack("<I", 8) + s("qwen35moe")
        kv += s("tokenizer.ggml.model") + struct.pack("<I", 8) + s("gpt2x")      # an odd length: the header unaligned
        tinfo = b"".join(s(f"t{i}") + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<IQ", 0, 32 * i)
                         for i in range(n_tensors))
        head = b"GGUF" + struct.pack("<IQQ", 3, n_tensors, 2) + kv + tinfo
        out = head + (bytes(-len(head) % 32) if pad or n_tensors else b"")
        return out + bytes(32 * n_tensors)

    def check(self, data: bytes):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m-00001-of-00002.gguf"
            p.write_bytes(data)
            return mantissa.incomplete(p)

    def test_a_metadata_shard_without_padding_is_whole(self):
        data = self.gguf(0, pad=False)
        self.assertNotEqual(len(data) % 32, 0)           # (the case: the header ends inside the padding)
        self.assertIsNone(self.check(data))
        self.assertIsNone(self.check(self.gguf(0, pad=True)))

    def test_a_cut_header_or_data_is_short(self):
        self.assertIsNotNone(self.check(self.gguf(0, pad=False)[:-3]))
        whole = self.gguf(3, pad=True)
        self.assertIsNone(self.check(whole))
        self.assertTrue(self.check(whole[:-1]).startswith("short"))


class StartFlagsHelp(unittest.TestCase):
    """#899: `--config X --context 4096` started X with its own context - a start of an installed config uses the
    settings saved in it.  The help says so (no change in what a start does)."""

    def test_help_says_setup_flags_are_ignored_on_a_start(self):
        import contextlib
        import io
        out = io.StringIO()
        with patch.object(mantissa.sys, "argv", ["mantissa.py", "--help"]), patch.object(mantissa, "stop_signals"), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            mantissa.main()
        text = " ".join(out.getvalue().split())
        self.assertIn("setup flags such as --context or --model are ignored then", text)
        self.assertIn("add --setup to set up again with them", text)
        self.assertIn("a start of an installed config keeps its own, see --config", text)


class RestartAfterUpdate(unittest.TestCase):
    """The dashboard's Update ends the server with UPDATE_EXIT: mantissa.py starts the new version - the same model and
    settings, no setup flags, no question - and nothing else (no download, no pack)."""

    def start(self, rc, argv=("mantissa.py", "--setup", "--model", "qwen4-35b", "--port", "8090")):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for f in ("strata", "pack/x", "tok/vocab.json"):
                (d / f).parent.mkdir(parents=True, exist_ok=True)
                (d / f).write_text("x")
            cfg = d / "mantissa-test.json"
            cfg.write_text('{"exe": "%s", "tokenizer": "%s", "args": ["--pack", "%s"]}'
                           % ((d / "strata").as_posix(), (d / "tok").as_posix(), (d / "pack").as_posix()))
            a = SimpleNamespace(port=8090, host=None, api_key=None, gpu=None, gpus="0,1")
            with patch.object(mantissa, "refresh_engine") as refresh, patch.object(mantissa, "say"), \
                    patch.object(mantissa, "setup_screen", return_value=False),                     patch.object(mantissa.sys, "argv", list(argv)),                     patch.object(mantissa, "run_server", return_value=rc) as call,                     patch.object(mantissa.os, "execv") as execv, patch.object(mantissa, "WIN", False):
                out = mantissa.start(cfg, a)
            return out, call, execv, refresh

    def test_update_exit_starts_the_new_version(self):
        _, call, execv, refresh = self.start(mantissa.UPDATE_EXIT)
        self.assertEqual(call.call_args.kwargs["env"]["MANTISSA_RESTART_ON_UPDATE"], "1")
        refresh.assert_called_once()                    # (the new mantissa.py compiles what changed when it starts)
        argv = execv.call_args.args[1]
        self.assertEqual(argv[1:3], [str(mantissa.HERE / "mantissa.py"), "--yes"])
        self.assertNotIn("--backend", argv)              # (one backend: CUDA)
        self.assertNotIn("--setup", argv)               # no setup: the same model, nothing downloaded or packed
        self.assertNotIn("--model", argv)
        for flag, v in (("--port", "8090"), ("--gpus", "0,1")):
            self.assertEqual(argv[argv.index(flag) + 1], v)

    def test_other_exits_end_as_before(self):
        out, _, execv, _ = self.start(0)
        self.assertEqual(out, 0)
        execv.assert_not_called()

    def test_a_new_port_starts_again_on_the_saved_one(self):   # (the dashboard's Port: RESTART_EXIT)
        _, _, execv, _ = self.start(mantissa.RESTART_EXIT)
        argv = execv.call_args.args[1]
        self.assertEqual(argv[1:3], [str(mantissa.HERE / "mantissa.py"), "--yes"])
        self.assertNotIn("--port", argv)               # (this start's --port 8090 would undo it: the config's applies)
        self.assertEqual(argv[argv.index("--gpus") + 1], "0,1")

    def after(self, note, config=None):
        """after_server for the Models page's restart: the server's note (serve/models.py's SWITCH_FILE) or none."""
        import json
        import time
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            target = d / "qwen4-35b.json"
            target.write_text(json.dumps({"backend": "cuda", "args": []}))
            if note is not None:
                (d / mantissa.SWITCH_FILE).write_text(json.dumps({"config": str(target), "time": time.time(), **note}))
            a = SimpleNamespace(port=8090, host=None, api_key=None, gpu=None, gpus=None, config=config)
            with patch.object(mantissa, "ROOT", d), patch.object(mantissa, "say"), patch.object(mantissa, "WIN", False), \
                    patch.object(mantissa.os, "execv") as execv:
                mantissa.after_server(mantissa.RESTART_EXIT, a)
            left = (d / mantissa.SWITCH_FILE).exists()
        argv = execv.call_args.args[1]
        return {f: argv[argv.index(f) + 1] for f in ("--config", "--port") if f in argv}, target, left

    def test_a_switch_starts_the_chosen_config_on_the_same_port(self):   # (the Models page's Switch)
        got, target, left = self.after({"why": "switch", "port": 8123}, config=Path("/x/mantissa-m.json"))
        self.assertEqual(got, {"--config": str(target), "--port": "8123"})
        self.assertFalse(left)                          # (read once: a later port change is not a switch)

    def test_a_tune_measures_the_config_then_starts_it_again(self):   # (the Models page's Tune for this PC)
        with patch.object(mantissa.S, "calibrate_config") as cal:
            got, target, left = self.after({"why": "tune", "port": 8123})
        cal.assert_called_once_with(target, budget_s=None)
        self.assertEqual(got, {"--config": str(target), "--port": "8123"})
        self.assertFalse(left)

    def test_no_tuning_on_a_switch_or_a_settings_restart(self):
        with patch.object(mantissa.S, "calibrate_config") as cal:
            self.after({"why": "switch", "port": 8123})
            self.after({"why": "settings", "port": 8123})
        cal.assert_not_called()

    def test_an_old_note_is_not_followed(self):
        config = Path("/x/mantissa-m.json")
        got, _, left = self.after({"why": "switch", "port": 8123, "time": 0}, config=config)
        self.assertEqual(got, {"--config": str(config)})   # (as the OS writes the path)
        self.assertFalse(left)


    def test_set_up_again_runs_the_setup_in_the_window_not_a_model(self):   # (Settings > About's Set up again)
        import json
        import time
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / mantissa.SWITCH_FILE).write_text(json.dumps({"why": "setup", "port": 8123, "time": time.time()}))
            a = SimpleNamespace(port=None, host=None, api_key=None, gpu=None, gpus="0,1", config=Path("/x/mantissa-m.json"))
            with patch.object(mantissa, "ROOT", d), patch.object(mantissa, "say"), patch.object(mantissa, "WIN", False), \
                    patch.object(mantissa.os, "execv") as execv:
                mantissa.after_server(mantissa.RESTART_EXIT, a)
            left = (d / mantissa.SWITCH_FILE).exists()
        argv = execv.call_args.args[1]
        self.assertIn("--setup", argv)
        # (its questions, in the window: not --yes, which setup_in_window refuses, and no config to start)
        self.assertNotIn("--yes", argv)
        self.assertNotIn("--config", argv)
        self.assertEqual(argv[argv.index("--port") + 1], "8123")
        self.assertEqual(argv[argv.index("--gpus") + 1], "0,1")
        self.assertFalse(left)


class RunScript(unittest.TestCase):
    """run-mantissa-<model>.sh starts its config through mantissa.py - on the screen in a terminal, as ./mantissa.sh does - not
    the server alone in the terminal."""

    def test_the_script_starts_its_config_through_mantissa_py(self):
        with tempfile.TemporaryDirectory() as d, patch.object(mantissa, "ROOT", Path(d)), patch.object(mantissa, "WIN", False):
            cfg = Path(d) / "mantissa-l.json"
            script = mantissa.write_run_script(cfg, 8091).read_text()
        # (shlex-quoted as the script writes it: a Windows test run's paths have backslashes)
        self.assertIn(shlex.join([str(mantissa.HERE / "mantissa.py"), "--config", str(cfg), "--port", "8091"]) + ' "$@"',
                      script)
        self.assertNotIn("server.py", script)

    def test_config_starts_that_one_without_the_question(self):
        with tempfile.TemporaryDirectory() as d:
            mine, other = Path(d) / "mantissa-l.json", Path(d) / "mantissa-s.json"
            for p in (mine, other):
                p.write_text("{}")
            # (MANTISSA_SH: a POSIX Python outside a venv would re-start main() through ./mantissa.sh - an exec that ended
            # the whole test run there without a word)
            with patch.object(mantissa, "configs", return_value=[other, mine]), patch.object(mantissa, "say"), \
                    patch.dict(os.environ, MANTISSA_SH="1"), \
                    patch.object(mantissa.sys, "argv", ["mantissa.py", "--config", str(mine), "--port", "8091"]), \
                    patch.object(mantissa, "ask", side_effect=AssertionError("no question: --config names it")), \
                    patch.object(mantissa, "start", return_value=0) as start:
                self.assertEqual(mantissa.main(), 0)
        self.assertEqual(start.call_args.args[0], mine.resolve())
        self.assertEqual(start.call_args.args[1].port, 8091)


class ZfsArc(unittest.TestCase):
    """ZFS's ARC above its floor counts as free RAM (#89): MemAvailable leaves it out, though it is given back."""

    def arc(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "arcstats"
            p.write_text(text)
            return mantissa.zfs_arc_gb(str(p))

    def test_the_arc_above_its_floor(self):
        stats = ("13 1 0x01 123 33456 2734597123 2851726412342\n"
                 "name                            type data\n"
                 "hits                            4    123456\n"
                 "c_min                           4    2147483648\n"
                 "size                            4    57982058496\n")
        self.assertAlmostEqual(self.arc(stats), 52.0, places=3)

    def test_no_zfs_or_an_arc_at_its_floor(self):
        self.assertEqual(mantissa.zfs_arc_gb("/nonexistent/arcstats"), 0.0)
        self.assertEqual(self.arc("name type data\nc_min 4 4096\nsize 4 1024\n"), 0.0)
        self.assertEqual(self.arc("name type data\nsize 4 1024\n"), 0.0)


if __name__ == "__main__":
    unittest.main()

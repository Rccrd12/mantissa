"""Tests for tools/calibrate_llama.py, without llama.cpp: a stand-in engine whose speed is a function of its arguments.

    python -m unittest tools.test_calibrate_llama
"""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import calibrate as CAL  # noqa: E402
import calibrate_llama as CL  # noqa: E402
import setup as SU  # noqa: E402

ARGS = ["--model", "m.gguf", "--max-context", "16384"]
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]


class Engine:
    """llama-server as measure() sees it.  `speed(settings)` gives (write tok/s, read tok/s, whole on the GPU)."""
    proc = None
    max_context = 16384

    def __init__(self, args, speed, starts):
        self.args, self.speed, self.starts, self.closed = args, speed, starts, False

    def restart(self):
        self.set = {f: int(v) for f, v in CAL.tuning_of(self.args, "llama").items() if v is not None}
        if "--spec-type" in self.args:
            self.set["drafts"] = True
        self.starts.append(self.set)
        self.write, self.read, self.whole = self.speed(self.set)

    def start_log(self):
        return ("system_info: n_threads = 12 (n_threads_batch = 12) / 24\n"
                "projected to use 9971 MiB of device memory vs. 7013 MiB of free device memory\n"
                + ("" if self.whole else "cannot meet free memory target of 1024 MiB, need to reduce device memory by 3982 MiB\n")
                + ("will leave 1100 >= 1024 MiB of free device memory, no changes needed\n" if self.whole else ""))

    def ask(self, path, body):
        if self.closed:
            raise RuntimeError("gone")
        if path == "/tokenize":
            return {"tokens": list(range(len(body["content"].split())))}
        return {"timings": {"predicted_per_second": self.write, "prompt_per_second": self.read}}

    def gpu_release(self, pid):
        pass

    def close(self):
        self.closed = True


def tune(speed, args=ARGS, **kw):
    starts = []
    res = CL.measure(list(args), lambda a: Engine(a, speed, starts), say=lambda *_: None, budget_s=None, **kw)
    return res, starts


class Measure(unittest.TestCase):
    def test_a_model_whole_on_the_gpu(self):
        """No layer to move, no threads to choose: only the prompt batch is tried, and kept when reading is faster."""
        res, starts = tune(lambda s: (57, 2000 + (500 if s.get("--ubatch-size", 512) >= 1024 else 0), True))
        self.assertEqual(res["settings"], {"--ubatch-size": "1024"})
        self.assertTrue(all(set(s) <= {"--ubatch-size"} for s in starts))
        self.assertEqual((res["report"]["gain"], res["report"]["read_gain"]), (1.0, 1.25))

    def test_layers_left_on_the_cpu(self):
        def speed(s):
            write = {1024: 30, 512: 37, 256: 57}[s.get("--fit-target", 1024)]
            whole = s.get("--fit-target") == 256
            return write * (1 if whole or s.get("--threads", 12) == 12 else 1.2), 1000, whole
        res, starts = tune(speed)
        self.assertEqual(res["settings"], {"--fit-target": "256"})      # (whole now: the threads are not tried)
        self.assertEqual(res["report"]["gain"], 1.9)
        self.assertEqual((res["report"]["default_tok_s"], res["report"]["tok_s"]), (30, 57))
        self.assertEqual(starts[-2:], [{"--fit-target": 256}, {}])      # (confirmed against the defaults)

    def test_a_dense_model_larger_than_the_vram(self):
        """Muse Glimmer 1.5 30B on 8 GB, as measured by hand: the weights placed by Mantissa, then the threads."""
        def speed(s):
            by = {6: 7.6, 8: 8.8, 10: 9.6, 12: 10}[s.get("--threads", 12)]
            return (by if s.get("--cpu-weights") else 7.5), 500, False
        with mock.patch.object(CL, "can_place", lambda args, mib: True):
            res, starts = tune(speed)
        self.assertEqual(res["settings"], {"--cpu-weights": "3342"})    # (3982, with 384 MiB kept free and not 1024)
        self.assertEqual(res["report"]["gain"], 1.333)
        self.assertFalse([s for s in starts if "--fit-target" in s or "--ubatch-size" in s])
        self.assertEqual([s["--threads"] for s in starts if "--threads" in s], [10])   # (slower: fewer are not tried)

    def test_a_dflash_drafter_leaves_no_vram_to_give_back(self):
        """Its room is counted and 256 MiB kept free, as with images; turned off, the model's own margin is tried again."""
        with mock.patch("serve.llamacpp.drafter_mib", lambda args: 1200 * ("draft-dflash" in args)):
            for on, targets in ((40, set()), (20, {512, 256})):
                _, starts = tune(lambda s: (on if s.get("drafts") else 30, 500, False), drafting=["--spec-type", "draft-dflash"])
                self.assertEqual({s["--fit-target"] for s in starts if "--fit-target" in s}, targets)

    def test_threads_with_the_model_split(self):
        res, _ = tune(lambda s: (12 if s.get("--threads") == 8 else 10, 300, False), [*ARGS, "--mmproj", "p.gguf"])
        self.assertEqual(res["settings"], {"--threads": "8"})           # (with images the VRAM is already used up)

    def test_a_batch_that_slows_the_answers_is_not_kept(self):
        res, _ = tune(lambda s: (50 - s.get("--ubatch-size", 512) / 100, 900 + s.get("--ubatch-size", 512), True))
        self.assertEqual(res["settings"], {})
        self.assertIsNone(res["report"]["confirm"])

    def test_a_gain_that_does_not_hold_is_not_kept(self):
        n = [0]

        def speed(s):
            n[0] += 1
            return (40 if s and n[0] < 4 else 30), 1000, False
        res, _ = tune(speed, [*ARGS, "--mmproj", "p.gguf"])
        self.assertEqual(res["settings"], {})
        self.assertFalse(res["report"]["confirm"]["kept"])
        self.assertEqual(res["report"]["gain"], 1.0)

    def test_a_value_it_does_not_run_with(self):
        def speed(s):
            if s.get("--fit-target") == 256:
                raise RuntimeError("out of memory")
            return (40 if s.get("--fit-target") == 512 else 30), 1000, False
        res, _ = tune(speed)
        self.assertEqual(res["settings"], {"--fit-target": "512"})
        self.assertIn({"what": "VRAM kept free 256", "gain": None}, res["report"]["tried"])

    def test_drafting_that_slows_the_model_is_turned_off(self):
        """Measured with Drafting on, its default; off wins, and the rest is chosen without."""
        def speed(s):
            return (30 if s.get("drafts") else 40) * (1.2 if s.get("--fit-target") == 512 else 1), 1000, False
        res, starts = tune(speed, drafting=MTP)
        self.assertEqual(res["settings"], {"--spec-type": "none", "--fit-target": "512"})
        self.assertEqual((res["report"]["default_tok_s"], res["report"]["tok_s"], res["report"]["gain"]), (30, 48, 1.6))
        self.assertEqual([bool(s.get("drafts")) for s in starts[:4]], [True, False, False, False])
        self.assertEqual(starts[-1], {"drafts": True})              # (confirmed against the defaults)
        self.assertEqual(res["report"]["tried"][0], {"what": "Drafting off", "gain": 1.333})

    def test_drafting_that_helps_stays_on(self):
        res, starts = tune(lambda s: (40 if s.get("drafts") else 30, 1000, True), drafting=MTP)
        self.assertEqual((res["settings"], res["report"]["tok_s"]), ({}, 40))
        self.assertEqual([s for s in starts if not s.get("drafts")], [{}])

    def test_drafting_as_fast_as_without_stays_on(self):
        self.assertEqual(tune(lambda s: (30 if s.get("drafts") else 30.5, 1000, True), drafting=MTP)[0]["settings"], {})

    def test_a_drafter_that_does_not_run(self):
        """Off, and what is measured is the model without: a gain is over that."""
        def speed(s):
            if s.get("drafts"):
                raise RuntimeError("failed to create the draft context")
            return 37 if s.get("--fit-target") == 512 else 30, 1000, False
        res, starts = tune(speed, drafting=MTP)
        self.assertEqual(res["settings"], {"--spec-type": "none", "--fit-target": "512"})
        self.assertEqual((res["report"]["default_tok_s"], res["report"]["gain"]), (30, 1.233))
        self.assertEqual(len([s for s in starts if s.get("drafts")]), 1)
        res, _ = tune(lambda s: speed(s) if s.get("drafts") else (30, 1000, True), drafting=MTP)
        self.assertEqual((res["settings"], res["report"]["confirm"]), ({"--spec-type": "none"}, None))

    def test_a_model_that_does_not_run_at_all(self):
        def speed(s):
            raise RuntimeError("no memory")
        for drafting in ((), MTP):
            with self.assertRaisesRegex(RuntimeError, "no memory"):
                tune(speed, drafting=drafting)

    def test_time_runs_out(self):
        clock = iter(range(0, 100000, 20))
        starts = []
        res = CL.measure(list(ARGS), lambda a: Engine(a, lambda s: (30, 1000, False), starts), say=lambda *_: None,
                         budget_s=100, clock=lambda: next(clock))
        self.assertTrue(res["report"]["out_of_time"])
        self.assertLess(len(starts), 4)

    def test_cancel(self):
        cancel, starts = threading.Event(), []

        def speed(s):
            if s:
                cancel.set()
            return 30, 1000, False
        with self.assertRaises(CAL.Cancelled):
            CL.measure(list(ARGS), lambda a: Engine(a, speed, starts), say=lambda *_: None, cancel=cancel)
        self.assertEqual(len(starts), 2)

    def test_progress(self):
        seen = []
        tune(lambda s: (30 + s.get("--threads", 0) % 5, 1000, False), on_progress=seen.append)
        self.assertEqual(seen[-1]["phase"], "saving")
        self.assertEqual({s["state"] for s in seen[-1]["steps"][:-1]} - {"done", "skip"}, set())
        self.assertEqual(sorted(s["step_index"] for s in seen), [s["step_index"] for s in seen])
        json.dumps(seen)
        self.assertFalse([k for s in seen[-1]["steps"][:-1] for k in s if k.startswith("_")])


class Saved(unittest.TestCase):
    """What the tuning leaves in the config and in the settings file."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path, self.kept = Path(tmp.name) / "mantissa-m.json", {}
        self.write({})
        for name, new in {"load_settings": lambda: json.loads(json.dumps(self.kept)), "save_settings": self.kept.update,
                          "gpu_info": lambda i: {"name": "RTX", "vram_gb": 8}, "cpu_info": lambda: ("CPU", True, False),
                          "ram_gb": lambda: 32, "say": lambda *_: None, "ok": lambda *_: None}.items():
            p = mock.patch.object(SU, name, new)
            p.start()
            self.addCleanup(p.stop)

    def write(self, installer, args=ARGS):
        self.path.write_text(json.dumps({"args": list(args), "model_name": "m", "gpu": [0],
                                         "installer": {"family": "llama", **installer}}))

    def read(self):
        return json.loads(self.path.read_text())

    def test_saved_and_used_again(self):
        res = {"settings": {"--fit-target": "256"}, "family": "llama", "draft": None,
               "report": {"tok_s": 57, "default_tok_s": 30, "gain": 1.9, "tried": []}}
        with mock.patch.object(CAL, "run", return_value=res):
            self.assertTrue(SU.calibrate_config(self.path, drafters=True))
        cfg = self.read()
        self.assertEqual(cfg["args"], [*ARGS, "--fit-target", "256"])
        self.assertEqual(cfg["installer"]["tuned"]["key"], SU.hardware_key(cfg))
        self.assertFalse(SU.reuse_calibration(self.path))               # (there already)
        self.write({})                                                  # set up again
        self.assertTrue(SU.reuse_calibration(self.path))
        self.assertEqual(self.read(), cfg)
        self.write({"no_auto_tune": True})                              # reset by the user
        self.assertFalse(SU.reuse_calibration(self.path))
        self.write({}, [*ARGS, "--threads", "4"])                       # put in by hand
        self.assertFalse(SU.reuse_calibration(self.path))
        self.write({}, ["--model", "m.gguf", "--max-context", "65536"])   # another context: not measured yet
        self.assertFalse(SU.reuse_calibration(self.path))

    def test_picked_in_place_of_the_models_engine(self):
        """What is measured and saved is llama.cpp's part of the config; the rest stays its own engine's, tuning too."""
        import llamacpp
        home = self.path.parent / "build-llama"
        home.mkdir()
        llamacpp.exe(home).write_bytes(b"")
        own = {"args": ["--model", "m.gguf", "--max-context", "32768", "--cpu-lane", "4"], "model_name": "m", "gpu": [0],
               "installer": {"family": "gemma4", "tuned": {"tok_s": 80}}}
        part = {"on": True, "args": ["--max-context", "16384"], "gpu": [0]}
        self.path.write_text(json.dumps({**own, "llama": part}))
        res = {"settings": {"--threads": "6"}, "family": "llama", "draft": None,
               "report": {"tok_s": 28, "default_tok_s": 26, "gain": 1.1, "tried": []}}
        measured = []
        with mock.patch.object(llamacpp, "HOME", home), \
                mock.patch.object(CAL, "run", side_effect=lambda cfg, *a, **kw: measured.append(list(cfg["args"])) or res):
            self.assertTrue(SU.calibrate_config(self.path))
            self.assertEqual(measured, [ARGS])
            cfg = self.read()
            self.assertEqual({k: v for k, v in cfg.items() if k != "llama"}, own)
            self.assertEqual((cfg["llama"]["args"], cfg["llama"]["installer"]["tuned"]["tok_s"]),
                             (["--max-context", "16384", "--threads", "6"], 28))
            self.path.write_text(json.dumps({**own, "llama": part}))
            self.assertTrue(SU.reuse_calibration(self.path))
            self.assertEqual(self.read()["llama"]["args"], cfg["llama"]["args"])
        self.assertNotEqual(cfg["llama"]["installer"]["tuned"]["key"], SU.hardware_key(own))


if __name__ == "__main__":
    unittest.main()

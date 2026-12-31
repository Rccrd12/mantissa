"""Tests for tools/calibrate.py and setup's use of it, without a GPU: a stand-in engine whose decode speed is a
function of the settings it runs with.

    python -m unittest tools.test_calibrate
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate as CAL  # noqa: E402


class FakeEngine:
    """Speed = f(pcie_frac, workers): the GEN line's tune keys arrive as `strata_tune`."""

    def __init__(self, args, speed, info_workers=6, starts=None, noise=None, prompt_speed=None):
        self.args = list(args)
        self.noise = noise                  # a random.Random: each request's speed times 1 +- 12%
        self.prompt_speed = prompt_speed    # prompt -> a factor (code drafts faster than prose)
        w = CAL.arg_value(args, "--pool-workers")
        self.workers = int(w) if w else info_workers
        self.info = {"pool_workers": info_workers, "pcie_frac": 0.55}
        self.speed = speed
        self.last = {}
        self.proc = None
        if starts is not None:
            starts.append(list(args))

    def generate(self, ids, max_new, sampling, cancel):
        tune = sampling.get("strata_tune") or {}
        # (the run config's own --pcie-frac where the request says none: the thread step runs with what was kept)
        rate = self.speed(tune.get("pcie_frac", float(CAL.arg_value(self.args, "--pcie-frac") or 0.55)),
                          self.workers)
        if self.prompt_speed:
            rate *= self.prompt_speed(ids[0])
        if self.noise:
            rate *= 1.0 + self.noise.uniform(-0.12, 0.12)
        for _ in range(max_new):
            yield 1
        self.last = {"generated": max_new, "decode_ms": max_new / rate * 1000.0}


BASE = ["--pack", "p", "--spec", "5", "--max-context", "8192"]


class Calibrate(unittest.TestCase):
    def run_with(self, speed, workers=6, base=BASE, noise=None, prompt_speed=None, **kw):
        starts = []
        res = CAL.measure(base, [[1], [2], [3]], lambda a: FakeEngine(a, speed, workers, starts, noise, prompt_speed),
                          say=lambda *_: None, **kw)
        return res, starts

    def test_defaults_kept_when_flat(self):
        res, _ = self.run_with(lambda f, w: 50.0)
        self.assertEqual(res["settings"], {})

    def test_small_gain_is_noise(self):
        # 2% better at pcie 0.35: below MIN_GAIN, so the default stays
        res, _ = self.run_with(lambda f, w: 51.0 if abs(f - 0.35) < 1e-6 else 50.0)
        self.assertEqual(res["settings"], {})

    def test_finds_pcie(self):
        res, _ = self.run_with(lambda f, w: 60.0 if abs(f - 0.35) < 1e-6 else 50.0)
        self.assertEqual(res["settings"], {"--pcie-frac": "0.35"})

    def test_fewer_workers(self):
        # a hybrid CPU: half the workers is 20% faster
        res, starts = self.run_with(lambda f, w: 60.0 if w == 3 else 50.0, workers=6)
        self.assertEqual(res["settings"].get("--pool-workers"), "3")
        # one start per worker count and the default's second, the sweep's, and the winner and the default once more
        self.assertEqual(len(starts), 2 + len(CAL.worker_candidates(6)) + 2)
        self.assertEqual([CAL.arg_value(a, "--pool-workers") for a in starts[-2:]], ["3", None])
        self.assertEqual(res["report"]["threads_confirm"], {"threads": 3, "gain": 1.2, "kept": True})

    def test_the_count_that_fits_one_l3_is_tried(self):
        # a Ryzen 9 7900: INFO pool_near=5, and only 5 threads are faster
        class Ryzen(FakeEngine):
            def __init__(self, *a):
                super().__init__(*a)
                self.info["pool_near"] = 5
        for eng, want in ((Ryzen, "5"), (FakeEngine, None)):               # (an engine that does not say: as before)
            res = CAL.measure(BASE, [[1], [2], [3]], lambda a: eng(a, lambda f, w: 60.0 if w == 5 else 50.0, 11),
                              say=lambda *_: None)
            self.assertEqual(res["settings"].get("--pool-workers"), want)

    def test_a_count_that_does_not_run_is_left_out(self):
        # 4 workers do not start: the PCIe share already confirmed stays, and 3 are still measured
        def start(args):
            if CAL.arg_value(args, "--pool-workers") == "4":
                raise RuntimeError("the engine exited")
            return FakeEngine(args, lambda f, w: (60.0 if abs(f - 0.35) < 1e-6 else 50.0) * (1.2 if w == 3 else 1.0))
        snaps = []
        res = CAL.measure(BASE, [[1], [2], [3]], start, say=lambda *_: None, on_progress=snaps.append)
        self.assertEqual(res["settings"], {"--pcie-frac": "0.35", "--pool-workers": "3"})
        self.assertEqual(res["report"]["threads_failed"], {"4": "the engine exited"})
        self.assertIn({"what": "CPU workers 4", "gain": None}, res["report"]["tried"])
        self.assertEqual(snaps[-1]["eta_s"] or 0, 0)

    def test_the_default_or_the_winner_not_running_again_keeps_the_default(self):
        for fail_at in (3, 4, 5, 6):                                       # (the starts after the sweep's and the first default)
            n = [0]

            def start(args):
                n[0] += 1
                if n[0] > fail_at:
                    raise RuntimeError("the engine exited")
                return FakeEngine(args, lambda f, w: (60.0 if abs(f - 0.35) < 1e-6 else 50.0) * (1.2 if w == 3 else 1.0))
            res = CAL.measure(BASE, [[1], [2], [3]], start, say=lambda *_: None)
            self.assertEqual(res["settings"], {"--pcie-frac": "0.35"}, fail_at)

    def test_a_lucky_start_is_measured_again(self):
        # 3 workers' first start 10% fast by chance, the second as slow as the default: not kept
        n = {"3": 0}

        def start(args):
            w = CAL.arg_value(args, "--pool-workers")
            if w == "3":
                n["3"] += 1
            lucky = 1.1 if w == "3" and n["3"] == 1 else 1.0
            return FakeEngine(args, lambda f, w: 50.0 * lucky)
        res = CAL.measure(BASE, [[1], [2], [3]], start, say=lambda *_: None)
        self.assertEqual(res["settings"], {})
        self.assertFalse(res["report"]["threads_confirm"]["kept"])
        self.assertEqual(res["report"]["gain"], 1.0)
        self.assertIn({"what": "CPU workers 3, measured again", "gain": 1.0}, res["report"]["tried"])

    def test_noise_alone_changes_nothing(self):
        # every setting the same speed, each request +-12% at random and prose half as fast as code: a single
        # measurement per value would crown one of them; the paired, confirmed one keeps the defaults
        # (about 1 run in 20 changes something; the single measurements before changed something in 60% of the runs)
        import random
        changed = 0
        for seed in range(100):
            res, _ = self.run_with(lambda f, w: 50.0, noise=random.Random(seed),
                                   prompt_speed=lambda first: 1.0 if first == 1 else 0.6)
            changed += bool(res["settings"])
        self.assertLessEqual(changed, 10)

    def test_real_gain_through_noise(self):
        # PCIe 0.35 really 20% faster, with the same noise: still found
        import random
        found = 0
        for seed in range(20):
            res, _ = self.run_with(lambda f, w: 60.0 if abs(f - 0.35) < 1e-6 else 50.0, noise=random.Random(seed),
                                   prompt_speed=lambda first: 1.0 if first == 1 else 0.6)
            found += res["settings"].get("--pcie-frac") == "0.35"
        self.assertGreaterEqual(found, 18)

    def test_a_warm_cache_favours_neither_side(self):
        # the second to answer a prompt is 20% faster, its experts being in VRAM already (an RTX 3070): three prompts
        # gave two of the three to one side, and "it must win every round" kept a real 10% about 1 time in 50
        import random

        class Warm(FakeEngine):
            was = None

            def generate(self, ids, max_new, sampling, cancel):
                yield from super().generate(ids, max_new, sampling, cancel)
                rate = (1.2 if self.was == ids else 1.0) * self.dice.gauss(1.0, 0.03)
                self.was = ids
                self.last["decode_ms"] /= rate

        def kept(gain, seed):
            Warm.dice = random.Random(seed)
            return CAL.measure(BASE, [[1], [2], [3]], lambda a: Warm(a, lambda f, w: 50.0 * (gain if f == 0.75 else 1.0),
                               info_workers=2), say=lambda *_: None, budget_s=None)["settings"].get("--pcie-frac")
        self.assertGreaterEqual(sum(kept(1.1, i) == "0.75" for i in range(20)), 18)
        self.assertLessEqual(sum(kept(1.0, i) is not None for i in range(20)), 2)

    def test_a_prompt_that_failed_once_is_left_out(self):
        self.assertEqual(CAL.as_one([4.0, 9.0, 5.0], [9.0, 0.0, 5.0]), [6.0, 0.0, 5.0])

    def test_out_of_time_keeps_defaults(self):
        # a clock that jumps a minute per reading: the budget runs out in the sweep, nothing is kept, workers not run
        t = [0.0]

        def clock():
            t[0] += 60.0
            return t[0]
        res, starts = self.run_with(lambda f, w: 60.0 if abs(f - 0.55) < 1e-6 else 50.0, clock=clock, budget_s=200)
        self.assertEqual(res["settings"], {})
        self.assertEqual(res["report"]["out_of_time"], "sweep")
        self.assertEqual(len(starts), 1)

    def test_report_says_before_and_after(self):
        # the Models page's result: the speed before (the defaults) and after, and each value tried against the defaults
        def speed(f, w):
            return 50.0 * (1.2 if abs(f - 0.35) < 1e-6 else 1.0)
        res, _ = self.run_with(speed)
        rep = res["report"]
        self.assertEqual(res["settings"], {"--pcie-frac": "0.35"})
        self.assertAlmostEqual(rep["gain"], 1.2, places=2)
        self.assertAlmostEqual(rep["tok_s"], 60.0, delta=0.2)
        self.assertAlmostEqual(rep["default_tok_s"], 50.0, delta=0.2)
        self.assertIn({"what": "PCIe share 0.35", "gain": 1.2}, rep["tried"])
        self.assertTrue(any(x["what"].startswith("CPU workers ") for x in rep["tried"]))
        self.assertEqual((rep["confirm"]["what"], rep["confirm"]["kept"]), ("PCIe share 0.35", True))

    def test_report_when_the_defaults_stay(self):
        res, _ = self.run_with(lambda f, w: 50.0)
        rep = res["report"]
        self.assertEqual((res["settings"], rep["gain"]), ({}, 1.0))
        self.assertEqual(rep["tok_s"], rep["default_tok_s"])
        self.assertAlmostEqual(rep["tok_s"], 50.0, delta=0.2)

    def test_at_defaults(self):
        self.assertTrue(CAL.at_defaults(CAL.apply(BASE, {})))
        self.assertFalse(CAL.at_defaults(CAL.apply(BASE, {"--pcie-frac": "0.35"})))
        self.assertEqual(CAL.tuning_of(CAL.apply(BASE, {"--pcie-frac": "0.35"}))["--pcie-frac"], "0.35")

    def test_old_calibration_is_the_baseline_reset(self):
        # a config tuned earlier: the measurement starts from the product defaults, not from those values
        base = CAL.apply(BASE, {"--pcie-frac": "0.20", "--pool-workers": "3", "--spec-min-p": "0.70"})
        _, starts = self.run_with(lambda f, w: 50.0, base=base)
        self.assertIsNone(CAL.arg_value(starts[0], "--pcie-frac"))
        self.assertIsNone(CAL.arg_value(starts[0], "--pool-workers"))
        self.assertIsNone(CAL.arg_value(starts[0], "--spec-min-p"))   # (a floor from before the engine sized the windows)

    def test_apply(self):
        a = CAL.apply(BASE, {"--pcie-frac": "0.35", "--pool-workers": "4"})
        self.assertEqual(CAL.arg_value(a, "--pcie-frac"), "0.35")
        self.assertEqual(CAL.arg_value(a, "--pool-workers"), "4")
        b = CAL.apply(a, {})                                # back to the defaults
        self.assertIsNone(CAL.arg_value(b, "--pcie-frac"))
        self.assertIsNone(CAL.arg_value(b, "--pool-workers"))

    def test_the_defaults_run_as_the_engine_runs_them(self):
        # an RTX 50 with DFlash 2 (generate.cpp's PcieAuto): INFO says 0, then the engine takes a share of its own - the
        # share the tuning named for the defaults held it at 0, and any fixed one "won"
        class Auto(FakeEngine):
            def __init__(self, *a):
                super().__init__(*a)
                self.info["pcie_frac"], self.answers = 0.0, 0

            def generate(self, ids, max_new, sampling, cancel):
                self.answers += 1
                own = 0.25 if self.answers > 4 else 0.0
                sampling = dict(sampling, strata_tune={"pcie_frac": own, **(sampling.get("strata_tune") or {})})
                yield from super().generate(ids, max_new, sampling, cancel)
        res = CAL.measure(BASE, [[1], [2], [3]],
                          lambda a: Auto(a, lambda f, w: {0.0: 69.0, 0.25: 79.6, 0.35: 78.0}.get(f, 70.0)),
                          say=lambda *_: None)
        self.assertEqual(res["settings"], {})
        self.assertAlmostEqual(res["report"]["tried"][0]["gain"], 78.0 / 79.6, places=2)

    def slow_pc(self, tok_s, load_s, **kw):
        """A run on a PC that writes at tok_s and loads in load_s, by its own clock: (the result, its seconds)."""
        t = [0.0]

        class Slow(FakeEngine):
            def __init__(self, *a):
                super().__init__(*a)
                t[0] += load_s

            def generate(self, ids, max_new, sampling, cancel):
                yield from super().generate(ids, max_new, sampling, cancel)
                t[0] += self.last["decode_ms"] / 1000.0 + 0.3
        res = CAL.measure(BASE, [[1], [2], [3]],
                          lambda a: Slow(a, lambda f, w: tok_s * (1.2 if abs(f - 0.35) < 1e-6 else 1.0)),
                          say=lambda *_: None, clock=lambda: t[0], **kw)
        return res, t[0]

    def test_a_slow_pc_keeps_what_it_confirmed_in_the_budget(self):
        # at 12 tok/s the setup's 8 minutes ended in the sweep, with nothing kept
        for tok_s, load_s in ((60, 15), (25, 25), (12, 40), (8, 45)):
            res, took = self.slow_pc(tok_s, load_s)
            self.assertEqual(res["settings"], {"--pcie-frac": "0.35"}, tok_s)
            self.assertLess(took, CAL.MAX_SECONDS + 30, tok_s)
        self.assertEqual(res["report"]["out_of_time"], "threads")
        res, took = self.slow_pc(4, 60)                                    # (time for one value only)
        self.assertEqual(res["report"]["out_of_time"], "sweep")
        self.assertLess(took, CAL.MAX_SECONDS + 30)

    def test_the_estimate_is_near_the_run(self):
        for tok_s, load_s in ((90, 12), (40, 20), (12, 40), (8, 45)):
            _, took = self.slow_pc(tok_s, load_s, budget_s=None)
            self.assertLess(abs(CAL.estimate_s("qwen", tok_s, load_s) - took - load_s), 0.15 * took)   # (+ the model back)
            self.assertLess(took, 12 * 60)
        self.assertIsNone(CAL.estimate_s("qwen", None, 20))
        self.assertIsNone(CAL.estimate_s("llama", 40, 20))

    def test_another_moe_model_is_tuned_as_gemma_4(self):
        cfg = {"exe": "x", "args": G4_BASE, "tokenizer": "t", "installer": {"family": "moe"}}
        with unittest.mock.patch.object(CAL, "prompt_ids", return_value=[[1], [2], [3]]), \
                unittest.mock.patch.object(CAL, "measure", return_value={}) as m:
            CAL.run(cfg, say=lambda *_: None, start_engine=lambda a: None)
        self.assertEqual(m.call_args.kwargs["family"], "gemma4")
        self.assertFalse(CAL.at_defaults(G4_BASE + ["--cpu-threads", "0"], "moe"))

    def test_worker_candidates(self):
        self.assertEqual(CAL.worker_candidates(6), [6, 4, 3])
        self.assertEqual(CAL.worker_candidates(23), [23, 15, 12])
        self.assertEqual(CAL.worker_candidates(3), [3, 2])
        self.assertEqual(CAL.worker_candidates(1), [1])
        # the count that fits on one L3 of a Ryzen 9, or on the P-cores, in place of the nearest: as many starts as before
        self.assertEqual(CAL.worker_candidates(11, 5), [11, 7, 5])         # Ryzen 9 7900
        self.assertEqual(CAL.worker_candidates(15, 7), [15, 10, 7])        # Ryzen 9 7950X
        self.assertEqual(CAL.worker_candidates(18, 7), [18, 12, 7])        # Core i9-14900K
        self.assertEqual(CAL.worker_candidates(8, 5), [8, 5, 4])           # Core Ultra 9 285H: there already
        self.assertEqual(CAL.worker_candidates(5, 5), [5, 3, 2])           # the default itself

    def test_pick(self):
        self.assertEqual(CAL.pick({"a": [50, 51, 49], "b": [53, 52, 60]}, "a"), "b")
        self.assertEqual(CAL.pick({"a": [50, 51, 49], "b": [51, 51.5, 51]}, "a"), "a")
        self.assertEqual(CAL.pick({}, "a"), "a")


class FakeGemma:
    """mantissa-gemma4: speed = f(lane on, MTP floor, lane threads); the lane and the floor per request."""

    def __init__(self, args, speed, threads=8, mtp=True, starts=None):
        t = CAL.arg_value(args, "--cpu-threads")
        self.threads = int(t) if t else threads
        self.info = {"engine_kind": "gemma4", "cpu_lane": self.threads, "mtp": int(mtp), "mtp_min_p": "0.60",
                     "tune": "cpu_lane,mtp_min_p"}
        self.speed, self.last, self.proc = speed, {}, None
        if starts is not None:
            starts.append(list(args))

    def generate(self, ids, max_new, sampling, cancel):
        tune = sampling.get("strata_tune") or {}
        lane = tune.get("cpu_lane", 1) != 0 and self.threads > 0
        rate = self.speed(lane, tune.get("mtp_min_p", 0.6), self.threads)
        for _ in range(max_new):
            yield 1
        self.last = {"generated": max_new, "decode_ms": max_new / rate * 1000.0}


class FakeInkling(FakeEngine):
    def __init__(self, args, speed, starts):
        t = CAL.arg_value(args, "--threads")
        self.threads = int(t) if t else 12
        self.info = {"engine_kind": "ik2", "threads": self.threads}
        self.speed, self.last, self.proc = speed, {}, None
        self.noise = self.prompt_speed = None
        starts.append(list(args))

    def generate(self, ids, max_new, sampling, cancel):
        rate = self.speed(self.threads)
        for _ in range(max_new):
            yield 1
        self.last = {"generated": max_new, "decode_ms": max_new / rate * 1000.0}


G4_BASE = ["--model", "m.gguf", "--max-context", "8192", "--mtp", "mtp.gguf"]


class CalibrateGemma(unittest.TestCase):
    def run_with(self, speed, mtp=True, base=G4_BASE):
        starts = []
        res = CAL.measure(base, [[1], [2], [3]], lambda a: FakeGemma(a, speed, 8, mtp, starts), say=lambda *_: None,
                          family="gemma4")
        return res, starts

    def test_lane_off_when_it_loses(self):
        # UD-Q2_K_XL on the laptop: 85 tok/s with the lane off, 50 with it on - off, and no thread count measured
        res, starts = self.run_with(lambda lane, p, t: 50.0 if lane else 85.0)
        self.assertEqual(res["settings"], {"--cpu-threads": "0"})
        self.assertEqual(len(starts), 1)
        self.assertEqual(CAL.apply(G4_BASE, res["settings"], "gemma4")[-2:], ["--cpu-threads", "0"])

    def test_lane_kept_threads_tuned(self):
        # the lane a gain, and 4 threads 20% faster than 8 (a hybrid CPU's efficiency cores)
        res, starts = self.run_with(lambda lane, p, t: (60.0 if t == 4 else 50.0) if lane else 40.0)
        self.assertEqual(res["settings"], {"--cpu-threads": "4"})
        self.assertEqual(len(starts), 1 + len(CAL.worker_candidates(8)) + 1 + 2)

    def test_mtp_floor(self):
        res, _ = self.run_with(lambda lane, p, t: 60.0 if abs(p - 0.8) < 1e-6 else 50.0)
        self.assertEqual(res["settings"], {"--mtp-min-p": "0.80"})

    def test_no_mtp_no_floor(self):
        seen = []
        res, _ = self.run_with(lambda lane, p, t: seen.append(p) or 50.0, mtp=False)
        self.assertEqual(res["settings"], {})
        self.assertEqual(set(seen), {0.6})
        self.assertNotIn("mtp_min_p", res["report"]["default"])

    def test_old_settings_reset(self):
        base = G4_BASE + ["--cpu-threads", "0", "--mtp-min-p", "0.4"]
        _, starts = self.run_with(lambda lane, p, t: 50.0, base=base)
        self.assertIsNone(CAL.arg_value(starts[0], "--cpu-threads"))
        self.assertIsNone(CAL.arg_value(starts[0], "--mtp-min-p"))


class CalibrateInkling(unittest.TestCase):
    def test_threads(self):
        starts = []
        res = CAL.measure(["--model", "m.gguf", "--threads", "6"], [[1], [2], [3]],
                          lambda a: FakeInkling(a, lambda t: 40.0 if t == 8 else 35.0, starts), say=lambda *_: None,
                          family="ik2")
        self.assertEqual(res["settings"], {"--threads": "8"})
        self.assertIsNone(CAL.arg_value(starts[0], "--threads"))      # measured from the engine's own count (12)
        self.assertEqual(len(starts), 1 + len(CAL.worker_candidates(12)) + 1 + 2)


class CalibrateMistral(unittest.TestCase):
    def test_threads(self):
        """Mistral 5 Nano: its CPU threads alone, from the count its engine picked (INFO cpu_threads)."""
        starts, best = [], next(n for n in CAL.worker_candidates(8) if n != 8)

        class Fake(FakeInkling):
            def __init__(self, args, speed, starts):
                super().__init__(["--threads", CAL.arg_value(args, "--cpu-threads") or "8"], speed, [])
                self.info = {"engine_kind": "mistral5", "cpu_threads": self.threads}
                starts.append(list(args))

        base = ["--model", "m.gguf", "--mtp", "mtp.gguf"]
        res = CAL.measure(base + ["--cpu-threads", "3"], [[1], [2], [3]],
                          lambda a: Fake(a, lambda t: 40.0 if t == best else 35.0, starts), say=lambda *_: None, family="mistral5")
        self.assertEqual(res["settings"], {"--cpu-threads": str(best)})
        self.assertIsNone(CAL.arg_value(starts[0], "--cpu-threads"))
        self.assertEqual(CAL.apply(base, res["settings"], "mistral5"), base + ["--cpu-threads", str(best)])
        self.assertFalse(CAL.at_defaults(base + ["--cpu-threads", "6"], "mistral5"))
        self.assertEqual(CAL.estimate_s("mistral5", 40, 10), CAL.estimate_s("ik2", 40, 10))


class SetupIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = {k: os.environ.get(k) for k in ("APPDATA", "XDG_CONFIG_HOME")}
        os.environ["APPDATA"] = self.tmp.name
        os.environ["XDG_CONFIG_HOME"] = self.tmp.name
        import setup as S
        self.S = S
        self.saved = (S.gpu_info, S.cpu_info, S.ram_gb, CAL.run)
        S.gpu_info = lambda pick=None: {"name": "RTX Test", "vram_gb": 12.0, "arch": "120", "count": 1, "index": 0}
        S.cpu_info = lambda: ("Test CPU", True, True)
        S.ram_gb = lambda: 64.0

    def tearDown(self):
        self.S.gpu_info, self.S.cpu_info, self.S.ram_gb, CAL.run = self.saved
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_calibrate_config_writes_and_remembers(self):
        cfg_path = Path(self.tmp.name) / "qwen4-35b.json"
        cfg = {"exe": "x", "args": list(BASE), "model_name": "qwen4-35b-a3b"}
        cfg_path.write_text(json.dumps(cfg))
        CAL.run = lambda c, say=print, start_engine=None: {"settings": {"--pcie-frac": "0.20"}, "report": {"tok_s": 61.2}}
        self.assertTrue(self.S.calibrate_config(cfg_path))
        written = json.loads(cfg_path.read_text())
        self.assertEqual(CAL.arg_value(written["args"], "--pcie-frac"), "0.20")
        saved = self.S.saved_calibration(written)
        self.assertEqual(saved["settings"], {"--pcie-frac": "0.20"})
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()       # (which Mantissa measured it)
        self.assertEqual((written["installer"]["tuned"]["version"], saved["version"]), (version, version))
        # another model on the same PC has no calibration yet
        self.assertIsNone(self.S.saved_calibration({**written, "model_name": "swift-iq2_xs"}))
        # another context size is another key (its KV cache changes the expert cache)
        other = dict(written, args=CAL.with_arg(written["args"], "--max-context", "131072"))
        self.assertIsNone(self.S.saved_calibration(other))

    def test_calibrate_config_keeps_its_result_in_the_config(self):
        # an earlier tuning's PCIe share, put back to the default by this one: said as a change
        cfg_path = Path(self.tmp.name) / "qwen4-35b.json"
        cfg_path.write_text(json.dumps({"exe": "x", "args": CAL.apply(BASE, {"--pcie-frac": "0.35"}),
                                        "model_name": "qwen4-35b-a3b"}))
        CAL.run = lambda c, say=print, start_engine=None: {
            "settings": {}, "family": "qwen",
            "report": {"tok_s": 77.4, "default_tok_s": 77.4, "gain": 1.0, "tried": [{"what": "PCIe share 0.35", "gain": 1.105}],
                       "confirm": {"what": "PCIe share 0.35, draft floor 0.7", "rounds": [1.073, 1.078, 0.996], "kept": False}}}
        self.assertTrue(self.S.calibrate_config(cfg_path))
        t = json.loads(cfg_path.read_text())["installer"]["tuned"]
        self.assertEqual((t["tok_s"], t["default_tok_s"], t["settings"]), (77.4, 77.4, {}))
        self.assertEqual(t["changed"], [{"flag": "--pcie-frac", "label": "PCIe share", "from": "0.35", "to": None}])
        self.assertFalse(t["confirm"]["kept"])
        self.assertIsInstance(t["time"], int)
        # Reset to defaults forgets it for this PC
        written = json.loads(cfg_path.read_text())
        self.assertIsNotNone(self.S.saved_calibration(written))
        self.assertTrue(self.S.forget_calibration(written))
        self.assertIsNone(self.S.saved_calibration(written))
        self.assertFalse(self.S.forget_calibration(written))
        self.S.remember_calibration(written, {"--pcie-frac": "0.35"})                  # (Undo this tuning)
        self.assertEqual(self.S.saved_calibration(written)["settings"], {"--pcie-frac": "0.35"})

    def test_calibrate_config_switches_the_drafter(self):
        # the Models page's tuning found the MTP drafter faster: Drafting switched as the page does, said as a change,
        # and the drafter alternative read from the config
        d = Path(self.tmp.name)
        (d / "pack" / "mtp").mkdir(parents=True)
        (d / "pack" / "mtp" / "dense.txt").write_text("x")
        (d / "df").mkdir()
        args = ["--pack", str(d / "pack"), "--spec", "8", "--max-context", "8192", "--mtp", str(d / "pack" / "mtp"),
                "--dflash2", str(d / "df"), "--spec-min-p", "0.5"]
        cfg_path = d / "mantissa-qwen4-35b.json"
        cfg_path.write_text(json.dumps({"exe": "x", "args": args, "model_name": "qwen4-35b-a3b", "gpu": [0]}))
        alt = CAL.drafter_alternative(json.loads(cfg_path.read_text()))
        self.assertEqual((alt["current"], alt["other"]), ("dflash2", "mtp"))
        self.assertNotIn("--dflash2", alt["args"])
        seen = {}

        def fake_run(c, say=print, start_engine=None, **kw):
            seen.update(kw)
            return {"settings": {}, "family": "qwen", "draft": "mtp",
                    "report": {"tok_s": 60.0, "default_tok_s": 50.0, "gain": 1.2,
                               "drafter": {"current": "dflash2", "other": "mtp", "gain": 1.2, "kept": True}}}
        CAL.run = fake_run
        self.assertTrue(self.S.calibrate_config(cfg_path, drafters=True))
        self.assertTrue(seen.get("drafters"))
        written = json.loads(cfg_path.read_text())
        self.assertNotIn("--dflash2", written["args"])
        self.assertEqual(written["dflash2_off"][:2], ["--dflash2", str(d / "df")])
        t = written["installer"]["tuned"]
        self.assertEqual(t["changed"][0], {"flag": "drafting", "label": "Drafting", "from": "dflash2", "to": "mtp"})
        self.assertTrue(t["drafter"]["kept"])
        # the server's Undo sees it as still undoable
        sys.path.insert(0, str(ROOT / "serve"))
        from serve import server as SV
        self.assertTrue(SV.can_undo_tuning(written))

    def test_a_setting_saved_while_it_runs_is_kept(self):
        # (the thinking budget and a new API key are written into the config from the page: the tuning put the file it had
        #  read at its start back over them)
        cfg_path = Path(self.tmp.name) / "qwen4-35b.json"
        cfg = {"exe": "x", "args": list(BASE), "model_name": "m", "thinking_budget": 4096, "api_key": "old"}

        def during(fail):
            def run(c, say=print, start_engine=None):
                cfg_path.write_text(json.dumps(dict(cfg, thinking_budget=16384, api_key="new")))
                if fail:
                    raise RuntimeError("out of memory")
                return {"settings": {"--pcie-frac": "0.35"}, "report": {"tok_s": 60.0}}
            return run
        for fail in (False, True):
            cfg_path.write_text(json.dumps(cfg))
            CAL.run = during(fail)
            self.assertEqual(self.S.calibrate_config(cfg_path), not fail)
            now = json.loads(cfg_path.read_text())
            self.assertEqual((now["thinking_budget"], now["api_key"]), (16384, "new"))
            self.assertEqual(CAL.arg_value(now["args"], "--pcie-frac"), None if fail else "0.35")
            self.assertEqual("failed" in now["installer"]["tuned"], fail)

    def test_the_other_engine_picked_while_it_runs(self):
        # (llama.cpp chosen from the page meanwhile: what was measured on Mantissa's engine is not written to it)
        cfg_path = Path(self.tmp.name) / "qwen4-35b.json"
        cfg = {"exe": "x", "args": list(BASE), "model_name": "m"}
        cfg_path.write_text(json.dumps(cfg))
        import engine_choice as EC
        now = {**cfg, EC.KEY: {"args": [], "on": True}}

        def run(c, say=print, start_engine=None):
            cfg_path.write_text(json.dumps(now))
            return {"settings": {"--pcie-frac": "0.35"}, "report": {"tok_s": 60.0}}
        CAL.run = run
        was, EC.on_llama = EC.on_llama, lambda c: EC.KEY in c
        try:
            self.assertFalse(self.S.calibrate_config(cfg_path))
        finally:
            EC.on_llama = was
        self.assertEqual(json.loads(cfg_path.read_text()), now)

    @staticmethod
    def gemma(quant, *args):
        return {"exe": "x", "args": G4_BASE + list(args), "model_name": "gemma-4-26b-a4b",
                "installer": {"family": "gemma4", "quant": quant}}

    def test_a_quant_has_its_own_tuning(self):
        # the CPU lane: off is faster on UD-Q2_K_XL, much slower on UD-Q6_K - and both are gemma-4-26b-a4b
        cfg_path = Path(self.tmp.name) / "q2.json"
        cfg_path.write_text(json.dumps(self.gemma("UD-Q2_K_XL")))
        CAL.run = lambda c, say=print, start_engine=None: {"settings": {"--cpu-threads": "0"}, "family": "gemma4", "report": {}}
        self.S.calibrate_config(cfg_path)
        self.assertEqual(self.S.saved_calibration(self.gemma("UD-Q2_K_XL"))["settings"], {"--cpu-threads": "0"})
        self.assertIsNone(self.S.saved_calibration(self.gemma("UD-Q6_K")))
        # a first setup of UD-Q6_K starts from UD-Q2_K_XL's config, without what was tuned on it; by hand, it stays
        tuned = json.loads(cfg_path.read_text())
        self.assertEqual(self.S.untuned_args(tuned), G4_BASE)
        del tuned["installer"]["tuned"]                                    # (put in by a setup: only the PC's record says)
        self.assertEqual(self.S.untuned_args(tuned), G4_BASE)
        by_hand = self.gemma("UD-Q2_K_XL", "--cpu-threads", "6")
        self.assertEqual(self.S.untuned_args(by_hand), by_hand["args"])

    def test_another_models_key_is_as_it_was(self):
        # (its model_name says the quant: llama.cpp's models are not all tuned again after an update)
        cfg = {"args": BASE, "model_name": "muse-glimmer-iq3_xxs", "installer": {"family": "llama", "quant": "IQ3_XXS"}}
        self.assertTrue(self.S.hardware_key(cfg).endswith("|text"))

    def test_failed_calibration_keeps_defaults(self):
        cfg_path = Path(self.tmp.name) / "qwen4-35b.json"
        cfg_path.write_text(json.dumps({"exe": "x", "args": list(BASE), "model_name": "m"}))

        def boom(*a, **k):
            raise RuntimeError("the engine exited before it was ready")
        CAL.run = boom
        self.assertFalse(self.S.calibrate_config(cfg_path))
        self.assertEqual(json.loads(cfg_path.read_text())["args"], BASE)
        self.assertIn("exited", json.loads(cfg_path.read_text())["installer"]["tuned"]["failed"])   # (said on the page)
        self.assertIsNone(self.S.saved_calibration({"args": BASE, "model_name": "m"}))


class SetupStep(unittest.TestCase):
    """mantissa.py's pc_tuning: the setup's last, optional step."""

    def setUp(self):
        SetupIntegration.setUp(self)
        import argparse
        import mantissa as M
        self.M = M
        self.calls = []
        self.saved_cc = self.S.calibrate_config
        self.S.calibrate_config = lambda p: self.calls.append(p) or True
        self.cfg_path = Path(self.tmp.name) / "qwen4-35b.json"
        self.cfg_path.write_text(json.dumps({"exe": "x", "args": list(BASE), "model_name": "qwen4-35b-a3b"}))
        self.a = lambda **k: argparse.Namespace(**{"yes": True, "keep_config": False, "tune_pc": False,
                                                  "no_tune_pc": False, **k})

    def tearDown(self):
        self.S.calibrate_config = self.saved_cc
        SetupIntegration.tearDown(self)

    def test_not_now_by_default(self):
        self.assertEqual(self.M.pc_tuning(self.a(), self.cfg_path), self.cfg_path)
        self.assertEqual(self.calls, [])

    def test_asked_for(self):
        self.M.pc_tuning(self.a(tune_pc=True), self.cfg_path)
        self.assertEqual(self.calls, [self.cfg_path])

    def test_models_page_download_skips(self):
        self.M.pc_tuning(self.a(tune_pc=True, keep_config=True), self.cfg_path)
        self.assertEqual(self.calls, [])

    def test_earlier_tuning_applied_again(self):
        cfg = json.loads(self.cfg_path.read_text())
        st = self.S.load_settings()
        st.setdefault("calibration", {})[self.S.hardware_key(cfg)] = {"settings": {"--pcie-frac": "0.35"}, "date": "x"}
        self.S.save_settings(st)
        self.M.pc_tuning(self.a(), self.cfg_path)
        self.assertEqual(self.calls, [])
        self.assertEqual(CAL.arg_value(json.loads(self.cfg_path.read_text())["args"], "--pcie-frac"), "0.35")


class Drafter(unittest.TestCase):
    """2.0.5: DFlash 2 against the MTP drafter (a restart each), and the default and a candidate alternating prompt by
    prompt."""

    DF = BASE[:2] + ["--spec", "8", "--max-context", "8192", "--mtp", "m", "--dflash2", "d"]
    MTP = BASE[:2] + ["--spec", "5", "--max-context", "8192", "--mtp", "m"]

    def run_drafter(self, df_speed, mtp_speed, noise=None):
        starts = []

        def speed_of(args):
            fast = df_speed if "--dflash2" in args else mtp_speed
            return lambda f, w: fast
        res = CAL.measure(self.DF, [[1], [2], [3]],
                          lambda a: FakeEngine(a, speed_of(a), 6, starts, noise),
                          say=lambda *_: None, drafter={"current": "dflash2", "other": "mtp", "args": self.MTP})
        return res, starts

    def test_mtp_kept_when_faster(self):
        # an RTX 30 card where DFlash 2's block costs more than it saves: the MTP drafter 20% faster
        res, starts = self.run_drafter(50.0, 60.0)
        self.assertEqual(res["draft"], "mtp")
        self.assertTrue(res["report"]["drafter"]["kept"])
        self.assertAlmostEqual(res["report"]["gain"], 1.2, places=2)
        self.assertAlmostEqual(res["report"]["default_tok_s"], 50.0, delta=0.3)
        # DFlash 2, MTP, DFlash 2 again, then MTP for the knobs
        self.assertEqual(["--dflash2" in a for a in starts[:4]], [True, False, True, False])
        self.assertIn({"what": "Drafting MTP", "gain": 1.2}, res["report"]["tried"])

    def test_current_drafter_stays_when_close(self):
        res, starts = self.run_drafter(60.0, 61.5)       # 2.5%: under DRAFT_MARGIN
        self.assertIsNone(res["draft"])
        self.assertFalse(res["report"]["drafter"]["kept"])
        self.assertEqual(["--dflash2" in a for a in starts[:3]], [True, False, True])

    def test_noise_does_not_switch_drafters(self):
        import random
        switched = 0
        for seed in range(40):
            res, _ = self.run_drafter(50.0, 50.0, noise=random.Random(seed))
            switched += res["draft"] is not None
        self.assertLessEqual(switched, 2)

    def test_drafter_that_does_not_start(self):
        starts = []

        def start(a):
            if "--dflash2" not in a:
                raise RuntimeError("the engine exited before it was ready")
            return FakeEngine(a, lambda f, w: 50.0, 6, starts)
        res = CAL.measure(self.DF, [[1], [2], [3]], start, say=lambda *_: None,
                          drafter={"current": "dflash2", "other": "mtp", "args": self.MTP})
        self.assertIsNone(res["draft"])
        self.assertIn("exited", res["report"]["drafter"]["error"])

    def test_pairs_alternate_prompt_by_prompt(self):
        order = []

        class Eng:
            info, last, proc = {}, {}, None

            def generate(self, ids, max_new, sampling, cancel):
                order.append((ids[0], (sampling.get("strata_tune") or {}).get("x", 0)))
                self.last = {"decode_ms": 1000.0}
                yield from [1] * 20
        s = CAL.Session(Eng(), [[1], [2], [3]])
        s.rates_pair({"x": 0}, {"x": 1})
        self.assertEqual(order, [(1, 0), (1, 1), (2, 1), (2, 0), (3, 0), (3, 1)])

    def test_steps_show_the_drafter(self):
        self.assertIn("drafter", [x["id"] for x in CAL.initial_steps("qwen", drafter=True)])
        self.assertNotIn("drafter", [x["id"] for x in CAL.initial_steps("qwen")])


class LiveTuningTests(unittest.TestCase):
    """Live progress snapshots, unlimited budget, safe Cancel, and tools/tune_web.py."""

    def test_progress_plan_eta_and_unlimited_budget(self):
        snaps = []
        t = [0.0]

        def clock():
            t[0] += 5.0
            return t[0]

        res = CAL.measure(
            BASE, [[1], [2], [3]],
            lambda a: FakeEngine(a, lambda f, w: 60.0 if abs(f - 0.35) < 1e-6 else 50.0, 6),
            say=lambda *_: None, budget_s=None, clock=clock, on_progress=snaps.append,
        )
        self.assertEqual(res["settings"].get("--pcie-frac"), "0.35")
        self.assertNotIn("out_of_time", res["report"])
        self.assertGreater(len(snaps), 10)
        # Complete step list shown upfront once engine loads
        step_ids = [s["id"] for s in snaps[-1]["steps"]]
        self.assertEqual(step_ids, ["prep", "baseline", "knob_pcie_frac", "confirm", "threads", "save"])
        # Dynamic ETA produced during running steps and baseline/best speeds populated
        self.assertTrue(any(s["eta_s"] is not None and s["eta_s"] > 0 for s in snaps if s["phase"] == "running"))
        self.assertTrue(any(st.get("rem_s") and st.get("ends_in_s") for s in snaps for st in s["steps"] if st["state"] == "run"))
        self.assertTrue(any(st.get("ends_in_s") for s in snaps for st in s["steps"] if st["state"] == "wait"))
        self.assertAlmostEqual(snaps[-1]["baseline_tok_s"], 50.0, delta=0.5)
        self.assertAlmostEqual(snaps[-1]["best_tok_s"], 60.0, delta=0.5)

    def test_cancel_stops_cleanly_and_leaves_config_untouched(self):
        import threading
        cancel = threading.Event()
        calls = [0]

        def speed(f, w):
            calls[0] += 1
            if calls[0] >= 4:
                cancel.set()
            return 50.0

        with self.assertRaises(CAL.Cancelled):
            CAL.measure(BASE, [[1], [2], [3]], lambda a: FakeEngine(a, speed, 6),
                        say=lambda *_: None, budget_s=None, cancel=cancel)
        # Through setup.calibrate_config: previous config stays 100% untouched
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "mantissa-qwen4-35b.json"
            orig = json.dumps({"exe": "x", "args": CAL.apply(BASE, {"--pcie-frac": "0.35"}),
                               "model_name": "qwen4-35b-a3b"}, indent=1)
            cfg_path.write_text(orig, encoding="utf-8")
            import setup as S
            saved_run = CAL.run
            try:
                def raise_cancel(*a, **k):
                    raise CAL.Cancelled()
                CAL.run = raise_cancel
                self.assertFalse(S.calibrate_config(cfg_path, cancel=cancel, budget_s=None))
            finally:
                CAL.run = saved_run
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), orig)

    def test_tune_web_server_and_cancel(self):
        import urllib.request
        import tune_web
        with tempfile.TemporaryDirectory() as td:
            ready = Path(td) / "ready.json"
            board = tune_web.TuneBoard("Qwen3.8-Flash-Next", "ISTA-DASLab GSQ-RCO IQ2_XS")
            srv = tune_web.TuneServer(board, ready_path=str(ready), app_token="secret-app-token-123456")
            url = srv.start()
            try:
                note = json.loads(ready.read_text(encoding="utf-8"))
                self.assertEqual((note["state"], note["url"]), ("setup", url))
                base, tok = url.split("/?t=")
                # HTML page loads
                html_txt = urllib.request.urlopen(url, timeout=5).read().decode("utf-8")
                self.assertIn("Cancel tuning", html_txt)
                # /api/state requires token and returns initial snapshot
                req = urllib.request.Request(f"{base}/api/state?rev=-1", headers={"X-Tune-Token": tok})
                snap = json.loads(urllib.request.urlopen(req, timeout=5).read())
                self.assertEqual((snap["model"], snap["phase"]), ("Qwen3.8-Flash-Next", "running"))
                # POST /api/cancel sets board.cancel
                creq = urllib.request.Request(f"{base}/api/cancel", method="POST", data=b"{}",
                                              headers={"X-Tune-Token": tok, "Content-Type": "application/json"})
                out = json.loads(urllib.request.urlopen(creq, timeout=5).read())
                self.assertTrue(out["cancelling"])
                self.assertTrue(board.cancel.is_set())
                # POST /api/app/quit sets app_quit
                qreq = urllib.request.Request(f"{base}/api/app/quit", method="POST", data=b"{}",
                                              headers={"X-Mantissa-App": "secret-app-token-123456",
                                                       "Content-Type": "application/json"})
                qout = json.loads(urllib.request.urlopen(qreq, timeout=5).read())
                self.assertTrue(qout["stopping"])
                self.assertTrue(board.app_quit.is_set())
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()

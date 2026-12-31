"""tools/engine_choice.py and tools/llama_settings.py: a model switched to llama.cpp and back with each engine's settings
kept, what llama.cpp can run, a setup or another quant after the switch, and llama.cpp's settings as its arguments.  Small
GGUF headers and a stand-in llama-server: no model, no GPU.

    python -m unittest tools.test_engine_choice
"""
from __future__ import annotations

import copy
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import engine_choice as EC  # noqa: E402
import llama_settings as LS  # noqa: E402
import llamacpp as L  # noqa: E402
from serve import models as M  # noqa: E402

Q4_K, TQ2_T = 12, 144


def gguf(path: Path, arch: str, tensors=(("blk.0.ffn_down.weight", Q4_K),), **kv) -> Path:
    """A GGUF's header: its architecture, some of its numbers, its tensors (name, type)."""
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    out = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv) + 1)
    out += text("general.architecture") + struct.pack("<I", 8) + text(arch)
    for k, v in kv.items():
        out += text(f"{arch}.{k}") + struct.pack("<II", 4, v)
    for i, (name, kind) in enumerate(tensors):
        out += text(name) + struct.pack("<IQQIQ", 2, 256, 1, kind, i * 1024)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out + b"\0" * 64)
    return path


def llama_here(test: unittest.TestCase, d: Path, tag=L.TAG, options=()) -> Path:
    """A llama.cpp in `d`, as installed: its program is an empty file."""
    home = d / "build-llama"
    home.mkdir()
    L.exe(home).write_bytes(b"")
    (home / "BUILD.json").write_text(json.dumps({"tag": tag, "version": "1.2.0"}))
    for p in (mock.patch.object(L, "HOME", home), mock.patch.object(L, "options", return_value=frozenset(options)),
              mock.patch.object(L, "unsupported", return_value=None)):
        p.start()
        test.addCleanup(p.stop)
    return home


def qwen(d: Path, name="Qwen4-35B-A3B-UD-Q4_K_S", types=Q4_K, **more) -> dict:
    """A Qwen4 config as the setup writes it: its own engine, the pack, the MTP drafter and the image encoder."""
    model = d / name
    pack = model / "pack"
    (pack / "mtp").mkdir(parents=True)
    (pack / "mtp" / "dense.txt").write_text("d\n")
    mm = model / "mmproj-F16.gguf"
    mm.write_bytes(b"m")
    f = gguf(model / f"{name}.gguf", "qwen4exp", (("blk.0.ffn_gate_exps.weight", types), ("blk.40.nextn.eh_proj.weight", Q4_K)),
             block_count=41, nextn_predict_layers=1, expert_count=256)
    return {"exe": "/b/mantissa", "args": ["--pack", str(pack), "--native", str(f), "--max-context", "131072", "--kv", "int8",
                                           "--mtp", str(pack / "mtp"), "--vision"],
            "cwd": str(d), "tokenizer": str(pack / "tokenizer"), "lib_dirs": ["/b"], "model_name": "qwen4-35b-a3b",
            "gpu": [0], "port": 8080, "sampling": {"temperature": 0.7}, "env": {"MANTISSA_EXPERT_RAM_GB": "20"},
            "vision": {"mmproj": str(mm), "exe": "/b/mantissa-vision"},
            "installer": {"family": "qwen", "quant": name, "qwen_quant": "qwen4-35b", "models_dir": str(d),
                          "tuned": {"tok_s": 90}}, **more}


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.home = llama_here(self, self.d)


class Switched(Folder):
    def test_there_and_back(self):
        """On llama.cpp the config still is its own engine's: what is added is the "llama" part."""
        cfg = qwen(self.d)
        was = copy.deepcopy(cfg)
        on = EC.pick(cfg, "llama")
        self.assertEqual(cfg, was)
        self.assertEqual({k: v for k, v in on.items() if k != "llama"}, was)
        self.assertEqual((EC.engine_of(cfg), EC.engine_of(on), M.family(on), M.engine(on)), ("mantissa", "llama", "qwen", "llama"))
        run = EC.running(on)
        self.assertEqual(run["exe"], str(L.exe(self.home)))
        self.assertEqual(run["args"], ["--model", was["args"][3], "--max-context", "65536"])   # (64K at most to start with)
        self.assertEqual(run["vision"], {"mmproj": was["vision"]["mmproj"]})
        self.assertEqual((run["gpu"], run["port"], run["sampling"], M.family(run)), ([0], 8080, {"temperature": 0.7}, "llama"))
        self.assertFalse({"env", "tokenizer", "lib_dirs", "llama"} & set(run))
        self.assertNotIn("tuned", run["installer"])                                  # (its own engine's)
        off = EC.pick(on, "mantissa")
        self.assertIs(EC.running(off), off)
        self.assertEqual({k: v for k, v in off.items() if k != "llama"}, was)

    def test_each_engine_keeps_its_settings(self):
        on = EC.pick(qwen(self.d), "llama")
        new = M.apply(on, {"context": 32768, "cpu_threads": 6, "images": False, "env": {"A": "1"}})
        self.assertEqual({k: v for k, v in new.items() if k != "llama"}, {k: v for k, v in on.items() if k != "llama"})
        s = M.settings_of(new)
        self.assertEqual((s["context"], s["cpu_threads"], s["images"], s["env"]), (32768, 6, False, {"A": "1"}))
        off = EC.pick(new, "mantissa")
        s = M.settings_of(off)
        self.assertEqual((s["context"], s["kv"], s["images"], s["env"]), (131072, "int8", True, {"MANTISSA_EXPERT_RAM_GB": "20"}))
        self.assertEqual(M.settings_of(M.apply(off, {"context": 65536}))["context"], 65536)
        back = EC.pick(M.apply(off, {"context": 65536}), "llama")
        self.assertEqual(M.settings_of(back)["cpu_threads"], 6)

    def test_what_a_delete_or_a_download_reads_does_not_change(self):
        cfg = qwen(self.d)
        on = EC.pick(cfg, "llama")
        for f in (M.runs_from, M.weights_id, M.parts, M.model_folder, M.missing):
            self.assertEqual(f(on), f(cfg), f.__name__)

    def test_without_llama_cpp_the_model_runs_on_its_own_engine(self):
        on = EC.pick(qwen(self.d), "llama")
        L.exe(self.home).unlink()
        self.assertEqual((EC.engine_of(on), EC.running(on)), ("mantissa", on))
        with self.assertRaisesRegex(ValueError, "download it first"):
            EC.pick(qwen(self.d, "Other"), "llama")

    def test_a_tuning_is_the_running_engines(self):
        on = EC.pick(qwen(self.d), "llama")
        run = EC.running(on)
        run["args"] += ["--threads", "6"]
        run["installer"]["tuned"] = {"tok_s": 28}
        run["thinking_budget"] = 512                       # (not the engine's: the model's, on either)
        new = EC.kept(on, run)
        self.assertEqual((new["installer"]["tuned"], new["llama"]["installer"]["tuned"]), ({"tok_s": 90}, {"tok_s": 28}))
        self.assertEqual((new["installer"]["family"], new["thinking_budget"]), ("qwen", 512))
        self.assertNotIn("own_family", new["installer"])
        self.assertEqual(EC.running(new)["args"], run["args"])
        self.assertEqual(EC.kept(on, EC.running(on))["llama"], {**on["llama"], "env": {}, "installer": {}})
        EC.notes(new)["no_auto_tune"] = True
        self.assertTrue(new["llama"]["installer"]["no_auto_tune"])

    def test_a_model_on_llama_cpp_only(self):
        f = gguf(self.d / "Dense-Q4_K_M.gguf", "llama")
        cfg = {"exe": str(L.exe(self.home)), "args": ["--model", str(f), "--max-context", "8192"],
               "installer": {"family": "llama"}}
        self.assertEqual((EC.engine_of(cfg), M.engines(cfg)), ("llama", None))
        self.assertIs(EC.running(cfg), cfg)
        with self.assertRaisesRegex(ValueError, "llama.cpp only"):
            EC.pick(cfg, "mantissa")


class Runs(Folder):
    def test_what_llama_cpp_cannot_read(self):
        self.assertIsNone(EC.why_not(qwen(self.d)))
        gyro = qwen(self.d, "Gyro", TQ2_T)
        self.assertIn("Gyro", EC.why_not(gyro))
        with self.assertRaisesRegex(ValueError, "Gyro"):
            EC.pick(gyro, "llama")
        new = {"args": ["--model", str(gguf(self.d / "n.gguf", "nemochonk"))], "installer": {"family": "mistral5"}}
        self.assertIn("1.2.0", EC.why_not(new))
        self.assertIn("read", EC.why_not({"args": ["--model", str(self.d / "gone.gguf")]}))

    def test_a_quant_it_cannot_read_goes_back_to_its_own_engine(self):
        """A setup, or a switch, to another quant: llama.cpp's settings stay, on or off."""
        old = M.apply(EC.pick(qwen(self.d), "llama"), {"cpu_threads": 6})
        for name, kind, on in (("Other", Q4_K, True), ("Gyro", TQ2_T, False)):
            new = EC.carry(old, qwen(self.d, name, kind))
            self.assertEqual((new["llama"]["on"], LS.read(new["llama"]["args"])["cpu_threads"]), (on, 6), name)
        self.assertNotIn("llama", EC.carry({}, qwen(self.d, "Third")))

    def test_the_page_says_what_each_engine_can_do(self):
        cfg = qwen(self.d)
        e = M.engines(cfg)
        self.assertEqual(e["mantissa"], {"why": None, "draft": ["mtp", "none"], "now": {"draft": "mtp", "images": True}})
        self.assertEqual(e["llama"], {"why": None, "draft": ["mtp", "none"], "now": {"draft": "mtp", "images": True}})
        on = M.apply(EC.pick(cfg, "llama"), {"draft": "none", "images": False})
        self.assertEqual(M.engines(on)["llama"]["now"], {"draft": "none", "images": False})
        self.assertEqual(M.engines(on)["mantissa"], e["mantissa"])
        gyro = M.engines(qwen(self.d, "Gyro", TQ2_T))["llama"]
        self.assertEqual((gyro["draft"], "Gyro" in gyro["why"]), ([], True))


class Drafting(Folder):
    MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]

    def dense(self, arch="qwen35", **more):
        """A dense model on llama.cpp only, with its own MTP layers when `more` gives it nextn_predict_layers."""
        tensors = (("blk.4.nextn.x.weight", Q4_K),) if more else (("blk.4.x.weight", Q4_K),)
        f = gguf(self.d / f"{arch}{len(more)}.gguf", arch, tensors, block_count=5, **more)
        return {"exe": str(L.exe(self.home)), "args": ["--model", str(f), "--max-context", "8192"], "gpu": [0],
                "installer": {"family": "llama"}}

    def test_on_by_default_with_the_mtp_layers_in_the_model(self):
        on = EC.pick(qwen(self.d), "llama")
        self.assertEqual((M.choices(on)["draft"], M.settings_of(on)["draft"]), (["mtp", "none"], "mtp"))
        self.assertEqual(M.llama_args(on)[4:-2], self.MTP)
        off = M.apply(on, {"draft": "none"})
        self.assertEqual((M.llama_args(off)[4:-2], M.settings_of(off)["draft"], M.settings_of(off)["more"]), ([], "none", ""))
        self.assertEqual(M.apply(off, {"draft": "mtp"})["llama"]["args"], on["llama"]["args"])

    def test_a_dense_model(self):
        cfg = self.dense(nextn_predict_layers=1)
        self.assertEqual((M.choices(cfg)["draft"], M.llama_args(cfg)[4:]), (["mtp", "none"], self.MTP))
        self.assertEqual(M.llama_args(M.apply(cfg, {"draft": "none"})), cfg["args"])
        for other in (self.dense(), self.dense("llama", nextn_predict_layers=1)):      # (none, or some llama.cpp doesn't use)
            self.assertEqual((M.choices(other)["draft"], M.settings_of(other)["draft"], M.llama_args(other)),
                             ([], "none", other["args"]))

    def test_with_a_drafter_of_its_own(self):
        """Gemma 4's drafter is a file: on or switched off for its own engine, llama.cpp takes it."""
        f, mtp = gguf(self.d / "g.gguf", "gemma4", expert_count=64), gguf(self.d / "mtp.gguf", "gemma4-assistant")
        cfg = {"exe": "/b/mantissa-gemma4", "args": ["--model", str(f), "--max-context", "32768"], "gpu": [0],
               "mtp_off": str(mtp), "installer": {"family": "gemma4"}}
        on = EC.pick(cfg, "llama")
        self.assertEqual(M.llama_args(on)[4:], [*self.MTP, "--spec-draft-model", str(mtp)])
        self.assertNotIn(str(mtp), json.dumps(on["llama"]))       # (found again each time: the file may move)
        del cfg["mtp_off"]
        with self.assertRaisesRegex(ValueError, "Drafting"):
            M.apply(EC.pick(cfg, "llama"), {"draft": "mtp"})

    def test_with_the_drafter_the_setup_found(self):
        df = gguf(self.d / "x-DFlash.gguf", "dflash")
        cfg = {**self.dense(), "drafter": str(df)}
        self.assertEqual((M.choices(cfg)["draft"], M.settings_of(cfg)["draft"]), (["dflash", "none"], "dflash"))
        self.assertEqual(M.llama_args(cfg)[4:], ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7",
                                                 "--spec-draft-model", str(df)])
        off = M.apply(cfg, {"draft": "none"})
        self.assertEqual((M.llama_args(off), off["drafter"]), (cfg["args"], str(df)))
        self.assertEqual((M.drafter_of(cfg), M.parts(cfg)["dflash2"], M.parts(cfg)["mtp"]), (df, df.stat().st_size, None))
        df.unlink()
        self.assertEqual((M.choices(cfg)["draft"], M.llama_args(cfg)), ([], cfg["args"]))

    def test_written_by_hand(self):
        """In "more", the user's word: the tokens a round, another drafter, or another way to draft."""
        cfg, df = self.dense(nextn_predict_layers=1), gguf(self.d / "mine.gguf", "dflash")
        new = M.apply(cfg, {"more": "--spec-draft-n-max 4"})
        self.assertEqual(M.llama_args(new)[4:], ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"])
        self.assertEqual(M.settings_of(new)["more"], "--spec-draft-n-max 4")
        new = M.apply(cfg, {"more": f"-md '{df}'"})
        self.assertEqual((M.choices(new)["draft"], M.flag(M.llama_args(new), "--spec-type")), (["dflash", "none"], "draft-dflash"))
        off = M.apply(new, {"draft": "none"})                      # (llama.cpp would load the file even so)
        self.assertEqual(M.llama_args(off), cfg["args"])
        new = M.apply(cfg, {"more": "--spec-type ngram-mod"})
        self.assertEqual((M.llama_args(new)[4:], M.settings_of(new)["draft"]), (["--spec-type", "ngram-mod"], "none"))


class Settings(Folder):
    BASE = ["--model", "m.gguf", "--max-context", "8192"]

    def write(self, args, **new):
        before = LS.read(args, "mtp")
        return LS.write(args, {**before, **new}, before, "mtp", M._num)

    def test_as_arguments_and_back(self):
        a = self.write(self.BASE, reserve_mib=512, expert_mib=3500, cpu_threads=10, prefill_chunk=2048, kv="q8_0",
                       more="--flash-attn on --override-tensor 'a b=CPU'")
        self.assertEqual(a, self.BASE + ["--fit-target", "512", "--moe-cache-mib", "3500", "--threads", "10", "--ubatch-size",
                                         "2048", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
                                         "--override-tensor", "a b=CPU"])
        got = LS.read(a, "mtp")
        self.assertEqual(got, {"reserve_mib": 512, "expert_mib": 3500, "cpu_threads": 10, "prefill_chunk": 2048, "kv": "q8_0",
                               "draft": "mtp", "more": '--flash-attn on --override-tensor "a b=CPU"'})
        self.assertEqual(self.write(a, reserve_mib=None, expert_mib=None, cpu_threads=None, prefill_chunk=None, kv="fp16",
                                    more=""), self.BASE)
        self.assertEqual(LS.read(self.BASE, "mtp"), {"reserve_mib": None, "expert_mib": None, "cpu_threads": None,
                                                     "prefill_chunk": None, "kv": "fp16", "draft": "mtp", "more": ""})
        off = self.write(self.BASE, draft="none")
        self.assertEqual((off, LS.read(off, "mtp")["draft"], LS.read(off)["more"]), (self.BASE + ["--spec-type", "none"], "none", ""))
        self.assertEqual(self.write(off, draft="mtp"), self.BASE)

    def test_nothing_changed_is_nothing_written(self):
        a = ["--threads", "6", *self.BASE, "-ub", "1024", "--cpu-weights", "900"]     # (another order, a short name)
        self.assertEqual(self.write(a), a)
        self.assertEqual((LS.read(a)["prefill_chunk"], LS.read(a)["more"]), (1024, ""))

    def test_written_by_hand(self):
        """An option with a field shows in it; one the field can't say stays in the text, and counts until the field changes."""
        self.assertEqual(LS.read(self.write(self.BASE, more="-t 8 -fa on")), {**LS.read(self.BASE), "cpu_threads": 8,
                                                                              "more": "-fa on"})
        a = self.BASE + ["--fit-target", "512,1024", "-ctk", "q8_0"]
        s = LS.read(a)
        self.assertEqual((s["reserve_mib"], s["kv"], s["more"]), (None, None, "--fit-target 512,1024 --cache-type-k q8_0"))
        self.assertEqual(LS.read(self.write(a, cpu_threads=4))["more"], s["more"])
        self.assertEqual(LS.read(self.write(a, kv="q4_0", reserve_mib=256)), {**s, "kv": "q4_0", "reserve_mib": 256, "more": ""})

    def test_windows_paths(self):
        a = self.write(self.BASE, more=r'--lora C:\a\b.gguf --grammar-file "C:\my files\x.gbnf"')
        self.assertEqual(a[4:], ["--lora", r"C:\a\b.gguf", "--grammar-file", r"C:\my files\x.gbnf"])
        self.assertEqual(self.write(a, more=LS.read(a)["more"] + " --mlock")[4:], a[4:] + ["--mlock"])

    def test_refused(self):
        for more, why in (("--host 0.0.0.0", "--host can't be set here"), ("--tools all", "--tools can't"), ("-c 5", "-c can't"),
                          ("--log-file x", "can't be set"), ("8", "not an option"), ('--lora "x', "quote is not closed")):
            with self.assertRaisesRegex(ValueError, why):
                self.write(self.BASE, more=more)
        with mock.patch.object(L, "options", return_value=frozenset({"--mlock"})):
            self.assertEqual(self.write(self.BASE, more="--mlock")[-1], "--mlock")
            with self.assertRaisesRegex(ValueError, "no --mlok"):
                self.write(self.BASE, more="--mlok")
        for bad in ({"cpu_threads": 0}, {"reserve_mib": "x"}, {"kv": "int8"}, {"draft": "dflash2"}):
            with self.assertRaises(ValueError):
                self.write(self.BASE, **bad)
        by_hand = self.BASE + ["--host", "0.0.0.0"]                 # (in the config file: its owner's, kept)
        self.assertEqual(self.write(by_hand, cpu_threads=4)[-2:], ["--host", "0.0.0.0"])

    def test_environment_refused(self):
        on = EC.pick(qwen(self.d), "llama")
        for name in ("LLAMA_ARG_HOST", "LLAMA_ARG_TOOLS", "LLAMA_API_KEY"):
            with self.assertRaisesRegex(ValueError, name):
                M.apply(on, {"env": {name: "1"}})
        self.assertEqual(M.apply(on, {"env": {"LLAMA_ARG_FLASH_ATTN": "on"}})["llama"]["env"], {"LLAMA_ARG_FLASH_ATTN": "on"})

    def test_room_set_by_hand_ends_a_tunings_placement(self):
        a = self.BASE + ["--cpu-weights", "900"]
        self.assertIn("--cpu-weights", self.write(a, cpu_threads=4))
        self.assertNotIn("--cpu-weights", self.write(a, reserve_mib=600))


if __name__ == "__main__":
    unittest.main()

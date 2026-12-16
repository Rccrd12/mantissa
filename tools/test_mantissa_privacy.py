"""tools/test_mantissa_privacy.py - the report people paste in public: no user's or PC's name, no secret, and a log
excerpt where a line that comes again is shown once.

    python -m unittest tools.test_mantissa_privacy -v
"""
from pathlib import Path
import json
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import mantissa  # noqa: E402
import mantissa_privacy as P  # noqa: E402

WIN_ENV = {"LOCALAPPDATA": r"C:\Users\Ada Lovelace\AppData\Local", "APPDATA": r"C:\Users\Ada Lovelace\AppData\Roaming",
           "USERPROFILE": r"C:\Users\Ada Lovelace", "USERNAME": "Ada Lovelace", "COMPUTERNAME": "DESKTOP-K3X9Q"}
WIN_HOME = r"C:\Users\Ada Lovelace"


def win(text):
    return P.scrub(text, env=WIN_ENV, home=WIN_HOME, host="DESKTOP-K3X9Q", windows=True)


class Scrub(unittest.TestCase):
    def test_the_users_folders_become_placeholders(self):
        pack = r"C:\Users\Ada Lovelace\AppData\Local\Programs\Mantissa-data\models\Qwen4\pack"
        self.assertEqual(win(f"--pack {pack} --spec 8"), r"--pack %LOCALAPPDATA%\Programs\Mantissa-data\models\Qwen4\pack --spec 8")
        self.assertEqual(win(r"C:\Users\Ada Lovelace\AppData\Roaming\x.json"), r"%APPDATA%\x.json")
        self.assertEqual(win(r"C:\Users\Ada Lovelace\Downloads\m.gguf"), r"%USERPROFILE%\Downloads\m.gguf")
        self.assertEqual(win("log (C:/Users/ada lovelace/AppData/Local/Programs/Mantissa/m.log)"),
                         "log (%LOCALAPPDATA%/Programs/Mantissa/m.log)")
        # (a config's env as JSON doubles its backslashes; Windows' long-path prefix)
        self.assertEqual(win(r'{"MANTISSA_DIR": "C:\\Users\\Ada Lovelace\\AppData\\Local\\m"}'),
                         r'{"MANTISSA_DIR": "%LOCALAPPDATA%\\m"}')
        self.assertEqual(win(r"\\?\C:\Users\Ada Lovelace\AppData\Local\m"), r"\\?\%LOCALAPPDATA%\m")

    def test_no_users_name_is_left_in_a_path(self):
        self.assertEqual(win(r"D:\Ada Lovelace\models\a.gguf"), r"D:\<user>\models\a.gguf")
        self.assertEqual(win(r"opened C:\Users\bob\Desktop\a.txt"), r"opened C:\Users\<user>\Desktop\a.txt")
        self.assertEqual(win(r"C:\Users\Public\a.txt"), r"C:\Users\Public\a.txt")
        self.assertEqual(win("cd C:\\Users\\bob\nnext"), "cd C:\\Users\\<user>\nnext")
        self.assertEqual(P.scrub("/home/ada/mantissa/x.log and /mnt/c/Users/bob/m.gguf", env={}, home="/home/ada",
                                 host="box", windows=False), "~/mantissa/x.log and /mnt/c/Users/<user>/m.gguf")
        self.assertEqual(P.scrub("/home/bob/x", env={}, home="/home/ada", host="box", windows=False), "/home/<user>/x")
        # (a folder whose name only starts with the user's is someone else's, never cut in two)
        self.assertEqual(win(r"C:\Users\Ada Lovelace2\x"), r"C:\Users\<user>\x")

    def test_the_pcs_name_is_left_out(self):
        self.assertEqual(win("host DESKTOP-K3X9Q.local: desktop-k3x9q up"), "host <pc>.local: <pc> up")
        self.assertEqual(P.scrub("localhost ok", env={}, home=None, host="localhost", windows=False), "localhost ok")

    def test_secrets_are_left_out(self):
        self.assertEqual(win("token hf_abcdefghijklmnopqrstuvwxyz0123 used"), "token *** used")
        self.assertEqual(win("--api-key s3cr3t --port 8080"), "--api-key *** --port 8080")
        self.assertEqual(win("--hf-token=abc123 --spec 8"), "--hf-token=*** --spec 8")
        self.assertEqual(win("Authorization: Bearer abc.def"), "Authorization: Bearer ***")
        self.assertEqual(P.secret_env({"MANTISSA_KV_GB": "20", "HF_TOKEN": "hf_x", "MY_API_KEY": "k"}),
                         {"MANTISSA_KV_GB": "20", "HF_TOKEN": "***", "MY_API_KEY": "***"})

    def test_what_tells_the_problem_stays(self):
        line = "mantissa generate: expert arena: large pages refused for 12111052800 B (VirtualAlloc error 1450)"
        self.assertEqual(win(line), line)
        self.assertEqual(win("System: Windows-11-10.0.26300-SP0, Python 3.12.10"), "System: Windows-11-10.0.26300-SP0, Python 3.12.10")


class Telling(unittest.TestCase):
    PICK = re.compile(r"ERR|error|failed|out of memory|WARNING", re.I)

    def test_repeats_shown_once_and_all_is_well_left_out(self):
        arena = ("mantissa generate: expert arena: cudaHostRegister PORTABLE ok; large pages refused for 12111052800 B "
                 "(GetLargePageMinimum=2097152, VirtualAlloc error 1450); using 4 KB pages")
        log = []
        for _ in range(9):
            log += [f"mantissa verify: captured the {n}-token window (upload no error, sync no error)" for n in range(1, 9)]
            log.append(arena)
        log.append("mantissa verify: captured the 3-token window (upload no error, sync error 700)")
        log.append("mantissa serve: CUDA error 2: out of memory")
        self.assertEqual(P.telling(log, self.PICK), [
            arena + "  (9 times)",
            "mantissa verify: captured the 3-token window (upload no error, sync error 700)",
            "mantissa serve: CUDA error 2: out of memory"])

    def test_a_line_is_placed_where_it_came_last_and_the_last_ones_are_kept(self):
        log = ["a failed", "b failed", "a failed", "c failed"]
        self.assertEqual(P.telling(log, self.PICK), ["b failed", "a failed  (2 times)", "c failed"])
        self.assertEqual(P.telling(log, self.PICK, 2), ["a failed  (2 times)", "c failed"])


class Report(unittest.TestCase):
    def test_report_writes_a_file_with_no_home_folder_nor_secret(self):
        """mantissa.py --report end to end, with no GPU: the file is written, without the home folder, the --api-key's
        value or a secret setting, and a repeated log line once."""
        home = str(Path.home())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "mantissa-test.log"
            log.write_text("\n".join(["mantissa verify: captured the 2-token window (upload no error, sync no error)",
                                      f"mantissa serve: opening {home}/models/q/a.gguf failed"] * 3) + "\n")
            cfg = root / "mantissa-test.json"
            cfg.write_text(json.dumps({"args": ["--pack", f"{home}/models/q/pack", "--max-context", "32768",
                                                "--api-key", "k3y-v4lue"],
                                       "env": {"MANTISSA_KV_GB": "20", "HF_TOKEN": "t0k3n-v4lue"},
                                       "log": str(log), "gpu": [0]}))
            with mock.patch.object(mantissa, "ROOT", root), mock.patch.object(mantissa, "STAMP", root / "none.json"), \
                    mock.patch.object(mantissa.S, "out", return_value=f"{home}/x"), \
                    mock.patch.object(mantissa, "gpu_readings_report", return_value="none"), \
                    mock.patch.object(mantissa.S, "cpu_info", return_value=("CPU", True, False)), \
                    mock.patch.object(mantissa, "mem_gb", return_value=(32.0, 16.0)), \
                    mock.patch.object(mantissa.S, "page_file_gb", return_value=None), \
                    mock.patch.object(mantissa, "say"), mock.patch.object(mantissa, "ok"):
                self.assertEqual(mantissa.report("9.9.9", cfg), 0)
            text = (root / "mantissa-report.txt").read_text(encoding="utf-8")
        self.assertIn("version 9.9.9", text)
        self.assertIn("models/q/a.gguf failed  (3 times)", text)
        self.assertNotIn("captured the", text.split("the last 25 lines")[0])
        for leak in (home + "/", "k3y-v4lue", "t0k3n-v4lue"):
            self.assertNotIn(leak, text)


if __name__ == "__main__":
    unittest.main()

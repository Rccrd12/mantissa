"""The CPUs a container leaves this process (tools/cpu_limit.py), on made-up cgroups and limits."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu_limit as CL  # noqa: E402


class Quota(unittest.TestCase):
    def quota(self, groups: str, **files: str) -> int:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "groups").write_text(groups)
            for name, text in files.items():
                p = root / "cg" / name.replace("__", "/").replace("_max", ".max").replace("cfs", "cpu.cfs")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
            return CL.quota(str(root / "cg"), str(root / "groups"))

    def test_v2(self):
        self.assertEqual(self.quota("0::/\n", cpu_max="1600000 100000\n"), 16)
        self.assertEqual(self.quota("0::/docker/abc\n", cpu_max="1600000 100000\n"), 16)   # (the host's path)
        self.assertEqual(self.quota("0::/a/b\n", a__cpu_max="250000 100000\n", a__b__cpu_max="800000 100000\n"), 2)
        self.assertEqual(self.quota("0::/\n", cpu_max="max 100000\n"), 0)
        self.assertEqual(self.quota("0::/\n", cpu_max="50000 100000\n"), 1)
        self.assertEqual(self.quota("0::/\n"), 0)

    def test_v1(self):
        groups = "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n"
        self.assertEqual(self.quota(groups, cpu__cfs_quota_us="400000\n", cpu__cfs_period_us="100000\n"), 4)
        self.assertEqual(self.quota(groups, cpu__cfs_quota_us="-1\n", cpu__cfs_period_us="100000\n"), 0)


class Stopped(unittest.TestCase):
    def test_both_versions(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(CL.stopped_s(d), 0.0)
            (Path(d) / "cpu").mkdir()
            (Path(d) / "cpu" / "cpu.stat").write_text("nr_periods 9\nnr_throttled 3\nthrottled_time 2500000000\n")
            self.assertEqual(CL.stopped_s(d), 2.5)
            (Path(d) / "cpu.stat").write_text("usage_usec 5\nnr_throttled 3\nthrottled_usec 1500000\n")
            self.assertEqual(CL.stopped_s(d), 1.5)


class Threads(unittest.TestCase):
    def test_threads(self):
        for name, machine, allowed, cores, quota, cpus, threads in (
                ("a PC without a limit", 16, 16, 8, 0, 16, None),
                ("16 CPUs of 60, by quota", 60, 60, 30, 16, 16, 15),
                ("16 of 60, 8 whole cores", 60, 16, 8, 0, 16, 8),
                ("16 of 60, a thread a core", 60, 16, 16, 0, 16, 15),
                ("one CPU", 60, 60, 30, 1, 1, 1),
                ("Windows", 16, 0, 0, 0, 16, None)):
            with self.subTest(name), mock.patch.object(CL.os, "cpu_count", return_value=machine), \
                    mock.patch.object(CL, "allowed", return_value=list(range(allowed))), \
                    mock.patch.object(CL, "cores", return_value=cores), mock.patch.object(CL, "quota", return_value=quota):
                self.assertEqual((CL.cpus(), CL.threads()), (cpus, threads))


if __name__ == "__main__":
    unittest.main()

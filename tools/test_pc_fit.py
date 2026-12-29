"""tools/pc_fit.py: what a PC is told before it downloads a file too big for it, and nothing where it suits."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pc_fit as PF  # noqa: E402

GB32, GB16 = 31.6, 15.7         # (GiB, as Windows gives them)


class Warning(unittest.TestCase):
    def test_what_runs_on_the_laptop_is_not_warned_about(self):
        for family, gb, experts in (("mistral5", 28.14, None), ("mistral5", 26.76, None), ("gemma4", 17.0, None),
                                    ("moe", 18.3, None), ("ik2", 23.0, None), ("qwen", 23.0, 19.9)):
            self.assertIsNone(PF.warning(family, gb, GB32, 8.0, experts), family)

    def test_short_of_ram(self):
        self.assertEqual(PF.warning("mistral5", 41.4, GB32, 8.0), "Slower on this PC: it needs 48 GB of RAM.")
        self.assertEqual(PF.warning("mistral5", 26.76, GB16, 8.0), "Slower on this PC: it needs 32 GB of RAM.")
        self.assertEqual(PF.warning("qwen", 21.0, GB16, 8.0, 19.9), "Slower on this PC: it needs 32 GB of RAM.")
        self.assertIn("It may not start: it needs", PF.warning("ik2", 23.0, GB16, 8.0))

    def test_a_bigger_card_holds_more(self):
        self.assertIsNotNone(PF.warning("gemma4", 17.0, GB16, 8.0))
        self.assertIsNone(PF.warning("gemma4", 17.0, GB16, 16.0))
        self.assertIsNone(PF.warning("ik2", 23.0, GB16, 24.0))

    def test_the_drive_matters_when_the_ram_is_short(self):
        for drive in ("hdd", "sata", "usb"):
            self.assertEqual(PF.warning("mistral5", 41.4, GB32, 8.0, drive=drive),
                             "Much slower on this PC: it needs 48 GB of RAM, or an NVMe SSD.")
            self.assertIsNone(PF.warning("mistral5", 26.76, GB32, 8.0, drive=drive))
        self.assertIn("Slower", PF.warning("mistral5", 41.4, GB32, 8.0, drive="nvme"))

    def test_mistral_on_6_gb(self):
        self.assertEqual(PF.warning("mistral5", 26.76, 63.5, 6.0), "It may not start: its engine needs 8 GB of VRAM.")

    def test_nothing_said_when_the_pc_cannot_be_read(self):
        for ram, vram, gb in ((0.0, 8.0, 41.4), (GB32, 0.0, 41.4), (GB32, 8.0, None)):
            self.assertIsNone(PF.warning("mistral5", gb, ram, vram))


class Drive(unittest.TestCase):
    def kind(self, platform, out):
        PF._drives.clear()
        self.addCleanup(PF._drives.clear)
        with patch.object(PF.sys, "platform", platform), patch.object(PF, "_out", side_effect=out):
            return PF._windows_drive("D:") if platform == "win32" else PF._linux_drive(Path("/models"))

    def test_windows(self):
        for said, want in (("SSD NVMe\n", "nvme"), ("HDD SATA\n", "hdd"), ("SSD USB\n", "usb"), ("Unspecified RAID\n", ""), ("", "")):
            self.assertEqual(self.kind("win32", [said]), want)
        self.assertEqual(PF._windows_drive("\\\\nas\\models"), "")

    def test_linux(self):
        self.assertEqual(self.kind("linux", ["/dev/nvme0n1p2\n", "0\n0 nvme\n"]), "nvme")
        self.assertEqual(self.kind("linux", ["/dev/sda1\n", "1\n1 sata\n"]), "hdd")
        self.assertEqual(self.kind("linux", ["/dev/mapper/home[/@home]\n", "0\n0\n0 sata\n"]), "sata")
        self.assertEqual(self.kind("linux", ["overlay\n"]), "")


if __name__ == "__main__":
    unittest.main()

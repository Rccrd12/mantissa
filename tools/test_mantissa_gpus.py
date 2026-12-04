"""The setup's GPUs: Volta (compute capability 7.0) and newer, anything older refused; a tiny card beside big ones
left out of the automatic pick.  No GPU needed."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mantissa


def gpu(index, arch, name, vram):
    return {"index": index, "arch": arch, "name": name, "vram_gb": vram, "driver": "580.126.20"}


class GpuChoiceTests(unittest.TestCase):
    def setUp(self):
        self.a = SimpleNamespace(gpu=None, gpus=None)

    def test_a_v100_can_be_used(self):
        v100 = gpu(0, "70", "Tesla V100-PCIE-32GB", 32)
        self.assertEqual(mantissa.choose_gpus(self.a, [v100]), [v100])
        self.a.gpu = 0
        self.assertEqual(mantissa.choose_gpus(self.a, [v100]), [v100])

    def test_older_than_volta_is_refused(self):
        p40 = gpu(0, "61", "Tesla P40", 24)
        with self.assertRaises(SystemExit):
            mantissa.choose_gpus(self.a, [p40])
        self.a.gpu = 0
        with self.assertRaises(SystemExit):
            mantissa.choose_gpus(self.a, [p40])
        self.a.gpu = 1                                  # a 3090 beside it is fine, the P40 is not offered
        rtx = gpu(1, "86", "RTX 3090", 24)
        self.assertEqual(mantissa.choose_gpus(self.a, [p40, rtx]), [rtx])

    def test_a_tiny_card_is_left_out_of_the_automatic_pick(self):
        v100s = [gpu(i, "70", "Tesla V100-PCIE-32GB", 32) for i in range(3)]
        t400 = gpu(3, "75", "T400", 2)
        a = SimpleNamespace(gpu=None, gpus=None, yes=True, check=False)
        self.assertEqual(mantissa.choose_gpus(a, v100s + [t400]), v100s)
        self.assertEqual(mantissa.choose_gpus(a, [v100s[0], t400]), [v100s[0]])
        a.gpus = "0,1,2,3"                               # asked for by name: still taken
        self.assertEqual(mantissa.choose_gpus(a, v100s + [t400]), v100s + [t400])
        mixed = [gpu(0, "86", "RTX 3090", 24), gpu(1, "86", "RTX 3060", 12)]
        a.gpus = None                                    # half the VRAM is not "tiny": both offered
        self.assertEqual(mantissa.choose_gpus(a, mixed), mixed)

    def test_arch_by_name(self):
        self.assertEqual(mantissa.arch_setting([70]), "70")   # (by name: never "native", which takes every card)
        self.assertEqual(mantissa.arch_setting([86, 89]), "86;89")
        self.assertEqual(mantissa.nvcc_range([86]), ((12, 0), None))
        self.assertEqual(mantissa.MIN_CC, 70)


if __name__ == "__main__":
    unittest.main()

"""Maya #1367: a build folder configured with another Visual Studio's cl.exe has its CMake cache cleared before the
next configure, so the headers, the libraries and the compiler come from one toolset.  No Windows needed."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mantissa


def visual_studio(root: Path, year: str, ver: str) -> Path:
    build = root / "Microsoft Visual Studio" / year / "BuildTools" / "VC" / "Auxiliary" / "Build"
    build.mkdir(parents=True)
    (build / "Microsoft.VCToolsVersion.default.txt").write_text(ver + "\n")
    bat = build / "vcvars64.bat"
    bat.touch()
    return bat


def configured(build: Path, cl: str) -> None:
    (build / "CMakeFiles").mkdir(parents=True)
    (build / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL=Ninja\nCMAKE_CXX_COMPILER:FILEPATH={cl}\n")


class OtherMsvcCacheTests(unittest.TestCase):
    def test_a_cache_from_another_visual_studio_is_cleared(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vs22 = visual_studio(root, "2022", "14.44.35207")
            build = root / "build"
            cl26 = root / "Microsoft Visual Studio/2026/BuildTools/VC/Tools/MSVC/14.51.36014/bin/Hostx64/x64/cl.exe"
            configured(build, str(cl26))
            self.assertTrue(mantissa.forget_other_msvc(build, vs22))
            self.assertFalse((build / "CMakeCache.txt").exists())
            self.assertFalse((build / "CMakeFiles").exists())

    def test_another_msvc_version_of_the_same_visual_studio_too(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vs = visual_studio(root, "2022", "14.44.35207")
            build = root / "build"
            configured(build, str(root / "Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.43.34808/bin/"
                                         "Hostx64/x64/cl.exe"))
            self.assertTrue(mantissa.forget_other_msvc(build, vs))

    def test_the_same_compiler_keeps_the_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vs = visual_studio(root, "2022", "14.44.35207")
            build = root / "build"
            cl = root / "Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe"
            configured(build, str(cl).upper())          # (Windows' paths: any case)
            self.assertFalse(mantissa.forget_other_msvc(build, vs))
            self.assertTrue((build / "CMakeCache.txt").exists())

    def test_no_cache_or_no_msvc_compiler_is_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vs = visual_studio(root, "2022", "14.44.35207")
            self.assertFalse(mantissa.forget_other_msvc(root / "build", vs))
            build = root / "b2"
            configured(build, "C:/LLVM/bin/clang-cl.exe")
            self.assertFalse(mantissa.forget_other_msvc(build, vs))
            self.assertTrue((build / "CMakeCache.txt").exists())


if __name__ == "__main__":
    unittest.main()

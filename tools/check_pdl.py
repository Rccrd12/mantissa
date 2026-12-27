"""tools/check_pdl.py - the contract of strata::kernels::pdl::launch (include/strata/kernels/pdl.hpp): every kernel it
launches starts with STRATA_PDL_ENTRY(), before anything else it does - or with STRATA_PDL_WEIGHTS_FIRST(), when it starts
the loads of weights nothing writes before STRATA_PDL_ENTRY() (in it or in a function of the same file it calls). A kernel launched with programmatic dependent
launch but without the wait could read its inputs before the kernel before it has written them, so a launch that
breaks the contract is an error here, not a slowdown on the card.  mantissa-nemochonk's kernels (src/nemochonk) may read
their weights before the wait, but none lets the next kernel in (pdl_trigger) before it: only pdl_enter() does, after it.

    python tools/check_pdl.py            # exit 1 and the offending launches, or "ok"
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = re.compile(r"pdl::launch\(\s*(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)")
BESIDE = re.compile(r'^#include "([\w.]+\.cuh)"', re.M)   # kernels in a header next to the file
GLOBAL = re.compile(r"__global__\b")


def block(src: str, k: int) -> str:
    """The text between the brace at k and the one that closes it."""
    depth, j = 0, k
    while j < len(src):
        depth += src[j] == "{"
        depth -= src[j] == "}"
        if depth == 0:
            break
        j += 1
    return src[k + 1:j]


def waits(src: str, body: str) -> bool:
    """STRATA_PDL_ENTRY() in a body, or in a __device__ function of src that it calls."""
    if "STRATA_PDL_ENTRY()" in body:
        return True
    for name in set(re.findall(r"([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(", body)):
        for m in re.finditer(r"__device__[^;{}]*?\b" + name + r"\s*\([^;{}]*\)\s*\{", src):
            if "STRATA_PDL_ENTRY()" in block(src, m.end() - 1):
                return True
    return False


def kernel_bodies(src: str) -> dict[str, str]:
    """name -> its body, for every __global__ function defined in src."""
    out: dict[str, str] = {}
    for m in GLOBAL.finditer(src):
        lp = src.find("(", m.end())
        head = src[m.end():lp]
        while re.search(r"__launch_bounds__\s*$", head):
            depth, j = 0, lp
            while True:
                depth += src[j] == "("
                depth -= src[j] == ")"
                if depth == 0:
                    break
                j += 1
            lp = src.find("(", j + 1)
            head = src[m.end():lp]
        names = re.findall(r"([A-Za-z_]\w*)\s*$", head)
        if not names:
            continue
        depth, j = 0, lp
        while True:
            depth += src[j] == "("
            depth -= src[j] == ")"
            if depth == 0:
                break
            j += 1
        k = j + 1
        while k < len(src) and src[k] in " \t\r\n":
            k += 1
        if k >= len(src) or src[k] != "{":
            continue   # a declaration
        out.setdefault(names[0], block(src, k).lstrip())
    return out


def check(files) -> list[str]:
    errors = []
    for f in files:
        src = Path(f).read_text(encoding="utf-8", errors="replace")
        if "pdl::launch(" not in src:
            continue
        bodies = kernel_bodies(src)
        for h in BESIDE.findall(src):
            if (beside := Path(f).parent / h).is_file():
                bodies = kernel_bodies(beside.read_text(encoding="utf-8", errors="replace")) | bodies
        for m in LAUNCH.finditer(src):
            name = m.group(1)
            line = src.count("\n", 0, m.start()) + 1
            first = bodies.get(name)
            if first is None:
                errors.append(f"{f}:{line}: pdl::launch of {name}, which is not defined in this file or a header beside it")
            elif first.startswith("STRATA_PDL_WEIGHTS_FIRST()"):
                if not waits(src, first):
                    errors.append(f"{f}:{line}: {name} starts with STRATA_PDL_WEIGHTS_FIRST() but never comes to STRATA_PDL_ENTRY()")
            elif not first.startswith("STRATA_PDL_ENTRY()"):
                errors.append(f"{f}:{line}: {name} is launched with PDL but does not start with STRATA_PDL_ENTRY()")
    return errors


def check_order(files) -> list[str]:
    """src/nemochonk's pdl_trigger() calls that aren't pdl_enter()'s, right after its pdl_wait()."""
    errors = []
    for f in files:
        src = Path(f).read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\bpdl_trigger\(\);", src):
            if not re.search(r"void pdl_enter\(\) \{\s*pdl_wait\(\);\s*$", src[:m.start()]):
                errors.append(f"{f}:{src.count(chr(10), 0, m.start()) + 1}: pdl_trigger() outside pdl_enter()")
    return errors


def nemo_sources() -> list[Path]:
    return sorted(p for p in (ROOT / "src" / "nemochonk").iterdir() if p.suffix in (".cu", ".cuh", ".inc"))


def sources() -> list[Path]:
    return sorted(p for d in ("src", "include") for p in (ROOT / d).rglob("*") if p.suffix in (".cu", ".cuh"))


def main() -> int:
    errors = check(sources()) + check_order(nemo_sources())
    for e in errors:
        print(e)
    print("ok" if not errors else f"{len(errors)} launch(es) break the PDL contract")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

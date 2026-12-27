"""tools/check_pdl.py - the contract of strata::kernels::pdl::launch (include/strata/kernels/pdl.hpp): every kernel it
launches starts with STRATA_PDL_ENTRY(), before anything else it does. A kernel launched with programmatic dependent
launch but without the wait could read its inputs before the kernel before it has written them, so a launch that
breaks the contract is an error here, not a slowdown on the card.  The same for mantissa-nemochonk's nemo::pdl_go
(src/nemochonk/pdl_launch.cuh): its kernels start with pdl_enter(), or have one or a pdl_wait() further on,
and none lets the next kernel in (pdl_trigger) before its own wait.

    python tools/check_pdl.py            # exit 1 and the offending launches, or "ok"
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = re.compile(r"pdl::launch\(\s*([A-Za-z_]\w*)")
GLOBAL = re.compile(r"__global__\b")
NEMO = re.compile(r"\bpdl_go\(\s*(?:nemo::)?(k_\w+)")


def kernel_bodies(src: str) -> dict[str, str]:
    """name -> the first statement of its body, for every __global__ function defined in src."""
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
        body = src[k + 1:k + 200].lstrip()
        out.setdefault(names[0], body.split(";", 1)[0] + ";")
    return out


def check(files) -> list[str]:
    errors = []
    for f in files:
        src = Path(f).read_text(encoding="utf-8", errors="replace")
        if "pdl::launch(" not in src:
            continue
        bodies = kernel_bodies(src)
        for m in LAUNCH.finditer(src):
            name = m.group(1)
            line = src.count("\n", 0, m.start()) + 1
            first = bodies.get(name)
            if first is None:
                errors.append(f"{f}:{line}: pdl::launch of {name}, which is not defined in this file")
            elif not first.startswith("STRATA_PDL_ENTRY()"):
                errors.append(f"{f}:{line}: {name} is launched with PDL but does not start with STRATA_PDL_ENTRY()")
    return errors


def check_nemo(files) -> list[str]:
    """nemo::pdl_go's launches, whose kernels may be in another of the files."""
    srcs = {f: Path(f).read_text(encoding="utf-8", errors="replace") for f in files}
    waits = {}
    for src in srcs.values():
        for m in re.finditer(r"__global__ void (?:__launch_bounds__\([^)]*\)\s*)?(\w+)\(", src):
            body = src[m.end():].split("\n}\n", 1)[0]
            waits[m.group(1)] = "pdl_enter();" in body or "pdl_wait();" in body
    line = lambda src, m: src.count("\n", 0, m.start()) + 1
    errors = [f"{f}:{line(src, m)}: {m.group(1)} is launched with pdl_go but has no pdl_enter() or pdl_wait()"
              for f, src in srcs.items() for m in NEMO.finditer(src) if not waits.get(m.group(1))]
    return errors + [f"{f}:{line(src, m)}: pdl_trigger() outside pdl_enter()" for f, src in srcs.items()
                     if Path(f).name != "pdl_launch.cuh" for m in re.finditer(r"\bpdl_trigger\(", src)]


def nemo_sources() -> list[Path]:
    return sorted(p for p in (ROOT / "src" / "nemochonk").iterdir() if p.suffix in (".cu", ".cuh", ".inc"))


def sources() -> list[Path]:
    return sorted(p for d in ("src", "include") for p in (ROOT / d).rglob("*") if p.suffix in (".cu", ".cuh"))


def main() -> int:
    errors = check(sources()) + check_nemo(nemo_sources())
    for e in errors:
        print(e)
    print("ok" if not errors else f"{len(errors)} launch(es) break the PDL contract")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

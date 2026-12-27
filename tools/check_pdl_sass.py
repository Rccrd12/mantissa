"""tools/check_pdl_sass.py - the contract of include/strata/kernels/pdl.hpp in the code ptxas wrote: what a kernel does before its
wait for the kernel before it.  tools/check_pdl.py reads the sources; the compiler moves loads across that wait, and only the
machine code shows it.

    python tools/check_pdl_sass.py build/CMakeFiles/strata_kernels.dir/src/kernels/cuda/*.o   # exit 1 and the kernels, or "ok"

griddepcontrol.wait is ACQBULK, launch_dependents PREEXIT.  A load marked CONSTANT (__ldg, a const __restrict__ pointer) before
ACQBULK may read what the kernel before has not written yet: a kernel read its number of groups there, and the engine wrote
broken text.  The weights meant to be read early go through pdl::early(), pdl::ahead() or cp.async, and are not CONSTANT."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

LINE = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][^;]*);", re.M)
TABLES = re.compile(r"tq2t_(rows|held)_kernel")   # (their first load is a table compiled into the engine)


def kernels(sass: str):
    """(name, instructions) of every function in cuobjdump's text."""
    for part in re.split(r"^\s*Function : ", sass, flags=re.M)[1:]:
        name, _, body = part.partition("\n")
        yield name.strip(), LINE.findall(body)


def wrong(name: str, ops: list[str]) -> str:
    """Why the kernel breaks the contract, or ""."""
    wait = next((i for i, x in enumerate(ops) if x.startswith("ACQBULK")), None)
    if wait is None:
        return ""   # (a kernel no pdl::launch starts, or code for an older card)
    let = next((i for i, x in enumerate(ops) if x.startswith("PREEXIT")), None)
    if let is not None and let < wait:
        return "lets the next kernel in before its own wait"
    early = [x for x in ops[:wait] if re.match(r"LDG?\.\S*CONSTANT", x)]
    if len(early) > (1 if TABLES.search(name) else 0):
        return f"{len(early)} loads the compiler may have moved above the wait, the first {early[0].strip()}"
    late = [x for x in ops[:wait] if re.match(r"(ST|STG|ATOM|ATOMG|RED|REDG)\b", x)]
    return f"writes global memory before the wait: {late[0].strip()}" if late else ""


def main(files: list[str], tool: str = "cuobjdump") -> int:
    bad = n = 0
    for f in files:
        text = Path(f).read_text(errors="replace") if f.endswith(".sass") else \
            subprocess.run([tool, "-sass", f], capture_output=True, text=True, check=True).stdout
        for name, ops in kernels(text):
            n += any(x.startswith("ACQBULK") for x in ops)
            if why := wrong(name, ops):
                bad += 1
                print(f"{Path(f).name}: {name}: {why}")
    print(f"{bad} of {n} kernels with the wait break its contract" if bad else f"ok: {n} kernels with the wait")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

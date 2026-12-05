"""Portability lint: no GNU-only C++ where MSVC compiles (every source).

Windows NVIDIA builds compile every source's host side with MSVC (mantissa.py runs vcvars64 + nvcc, cl.exe is the host
compiler), and nvcc's own front end then runs in MSVC mode for the device side too.  Linux builds use GCC, which takes GNU-only
constructs, so such a construct builds on Linux and stops every Windows NVIDIA build (an h2f() that used
__builtin_memcpy: nvcc 12.8 + MSVC 19.44 say 'identifier "__builtin_memcpy" is undefined').  No compiler needed here; the rules follow what nvcc 12.8 + cl.exe
19.44 (VS 2022) accept, measured on a Windows PC:

  Every source under src/, include/ and tests/: no GNU-only construct in code nvcc / cl.exe compile on Windows -
     __builtin_* (except the ones MSVC and nvcc both take: ALLOWED_BUILTINS, and CUDA's hint builtins in device code:
     DEVICE_BUILTINS), __attribute__ (refused in device code too), the __atomic_* / __sync_* builtins, typeof,
     __int128, __PRETTY_FUNCTION__, and inline asm in host code (PTX asm in device code is fine).
     Not checked: preprocessor branches Windows NVIDIA builds never take (defined(__GNUC__) / __clang__ / __linux__ /
     __APPLE__, GCC's arch macros such as __x86_64__ that MSVC never defines, !defined(_MSC_VER) / !defined(_WIN32),
     #if 0, and macros only ever defined inside such a branch) and the sources CMake never builds on Windows
     (MSVC_SKIP_FILES).  A CUDA device branch (__CUDA_ARCH__) is NOT exempt: nvcc's MSVC-mode front end
     refuses __builtin_memcpy / __attribute__ there as well.
`python tools/test_port_portability.py --list` prints every finding (pending ones included).
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIRS = ("src", "include", "tests")
SRC_EXT = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".inl", ".ipp"}

# --- check 1 --------------------------------------------------------------------------------------------------------
MSVC_SKIP_DIRS: tuple = ()
MSVC_SKIP_FILES = {
    "src/ik2/ik2_cpu_deep.cpp": "CMakeLists.txt builds it only with GCC / Clang (CMAKE_CXX_COMPILER_ID MATCHES GNU|Clang)",
}
# taken by nvcc 12.8 (host and device code) and cl.exe 19.44 alike
ALLOWED_BUILTINS = {"__builtin_bit_cast", "__builtin_addressof", "__builtin_offsetof", "__builtin_huge_val",
                    "__builtin_huge_valf", "__builtin_nan", "__builtin_nanf"}
# CUDA's documented hint builtins: fine in device code on Windows too, refused by cl.exe in host code
DEVICE_BUILTINS = {"__builtin_expect", "__builtin_assume", "__builtin_assume_aligned", "__builtin_unreachable"}
GNU_ONLY = [
    (re.compile(r"\b__attribute__\b"), "__attribute__"),
    (re.compile(r"\b__atomic_\w+\s*\("), "GNU __atomic builtin (std::atomic works everywhere)"),
    (re.compile(r"\b__sync_\w+\s*\("), "GNU __sync builtin (std::atomic works everywhere)"),
    (re.compile(r"\b__typeof__\b|\btypeof\s*\("), "typeof (decltype works everywhere)"),
    (re.compile(r"\b__u?int128(_t)?\b"), "__int128"),
    (re.compile(r"\b__PRETTY_FUNCTION__\b"), "__PRETTY_FUNCTION__"),
    # GCC / clang intrinsic names MSVC lacks (MSVC: _mm_cvtph_ps / _mm_cvtps_ph, __cpuidex)
    (re.compile(r"\b(_cvtsh_ss|_cvtss_sh|__get_cpuid\w*|__cpuid_count)\s*\("), "GCC-only intrinsic"),
]
HOST_ASM = re.compile(r"\b__asm__\b|\basm\s+(volatile|__volatile__)\b|\basm\s*\(")
BUILTIN = re.compile(r"\b__builtin_\w+")
ANY_GNU = re.compile(r"__builtin_|__attribute__|__atomic_|__sync_|typeof|__u?int128|__PRETTY_FUNCTION__|"
                     r"\basm\b|__asm__|_cvtsh_ss|_cvtss_sh|__get_cpuid|__cpuid_count")
# defined: Windows NVIDIA builds (nvcc + cl.exe) never compile this branch
NON_MSVC = {
    "__GNUC__", "__clang__", "__linux__", "__linux", "__gnu_linux__", "__unix__", "__unix", "__APPLE__", "__MACH__",
    "__FreeBSD__", "__HIP_DEVICE_COMPILE__", "__HIP__", "__HIPCC__", "__HIP_PLATFORM_AMD__", "__HIP_PLATFORM_HCC__",
    "STRATA_USE_HIP", "__x86_64__", "__x86_64", "__amd64__", "__amd64", "__i386__", "__i386", "__aarch64__",
    "__arm__", "__powerpc64__", "__ppc64__", "__PPC64__",
}
AMD_GPU = re.compile(r"__(gfx|GFX)\w*__$|__AMDGCN\w*__$|__AMDGPU\w*__$")   # __gfx906__, __GFX11__: the AMD build's
MSVC_ONLY = {"_MSC_VER", "_WIN32", "_WIN64"}   # defined: only Windows compiles this branch (negated: never)
DEVICE = {"__CUDA_ARCH__", "__HIP_DEVICE_COMPILE__"}   # defined: a device pass

# ---------------------------------------------------------------------------------------------------------------------
_LITERALS = re.compile(
    r"//[^\n]*"                                       # line comment
    r"|/\*.*?(?:\*/|\Z)"                              # block comment
    r"|\bR\"([^()\\ \n]{0,16})\(.*?(?:\)\1\"|\Z)"     # raw string R"x(...)x"
    r"|\"(?:\\.|[^\"\\\n])*\"?"                       # string literal
    r"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])*'",          # char literal (not a digit separator: 1'000'000)
    re.S)


def strip_code(text: str) -> str:
    """Comments and string / char literals blanked (newlines kept, so line numbers hold)."""
    return _LITERALS.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def joined_lines(text: str):
    """(line number, logical line) with backslash continuations joined; continued lines yield ''."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        start, buf = i, lines[i]
        while buf.endswith("\\") and i + 1 < len(lines):
            i += 1
            buf = buf[:-1] + " " + lines[i]
        yield start + 1, buf
        for k in range(start + 1, i + 1):
            yield k + 1, ""
        i += 1


def _directive(line: str):
    m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif|define)\b\s*(.*)", line)
    return (m.group(1), m.group(2).strip()) if m else (None, None)


class Cond:
    """A preprocessor condition parsed and reduced to E: 'this branch is only compiled when one of POS is defined
    (or one of NEG is not)'.  Unknown pieces count as 'could be anything'."""

    def __init__(self, pos: set, neg: set = frozenset(), pos_re=None):
        self.pos, self.neg, self.pos_re = pos, neg, pos_re

    def parse(self, s: str):
        self.toks = re.findall(r"defined\s*\(\s*\w+\s*\)|defined\s+\w+|\w+|&&|\|\||[<>=!]=|[!()<>]|\S", s)
        self.k = 0
        try:
            node = self._or()
        except IndexError:
            return ("?",)
        return node if self.k == len(self.toks) else ("?",)

    def _peek(self):
        return self.toks[self.k] if self.k < len(self.toks) else None

    def _or(self):
        a = [self._and()]
        while self._peek() == "||":
            self.k += 1
            a.append(self._and())
        return a[0] if len(a) == 1 else ("or", a)

    def _and(self):
        a = [self._unary()]
        while self._peek() == "&&":
            self.k += 1
            a.append(self._unary())
        return a[0] if len(a) == 1 else ("and", a)

    def _unary(self):
        if self._peek() == "!":
            self.k += 1
            return ("not", self._unary())
        a = self._prim()
        op = self._peek()
        if op in ("==", ">=", ">", "<=", "<", "!="):
            self.k += 1
            b = self._prim()
            # NAME >= 700, NAME > 0, NAME == 3: false while NAME is undefined (0); NAME < 610 is not
            if a[0] == "def" and b[0] == "num" and (op == ">" or (op == ">=" and b[1] != "0") or
                                                     (op == "==" and b[1] != "0")):
                return ("def", a[1])
            return ("?",)
        return a

    def _prim(self):
        t = self.toks[self.k]
        self.k += 1
        if t == "(":
            node = self._or()
            if self._peek() == ")":
                self.k += 1
            return node
        m = re.match(r"defined\s*\(?\s*(\w+)", t)
        if m:
            return ("def", m.group(1))
        if re.fullmatch(r"\d+[uUlL]*", t):
            return ("num", t.rstrip("uUlL"))
        if re.fullmatch(r"[A-Za-z_]\w*", t):
            if self._peek() == "(":   # a function-like macro: unknown
                depth = 0
                while self.k < len(self.toks):
                    depth += {"(": 1, ")": -1}.get(self.toks[self.k], 0)
                    self.k += 1
                    if depth == 0:
                        break
                return ("?",)
            return ("def", t)   # a bare macro: true only when defined and non-zero
        return ("?",)

    def e(self, node, negated=False) -> bool:
        kind = node[0]
        if kind == "not":
            return self.e(node[1], not negated)
        if kind in ("and", "or"):
            parts = [self.e(x, negated) for x in node[1]]
            return any(parts) if (kind == "and") != negated else all(parts)   # De Morgan
        if kind == "num":
            return (node[1] == "0") != negated   # #if 0 (or the #else of #if 1)
        if kind == "def":
            if negated:
                return node[1] in self.neg
            return node[1] in self.pos or bool(self.pos_re and self.pos_re.match(node[1]))
        return False


def branch_flags(text: str, pos: set, neg: set = frozenset(), pos_re=None) -> list:
    """Per line (1-based): inside a preprocessor branch only compiled when one of pos (or a name pos_re matches) is
    defined, or one of neg is not."""
    cond = Cond(pos, neg, pos_re)
    out = [False] * (text.count("\n") + 3)
    stack = []   # per open #if: [conditions of the branches before, node of this branch, its E]
    for no, line in joined_lines(text):
        kind, arg = _directive(line)
        if kind in ("if", "ifdef", "ifndef"):
            name = (arg.split() or ["?"])[0]
            node = cond.parse(arg) if kind == "if" else (("def", name) if kind == "ifdef" else ("not", ("def", name)))
            stack.append([[], node, cond.e(node)])
        elif kind in ("elif", "else") and stack:
            prev = stack[-1][0] + [stack[-1][1]]
            node = ("and", [("not", p) for p in prev] + ([cond.parse(arg)] if kind == "elif" else []))
            stack[-1] = [prev, node, cond.e(node)]
        elif kind == "endif" and stack:
            stack.pop()
        out[no] = any(f[2] for f in stack)
    return out


def derived(texts, pos: set, neg: set = frozenset(), pos_re=None) -> set:
    """Object-like macros #defined (to non-zero) only inside branches that give E - e.g. a T_DEV (1 under
    defined(__CUDA_ARCH__), 0 otherwise) or STRATA_X86."""
    inside, outside = set(), set()
    for text in texts:
        if "define" not in text:
            continue
        flags = branch_flags(text, pos, neg, pos_re)
        for no, line in joined_lines(text):
            kind, arg = _directive(line)
            m = re.match(r"(\w+)(?:\s+(.*))?$", arg or "") if kind == "define" else None
            if not m or (m.group(2) or "").strip() in ("0", "false"):
                continue
            (inside if flags[no] else outside).add(m.group(1))
    return inside - outside


DEVICE_QUAL = re.compile(r"\b(__global__|__device__)\b")
HOST_QUAL = re.compile(r"\b__host__\b")


def device_only_macros(texts) -> set:
    """Qualifier macros that expand to __device__ / __global__ without __host__ (a function body follows them)."""
    out = set()
    for text in texts:
        for _, line in joined_lines(text):
            kind, arg = _directive(line)
            m = re.match(r"(\w+)\s+(.*)$", arg or "") if kind == "define" else None
            if m and DEVICE_QUAL.search(m.group(2)) and not HOST_QUAL.search(m.group(2)) and "{" not in m.group(2):
                out.add(m.group(1))
    return out


def device_bodies(code: str, qual_macros: set) -> set:
    """Lines inside the bodies of __global__ / __device__ (not __host__) functions and lambdas (code: stripped)."""
    macro = re.compile(r"\b(" + "|".join(sorted(qual_macros)) + r")\b") if qual_macros else None
    if not DEVICE_QUAL.search(code) and not (macro and macro.search(code)):
        return set()
    src = code.split("\n")
    pp = set()   # preprocessor lines (continuations included) stay out of the brace scan
    for no, line in joined_lines(code):
        if line.lstrip().startswith("#"):
            k = no
            pp.add(k)
            while src[k - 1].endswith("\\") and k < len(src):
                k += 1
                pp.add(k)
    text = "\n".join("" if i + 1 in pp else s for i, s in enumerate(src))
    lines, depth, start, line, dev_depth = set(), 0, 0, 1, None
    for m in re.finditer(r"[{};\n]", text):
        c, i = m.group(0), m.start()
        if c == "\n":
            line += 1
            if dev_depth is not None:
                lines.add(line)
        elif c == "{":
            if dev_depth is None:
                head = text[start:i]
                if not HOST_QUAL.search(head) and (DEVICE_QUAL.search(head) or (macro and macro.search(head))):
                    dev_depth = depth
                    lines.add(line)
            depth += 1
            start = i + 1
        elif c == "}":
            depth -= 1
            if dev_depth is not None and depth <= dev_depth:
                dev_depth = None
            start = i + 1
        else:
            start = i + 1
    return lines


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


_TREE = {}


def tree():
    """The tree's sources (stripped) and the macros derived from them, read once."""
    if not _TREE:
        texts = {}
        for d in SRC_DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.suffix in SRC_EXT and p.is_file():
                    texts[rel(p)] = strip_code(p.read_text(encoding="utf-8", errors="replace"))
        _TREE.update(texts=texts,
                     non_msvc=NON_MSVC | derived(texts.values(), NON_MSVC, MSVC_ONLY, AMD_GPU),
                     device=DEVICE | derived(texts.values(), DEVICE),
                     dev_quals=device_only_macros(texts.values()))
    return _TREE


def gnu_findings(r: str, code: str, t=None):
    """[(line, what)] of check 1 in one stripped source r (repo-relative path)."""
    t = t or tree()
    if r in MSVC_SKIP_FILES or any(r.startswith(d) for d in MSVC_SKIP_DIRS) or not ANY_GNU.search(code):
        return []
    skip = branch_flags(code, t["non_msvc"], MSVC_ONLY, AMD_GPU)
    dev = branch_flags(code, t["device"])
    bodies = device_bodies(code, t["dev_quals"])
    found = []
    for no, line in enumerate(code.split("\n"), 1):
        if skip[no] or not line.strip():
            continue
        device = dev[no] or no in bodies
        for m in BUILTIN.finditer(line):
            name = m.group(0)
            if name not in ALLOWED_BUILTINS and not (device and name in DEVICE_BUILTINS):
                found.append((no, name))
        for rx, what in GNU_ONLY:
            if rx.search(line):
                found.append((no, what))
        if not device and HOST_ASM.search(line):
            found.append((no, "inline asm in host code"))
    return found


def all_findings():
    t = tree()
    if "findings" not in t:
        t["findings"] = [(r,) + f for r, code in t["texts"].items() for f in gnu_findings(r, code, t)]
    return t["findings"]


def scan_snippet(text: str, path="src/x.cu"):
    """Check 1 on a snippet with the tree's derived macros (for the tests below)."""
    t = dict(tree())
    code = strip_code(text)
    t["non_msvc"] = t["non_msvc"] | derived([code], NON_MSVC, MSVC_ONLY, AMD_GPU)
    t["device"] = t["device"] | derived([code], DEVICE)
    return gnu_findings(path, code, t)


class GnuOnlyWhereMsvcCompiles(unittest.TestCase):
    def test_tree(self):
        gnu = all_findings()
        self.assertEqual([], ["%s:%d: %s" % f for f in gnu],
                         "GNU-only constructs in code Windows NVIDIA builds compile (see this file's docstring)")

    def test_skip_lists_current(self):
        for r in MSVC_SKIP_FILES:
            self.assertTrue((ROOT / r).is_file(), r)
        for d in MSVC_SKIP_DIRS:
            self.assertTrue((ROOT / d).is_dir(), d)

    def test_the_h2f_break_is_caught(self):
        src = ("#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n#define T_DEV 1\n#else\n"
               "#define T_DEV 0\n#endif\n"
               "__host__ __device__ inline float h2f(unsigned x) {\n#if T_DEV\n    return __uint_as_float(x);\n"
               "#else\n    float f;\n    __builtin_memcpy(&f, &x, 4);\n    return f;\n#endif\n}\n")
        self.assertEqual([(11, "__builtin_memcpy")], scan_snippet(src))
        self.assertEqual([], scan_snippet(src.replace("__builtin_memcpy", "std::memcpy")))

    def test_device_code_not_exempt_but_hints_are(self):
        src = ("__device__ float f(const float* p, unsigned u) {\n    float x;\n    __builtin_memcpy(&x, p, 4);\n"
               "    if (__builtin_expect(u > 3, 0)) x += 1.0f;\n    asm volatile(\"\" ::: \"memory\");\n"
               "    return x;\n}\n")
        self.assertEqual([(3, "__builtin_memcpy")], scan_snippet(src))
        host = src.replace("__device__", "__host__ __device__")
        self.assertEqual([(3, "__builtin_memcpy"), (4, "__builtin_expect"), (5, "inline asm in host code")],
                         scan_snippet(host))

    def test_guards(self):
        body = "int f(int* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }\n"
        flagged = [(1, "GNU __atomic builtin (std::atomic works everywhere)")]
        self.assertEqual(flagged, scan_snippet(body, "src/x.cpp"))
        for guard in ("defined(__GNUC__) || defined(__clang__)", "!defined(_MSC_VER)", "defined(__linux__)",
                      "defined(STRATA_USE_HIP)", "defined(__x86_64__) && !defined(_WIN32)", "0"):
            self.assertEqual([], scan_snippet("#if %s\n%s#endif\n" % (guard, body), "src/x.cpp"), guard)
        for guard in ("defined(__CUDA_ARCH__)", "!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700",
                      "defined(__GNUC__) || defined(_MSC_VER)", "__CUDA_ARCH__ < 610", "1"):
            self.assertEqual(flagged, [(n - 1, w) for n, w in scan_snippet("#if %s\n%s#endif\n" % (guard, body),
                                                                             "src/x.cpp")], guard)
        self.assertEqual([], scan_snippet("#ifdef _MSC_VER\nint g;\n#else\n%s#endif\n" % body, "src/x.cpp"))
        self.assertEqual([(4, flagged[0][1])],
                         scan_snippet("#ifndef _MSC_VER\nint g;\n#else\n%s#endif\n" % body, "src/x.cpp"))
        self.assertEqual([], scan_snippet("// __builtin_memcpy in a comment\nconst char* s = \"__attribute__\";\n"))


if __name__ == "__main__":
    if "--list" in sys.argv:
        for f in all_findings():
            print("msvc  %s:%d: %s" % f)
        sys.exit(0)
    unittest.main()

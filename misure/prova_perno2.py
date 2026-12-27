"""prova_perno2.py - for the second series: the engine of prova_perno.py with MANTISSA_POOL_PIN=3 too (any core with an L3 but the
host's) and a count of the experts a round's tokens share.  Built into bin/perno2/main; the sources are put back after.
misura_qwen.py's potenza gets the arm perno-l3 and how late an ordinary thread wakes (sveglia.py).
The engine takes MANTISSA_TQ=1, 2, 4, 8, 11 or 14 too (tq_righe.cuh: Gyro's experts on the GPU; arms tq-1 ...).
Builds bin/tq_banco.exe too (tq_banco.cu: Gyro's experts on the GPU, today's kernels against others)."""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "sorgenti-mantissa"
POOL, EXPERTS, IQ = "src/kernels/cpu/pool.cpp", "src/core/expert_source.cpp", "src/kernels/cuda/iq_kernels.cu"
EDITS = {POOL: [
    ("std::atomic<int> g_l3_cores{-1};\n",
     "std::atomic<int> g_l3_cores{-1};\nuint64_t g_kind[64] = {}, g_l3 = 0;   // a core's kind, and every core with an L3: the host's left out\n"),
    ("            for (const C& c : found) cores.push_back(c.cpu);\n",
     "            for (const C& c : found) cores.push_back(c.cpu);\n"
     "            for (const C& c : found) {\n"
     "                uint64_t m = 0;\n"
     "                for (const C& d : found) {\n"
     "                    if (d.cpu == found[0].cpu) continue;\n"
     "                    if (d.l3 == c.l3 && d.eff == c.eff) m |= 1ull << (d.cpu & 63);\n"
     "                    if (d.l3) g_l3 |= 1ull << (d.cpu & 63);\n"
     "                }\n"
     "                g_kind[c.cpu & 63] = m;\n"
     "            }\n"),
    ("            pin_this_thread(core);\n            worker(i);\n",
     "            const char* how = std::getenv(\"MANTISSA_POOL_PIN\");\n"
     "            if (how == nullptr || how[0] == '1') pin_this_thread(core);\n"
     "#if defined(_WIN32)\n"
     "            else if (const uint64_t m = how[0] == '3' ? g_l3 : how[0] == '2' && core >= 0 ? g_kind[core & 63] : 0; m != 0)\n"
     "                SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) m);\n"
     "#endif\n"
     "            worker(i);\n"),
], EXPERTS: [
    ("        P.counts[0] = groups;\n",
     "        P.counts[0] = groups;\n"
     "        {\n"
     "            static long long calls = 0, tc[17] = {}, tg[17] = {}, te[17] = {}, td[17] = {};\n"
     "            const int tt = n_tok < 16 ? (int) n_tok : 16;\n"
     "            ++tc[tt]; tg[tt] += groups; te[tt] += entries; td[tt] += nd;\n"
     "            if (++calls % 4000 == 0) {\n"
     "                std::fprintf(stderr, \"mantissa gruppi:\");\n"
     "                for (int q = 1; q <= 16; ++q)\n"
     "                    if (tc[q] > 0)\n"
     "                        std::fprintf(stderr, \" T%d strati %lld vram %.2f di %.2f distinti %.2f |\", q, tc[q], (double) tg[q] / tc[q],\n"
     "                                     (double) te[q] / tc[q], (double) td[q] / tc[q]);\n"
     "                std::fprintf(stderr, \"\\n\");\n"
     "            }\n"
     "        }\n"),
], IQ: [
    ("bool native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,\n",
     "namespace {\n#include \"../../../misure/tq_righe.cuh\"\n}  // namespace\n\n"
     "bool native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,\n"),
    ("    if (L.u_type >= 0 && L.u_type != L.gu_type) {\n        // a mixed layer: the gate rows",
     "    static const int tqv = [] { const char* e = std::getenv(\"MANTISSA_TQ\"); return e ? std::atoi(e) : 0; }();\n"
     "    const bool tqs = tqv != 0 && L.gu_type == 144 && L.d_type == 144 && (L.u_type < 0 || L.u_type == 144) && grp_dptr == nullptr;\n"
     "    if (tqs) launch_v<false>(tqv, L, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up, (int) gy, s);\n"
     "    else if (L.u_type >= 0 && L.u_type != L.gu_type) {\n        // a mixed layer: the gate rows"),
    (", (unsigned) gy);\n    switch (L.d_type) {\n",
     ", (unsigned) gy);\n    if (tqs) launch_v<true>(tqv, L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, nullptr, (int) gy, s);\n"
     "    else switch (L.d_type) {\n"),
]}
MISURA = [
    ("         (\"perno-no\", None, {\"MANTISSA_POOL_PIN\": \"0\"}),",
     "         *((f\"tq-{v}\", None, {\"MANTISSA_TQ\": str(v)}) for v in (1, 2, 4, 8, 11, 14)),\n"
     "         (\"perno-l3\", None, {\"MANTISSA_POOL_PIN\": \"3\"}), (\"perno-no\", None, {\"MANTISSA_POOL_PIN\": \"0\"}),"),
    ("        self.got, self.end, self.cpu = [], threading.Event(), cpu_times()\n",
     "        self.got, self.end, self.cpu = [], threading.Event(), cpu_times()\n"
     "        self.wake = subprocess.Popen([sys.executable, \"-B\", str(Path(__file__).resolve().parent / \"sveglia.py\")],\n"
     "                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)\n"),
    ("        a, b = self.cpu, cpu_times()\n",
     "        a, b = self.cpu, cpu_times()\n"
     "        wake = json.loads(self.wake.communicate(timeout=10)[0] or \"{}\")\n"),
    ("\"limit_w\": mid(5), \"cpu_pct\": busy}", "\"limit_w\": mid(5), \"cpu_pct\": busy, **wake}"),
    ("memoria MHz | processore occupato |\", \"|---\" * 11 + \"|\"]",
     "memoria MHz | sveglia p99 ms | sveglia peggiore ms | processore occupato |\", \"|---\" * 13 + \"|\"]"),
    ("                (\"mem_mhz\", 0), (\"cpu_pct\", 0))) + \"% |\")",
     "                (\"mem_mhz\", 0), (\"wake_p99\", 1), (\"wake_max\", 1), (\"cpu_pct\", 0))) + \"% |\")"),
]


BANCO = """
# ---- tq_banco (not part of the engine) ----
add_executable(tq_banco misure/tq_banco.cu)
target_include_directories(tq_banco PRIVATE include third_party/ggml)
target_link_libraries(tq_banco PRIVATE ${_strata_gpu_runtime_target})
"""


def edited(path, edits):
    raw = path.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"{path.name}: this text is there {text.count(old)} times, not once: {old[:60]!r}. Nothing changed.")
        text = text.replace(old, new)
    return (text.replace("\n", "\r\n") if "\r\n" in raw else text).encode("utf-8")


def main():
    if "perno-l3" not in (HERE / "misura_qwen.py").read_text(encoding="utf-8"):
        (HERE / "misura_qwen.py").write_bytes(edited(HERE / "misura_qwen.py", MISURA))
    bat = SRC / "costruisci-misure.bat"                 # (what costruisci.py ran last: the engine alone)
    if not bat.is_file():
        sys.exit(f"no {bat}")
    steps = bat.read_text(encoding="utf-8")
    if steps.count("--target mantissa ") != 2:
        sys.exit(f"{bat.name} doesn't build the engine alone, as expected:\n{steps}")
    new = {f: edited(SRC / f, e) for f, e in EDITS.items()}
    cm = SRC / "CMakeLists.txt"
    if "tq_banco" not in cm.read_text(encoding="utf-8"):
        with open(cm, "a", encoding="utf-8") as f:
            f.write(BANCO)
    for f in ("tq_banco.cu", "tq_righe.cuh"):
        shutil.copyfile(HERE / f, SRC / "misure" / f)
    mine = SRC / "costruisci-turno2.bat"
    mine.write_text(steps.replace("--target mantissa ", "--target mantissa tq_banco "), encoding="utf-8")
    to = HERE / "bin" / "perno2" / "main"
    try:
        for f, b in new.items():
            (SRC / f).write_bytes(b)
        if subprocess.run(["cmd", "/c", str(mine)], cwd=SRC).returncode:
            sys.exit("the build stopped")
        made = [p for p in (SRC / "build").rglob("mantissa.exe") if p.is_file()]
        to.mkdir(parents=True, exist_ok=True)
        shutil.copy2(made[0], to / "mantissa.exe")
        shutil.copy2(HERE / "bin" / "costruito.json", to.parent / "costruito.json")
        shutil.copy2([p for p in (SRC / "build").rglob("tq_banco.exe") if p.is_file()][0], HERE / "bin" / "tq_banco.exe")
    finally:
        mine.unlink(missing_ok=True)
        subprocess.run(["git", "-C", str(SRC), "checkout", "--", *EDITS], check=True)
    if b"mantissa gruppi:" not in (to / "mantissa.exe").read_bytes():
        sys.exit("the new engine doesn't count the experts: it was not compiled in")
    print("ready:", to / "mantissa.exe")


if __name__ == "__main__":
    main()

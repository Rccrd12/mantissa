"""tools/kld_vs_llama.py - how far Mantissa's next-token distributions are from llama.cpp's, on the same GGUF.
(bench/kld.md: the method, how to build and run it, how to read the report.)

The question: with the same quantized model, does Mantissa compute what llama.cpp computes?  Three runs read the same
token ids of the same texts, teacher-forced (no sampling), and write the full logits of every Nth position:

    ref        llama.cpp, KV cache F16              the reference
    llama      llama.cpp, KV cache q4_0 (K and V)   what llama.cpp gives with a 4-bit KV cache
    mantissa   Mantissa, --kv q4_0                  the engine with its own 4-bit KV cache, the setup's other settings

Both 4-bit caches are rotated (Hadamard) before they are quantized: Mantissa's always, llama.cpp's by default (its
LLAMA_ATTN_ROT_DISABLE turns that off; this script leaves it on).  Then, for each pair, at each kept position:
KL(P_a || P_b) in nats, whether the most likely token is the same, the probability each gives the text's next token
(perplexity).  `mantissa` against `ref` next to `llama` against `ref` is the answer: the same distance is the same
quality.  `llama` against `mantissa` is the difference between the two engines with the same 4-bit cache.

Mantissa reads the first part of each text as it reads a prompt (its batched prefill) and the rest through its decode
path (verify windows, every token committed: --prefill-until); the report gives the two parts separately.

The texts (downloaded once into <out>/text, then reused - keep the folder to repeat the run on other hardware):
    wiki   English Wikipedia prose: wikitext-2 test, the first 8,192 tokens (what llama.cpp's KLD numbers use)
    it     Italian Wikipedia: seven articles, 8,192 tokens
    code   Mantissa's own Python and C++/CUDA sources, 8,192 tokens
    long   wikitext-2 test after `wiki`, 32,768 tokens: the 4-bit cache 30K tokens deep

One run at a time on the GPU: the script stops when another program is computing on it (close Mantissa first).
It resumes where it stopped: a finished step is not run again.  Each dump (~2 GB) is deleted once its segment is
scored (--keep-dumps keeps them).

    python tools/kld_vs_llama.py --gguf <...-00001-of-00002.gguf> --dump <llm_logits_dump.exe> [--config <json>]

--dump: tools/llm_logits_dump.cpp built with llama.cpp (tools/kld/CMakeLists.txt).  --config: the setup's
mantissa-qwen4-35b.json (default: the one beside this repository, else %LOCALAPPDATA%\\Programs\\Mantissa\\).
--hq-gguf <file>: also score every run against a higher-precision GGUF of the same model (BF16 or Q8_0), read by
llama.cpp with an F16 cache - it needs RAM for the whole file (--hq-gpu: only its experts there, the rest on the GPU).
--also NAME:CONFIG (with --hq-gguf, repeatable): another config of the same model, scored against `hq`.  This is how two
quants are compared: `ref` says how faithfully an engine computes one file, `hq` how close a file is to a better one.
--arm NAME:VAR=VALUE[,VAR=VALUE...] (repeatable): one more Mantissa run with those environment variables, scored against
`ref` and against `mantissa` - an engine option that changes the answers, measured on the same texts (Fast routing:
--arm tail:MANTISSA_FAST_ROUTING=tail; bench/fast-routing.md).  --no-llama-q4 leaves out the llama.cpp q4_0 run.
Mistral 5 Nano and the models of the general engine (a config whose engine is mantissa-nemochonk or mantissa-gemma4): both
engines keep an F16 KV cache there, so `llama` is llama.cpp's own other way through the same file, with its cache of
experts in VRAM (--moe-cache-mib, --moe-cache-cpu-share) where `ref` computes every expert on the CPU.  How far apart
those two are is the measure for `mantissa` against `ref`.  The engine is a build with tools/kld/add_dump.py's options.
Every sequence begins with the model's first token where its vocabulary asks for one (Gemma, Mistral; not Qwen).
--before TEXT puts a text with special tokens after it: a model trained only on chats gives a plain text a perplexity of
thousands, so its texts go in as an answer of its chat format.  Its positions are not scored.
--kv config: Mantissa with its config's own KV cache (what the app runs: NVFP4 in the Qwen4 setup, where some prompt
kernels differ from q4_0's) instead of q4_0; --kv <type> any other.  The `llama` run keeps q4_0 either way.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import mantissa_names  # noqa: E402

WIKITEXT_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
WIKITEXT_MEMBER = "wikitext-2-raw/wiki.test.raw"
IT_TITLES = ["Divina Commedia", "Alessandro Manzoni", "Rinascimento", "Leonardo da Vinci", "Storia d'Italia",
             "Impero romano", "Costituzione della Repubblica Italiana"]
CODE_FILES = ["serve/server.py", "src/program/generate.cpp", "src/kernels/cuda/sampler.cu", "mantissa.py"]
USER_AGENT = "kld-bench/1.0 (llama.cpp comparison script)"

# name, text, first token, tokens, keep every Nth position, Mantissa's batched prefix (the rest: its decode path)
SEGMENTS = [
    ("wiki", "wiki", 0, 8192, 4, 4096),
    ("it", "it", 0, 8192, 4, 4096),
    ("code", "code", 0, 8192, 4, 4096),
    ("long", "wiki", 8192, 32768, 16, 30720),
]
RUNS = ("ref", "llama", "mantissa")
PAIRS = (("ref", "llama"), ("ref", "mantissa"), ("llama", "mantissa"))
LLAMA_OT = r"exps=CPU"           # the routed experts in RAM, the rest on the GPU (llama.cpp's -ot / -ncmoe 40)
# the config's flags that only the server or the drafters use, with their value count (dropped for a teacher-forced run)
DROP_FLAGS = {"--mtp": 1, "--dflash2": 1, "--dflash2-vocab": 1, "--dflash2-t": 1, "--dflash2-weights": 1, "--dflash2-tap": 1,
              "--draft-switch": 0, "--spec-min-p": 1, "--mtp-max-t": 1, "--vision": 0, "--prompt-cache": 1,
              "--prompt-cache-every": 1, "--decode-cache-every": 1, "--short-read": 1, "--parallel": 1,
              "--kv": 1, "--kv-resident": 1, "--kv-streaming": 1, "--max-context": 1, "--max-new": 1,
              "--tokens": 1, "--tokens-file": 1, "--dump-logits": 1, "--logits-stride": 1, "--prefill-until": 1,
              "--seed": 1, "--temperature": 1, "--top-k": 1, "--top-p": 1, "--greedy": 0, "--draft-log": 1,
              "--serve": 0, "--eos": 1, "--control-vector": 1, "--control-vector-scaled": 1, "--turn-token": 1, "--suffix-draft": 1}


def say(*a):
    print("[kld]", *a, flush=True)


# the engines without a 4-bit KV cache, by the words in their program's name
F16_ENGINES = ("nemochonk", "gemma4")


def f16_engine(cfg: dict) -> bool:
    return any(w in Path(str(cfg["exe"]).replace("\\", "/")).name for w in F16_ENGINES)


# ------------------------------------------------------------------ positions (the engine's logits_selection)
def kept_positions(n: int, every: int) -> list[int]:
    """Positions 0, every, 2*every, ... and the last one once (strata/program/logits_selection.hpp)."""
    return [p for p in range(n) if p % every == 0 or p == n - 1]


# ------------------------------------------------------------------ the texts
def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def make_texts(out: Path) -> dict[str, Path]:
    d = out / "text"
    d.mkdir(parents=True, exist_ok=True)
    paths = {k: d / f"{k}.txt" for k in ("wiki", "it", "code")}
    if not paths["wiki"].exists():
        say("downloading wikitext-2 (test) from", WIKITEXT_URL)
        z = zipfile.ZipFile(io.BytesIO(_get(WIKITEXT_URL)))
        paths["wiki"].write_bytes(z.read(WIKITEXT_MEMBER))
    if not paths["it"].exists():
        parts = []
        for t in IT_TITLES:
            q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                        "formatversion": 2, "redirects": 1, "titles": t})
            say("downloading it.wikipedia.org:", t)
            page = json.loads(_get("https://it.wikipedia.org/w/api.php?" + q))["query"]["pages"][0]
            parts.append(f"{page['title']}\n\n{page.get('extract', '').strip()}\n")
        paths["it"].write_text("\n\n".join(parts), encoding="utf-8")
    if not paths["code"].exists():
        parts = []
        for f in CODE_FILES:
            p = ROOT / f
            if p.is_file():
                parts.append(p.read_text(encoding="utf-8", errors="replace")[:24000])
        if not parts:
            sys.exit(f"no source file found under {ROOT} for the code text")
        paths["code"].write_text("\n\n".join(parts), encoding="utf-8")
    return paths


def make_ids(out: Path, gguf: Path, dump: Path, texts: dict[str, Path], before: str = "") -> tuple[dict[str, list[int]], int]:
    """Each segment's token ids (llama.cpp's tokenizer), in <out>/ids/<segment>.txt, and how many start tokens they have:
    the model's first token, where its vocabulary asks for one, then `before`."""
    d = out / "ids"
    d.mkdir(parents=True, exist_ok=True)
    fs = d / "start.txt"
    if not fs.exists():
        (d / "before.txt").write_bytes(before.encode("utf-8"))
        run([str(dump), "--tokenize-start", str(d / "before.txt"), str(gguf), str(fs)], out / "logs" / "tokenize-start.log")
    start = [int(x) for x in fs.read_text().split()]
    full = {}
    for seg, text, first, n, _every, _until in SEGMENTS:
        f = d / f"{seg}.txt"
        if not f.exists():
            if text not in full:
                ft = d / f"{text}.all.txt"
                if not ft.exists():
                    run([str(dump), "--tokenize", str(texts[text]), str(gguf), str(ft)], out / "logs" / f"tokenize-{text}.log")
                full[text] = [int(x) for x in ft.read_text().split()]
            ids = (start + full[text][first:])[:n]
            if len(ids) < n:
                sys.exit(f"the {text} text has {len(full[text])} tokens: {first + n} are needed for {seg}")
            f.write_text(" ".join(map(str, ids)) + "\n")
    return {s[0]: [int(x) for x in (d / f"{s[0]}.txt").read_text().split()] for s in SEGMENTS}, len(start)


# ------------------------------------------------------------------ running things
def run(cmd: list[str], log: Path, env: dict | None = None, cwd: str | None = None) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        lf.write(" ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n\n")
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    if p.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        sys.exit(f"failed ({p.returncode}): {cmd[0]}\n  log: {log}\n  " + "\n  ".join(tail))
    return time.time() - t0


def gpu_busy() -> list[str]:
    """Other programs computing on the GPU (nvidia-smi), [] when none or when nvidia-smi is not there."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in r.stdout.splitlines() if line.strip()]


def check_gpu_free(force: bool):
    busy = gpu_busy()
    if busy and not force:
        sys.exit("another program is computing on the GPU - one measurement at a time (close Mantissa, llama.cpp, "
                 "games...; --force to run anyway):\n  " + "\n  ".join(busy))


def check_disk(path: Path, need: int):
    free = shutil.disk_usage(path).free
    if free < need:
        sys.exit(f"{free / 2**30:.1f} GiB free on {path}'s disk, {need / 2**30:.1f} GiB needed for the next dump")


def find_config(given: str | None) -> Path:
    if given:
        return Path(given)
    cands = [ROOT / "mantissa-qwen4-35b.json"]
    if os.environ.get("LOCALAPPDATA"):
        cands.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Mantissa" / "mantissa-qwen4-35b.json")
    for c in cands:
        if c.is_file():
            return c
    sys.exit("mantissa-qwen4-35b.json not found (" + ", ".join(map(str, cands)) + "): pass --config")


# Mantissa's KV cache in these runs: q4_0 (the default, as every report before --kv), another --kv value, or "config"
# for the config's own (the engine's default when the config sets none)
MANTISSA_KV = "q4_0"


def mantissa_kv(cfg: dict) -> str | None:
    if MANTISSA_KV != "config":
        return MANTISSA_KV
    src = list(cfg["args"])
    for i, a in enumerate(src[:-1]):
        if a == "--kv":
            return str(src[i + 1])
    return None


def mantissa_cmd(cfg: dict, ids_file: Path, dump: Path, n: int, every: int, until: int) -> list[str]:
    """The engine's teacher-forced run: the config's settings without the server's and the drafters', a 4-bit KV
    cache all in VRAM, the prompt's logits every `every` positions, positions >= `until` through the decode path."""
    args, src = [], list(cfg["args"])
    i = 0
    while i < len(src):
        a = src[i]
        if a in DROP_FLAGS:
            i += 1 + DROP_FLAGS[a]
            continue
        args.append(a)
        i += 1
    ctx = (n + 64 + 1023) // 1024 * 1024
    if f16_engine(cfg):
        return [str(cfg["exe"])] + args + ["--max-context", str(ctx), "--tokens", "@" + str(ids_file), "--dump-logits",
                                           str(dump), "--logits-stride", str(every), "--prefill-until", str(until)]
    kv = mantissa_kv(cfg)
    if kv is not None:
        args += ["--kv", kv]
    args += ["--kv-streaming", "off", "--max-context", str(ctx), "--max-new", "1", "--greedy",
             "--tokens-file", str(ids_file), "--dump-logits", str(dump), "--logits-stride", str(every),
             "--prefill-until", str(until)]
    return [str(cfg["exe"])] + args


def parse_arm(spec: str) -> tuple[str, dict]:
    """--arm NAME:VAR=VALUE[,VAR=VALUE...] -> (NAME, {VAR: VALUE})."""
    name, sep, rest = spec.partition(":")
    if not sep or not name.replace("_", "").replace("-", "").isalnum() or name in RUNS or name == "hq":
        raise ValueError(f"--arm {spec!r}: NAME:VAR=VALUE[,VAR=VALUE...], NAME a word other than {', '.join(RUNS)}, hq")
    env, last = {}, None
    for kv in rest.split(","):
        k, eq, v = kv.partition("=")
        if eq and k and k.upper() == k and k.replace("_", "").isalnum() and not k[0].isdigit():
            env[k] = v
            last = k
        elif last is not None:      # a comma inside a value (MANTISSA_FAST_ROUTING=tail,w=0.03)
            env[last] += "," + kv
        else:
            raise ValueError(f"--arm {spec!r}: {kv!r} is not VAR=VALUE")
    if not env:
        raise ValueError(f"--arm {spec!r}: no VAR=VALUE")
    return name, env


def mantissa_env(cfg: dict) -> dict:
    """As serve/server.py's child_env: the config's GPU and settings, the CUDA libraries the setup installed."""
    env = dict(os.environ)
    gpus = cfg.get("gpu")
    if isinstance(gpus, list) and gpus:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    mantissa_names.export_env(env, cfg.get("env"))
    env["MANTISSA_HEAD2"] = "0"          # every word's exact score (an answer leaves the unlikely words out)
    env["MANTISSA_G4_HEAD2"] = "0"       # (the general engine's)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


def llama_cmd(dump_exe: Path, gguf: Path, ids_file: Path, out: Path, n: int, every: int, kv: str, gpu: bool,
              cache: tuple[int, float] | None = None, cpu_experts: int = 0) -> list[str]:
    cmd = [str(dump_exe), "--ctk", kv, "--ctv", kv, "--fa", "on", "--ubatch", "512", "--ctx", str(n + 8),
           "--keep-every", str(every), "--header", "--quiet", "--swa-cut"]
    if gpu:
        cmd += ["--ngl", "999", "--ot", LLAMA_OT]
    if cache:
        cmd += ["--moe-cache-mib", str(cache[0]), "--moe-cache-cpu-share", str(cache[1])]
    if cpu_experts:                      # (without it a prompt's batches take the experts to the GPU, as `llama` does)
        cmd += ["--no-op-offload", "--threads", str(cpu_experts)]
    return cmd + [str(gguf), str(out), "@" + str(ids_file)]


# ------------------------------------------------------------------ dumps and scores
class Rows:
    """A dump's float32 rows [n_rows, n_vocab], read from the file when they are asked for: a map of three dumps would
    fill the RAM of a PC in use."""

    def __init__(self, path: Path, nr: int, nv: int):
        self.path, self.shape = path, (nr, nv)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, s: slice):
        import numpy as np
        lo, hi, _ = s.indices(self.shape[0])
        nv = self.shape[1]
        return np.fromfile(self.path, dtype=np.float32, count=(hi - lo) * nv, offset=8 + lo * nv * 4).reshape(hi - lo, nv)


def read_dump(path: Path):
    """(n_vocab, Rows) from a dump with the engine's header."""
    with open(path, "rb") as f:
        nv, nr = struct.unpack("<ii", f.read(8))
    size = path.stat().st_size
    if size != 8 + nv * nr * 4:
        raise ValueError(f"{path}: the header says {nr} x {nv}, the file has {size} bytes")
    return nv, Rows(path, nr, nv)


def log_softmax(x):
    import numpy as np
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.exp(y).sum(axis=1, keepdims=True))


def score_pair(a, b, positions: list[int], ids: list[int], chunk: int = 32) -> dict:
    """Per kept position: KL(P_a || P_b), top-1 the same, b's top-5 holding a's top-1, log-probs of the next token."""
    import numpy as np
    if not len(a) == len(b) == len(positions):
        raise ValueError(f"{len(a)} and {len(b)} rows for {len(positions)} positions")
    nv = min(a.shape[1], b.shape[1])
    n = len(ids)
    out = {k: [] for k in ("kld", "top1", "top5", "lpa", "lpb", "extra")}
    for r0 in range(0, len(positions), chunk):
        ra, rb = np.asarray(a[r0:r0 + chunk]), np.asarray(b[r0:r0 + chunk])
        la, lb = log_softmax(ra), log_softmax(rb)
        # the probability past the shared vocabulary (a padded head): reported, then left out
        extra = np.maximum(1 - np.exp(la[:, :nv]).sum(1), 1 - np.exp(lb[:, :nv]).sum(1))
        la, lb = la[:, :nv], lb[:, :nv]
        pa = np.exp(la)
        kld = (pa * (la - lb)).sum(axis=1)
        ta, tb = la.argmax(1), lb.argmax(1)
        top5b = np.argpartition(-lb, 5, axis=1)[:, :5]
        rows = range(r0, min(r0 + chunk, len(positions)))
        tgt = [ids[positions[r] + 1] if positions[r] + 1 < n else -1 for r in rows]
        out["kld"] += np.maximum(kld, 0.0).tolist()
        out["top1"] += (ta == tb).tolist()
        out["top5"] += [bool((top5b[k] == ta[k]).any()) for k in range(len(tgt))]
        out["lpa"] += [float(la[k, t]) if t >= 0 else float("nan") for k, t in enumerate(tgt)]
        out["lpb"] += [float(lb[k, t]) if t >= 0 else float("nan") for k, t in enumerate(tgt)]
        out["extra"] += extra.tolist()
    return {k: np.asarray(v) for k, v in out.items()}


def summarize(s: dict, mask=None) -> dict:
    import numpy as np
    if mask is None:
        mask = np.ones(len(s["kld"]), bool)
    k = s["kld"][mask]
    if len(k) == 0:
        return {"n": 0}
    have = mask & ~np.isnan(s["lpa"])
    lpa, lpb = s["lpa"][have], s["lpb"][have]
    dp = np.exp(lpb) - np.exp(lpa)
    return {"n": int(len(k)), "kld_mean": float(k.mean()), "kld_se": float(k.std(ddof=1) / math.sqrt(len(k))) if len(k) > 1 else 0.0,
            "kld_median": float(np.median(k)), "kld_p90": float(np.percentile(k, 90)), "kld_p99": float(np.percentile(k, 99)),
            "kld_p999": float(np.percentile(k, 99.9)), "kld_max": float(k.max()),
            "top1_same": float(s["top1"][mask].mean()), "top5_has_top1": float(s["top5"][mask].mean()),
            "ppl_a": float(math.exp(-lpa.mean())) if len(lpa) else float("nan"),
            "ppl_b": float(math.exp(-lpb.mean())) if len(lpb) else float("nan"),
            "ln_ppl_ratio": float((lpa - lpb).mean()) if len(lpa) else float("nan"),
            "rms_dp": float(np.sqrt((dp ** 2).mean())) if len(dp) else float("nan"),
            "extra_mass_max": float(s["extra"][mask].max())}


# ------------------------------------------------------------------ the report
ARMS: dict[str, dict] = {}   # --arm: more Mantissa runs, by name, with their environment
ALSO: dict[str, dict] = {}   # --also: Mantissa runs with other quants of the model, by name, with their config
LABEL = {"ref": "llama.cpp F16 KV", "llama": "llama.cpp q4_0 KV", "mantissa": "Mantissa q4_0 KV",
         "hq": "llama.cpp, the high-precision GGUF"}


def fmt_row(name: str, m: dict) -> str:
    if not m.get("n"):
        return f"| {name} | 0 | | | | | | | |"
    return (f"| {name} | {m['n']} | {m['kld_mean']:.5f} ± {m['kld_se']:.5f} | {m['kld_median']:.5f} | {m['kld_p99']:.4f} | "
            f"{m['kld_max']:.3f} | {100 * m['top1_same']:.2f}% | {100 * m['top5_has_top1']:.1f}% | "
            f"{100 * (math.exp(m['ln_ppl_ratio']) - 1):+.2f}% |")


def report(out: Path, meta: dict, pairs: list[tuple[str, str]]):
    import numpy as np
    head = ("| Text | Positions | Mean KLD (nats) ± SE | Median | 99th pct | Max | Same top-1 | Top-5 holds top-1 | "
            "PPL change |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines = [f"# KLD: Mantissa against llama.cpp, the same GGUF", "",
             f"Model: `{meta.get('gguf')}`  ", f"llama.cpp: {meta.get('llama_cpp')}  ", f"Mantissa: {meta.get('mantissa')}  ",
             f"Date: {time.strftime('%Y-%m-%d %H:%M')}", ""]
    summary = {}
    for a, b in pairs:
        lines += [f"## {LABEL[b]} against {LABEL[a]}", "", "KL(P_" + a + " ‖ P_" + b + "); PPL change: " + b +
                  "'s perplexity on the text against " + a + "'s.", "", head]
        alls = []
        for seg, *_ in SEGMENTS:
            f = out / "stats" / f"{seg}.{a}-{b}.npz"
            if not f.exists():
                continue
            s = dict(np.load(f))
            alls.append(s)
            m = summarize(s)
            summary[f"{seg}.{a}-{b}"] = m
            lines.append(fmt_row(seg, m))
        if alls:
            cat = {k: np.concatenate([s[k] for s in alls]) for k in alls[0] if k != "pos"}
            m = summarize(cat)
            summary[f"all.{a}-{b}"] = m
            lines.append(fmt_row("**all**", m))
        lines.append("")
        if b == "mantissa" or a == "mantissa" or b in ARMS or b in ALSO:
            lines += ["Mantissa's two paths (the same positions for the other engine):", "", head]
            for seg, _t, _f, _n, _e, until in SEGMENTS:
                f = out / "stats" / f"{seg}.{a}-{b}.npz"
                if not f.exists():
                    continue
                s = dict(np.load(f))
                for part, mask in (("prompt read", s["pos"] < until), ("decode path", s["pos"] >= until)):
                    m = summarize(s, mask)
                    summary[f"{seg}.{a}-{b}.{part.split()[0]}"] = m
                    lines.append(fmt_row(f"{seg}, {part}", m))
            lines.append("")
        f = out / "stats" / f"long.{a}-{b}.npz"
        if f.exists():
            s = dict(np.load(f))
            lines += ["By depth in `long`:", "", head]
            for lo, hi in ((0, 2048), (2048, 8192), (8192, 16384), (16384, 24576), (24576, 32768)):
                m = summarize(s, (s["pos"] >= lo) & (s["pos"] < hi))
                summary[f"long.{a}-{b}.{lo}"] = m
                lines.append(fmt_row(f"{lo // 1024}K-{hi // 1024}K", m))
            lines.append("")
            worst = np.argsort(-s["kld"])[:8]
            lines += ["Its largest KLDs: " + ", ".join(f"position {int(s['pos'][w])} ({s['kld'][w]:.3f})" for w in worst), ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1), encoding="utf-8")
    say("report:", out / "report.md")
    print("\n".join(lines))


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    global SEGMENTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's first GGUF shard (the one Mantissa's config reads)")
    ap.add_argument("--dump", required=True, help="llm_logits_dump built with llama.cpp (tools/kld/CMakeLists.txt)")
    ap.add_argument("--config", help="Mantissa's mantissa-qwen4-35b.json")
    ap.add_argument("--out", default="kld-out", help="the results folder (texts, ids, logs, scores, report)")
    ap.add_argument("--segments", default=",".join(s[0] for s in SEGMENTS))
    ap.add_argument("--hq-gguf", help="also a higher-precision GGUF of the same model as a second reference")
    ap.add_argument("--llama-cpu", action="store_true", help="llama.cpp on the CPU only (slow)")
    ap.add_argument("--llama-desc", default="", help="the llama.cpp build, for the report (e.g. b13090 / its commit)")
    ap.add_argument("--before", default="", help="a text with special tokens before every segment, not scored (a chat model's format)")
    ap.add_argument("--cpu-threads", type=int, default=max(4, (os.cpu_count() or 8) // 2), help="F16 engines: llama.cpp's threads in the ref run")
    ap.add_argument("--keep-dumps", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even with another program on the GPU")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME:VAR=VALUE[,...]",
                    help="one more Mantissa run with these environment variables, scored against ref and mantissa")
    ap.add_argument("--no-llama-q4", action="store_true", help="leave out llama.cpp with a q4_0 cache")
    ap.add_argument("--kv", default="q4_0", help="Mantissa's KV cache: q4_0 (default), another --kv value, or config "
                                                  "(the config's own: what the app runs)")
    ap.add_argument("--hq-gpu", action="store_true", help="--hq-gguf with everything but its experts on the GPU, as ref")
    ap.add_argument("--also", action="append", default=[], metavar="NAME:CONFIG",
                    help="one more Mantissa run with another config of the same model (another quant), scored against hq")
    ap.add_argument("--moe-cache-mib", type=int, default=2048, help="F16 engines: llama.cpp's cache of experts in the llama run")
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.5, help="the share of its misses the CPU computes")
    a = ap.parse_args(argv)
    global MANTISSA_KV
    MANTISSA_KV = a.kv
    kv_label = "Mantissa " + ("its config's" if a.kv == "config" else a.kv) + " KV"
    LABEL["mantissa"] = kv_label
    ARMS.clear()
    for spec in a.arm:
        try:
            name, env = parse_arm(spec)
        except ValueError as e:
            ap.error(str(e))
        ARMS[name] = env
        LABEL[name] = kv_label + ", " + name + " (" + ",".join(f"{k}={v}" for k, v in env.items()) + ")"

    ALSO.clear()
    for spec in a.also:
        name, sep, path = spec.partition(":")
        if not sep or not name.replace("_", "").replace("-", "").isalnum() or name in RUNS or name in ARMS or name == "hq":
            ap.error(f"--also {spec!r}: NAME:CONFIG, a name of its own")
        if not a.hq_gguf:
            ap.error("--also needs --hq-gguf: two quants are compared by how far each is from a better one")
        ALSO[name] = mantissa_names.env_in(json.loads(Path(path).read_text(encoding="utf-8-sig")))
        LABEL[name] = kv_label + ", " + name

    want = a.segments.split(",")
    SEGMENTS = [s for s in SEGMENTS if s[0] in want]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    gguf, dump_exe = Path(a.gguf).resolve(), Path(a.dump).resolve()
    cfg_path = find_config(a.config)
    cfg = mantissa_names.env_in(json.loads(cfg_path.read_text(encoding="utf-8-sig")))
    f16 = f16_engine(cfg)
    if f16:
        for name in ("mantissa", *ARMS):
            LABEL[name] = LABEL[name].replace(kv_label, "Mantissa F16 KV")
        LABEL["ref"], LABEL["llama"] = "llama.cpp, experts on the CPU", "llama.cpp, its cache of experts on"
    ver = (Path(cfg.get("cwd") or cfg_path.parent) / "VERSION")
    meta = {"gguf": gguf.name, "config": str(cfg_path), "llama_cpp": a.llama_desc or "(not given: --llama-desc)",
            "mantissa": (ver.read_text().strip() if ver.is_file() else "?") + f", {Path(cfg['exe']).name}",
            "segments": SEGMENTS}
    base_runs = [r for r in RUNS if not (a.no_llama_q4 and r == "llama")]
    runs = base_runs + list(ARMS) + list(ALSO) + (["hq"] if a.hq_gguf else [])
    pairs = [p for p in PAIRS if all(x in base_runs for x in p)] + [(x, arm) for arm in ARMS for x in ("ref", "mantissa")]
    pairs += [("hq", r) for r in base_runs + list(ARMS) + list(ALSO)] if a.hq_gguf else []
    meta["arms"] = ARMS
    if a.report_only:
        report(out, meta, pairs)
        return 0
    if not gguf.is_file() or not dump_exe.is_file():
        sys.exit(f"not found: {gguf if not gguf.is_file() else dump_exe}")
    texts = make_texts(out)
    ids, n_start = make_ids(out, gguf, dump_exe, texts, a.before)
    meta["before"], meta["start_tokens"] = a.before, n_start
    meta["texts_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for k, p in texts.items()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    timings = json.loads((out / "timings.json").read_text()) if (out / "timings.json").exists() else {}
    for seg, _text, _first, n, every, until in SEGMENTS:
        positions = kept_positions(n, every)
        stats = {p: out / "stats" / f"{seg}.{p[0]}-{p[1]}.npz" for p in pairs}
        if all(f.exists() for f in stats.values()):
            say(seg, "already scored")
            continue
        ids_file = out / "ids" / f"{seg}.txt"
        dumps = {r: out / "dumps" / f"{seg}.{r}.bin" for r in runs}
        (out / "dumps").mkdir(exist_ok=True)
        for r in runs:
            if dumps[r].exists():
                try:
                    read_dump(dumps[r])
                    continue
                except ValueError:
                    dumps[r].unlink()        # (cut short by a stop: again)
            check_gpu_free(a.force)
            check_disk(out, len(positions) * 262_144 * 4 + (1 << 30))
            if r == "mantissa" or r in ARMS or r in ALSO:
                c = ALSO.get(r, cfg)
                cmd, env = mantissa_cmd(c, ids_file, dumps[r], n, every, until), mantissa_env(c)
                env.update(ARMS.get(r, {}))
            else:
                g = Path(a.hq_gguf).resolve() if r == "hq" else gguf
                cmd = llama_cmd(dump_exe, g, ids_file, dumps[r], n, every, "q4_0" if r == "llama" and not f16 else "f16",
                                gpu=not a.llama_cpu and (r != "hq" or a.hq_gpu),
                                cache=(a.moe_cache_mib, a.moe_cache_cpu_share) if f16 and r == "llama" else None,
                                cpu_experts=a.cpu_threads if f16 and r == "ref" else 0)
                env = None
            say(f"{seg}: {LABEL[r]}, {n} tokens, {len(positions)} rows ...")
            dt = run(cmd, out / "logs" / f"{seg}.{r}.log", env=env,
                     cwd=ALSO.get(r, cfg).get("cwd") if r == "mantissa" or r in ARMS or r in ALSO else None)
            timings[f"{seg}.{r}"] = round(dt, 1)
            (out / "timings.json").write_text(json.dumps(timings, indent=1))
            nv, rows = read_dump(dumps[r])
            n_rows = rows.shape[0]
            if n_rows != len(positions):
                sys.exit(f"{dumps[r]}: {n_rows} rows, {len(positions)} expected")
            say(f"{seg}: {LABEL[r]} done in {dt:.0f} s ({nv} logits a row)")
        import numpy as np
        loaded = {r: read_dump(dumps[r])[1] for r in runs}
        (out / "stats").mkdir(exist_ok=True)
        for (x, y), f in stats.items():
            s = score_pair(loaded[x], loaded[y], positions, ids[seg])
            pos = np.asarray(positions)
            text = pos >= n_start - 1    # (from the start's last token on, the next one is the text's)
            pos, s = pos[text], {k: v[text] for k, v in s.items()}
            if not np.isfinite(s["kld"]).all():
                sys.exit(f"{seg}: {x} or {y} gave {int((~np.isfinite(s['kld'])).sum())} rows that are not numbers")
            np.savez(f, pos=pos, **s)
            m = summarize(s)
            say(f"{seg}: KL({x} || {y}) = {m['kld_mean']:.5f}, same top-1 {100 * m['top1_same']:.2f}%, "
                f"perplexity {m['ppl_a']:.2f} and {m['ppl_b']:.2f}")
        del loaded
        gc.collect()
        if not a.keep_dumps:
            for p in dumps.values():
                p.unlink(missing_ok=True)
    report(out, meta, pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

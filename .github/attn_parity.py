"""The prompt attention on 4-bit KV (Q4_0, NVFP4) on tensor cores against the decode kernel it replaces
(MANTISSA_PROMPT_ATTN_Q4=0), and on int8 KV Strata's v3 kernel against v2 (MANTISSA_PROMPT_ATTN_IMMA=0): teacher-forced logits every 8th position (PARITY_STRIDE) of a 4,500-token prompt (chunk
4096: the second chunk's queries read a sparse selection), the KL of the new path's distribution to the old one's and
how often their top-1 agrees, for each KV format.

    python attn_parity.py <mantissa repo> <mantissa config json> <out dir>
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vs_strata as V  # noqa: E402


def main():
    repo, cfg_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tok = V.load_tokenizer(repo, Path(cfg["tokenizer"]))
    ids = tok.encode(V.corpus(repo, 30000))[:4501]
    f = out / "p.ids"
    f.write_text(",".join(map(str, ids)), encoding="utf-8")
    base = [cfg["exe"]] + V.base_args(cfg["args"])
    for flag in ("--kv", "--prefill"):
        if flag in base:
            i = base.index(flag)
            del base[i:i + 2]
    base += ["--spec", "2", "--prefill", "4096", "--tokens-file", str(f), "--max-new", "1", "--greedy",
             "--logits-stride", os.environ.get("PARITY_STRIDE", "8")]
    if "--mtp" in base:
        base += ["--mtp-max-t", "1"]

    import numpy as np

    def load(n):
        b = np.fromfile(out / f"{n}.bin", dtype=np.int32, count=2)
        v, rows = int(b[0]), int(b[1])
        x = np.fromfile(out / f"{n}.bin", dtype=np.float32, offset=8).reshape(rows, v).astype(np.float64)
        x -= x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    rows = []
    for kv in os.environ.get("PARITY_KV", "nvfp4,q4_0,int8").split(","):
        old = {"MANTISSA_PROMPT_ATTN_IMMA": "0"} if kv == "int8" else {"MANTISSA_PROMPT_ATTN_Q4": "0"}
        for arm, env in (("old", old), ("new", {})):
            name = f"{kv}-{arm}"
            e = dict(os.environ, MANTISSA_PREFILL_EQUAL="0", MANTISSA_PREFILL_TIMING="1", **env)
            r = subprocess.run(base + ["--kv", kv, "--dump-logits", str(out / f"{name}.bin")], env=e, capture_output=True,
                               text=True)
            text = r.stdout + r.stderr
            (out / f"{name}.log").write_text(text, encoding="utf-8")
            speed = [ln.strip() for ln in text.splitlines() if "prefill" in ln and "tok/s" in ln][:1]
            attn = [ln.strip() for ln in text.splitlines() if "qsa attn" in ln][:1]
            print(f"- {name}: exit {r.returncode} {speed} {attn}")
            if r.returncode != 0:
                print("\n".join("    " + ln for ln in text.splitlines()[-15:]))
                return 1
        lo, ln = load(f"{kv}-old"), load(f"{kv}-new")
        p = np.exp(lo)
        kl = (p * (lo - ln)).sum(1)
        rows.append(f"| {kv} | {kl.mean():.2e} | {np.percentile(kl, 99):.2e} | {kl.max():.2e} | "
                    f"{(lo.argmax(1) == ln.argmax(1)).mean():.4f} | {len(kl)} |")
    print("\n| KV | KL new to old, mean | p99 | max | top-1 same | rows |\n|---|---:|---:|---:|---:|---:|")
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

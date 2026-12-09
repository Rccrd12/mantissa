"""The fused prompt experts against MMQ and the FP16 path: teacher-forced logits every 8th position (PARITY_STRIDE) of a 4,500-token
prompt (chunk 4096 and the old cut, so the first chunk streams and its covered layers take the fused kernels), the KL
of each to the FP16 path's distribution and how often their top-1 agrees.

    python fused_parity.py <mantissa repo> <mantissa config json> <out dir>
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
    cmd = [cfg["exe"]] + V.base_args(cfg["args"])
    for flag in ("--kv", "--prefill"):
        if flag in cmd:
            i = cmd.index(flag)
            del cmd[i:i + 2]
    cmd += ["--spec", "2", "--kv", "int8", "--prefill", "4096", "--tokens-file", str(f), "--max-new", "1", "--greedy",
            "--logits-stride", os.environ.get("PARITY_STRIDE", "8")]
    if "--mtp" in cmd:
        cmd += ["--mtp-max-t", "1"]
    arms = {"fp16": {"MANTISSA_PREFILL_MMQ": "0"}, "mmq": {"MANTISSA_PF_FUSED": "0"}, "fused": {}}
    for name, env in arms.items():
        e = dict(os.environ, MANTISSA_PREFILL_EQUAL="0", MANTISSA_PREFILL_TIMING="1", **env)
        r = subprocess.run(cmd + ["--dump-logits", str(out / f"{name}.bin")], env=e, capture_output=True, text=True)
        text = r.stdout + r.stderr
        (out / f"{name}.log").write_text(text, encoding="utf-8")
        speed = [ln.strip() for ln in text.splitlines() if "prefill" in ln and "tok/s" in ln][:1]
        print(f"- {name}: exit {r.returncode} {speed}")
        if r.returncode != 0:
            print("\n".join("    " + ln for ln in text.splitlines()[-15:]))
            return 1

    import numpy as np

    def load(n):
        b = np.fromfile(out / f"{n}.bin", dtype=np.int32, count=2)
        v, rows = int(b[0]), int(b[1])
        x = np.fromfile(out / f"{n}.bin", dtype=np.float32, offset=8).reshape(rows, v).astype(np.float64)
        x -= x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    lp = load("fp16")
    p = np.exp(lp)
    print("\n| arm | KL to FP16, mean | KL p99 | top-1 as FP16 | rows |\n|---|---:|---:|---:|---:|")
    q = {}
    for n in ("mmq", "fused"):
        q[n] = load(n)
        kl = (p * (lp - q[n])).sum(1)
        print(f"| {n} | {kl.mean():.5f} | {np.percentile(kl, 99):.5f} | {(lp.argmax(1) == q[n].argmax(1)).mean():.3f} | {len(kl)} |")
    print(f"\nfused vs mmq: top-1 same {(q['mmq'].argmax(1) == q['fused'].argmax(1)).mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

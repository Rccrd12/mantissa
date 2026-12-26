#!/usr/bin/env python3
"""The Models page's list for the README's pictures: made-up configs and empty files of the real sizes, read by the app's
own code (serve/models.py).  python3 models.py FOLDER writes FOLDER/models.json, which shots.js gives the page."""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from serve import models  # noqa: E402

root = Path(sys.argv[1]).resolve()
(root / "build").mkdir(parents=True, exist_ok=True)


def file(name: str, gb: float) -> str:
    p = root / "models" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.truncate(int(gb * 1e9))
    return str(p)


def exe(name: str) -> str:
    p = root / "build" / name
    p.touch()
    return str(p)


def config(engine: str, name: str, gguf: str, gb: float, context: int, mtp: float = 0, images: float = 0, **more) -> dict:
    args = ["--model", file(gguf, gb), "--max-context", str(context)]
    if mtp:
        args += ["--mtp", file(f"{name}-mtp.gguf", mtp)]
    out = {"exe": exe(engine), "args": args, "model_name": name, **more}
    if images:
        out["vision"] = {"exe": "x", "mmproj": file(f"{name}-mmproj.gguf", images), "model": "x"}
    return out


(root / "models/qwen4/pack").mkdir(parents=True, exist_ok=True)
qwen4 = {"exe": exe("mantissa"), "model_name": "qwen4-35b-a3b", "installer": {"qwen_quant": "gsq-rco-iq3_xxs"},
         "args": ["--pack", str(root / "models/qwen4/pack"), "--native", file("qwen4/model.gguf", 27.1),
                  "--mtp", file("qwen4/mtp", 0.001), "--max-context", "65536"],
         "vision": {"exe": "x", "mmproj": file("qwen4-mmproj.gguf", 0.9), "model": "x"}}
CONFIGS = {
    "mantissa-qwen4": qwen4,
    "mantissa-mistral5": config("mantissa-nemochonk", "mistral-5-nano", "NemoChonk-UD-IQ2_XXS.gguf", 26.76, 65536, 3.5, 3.3),
    "mantissa-gemma4": config("mantissa-gemma4", "gemma-4-26b-a4b", "gemma-4-UD-Q4_K_XL.gguf", 16.85, 32768, 0.35, 1.15),
    "mantissa-ik2": config("mantissa-ik2", "inkling-2-mini", "Inkling-2-Mini-UD-Q4_K_XL.gguf", 17.6, 32768),
    "mantissa-qwen35": config("llama-server", "qwen3.5-9b", "Qwen3.5-9B-Q4_K_M.gguf", 5.7, 16384, 0, 0.9,
                              installer={"family": "llama", "shown": "Qwen3.5-9B"}),
}
for i, (name, cfg) in enumerate(CONFIGS.items()):
    p = root / f"{name}.json"
    p.write_text(json.dumps(cfg))
    os.utime(p, (time.time() - i * 86400,) * 2)
out = models.listing(root, str(root / "mantissa-qwen4.json"))
first = out["models"][0]
first["quant"], first["choices"]["draft"] = "GSQ-RCO-IQ3_XXS", ["mtp", "none"]    # (a real pack says both itself)
(root / "models.json").write_text(json.dumps(out))

#!/usr/bin/env python3
"""ab_gemma.py - il motore generico (mantissa-gemma4) e llama.cpp sullo stesso GGUF e sugli stessi prompt.

    python ab_gemma.py --kit DIR --exe mantissa-gemma4.exe --gguf MODELLO.gguf --out DIR [--mtp MTP.gguf]
                       [--llama DIR] [--long-text FILE] [--lib DIR ...] [--rounds 2] [--gen 200] [--only a,b] [--skip p]
                       [--arg=--chunk --arg=1024 ...]

--kit: la cartella con confronto.py.  --llama: la cartella con llama-server.exe; serve anche la prima volta, per scrivere
OUT/prompts.json (modello di chat e token sono i suoi).  --lib: cartelle da mettere nel PATH del motore.
--arg: opzioni in piu' per tutti i bracci di Mantissa.
Ogni braccio parte da capo a ogni giro, il GGUF letto una volta prima; l'ordine ruota.  Risultati: OUT/risultati.jsonl.
Non ferma programmi che non ha avviato: se un motore e' gia' in esecuzione esce.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_mistral as M  # noqa: E402

SHARE = "MANTISSA_G4_PCIE_SHARE"
MANTISSA = {   # nome: (variabili, con MTP)
    "mantissa": ({}, True),
    "senza-mtp": ({}, False),
    # (una parte degli esperti mancanti alla GPU attraverso il PCIe)
    "divisi-25": ({SHARE: "0.25"}, False),
    "divisi-40": ({SHARE: "0.4"}, False),
    "divisi-40-sul-posto": ({SHARE: "0.4", "MANTISSA_G4_PCIE_COPY": "0"}, False),
    "divisi-40-in-fila": ({SHARE: "0.4", "MANTISSA_G4_PCIE_SIDE": "0"}, False),
    "divisi-25-mtp": ({SHARE: "0.25"}, True),
    "scelte-vecchie": ({"MANTISSA_G4_PICK_LANE": "0"}, False),
    # (gli esperti che il prompt ha usato di piu' in cache prima della risposta)
    "senza-imparare": ({"MANTISSA_G4_PROMPT_LEARN": "0"}, False),
    "senza-imparare-mtp": ({"MANTISSA_G4_PROMPT_LEARN": "0"}, True),
    # (gli esperti di un prompt insieme in un lancio)
    "gruppi-0": ({"MANTISSA_G4_GROUP": "0"}, False),
    "piastrelle-vecchie": ({"MANTISSA_G4_TILE_PLAN": "0"}, False),
    "attenzione-vecchia": ({"MANTISSA_G4_ATTN_TC": "1"}, False),
    "gruppi-4": ({"MANTISSA_G4_GROUP": "4"}, False),
    "gruppi-8": ({"MANTISSA_G4_GROUP": "8"}, False),
    "gruppi-32": ({"MANTISSA_G4_GROUP": "32"}, False),
}
BASE = ["-ngl", "99", "-fa", "on", "-np", "1", "-c", "32768", "--jinja", "-t", "12"]
LLAMA = {
    "llama": [*BASE, "-cmoe"],
    "llama-2048": [*BASE, "-cmoe", "-b", "2048", "-ub", "2048"],
    "llama-cache": [*BASE, "-cmoe", "--moe-cache-fit", "-fitt", "256"],
    "llama-cache-mtp": [*BASE, "-cmoe", "--moe-cache-fit", "-fitt", "256", "--spec-type", "draft-mtp", "-md", "MTP",
                        "-ngld", "99"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--exe", required=True, type=Path)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--mtp", type=Path)
    ap.add_argument("--llama", type=Path)
    ap.add_argument("--long-text", type=Path)
    ap.add_argument("--lib", action="append", default=[])
    ap.add_argument("--arg", action="append", default=[])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--only")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    kit = M.load_kit(a.kit)
    if busy := kit.engines_running():
        sys.exit("gia' in esecuzione: " + ", ".join(busy) + ". Chiudilo prima.")
    names = a.only.split(",") if a.only else [*MANTISSA, *(LLAMA if a.llama else [])]
    if bad := [n for n in names if n not in MANTISSA and n not in LLAMA]:
        sys.exit("bracci sconosciuti: " + ", ".join(bad))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out.resolve()
    server = a.llama / "llama-server.exe" if a.llama else None
    pfile = out / "prompts.json"
    if not pfile.exists():
        if server is None:
            sys.exit("manca prompts.json: la prima volta serve --llama")
        eng = kit.Llama(server, a.gguf, LLAMA["llama"], out / "prompts.log")
        try:
            kit.make_prompts(pfile, a.long_text.read_text(encoding="utf-8") if a.long_text else None, None)
        finally:
            eng.close()
    prompts = json.loads(pfile.read_text(encoding="utf-8"))
    warm = prompts.pop("warmup")
    prompts = {p: ids for p, ids in prompts.items() if p not in a.skip.split(",")}
    rows = []
    with open(out / "risultati.jsonl", "a", encoding="utf-8") as res:
        for rnd in range(a.rounds):
            k = rnd % len(names)
            for name in names[k:] + names[:k]:
                M.read_once(a.gguf)
                eng = None
                try:
                    if name in LLAMA:
                        args = [str(a.mtp) if x == "MTP" else x for x in LLAMA[name]]
                        if not a.mtp and "-md" in args:   # (l'MTP dentro il GGUF, come GLM-4.7-Flash)
                            args = args[:args.index("-md")]
                        eng = kit.Llama(server, a.gguf, args, out / f"{rnd + 1}-{name}.log")
                    else:
                        env, mtp = MANTISSA[name]
                        args = ["--model", str(a.gguf), "--max-context", "32768", *a.arg]
                        if mtp and a.mtp:
                            args += ["--mtp", str(a.mtp)]
                        args += ["--mtp-nextn", "1" if mtp else "0"]   # (l'MTP dentro il GGUF, se c'e')
                        cfg = {"exe": str(a.exe.resolve()), "args": args, "cwd": str(a.exe.resolve().parent), "env": env,
                               "lib_dirs": a.lib}
                        eng = kit.Mantissa(cfg, True, out / f"{rnd + 1}-{name}.log")
                    eng.run(warm, 64)
                    for p, ids in prompts.items():
                        r = {"round": rnd + 1, "arm": name, "prompt": p, "ram_free_gb": kit.ram_free_gb(),
                             "vram_mb": kit.vram_used_mb(), **eng.run(ids, a.gen)}
                        rows.append(r)
                        res.write(json.dumps(r) + "\n")
                        res.flush()
                        print(f"giro {rnd + 1} {name:20s} {p:9s} prompt {r['prompt_tps'] or 0:7.1f} tok/s; scrittura "
                              f"{r['gen_tps'] or 0:.1f} tok/s", flush=True)
                except (RuntimeError, OSError) as e:
                    print(f"  {name} FALLITO: {e}", flush=True)
                    res.write(json.dumps({"round": rnd + 1, "arm": name, "error": str(e)}) + "\n")
                finally:
                    if eng is not None:
                        eng.close()
                time.sleep(5)
    print("\nprimo token diverso da " + names[0] + " nel primo giro (- uguali):")
    ids_of = {(r["arm"], r["prompt"]): r["ids"] for r in rows if r["round"] == 1}
    for name in names[1:]:
        cells = []
        for p in prompts:
            x, y = ids_of.get((names[0], p)), ids_of.get((name, p))
            d = "?" if x is None or y is None else next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), "-")
            cells.append(f"{p} {d}")
        print(f"  {name:20s} " + "  ".join(cells))
    for what in ("prompt_tps", "gen_tps", "vram_mb"):
        print(f"\n{what}: mediana (min-max)")
        for name in names:
            cells = []
            for p in prompts:
                v = [r[what] for r in rows if r["arm"] == name and r["prompt"] == p and r.get(what)]
                cells.append(f"{p} {statistics.median(v):.1f} ({min(v):.1f}-{max(v):.1f})" if v else f"{p} -")
            print(f"  {name:20s} " + "  ".join(cells))


if __name__ == "__main__":
    main()

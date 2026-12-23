#!/usr/bin/env python3
"""ab_mistral.py - Mistral 5 Nano: quanto pesano le due correzioni del 23 dicembre (letture dall'SSD, cache dopo un prompt).

    python ab_mistral.py --kit DIR --config mantissa-mistral-5-nano.json --prompts prompts.json --out DIR
                         [--exe NUOVO.exe] [--rounds 3] [--gen 400] [--only a,b] [--no-mtp]

--kit: la cartella con confronto.py (ne usa le misure del disco, della RAM e il protocollo del motore).
--prompts: il prompts.json scritto da confronto.py, cosi' i token sono gli stessi.
Ogni braccio e' lo stesso .exe con impostazioni diverse.  Prima di ogni avvio il GGUF viene letto una volta, cosi' la RAM
parte nelle stesse condizioni per tutti; l'ordine dei bracci ruota a ogni giro.  Per ogni risposta scrive i byte letti
dai dischi durante la lettura del prompt e, a parte, durante la scrittura: OUT/risultati.jsonl.
Non ferma programmi che non ha avviato: se un motore e' gia' in esecuzione esce.
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

ARMS = {
    "installato": None,                                                # il motore della config, senza toccare niente
    "oggi": {"NEMO_PREFETCH_MIN": "0", "NEMO_FREQ_SHIFT": "0"},        # come l'app di oggi
    "solo-letture": {"NEMO_FREQ_SHIFT": "0"},                          # solo la correzione delle letture
    "solo-cache": {"NEMO_PREFETCH_MIN": "0"},                          # solo la cache che dimentica il prompt
    "nuovo": {},                                                       # tutte e due
    "nuovo-senza-ipotesi": {"NEMO_GUESS": "0"},                        # e niente letture per gli esperti ipotizzati
    # (secondo turno: la scelta degli esperti prima del mixer, le copie del prompt su uno stream loro)
    "ordine-vecchio": {"NEMO_ROUTE_FIRST": "0", "NEMO_COPY_STREAM": "0"},
    "bloccati-10": {"NEMO_PIN_GB": "10"},                              # 10 GB di esperti bloccati in RAM dove sono
    "bloccati-10-4096": {"NEMO_PIN_GB": "10", "NEMO_BATCH": "4096"},
    "blocco-4096": {"NEMO_BATCH": "4096"},
    # (terzo turno: la CPU parte prima dei lanci della GPU; con gli esperti bloccati, una parte dei mancanti alla GPU)
    "partenza-vecchia": {"NEMO_LANE_EARLY": "0"},
    "divisi-25": {"NEMO_PIN_GB": "10", "NEMO_PIN_SPLIT": "25"},
    "divisi-40": {"NEMO_PIN_GB": "10", "NEMO_PIN_SPLIT": "40"},
    "divisi-60": {"NEMO_PIN_GB": "10", "NEMO_PIN_SPLIT": "60"},
    # (quarto turno: gli esperti del prompt a gruppi)
    "gruppi-1": {"NEMO_GROUP": "1"},
    "gruppi-16": {"NEMO_GROUP": "16"},
    "gruppi-4096": {"NEMO_BATCH": "4096"},
    "fisso-gruppi-1": {"NEMO_ADMIT_ASYNC": "0", "NEMO_MMQ_MIN": "1", "NEMO_GROUP": "1"},
    "fisso-gruppi-8": {"NEMO_ADMIT_ASYNC": "0", "NEMO_MMQ_MIN": "1"},
    # (quinto turno: passi del prompt piu' lunghi, i calcoli del prompt riscritti)
    "calcoli-vecchi": {"NEMO_PROMPT_KERNELS": "0"},
    "passi-2048": {"NEMO_BATCH": "2048"},
    "passi-4096": {"NEMO_BATCH": "4096"},
    "passi-8192": {"NEMO_BATCH": "8192"},
    "passi-8192-anello-64": {"NEMO_BATCH": "8192", "NEMO_RING": "64"},
    "passi-8192-righe-1024": {"NEMO_BATCH": "8192", "NEMO_ROWS": "1024"},
    "passi-16384": {"NEMO_BATCH": "16384"},
    # (chi legge gli esperti in anticipo, e quando i comandi partono per la GPU)
    "lettori-1": {"NEMO_PREFETCH_THREADS": "1"},
    "lettori-8": {"NEMO_PREFETCH_THREADS": "8"},
    "senza-invio": {"NEMO_FLUSH": "0"},
    "prima-di-tutto": {"NEMO_PREFETCH_THREADS": "1", "NEMO_FLUSH": "0"},
    "strati-4": {"NEMO_PREFETCH": "4"},
    "anello-32": {"NEMO_RING": "32"},
    "anello-64": {"NEMO_RING": "64"},
    "anello-128": {"NEMO_RING": "128"},
    "anello-256": {"NEMO_RING": "256"},
    "copiatori-12": {"NEMO_FILL": "12"},
    "copia-mappa": {"NEMO_FILL_READ": "0"},
    "come-13c": {"NEMO_FILL_READ": "0", "NEMO_RING": "32"},
    "anello-32-lettura": {"NEMO_RING": "32"},
    # (i calcoli del prompt nei posti della cache, resi agli esperti quando comincia la risposta)
    "senza-prestito": {"NEMO_LEND": "0"},
    "passi-8192-senza-prestito": {"NEMO_BATCH": "8192", "NEMO_LEND": "0"},
    "fisso-calcoli-0": {"NEMO_ADMIT_ASYNC": "0", "NEMO_MMQ_MIN": "1", "NEMO_PROMPT_KERNELS": "0"},
    "fisso-calcoli-2": {"NEMO_ADMIT_ASYNC": "0", "NEMO_MMQ_MIN": "1", "NEMO_PROMPT_KERNELS": "2"},
    "fisso-righe-256": {"NEMO_ADMIT_ASYNC": "0", "NEMO_MMQ_MIN": "1", "NEMO_ROWS": "256"},
    # (il testo si ripete? la cache prende gli esperti in un momento fisso: gli stessi token in ogni giro e braccio)
    "fisso-nuovo": {"NEMO_ADMIT_ASYNC": "0"},
    "fisso-senza-anticipo": {"NEMO_ADMIT_ASYNC": "0", "NEMO_LANE_EARLY": "0"},
    "fisso-vecchio": {"NEMO_ADMIT_ASYNC": "0", "NEMO_LANE_EARLY": "0", "NEMO_ROUTE_FIRST": "0", "NEMO_COPY_STREAM": "0"},
}


def load_kit(folder):
    spec = importlib.util.spec_from_file_location("confronto", Path(folder) / "confronto.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_once(path):
    t0 = time.time()
    with open(path, "rb", buffering=0) as f:
        buf = bytearray(16 << 20)
        while f.readinto(buf):
            pass
    return round(time.time() - t0, 1)


def mb(a, b):
    return None if a is None or b is None else round((b - a) / 1e6)


def ask(kit, eng, ids, n):
    """Una risposta; il disco letto fino all'ultimo "PP" (prompt finito) e poi fino a DONE."""
    d0 = kit.disk_read_bytes()
    eng.p.stdin.write(f"GEN {n} temperature=0 {','.join(map(str, ids))}\n")
    eng.p.stdin.flush()
    d1, out = None, []
    for line in eng.p.stdout:
        eng.log.write(line)
        if line.startswith("PP "):
            w = line.split()
            if int(w[1]) >= int(w[2]):
                d1 = kit.disk_read_bytes()
        elif line.startswith("T "):
            out.append(int(line.split()[1]))
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
        elif line.startswith("DONE"):
            d2, w = kit.disk_read_bytes(), line.split()
            n_out, n_prompt, pms, gms = int(w[1]), int(w[2]), float(w[3]), float(w[4])
            return {"prompt_n": n_prompt, "prompt_ms": pms, "gen_n": n_out,
                    "gen_tps": n_out / gms * 1e3 if gms else None, "accepted": int(w[6]), "drafted": int(w[7]),
                    "disk_prompt_mb": mb(d0, d1), "disk_gen_mb": mb(d1, d2), "ids": out}
    raise RuntimeError("il motore si e' fermato, vedi il log")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--exe", type=Path, help="il motore da provare, se non e' quello della config")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--only", help="bracci da provare, separati da virgola")
    ap.add_argument("--skip", default="", help="prompt da saltare, separati da virgola")
    ap.add_argument("--until", help="HH:MM: dopo quest'ora non avvia altri motori")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--profile", action="store_true", help="NEMO_PROFILE=1: conta anche le ipotesi giuste (piu' lento)")
    ap.add_argument("--extra", default="", help="altri argomenti per il motore, in ogni braccio: --extra=\"--cache-gb 1.8\"")
    ap.add_argument("--env", action="append", default=[], help="NOME=valore in ogni braccio, che puo' cambiarlo")
    a = ap.parse_args()
    kit = load_kit(a.kit)
    busy = kit.engines_running()
    if busy:
        sys.exit("gia' in esecuzione: " + ", ".join(busy) + ". Chiudilo prima.")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    cfg["cwd"] = cfg.get("cwd") or str(a.config.resolve().parent)
    if not Path(cfg["exe"]).is_absolute():
        cfg["exe"] = str(Path(cfg["cwd"]) / cfg["exe"])
    new_exe = str(a.exe.resolve()) if a.exe else cfg["exe"]
    gguf = Path(cfg["args"][cfg["args"].index("--model") + 1])
    gguf = gguf if gguf.is_absolute() else Path(cfg["cwd"]) / gguf
    names = a.only.split(",") if a.only else list(ARMS)
    if bad := [n for n in names if n not in ARMS]:
        sys.exit("bracci sconosciuti: " + ", ".join(bad))
    cfg["args"] = [*cfg["args"], *a.extra.split()]
    cfg["env"] = {**(cfg.get("env") or {}), **dict(x.split("=", 1) for x in a.env)}
    prompts = json.loads(a.prompts.read_text(encoding="utf-8"))
    warm = prompts.pop("warmup", None)
    # (il controllo: sotto i 17 token il motore non legge in anticipo, quindi i bracci devono essere uguali)
    if "code" in prompts:
        prompts = {"corto-15": prompts["code"][:15], **prompts}
    prompts = {p: ids for p, ids in prompts.items() if p not in a.skip.split(",")}
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out.resolve()
    rows = []
    with open(out / "risultati.jsonl", "a", encoding="utf-8") as res:
        for rnd in range(a.rounds):
            k = rnd % len(names)
            for name in names[k:] + names[:k]:
                if a.until and time.strftime("%H:%M") >= a.until:
                    print(f"  sono le {time.strftime('%H:%M')}: salto {name}", flush=True)
                    continue
                exe = cfg["exe"] if ARMS[name] is None else new_exe
                env = {**(cfg.get("env") or {}), **(ARMS[name] or {})}
                if a.profile:
                    env["NEMO_PROFILE"] = "1"
                read_s = read_once(gguf)
                eng = None
                try:
                    eng = kit.Mantissa({**cfg, "exe": exe, "env": env}, not a.no_mtp, out / f"{rnd + 1}-{name}.log")
                    if warm:
                        ask(kit, eng, warm, 64)
                    for p, ids in prompts.items():
                        ram = kit.ram_free_gb()
                        r = {"round": rnd + 1, "arm": name, "prompt": p, "file_read_s": read_s, "ram_free_gb": ram,
                             **ask(kit, eng, ids, a.gen)}
                        rows.append(r)
                        res.write(json.dumps(r) + "\n")
                        res.flush()
                        print(f"giro {rnd + 1} {name:20s} {p:9s} prompt {r['prompt_ms']:7.0f} ms, disco {r['disk_prompt_mb']} MB; "
                              f"scrittura {r['gen_tps']:.1f} tok/s, disco {r['disk_gen_mb']} MB", flush=True)
                except (RuntimeError, OSError) as e:
                    print(f"  {name} FALLITO: {e}", flush=True)
                    res.write(json.dumps({"round": rnd + 1, "arm": name, "error": str(e)}) + "\n")
                finally:
                    if eng is not None:
                        eng.close()
                time.sleep(5)
    # (gli stessi token? il primo diverso dal primo braccio, giro per giro)
    print("\nprimo token diverso da " + names[0] + " (- uguali):")
    for name in names[1:]:
        cells = []
        for p in prompts:
            by = {(r["round"], r["arm"]): r["ids"] for r in rows if r["prompt"] == p}
            d = [next((str(i) for i, (x, y) in enumerate(zip(by[g, names[0]], by[g, name])) if x != y), "-")
                 for g in range(1, a.rounds + 1) if (g, names[0]) in by and (g, name) in by]
            cells.append(f"{p} {'/'.join(d)}")
        print(f"  {name:20s} " + "  ".join(cells))
    print("\nprimo token diverso dal primo giro dello stesso braccio (- uguali):")
    for name in names:
        cells = []
        for p in prompts:
            by = {r["round"]: r["ids"] for r in rows if r["prompt"] == p and r["arm"] == name}
            d = [next((str(i) for i, (x, y) in enumerate(zip(by[1], by[g])) if x != y), "-")
                 for g in sorted(by) if g > 1 and 1 in by]
            cells.append(f"{p} {'/'.join(d)}")
        print(f"  {name:20s} " + "  ".join(cells))
    for what in ("prompt_ms", "disk_prompt_mb", "gen_tps", "disk_gen_mb"):
        print(f"\n{what}: mediana (min-max)")
        for name in names:
            cells = []
            for p in prompts:
                v = [r[what] for r in rows if r["arm"] == name and r["prompt"] == p and r.get(what) is not None]
                cells.append(f"{p} {statistics.median(v):.1f} ({min(v):.1f}-{max(v):.1f})" if v else f"{p} -")
            print(f"  {name:20s} " + "  ".join(cells))


if __name__ == "__main__":
    main()

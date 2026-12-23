"""Tracce di mantissa-gemma4 (--trace) rigiocate sulla cache degli esperti in scrittura, con molte regole diverse.
    python sim_cache.py TRACCIA [...] [--slots 1000] [--strati 30] [--esperti 128] [--usati 8]
Come il motore: il prompt conta quanto i suoi token usano ogni esperto e riempie la cache con i piu' usati; poi ogni
passata di P token calcola sul processore gli esperti che mancano e dopo ne copia alcuni.  Stampa la percentuale di
scelte trovate in cache, gli esperti distinti calcolati dal processore e le copie, per passata."""
import argparse, struct, sys, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def leggi(path, NL, NE, K):
    b = pathlib.Path(path).read_bytes(); off = 0; prompt = []; tok = []
    while off + 8 <= len(b):
        pos, T = struct.unpack_from("<ii", b, off); off += 8
        a = np.frombuffer(b, np.uint8, NL * T * K, off).reshape(NL, T, K); off += NL * T * K
        if T == 1 and prompt: tok.append(a[:, 0, :].astype(np.int64) + (np.arange(NL) * NE)[:, None])
        else: prompt.append(a)
    return prompt, tok

def gira(job):
    path, NL, NE, K, slots, P, nome, r = job
    prompt, tok = leggi(path, NL, NE, K)
    N = NL * NE
    dec, gain, cap, per = r.get("dec", .98), r.get("gain", 1.5), r.get("cap", 16), r.get("per", 2)
    dec2, mix = r.get("dec2", 0), r.get("mix", 0)      # un secondo punteggio, piu' lento o piu' veloce
    recent = r.get("recent", 0)                          # bonus agli esperti usati nelle ultime passate
    S = np.zeros(N); S2 = np.zeros(N); last = np.full(N, -10**9)
    for a in prompt:
        T = a.shape[1]
        n = np.stack([np.bincount(a[l].ravel(), minlength=NE) for l in range(NL)]).ravel() / T
        for s, d in ((S, dec), (S2, dec2)):
            if d <= 0: continue
            s *= d ** T; s += n * ((1 - d ** T) / (1 - d) if d < 1 else T)
    def punteggio(t):
        v = S if not mix else S * (1 - mix) / (1 / (1 - dec)) + S2 * mix / (1 / (1 - dec2))
        return v + recent * v.max() * 0 + (recent * (t - last < 4) if recent else 0)
    inc = np.zeros(N, bool); inc[np.argsort(-punteggio(0), kind="stable")[:slots]] = True
    presi = trov = cpu = copie = 0; npass = 0
    if r.get("opt"):                                     # il massimo possibile: tiene chi serve prima
        flat = [np.unique(np.concatenate([x[l] for x in tok[i:i + P]])) for i in range(0, len(tok), P) for l in range(NL)]
        nxt = {}; prossimo = [None] * len(flat)
        for i in range(len(flat) - 1, -1, -1):
            prossimo[i] = [nxt.get(k, 10**9) for k in flat[i]]
            for k in flat[i]: nxt[k] = i
        nu = np.full(N, 10**9); 
        for k, i in nxt.items(): nu[k] = i
        for i, ks in enumerate(flat):
            m = ~inc[ks]; presi += len(ks); trov += len(ks) - m.sum(); cpu += m.sum()
            for k, p in zip(ks, prossimo[i]): nu[k] = p
            for k in ks[m]:
                if inc.sum() >= slots:
                    c = np.flatnonzero(inc); v = c[np.argmax(nu[c])]
                    if nu[v] <= nu[k]: continue
                    inc[v] = False
                inc[k] = True; copie += 1
        npass = len(flat) / NL
        return path, slots, P, nome, 100 * trov / presi, cpu / npass, copie / npass
    for i in range(0, len(tok), P):
        blocco = tok[i:i + P]; npass += 1
        S *= dec
        if mix: S2 *= dec2
        tutti = np.concatenate([x.ravel() for x in blocco]); u, n = np.unique(tutti, return_counts=True)
        peso = n if r.get("conta") else 1
        S[u] += peso
        if mix: S2[u] += peso
        presi += len(tutti); trov += inc[tutti].sum()
        last[u] = npass
        m = u[~inc[u]]; cpu += len(m)
        sc = punteggio(npass); m = m[np.argsort(-sc[m], kind="stable")]
        strato = np.zeros(NL, int); fatte = 0
        libere = np.flatnonzero(inc & ~np.isin(np.arange(N), u)); ordine = libere[np.argsort(sc[libere], kind="stable")]; j = 0
        for k in m:
            if fatte >= cap: break
            if strato[k // NE] >= per or j >= len(ordine): continue
            v = ordine[j]
            if sc[k] < gain * sc[v]: continue
            inc[v] = False; inc[k] = True; j += 1; fatte += 1; strato[k // NE] += 1
        copie += fatte
    return path, slots, P, nome, 100 * trov / presi, cpu / npass, copie / npass

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tracce", nargs="+")
    ap.add_argument("--slots", type=int, default=1000); ap.add_argument("--strati", type=int, default=30)
    ap.add_argument("--esperti", type=int, default=128); ap.add_argument("--usati", type=int, default=8)
    a = ap.parse_args()
    R = [("adesso", {}), ("gain 1.1", dict(gain=1.1)), ("gain 1", dict(gain=1.)), ("48/6 gain 1", dict(gain=1., cap=48, per=6)),
         ("tutti gain 1", dict(gain=1., cap=999, per=99)), ("tutti gain .7", dict(gain=.7, cap=999, per=99)), ("tutti, sempre", dict(gain=0, cap=999, per=99))]
    for d in (.9, .95, .97, .99, .995, .998): R.append((f"dec {d} 48/6 gain 1", dict(dec=d, gain=1., cap=48, per=6)))
    for d in (.95, .98, .99): R.append((f"dec {d} conta 48/6 gain 1", dict(dec=d, gain=1., cap=48, per=6, conta=1)))
    for d, d2, x in ((.9, .99, .5), (.9, .998, .5), (.8, .99, .7), (.95, .998, .5), (.9, .998, .7), (.7, .995, .7), (.7, .98, .5)):
        R.append((f"due {d}+{d2} x{x} gain 1", dict(dec=d, dec2=d2, mix=x, gain=1., cap=48, per=6)))
    R.append(("massimo possibile", dict(opt=1)))
    jobs = [(t, a.strati, a.esperti, a.usati, a.slots, P, n, r) for t in a.tracce for P in (1, 3) for n, r in R]
    ris = {}
    with ProcessPoolExecutor() as ex:
        for p, s, P, n, h, c, k in ex.map(gira, jobs): ris[(n, pathlib.Path(p).stem, P)] = (h, c, k)
    nomi = [pathlib.Path(t).stem for t in a.tracce]
    for P in (1, 3):
        print(f"\n{a.slots} posti, passate da {P} token: trovati % / esperti al processore / copie, per passata")
        print(f"{'':28s}" + "".join(f"{x:>20s}" for x in nomi) + f"{'media %':>10s}")
        for n, _ in R:
            v = [ris[(n, x, P)] for x in nomi]
            print(f"{n:28s}" + "".join(f"{h:7.1f} {c:6.1f} {k:5.1f}" for h, c, k in v) + f"{sum(x[0] for x in v) / len(v):10.1f}")

if __name__ == "__main__": main()

"""Replays the rounds of two drafters (MANTISSA_WINDOW_TRACE lines of the MTP's answers and DFlash 2's on the same prompts)
through rules that pick one a round, and prints what each rule would write a second.  Temporary: for the branch's own tests.

    python sim_drafter.py FOLDER [--dump]

FOLDER: one file an answer, its name holding the arm (mtp, dflash2, auto), the prompt and the round (ARM_PROMPT_ROUND.*, any
of - _ . between them); every line "WT p=.. n=.. T=.. a=.. ms=.. sfx=..[ cold] |..." of it is a round.
"""
import bisect
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

WT = re.compile(r"WT p=(\d+) n=(\d+) T=(\d+) a=(\d+) ms=([\d.]+) sfx=(\d)( cold)? \|(.*)")
MTP, DF = 0, 1


class Round:
    __slots__ = ("p", "T", "a", "ms", "sfx", "cold", "d", "e", "full", "q")

    def __init__(self, m):
        self.p, n, self.T, self.a = (int(m.group(i)) for i in range(1, 5))
        self.ms, self.sfx, self.cold = float(m.group(5)), m.group(6) == "1", bool(m.group(7))
        rest = m.group(8)
        self.d = MTP if "MTP" in rest else DF
        q = [float(x) for x in re.findall(r"/q([\d.]+)", rest)]
        if self.d == MTP:   # the guesses' chances, one after the other
            e, c = 1.0, 1.0
            for x in q[:self.T - 1]:
                c *= x
                e += c
        else:               # the chain by size: q of size 1 is 1
            e = 1.0 + sum(q[1:self.T])
        self.e = e if q else self.a + 1.0
        self.q = q
        self.full = self.a == self.T - 1


def load(folder):
    out = {}
    for name in sorted(os.listdir(folder)):
        low = name.lower()
        arm = "auto" if "auto" in low else "dflash2" if "dflash" in low else "mtp" if "mtp" in low else None
        num = re.findall(r"\d+", low.rsplit(".", 1)[0].replace("dflash2", ""))
        if arm is None or not num:
            continue
        prompt = re.sub(r"dflash2|auto|mtp|round|giro|\d+|[-_.]|txt|log|\br\b", " ", low.rsplit(".", 1)[0]).split()
        with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
            rs = [Round(m) for m in map(WT.search, f) if m]
        if rs:
            out[(arm, "-".join(prompt) or "?", int(num[-1]))] = rs
    return out


# ---- the rule of today (src/spec/draft_switch.cpp)
class Today:
    A, TB, BT, BK, TM, FAR = 0.08, 0.05, 4.5, 3.5, 0.15, 0.30
    EV, PR, PRD, FS, FG, BM, FSL, SG = 48, 3, 5, 4, 32, 8, 6, 12
    AL, PT, AN, AG = 0.08, 2.5, 0.15, 0.03

    def __init__(self, start=MTP):
        self.best = start
        self.tok, self.ms = [0.0, 0.0], [0.0, 0.0]
        self.pt = self.pm = self.vt = self.vm = 0.0
        self.ps = self.vs = self.left = self.out = self.full_streak = self.round = self.switches = 0
        self.pooled = self.full_long = self.pfull = self.pshort = False
        self.seen, self.last = [0, 0], [0, 0]
        self.probing, self.ex, self.sx = MTP, 1, 1
        self.hold = self.nt = self.nm = self.lt = self.lm = self.dl = 0.0
        self.pend = []

    def rate(self, d):
        return self.tok[d] / self.ms[d] if self.ms[d] > 0 else 0.0

    def next(self):
        self.round += 1
        d = self.best
        if self.left > 0:
            self.left -= 1
            d = self.probing
        elif self.out == 0:
            o = 1 - self.best
            since = self.round - self.last[o]
            timer = since >= self.EV * self.ex
            full = self.best == MTP and self.full_streak >= (self.FSL if self.full_long else self.FS) and since >= self.FG
            now = self.nt / self.nm if self.nm > 0 else 0.0
            if self.sx > 1 and (now < self.hold * (1 - self.TM) or self.dl < self.PT):
                self.sx = 1
            short = self.best == DF and self.seen[DF] >= self.PR and self.dl < self.BK and since >= self.SG * self.sx
            first = self.seen[o] == 0 and self.seen[self.best] >= (self.EV if self.best == DF else self.PR)
            if first or (self.seen[o] > 0 and (timer or full or short)):
                d = self.probing = o
                self.left = (self.PRD if o == DF else self.PR) - 1
                self.pt = self.pm = 0.0
                self.ps = 0
                self.pfull = full and not timer and self.seen[o] > 0
                self.pshort = short and not timer and self.seen[o] > 0
                self.full_streak = 0
        if d != self.best:
            self.out += 1
        self.pend.append(d != self.best)
        self.last[d] = self.round
        return d

    def observe(self, d, r, ms):
        probe = self.pend.pop(0) if self.pend else d != self.best
        tokens = r.a + 1
        if probe and self.out > 0:
            self.out -= 1
        if ms > 0:
            self.seen[d] += 1
            if d == MTP:
                self.full_streak = self.full_streak + 1 if r.full else 0
            else:
                self.dl = tokens if self.seen[d] == 1 else self.dl + self.AL * (tokens - self.dl)
                w = 1.0 if self.nm == 0 else self.AN
                self.nt += w * (tokens - self.nt)
                self.nm += w * (ms - self.nm)
                w = 1.0 if self.lm == 0 else self.AG
                self.lt += w * (tokens - self.lt)
                self.lm += w * (ms - self.lm)
            if not probe:
                w = 1.0 if self.seen[d] == 1 else self.A
                self.tok[d] += w * (tokens - self.tok[d])
                self.ms[d] += w * (ms - self.ms[d])
            else:
                self.pt += tokens
                self.pm += ms
                self.ps += 1
        if probe and self.left == 0 and self.out == 0 and self.ps > 0:
            self.pooled = self.vs > 0
            self.tok[d] = (self.pt + self.vt) / (self.ps + self.vs)
            self.ms[d] = (self.pm + self.vm) / (self.ps + self.vs)
            self.vt, self.vm, self.vs, self.ps = self.pt, self.pm, self.ps, 0
            self.settle()

    def settle(self):
        o = 1 - self.best
        if not self.seen[o] or not self.seen[self.best]:
            return
        mine, theirs = self.rate(self.best), self.rate(o)
        far_in = self.pooled and theirs > mine * (1 + self.FAR)
        far = self.best == DF and self.seen[DF] >= 2 * self.PRD and self.lt < self.BT
        df = self.lt / self.lm if far and self.lm > 0 else mine
        if self.best == MTP:
            go = theirs > mine * (1 + self.TB) and (self.tok[DF] >= self.BT or far_in)
        else:
            go = self.dl < self.PT or (self.dl < self.BK and not (far and df * (1 + self.TB) >= theirs)) or theirs > df * (1 + self.TM)
        if go:
            self.best = o
            self.switches += 1
            self.vt = self.vm = 0.0
            self.vs = 0
            self.ex = self.sx = 1
            self.full_long = False
        elif self.pshort:
            self.sx = min(self.sx * 2, self.BM)
            self.hold = mine
        elif self.pfull:
            self.full_long = True
        else:
            self.ex = min(self.ex * 2, self.BM)


class Fixed:
    switches = 0

    def __init__(self, d):
        self.d = d

    def next(self):
        return self.d

    def observe(self, d, r, ms):
        pass


class Rates:
    """Each drafter's tokens a millisecond over its last rounds (counts fading by `keep` a round of its own), the tokens
    counted as `mix` of what the guesses' chances promised and the rest of what held; the other drafter tried for `probe`
    rounds after `first` rounds and then every `every`, twice as far apart (up to `most`) after a try that changed nothing."""

    def __init__(self, start=DF, first=8, probe=6, every=48, most=4, keep=0.97, mix=0.5, lead=0.03, prior=0.0, prior_n=0.0,
                 clip=2.0):
        self.__dict__.update(locals())
        self.best, self.switches, self.x = start, 0, 1
        self.t, self.m, self.n = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        self.since, self.left, self.wait, self.tried = 0, 0, 0, False

    def log_ratio(self):   # ln(DFlash 2's rate / the MTP's), with the prior
        if self.m[0] <= 0 or self.m[1] <= 0:
            return self.prior
        v = math.log((self.t[1] / self.m[1]) / (self.t[0] / self.m[0]))
        n = 1.0 / (1.0 / self.n[0] + 1.0 / self.n[1])
        return (v * n + self.prior * self.prior_n) / (n + self.prior_n)

    def next(self):
        if self.left > 0:
            self.left -= 1
            return 1 - self.best
        if self.wait > 0:   # the try's last rounds not measured yet
            return self.best
        self.since += 1
        if self.since > (self.every * self.x if self.tried else self.first):
            self.left, self.wait, self.since, self.tried = self.probe - 1, self.probe, 0, True
            return 1 - self.best
        return self.best

    def observe(self, d, r, ms):
        if ms > 0:
            if self.m[d] > 0:
                ms = min(ms, self.clip * self.m[d] / self.n[d])
            self.t[d] = self.t[d] * self.keep + self.mix * r.e + (1 - self.mix) * (r.a + 1)
            self.m[d] = self.m[d] * self.keep + ms
            self.n[d] = self.n[d] * self.keep + 1
        if self.wait > 0 and d != self.best:
            self.wait -= 1
            if self.wait == 0:
                v = self.log_ratio() * (1 if self.best == MTP else -1)   # the other's lead
                if v > self.lead:
                    self.best, self.x = 1 - self.best, 1
                    self.switches += 1
                else:
                    self.x = min(self.x * 2, self.most)


class Local:
    """No tries: how often a guess holds lately (either drafter's, counts fading by `keep` a round) says how predictable the
    text is, and that decides.  `theta` given: DFlash 2 above it.  Else each drafter's tokens a millisecond at that chance,
    from what its rounds of each size have cost here (`shape` before a size was measured)."""

    def __init__(self, theta=None, keep=0.9, q0=0.6, n0=3.0, start=DF, lead=0.0, fade=1.0, hold=0):
        self.theta, self.keep, self.lead, self.fade, self.hold = theta, keep, lead, fade, hold
        self.h, self.m = q0 * n0, (1 - q0) * n0
        self.best, self.switches, self.since = start, 0, 0
        self.cost = [{}, {}]

    def c(self, d, T):
        k = self.cost[d]
        if T in k:
            return k[T][0]
        known = k or self.cost[1 - d]
        if not known:
            return 15.0 + 3.0 * T
        u = min(known, key=lambda x: abs(x - T))
        return known[u][0] + 3.0 * (T - u) + (0 if known is k else 3.0 if d == DF else -3.0)

    def next(self):
        q = self.h / (self.h + self.m)
        if self.theta is not None:
            want = DF if q > self.theta * (1 - self.lead if self.best == DF else 1 + self.lead) else MTP
        else:
            r = [0.0, 0.0]
            for d, top in ((MTP, 3), (DF, 9)):
                e, x = 1.0, 1.0
                for T in range(2, top + 1):
                    x *= q * (self.fade ** (T - 2) if d == DF else 1.0)
                    e += x
                    r[d] = max(r[d], e / self.c(d, T))
            want = DF if r[DF] > r[MTP] * (1 - self.lead if self.best == DF else 1 + self.lead) else MTP
        self.since += 1
        if want != self.best and self.since > self.hold:
            self.best, self.since = want, 0
            self.switches += 1
        return self.best

    def observe(self, d, r, ms):
        self.h = self.h * self.keep + r.a
        self.m = self.m * self.keep + (r.a < r.T - 1)
        if ms > 0:
            k = self.cost[d]
            v = k.setdefault(r.T, [ms, 0, []])
            v[1] += 1
            v[2] = (v[2] + [ms])[-8:]
            v[0] = sorted(v[2])[(len(v[2]) - 1) // 2]


class Window:   # the MTP's window by what its guesses' chances came to so far and what each size costs
    def __init__(self, prior=4.0, decay=0.995, step=None):
        self.prior, self.decay, self.step = prior, decay, step
        self.held, self.seen = {}, {}

    def rate(self, i, q):
        b = (i, min(int(q * 10), 9))
        return (self.held.get(b, 0.0) + self.prior * q) / (self.seen.get(b, 0.0) + self.prior)

    def pick(self, r, med):
        best, bt, e, x = 1.0 / med[1], 1, 1.0, 1.0
        for T in range(2, r.T + 1):
            x *= self.rate(T - 2, r.q[T - 2])
            e += x
            if e / med[T] > best:
                best, bt = e / med[T], T
        return bt

    def learn(self, r, T):
        for i in range(min(T - 1, r.a + 1)):
            b = (i, min(int(r.q[i] * 10), 9))
            self.held[b] = self.held.get(b, 0.0) * self.decay + (i < r.a)
            self.seen[b] = self.seen.get(b, 0.0) * self.decay + 1


def medians(rs):
    med = {}
    for T in (1, 2, 3):
        v = [r.ms for r in rs if r.T == T and not r.cold and not r.sfx]
        med[T] = st.median(v) if len(v) > 5 else None
    if med[2] is None:
        med[2] = med[3] - 2.5 if med[3] else 20.0
    if med[3] is None:
        med[3] = med[2] + 2.5
    if med[1] is None:
        med[1] = med[2] - 3.0
    return med


def replay(rule, tr, shift, extra, end, win=None, med=None):
    off = [[r.p for r in t] for t in tr]
    pos, tok, ms_all = max(off[0][0], off[1][0]), 0, 0.0
    cur = rule.next()
    n = [0, 0]
    late = None
    while pos < end:
        d = cur
        i = min(max(bisect.bisect_left(off[d], pos) + shift[d], 0), len(tr[d]) - 1)
        r = tr[d][i]
        ms, a, T = r.ms, r.a, r.T
        if win is not None and d == MTP and not r.sfx and not r.cold and r.T > 1 and len(r.q) >= r.T - 1:
            T = win.pick(r, med)
            win.learn(r, T)
            if T < r.T:
                a, ms = min(a, T - 1), max(ms - (med[r.T] - med[T]), 5.0)
        cur = rule.next()
        if late:
            rule.observe(*late)
        ms += extra[d]
        late = (d, r, 0.0 if r.sfx or r.cold or r.T < 2 else ms)
        pos += a + 1
        tok += a + 1
        ms_all += ms
        n[d] += 1
    return tok, ms_all, n


def main():
    data = load(sys.argv[1])
    prompts = sorted({k[1] for k in data})
    rounds = sorted({k[2] for k in data})
    ok = lambda r: not r.cold and not r.sfx
    print("the MTP's guesses by their chance: seen, held %; first guess | second (the first held)")
    for name, group in [("all", prompts)] + [(p, [p]) for p in prompts]:
        c = defaultdict(lambda: [0, 0])
        for k, rs in data.items():
            if k[0] == "mtp" and k[1] in group:
                for r in filter(ok, rs):
                    for i in range(min(r.T - 1, r.a + 1, len(r.q))):
                        v = c[(i, min(int(r.q[i] * 10), 9))]
                        v[0] += 1
                        v[1] += i < r.a
        print(f"  {name:11}" + " | ".join(" ".join(f".{b}:{c[(i, b)][0]},{100 * c[(i, b)][1] // max(c[(i, b)][0], 1)}" for b in range(10) if c[(i, b)][0]) for i in (0, 1)))
    print("ms a round by its size, median (rounds): the MTP | DFlash 2")
    for p in prompts:
        line = f"  {p:11}"
        for arm in ("mtp", "dflash2"):
            v = defaultdict(list)
            for rd in rounds:
                for r in filter(ok, data.get((arm, p, rd), [])):
                    v[r.T].append(r.ms)
            line += " | " + " ".join(f"{T}:{st.median(x):.1f}({len(x)})" for T, x in sorted(v.items()))
        print(line)
    print("how often a guess holds, over windows of 16 rounds (p10 / median / p90): the MTP | DFlash 2, and tokens a round")
    for p in prompts:
        line = f"  {p:11}"
        for arm in ("mtp", "dflash2"):
            w, t = [], []
            for rd in rounds:
                rs = list(filter(ok, data.get((arm, p, rd), [])))
                for i in range(0, len(rs) - 15, 16):
                    h, m = sum(r.a for r in rs[i:i + 16]), sum(r.a < r.T - 1 for r in rs[i:i + 16])
                    w.append(h / max(h + m, 1))
                    t.append(16 + h)
            w.sort()
            line += f" | {w[len(w) // 10]:.2f} {w[len(w) // 2]:.2f} {w[-1 - len(w) // 10]:.2f}, {sum(t) / 16 / len(t):.2f}"
        print(line)
    print("tok/s by how often a guess held over the drafter's own last 12 rounds: MTP rounds, tok/s | DFlash 2 rounds, tok/s")
    for lo in [x / 20 for x in range(4, 20)]:
        line = f"  {lo:.2f}-"
        for arm in ("mtp", "dflash2"):
            t = m = n = 0
            for k, rs in data.items():
                if k[0] != arm:
                    continue
                rs = list(filter(ok, rs))
                for i in range(12, len(rs)):
                    h, x = sum(r.a for r in rs[i - 12:i]), sum(r.a < r.T - 1 for r in rs[i - 12:i])
                    if lo <= h / max(h + x, 1) < lo + 0.05:
                        t, m, n = t + rs[i].a + 1, m + rs[i].ms, n + 1
            line += f" {n:5} {1000 * t / m if m else 0:6.1f} |"
        print(line)
    extra = [0.55, 0.0]
    rules = {"mtp alone": lambda: Fixed(MTP), "dflash2 alone": lambda: Fixed(DF), "today": lambda: Today(), "today, from df": lambda: Today(DF),
             "rates 16/8 lead.05": lambda: Rates(first=16, probe=8, mix=0.0, lead=0.05)}
    for keep in (0.85, 0.9, 0.95):
        for th in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            rules[f"local keep{keep} over{th}"] = lambda a=(th, keep): Local(theta=a[0], keep=a[1])
    for keep in (0.9, 0.95):
        for fade in (1.0, 0.97, 0.94):
            for lead in (0.0, 0.05):
                rules[f"local keep{keep} costs fade{fade} lead{lead}"] = lambda a=(keep, fade, lead): Local(keep=a[0], fade=a[1], lead=a[2])
    shifts = [(0, 0), (1, 0), (0, 1), (2, 1), (1, 2), (3, 3)]
    for limit, wins in ((200, (None, "w")), (700, (None, "w"))):
        base = {}
        for w in wins:
            print(f"\nfirst {limit} tokens{', the MTP by its costs' if w else ''}: {' '.join(p[:6] for p in prompts)} | loss against the better drafter alone | switches")
            todo = list(rules.items())
            out = []
            for name, make in todo:
                row, sw = [], []
                for p in prompts:
                    tok = ms = 0.0
                    for rd in rounds:
                        if ("mtp", p, rd) not in data or ("dflash2", p, rd) not in data:
                            continue
                        tr = [data[("mtp", p, rd)], data[("dflash2", p, rd)]]
                        end = min(tr[0][-1].p, tr[1][-1].p, max(tr[0][0].p, tr[1][0].p) + limit)
                        for s in shifts:
                            rule = make()
                            t, m, _ = replay(rule, tr, s, [0.0, 0.0] if isinstance(rule, Fixed) else extra, end,
                                             Window() if w else None, medians(tr[0]) if w else None)
                            tok, ms = tok + t, ms + m
                            sw.append(rule.switches)
                    row.append(1000 * tok / ms if ms else 0.0)
                if isinstance(make(), Fixed) and not w:
                    for p, v in zip(prompts, row):
                        base[p] = max(base.get(p, 0.0), v)
                out.append((name, row, sum(sw) / max(len(sw), 1)))
            for name, row, sw in out:
                loss = sum(1 - v / base[p] for v, p in zip(row, prompts)) / len(row)
                print(f"{name:36}" + " ".join(f"{v:.1f}" for v in row) + f" | {100 * loss:.1f}% | {sw:.1f}")


if __name__ == "__main__":
    main()

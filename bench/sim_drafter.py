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


class Known:
    """How often a guess held lately (`keep` a round; before any, `q0` counted `n0` rounds) says how predictable the text is;
    what each drafter writes a second on such text is known (`g`, by that rate in steps of 0.05), and corrected by what it
    really wrote here (`speed`, kept from an answer to the next: a card's own costs)."""

    def __init__(self, g, keep, q0, n0, lead, speed=None, tries=0):
        self.g, self.keep, self.lead, self.speed, self.tries = g, keep, lead, speed, tries
        self.h, self.m = q0 * n0, (1 - q0) * n0
        self.best, self.switches, self.round = None, 0, 0
        self.last = [0, 0]

    def rate(self, d):
        x = min(max(self.h / max(self.h + self.m, 1e-9), 0.0), 1.0) * 20 - 0.5
        i = min(max(int(x), 0), 18)
        f = min(max(x - i, 0.0), 1.0)
        v = self.g[d][i] * (1 - f) + self.g[d][i + 1] * f
        if self.speed is not None:
            t, w = self.speed[d]
            v *= (t + 100.0) / (w + 100.0)
        return v

    def next(self):
        self.round += 1
        r = [self.rate(MTP), self.rate(DF)]
        if self.best is None:
            self.best = DF if r[DF] >= r[MTP] else MTP
        elif r[1 - self.best] > r[self.best] * (1 + self.lead):
            self.best = 1 - self.best
            self.switches += 1
        d = self.best
        if self.tries and self.round - self.last[1 - d] >= self.tries and self.round % self.tries < 3:
            d = 1 - d
        else:
            self.last[d] = self.round
        return d

    def observe(self, d, r, ms):
        if self.speed is not None and ms > 0:   # what it wrote against what was expected of it
            x = self.g[d][min(int(self.h / max(self.h + self.m, 1e-9) * 20), 19)] / 1000.0 * ms
            v = self.speed[d]
            v[0], v[1] = v[0] * 0.999 + r.a + 1, v[1] * 0.999 + x
        self.h = self.h * self.keep + r.a
        self.m = self.m * self.keep + (r.a < r.T - 1)


def table(data, skip, keep=0.9):
    """Each drafter's tok/s by how often its guesses held over its last rounds, prompts but `skip`; neighbours averaged and
    never falling with the rate."""
    out = []
    for arm in ("mtp", "dflash2"):
        t, m = [0.0] * 20, [0.0] * 20
        for k, rs in data.items():
            if k[0] != arm or k[1] == skip:
                continue
            h = x = 0.0
            for i, r in enumerate(rs):
                if r.cold or r.sfx:
                    continue
                if i > 8:
                    b = min(int(h / max(h + x, 1e-9) * 20), 19)
                    t[b] += r.a + 1
                    m[b] += r.ms
                h, x = h * keep + r.a, x * keep + (r.a < r.T - 1)
        g = []
        for i in range(20):
            w = [(t[j], m[j]) for j in range(max(i - 2, 0), min(i + 3, 20))]
            T, M = sum(a for a, _ in w), sum(b for _, b in w)
            g.append(1000 * T / M if M > 500 else None)
        known = [i for i, v in enumerate(g) if v]
        g = [v if v else g[min(known, key=lambda j: abs(j - i))] for i, v in enumerate(g)]
        for i in range(1, 20):
            g[i] = max(g[i], g[i - 1])
        out.append(g)
    return out


class Timed(Known):
    """Known's table, corrected by the rounds' times alone: what a round of each size took on the table's PC (`cost`)
    against what it takes here.  The tokens say nothing about the PC, and a rule that picks a drafter when its text looks
    good finds it worse than it looked."""

    def __init__(self, g, keep, q0, n0, lead, cost, took, trust=2000.0, forget=0.999):
        super().__init__(g, keep, q0, n0, lead)
        self.cost, self.took, self.trust, self.forget = cost, took, trust, forget

    def rate(self, d):
        x, y = self.took[d]
        return super().rate(d) * (x + self.trust) / (y + self.trust)

    def observe(self, d, r, ms):
        if ms > 0:
            v, c = self.took[d], self.cost[d][min(r.T, 8)]
            v[0], v[1] = v[0] * self.forget + c, v[1] * self.forget + min(ms, 4 * c)
        super().observe(d, r, ms)


class Both(Timed):
    """Timed, each drafter's guesses counted apart: DFlash 2's later guesses fail more often than the MTP's two, so what each
    drafter writes is known by the share of either's (`g[d][m]`: d's tok/s where m's guesses held so often)."""

    def __init__(self, g, keep, q0, n0, lead, cost, took):
        super().__init__(g, keep, q0, n0, lead, cost, took)
        self.c = [[q0 * n0 / 2, (1 - q0) * n0 / 2], [q0 * n0 / 2, (1 - q0) * n0 / 2]]

    def rate(self, d):
        v = w = 0.0
        for m in (MTP, DF):
            n = sum(self.c[m])
            x = min(max(self.c[m][0] / max(n, 1e-9), 0.0), 1.0) * 20 - 0.5
            i = min(max(int(x), 0), 18)
            f = min(max(x - i, 0.0), 1.0)
            v += n * (self.g[d][m][i] * (1 - f) + self.g[d][m][i + 1] * f)
            w += n
        x, y = self.took[d]
        return v / max(w, 1e-9) * (x + self.trust) / (y + self.trust)

    def observe(self, d, r, ms):
        super().observe(d, r, ms)
        self.c = [[x * self.keep for x in c] for c in self.c]
        self.c[d][0] += r.a
        self.c[d][1] += r.a < r.T - 1


def costs(data, skip):
    """each drafter's median ms by the round's size, prompts but `skip`"""
    out = []
    for arm in ("mtp", "dflash2"):
        by = defaultdict(list)
        for k, rs in data.items():
            if k[0] == arm and k[1] != skip:
                for r in rs:
                    if not (r.cold or r.sfx):
                        by[min(r.T, 8)].append(r.ms)
        med = {T: st.median(v) for T, v in by.items() if len(v) > 20}
        out.append([med[min(med, key=lambda t: abs(t - T))] for T in range(9)])
    return out


def cross(data, skip, keep):
    """[d][m]: d's tok/s by how often m's guesses had held up to there in the same prompt's trace, as table() counts it"""
    names = ("mtp", "dflash2")
    held = {}
    for k, rs in data.items():
        h = x = 0.0
        at = []
        for r in rs:
            at.append(h / max(h + x, 1e-9))   # (before the round at r.p)
            h, x = h * keep + r.a, x * keep + (r.a < r.T - 1)
        held[k] = ([r.p for r in rs], at)
    out = []
    for d in names:
        row = []
        for m in names:
            t, ms = [0.0] * 20, [0.0] * 20
            for k, rs in data.items():
                o = held.get((m, k[1], k[2]))
                if k[0] != d or k[1] == skip or o is None:
                    continue
                for i, r in enumerate(rs):
                    if i > 8 and not (r.cold or r.sfx) and r.p <= o[0][-1]:
                        b = min(int(o[1][max(bisect.bisect_right(o[0], r.p) - 1, 0)] * 20), 19)
                        t[b] += r.a + 1
                        ms[b] += r.ms
            g = []
            for i in range(20):
                j = range(max(i - 2, 0), min(i + 3, 20))
                T, M = sum(t[n] for n in j), sum(ms[n] for n in j)
                g.append(1000 * T / M if M > 500 else None)
            known = [i for i, v in enumerate(g) if v]
            g = [v if v else g[min(known, key=lambda j: abs(j - i))] for i, v in enumerate(g)]
            for i in range(1, 20):
                g[i] = max(g[i], g[i - 1])
            row.append(g)
        out.append(row)
    return out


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


def replay(rule, tr, shift, extra, end, win=None, med=None, scale=(1.0, 1.0)):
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
        ms = (ms + extra[d]) * scale[d]
        late = (d, r, 0.0 if r.sfx or r.cold or r.T < 2 else ms)
        pos += a + 1
        tok += a + 1
        ms_all += ms
        n[d] += 1
    return tok, ms_all, n


def run_all(data, prompts, rounds, make, extra, limit, shifts, scale=(1.0, 1.0)):
    """make(prompt) -> a rule: tok/s by prompt, switches"""
    row, sw = [], []
    for p in prompts:
        tok = ms = 0.0
        for rd in rounds:
            if ("mtp", p, rd) not in data or ("dflash2", p, rd) not in data:
                continue
            tr = [data[("mtp", p, rd)], data[("dflash2", p, rd)]]
            end = min(tr[0][-1].p, tr[1][-1].p, max(tr[0][0].p, tr[1][0].p) + limit)
            for s in shifts:
                rule = make(p)
                t, m, n = replay(rule, tr, s, extra, end, scale=scale)
                tok, ms = tok + t, ms + m
                sw.append(getattr(rule, "switches", 0))
        row.append(1000 * tok / ms if ms else 0.0)
    return row, sum(sw) / max(len(sw), 1)


def main():
    data = load(sys.argv[1])
    prompts = sorted({k[1] for k in data})
    rounds = sorted({k[2] for k in data})
    more = [a for a in sys.argv[2:] if not a.startswith("--")]
    extra = [float(x) for x in (more[0].split(",") if more else (0.55, 0.0))]
    shifts = [(0, 0), (1, 0), (0, 1), (2, 2)]
    print("answers", len(data), "| both loaded, ms a round more:", extra)
    for k in (0.85, 0.9, 0.94):
        for d, g in zip(("MTP", "DF"), table(data, None, k)):
            print(f"tok/s by how often a guess holds (keep {k}), steps of .05 from 0, {d}:", " ".join(f"{v:.0f}" for v in g))
    loo = {(p, k): table(data, p, k) for p in prompts for k in (0.85, 0.9, 0.94)}

    def show(name, make, scale=(1.0, 1.0), quiet=False, fixed=False, base=None):
        rows, losses, sws = [], [], []
        for limit in (200, 700):
            row, sw = run_all(data, prompts, rounds, make, [0.0, 0.0] if fixed else extra, limit, shifts, scale)
            losses.append(100 * sum(1 - v / b for v, b in zip(row, (base or here)[limit])) / len(row))
            rows.append(row)
            sws.append(sw)
        if not quiet:
            print(f"{name}: " + " || ".join(" ".join(f"{v:.0f}" for v in row) + f" | {x:.1f}% | {w:.1f}" for row, x, w in zip(rows, losses, sws)))
        return losses

    def bases(scale):
        out = {}
        for limit in (200, 700):
            rows = [run_all(data, prompts, rounds, lambda p, d=d: Fixed(d), [0.0, 0.0], limit, shifts, scale)[0] for d in (MTP, DF)]
            out[limit] = [max(v) for v in zip(*rows)]
        return out

    here = bases((1.0, 1.0))
    if "--timed" in sys.argv:
        return timed(data, prompts, show, bases)
    print("\nprompts:", " ".join(prompts), "; first 200 tokens || first 700; loss against the better drafter alone, prompt by prompt")
    show("mtp alone", lambda p: Fixed(MTP), fixed=True)
    show("dflash2 alone", lambda p: Fixed(DF), fixed=True)
    show("today", lambda p: Today())
    show("today, from df", lambda p: Today(DF))
    show("rates 16/8 lead.05", lambda p: Rates(first=16, probe=8, mix=0.0, lead=0.05))
    res = []
    for keep in (0.85, 0.9, 0.94):
        for q0, n0 in ((0.6, 2), (0.6, 6), (0.7, 2), (0.7, 6), (0.8, 2), (0.8, 6), (0.8, 12)):
            for lead in (0.0, 0.03, 0.07):
                make = lambda p, a=(keep, q0, n0, lead): Known(loo[(p, a[0])], *a)
                x = show("", make, quiet=True)
                res.append((x[0] + x[1], keep, q0, n0, lead, x))
    res.sort()
    print("\nknown (its table from the other prompts), the best and the worst of", len(res), ": keep q0 n0 lead: loss at 200, at 700")
    for r in res[:14] + res[-3:]:
        print(f"  {r[1]} {r[2]} {r[3]} {r[4]}: {r[5][0]:.1f} {r[5][1]:.1f}")
    for i, name in ((1, "keep"), (2, "q0"), (3, "n0"), (4, "lead")):
        print(f"  mean by {name}: " + ", ".join(f"{v}: {st.mean(r[0] for r in res if r[i] == v) / 2:.2f}" for v in sorted({r[i] for r in res})))
    top = res[0][1:5]
    show(f"known {top}", lambda p: Known(loo[(p, top[0])], *top))
    print("\nanother card: a drafter's rounds faster or slower than the table's (x MTP, x DFlash 2); mtp, df, today, today from df, rates, the table as it is, corrected as it goes, with tries")
    for scale in ((1.0, 1.0), (1.0, 0.8), (1.0, 1.25), (0.8, 1.0)):
        here = bases(scale)
        speed = [[0.0, 0.0], [0.0, 0.0]]
        speed2 = [[0.0, 0.0], [0.0, 0.0]]
        out = [show("", lambda p: Fixed(MTP), scale, True, True), show("", lambda p: Fixed(DF), scale, True, True), show("", lambda p: Today(), scale, True),
               show("", lambda p: Today(DF), scale, True), show("", lambda p: Rates(first=16, probe=8, mix=0.0, lead=0.05), scale, True),
               show("", lambda p: Known(loo[(p, top[0])], *top), scale, True), show("", lambda p: Known(loo[(p, top[0])], *top, speed=speed), scale, True),
               show("", lambda p: Known(loo[(p, top[0])], *top, speed=speed2, tries=64), scale, True)]
        print(f"  {scale}: " + "  ".join(f"{a:.1f}/{b:.1f}" for a, b in out), " | learnt:", " ".join(f"{(t + 100) / (w + 100):.2f}" for t, w in speed),
              "|", " ".join(f"{(t + 100) / (w + 100):.2f}" for t, w in speed2))


def timed(data, prompts, show, bases):
    """the rules corrected by the rounds' times: the loss at 200 / 700 tokens on this PC, and where a drafter is slower"""
    scales = ((1.0, 1.0), (1.0, 0.8), (1.0, 1.25), (0.8, 1.0), (1.25, 1.25), (0.6, 1.0))
    cost = {p: costs(data, p) for p in prompts}
    print("\nms by a round's size, 1..8: MTP", " ".join(f"{v:.1f}" for v in costs(data, None)[0][1:4]), "| DFlash 2",
          " ".join(f"{v:.1f}" for v in costs(data, None)[1][1:]))
    print("a drafter's rounds x MTP, x DFlash 2:", "  ".join(str(s) for s in scales))
    base0 = {s: bases(s) for s in scales}

    def line(name, make):
        out = []
        for s in scales:
            took = [[0.0, 0.0], [0.0, 0.0]]
            out.append(show("", lambda p: make(p, took), s, True, base=base0[s]))
        print(f"{name:44s} " + "  ".join(f"{a:4.1f}/{b:4.1f}" for a, b in out) + f" | mean of the first {(out[0][0] + out[0][1]) / 2:.2f}, of all "
              f"{sum(a + b for a, b in out) / 2 / len(out):.2f}")

    for keep in (0.9, 0.94, 0.96, 0.98):
        g1 = {p: table(data, p, keep) for p in prompts}
        g2 = {p: cross(data, p, keep) for p in prompts}
        for q0, n0 in ((0.8, 6),) if keep != 0.96 else ((0.7, 6), (0.8, 6), (0.8, 12), (0.8, 20)):
            for lead in (0.0, 0.03, 0.07, 0.1):
                a = (keep, q0, n0, lead)
                if lead == 0.07:
                    line(f"table alone {a}", lambda p, t: Known(g1[p], *a))
                line(f"timed {a}", lambda p, t: Timed(g1[p], *a, cost[p], t))
                line(f"timed, counted apart {a}", lambda p, t: Both(g2[p], *a, cost[p], t))
    for keep in (0.94, 0.96):
        for d, row in zip(("MTP", "DFlash 2"), cross(data, None, keep)):
            for m, g in zip(("the MTP's", "DFlash 2's"), row):
                print(f"keep {keep}, {d} by how often {m} guesses held:", " ".join(f"{v:.0f}" for v in g))


if __name__ == "__main__":
    main()

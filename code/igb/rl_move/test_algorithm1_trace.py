"""Trace test of Algorithm 1 of the manuscript (ADDED 2026-12-11, review point 3.4: "verify the pseudocode line by line against the code").

`reference_step` below is a literal transcription of steps 1 and 2 of Algorithm 1 (manuscript_UTS.tex).  Random utilisation paths (a cliff in
demand, noise, market shifts, floors from 3 to 22) are fed to the reference and to cb11.Search (the search that cb12.py/SRS runs) with the
same random numbers; every quote, the held rate and the failed rates must agree after every block.
Run:  cd rl_move; python -B test_algorithm1_trace.py          (SRS settings: golden section, 50% strict rule, 10-day held tolerance 5%)
"""
import os
import random
import unittest
from unittest import mock

import cb10
import cb11

EPS = cb10.EPS
ENV = dict(CB11_SEARCH='golden', CB11_MIN_UTIL='0.5', CB11_STRICT_UTIL='1', CB11_HELD_SMOOTH='10', CB11_HELD_TOL='0.05',
           CB11_MARGIN='0', CB11_BACK_TO_HELD='1', CB11_PROBE_GAP='0.2', CB10_RETRY='0.10', CB10_MIN_GAP='0.05')
R_MIN, R_MAX, U_MIN, GOLD = 3.0, 30.0, 50.0, cb11.GOLDEN


class Ref:
    """Algorithm 1 as printed.  Rates and utilisation in percent; score s = r*u/100."""

    def __init__(self):
        self.B, self.F, self.fresh, self.back = [], [], False, False     # B: dicts rate,u,s,ubar

    def h(self):
        return max(self.B, key=lambda b: (b['s'], b['rate'])) if self.B else None      # ties: the higher rate

    def step(self, r, u, s, ubar, f, rng, opening_fail=False):
        B, F = self.B, self.F
        h = self.h()
        fr, self.fresh = self.fresh, False                                  # fr <- fresh; fresh <- false
        # ---- 1. judge the reading
        if not B:
            B.append(dict(rate=r, u=u, s=s, ubar=ubar))
            self.F = F = [x for x in F if x['rate'] > r + EPS]
        elif fr and abs(r - h['rate']) <= EPS and u >= U_MIN - EPS * 100:
            h['s'], h['ubar'] = s, ubar
        elif (u < U_MIN - EPS * 100) or (abs(r - h['rate']) > EPS and s < h['s']) or (abs(r - h['rate']) <= EPS and ubar < 0.95 * h['ubar'] - 1e-12):
            if abs(r - h['rate']) <= EPS:                                   # drop the held rate
                if not any(abs(x['rate'] - h['rate']) <= EPS for x in F):          # F is a set of rates
                    F.append(dict(rate=h['rate'])); F.sort(key=lambda x: x['rate'])
                self.B = B = [b for b in B if b['rate'] < h['rate'] - EPS]
                self.fresh = True
                nh = self.h()
                return max(f, nh['rate']) if nh else max(f, R_MIN)
            elif r > h['rate'] + EPS:
                if not any(abs(x['rate'] - r) <= EPS for x in F):
                    F.append(dict(rate=r)); F.sort(key=lambda x: x['rate'])
                self.back = True
            else:
                self.back = True
        else:                                                              # pass
            if abs(r - h['rate']) <= EPS:
                h.update(u=u, s=s, ubar=ubar)
            elif s > h['s'] + 1e-12:
                self.B = B = [b for b in B if abs(b['rate'] - r) > EPS] + [dict(rate=r, u=u, s=s, ubar=ubar)]
                self.F = F = [x for x in F if x['rate'] > r + EPS]
            else:
                self.F = F = [x for x in F if abs(x['rate'] - r) > EPS]
            self.back = False
        # ---- 2. choose the next rate
        h = self.h()
        lo = max(h['rate'] if h else R_MIN, f)
        ups = [x['rate'] for x in F if x['rate'] > (h['rate'] if h else R_MIN) + EPS]
        up = ups[0] if ups else R_MAX
        has_up = bool(ups)
        back, self.back = self.back, False
        if back and B:
            return lo
        if has_up and up > f + EPS and up - lo <= 0.2 + EPS:
            return up
        if has_up and up > f + EPS and rng.random() < 0.10:
            return up
        if up - lo < 0.05:
            return lo
        return lo + GOLD * (up - lo)


def utilisation(r, cliff, level, noise, rng):
    """Demand: `level` up to `cliff`, then falling fast; noise in points."""
    u = level if r <= cliff else max(0.0, level - 9.0 * (r - cliff))
    return min(100.0, max(0.0, u + rng.gauss(0, noise)))


class TraceTest(unittest.TestCase):
    def run_one(self, seed, check_every_block=True):
        rg = random.Random(seed)
        f = rg.choice([3.0, 3.0, 5.5, 8.0, 12.0, 16.5, 22.0])
        cliff, level, noise = rg.uniform(4, 28), rg.uniform(55, 95), rg.choice([0.5, 2.0, 5.0])
        ref, S = Ref(), cb11.Search()
        rr, rs = random.Random(seed * 7 + 1), random.Random(seed * 7 + 1)
        # opening at 15 %: pass (rate stored) or fail (upper bound), as the process does it
        r0 = max(15.0, f)
        u0 = utilisation(r0, cliff, level, noise, rg)
        s0 = r0 * u0 / 100
        sm0 = max(0.0, u0 + rg.gauss(0, 1))
        if u0 < U_MIN:
            S._add_failed(r0 / 1.0, u0 / 100, s0)
            ref.F.append(dict(rate=r0))
        else:
            S.judge(r0, u0 / 100, s0, sm0 / 100)
            ref.B.append(dict(rate=r0, u=u0, s=s0, ubar=sm0))
        rate_ref, (rate_s, _) = None, S.next_rate(f, rs)
        rate_ref = ref_next_after_opening(ref, f, rr)
        self.assertAlmostEqual(rate_ref, rate_s, 9, f'seed {seed}: first quote after the opening')
        r = rate_s
        for t in range(150):
            if t == 60 and rg.random() < 0.5:                              # the market shifts
                cliff, level = rg.uniform(4, 28), rg.uniform(55, 95)
            u = utilisation(r, cliff, level, noise, rg)
            ubar = max(0.0, min(100.0, u + rg.gauss(0, 2)))
            sc = r * u / 100
            S.judge(r, u / 100, sc, ubar / 100)
            q_s, _ = S.next_rate(f, rs)
            q_r = ref.step(r, u, sc, ubar, f, rr)
            ctx = f'seed {seed} block {t}: rate {r:.4f} u {u:.1f}'
            self.assertAlmostEqual(q_r, q_s, 9, ctx + f' quote ref {q_r:.4f} code {q_s:.4f}')
            hs = S._held()
            hr = ref.h()
            self.assertEqual(hs is None, hr is None, ctx + ' held rate defined')
            if hs:
                self.assertAlmostEqual(hs['rate'], hr['rate'], 9, ctx + ' held rate')
            self.assertEqual([round(x['rate'], 6) for x in S.failed], [round(x['rate'], 6) for x in ref.F], ctx + ' failed rates')
            r = q_s

    def test_random_paths(self):
        with mock.patch.dict(os.environ, ENV):
            for seed in range(1, 1501):
                self.run_one(seed)


def ref_next_after_opening(ref, f, rng):
    """Step 2 only (no reading yet), as the process calls next_rate right after the opening."""
    h = ref.h()
    lo = max(h['rate'] if h else R_MIN, f)
    ups = [x['rate'] for x in ref.F if x['rate'] > (h['rate'] if h else R_MIN) + EPS]
    up = ups[0] if ups else R_MAX
    if ups and up > f + EPS and up - lo <= 0.2 + EPS:
        return up
    if ups and up > f + EPS and rng.random() < 0.10:
        return up
    if up - lo < 0.05:
        return lo
    return lo + GOLD * (up - lo)


if __name__ == '__main__':
    unittest.main()

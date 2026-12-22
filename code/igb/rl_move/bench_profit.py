"""Classical bandits that learn from LOAN PROFIT only (user 2026-12-20: "I tried with a rate, observe profits"; no utilisation).

Arms: rates 3..30 %.  A pull = quoting a rate for one decision block.  Reward = total profit of the loans made in that block
(interest + penalty - unpaid principal), as % a year on the lender's capital; it is known only when all those loans have closed
(a block with no loan has reward 0, known at once).
  PROFIT_MODEL=ucb1   : UCB1, mean reward of the rate + c sqrt(2 ln N / n)
  PROFIT_MODEL=linucb : LinUCB, one ridge model over all rates, features [1, a, a^2, p, p a] with a = rate / 10 and
                        context p = profit of the loans closed in the last 30 days (% a year on capital / 10)
  PROFIT_MODEL=linucbu: the same LinUCB with utilisation u added to the context, features [..., u, u a]; reward unchanged (profit)
Waiting pulls count towards the bonus (n, design matrix) but not towards the estimate.  Only linucbu reads utilisation.
Shared with the other methods of the benchmark: market, 3 % opening, 2-day decisions, breakeven + 1 floor (cb11.py).
c = alpha = 0.25, ridge 1, not tuned.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = os.environ.get('PROFIT_MODEL', 'ucb1')
if MODEL not in ('ucb1', 'linucb', 'linucbu'):
    raise SystemExit('PROFIT_MODEL must be ucb1, linucb or linucbu')
os.environ.setdefault('CB11_NAME', 'UTS_2')
os.environ.setdefault('CB11_FILE', 'cb12.py')
os.environ.setdefault('CB11_MIN_UTIL', '0')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cb11   # noqa: E402

ARMS = list(range(3, 31))
C = ALPHA = 0.25
SCALE = 10.0                      # rewards are divided by this before they enter a model


def loan_profit(loan):
    unpaid = max(0.0, float(loan.principal) - float(loan.total_principal_paid))
    return float(loan.total_interest_paid) + float(loan.total_penalty_paid) - unpaid


class Search(cb11.Search):
    def __init__(self, *a, model=None, **k):
        super().__init__(*a, **k)
        self.model = model or MODEL
        self.size = 7 if self.model == 'linucbu' else 5      # number of features
        self.me, self.day, self.since, self.util = None, 0, 0, 0.0
        self.pending, self.done = [], []          # (arm, features, loans, capital, days) / (arm, features, reward)
        self.pulls = {a: 0 for a in ARMS}
        self.picks = []
        self.history = []                        # (day, arm, features) of every pull

    def attach(self, me):
        self.me = me

    def record(self, rate, util, score, day=None):
        super().record(rate, util, score, day)
        self.day, self.util = day, util

    def context(self):
        recent = sum(loan_profit(x) for x in getattr(self.me, 'loans', [])
                     if x.closed and x.closed_day is not None and x.closed_day > self.day - 30)
        return recent / max(1.0, self.me.capital) * 365 / 30 * 100 / SCALE

    def features(self, arm, p):
        a = arm / 10.0
        z = [1.0, a, a * a, p, p * a]
        if self.model == 'linucbu':
            z += [self.util, self.util * a]
        return np.array(z)

    def mature(self):
        waiting = []
        for arm, z, loans, capital, days in self.pending:
            if all(x.closed for x in loans):
                reward = sum(loan_profit(x) for x in loans) / capital * 365 / days * 100
                self.done.append((arm, z, reward / SCALE, self.day))
            else:
                waiting.append((arm, z, loans, capital, days))
        self.pending = waiting

    def next_rate(self, floor, rng):
        self.go_to = None
        day = self.day
        rate = float(self.me.base_apr)
        arm = min(ARMS, key=lambda a: abs(a - rate))
        p = self.context()
        if day > self.since:                      # the block that just ended
            loans = [x for x in getattr(self.me, 'loans', []) if self.since <= x.start_day < day]
            z = self.features(arm, p)
            self.pending.append((arm, z, loans, max(1.0, self.me.capital), day - self.since))
            self.pulls[arm] += 1
            self.history.append((day, arm, z))
            self.since = day
        self.mature()
        allowed = [a for a in ARMS if a >= math.ceil(floor - 1e-9)] or [ARMS[-1]]
        h = None
        if os.environ.get('BENCH_FADE') == '1':   # 0bC: fading by half-life = average tenor
            from bench_fade import half_life
            h = half_life(self.me, day)
        weight = (lambda d: 0.5 ** ((day - d) / h)) if h else (lambda d: 1.0)
        if self.model == 'ucb1':
            untried = [a for a in allowed if not self.pulls[a]]
            if untried:
                new = rng.choice(untried)
            else:
                total = max(2.0, sum(weight(d) for d, _, _ in self.history))
                seen = [(x, r, weight(d)) for x, _, r, d in self.done]
                overall = sum(r * w for _, r, w in seen) / sum(w for _, _, w in seen) if seen else 0.0

                def value(a):
                    got = [(r, w) for x, r, w in seen if x == a]
                    mass = sum(w for _, w in got)
                    mean = sum(r * w for r, w in got) / mass if mass > 1e-12 else overall
                    n = sum(weight(d) for d, x, _ in self.history if x == a)
                    return mean + C * math.sqrt(2 * math.log(total) / max(n, 1e-6))
                new = max(allowed, key=value)
        else:
            fit, b = np.eye(self.size), np.zeros(self.size)
            for _, z, r, d in self.done:
                fit += weight(d) * np.outer(z, z)
                b += weight(d) * r * z
            design = np.eye(self.size)
            for d, _, z in self.history:
                design += weight(d) * np.outer(z, z)
            theta, inverse = np.linalg.solve(fit, b), np.linalg.inv(design)

            def value(a):
                z = self.features(a, p)
                return float(theta @ z) + ALPHA * math.sqrt(max(0.0, float(z @ inverse @ z)))
            top = max(value(a) for a in allowed)
            new = rng.choice([a for a in allowed if value(a) >= top - 1e-12])
        new = min(self.apr_max, max(self.apr_min, float(new)))
        self.picks.append(dict(day=day, chosen=new, rewards_known=len(self.done), waiting=len(self.pending)))
        return max(new, floor), self.model

    def payload(self):
        out = super().payload()
        out['profit_model'], out['profit_picks'] = self.model, self.picks
        return out


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

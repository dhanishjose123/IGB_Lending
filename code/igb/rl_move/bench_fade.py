"""FH-UCB with FADING memory (user 2026-12-20: "make it fade based on half-life like the average tenor").

FH-UCB as run in the benchmark, with one change: a score of age a days has weight w = 0.5 ** (a / H), where H is the average tenor of
the loans closed in the last 30 days (all closed loans if none; 30 days before the first close), as in the breakeven estimate.
  value of rate x = weighted mean of its scores + 0.04 x / sqrt(n_x + 0.05),   n_x = sum of its weights
so an old rate counts less and its bonus grows again.  Go to the best rate; if already there, probe 1 point up, or 1 point down if
utilisation fell by more than 1 point since the last decision (both as in the original code).  FADE_OFF=1 gives all weights 1 and
must reproduce FH-UCB (used to check the code).  Command line as cb12.py.
"""
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'UTS_2')
os.environ.setdefault('CB11_FILE', 'cb12.py')
os.environ.setdefault('CB11_MIN_UTIL', '0')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cb11   # noqa: E402


def half_life(me, day):
    closed = [x for x in getattr(me, 'loans', []) if x.closed and x.closed_day is not None and x.closed_day <= day]
    base = [x for x in closed if x.closed_day > day - 30] or closed
    return sum(float(x.tenor_days) for x in base) / len(base) if base else 30.0


class Search(cb11.Search):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.me, self.last, self.seen, self.last_util, self.picks = None, None, [], None, []

    def attach(self, me):
        self.me = me

    def record(self, rate, util, score, day=None):
        super().record(rate, util, score, day)
        self.last = (rate, util, day)

    def next_rate(self, floor, rng):
        self.go_to = None
        rate, util, day = self.last
        self.seen.append((day, round(float(rate), 3), float(rate) * float(util)))
        h = half_life(self.me, day)
        weight_sum, score_sum = {}, {}
        for d, x, s in self.seen:
            w = 1.0 if os.environ.get('FADE_OFF') == '1' else 0.5 ** ((day - d) / h)
            weight_sum[x] = weight_sum.get(x, 0.0) + w
            score_sum[x] = score_sum.get(x, 0.0) + w * s
        best = max(weight_sum, key=lambda x: score_sum[x] / weight_sum[x] + x * 0.5 * 0.08 / math.sqrt(weight_sum[x] + 0.05))
        if abs(best - float(rate)) > 1e-9:
            new, how = best, 'go_to_best'
        elif self.last_util is not None and float(util) < self.last_util - 0.01:
            new, how = float(rate) - 1.0, 'probe_down'
        else:
            new, how = float(rate) + 1.0, 'probe_up'
        self.last_util = float(util)
        new = min(self.apr_max, max(self.apr_min, float(new)))
        self.picks.append(dict(day=day, chosen=round(new, 4), half_life=round(h, 1), how=how))
        return max(new, floor), how

    def payload(self):
        p = super().payload()
        p['fade_picks'] = self.picks
        return p


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

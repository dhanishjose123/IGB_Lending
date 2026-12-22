"""GP-UCB / FH-UCB run inside SRS's own program (user 2026-12-17: "make this same as that of srs").

Everything except the choice of the next rate is SRS's (cb11.py with cb12's settings): the 15 % opening, decisions every 2 days,
the breakeven + 1 floor with its fall below 5 % utilisation, the readings and the market.  The rate choice is the ORIGINAL function
of the UCB rule file (adaptive_extras._curve_pick_core for GP-UCB, _best6_pick_core for FH-UCB) with its launcher settings.
No 3 % + 5 climb (SRS's opening replaces it) and none of SRS's 50 % rule or golden section.

Needs: run from the benchmark work folder (its adaptive_extras.py is the UCB rule file), BENCH_UCB = gpucb | fullmem,
BENCH_SETTINGS = the settings .json written by run_bandit_benchmark.dump_settings, plus the SRS environment (run_u5m.VERSION).
Same command line as cb12.py.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = os.environ['BENCH_UCB']
if MODEL not in ('gpucb', 'fullmem'):
    raise SystemExit('BENCH_UCB must be gpucb or fullmem')

os.environ.setdefault('CB11_NAME', 'UTS_2')
os.environ.setdefault('CB11_FILE', 'cb12.py')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path[:0] = [str(HERE.parent), str(HERE)]

settings = json.loads(Path(os.environ['BENCH_SETTINGS']).read_text(encoding='utf-8-sig'))
added = {k: str(v) for k, v in settings.items()
         if k.startswith('UTIL_PROFIT_') and not k.endswith(('_LOG', '_DUMP')) and k != 'UTIL_PROFIT_ESTIMATOR'
         and not k.startswith('UTIL_PROFIT_LOCK_GJS_BE')}        # the floor is SRS's, applied by cb11
os.environ.update(added)
import adaptive_extras as ae   # noqa: E402  (reads the UCB settings at import)
for k in added:                # so that nothing else in the market sees them
    os.environ.pop(k, None)

import cb11   # noqa: E402


class Search(cb11.Search):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.me, self.last, self.lk, self.picks = None, None, {'climb_done': 1}, []

    def attach(self, me):
        self.me = me

    def record(self, rate, util, score, day=None):
        super().record(rate, util, score, day)
        self.last = (rate, util, day)

    def next_rate(self, floor, rng):
        self.go_to = None
        rate, util, day = self.last
        score = rate * util
        ae._set_curve_fin(self.me)
        if os.environ.get('BENCH_FADE') == '1' and MODEL == 'gpucb':   # 0bC: fading by half-life = average tenor
            from bench_fade import half_life
            ae.UTIL_PROFIT_LOCK_CURVE_DECAY = 0.5 ** ((day - self.lk.get('fade_day', day)) / half_life(self.me, day))
            self.lk['fade_day'] = day
        if MODEL == 'gpucb':
            new, how = ae._curve_pick_core(self.lk, rate, score, util, day, 'ok', None)
        else:
            new, how = ae._best6_pick_core(self.lk, rate, score, util, day)
        new = min(self.apr_max, max(self.apr_min, float(new)))
        self.picks.append(dict(day=day, rate=rate, utilisation=round(util, 4), chosen=round(new, 4), floor=round(floor, 4), how=how))
        return max(new, floor), how

    def payload(self):
        p = super().payload()
        p['ucb_model'], p['ucb_picks'] = MODEL, self.picks
        return p


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

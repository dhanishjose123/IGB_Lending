"""IGB_v2 (user, 2026-12-19): IGB_v1 with one change to the breakeven-floor rule.

  floor between the lower and upper bound   lend at the floor and TEST it like any rate: pass (utilisation within 10 points of the 3 %
                                            reading and a higher score) = new lower bound; fail = new upper bound
  floor at or above the upper bound         lend at the floor, keep the bounds, reading not judged (as IGB_v1)
  floor at or below the lower bound         the ordinary IGB search (as IGB_v1)

(IGB_v1 did not judge any floor reading while the floor was above the lower bound.)  Everything else is IGB_v1: igb_v1.py, cb14.py
and cb11.py are not changed.

Same command line as cb11.py:  python -B rl_move\\igb_v2.py --capital 60 --shock 0 --days 365 --seed N --name NAME
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'IGB_v2')
os.environ.setdefault('CB11_FILE', 'igb_v2.py')
sys.path.insert(0, str(HERE))
# the version picked by the floor test (pick_igb_floor.py); unset = as before (BE+1, plain score)
if os.environ.get('IGB2_BE'):
    os.environ['RL_BE_OFFSET'] = os.environ['IGB2_BE']
if os.environ.get('IGB2_SCORE'):
    os.environ['CB11_SCORE'] = os.environ['IGB2_SCORE']

import igb_v1   # noqa: E402,F401  (sets the IGB settings, imports cb11 and cb14)
import cb11     # noqa: E402
import cb14     # noqa: E402

EPS = cb14.EPS


class Search(cb14.Search):

    def judge(self, rate, util, score, smooth=None):
        if rate >= self.upper - EPS:                        # at or above the upper bound: IGB_v1 behaviour (floor readings not judged)
            return super().judge(rate, util, score, smooth)
        floors = getattr(self, 'recent_floors', [])         # below the upper bound a floor reading counts like any other
        self.recent_floors, self.floor_now = [], lambda: self.apr_min
        try:
            return super().judge(rate, util, score, smooth)
        finally:
            self.recent_floors = floors
            del self.floor_now

    def next_rate(self, floor, rng):
        if self.lower + EPS < floor < self.upper - EPS:     # between the bounds: lend at the floor and test it
            self.pending, self.probe_failed, self.go_to = None, False, None
            return floor, 'breakeven_floor_test'
        return super().next_rate(floor, rng)


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

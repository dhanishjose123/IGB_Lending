#!/usr/bin/env python
"""IGB_v3 (user 2026-12-19): IGB_v2 plus - "if a floor passes the rule it should be accepted; if the floor fails the upper bound test,
keep the existing upper bound as it is and keep the floor".

A floor reading AT OR ABOVE the upper bound:
  passes (utilisation within CB14_FALL_POINTS of the 3 % reading AND score above the lower bound's) -> new lower bound; failed rates at or
         below it are removed, so the upper bound is the next failed rate above it (30 % if none);
  fails  -> nothing changes (bounds kept, IGB lends at the floor), as IGB_v2.
Everything else is IGB_v2.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'IGB_v3')
os.environ.setdefault('CB11_FILE', 'igb_v3.py')
sys.path.insert(0, str(HERE))

import igb_v2   # noqa: E402
import cb11     # noqa: E402
import cb14     # noqa: E402

EPS = cb14.EPS


class Search(igb_v2.Search):

    def judge(self, rate, util, score, smooth=None):
        if rate >= self.upper - EPS and rate > self.lower + EPS and self.ref3 is not None and self._floor_set(rate):
            held = self._held()
            util_ok = util * 100 >= self.ref3 * 100 - cb14.fall_points() - EPS
            if util_ok and (held is None or score > held['score'] + 1e-12):
                self.pending, self.last_util = None, util
                return 'floor above the upper bound accepted | ' + self._judge(rate, util, score)
        return super().judge(rate, util, score, smooth)

    def _floor_set(self, rate):
        return any(abs(rate - x) <= EPS for x in list(getattr(self, 'recent_floors', [])) + [self.floor_now()])


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

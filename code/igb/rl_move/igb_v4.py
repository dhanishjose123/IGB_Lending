#!/usr/bin/env python
"""IGB_v4 (user 2026-12-19): IGB_v3 plus - "it should not settle, it should shuttle between lower and upper, so that it can probe: if upper
does not fail it will be the lower bound, if the lower bound fails it is the new upper bound".

Where IGB_v3 would hold the lower bound for good (gap of CB14_MIN_GAP = 0.25 or less, 'hold_best'), IGB_v4 tests the upper bound:
  upper passes (IGB's usual pass: utilisation within CB14_FALL_POINTS and score above the lower bound's) -> new lower bound;
  upper fails  -> stays the upper bound; the lower bound is read again (back_to_held), then the upper is tested again;
  lower bound fails its utilisation check -> dropped, it is the new upper bound (IGB's usual rule).
Everything else is IGB_v3.  Decisions every 2 days (IGB_v1-v3: 5).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'IGB_v4')
os.environ.setdefault('CB11_FILE', 'igb_v4.py')
os.environ.setdefault('CB14_MIN_GAP', '0.25')   # user 2026-12-19: tried 0.1, then back to 0.25 for the stages
os.environ.setdefault('CB11_BLOCK', '2')     # user 2026-12-19: 2-day decisions are IGB_v4's default
sys.path.insert(0, str(HERE))

import igb_v3   # noqa: E402
import cb11     # noqa: E402
import cb14     # noqa: E402

EPS = cb14.EPS


class Search(igb_v3.Search):

    def next_rate(self, floor, rng):
        rate, how = super().next_rate(floor, rng)
        if how == 'hold_best' and self.upper < self.apr_max - EPS:
            self.pending = dict(arm='shuttle_upper', rate=self.upper, context=cb14.context(self.lower, self.upper, self.last_util, self.apr_max),
                                lower_before=self.lower, upper_before=self.upper)
            return self.upper, 'shuttle_upper'
        return rate, how


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

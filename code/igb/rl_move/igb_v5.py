#!/usr/bin/env python
"""IGB_v5 (user 2026-12-20: "make a version where fall below 50 is failed instead of fall of 10"): IGB_v4 with the utilisation test
"utilisation below 50 % fails" (IGB5_MIN_UTIL) in place of "more than 10 points below the 3 % reading".

Opening (added with the rule): until utilisation first reaches that level, or day IGB5_WARM_DAYS (20), IGB lends at 3 % (or the breakeven
floor) and judges nothing - the loan book is still filling.  A reading at 3 % always passes, as before.
Everything else is IGB_v4.  (Log messages still read "... below X% at 3%": X is 50 % plus the unused 10 points.)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'IGB_v5')
os.environ.setdefault('CB11_FILE', 'igb_v5.py')
sys.path.insert(0, str(HERE))

import igb_v4   # noqa: E402
import cb11     # noqa: E402
import cb14     # noqa: E402

MIN_UTIL = float(os.environ.get('IGB5_MIN_UTIL', '0.5'))
WARM_DAYS = int(os.environ.get('IGB5_WARM_DAYS', '20'))


class Search(igb_v4.Search):
    filled = False

    @property
    def ref3(self):                       # cb14 tests util >= ref3 - fall points: this makes the limit MIN_UTIL
        return MIN_UTIL + cb14.fall_points() / 100

    @ref3.setter
    def ref3(self, value):
        pass

    def judge(self, rate, util, score, smooth=None):
        if not self.filled:
            if util < MIN_UTIL and (self.day or 0) < WARM_DAYS:
                self.last_util, self.pending = util, None
                return f'loan book filling (utilisation {util * 100:.0f}% below {MIN_UTIL * 100:.0f}%): not judged'
            self.filled = True
        return super().judge(rate, util, score, smooth)

    def next_rate(self, floor, rng):
        if not self.filled:
            self.pending = None
            return max(self.apr_min, floor), 'opening'
        return super().next_rate(floor, rng)


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

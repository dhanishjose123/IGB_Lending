"""UTS_3 (user 2026-12-09): UTS_2 (cb12.py, score only, no utilisation floor) judged on the PROFIT MARGIN score
        score = (rate - breakeven) x utilisation
instead of rate x utilisation.  The breakeven is the lender's own estimate of the day (breakeven_floor.estimate, from its closed loans, weighted
by age; no offset); until it exists (fewer than 30 closed loans, or no loss yet gives 0) the plain score is used.  The breakeven floor on the
rate (RL_BE_OFFSET) still applies as in UTS_1 / UTS_2.

Everything else is UTS_2's rule set (UTS_1_rules.md): no confidence levels, held rate = best-scoring stored rate, a held rate that fails is dropped
at once, first reading after a fall-back is the new reference, return to the held rate after any failed trial, bisection or CB11_SEARCH=golden,
probe of the upper bound when the gap is 0.2 or less, 10 % retry, decisions every 2 days.  Defaults set here (an environment variable you set wins):
  CB11_SCORE=margin   CB11_MIN_UTIL=0 (no utilisation floor)   CB11_OPEN=score (the opening ends when the score settles)
Note: the breakeven moves over the year, so an old stored score and a new reading are not computed with the same breakeven.  daily.csv has the
judged score (score), the plain score (plain_score) and the breakeven used (breakeven).

Same command line as cb11.py / cb12.py.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('CB11_NAME', 'UTS_3')
os.environ.setdefault('CB11_FILE', 'cb13.py')
os.environ.setdefault('CB11_SCORE', 'margin')
os.environ.setdefault('CB11_MIN_UTIL', '0')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cb11   # noqa: E402  (reads the environment at import)

if __name__ == '__main__':
    cb11.main()

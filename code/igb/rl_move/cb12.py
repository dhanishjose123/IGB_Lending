"""UTS_2 (user 2026-12-09): UTS_1 (cb11.py) with NO utilisation floor: a reading is judged on SCORE only (score = rate x utilisation at the end of the block).

Everything else is UTS_1's rule set (UTS_1_rules.md): no confidence levels, held rate = best-scoring stored rate, a held rate that fails is dropped at
once, first reading after a fall-back is the new reference, after any failed trial the next decision returns to the held rate, bisection (or
CB11_SEARCH=golden), probe of the upper bound when the gap is 0.2 or less, 10 % retry, breakeven floor (RL_BE_OFFSET), decisions every 2 days.

Differences, set here as defaults (an environment variable you set yourself wins):
  CB11_MIN_UTIL = 0      no utilisation target: a low utilisation never fails a rate by itself, only a lower score does
  CB11_OPEN     = score  the opening at 3 % ends when the SCORE settles (two full readings within 0.06), not when utilisation reaches 70 %
Risk (seen in CB-11's first runs, 1.76M): a higher rate scores higher for a few days before utilisation falls, so a rate can pass on lag.  The
return-to-held re-read (added after those runs) is what catches that.

Same command line as cb11.py:  python -B rl_move\\cb12.py --capital 50 --shock 0 --days 365 --seed N --name NAME
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('CB11_NAME', 'UTS_2')
os.environ.setdefault('CB11_FILE', 'cb12.py')
os.environ.setdefault('CB11_MIN_UTIL', '0')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cb11   # noqa: E402  (reads the environment at import)

if __name__ == '__main__':
    cb11.main()

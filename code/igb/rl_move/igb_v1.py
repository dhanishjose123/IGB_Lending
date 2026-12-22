"""IGB_v1 (saved 2026-12-11, user: "Floor fall 0.5, 5-day decisions: save this version").

IGB (cb14.py) with every setting fixed here (an environment variable you set yourself still wins):
  rate choice   trained table rl_move/IGB_v1_rate_table.json (copy of results/igb_t1_table.json: seeds 61001-61030 x 30/60/100M,
                no shock, 3 rounds, epsilon 0.2), FROZEN: CB14_LEARN=0, CB14_EPSILON=0.  It picks 'between' (midpoint of the bounds)
                in every context, i.e. a bisection.
  bounds        start at 3 %; the utilisation at 3 % is the reference; a rate more than 10 points below it = upper bound; any rate
                within the 10 points scoring above the lower bound = new lower bound; hold once the gap is 0.25 or less
  decisions     every 5 days (CB11_BLOCK=5)
  floor         BE+1 (RL_BE_OFFSET=1, CB14_FLOOR=fixed) with SRS's floor fall: the floor's breakeven falls 0.5 per 2 days while
                utilisation is below 5 % (RL_BE_NOLOAN_FALL=0.5, RL_BE_FALL_UTIL=0.05).  While the floor is above the lower bound
                IGB lends at the floor and keeps its bounds (readings there are not judged); below it IGB returns to its bounds.
Rules: rl_move/IGB_v1_rules.md.  Result (Stage 1d robustness grid, SRS seeds 59301-59310, paired): 46.58M per seed vs SRS 48.94M.

Same command line as cb11.py:  python -B rl_move\\igb_v1.py --capital 60 --shock 0 --days 365 --seed N --name NAME
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = dict(
    CB11_NAME='IGB_v1', CB11_FILE='igb_v1.py',
    CB14_SOURCE=str(HERE / 'IGB_v1_rate_table.json'), CB14_LEARN='0', CB14_EPSILON='0', CB14_POLICY='arms',
    CB14_REWARD='gap', CB14_MIN_GAP='0.25', CB14_FALL_POINTS='10',
    CB14_FLOOR='fixed', RL_BE_OFFSET='1', RL_BE_NOLOAN_FALL='0.5', RL_BE_FALL_UTIL='0.05',
    CB11_BLOCK='5', CB11_OPEN='score', CB11_BACK_TO_HELD='1')
for k, v in SETTINGS.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, str(HERE))

import cb11   # noqa: E402  (reads the environment at import)
import cb14   # noqa: E402

if __name__ == '__main__':
    cb11.Search = cb14.Search
    cb11.main()

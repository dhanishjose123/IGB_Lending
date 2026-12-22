"""A lender that quotes ONE fixed rate all year in SRS's place (Stage 1a market), for the best-fixed-rate search (user 2026-12-17).

Same program and market as cb12.py (SRS); the rate is BENCH_RATE from day 0 to the end.  No breakeven floor.
Command line as cb12.py.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE = float(os.environ['BENCH_RATE'])
os.environ.update(CB11_NAME='UTS_2', CB11_FILE='cb12.py', CB11_OPEN='score', CB11_OPEN_RATE=f'{RATE:g}',
                  RL_BE_FLOOR='none', RL_BE_NOLOAN_FALL='0')
os.environ.pop('RL_BE_OFFSET', None)
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cb11   # noqa: E402  (reads the environment at import)


class Search(cb11.Search):
    def next_rate(self, floor, rng):
        self.go_to = None
        return RATE, 'fixed_rate'


if __name__ == '__main__':
    cb11.Search = Search
    cb11.main()

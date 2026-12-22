"""CB-3 run (and trained) inside SRS's own program (user 2026-12-17: "use CB-3 and include cb 4 in methods").

SRS's: the opening (CB11_OPEN_RATE), decisions every 2 days, the breakeven floor with its fall, readings and market.
CB-3's (cb3.py, unchanged): state = rate sign x score sign x utilisation change, each against the best-score reading; the best
list with step-back (rl4.BestRateReference); 12 moves FROM THE BEST RATE; reward = score of the reading after the move;
Q += alpha * (reward - Q), also during the test (as the original CB-3 does).  Its 3 % + 5 climb is replaced by SRS's opening.
Moves below the floor are not allowed; if the floor overrides the rate before the next reading, that move is not learnt from.

Environment: SRS settings plus BENCH_CB3_TABLE (table to start from; optional in training), BENCH_CB3_TRAIN=1 (epsilon 0.5,
coverage 20 tries; else epsilon 0).  q_table.json is written in the run folder.  Command line as cb12.py.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'UTS_2')
os.environ.setdefault('CB11_FILE', 'cb12.py')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cb11   # noqa: E402  (reads the environment at import)
import cb3    # noqa: E402
import rl4    # noqa: E402

TRAIN = os.environ.get('BENCH_CB3_TRAIN') == '1'
SOURCE = os.environ.get('BENCH_CB3_TABLE', '')
EPSILON = 0.5 if TRAIN else 0.0


def load():
    config = cb3.config_for(argparse.Namespace(capital=0., shock=0., days=365, block=cb11.BLOCK, epsilon=EPSILON,
                                               coverage_min=20 if TRAIN else 0))
    if not SOURCE:
        if not TRAIN:
            raise SystemExit('BENCH_CB3_TABLE is needed when not training')
        table = cb3.CB3Table(config)
    else:
        table = cb3.load_table(Path(SOURCE), config)
        table.episodes_done = json.loads(Path(SOURCE).read_text(encoding='utf-8')).get('episodes_done', 0)
    table.reference = rl4.BestRateReference(table.state_of, table.state_uses_util)   # a new best list for this market
    return table


TABLE = load()


class Search(cb11.Search):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.last, self.pending, self.picks = None, None, []
        self.own = random.Random(f'cb3srs|{TABLE.episodes_done}')    # the market's random numbers are untouched

    def record(self, rate, util, score, day=None):
        super().record(rate, util, score, day)
        self.last = (rate, util, day)

    def next_rate(self, floor, rng):
        self.go_to = None
        rate, util, day = self.last
        score = rate * util
        state, _ = TABLE.reference.observe(day, dict(rate=rate, util=util, score=score, days=cb11.BLOCK), cb11.BLOCK)
        if self.pending is not None:
            s0, i, target = self.pending
            if abs(rate - target) < 1e-6:                        # the move's rate was in force over the block
                q, n = TABLE.row(s0)
                n[i] += 1
                q[i] += TABLE.config['alpha'] * (score - q[i])
        anchor = TABLE.reference.best['rate'] if TABLE.reference.best else rate
        low = max(self.apr_min, floor)
        allowed = [i for i, m in enumerate(TABLE.moves)
                   if low - 1e-9 <= anchor + m <= self.apr_max + 1e-9 and abs(anchor + m - rate) > 1e-9]
        if not allowed:
            self.pending = None
            return max(anchor, floor), 'floor_blocked'
        index, how = TABLE.choose(state, allowed, EPSILON, self.own, True)
        new = anchor + TABLE.moves[index]
        self.pending = (state, index, new)
        self.picks.append(dict(day=day, state=state, anchor=round(anchor, 4), move=TABLE.moves[index], rate=round(new, 4), how=how))
        return new, how

    def payload(self):
        p = super().payload()
        p['cb3_picks'] = self.picks
        return p


if __name__ == '__main__':
    name = sys.argv[sys.argv.index('--name') + 1]
    cb11.Search = Search
    cb11.main()
    TABLE.episodes_done += 1
    TABLE.save(HERE / 'results' / name / 'q_table.json')

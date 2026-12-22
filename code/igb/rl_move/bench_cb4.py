"""CB-4 run (and trained) inside SRS's own program (user 2026-12-17: "cb4 should train inside srs").

SRS's: the 15 % opening, decisions every 2 days, the breakeven + 1 floor with its fall below 5 % utilisation, readings and market.
CB-4's (from cb4.py, unchanged): state = utilisation level (6 states), 12 moves from the present rate, reward = score change over
the block plus 20 x utilisation change when that change is more than 10 points, Q += alpha * (reward - Q), its choice rule.
Not used here: CB-4's 3 % + 5 climb, its best list with step-back and its own break-even handling (SRS's opening and floor replace them).
Moves below the floor are not allowed; if the floor overrides the rate before the next reading, that move is not learnt from.

Environment: the SRS settings (run_u5m.VERSION, RL_BE_OFFSET=1) plus
  BENCH_CB4_TABLE   table to start from (optional in training = empty table)
  BENCH_CB4_TRAIN   1 = learn (epsilon 0.5, coverage 20 tries) and write q_table.json in the run folder; unset = frozen, epsilon 0
Command line as cb12.py.
"""
import argparse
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
import cb4    # noqa: E402

TRAIN = os.environ.get('BENCH_CB4_TRAIN') == '1'
SOURCE = os.environ.get('BENCH_CB4_TABLE', '')
EPSILON = 0.5 if TRAIN else 0.0
MIN_TRIES = 20


def load():
    config = cb4.config_for(argparse.Namespace(capital=0., shock=0., days=365, block=cb11.BLOCK, epsilon=EPSILON,
                                               coverage_min=MIN_TRIES if TRAIN else 0))
    if not SOURCE:
        if not TRAIN:
            raise SystemExit('BENCH_CB4_TABLE is needed when not training')
        return cb4.CB4Table(config)
    table = cb4.load_table(Path(SOURCE), config)
    if SOURCE:
        import json
        table.episodes_done = json.loads(Path(SOURCE).read_text(encoding='utf-8')).get('episodes_done', 0)
    return table


TABLE = load()


class Search(cb11.Search):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.last, self.pending, self.picks = None, None, []
        self.own = random.Random(f'cb4srs|{TABLE.episodes_done}')    # the market's random numbers are untouched

    def record(self, rate, util, score, day=None):
        super().record(rate, util, score, day)
        self.last = (rate, util, day)

    def next_rate(self, floor, rng):
        self.go_to = None
        rate, util, day = self.last
        score = rate * util
        state = cb4.make_state(0., 0., util)
        if self.pending is not None and TRAIN:
            s0, i, target, score0, util0 = self.pending
            if abs(rate - target) < 1e-6:                       # the move's rate was in force over the block
                reward = score - score0
                if abs(util - util0) > TABLE.reward_util_threshold:
                    reward += TABLE.reward_util_multiplier * (util - util0)
                q, n = TABLE.row(s0)
                n[i] += 1
                q[i] += TABLE.config['alpha'] * (reward - q[i])
        low = max(self.apr_min, floor)
        allowed = [i for i, m in enumerate(TABLE.moves) if low - 1e-9 <= rate + m <= self.apr_max + 1e-9]
        if not allowed:
            self.pending = None
            return max(rate, floor), 'floor_blocked'
        index, how = TABLE.choose(state, allowed, EPSILON, self.own, TRAIN)
        new = rate + TABLE.moves[index]
        self.pending = (state, index, new, score, util)
        self.picks.append(dict(day=day, state=state, move=TABLE.moves[index], rate=round(new, 4), how=how))
        return new, how

    def payload(self):
        p = super().payload()
        p['cb4_picks'] = self.picks
        return p


if __name__ == '__main__':
    name = sys.argv[sys.argv.index('--name') + 1]
    cb11.Search = Search
    cb11.main()
    if TRAIN:
        TABLE.episodes_done += 1
        TABLE.save(HERE / 'results' / name / 'q_table.json')

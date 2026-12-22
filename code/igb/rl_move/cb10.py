"""CB-10: random search between the best rate and the lowest failed rate, with confidence levels (user design, 2026-12-08).

No Q table and no states: the only context is two rates.
  lower bound  = the held (best) rate                                                                    starts at 3 %
  upper bound  = the lowest failed rate: a rate whose utilisation fell MORE than 10 points below the     starts at 30 %
                 highest utilisation (even if its score went up)
Kept (user 2026-12-08: track the rates and scores and give them confidence levels): the highest utilisation, the best rates (each
with its rate, best score, latest utilisation and a confidence level) and the failed rates (each with its rate, latest utilisation
and score, and a confidence level).  Final values in search.json; decisions.csv has the bounds and what happened after every reading (next_state).
Decisions every 2 days (CB10_BLOCK; user 2026-12-08, was 5), judged on the reading at the end of those days:
  1. Start at 3 % and wait until utilisation settles (two readings within 2 points, as CB-9); that reading is the first trial.
  2. Judge the reading at rate r: pass = utilisation >= highest utilisation - 10 points (highest taken before this reading).
     PASS
       at the held rate                      -> its confidence +10, and each lower best rate + 10 x held rate / its rate (user
                                                 2026-12-09: much lower rates gain much more; all at most 100)
       score above the best score            -> r is the new held rate (confidence 10); the earlier best rates stay below it and
                                                 each gains +10 (user 2026-12-08: the previous held rate 10 -> 20)
       at a retried failed rate              -> that rate is no longer an upper bound (removed); the next failed rate above it is
                                                 now the closest
     FAIL (above the held rate)              -> r is a failed rate (confidence 10; +10 if it was already one); every failed rate
                                                 above r gains +10 (a lower failure makes the higher ones surer upper bounds)
     FAIL at the held rate (user 2026-12-08) -> its confidence -10, and every lower best rate -10 too (user: each loses only 10,
                                                 not a share).  When the held rate's confidence reaches 0 it is dropped: it becomes a
                                                 failed rate, and the next lower best rate is held (the rate goes there at the next
                                                 decision).  Lower best rates at 0 are dropped too.  No best rate left: back to 3 %, and the highest
                                                 utilisation is re-set by the 3 % reading (the failed rates are kept).
     Then the highest utilisation is updated (on a pass).  Reward (monitored, not learned) = score after - score before.
  3. Next rate: with chance CB10_RETRY (10 %) the CLOSEST failed rate is tried again (only that one; when it passes, the next one up
     becomes the closest and gets the 10 % chance).  Otherwise a random value, any fraction, uniform between max(held rate, floor)
     and the closest failed rate (30 % if none); CB-10 holds max(held rate, floor) when the two are closer than CB10_MIN_GAP (0.05).
Floor: CB-9's breakeven floor (RL_BE_OFFSET, BE+2 in the CB runners), checked every day; a rate below the floor is raised to it at once,
and the reading at the floor rate is judged like any other trial (a reading cut short by a floor rise is not judged).
Earlier versions (two fails in a row before going back to 3 %; raise the upper bound after 4 passes) are in cb10.py.before_conf_20261208.bak.
Command line as cb9.py (--source, --epsilon and --coverage-min are accepted and ignored), so the CB-9 stage runners can call it.
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

import train_rl_move as base
import breakeven_floor

HERE = Path(__file__).resolve().parent
APR_MIN, APR_MAX = 3., 30.
BLOCK = int(os.environ.get('CB10_BLOCK', '2') or 2)   # days between decisions (user 2026-12-08: 2 days; was 5)
FAIL_POINTS = 10.          # utilisation more than this many points below the highest = fail
SETTLE_POINTS = 2.         # opening: two readings within this many points = settled


CONF_START = 10.           # confidence of a new best rate or a new failed rate
CONF_STEP = 10.            # added on a pass at the held rate / to failed rates above a new failure; taken off on a fail at the held rate
CONF_MAX = 100.
EPS = 1e-9


def min_gap():
    return float(os.environ.get('CB10_MIN_GAP', '0.05') or 0.05)


def retry_chance():
    """Chance per decision of trying the closest failed rate again (CB10_RETRY, default 0.10)."""
    return float(os.environ.get('CB10_RETRY', '0.10') or 0.10)


class Search:
    """Highest utilisation, best rates (rate, score, confidence; ascending, the last is held) and failed rates (rate, confidence;
    ascending, the first is the closest upper bound).  Pure logic, tested in test_cb10.py."""
    def __init__(self, lo=APR_MIN, hi=APR_MAX):
        self.apr_min, self.apr_max = lo, hi
        self.best = []                    # [{'rate', 'score', 'conf'}], ascending rate; best[-1] is the held rate
        self.failed = []                  # [{'rate', 'conf'}], ascending rate; failed[0] is the closest upper bound
        self.peak_util = None
        self.go_to = None                 # (rate, label) for the next decision: back to 3 % or to the next lower best rate
        self.restarts = self.retries = self.retries_passed = self.drops = 0

    # the two context rates
    @property
    def lower(self):
        return self.best[-1]['rate'] if self.best else self.apr_min

    @property
    def upper(self):
        return self.failed[0]['rate'] if self.failed else self.apr_max

    @property
    def best_rate(self):
        return self.best[-1]['rate'] if self.best else None

    @property
    def best_score(self):
        return self.best[-1]['score'] if self.best else None

    def _add_failed(self, rate, util, score):
        """rate failed: confidence 10 (or +10 if already a failed rate; its latest utilisation and score are kept); every failed
        rate above it gains +10."""
        same = next((f for f in self.failed if abs(f['rate'] - rate) <= EPS), None)
        for f in self.failed:
            if f['rate'] > rate + EPS:
                f['conf'] = min(CONF_MAX, f['conf'] + CONF_STEP)
        if same:
            same.update(conf=min(CONF_MAX, same['conf'] + CONF_STEP), util=util, score=score)
        else:
            self.failed.append(dict(rate=rate, util=util, score=score, conf=CONF_START))
            self.failed.sort(key=lambda f: f['rate'])

    def _raise_lower(self, held_rate):
        """User 2026-12-09: a pass at `held_rate` raises each best rate below it by 10 x held_rate / its rate (a rate far
        below the held rate gains much more than one just under it); at most 100."""
        for b in self.best:
            if b['rate'] < held_rate - EPS:
                b['conf'] = min(CONF_MAX, b['conf'] + CONF_STEP * held_rate / max(b['rate'], EPS))

    def judge(self, rate, util, score):
        """Judge the full reading at `rate` (util a fraction, score = rate x util); returns what happened."""
        peak = self.peak_util
        held = self.best and abs(rate - self.best[-1]['rate']) <= EPS
        if peak is None or util * 100 >= peak * 100 - FAIL_POINTS - EPS:
            events = []
            if self.failed and abs(rate - self.failed[0]['rate']) <= EPS:
                self.failed.pop(0)
                self.retries_passed += 1
                events.append('retried failed rate passed: no longer an upper bound')
            if held:
                h = self.best[-1]
                self._raise_lower(h['rate'])                              # user 2026-12-09: lower best rates gain too
                h['conf'] = min(CONF_MAX, h['conf'] + CONF_STEP)
                h['score'], h['util'] = max(h['score'], score), util     # best score at this rate; latest utilisation
                events.append(f'pass at the held rate: confidence {h["conf"]:g}; lower best rates raised in proportion')
            elif not self.best or score > self.best[-1]['score'] + 1e-12:
                self.best = [b for b in self.best if b['rate'] < rate - EPS]      # a best rate above r was beaten at a lower rate
                self._raise_lower(rate)                                           # user 2026-12-08/09: lower best rates surer
                self.best.append(dict(rate=rate, util=util, score=score, conf=CONF_START))
                self.failed = [f for f in self.failed if f['rate'] > rate + EPS]
                events.append('pass: new best rate (confidence 10); lower best rates raised in proportion')
            else:
                events.append('pass')
            if peak is None or util > peak:
                self.peak_util = util
            return ' | '.join(events)
        if self.best and rate <= self.best[-1]['rate'] + EPS:
            # fail at (or below) the held rate: its confidence -10, lower best rates lose the same share
            # fail at (or below) the held rate: the held rate and every lower best rate lose 10 (user 2026-12-08: each loses only 10)
            h = self.best[-1]
            h['util'] = util                                         # latest utilisation at the held rate
            old = h['conf']
            for b in self.best:
                b['conf'] = max(0., b['conf'] - CONF_STEP)
            if h['conf'] > EPS:
                self.best = [b for b in self.best[:-1] if b['conf'] > EPS] + [h]
                return f'fail at the held rate: confidence {old:g} -> {h["conf"]:g}, lower best rates -10'
            self.best.pop()
            self.drops += 1
            self._add_failed(h['rate'], util, score)
            self.best = [b for b in self.best if b['conf'] > EPS]
            if self.best:
                self.go_to = (self.best[-1]['rate'], 'back_to_lower_best')
                return f'fail at the held rate: confidence 0, dropped (now a failed rate); next lower best rate {self.best[-1]["rate"]:.4f} held'
            self.peak_util, self.go_to = None, (self.apr_min, 'back_to_3')
            self.restarts += 1
            return 'fail at the held rate: confidence 0, dropped (now a failed rate); no best rate left: back to 3%'
        self._add_failed(rate, util, score)
        return 'fail: failed rate (upper bound)' if abs(self.failed[0]['rate'] - rate) <= EPS else 'fail: failed rate above the closest'

    def next_rate(self, floor, rng):
        """Back to 3 % / to the next lower best rate after a drop; else with chance CB10_RETRY the closest failed rate; else a random
        rate, any fraction, between max(held rate, floor) and the closest failed rate (hold when the gap is below CB10_MIN_GAP)."""
        if self.go_to:
            (rate, how), self.go_to = self.go_to, None
            return max(rate, floor), how
        lo, hi = max(self.lower, floor), self.upper
        if self.failed and hi > floor + EPS and rng.random() < retry_chance():
            self.retries += 1
            return hi, 'retry_closest_failed'
        if hi - lo < min_gap():
            return lo, ('floor_blocked' if floor >= hi - EPS else 'hold_best')
        return rng.uniform(lo, hi), 'random'

    def payload(self):
        return dict(highest_util=self.peak_util, best_rates=[dict(b) for b in self.best], failed_rates=[dict(f) for f in self.failed],
                    lower_bound=self.lower, upper_bound=self.upper, retries=self.retries, retries_passed=self.retries_passed,
                    held_rates_dropped=self.drops, restarts=self.restarts)


class CB10Holder:
    """What train_rl_move.run_episode needs from a 'table': n (no states), episodes_done, save()."""
    learner_id = 'CB-10'

    def __init__(self, config):
        self.config, self.n, self.episodes_done = config, {}, 0
        self.search = Search()

    def save(self, path):
        Path(path).write_text(json.dumps(dict(learner_id='CB-10', config=self.config, episodes_done=self.episodes_done,
                                              search=self.search.payload()), indent=1), encoding='utf-8')


def make_process(table, args, mode, episode, epsilon, decisions, daily):
    S = table.search

    def state_of():
        return f'lower{S.lower:.4f}|upper{S.upper:.4f}'

    def process(env, financiers, borrowers, days, seed):
        me = next(f for f in financiers if f.name == base.LENDER)
        rng = random.Random(f'cb10|{seed}|{episode}')     # own generator: the market's random numbers are untouched
        n_read, previous, settled, pending, floors = 0, None, False, None, []
        offset = float(os.environ.get('RL_BE_OFFSET', '0') or 0)
        me.base_apr = APR_MIN
        try:
            while True:
                yield env.timeout(1)
                day = int(env.now)
                if day >= days:
                    return
                rate = float(me.base_apr)
                util = min(1., max(0., 1 - me.wallet / max(1., me.capital)))
                daily.append(dict(mode=mode, episode=episode, seed=seed, day=day, rate=rate, utilisation=util, score=rate * util))
                if os.environ.get('RL_BE_FLOOR', '') == 'none':
                    info = dict(n_closed=0, n_recent=0, half_life_days=None, breakeven=None, grid_floor=args.apr_min,
                                floor_active=False, above_apr_max=False)
                else:
                    info = breakeven_floor.estimate(me, day, offset, args.apr_min, args.apr_max)
                floor = float(info['grid_floor'])
                floors.append(dict(day=day, rate_in_force=rate, **info, forced_rate=''))
                override = rate < floor - 1e-9
                n_read += 1
                if n_read < BLOCK and not override:
                    continue
                full, n_read = n_read >= BLOCK, 0
                reading = dict(rate=rate, util=util, score=rate * util, days=BLOCK if full else 0)
                if pending is not None:                      # close the decision that set this rate
                    event = S.judge(rate, util, rate * util) if full else 'cut short by a floor rise (not judged)'
                    pending.update(rate_after=rate, util_after=util, score_after=rate * util,
                                   days_at_rate_after=day - pending['decision_day'],
                                   reward=rate * util - pending['score_before'], next_state=f'{state_of()}|{event}',
                                   q_before='', q_after='', visits=0)
                    decisions.append(pending)
                    pending = None
                elif not settled:                            # opening at 3 %: wait for utilisation to settle
                    if override:
                        settled = True
                        S.judge(rate, util, rate * util)
                    elif previous is None or not full or abs(previous['util'] - util) * 100 > SETTLE_POINTS:
                        previous = reading
                        continue
                    else:
                        settled = True
                        S.judge(rate, util, rate * util)
                        print(f'CB-10 utilisation settled day {day} at {rate:g}%', flush=True)
                if day + BLOCK >= days and not override:
                    continue                                 # no decision whose reading would fall after the end
                if override:
                    target, how = floor, 'breakeven_floor_override'
                    floors[-1]['forced_rate'] = target
                else:
                    target, how = S.next_rate(floor, rng)
                me.base_apr = target
                pending = dict(mode=mode, episode=episode, seed=seed, decision_day=day, state=state_of(), move=target - rate,
                               chosen_by=how, rate_before=rate, util_before=util, score_before=rate * util)
                previous = reading
        finally:
            if floors:
                base.append_rows(args.folder / 'breakeven.csv', list(floors[0]), floors)
            (args.folder / 'search.json').write_text(json.dumps(S.payload(), indent=1), encoding='utf-8')
    return process


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--capital', type=float, default=10.)
    p.add_argument('--shock', type=float, default=0.)
    p.add_argument('--days', type=int, default=365)
    p.add_argument('--seed', type=int, default=789)
    p.add_argument('--block', type=int, default=None,
                   help='ignored: CB-10 decides every CB10_BLOCK days (default 2); the CB-9 runners pass --block 5')
    p.add_argument('--market', default='constant', choices=['constant', '1e'])
    p.add_argument('--type-model', default=None)
    p.add_argument('--fixed-rates', nargs='*', default=None)
    p.add_argument('--env', action='append', default=None)
    p.add_argument('--name', default='cb10_c10_sh0_s789')
    p.add_argument('--source', type=Path, help='ignored (CB-10 has no table)')
    p.add_argument('--epsilon', type=float, default=0., help='ignored')
    p.add_argument('--coverage-min', type=int, default=0, help='ignored')
    p.add_argument('--dry-run', action='store_true')
    o = p.parse_args()
    if BLOCK < 1:
        p.error('CB10_BLOCK must be 1 day or more')
    if o.days < 20 or not math.isfinite(o.capital) or o.capital <= 0 or not math.isfinite(o.shock) or o.shock < 0:
        p.error('Require days>=20, positive capital, nonnegative shock')
    folder = (HERE / 'results' / o.name).resolve()
    if folder.parent != (HERE / 'results').resolve():
        p.error('Use a separate direct results folder')
    config = dict(learner_id='CB-10', rule=__doc__.split('\n\n')[0], apr_min=APR_MIN, apr_max=APR_MAX, block=BLOCK,
                  fail_points=FAIL_POINTS, settle_points=SETTLE_POINTS, min_gap=min_gap(),
                  retry_chance=retry_chance(), conf_start=CONF_START, conf_step=CONF_STEP, conf_max=CONF_MAX,
                  held_rate_passes='held confidence +10, each lower best rate + 10 x held rate / its rate (user 2026-12-09); same on a new best rate',
                  held_rate_fails='held confidence -10, every lower best rate -10; at 0 the held rate becomes a failed rate and '
                                  'the next lower best rate is held; none left: back to 3%',
                  be_offset=os.environ.get('RL_BE_OFFSET', '0'), capital_m=o.capital, shock=o.shock, days=o.days)
    print(f'CB-10: random rate between the best rate and the lowest failed rate (start 3-30%); fail = utilisation more than '
          f'{FAIL_POINTS:g} points below the highest; decisions every {BLOCK} days; floor BE+{config["be_offset"]}; '
          f'closest failed rate retried with chance {retry_chance():g}; confidence levels on best and failed rates.\nOutput: {folder}',
          flush=True)
    if o.dry_run:
        return
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit('Output exists; choose another name')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run_config.json').write_text(json.dumps(dict(learner_id='CB-10', seed=o.seed, config=config), indent=1), encoding='utf-8')
    holder = CB10Holder(config)
    args = argparse.Namespace(folder=folder, child='train', episode=1, seed=o.seed, capital=o.capital, shock=o.shock, days=o.days,
                              start=APR_MIN, block=BLOCK, warmup=4, learning=True, apr_min=APR_MIN, apr_max=APR_MAX, alpha=.1, gamma=0.,
                              eps_start=0., eps_end=0., eps_episodes=1, market=o.market, use_rate=False, util_reward_weight=0.,
                              type_model=o.type_model, fixed_rates=o.fixed_rates, env=o.env)
    base.make_daily_process = make_process
    try:
        base.run_episode(args, holder)
    except Exception as exc:
        (folder / 'status.json').write_text(json.dumps(dict(status='failed', learner_id='CB-10', reason=str(exc))), encoding='utf-8')
        raise
    (folder / 'status.json').write_text(json.dumps(dict(status='finished', learner_id='CB-10', search=holder.search.payload())),
                                        encoding='utf-8')


if __name__ == '__main__':
    main()

"""IGB (Information-Gain Bound bandit, user 2026-12-11): a contextual bandit that chooses where to test the next rate - below the lower bound,
between the bounds or above the upper bound - and is rewarded by how much the trial closes the gap between the two bounds.

BOUNDS (user 2026-12-11):
  Start at 3 %.  The utilisation read at 3 % (latest reading there) is the reference.
  UPPER bound: a rate whose utilisation is more than 10 points (CB14_FALL_POINTS) below the reference fails and becomes a failed rate;
               the upper bound is the closest failed rate above the lower bound (30 % if none).
  LOWER bound: any rate within the 10 points whose score (rate x utilisation) is above the lower bound's becomes the new lower bound
               ("lower bound by the next higher score"; below or above the old lower bound).  A rate within the 10 points that does not
               score higher is a failed rate (upper bound if it is above the lower bound).
  Held rate = the lower bound; it is re-read after a failed trial (CB11_BACK_TO_HELD); if its utilisation falls more than 10 points it is
  dropped (a failed rate) and the best-scoring remaining passed rate is held (3 % if none).
  Every rate tried is stored with its scores (rate_scores.csv, search.json 'tried_rates').

ARMS (3, rebuilt every decision from the current bounds L and U):
  below    (3 + L) / 2      midpoint of 3 % (or the breakeven floor, if higher) and the lower bound   (masked when L is at 3 %)
  between  (L + U) / 2      midpoint of the bounds
  above    (U + 30) / 2     midpoint of the upper bound and the 30 % limit                           (masked when U is 30 %)
FINAL MINIMUM GAP (CB14_MIN_GAP, default 0.25): once U - L <= 0.25 the search has converged and the held rate is kept ('hold_best'); it is
still re-read every block and a fall of more than 10 points reopens the search.

REWARD (CB14_REWARD, default 'gap'; user: "aim is to close the gap between the 2 bounds") = gap before - gap after the trial's reading,
  in rate points.  L 3, U 30: 5 passes -> gap 30-5 = 25, reward 27 - 25 = 2 (= 5 - 3); 9 fails -> gap 9-3 = 6, reward 21 (= 30 - 9).
  A trial below the lower bound gathers no information (user): it earns 0, or less if it widens the gap.  'move' = |dL| + |dU| (earlier).

CONTEXT (18 states) = gap band (wide >= 10, mid 2-10, narrow < 2 points) x upper bound (found / open = 30 %)
  x utilisation of the last reading (low < 50 %, mid 50-80 %, high >= 80 %).

POLICY (CB14_POLICY): 'arms' (default) = per context, untried arms first, then epsilon-greedy (CB14_EPSILON, default 0.10) on Q; update
  plain average Q += (reward - Q) / n.  'midpoint' = always the 'between' arm (plain bisection, no learning).
TRAINING: train_cb14.py runs rounds of seeds in parallel from one table and merges the counts and averages; CB14_SOURCE = a table file or a
  search.json of an earlier run; CB14_LEARN=0 freezes the table (evaluation, with CB14_EPSILON=0).

FLOOR CHOICE (CB14_FLOOR=bandit, user 2026-12-11; needs the breakeven floor on): with EVERY rate decision a second table chooses the floor
  offset BE+0 / BE+1 / BE+2 (floor = breakeven estimate + offset, rounded up to 0.5, at least 3 %; BE+1 until a breakeven exists).
  Context (12) = breakeven minus the lower bound (below 0, 0-2, 2-5, 5+ points) x utilisation band.  Reward = profit (interest + penalties
  - unpaid principal, Rs M per 100M capital) of the loans that closed in the AVERAGE-TENOR days after the decision (user: "select BE based
  on profit over the past average tenor days"); CB14_FLOOR_REWARD=loans = profit of the loans made in the decision's block.  Untried first,
  then epsilon-greedy (CB14_FLOOR_EPSILON, 0.10); plain average.  CB14_FLOOR_SOURCE loads a floor table, CB14_FLOOR_LEARN=0 freezes it.
  The rate table can stay frozen meanwhile (CB14_SOURCE = trained table, CB14_LEARN=0: the bounds work as trained).

BREAKEVEN FLOOR (user 2026-12-11; RL_BE_OFFSET, e.g. 1 = BE+1, floor on): while the floor is ABOVE the lower bound IGB lends at the floor;
  readings there are not judged and the bounds stay as they are (a pending return to the held rate or fall-back waits).  When the floor
  falls below the lower bound IGB goes back to its bounds and carries on.

Decisions every 5 days (CB11_BLOCK default 5 here).  Kept from UTS_2 (cb11.py): the opening at 3 % (ends when the score settles), the
breakeven floor (RL_BE_FLOOR / RL_BE_OFFSET), the output files.
Command line as cb11.py:  python -B rl_move\\cb14.py --capital 60 --shock 0 --days 365 --seed N --name NAME
Output: search.json / status.json 'bandit' (Q, counts, every arm decision with its reward); decisions.csv 'chosen_by' = arm_<name>.
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault('CB11_NAME', 'IGB')
os.environ.setdefault('CB11_FILE', 'cb14.py')
os.environ.setdefault('CB11_OPEN', 'score')
os.environ.setdefault('CB11_BLOCK', '5')           # user 2026-12-11: decisions (and readings) every 5 days
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cb10   # noqa: E402
import cb11   # noqa: E402  (reads the environment at import)

EPS = cb11.EPS
ARMS = ('below', 'between', 'above')


def epsilon():
    return float(os.environ.get('CB14_EPSILON', '0.10') or 0)


def final_gap():
    v = os.environ.get('CB14_MIN_GAP', '0.25')
    return 0.25 if v == '' else float(v)


def fall_points():
    v = os.environ.get('CB14_FALL_POINTS', '10')
    return 10. if v == '' else float(v)


def policy():
    v = (os.environ.get('CB14_POLICY', 'arms') or 'arms').lower()
    return v if v in ('arms', 'midpoint') else 'arms'


def reward_mode():
    v = (os.environ.get('CB14_REWARD', 'gap') or 'gap').lower()
    return v if v in ('gap', 'move') else 'gap'


def learning():
    return os.environ.get('CB14_LEARN', '1') != '0'


OFFSETS = (0., 1., 2.)


def floor_mode():
    """CB14_FLOOR: 'fixed' (default) = the floor offset is RL_BE_OFFSET as in UTS_2; 'bandit' (user 2026-12-11) = BE+0 / BE+1 / BE+2 is
    chosen by a second table with every rate decision (needs the floor on, i.e. RL_BE_FLOOR not 'none')."""
    v = (os.environ.get('CB14_FLOOR', 'fixed') or 'fixed').lower()
    return v if v in ('fixed', 'bandit') else 'fixed'


def floor_learning():
    return os.environ.get('CB14_FLOOR_LEARN', '1') != '0'


def floor_epsilon():
    return float(os.environ.get('CB14_FLOOR_EPSILON', '0.10') or 0)


def util_band(util):
    return 'none' if util is None else 'low' if util < .5 - EPS else 'mid' if util < .8 - EPS else 'high'


def floor_context(be, lower, util):
    """Breakeven minus the lower bound (below 0, 0-2, 2-5, 5 or more points) x utilisation band: 12 contexts."""
    d = be - lower
    g = 'below' if d < -EPS else '0to2' if d < 2 - EPS else '2to5' if d < 5 - EPS else '5plus'
    return f'be_minus_lower_{g}|util_{util_band(util)}'


def grid_floor(be, offset, apr_min=cb10.APR_MIN, apr_max=cb10.APR_MAX):
    """The floor breakeven_floor.estimate would give for this breakeven and offset (rounded up to 0.5; 3 % while there is no loss)."""
    if be is None or be <= 0:
        return apr_min
    capped = min(apr_max, max(apr_min, be + offset))
    return min(apr_max, max(apr_min, math.ceil((capped - 1e-9) * 2) / 2))


def loan_profit(ln):
    p = float(ln.principal)
    return float(ln.total_interest_paid) + float(ln.total_penalty_paid) - max(0., p - float(ln.total_principal_paid))


def context(lower, upper, util, apr_max=cb10.APR_MAX):
    gap = upper - lower
    g = 'wide' if gap >= 10 - EPS else 'mid' if gap >= 2 - EPS else 'narrow'
    u = 'open' if upper >= apr_max - EPS else 'found'
    b = 'none' if util is None else 'low' if util < .5 - EPS else 'mid' if util < .8 - EPS else 'high'
    return f'gap_{g}|upper_{u}|util_{b}'


def arm_rates(lower, upper, floor=0., apr_min=cb10.APR_MIN, apr_max=cb10.APR_MAX):
    """Rate of each arm for bounds lower/upper, None where masked (all None once the gap is 0.25 or less).  Pure; tested in test_cb14.py."""
    lo = max(lower, floor)
    rates = dict.fromkeys(ARMS)
    if upper - lo <= final_gap() + EPS:
        return rates
    below = (max(apr_min, floor) + lower) / 2
    rates['below'] = below if below < lower - EPS else None
    rates['between'] = (lo + upper) / 2
    above = (upper + apr_max) / 2
    rates['above'] = above if above > upper + EPS else None
    return rates


def load_table(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    b = d.get('bandit') or d.get('search', {}).get('bandit')
    if not b:
        raise SystemExit(f'CB14_SOURCE {path}: no bandit table in it')
    if list(b.get('arms', ARMS)) != list(ARMS):
        raise SystemExit(f'CB14_SOURCE {path}: arms {b.get("arms")} are not {list(ARMS)}')
    return {s: list(v) for s, v in b['q'].items()}, {s: list(v) for s, v in b['n'].items()}


class Search(cb11.Search):
    """Bounds from the 10-point utilisation fall and the next higher score; next rate = one of 3 arms chosen by a contextual bandit."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.q, self.n = {}, {}
        self.last_util = None
        self.ref3 = None                      # utilisation of the latest reading at 3 %
        self.pending = None                   # the arm decision waiting for its reading
        self.log = []
        src = os.environ.get('CB14_SOURCE', '')
        if src:
            self.q, self.n = load_table(src)
        # floor bandit (CB14_FLOOR=bandit, user 2026-12-11)
        self.fq, self.fn, self.flog, self.fopen = {}, {}, [], []
        self.me, self.day, self.be = None, None, None
        self.be_offset = 1. if floor_mode() == 'bandit' else None     # BE+1 until the first floor decision
        fsrc = os.environ.get('CB14_FLOOR_SOURCE', '')
        if fsrc:
            d = json.loads(Path(fsrc).read_text(encoding='utf-8'))
            f = d.get('floor') or d.get('search', {}).get('floor')
            if not f:
                raise SystemExit(f'CB14_FLOOR_SOURCE {fsrc}: no floor table in it')
            self.fq = {s: list(v) for s, v in f['q'].items()}
            self.fn = {s: list(v) for s, v in f['n'].items()}

    # ---- hooks called by cb11's daily process ----
    def attach(self, me):
        self.me = me

    def see_day(self, day, be, floor=None):
        """Day, breakeven estimate and the floor cb11's process applies that day (breakeven + offset, with SRS's floor fall
        RL_BE_NOLOAN_FALL / RL_BE_FALL_UTIL when set).  The floors of the last 10 days are kept to recognise floor-set rates."""
        self.day, self.be, self.cur_floor = day, be, floor
        if floor is not None:
            self.recent_floors = (getattr(self, 'recent_floors', []) + [floor])[-10:]

    # ---- floor bandit ----
    def _choose_floor(self, rng):
        """Close the running floor decision, learn from finished ones, choose BE+0/1/2 for the next block; returns the new floor."""
        for d in self.fopen:
            if d['end'] is None:
                d['end'] = self.day
        self._settle()
        if self.be is None or self.be <= 0:                 # no breakeven yet (or no loss): the floor is 3 %, nothing to choose
            self.be_offset = 1.
            return grid_floor(self.be, 1.)
        ctx = floor_context(self.be, self.lower, self.last_util)
        n, q = self.fn.setdefault(ctx, [0] * len(OFFSETS)), self.fq.setdefault(ctx, [0.] * len(OFFSETS))
        live = list(range(len(OFFSETS)))
        untried = [i for i in live if n[i] == 0]
        if untried and floor_learning():
            i = untried[int(rng.random() * len(untried)) % len(untried)]
        elif rng.random() < floor_epsilon():
            i = live[int(rng.random() * len(live)) % len(live)]
        else:
            top = max(q)
            best = [j for j in live if q[j] >= top - 1e-12]
            i = best[int(rng.random() * len(best)) % len(best)]
        self.be_offset = OFFSETS[i]
        self.fopen.append(dict(context=ctx, i=i, offset=OFFSETS[i], start=self.day, end=None, breakeven=round(self.be, 4),
                               lower=self.lower, tenor=round(self.avg_tenor(), 2)))
        return grid_floor(self.be, OFFSETS[i])

    def avg_tenor(self):
        """Average tenor (days) of the loans closed in the last 30 days (all closed loans if none), as in the breakeven estimate; 30 if none."""
        closed = [ln for ln in getattr(self.me, 'loans', []) if ln.closed and ln.closed_day is not None]
        recent = [ln for ln in closed if self.day is not None and ln.closed_day > self.day - 30]
        base = recent or closed
        return sum(float(ln.tenor_days) for ln in base) / len(base) if base else 30.

    def _settle(self):
        """Learn from finished floor decisions.  Reward in Rs M per 100M of capital (interest + penalties - unpaid principal):
        CB14_FLOOR_REWARD='tenor' (default; user 2026-12-11: "select BE based on profit over the past average tenor days") = profit of the
          loans that CLOSED in the average-tenor days after the decision, learned once that many days have passed (the tenor is fixed
          when the decision is made);
        'loans' = profit of the loans MADE in the decision's block, learned once all of them have closed.
        Decisions still waiting at the end of the run are not used."""
        if self.me is None:
            return
        cap = max(1., float(self.me.capital)) / 1e8
        by_tenor = os.environ.get('CB14_FLOOR_REWARD', 'tenor') != 'loans'
        keep = []
        for d in self.fopen:
            if by_tenor:
                if self.day is None or self.day < d['start'] + d['tenor']:
                    keep.append(d)
                    continue
                loans = [ln for ln in getattr(self.me, 'loans', []) if ln.closed and ln.closed_day is not None
                         and d['start'] < ln.closed_day <= d['start'] + d['tenor']]
            else:
                if d['end'] is None:
                    keep.append(d)
                    continue
                loans = [ln for ln in getattr(self.me, 'loans', []) if d['start'] <= ln.start_day < d['end']]
                if any(not ln.closed for ln in loans):
                    keep.append(d)
                    continue
            reward = sum(loan_profit(ln) for ln in loans) / 1e6 / cap
            if floor_learning():
                n, q = self.fn[d['context']], self.fq[d['context']]
                n[d['i']] += 1
                q[d['i']] += (reward - q[d['i']]) / n[d['i']]
            self.flog.append(dict(d, loans=len(loans), reward=round(reward, 6)))
        self.fopen = keep

    def floor_now(self):
        """Today's breakeven floor (as cb11's process computes it): breakeven + the offset in force, rounded up to 0.5; 3 % if none."""
        if os.environ.get('RL_BE_FLOOR', '') == 'none':
            return self.apr_min
        if getattr(self, 'cur_floor', None) is not None and floor_mode() != 'bandit':
            return self.cur_floor                           # the floor the process applied (with the floor fall)
        off = self.be_offset if self.be_offset is not None else float(os.environ.get('RL_BE_OFFSET', '0') or 0)
        return grid_floor(self.be, off, self.apr_min, self.apr_max)

    def judge(self, rate, util, score, smooth=None):
        f = self.floor_now()
        trial = self.pending is not None and abs(rate - self.pending['rate']) <= EPS
        set_by_floor = (not trial and rate > self.lower + EPS
                        and any(abs(rate - x) <= EPS for x in getattr(self, 'recent_floors', [])))
        if set_by_floor or (f > self.lower + EPS and abs(rate - f) <= EPS):
            # fix 2026-12-11: a rate set by the floor on an earlier day (the floor has moved since) is also not judged
            # user 2026-12-11: while the breakeven floor is above the lower bound IGB lends at the floor; that reading says nothing
            # about the bounds, so it is not judged and the bounds stay as they are
            self.last_util, self.pending = util, None
            return f'at the breakeven floor {rate:g}% (above the lower bound {self.lower:.4f}): not judged, bounds kept'
        before = self.upper - self.lower, self.lower, self.upper
        event = self._judge(rate, util, score)
        self.last_util = util
        p, self.pending = self.pending, None
        if p is not None and abs(rate - p['rate']) <= EPS:
            if reward_mode() == 'gap':
                reward = before[0] - (self.upper - self.lower)
                if p['arm'] == 'below':
                    reward = min(0., reward)      # user 2026-12-11: below the lower bound gathers no information
            else:
                reward = 0. if p['arm'] == 'below' else abs(self.lower - before[1]) + abs(self.upper - before[2])
            if p['arm'] in ARMS and learning():
                i = ARMS.index(p['arm'])
                n, q = self._row(self.n, p['context']), self._row(self.q, p['context'])
                n[i] += 1
                q[i] += (reward - q[i]) / n[i]
            self.log.append(dict(p, reward=round(reward, 6), lower_after=self.lower, upper_after=self.upper, event=event))
            event += f' | arm {p["arm"]} reward {reward:.4f}'
        return event

    def _judge(self, rate, util, score):
        held = self._held()
        is_held = held is not None and abs(rate - held['rate']) <= EPS
        if rate <= self.apr_min + EPS:                      # reading at 3 %: (new) reference, always passes
            self.ref3 = util
            self.best = [b for b in self.best if b['rate'] > self.apr_min + EPS] + [dict(rate=rate, util=util, score=score)]
            self.best.sort(key=lambda b: b['rate'])
            self.failed = [f for f in self.failed if f['rate'] > rate + EPS]
            return f'reading at 3%: reference utilisation {util * 100:.1f}%'
        if self.ref3 is None:
            return 'no reference at 3% yet: not judged'
        limit = self.ref3 * 100 - fall_points()
        util_ok = util * 100 >= limit - EPS
        ref_score = held['score'] if held else None
        if util_ok and is_held:
            held.update(util=util, score=score)
            return f'pass at the held rate (utilisation {util * 100:.0f}% >= {limit:.0f}%)'
        if util_ok and (ref_score is None or score > ref_score + 1e-12):
            self.best = [b for b in self.best if abs(b['rate'] - rate) > EPS] + [dict(rate=rate, util=util, score=score)]
            self.best.sort(key=lambda b: b['rate'])
            self.failed = [f for f in self.failed if f['rate'] > rate + EPS]
            return f'pass: new lower bound (score {score:.3f} > {ref_score or 0:.3f}, utilisation {util * 100:.0f}% >= {limit:.0f}%)'
        why = (f'utilisation {util * 100:.0f}% more than {fall_points():g} points below {self.ref3 * 100:.0f}% at 3%' if not util_ok
               else f'score {score:.3f} not above the lower bound\'s {ref_score:.3f}')
        self.probe_failed = not is_held
        if is_held:
            self.best = [b for b in self.best if b['rate'] < held['rate'] - EPS]
            self.drops += 1
            self._add_failed(held['rate'], util, score)
            new = self._held()
            self.go_to = (new['rate'], 'back_to_lower_best') if new else (self.apr_min, 'back_to_3')
            return f'fail ({why}): held rate dropped, now a failed rate; back to {self.go_to[0]:.4f}'
        self.best = [b for b in self.best if abs(b['rate'] - rate) > EPS]
        self._add_failed(rate, util, score)
        if rate < self.lower - EPS:
            return f'fail ({why}) below the lower bound: stored as a failed rate'
        return f'fail ({why}): upper bound' if abs(self.upper - rate) <= EPS else f'fail ({why}): failed rate'

    def _row(self, table, ctx):
        return table.setdefault(ctx, [0.] * len(ARMS))

    def choose(self, ctx, rates, rng):
        live = [i for i, a in enumerate(ARMS) if rates[a] is not None]
        if not live:
            return None
        if policy() == 'midpoint':
            return ARMS.index('between')
        n, q = self._row(self.n, ctx), self._row(self.q, ctx)
        untried = [i for i in live if n[i] == 0]
        if untried and learning():
            return untried[int(rng.random() * len(untried)) % len(untried)]
        if rng.random() < epsilon():
            return live[int(rng.random() * len(live)) % len(live)]
        top = max(q[i] for i in live)
        best = [i for i in live if q[i] >= top - 1e-12]
        return best[int(rng.random() * len(best)) % len(best)]

    def next_rate(self, floor, rng):
        back, self.probe_failed = self.probe_failed, False
        self.pending = None
        if floor_mode() == 'bandit':                        # user 2026-12-11: the floor choice goes with every rate decision
            floor = self._choose_floor(rng)
        if floor > self.lower + EPS:
            # user 2026-12-11: "it should keep the bounds but if BE kicks in it should use BE; when it falls below use the bounds".
            # The floor is above the lower bound: lend at the floor, keep the bounds and any pending step (return to the held rate,
            # fall-back) for when the floor falls below the lower bound again.
            self.probe_failed = back
            return floor, 'breakeven_floor_bounds_kept'
        if self.go_to:
            (rate, how), self.go_to = self.go_to, None
            return max(rate, floor), how
        lo, hi = max(self.lower, floor), self.upper
        if back and self.best and cb11.back_to_held():
            return lo, 'back_to_held'
        rates = arm_rates(self.lower, hi, floor, self.apr_min, self.apr_max)
        ctx = context(self.lower, hi, self.last_util, self.apr_max)
        i = self.choose(ctx, rates, rng)
        if i is None:
            return lo, ('floor_blocked' if floor >= hi - EPS else 'hold_best')
        arm = ARMS[i]
        self.pending = dict(arm=arm, rate=rates[arm], context=ctx, lower_before=self.lower, upper_before=hi)
        return rates[arm], f'arm_{arm}'

    def payload(self):
        p = super().payload()
        p['bandit'] = dict(arms=list(ARMS), policy=policy(), reward=reward_mode(), epsilon=epsilon(), final_gap=final_gap(),
                           fall_points=fall_points(), learn=learning(), source=os.environ.get('CB14_SOURCE', ''),
                           q=self.q, n=self.n, decisions=self.log)
        if floor_mode() == 'bandit':
            self._settle()
            p['floor'] = dict(offsets=list(OFFSETS), epsilon=floor_epsilon(), learn=floor_learning(),
                              source=os.environ.get('CB14_FLOOR_SOURCE', ''), q=self.fq, n=self.fn, decisions=self.flog,
                              unsettled=len(self.fopen))
        return p


if __name__ == '__main__':
    cb11.Search = Search      # CB11Holder builds its search from this name (only when run as a script, so importing cb14 leaves cb11 intact)
    cb11.main()

"""CB-11 (named UTS_1 in outputs, user 2026-12-09): CB-10's random search between the best rate and the lowest failed rate, judged on SCORE ONLY (user design, 2026-12-09).

Same search, bounds, retries, floor and output as CB-10 (cb10.py) but with no confidence levels; the difference is what a reading is judged on.
CB-10 failed a rate when utilisation fell more than 10 points below the highest utilisation.  CB-11 does not use utilisation to
decide anything (utilisation is still written to decisions.csv and daily.csv, for the reader):

  score = rate x utilisation at the end of the decision block (the reading CB-10 also logs)
  PASS  = score is not below the held rate's score (the score at the held rate's latest reading; CB11_MARGIN = 0, user 2026-12-09)
  FAIL  = score is below the held rate's score (with CB11_MARGIN = 0.05, more than 5 % below it)

  ONE EXCEPTION (user 2026-12-09; the target utilisation is 70 %, was 50 %): ANY rate whose utilisation is below 70 % (CB11_MIN_UTIL = 0.70) FAILS even if its score is high, and
  becomes a failed rate (an upper bound), because after a rate rise the score can stay high for days while utilisation collapses.
  The held rate too: it is dropped at once, becomes a failed rate, and the next lower best rate is held
  (or back to 3 %).  The first reading of a search (no best rate yet) always passes.

NO CONFIDENCE LEVELS (user 2026-12-09): only the rates are stored (the old best rates below the held rate, and the failed rates), each with
its latest utilisation and score.
  PASS at the held rate -> its score is updated (the next reading is compared with it).
  PASS above it         -> the rate is the new held rate; the old best rates below it are kept; a rate that is a failed rate (a bound) is
                           removed when it passes.  With CB11_MARGIN = 0 a pass above the held rate always means a higher score.
  FAIL above the held rate -> a failed rate (upper bound).
  FAIL at the held rate    -> the held rate is dropped AT ONCE (it becomes a failed rate) and the previous (old) best rate is held;
                           none left: back to 3 %.
START (user 2026-12-09): hold 3 % until a full reading shows utilisation at or above the target (70 %); that reading is the first trial
(the first best rate) and the search starts at once (about day 5-6).  CB11_OPEN=none starts at the first reading (it jumped to 20 % while
the book was still filling: 2.76M), CB11_OPEN=score waits until the score settles.  The utilisation floor only applies once utilisation
has reached the target once.

BISECTION (user 2026-12-09): instead of a random draw, the next rate is the MIDPOINT of the lower bound (held rate, or the floor if higher) and
the upper bound (closest failed rate; 30 % if none): 3 and 30 give 16.5, then if 16.5 fails 9.75, and so on (CB11_SEARCH=random brings back
the random draw from the lower 40 % of the gap).  The probe rule and the 10 % retry are unchanged.

PROBE RULE (user 2026-12-09): when the lower and upper bound are within 0.2 of each other (CB11_PROBE_GAP, default 0.2; 0 = off), CB-11 tries the
upper bound.  If it passes it becomes the new best (lower) rate and the next failed rate is the upper bound: if that is also within
0.2 it is tried next, else the normal draws resume.  If it fails, the next decision goes back to the held rate ('back_to_held'), then
the upper bound is tried again, and so on.  This replaces the 10 % retry while the bounds are that close.
Otherwise (bounds further apart): with chance CB10_RETRY (0.10) the closest failed rate; else random, any fraction, from the LOWER part of the gap (user
2026-12-09): uniform between the held rate (or the floor) and CB11_DRAW_FRAC = 40 % of the way to the closest failed rate (30 % if
none), so a draw is not close to a rate that just failed; hold when the gap is below CB10_MIN_GAP (0.05).  Floor: CB-9's breakeven floor, as in CB-10.
Decisions every 2 days (CB11_BLOCK, default 2).  The opening at 3 % waits until the SCORE settles (two full readings within 0.06,
which is 2 utilisation points at 3 %), not utilisation.

Note on the rule: a reading below the held rate's last score fails, so the held rate is dropped by its first lower reading (a few hundredths
of score are enough).  CB11_MARGIN > 0 makes the test less noisy.
Stored (user 2026-12-09: the score of each rate tried): rate_scores.csv has one row per full reading (rate, reading number, day, score,
utilisation), sorted by rate; search.json 'tried_rates' has, for each rate tried, its readings, last, best and mean score.
Command line as cb10.py (--block, --source, --epsilon and --coverage-min are accepted and ignored).
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

import train_rl_move as base
import breakeven_floor
import cb10

HERE = Path(__file__).resolve().parent
NAME = os.environ.get('CB11_NAME', 'UTS_1')      # cb12.py (UTS_2) sets CB11_NAME before importing this file
NAME_FILE = os.environ.get('CB11_FILE', 'cb11.py')
# the learner id written to run_config.json, status.json, search files and the console (user 2026-12-09)
APR_MIN, APR_MAX = cb10.APR_MIN, cb10.APR_MAX
BLOCK = int(os.environ.get('CB11_BLOCK', '2') or 2)   # days between decisions (separate from CB10_BLOCK on purpose)
SETTLE_SCORE = 0.06        # opening: two full readings with scores within this much = settled (2 utilisation points at 3 %)
EPS = cb10.EPS


def margin():
    """Fraction below the held rate's score that still passes (CB11_MARGIN, default 0: any lower score fails)."""
    return float(os.environ.get('CB11_MARGIN', '0') or 0)


def held_tol():
    """ADDED 2026-12-10 (user): tolerance for the HELD rate only (CB11_HELD_TOL, default 0 = off, finished runs unchanged).
    A reading at the held rate fails only if its score (= its utilisation, the rate being the same) is more than this fraction below the
    held rate's latest score, e.g. 0.10: utilisation must fall more than 10 % below the reference.  Trials at other rates are judged as
    before (CB11_MARGIN), and the 50 % utilisation rule still applies.  Reason: with small capital one loan is ~9 % of capital, utilisation
    rises in jumps and drifts down between loans, and the held rate failed against its own previous reading (downward ratchet, Stage 1d)."""
    return float(os.environ.get('CB11_HELD_TOL', '0') or 0)


def held_smooth():
    """ADDED 2026-12-10 (user): days of utilisation averaged when the HELD rate is judged (CB11_HELD_SMOOTH, default 0 = off).
    With N > 0 a reading at the held rate is judged on the mean utilisation of the last N days, compared with the same N-day mean stored
    at the held rate's reference reading (the rate being the same, this is the score test); the tolerance CB11_HELD_TOL still applies.
    Trials at other rates and the 50 % rule use the block's own reading as before.  Reason: with short tenors utilisation swings ~12 %
    in a ~10-day cycle between loans, so a single 2-day reading of the held rate depends on where in the cycle it falls (Stage 1d)."""
    return int(float(os.environ.get('CB11_HELD_SMOOTH', '0') or 0))


def draw_fraction():
    """Share of the gap (from the lower bound up) the random draw is taken from (CB11_DRAW_FRAC, default 0.40; 1 = whole gap as CB-10)."""
    v = os.environ.get('CB11_DRAW_FRAC', '0.40')
    return 0.40 if v == '' else float(v)


def probe_gap():
    """Bounds this close or closer: probe the upper bound (CB11_PROBE_GAP, default 0.2; user 2026-12-09: 0.2, briefly 0.1; 0 = off)."""
    v = os.environ.get('CB11_PROBE_GAP', '0.2')
    return 0.2 if v == '' else float(v)


def search_mode():
    """How the next rate is chosen between the bounds (CB11_SEARCH): 'bisect' (default; user 2026-12-09) = the midpoint of the lower and the
    upper bound; 'golden' (user 2026-12-09) = the golden-section point, 0.382 of the way from the lower to the upper bound
    (lower + (1 - 1/phi) x gap, so 3 and 30 give 13.3); 'random' = a random draw from the lower CB11_DRAW_FRAC (40 %) of the gap."""
    v = (os.environ.get('CB11_SEARCH', 'bisect') or 'bisect').lower()
    return v if v in ('bisect', 'golden', 'random') else 'bisect'


GOLDEN = float(os.environ.get('CB11_GOLDEN', '') or (3 - 5 ** 0.5) / 2)          # 0.381966: the lower golden-section point of an interval (CB11_GOLDEN overrides it; ADDED 2026-12-18 for the sensitivity test, same default)


def score_mode():
    """What a reading is judged on (CB11_SCORE): 'plain' (default) = rate x utilisation; 'margin' (UTS_3, user 2026-12-09) = (rate - breakeven) x
    utilisation, with the lender's own breakeven estimate of the day (plain while there is no estimate)."""
    v = (os.environ.get('CB11_SCORE', 'plain') or 'plain').lower()
    return v if v in ('plain', 'margin') else 'plain'


def open_mode():
    """How the opening at 3 % ends (CB11_OPEN): 'util' (default; user 2026-12-09) = hold 3 % until a full reading shows utilisation at
    or above the target (70 %), that reading is the first trial; 'none' = the first reading is the first trial (the search starts at
    once; tried 2026-12-09, it jumped to 20 % while the book was still filling); 'score' = wait until the score settles (old)."""
    v = (os.environ.get('CB11_OPEN', 'util') or 'util').lower()
    return v if v in ('util', 'none', 'score') else 'util'


def open_rate():
    """CB11_OPEN_RATE (default 3 = the usual opening at 3 %; user 2026-12-10: "when it starts it should check util > or < 50: if less than
    50 do golden section between 3 and 9, else 9 and 30"): the opening rate.  Above 3 % the opening is held until it ends as set by
    CB11_OPEN (the score tolerance scaled to the rate, i.e. the same 2 utilisation points); then if utilisation is below CB11_OPEN_SPLIT
    (default 0.50) the opening rate is stored as a FAILED rate (upper bound) and the search runs between 3 % and it, else it is the
    first held rate and the search runs between it and 30 %."""
    v = os.environ.get('CB11_OPEN_RATE', '')
    return float(v) if v else APR_MIN


def open_split():
    v = os.environ.get('CB11_OPEN_SPLIT', '')
    return float(v) if v else 0.50


def open_zero_wait():
    """CB11_OPEN_ZERO_WAIT (default 20 days; user 2026-12-10, first 10, then "if it is 0 by day 20 it should use the rule of below 50"):
    an opening above 3 % does not settle while utilisation is 0 (the 50 % check needs a book that has started to fill); if it is
    still 0 at this day the opening ends and the below-50 % rule applies (search 3 % - opening rate).  The open9w_ test runs used 10."""
    v = os.environ.get('CB11_OPEN_ZERO_WAIT', '')
    return int(v) if v else 20


def min_util():
    """Target utilisation (CB11_MIN_UTIL, default 0.70; user 2026-12-09, was 0.50): a reading below it fails even if its score is high."""
    v = os.environ.get('CB11_MIN_UTIL', '0.70')
    return 0.70 if v == '' else float(v)


def noloan_fall():
    """RL_BE_NOLOAN_FALL (default 0 = off; user 2026-12-10: "if no loans made breakeven should fall by 0.5 every 2 days"): points the
    breakeven used for the FLOOR falls for every 2 days in a row in which the lender makes no new loan (the breakeven estimate itself,
    e.g. for the UTS_3 margin score, is not changed).  The cut holds while loans are being made and is
    cleared once 30 more loans have closed since the fall began (user: "till it starts getting loans, if 30 loans available calculate
    breakeven"); the usual estimate (all closed loans, weighted by the average-tenor half-life) then replaces it.  Added because in the heavy-loss swap
    cells the estimate froze: with no new loans nothing closes, the estimate cannot change and the floor held the rate all year."""
    return float(os.environ.get('RL_BE_NOLOAN_FALL', '0') or 0)


def fall_min_util():
    """RL_BE_FALL_UTIL (user 2026-12-10: "breakeven floor reduced by 0.5 till util is around 5-10, min 5 and max 10"): "LO,HI" (e.g.
    "0.05,0.10") or one value LO.  The floor's breakeven falls by RL_BE_NOLOAN_FALL for every 2 days in a row with utilisation below
    LO, holds between LO and HI, and comes back up by the same step for every 2 days in a row above HI (never above the estimate's own
    floor), instead of the no-new-loan trigger.  Unset = the no-new-loan trigger.  Returns (LO, HI or None) or None."""
    v = os.environ.get('RL_BE_FALL_UTIL', '')
    if not v:
        return None
    parts = [float(x) for x in v.split(',')]
    return parts[0], (parts[1] if len(parts) > 1 else None)


class NoLoanFall:
    """State of the no-loan fall of the breakeven (see noloan_fall and fall_min_util)."""

    NEW_CLOSED = 30                                         # the same minimum as the estimate itself

    def __init__(self, step, band=None):
        self.step = step
        self.min_util, self.max_util = band if band else (None, None)
        self.cut, self.quiet, self.n_made, self.start_closed, self.high = 0., 0, None, None, 0

    def apply(self, info, n_made, offset, apr_min, apr_max, util=None, min_util=None):
        """Update with today's count of loans made (and utilisation) and the day's estimate; return it with the cut applied to the floor.
        min_util, if given, is today's minimum utilisation (RL_BE_GAP_MINUTIL) in place of the fixed one."""
        if self.cut > 0 and info['n_closed'] - self.start_closed >= self.NEW_CLOSED:
            self.cut, self.start_closed = 0., None          # 30 new closed loans: the estimate from the loans takes over
        mu = min_util if min_util is not None else self.min_util
        if mu is not None:
            low = util is not None and util < mu - 1e-9
        else:
            low = self.n_made is not None and n_made <= self.n_made
        if not low:
            self.quiet = 0                                  # loans made / utilisation at the minimum: the cut stops growing (it is kept)
        else:
            self.quiet += 1
            if self.quiet % 2 == 0 and info.get('breakeven'):
                if self.cut == 0:
                    self.start_closed = info['n_closed']
                self.cut += self.step
        if self.max_util is not None and self.cut > 0 and util is not None and util > self.max_util + 1e-9:
            self.high += 1                                  # above the band: the floor comes back up, one step per 2 days
            if self.high % 2 == 0:
                self.cut = max(0., self.cut - self.step)
        else:
            self.high = 0
        self.n_made = n_made
        # only the FLOOR moves (user 2026-12-10: "this applies only to breakeven floor"); 'breakeven' stays the estimate from the loans
        raw = info.get('breakeven')
        out = dict(info, be_cut=self.cut, floor_breakeven='' if raw is None else max(0., raw - self.cut))
        if raw is None or self.cut <= 0:
            return out
        be = max(0., raw - self.cut)
        active = be > 0
        raw_floor = max(apr_min, be + offset) if active else apr_min
        out.update(floor_active=active, above_apr_max=raw_floor > apr_max + 1e-9,
                   grid_floor=min(apr_max, max(apr_min, math.ceil((min(apr_max, raw_floor) - 1e-9) * 2) / 2)))
        return out


def gap_offset_on():
    """RL_BE_GAP_OFFSET (default 0 = off; user 2026-12-10): 1 = the floor's offset above the breakeven depends on how far UTS's best
    (held) rate is BELOW the breakeven estimate: gap = breakeven - best rate; gap < 2 -> BE+0, 2-5 -> BE+1, 5-10 -> BE+2,
    10 or more -> BE+3; breakeven BELOW the best rate -> no floor that day (user: "if BE < UTS nothing happens").  Replaces RL_BE_OFFSET.  Used with RL_BE_NOLOAN_FALL=0.5 and RL_BE_FALL_UTIL=0.02 ("always keep min util 2 %")."""
    return os.environ.get('RL_BE_GAP_OFFSET', '0') == '1'


def gap_minutil_on():
    """RL_BE_GAP_MINUTIL (default 0 = off; user 2026-12-10: "when diff is less than 2 use BE, min util 10; > 2 min util 5"): with
    RL_BE_GAP_OFFSET=1, the minimum utilisation of the floor fall depends on the gap breakeven - UTS best rate: gap < 2 (a breakeven
    below the best rate included: the floor stays at BE, it is not switched off) -> 10 %; gap 2 or more -> 5 %.  The floor falls by
    RL_BE_NOLOAN_FALL (default 0.5) per 2 days below the minimum."""
    return os.environ.get('RL_BE_GAP_MINUTIL', '0') == '1'


def gap_min_util(breakeven, best_rate):
    """Minimum utilisation for RL_BE_GAP_MINUTIL: 10 % when the gap is below 2, else 5 % (None before a breakeven exists)."""
    if breakeven is None or best_rate is None:
        return None
    return 0.10 if breakeven - best_rate < 2 else 0.05


def gap_offset(breakeven, best_rate):
    """Offset of the floor above the breakeven from the gap breakeven - UTS best rate (see gap_offset_on)."""
    if breakeven is None or best_rate is None:
        return 0.
    gap = breakeven - best_rate
    return 3. if gap >= 10 else 2. if gap >= 5 else 1. if gap >= 2 else 0.


def strict_util():
    """CB11_STRICT_UTIL (default 0; user 2026-12-10: "I want to implement the 50 percent strict rule"): 1 = a reading below the target
    utilisation always fails, from the first judged reading, without waiting for the book to reach the target once (self.warm).
    Added after Stage 1d, where UTS_2 made no loans in 144 of 360 runs: at 3 % it got no loans (utilisation 0, never warm), the trial
    at 13.3 % also scored 0, 0 is not below 0, so the trial passed and was proposed again for the whole year."""
    return os.environ.get('CB11_STRICT_UTIL', '0') == '1'


def back_to_held():
    """CB11_BACK_TO_HELD (default 1; user 2026-12-09): after any failed trial, return to the held rate before the next move."""
    return os.environ.get('CB11_BACK_TO_HELD', '1') != '0'


class Search(cb10.Search):
    """CB-10's search with the score-only test.  Pure logic, tested in test_cb11.py."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tried = {}                       # user 2026-12-09: the score of every rate tried: rate (6 decimals) -> its readings
        self.probe_failed = False             # the closest failed rate (the upper bound) was just tried again and failed
        self.probes = 0
        self.fresh = False                    # the next reading is the first at a rate held after a drop: it sets the reference score
        self.warm = False                    # the book has reached the target utilisation once: only then does the utilisation floor apply
                                              # (while it is still filling at the start, 3 % opens at about 10 % and rises over a week)

    def record(self, rate, util, score, day=None):
        """Store a full reading: every rate tried keeps all its scores (and utilisations, for the reader)."""
        t = self.tried.setdefault(round(rate, 6), dict(rate=round(rate, 6), n=0, scores=[], utils=[], days=[]))
        t['n'] += 1
        t['scores'].append(round(score, 6))
        t['utils'].append(round(util, 6))
        t['days'].append(day)

    def payload(self):
        p = super().payload()
        p['probes'] = self.probes
        p['tried_rates'] = [dict(rate=t['rate'], n=t['n'], last_score=t['scores'][-1], best_score=max(t['scores']),
                                 mean_score=round(sum(t['scores']) / t['n'], 6), scores=t['scores'], days=t['days'])
                            for _, t in sorted(self.tried.items())]
        return p

    # the held rate is the BEST-SCORING rate in the list of best rates (user 2026-12-09), not the highest rate
    def _held(self):
        return max(self.best, key=lambda b: (b['score'], b['rate'])) if self.best else None

    @property
    def lower(self):
        h = self._held()
        return h['rate'] if h else self.apr_min

    @property
    def best_rate(self):
        h = self._held()
        return h['rate'] if h else None

    @property
    def best_score(self):
        h = self._held()
        return h['score'] if h else None

    def _upper_entry(self):
        """The closest failed rate ABOVE the held rate (the upper bound), or None."""
        lo = self.lower
        return next((f for f in self.failed if f['rate'] > lo + EPS), None)

    @property
    def upper(self):
        e = self._upper_entry()
        return e['rate'] if e else self.apr_max

    def judge(self, rate, util, score, smooth=None):
        """Judge the full reading at `rate` (score = rate x utilisation; util is only stored); returns what happened.
        smooth: mean utilisation of the last CB11_HELD_SMOOTH days (None when off); used only to judge the held rate."""
        held = self._held()
        ref = held['score'] if held else None
        is_held = held is not None and abs(rate - held['rate']) <= EPS
        fresh, self.fresh = self.fresh, False
        fresh = fresh and is_held        # user 2026-12-09: first reading at the rate held after a drop is its new reference, not compared with its old stored score
        up = self._upper_entry()
        is_upper = up is not None and abs(rate - up['rate']) <= EPS
        if util * 100 >= min_util() * 100 - EPS:
            self.warm = True
        low_util = ref is not None and (self.warm or strict_util()) and util * 100 < min_util() * 100 - EPS
        tol = max(margin(), held_tol()) if is_held else margin()          # CB11_HELD_TOL (2026-12-10): wider tolerance at the held rate only
        if is_held and smooth is not None and held.get('smooth') is not None:
            ok = smooth >= held['smooth'] * (1 - tol) - 1e-12              # CB11_HELD_SMOOTH (2026-12-10): N-day mean vs N-day mean
        else:
            ok = ref is not None and score >= ref * (1 - tol) - EPS
        if not low_util and (ref is None or fresh or ok):
            events = []
            if fresh:
                events.append('first reading after the fall-back: becomes the new reference score')
            if is_upper:
                self.failed.remove(up)
                self.retries_passed += 1
                events.append('retried failed rate passed: no longer an upper bound')
            if is_held:
                held['score'], held['util'] = score, util                # the held rate's latest score is what the next reading is compared with
                held['best_score'] = max(held.get('best_score', score), score)
                if smooth is not None:
                    held['smooth'] = smooth                              # the N-day mean the next held reading is compared with
                events.append('pass at the held rate')
            elif ref is None or score > ref + 1e-12:                     # a higher score than the held rate's: the new held rate
                self.best = [b for b in self.best if abs(b['rate'] - rate) > EPS] + [dict(rate=rate, util=util, score=score, best_score=score,
                                                                                          smooth=smooth)]
                self.best.sort(key=lambda b: b['rate'])                  # the old rates are kept
                self.failed = [f for f in self.failed if f['rate'] > rate + EPS]
                events.append('pass: new best rate')
            else:
                events.append('pass')
            return ' | '.join(events)
        # user 2026-12-09: after ANY failed trial above the held rate, the next decision returns to the held rate (CB11_BACK_TO_HELD=0: only
        # after a failed probe of the upper bound, the earlier behaviour)
        self.probe_failed = (not is_held) if back_to_held() else is_upper
        why = f'utilisation {util * 100:.0f}% below {min_util() * 100:.0f}%' if low_util else None
        if is_held:                                                      # no confidence levels: dropped at once, the best-scoring old rate is held
            return (f'fail ({why}): ' if why else 'fail: ') + 'held rate dropped at once (now a failed rate); ' + self._drop_held(util, score)
        if held is not None and rate < held['rate'] - EPS:
            return 'fail below the held rate (not stored as a failed rate)'
        self._add_failed(rate, util, score)
        up = self._upper_entry()
        return (f'fail ({why}): ' if why else 'fail: ') + ('failed rate (upper bound)' if up and abs(up['rate'] - rate) <= EPS
                                                          else 'failed rate above the closest')

    def _add_failed(self, rate, util, score):
        """The rate failed: it is stored as a failed rate (its latest utilisation and score kept); no confidence levels."""
        same = next((f for f in self.failed if abs(f['rate'] - rate) <= EPS), None)
        if same:
            same.update(util=util, score=score)
        else:
            self.failed.append(dict(rate=rate, util=util, score=score))
            self.failed.sort(key=lambda f: f['rate'])

    def next_rate(self, floor, rng):
        """Go to the next best-scoring rate after a drop; probe the upper bound when it is within the probe gap; else the 10 % retry; else
        a bisection (or a random draw from the lower part of the gap) between the held rate (or the floor) and the upper bound."""
        back, self.probe_failed = self.probe_failed, False
        if self.go_to:
            (rate, how), self.go_to = self.go_to, None
            return max(rate, floor), how
        lo, hi = max(self.lower, floor), self.upper
        has_up = self._upper_entry() is not None
        if back and self.best and back_to_held():
            return lo, 'back_to_held'          # a trial failed: read the held rate again, then make the next move
        if has_up and hi > floor + EPS and hi - lo <= probe_gap() + EPS:
            # user 2026-12-09: bounds within 0.2 of each other: try the upper bound; if it wins it is the new lower bound and the
            # next upper bound is tried; if it fails go back to the held rate for one decision, then try the upper bound again
            if back:
                return lo, 'back_to_held'
            self.probes += 1
            return hi, 'probe_upper'
        if has_up and hi > floor + EPS and rng.random() < cb10.retry_chance():
            self.retries += 1
            return hi, 'retry_closest_failed'
        if hi - lo < cb10.min_gap():
            return lo, ('floor_blocked' if floor >= hi - EPS else 'hold_best')
        if search_mode() == 'bisect':                   # user 2026-12-09: bisection between the lower and the upper bound
            return (lo + hi) / 2, 'bisect'
        if search_mode() == 'golden':                   # user 2026-12-09: golden-section point (0.382 of the gap) instead of the midpoint
            return lo + GOLDEN * (hi - lo), 'golden'
        return rng.uniform(lo, lo + draw_fraction() * (hi - lo)), 'random'

    def _drop_held(self, util, score):
        """The held rate becomes a failed rate (upper bound), and so does every higher best rate (they are removed); the best-scoring
        of the remaining old rates is held, or back to 3 % if none is left."""
        h = self._held()
        self.best = [b for b in self.best if b['rate'] < h['rate'] - EPS]
        self.drops += 1
        self._add_failed(h['rate'], util, score)
        new = self._held()
        if new:
            self.fresh = True
            self.go_to = (new['rate'], 'back_to_lower_best')
            return f'next lower best rate {new["rate"]:.4f} held (the best-scoring old rate)'
        self.go_to = (self.apr_min, 'back_to_3')
        self.restarts += 1
        return 'no best rate left: back to 3%'


class CB11Holder(cb10.CB10Holder):
    learner_id = NAME

    def __init__(self, config):
        super().__init__(config)
        self.search = Search()

    def save(self, path):
        Path(path).write_text(json.dumps(dict(learner_id=NAME, config=self.config, episodes_done=self.episodes_done,
                                              search=self.search.payload()), indent=1), encoding='utf-8')


def make_process(table, args, mode, episode, epsilon, decisions, daily):
    S = table.search

    def state_of():
        return f'lower{S.lower:.4f}|upper{S.upper:.4f}'

    def process(env, financiers, borrowers, days, seed):
        me = next(f for f in financiers if f.name == base.LENDER)
        if hasattr(S, 'attach'):                       # ADDED 2026-12-11 for IGB (cb14.py) floor bandit; no-op for cb11/cb12
            S.attach(me)
        rng = random.Random(f'cb11|{seed}|{episode}')     # own generator: the market's random numbers are untouched
        n_read, previous, settled, pending, floors = 0, None, False, None, []
        offset = float(os.environ.get('RL_BE_OFFSET', '0') or 0)
        fall = NoLoanFall(noloan_fall(), fall_min_util()) if noloan_fall() > 0 else None
        start = open_rate()
        me.base_apr = start
        try:
            while True:
                yield env.timeout(1)
                day = int(env.now)
                if day >= days:
                    return
                rate = float(me.base_apr)
                util = min(1., max(0., 1 - me.wallet / max(1., me.capital)))
                if os.environ.get('RL_BE_FLOOR', '') == 'none':
                    info = dict(n_closed=0, n_recent=0, half_life_days=None, breakeven=None, grid_floor=args.apr_min,
                                floor_active=False, above_apr_max=False)
                    if score_mode() == 'margin':     # user 2026-12-09: no floor on the rate, but UTS_3 still needs the breakeven for its score
                        est = breakeven_floor.estimate(me, day, 0., args.apr_min, args.apr_max)
                        info.update(n_closed=est['n_closed'], n_recent=est['n_recent'], half_life_days=est['half_life_days'],
                                    breakeven=est['breakeven'])
                else:
                    used, mu = offset, None
                    if getattr(S, 'be_offset', None) is not None:   # ADDED 2026-12-11: IGB chooses BE+0/1/2 with each decision
                        used = S.be_offset
                    if gap_offset_on():                     # offset from the gap breakeven - UTS best rate (user 2026-12-10)
                        be0 = breakeven_floor.estimate(me, day, 0., args.apr_min, args.apr_max)['breakeven']
                        used = gap_offset(be0, S.lower)
                        if gap_minutil_on():
                            mu = gap_min_util(be0, S.lower)
                            if fall is None:
                                fall = NoLoanFall(noloan_fall() or 0.5, (0.10, None))
                    info = breakeven_floor.estimate(me, day, used, args.apr_min, args.apr_max)
                    if fall is not None:
                        info = fall.apply(info, len(getattr(me, 'loans', [])), used, args.apr_min, args.apr_max, util, mu)
                    if gap_offset_on():                     # every row gets the same columns (breakeven.csv takes them from row 1)
                        info['offset_used'] = used
                        info['min_util_used'] = '' if mu is None else mu
                        # "if BE < UTS nothing happens" (user 2026-12-10): breakeven below UTS's best rate -> no floor that day
                        # (not with RL_BE_GAP_MINUTIL: there "less than 2" includes it and the floor stays at BE)
                        if (not gap_minutil_on() and info.get('breakeven') is not None
                                and info['breakeven'] < S.lower - 1e-9):
                            info.update(grid_floor=args.apr_min, floor_active=False, above_apr_max=False, offset_used='off')
                if hasattr(S, 'see_day'):                       # ADDED 2026-12-11: IGB floor bandit needs the day and the breakeven
                    S.see_day(day, info.get('breakeven'), float(info['grid_floor']))   # the floor as applied (floor fall included)
                plain = rate * util
                # UTS_3 (CB11_SCORE=margin, user 2026-12-09): the judged score is (rate - breakeven) x utilisation, the breakeven being the
                # lender's own estimate of the day (no offset); before the estimate exists (fewer than 30 closed loans) it is the plain score
                be = info.get('breakeven')
                score = (rate - be) * util if (score_mode() == 'margin' and be is not None) else plain
                daily.append(dict(mode=mode, episode=episode, seed=seed, day=day, rate=rate, utilisation=util, score=score, plain_score=plain,
                                  breakeven='' if be is None else be))
                floor = float(info['grid_floor'])
                floors.append(dict(day=day, rate_in_force=rate, **info, forced_rate=''))
                override = rate < floor - 1e-9
                n_read += 1
                if n_read < BLOCK and not override:
                    continue
                full, n_read = n_read >= BLOCK, 0
                reading = dict(rate=rate, util=util, score=score, days=BLOCK if full else 0)
                smooth = None
                if held_smooth() > 0:                        # CB11_HELD_SMOOTH (2026-12-10): mean utilisation of the last N days
                    recent = [d['utilisation'] for d in daily[-held_smooth():] if d['episode'] == episode]
                    smooth = sum(recent) / len(recent) if recent else util
                if full:
                    S.record(rate, util, score, day)         # every full reading's rate and score is kept
                if pending is not None:                      # close the decision that set this rate
                    event = S.judge(rate, util, score, smooth) if full else 'cut short by a floor rise (not judged)'
                    pending.update(rate_after=rate, util_after=util, score_after=score,
                                   days_at_rate_after=day - pending['decision_day'],
                                   reward=score - pending['score_before'], next_state=f'{state_of()}|{event}',
                                   q_before='', q_after='', visits=0)
                    decisions.append(pending)
                    pending = None
                elif not settled:                            # opening at 3 %: wait for the target utilisation (CB11_OPEN)
                    open_how = open_mode()
                    if override or open_how == 'none':
                        settled = True
                        S.judge(rate, util, score, smooth)
                    elif open_how == 'util' and (not full or util * 100 < min_util() * 100 - EPS):
                        previous = reading
                        continue
                    elif open_how == 'score' and (previous is None or not full
                                                  or abs(previous['score'] - score) > SETTLE_SCORE * max(1., rate / APR_MIN)
                                                  # opening above 3 %: an empty book has not settled (user 2026-12-10); after
                                                  # CB11_OPEN_ZERO_WAIT days (20) at 0 % it ends anyway (0 % is below 50 %: search 3 %-open)
                                                  or (start > APR_MIN + EPS and util <= 1e-9 and day < open_zero_wait())):
                        previous = reading
                        continue
                    elif start > APR_MIN + EPS and util * 100 < open_split() * 100 - EPS:
                        settled = True                       # opening above 3 % with low utilisation: it is the upper bound,
                        S._add_failed(rate, util, score)     # the search runs between 3 % and it (user 2026-12-10)
                        print(f'{NAME} opening done day {day} at {rate:g}% (utilisation {util * 100:.0f}%): '
                              f'below {open_split() * 100:.0f}%, search 3-{rate:g}%', flush=True)
                    else:
                        settled = True
                        S.judge(rate, util, score, smooth)
                        print(f'{NAME} opening done day {day} at {rate:g}% (utilisation {util * 100:.0f}%)', flush=True)
                if day + BLOCK >= days and not override:
                    continue                                 # no decision whose reading would fall after the end
                if override:
                    target, how = floor, 'breakeven_floor_override'
                    floors[-1]['forced_rate'] = target
                else:
                    target, how = S.next_rate(floor, rng)
                me.base_apr = target
                pending = dict(mode=mode, episode=episode, seed=seed, decision_day=day, state=state_of(), move=target - rate,
                               chosen_by=how, rate_before=rate, util_before=util, score_before=score)
                previous = reading
        finally:
            if floors:
                base.append_rows(args.folder / 'breakeven.csv', list(floors[0]), floors)
            (args.folder / 'search.json').write_text(json.dumps(S.payload(), indent=1), encoding='utf-8')
            if os.environ.get('CB11_LOAN_LOG', '0') == '1':  # ADDED 2026-12-10: every loan of the learner (issue, close, rate, profit)
                lrows = []
                for ln in getattr(me, 'loans', []):
                    p = float(ln.principal)
                    unpaid = max(0., p - float(ln.total_principal_paid)) if ln.closed else ''
                    lrows.append(dict(start_day=ln.start_day, tenor_days=ln.tenor_days, closed=bool(ln.closed),
                                      closed_day='' if ln.closed_day is None else ln.closed_day, apr=float(ln.apr), principal=p,
                                      interest=float(ln.total_interest_paid), penalty=float(ln.total_penalty_paid), unpaid=unpaid,
                                      profit='' if not ln.closed else float(ln.total_interest_paid) + float(ln.total_penalty_paid) - unpaid))
                if lrows:
                    base.append_rows(args.folder / 'loans.csv', list(lrows[0]), lrows)
            rows = [dict(rate=t['rate'], reading=i + 1, day=t['days'][i], score=t['scores'][i], utilisation=t['utils'][i])
                    for t in S.tried.values() for i in range(t['n'])]
            if rows:
                rows.sort(key=lambda r: (r['rate'], r['reading']))
                base.append_rows(args.folder / 'rate_scores.csv', list(rows[0]), rows)     # score of each rate tried
    return process


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--capital', type=float, default=10.)
    p.add_argument('--shock', type=float, default=0.)
    p.add_argument('--days', type=int, default=365)
    p.add_argument('--seed', type=int, default=789)
    p.add_argument('--block', type=int, default=None, help='ignored: CB-11 decides every CB11_BLOCK days (default 2)')
    p.add_argument('--market', default='constant', choices=['constant', '1e'])
    p.add_argument('--type-model', default=None)
    p.add_argument('--fixed-rates', nargs='*', default=None)
    p.add_argument('--env', action='append', default=None)
    p.add_argument('--name', default=f'{NAME.lower()}_c10_sh0_s789')
    p.add_argument('--source', type=Path, help='ignored (CB-11 has no table)')
    p.add_argument('--epsilon', type=float, default=0., help='ignored')
    p.add_argument('--coverage-min', type=int, default=0, help='ignored')
    p.add_argument('--dry-run', action='store_true')
    o = p.parse_args()
    if BLOCK < 1:
        p.error('CB11_BLOCK must be 1 day or more')
    if not 0 <= margin() < 1:
        p.error('CB11_MARGIN must be from 0 up to (not including) 1')
    if held_smooth() < 0:
        p.error('CB11_HELD_SMOOTH must be 0 (off) or a number of days')
    if not 0 <= held_tol() < 1:
        p.error('CB11_HELD_TOL must be from 0 up to (not including) 1')
    if not 0 < draw_fraction() <= 1:
        p.error('CB11_DRAW_FRAC must be above 0 and at most 1')
    if o.days < 20 or not math.isfinite(o.capital) or o.capital <= 0 or not math.isfinite(o.shock) or o.shock < 0:
        p.error('Require days>=20, positive capital, nonnegative shock')
    folder = (HERE / 'results' / o.name).resolve()
    if folder.parent != (HERE / 'results').resolve():
        p.error('Use a separate direct results folder')
    config = dict(learner_id=NAME, source_file=NAME_FILE, rule=__doc__.split('\n\n')[0], apr_min=APR_MIN, apr_max=APR_MAX, block=BLOCK,
                  judged_on=('(rate - breakeven) x utilisation' if score_mode() == 'margin' else 'score (rate x utilisation)') + ' plus a utilisation floor',
                  score_mode=score_mode(),
                  fail_rule='score below the held rate\'s latest score (margin CB11_MARGIN), or utilisation below min_util',
                  margin=margin(), held_tol=held_tol(), held_smooth=held_smooth(), min_util=min_util(), strict_util=strict_util(), be_noloan_fall=noloan_fall(), be_fall_util=fall_min_util(), be_gap_offset=gap_offset_on(), be_gap_minutil=gap_minutil_on(), open_rate=open_rate(), open_split=open_split(), open_zero_wait=open_zero_wait(), draw_fraction=draw_fraction(), probe_gap=probe_gap(), open=open_mode(), search=search_mode(),
                  settle_score=SETTLE_SCORE, min_gap=cb10.min_gap(), retry_chance=cb10.retry_chance(),
                  confidence_levels='none (user 2026-12-09): only old best rates and failed rates are stored',
                  held_rate_fails='the held rate is dropped at once and becomes a failed rate; the previous best rate is held; '
                                  'none left: back to 3%',
                  be_offset=os.environ.get('RL_BE_OFFSET', '0'), capital_m=o.capital, shock=o.shock, days=o.days)
    print(f'{NAME} ({NAME_FILE}): CB-10 search judged on score; fail = score below the held rate\'s score (margin {margin():g}) or utilisation '
          f'below {min_util():g}; '
          f'decisions every {BLOCK} days; floor BE+{config["be_offset"]}; closest failed rate retried with chance '
          f'{cb10.retry_chance():g}.\nOutput: {folder}', flush=True)
    if o.dry_run:
        return
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit('Output exists; choose another name')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run_config.json').write_text(json.dumps(dict(learner_id=NAME, seed=o.seed, config=config), indent=1), encoding='utf-8')
    holder = CB11Holder(config)
    args = argparse.Namespace(folder=folder, child='train', episode=1, seed=o.seed, capital=o.capital, shock=o.shock, days=o.days,
                              start=APR_MIN, block=BLOCK, warmup=4, learning=True, apr_min=APR_MIN, apr_max=APR_MAX, alpha=.1, gamma=0.,
                              eps_start=0., eps_end=0., eps_episodes=1, market=o.market, use_rate=False, util_reward_weight=0.,
                              type_model=o.type_model, fixed_rates=o.fixed_rates, env=o.env)
    base.make_daily_process = make_process
    try:
        base.run_episode(args, holder)
    except Exception as exc:
        (folder / 'status.json').write_text(json.dumps(dict(status='failed', learner_id=NAME, reason=str(exc))), encoding='utf-8')
        raise
    (folder / 'status.json').write_text(json.dumps(dict(status='finished', learner_id=NAME, search=holder.search.payload())),
                                        encoding='utf-8')


if __name__ == '__main__':
    main()

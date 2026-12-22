"""Extras for Stage 6 (scenario switch) and Stage 7 (rule baseline).

Nothing in egt_apr_simulation.py is edited. Calling install() adds, at run time:

1. A simple adaptive base-rate rule, apr_strategy "rule_util". It reads the same
   information as the RL learner (capital utilisation, in the same three
   buckets 0-1/3, 1/3-2/3, above 2/3) and charges RULE_RATES[0], [1], [2]. No
   learning, no memory of defaults. This is the reviewer's "transparent
   utilisation-threshold rule" -- fixed in advance, no tuning.

   A second strategy, "rule_util_tuned", uses the same three buckets but its
   own rate triple, RULE_RATES_TUNED, chosen by a grid search on the tuning
   seeds (run_stage7_tuning.py --schedule bucket), the same 27-configuration,
   3-seed budget used to select the RL learner's own settings.

   A third strategy, "rule_linear_tuned", answers the reviewer's separate ask
   for "a tuned capital-dependent rate schedule": instead of three fixed
   buckets copying the RL state's own discretisation, it is a single straight
   line through utilisation -- rate = low + (high - low) x utilisation, clamped
   to the lender's allowed range (6-36%) -- with only two free numbers,
   RULE_LINEAR_TUNED = (low, high): the rate charged at zero utilisation and
   the rate charged at full utilisation, with every level in between filled in
   by the straight line (so it can rise smoothly all the way to the 36% ceiling
   if that is what the tuning search finds works best under capital scarcity,
   not just up to the highest fixed rate already in the market). Chosen by a
   grid search on the same tuning seeds as the RL learner (run_stage7_tuning.py
   --schedule linear). It needs no bucket boundaries at all, so it is simpler
   than the tuned bucket rule, not just a retuned copy of it.

2. A scenario-switch schedule. Before each run_simulation call, set
   adaptive_extras.SCHEDULE to a list of events; each event is a dict with
       "day":      day on which it happens
       "capital":  target capital for EVERY lender (optional)
       "shock":    dict with "counts", "medium_range", "high_range" (optional)
   Capital above the current level is added to the lender's wallet at once.
   Capital below the current level is withdrawn from the wallet as fast as the
   wallet allows (money lent out cannot be withdrawn until it is repaid), so a
   large cut takes some days to complete. The borrower mix switch re-assigns the
   stress profile and shock sizes of the existing wholesalers; their ETS
   scores keep their history and must adapt.

   Each lender gets an attribute `capital_base_log`: list of (day, capital base),
   used to compute the return on the capital that was actually available.
"""
from __future__ import annotations

import csv
import math
import os

import design_config as cfg
import egt_apr_simulation as sim

RULE_RATES = (cfg.APR_MIN, (cfg.APR_MIN + cfg.APR_MAX) / 2.0, cfg.APR_MAX)         # low / middle / high utilisation, set in advance ("rule_util")
RULE_RATES_TUNED = (cfg.APR_MIN, (cfg.APR_MIN + cfg.APR_MAX) / 2.0, cfg.APR_MAX)   # chosen by grid search on tuning seeds ("rule_util_tuned")
RULE_THRESHOLDS = (0.333, 0.667)       # same buckets as the RL state, used by both bucket strategies

RULE_LINEAR_TUNED = (cfg.APR_MIN, cfg.APR_MAX)        # (low %, high %); rate at utilisation 0 and at utilisation 1,
                                        # straight line between -- climbs over the lender's full
                                        # allowed range, 3% (idle) to the 30% ceiling (fully lent out).

# Deterministic Stage 1 comparators. These rules use only information available
# to the two-state RL lender and share its 3-30% APR envelope.
RULE_SUITE_STRATEGIES = (
    "rule_2state",
    "rule_6state",
    "rule_capital_buffer",
    "rule_exp_util",
    "rule_hysteresis",
    "rule_rolling_performance",
)
RULE_PROFIT_HIGH = 15.0
RULE_LOSS_LOW = 12.0
RULE_UTILIZATION_RATES_PROFIT = (3.0, 9.0, 15.0)
RULE_UTILIZATION_RATES_LOSS = (12.0, 21.0, 30.0)
RULE_CAPITAL_BUFFER_GAIN = 100.0       # APR points per unit capital drawdown
RULE_EXP_THRESHOLD = 0.50
RULE_EXP_THRESHOLD_APR = 9.0
RULE_EXP_STEEPNESS = 3.0
RULE_HYSTERESIS_ENTER = -0.01          # enter defensive mode below -1% capital return
RULE_HYSTERESIS_EXIT = 0.0             # leave only after capital recovers fully
RULE_ROLLING_LOSS_GAIN = 200.0         # 1% recent loss adds 2 APR points
RULE_ROLLING_PROFIT_GAIN = 50.0        # 1% recent profit removes 0.5 APR points
DYNAMIC_SIMPLE_WINDOW = 30
DYNAMIC_SIMPLE_START = (3.0, 12.0)     # start APR at average utilisation 0 and 1
DYNAMIC_SIMPLE_END = (9.0, 30.0)       # end APR at average utilisation 0 and 1

ADAPTIVE_RULE_STRATEGIES = RULE_SUITE_STRATEGIES + ("rule_dynamic_simple_util",)

# Experimental local-response lender. It follows SimpleUtil until enough loan
# outcomes are available, then probes the APR at fixed intervals using trailing
# realised profitability and the resulting utilisation response.
UTIL_PROFIT_PROBE_STRATEGY = "rule_util_profit_probe"
UTIL_PROFIT_ESTIMATOR_STRATEGY = "rule_util_profit_estimator"
UTIL_PROFIT_WARMUP_CLOSED = int(os.environ.get("UTIL_PROFIT_WARMUP_CLOSED", "100"))
UTIL_PROFIT_WARMUP_CAP = float(os.environ.get("UTIL_PROFIT_WARMUP_CAP", "0.50"))
UTIL_PROFIT_DECISION_DAYS = int(os.environ.get("UTIL_PROFIT_DECISION_DAYS", "10"))
UTIL_PROFIT_COHORT_SIZE = int(os.environ.get("UTIL_PROFIT_COHORT_SIZE", "100"))
UTIL_PROFIT_NEGATIVE_GAIN = float(os.environ.get("UTIL_PROFIT_NEGATIVE_GAIN", "100.0"))
UTIL_PROFIT_POSITIVE_STEP = float(os.environ.get("UTIL_PROFIT_POSITIVE_STEP", "1.0"))
UTIL_PROFIT_FALLBACK_STEP = float(os.environ.get("UTIL_PROFIT_FALLBACK_STEP", "0.5"))
UTIL_PROFIT_FINE_STEP = float(os.environ.get("UTIL_PROFIT_FINE_STEP", "0.2"))
UTIL_PROFIT_MODEL_WARMUP_DAYS = int(os.environ.get("UTIL_PROFIT_MODEL_WARMUP_DAYS", "50"))
UTIL_PROFIT_MODEL_DECISION_DAYS = int(os.environ.get("UTIL_PROFIT_MODEL_DECISION_DAYS", "10"))
UTIL_PROFIT_LOCK_RULE = os.environ.get("UTIL_PROFIT_LOCK_RULE", "0").strip().lower() in ("1", "true", "yes")   # 1: climb while the score improves; at the first fall go to the best rate seen and hold it LOCK_DAYS days, then check
UTIL_PROFIT_LOCK_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_DAYS", "10"))        # days a rate is held before its score is checked
UTIL_PROFIT_LOCK_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_TOL", "0.05"))      # a score change smaller than this (fraction) is "not significant"
UTIL_PROFIT_LOCK_FALL = float(os.environ.get("UTIL_PROFIT_LOCK_FALL", "0.03"))    # while climbing: a score fall bigger than this vs the last decision means the peak has passed
UTIL_PROFIT_LOCK_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_STEP", "1.0"))     # points per climbing move
UTIL_PROFIT_LOCK_CLIMB_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_CLIMB_DAYS", "5"))   # while climbing: days between moves (utilisation reacts 10-15 days late)
UTIL_PROFIT_LOCK_DOWN_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_DOWN_STEP", "2.0"))  # points to go down when a held rate's score has fallen
UTIL_PROFIT_LOCK_TRIAL_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_DAYS", "15"))  # days a lower rate is held before it is judged (utilisation needs 10-15 days to react)
UTIL_PROFIT_LOCK_SCORE_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_SCORE_DAYS", "5"))   # score = average of (rate x utilisation) over the last N days (1 = today only)
UTIL_PROFIT_LOCK_PEAK_BACK = os.environ.get("UTIL_PROFIT_LOCK_PEAK_BACK", "0").strip().lower() in ("1", "true", "yes")   # 1: when the score falls while climbing, go back to the rate that gave the PREVIOUS score (not the best-score rate)
UTIL_PROFIT_LOCK_NOHOLD = os.environ.get("UTIL_PROFIT_LOCK_NOHOLD", "0").strip().lower() in ("1", "true", "yes")   # 1: no 10-day hold. Every CLIMB_DAYS: score = util today x rate in force; vs previous score: not fallen -> raise 1 point; fallen -> go back to the rate that gave the previous score
UTIL_PROFIT_LOCK_BACK_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_BACK_STEP", "0"))   # NOHOLD mode: on a fall go this many points BELOW the current rate (0 = go back to the previous rate)
UTIL_PROFIT_LOCK_BRACKET = os.environ.get("UTIL_PROFIT_LOCK_BRACKET", "0").strip().lower() in ("1", "true", "yes")   # 1: CONVERGING search: climb until the score falls, then bisect between the last good rate (lo) and the first bad rate (hi) until they are MIN_BRACKET apart, then hold lo
UTIL_PROFIT_LOCK_MIN_BRACKET = float(os.environ.get("UTIL_PROFIT_LOCK_MIN_BRACKET", "0.25"))
UTIL_PROFIT_LOCK_DRIFT = float(os.environ.get("UTIL_PROFIT_LOCK_DRIFT", "0.12"))   # converged: if the score falls more than this below its reference, restart the search 1 point lower
UTIL_PROFIT_LOCK_BANDIT = os.environ.get("UTIL_PROFIT_LOCK_BANDIT", "0").strip().lower() in ("1", "true", "yes")   # 1: UNIMODAL BANDIT over a rate grid (play leader or a neighbour with the best optimistic score)
UTIL_PROFIT_LOCK_BANDIT_BONUS = float(os.environ.get("UTIL_PROFIT_LOCK_BANDIT_BONUS", "0.5"))   # size of the optimism bonus (score units)
UTIL_PROFIT_LOCK_BANDIT_WINDOW = int(os.environ.get("UTIL_PROFIT_LOCK_BANDIT_WINDOW", "80"))    # only scores from the last N days count
UTIL_PROFIT_LOCK_BANDIT_AVG_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_BANDIT_AVG_DAYS", "4"))  # reward of a round = rate x mean utilisation of its last N days
UTIL_PROFIT_LOCK_BANDIT_GRID = float(os.environ.get("UTIL_PROFIT_LOCK_BANDIT_GRID", "0.5"))
UTIL_PROFIT_LOCK_BANDIT_MIN = float(os.environ.get("UTIL_PROFIT_LOCK_BANDIT_MIN", "4.0"))
UTIL_PROFIT_LOCK_BANDIT_MAX = float(os.environ.get("UTIL_PROFIT_LOCK_BANDIT_MAX", "15.0"))
UTIL_PROFIT_LOCK_NEGSCORE = os.environ.get("UTIL_PROFIT_LOCK_NEGSCORE", "0").strip().lower() in ("1", "true", "yes")   # 1: when estimated profitability at the current rate is negative, score = -(rate x util) and the lock rule still decides (negative-profit rule is not used)
UTIL_PROFIT_LOCK_PROFIT_SCORE = os.environ.get("UTIL_PROFIT_LOCK_PROFIT_SCORE", "0").strip().lower() in ("1", "true", "yes")   # 1: score = utilisation x (avg profit / avg issue APR of loans closed in the window) x rate in force
UTIL_PROFIT_WINDOW_DAYS = int(os.environ.get("UTIL_PROFIT_WINDOW_DAYS", "50"))   # days of closed loans used for the profit estimate (when LAST_LOANS = 0)
UTIL_PROFIT_LOCK_NEGDIR = os.environ.get("UTIL_PROFIT_LOCK_NEGDIR", "0").strip().lower() in ("1", "true", "yes")   # 1: when the score is negative, keep moving the same way while the score gets less negative, reverse when it gets more negative
UTIL_PROFIT_LOCK_NEGUTIL = float(os.environ.get("UTIL_PROFIT_LOCK_NEGUTIL", "0"))   # >0: while the score is negative, raise the rate every decision until utilisation <= this level (e.g. 0.05), or until the score turns positive
UTIL_PROFIT_LOCK_NEG_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_NEG_STEP", "1.0"))   # points to raise per decision in the negative regime
UTIL_PROFIT_LOCK_NEG_DOWN = float(os.environ.get("UTIL_PROFIT_LOCK_NEG_DOWN", "1.0"))   # utilisation below NEGUTIL: cut the rate by this many points per decision
UTIL_PROFIT_LOCK_NEG_FINE = float(os.environ.get("UTIL_PROFIT_LOCK_NEG_FINE", "0.5"))   # negative score and utilisation between NEGUTIL and 2 x NEGUTIL: raise by this (smaller) step
UTIL_PROFIT_LOCK_NEGBAND = float(os.environ.get("UTIL_PROFIT_LOCK_NEGBAND", "0.01"))   # keep utilisation inside NEGUTIL +/- this band: below the band cut the rate; above the band (score negative) raise it; inside: hold
UTIL_PROFIT_LOCK_FROM_START = os.environ.get("UTIL_PROFIT_LOCK_FROM_START", "0").strip().lower() in ("1", "true", "yes")   # 1: hold the start rate until utilisation reaches START_UTIL (or START_DAY), then run the rate x utilisation rule with profit assumed positive until MODEL_MIN_CLOSED loans have closed
UTIL_PROFIT_LOCK_START_UTIL = float(os.environ.get("UTIL_PROFIT_LOCK_START_UTIL", "0.80"))   # utilisation that ends the hold of the start rate
UTIL_PROFIT_LOCK_START_DAY = int(os.environ.get("UTIL_PROFIT_LOCK_START_DAY", "30"))   # fallback: start the rule on this day even if utilisation never reached START_UTIL
UTIL_PROFIT_LOCK_STABLE_POINTS = float(os.environ.get("UTIL_PROFIT_LOCK_STABLE_POINTS", "0.02"))   # start the rule when utilisation changed by less than this (0.02 = 2 points) over the last STABLE_DAYS days ...
UTIL_PROFIT_LOCK_STABLE_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_STABLE_DAYS", "5"))
UTIL_PROFIT_LOCK_RAMP_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_RAMP_DAYS", "10"))   # ... and at least this many days have passed since the first loans (utilisation > 0)
UTIL_PROFIT_LOCK_BEST6 = os.environ.get("UTIL_PROFIT_LOCK_BEST6", "0") == "1"   # decide from the last N decisions: go to the rate with the best average score, probe +STEP when already there
UTIL_PROFIT_LOCK_BEST_N = int(os.environ.get("UTIL_PROFIT_LOCK_BEST_N", "6"))
FULLMEM_UCB_V1 = 1
UTIL_PROFIT_LOCK_FULLMEM_BETA = float(os.environ.get("UTIL_PROFIT_LOCK_FULLMEM_BETA", "0"))
UTIL_PROFIT_LOCK_FULLMEM_SIGMA = float(os.environ.get("UTIL_PROFIT_LOCK_FULLMEM_SIGMA", "0.08"))
UTIL_PROFIT_LOCK_JUMP = float(os.environ.get("UTIL_PROFIT_LOCK_JUMP", "0.15"))   # utilisation jump (0.15 = 15 points) between decisions that clears the remembered decisions
def _best6_pick(lk, old_rate, cur, u, day):
    cur, _, _ = _observed_rate_objective(lk, old_rate, u, day, "fm_risk_hist", cur)
    h = lk.setdefault("b6", [])
    lu = lk.get("b6_lastu")
    jumped = lu is not None and abs(float(u) - float(lu)) > UTIL_PROFIT_LOCK_JUMP
    if jumped:
        del h[:]
    lk["b6_lastu"] = float(u)
    h.append((round(float(old_rate), 3), float(cur)))
    del h[:-UTIL_PROFIT_LOCK_BEST_N]
    by = {}
    for r_, s_ in h:
        by.setdefault(r_, []).append(s_)
    if UTIL_PROFIT_LOCK_RETURNPEAK:
        p2 = lk.get("pk2")
        if p2 is not None:
            p2 = (p2[0], p2[1] * (1.0 - UTIL_PROFIT_LOCK_RETURNPEAK_DECAY))
        if p2 is None or float(cur) > p2[1]:
            p2 = (round(float(old_rate), 3), float(cur))
        lk["pk2"] = p2
        if abs(p2[0] - float(old_rate)) > 1e-9 and float(cur) < p2[1] * (1.0 - UTIL_PROFIT_LOCK_RETURNPEAK_TOL):
            return p2[0], "lock_best6_return_to_peak_rate"
    if UTIL_PROFIT_LOCK_PEAKUTIL:
        pk = lk.get("pk")
        if pk is None or float(cur) > pk[1]:
            pk = (round(float(old_rate), 3), float(cur), float(u))
            lk["pk"] = pk
        if float(u) < pk[2] - UTIL_PROFIT_LOCK_PEAKUTIL_DROP:
            return float(old_rate) - UTIL_PROFIT_LOCK_PEAKUTIL_CUT, "lock_best6_util_below_peak_cut"
    def _fullmem_value(r_):
        q_ = sum(by[r_]) / len(by[r_])
        bonus_ = float(r_) * UTIL_PROFIT_LOCK_FULLMEM_BETA * UTIL_PROFIT_LOCK_FULLMEM_SIGMA / math.sqrt(len(by[r_]) + 0.05)
        return q_ + bonus_
    best = max(by, key=_fullmem_value)
    if UTIL_PROFIT_LOCK_ANCHOR:
        ah = lk.setdefault("anc", {})
        av = ah.setdefault(round(float(old_rate), 3), [])
        av.append(float(cur))
        del av[:-UTIL_PROFIT_LOCK_ANCHOR_N]
        cand = {r_: sum(v_) / len(v_) for r_, v_ in ah.items() if len(v_) >= UTIL_PROFIT_LOCK_ANCHOR_MIN_OBS}
        if cand:
            ar = max(cand, key=lambda r_: cand[r_])
            wb = sum(by[best]) / len(by[best])
            if abs(ar - float(old_rate)) > 1e-9 and wb < cand[ar] * (1.0 - UTIL_PROFIT_LOCK_ANCHOR_TOL):
                return ar, "lock_best6_back_to_anchor"
    _ps = lk.get("pstep", UTIL_PROFIT_LOCK_STEP)
    if jumped:
        _ps = UTIL_PROFIT_LOCK_STEP
    if abs(best - float(old_rate)) > 1e-9:
        if FULLMEM_HALVE:
            lk["pstep"] = max(UTIL_PROFIT_LOCK_MINSTEP, round(_ps / 2.0, 3))
        return best, "lock_best6_go_to_best_rate"
    if FULLMEM_HALVE:
        lk["pstep"] = _ps
        _stp = _ps
    else:
        _stp = UTIL_PROFIT_LOCK_STEP
    if UTIL_PROFIT_LOCK_PROBE_DOWN and (not jumped) and lu is not None and float(u) < float(lu) - UTIL_PROFIT_LOCK_PROBE_FALL:
        return float(old_rate) - _stp, "lock_best6_util_falling_probe_down"
    return float(old_rate) + _stp, ("lock_best6_jump_reset_probe_up" if jumped else "lock_best6_at_best_probe_up")
UTIL_PROFIT_LOCK_PROBE_DOWN = os.environ.get("UTIL_PROFIT_LOCK_PROBE_DOWN", "0") == "1"   # best6 variant: when already at the best rate and utilisation is falling, probe DOWN instead of up
UTIL_PROFIT_LOCK_PROBE_FALL = float(os.environ.get("UTIL_PROFIT_LOCK_PROBE_FALL", "0.01"))   # utilisation fall since the last decision (0.01 = 1 point) that counts as falling
UTIL_PROFIT_LOCK_NEG_MAX = float(os.environ.get("UTIL_PROFIT_LOCK_NEG_MAX", "0"))   # negative-profit raise never goes above this rate (0 = no cap)
UTIL_PROFIT_LOCK_NEG_STOP_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_NEG_STOP_DROP", "0"))   # negative-profit raise pauses when utilisation fell by more than this since the last decision (0 = off)
UTIL_PROFIT_LOCK_ANCHOR = os.environ.get("UTIL_PROFIT_LOCK_ANCHOR", "0") == "1"   # best6 variant: never forget the best rate (kept outside the 6-decision window and the jump reset)
UTIL_PROFIT_LOCK_ANCHOR_N = int(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_N", "10"))   # per rate, remember its last N scores for the anchor
UTIL_PROFIT_LOCK_ANCHOR_MIN_OBS = int(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_MIN_OBS", "3"))   # a rate can be the anchor only after this many scores
UTIL_PROFIT_LOCK_ANCHOR_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_TOL", "0.10"))   # go back to the anchor when the window best is more than this fraction worse than it
UTIL_PROFIT_LOCK_PEAKUTIL = os.environ.get("UTIL_PROFIT_LOCK_PEAKUTIL", "0") == "1"   # best6 variant: remember the best score so far with its rate and utilisation; if utilisation falls far below it while the rate is above that rate, go back to it
UTIL_PROFIT_LOCK_PEAKUTIL_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_PEAKUTIL_DROP", "0.10"))   # utilisation drop below the peak utilisation (0.10 = 10 points) that triggers the return
UTIL_PROFIT_LOCK_PEAKUTIL_CUT = float(os.environ.get("UTIL_PROFIT_LOCK_PEAKUTIL_CUT", "1.0"))   # points to cut the rate per decision while utilisation is below the peak utilisation band
UTIL_PROFIT_LOCK_RETURNPEAK = os.environ.get("UTIL_PROFIT_LOCK_RETURNPEAK", "0") == "1"   # best6 variant: save the best score (and its rate) in memory; whenever the score is below it, go back to that rate
UTIL_PROFIT_LOCK_RETURNPEAK_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_RETURNPEAK_TOL", "0.05"))   # go back when the score is more than this fraction below the saved best
UTIL_PROFIT_LOCK_RETURNPEAK_DECAY = float(os.environ.get("UTIL_PROFIT_LOCK_RETURNPEAK_DECAY", "0.002"))   # the saved best score shrinks by this fraction each decision, so it stays reachable when the market weakens
UTIL_PROFIT_LOCK_CURVE = os.environ.get("UTIL_PROFIT_LOCK_CURVE", "0") == "1"   # curve bandit: fit utilisation as a smooth curve of the rate, choose the rate where rate x utilisation (plus an uncertainty bonus) is highest
UTIL_PROFIT_LOCK_CURVE_MIN = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_MIN", "5"))
UTIL_PROFIT_LOCK_CURVE_MAX = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_MAX", "14"))
UTIL_PROFIT_LOCK_CURVE_BW = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_BW", "0.75"))   # how far (rate points) a reading still informs the curve
UTIL_PROFIT_LOCK_CURVE_DECAY = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_DECAY", "0.98"))   # per decision, old readings count this much less
UTIL_PROFIT_LOCK_CURVE_BETA = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_BETA", "0.5"))   # size of the uncertainty bonus
UTIL_PROFIT_LOCK_CURVE_SIGMA = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_SIGMA", "0.08"))   # typical noise of a utilisation reading
UTIL_PROFIT_LOCK_CURVE_MAXJUMP = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_MAXJUMP", "0.5"))   # largest rate move per decision
UTIL_PROFIT_LOCK_CURVE_SUPPORT = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_SUPPORT", "0.3"))   # a rate counts as measured when the readings near it weigh at least this much
UTIL_PROFIT_LOCK_CURVE_SLOPE = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_SLOPE", "0.10"))   # above the highest measured rate, assume utilisation falls this much per rate point
UTIL_PROFIT_CURVE_LOG = os.environ.get("UTIL_PROFIT_CURVE_LOG", "")
UTIL_PROFIT_LOCK_CURVE_RISK = os.environ.get("UTIL_PROFIT_LOCK_CURVE_RISK", "0").strip()   # curve bandit objective. 0 = rate x utilisation (default). 1 = utilisation x (rate - breakeven APR). 2 = rate x utilisation x (rate - breakeven APR) (score x risk). Breakeven is estimated from the lender's own closed loans (half-life weighted, UTIL_PROFIT_HALF_LIFE_DAYS); with no losses or too few closed loans it is 0 / unavailable and the objective is the plain score. ADDED 2026-11-20
UTIL_PROFIT_LOCK_CURVE_RISK_BELOW = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_RISK_BELOW", "1.0"))   # mode 3: score x risk is used only while the average risk (rate - breakeven) of the last decisions is below this. ADDED 2026-11-20
UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW = int(os.environ.get("UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW", "3"))   # mode 3: number of past decisions averaged
_CURVE_FIN = None
def _set_curve_fin(fin):
    global _CURVE_FIN
    _CURVE_FIN = fin
def _breakeven_apr(fin, day):
    """Breakeven APR (rate points) from the lender's own closed loans, weights 0.5 ** (age / half-life):
    breakeven = p / (1 - p) x L / k, p = weighted share of loans with profit <= 0, L = weighted mean loss of those loans (as a fraction of principal),
    k = weighted mean of (profit / principal) / loan APR over the profitable loans (profit per APR point).
    Returns 0.0 when no closed loan lost money, None when it cannot be estimated (too few closed loans, no profitable loan)."""
    if fin is None:
        return None
    loans = _be_closed_loans(fin, day)
    if len(loans) < UTIL_PROFIT_MODEL_MIN_CLOSED:
        return None
    return _breakeven_from(loans, _loan_weights(loans, day))

def _be_closed_loans(fin, day):
    return [l_ for l_ in fin.loans if l_.closed and l_.closed_day is not None and l_.closed_day <= day and l_.principal > 0 and float(l_.apr) > 0.0]

def _breakeven_from(loans, w):
    """The breakeven formula on the given closed loans and weights (ADDED 2026-11-27: split out of _breakeven_apr, same arithmetic)."""
    r = [_loan_profitability(l_) for l_ in loans]
    lost = [i_ for i_ in range(len(loans)) if r[i_] <= 0.0]
    won = [i_ for i_ in range(len(loans)) if r[i_] > 0.0]
    if not lost:
        return 0.0
    if not won:
        return None
    tw = sum(w)
    wl = sum(w[i_] for i_ in lost)
    ww = sum(w[i_] for i_ in won)
    if tw <= 0.0 or wl <= 0.0 or ww <= 0.0:
        return None
    p = wl / tw
    loss = -sum(r[i_] * w[i_] for i_ in lost) / wl
    k = sum(w[i_] * r[i_] / float(loans[i_].apr) for i_ in won) / ww
    if k <= 0.0 or p >= 1.0:
        return None
    return max(0.0, p / (1.0 - p) * loss / k)

# TWO BREAKEVENS (ADDED 2026-11-27, user). OFF by default: UTIL_PROFIT_LOCK_GJS_BE_MODE empty = the floor uses _breakeven_apr as before.
#   short ("tenor"): all closed loans, half-life = the average term (start to due day, tenor_days) of those loans, computed each time.
#   long  ("d365"):  only loans closed in the last 365 days, all with the same weight (no half-life).
#   Each needs UTIL_PROFIT_MODEL_MIN_CLOSED loans of its own, else it is not available.
#   The floor uses: "tenor", "d365", "max" (higher of the two) or "min" (lower); with max / min, if only one is available it is used.
UTIL_PROFIT_LOCK_GJS_BE_MODE = os.environ.get("UTIL_PROFIT_LOCK_GJS_BE_MODE", "").strip().lower()
if UTIL_PROFIT_LOCK_GJS_BE_MODE not in ("", "tenor", "tenor30", "d365", "max", "min", "adapt"):
    raise ValueError("UTIL_PROFIT_LOCK_GJS_BE_MODE must be empty, tenor, tenor30, d365, max, min or adapt")
BE_LONG_WINDOW_DAYS = 365
BE_TENOR_WINDOW_DAYS = 30

def _breakeven_tenor30(fin, day):
    """ADDED 2026-11-27 (user): mode "tenor30".  Half-life = average term (tenor_days) of the loans closed in the last 30 days; if none
    closed in those days, the average term of all closed loans.  The breakeven itself uses ALL closed loans with that half-life and needs
    UTIL_PROFIT_MODEL_MIN_CLOSED of them (as the 30-day version does)."""
    out = {"n_closed_30": 0, "half_life_30": None, "be_tenor30": None}
    if fin is None:
        return out
    loans = _be_closed_loans(fin, day)
    recent = [l_ for l_ in loans if float(l_.closed_day) > float(day) - BE_TENOR_WINDOW_DAYS]
    out["n_closed_30"] = len(recent)
    base = recent or loans
    if not base:
        return out
    h = sum(float(l_.tenor_days) for l_ in base) / len(base)
    out["half_life_30"] = h
    if len(loans) >= UTIL_PROFIT_MODEL_MIN_CLOSED and h > 0.0:
        out["be_tenor30"] = _breakeven_from(loans, [0.5 ** (max(0.0, float(day) - float(l_.closed_day)) / h) for l_ in loans])
    return out

def _breakeven_pair(fin, day):
    out = {"n_closed": 0, "avg_term_days": None, "be_tenor": None, "n_closed_365": 0, "be_365": None}
    if fin is None:
        return out
    loans = _be_closed_loans(fin, day)
    out["n_closed"] = len(loans)
    if loans:
        out["avg_term_days"] = sum(float(l_.tenor_days) for l_ in loans) / len(loans)
    if len(loans) >= UTIL_PROFIT_MODEL_MIN_CLOSED and out["avg_term_days"] > 0.0:
        h = out["avg_term_days"]
        out["be_tenor"] = _breakeven_from(loans, [0.5 ** (max(0.0, float(day) - float(l_.closed_day)) / h) for l_ in loans])
    recent = [l_ for l_ in loans if float(l_.closed_day) > float(day) - BE_LONG_WINDOW_DAYS]
    out["n_closed_365"] = len(recent)
    if len(recent) >= UTIL_PROFIT_MODEL_MIN_CLOSED:
        out["be_365"] = _breakeven_from(recent, [1.0] * len(recent))
    return out

def _floor_breakeven(fin, day):
    mode = UTIL_PROFIT_LOCK_GJS_BE_MODE
    if not mode:
        return _breakeven_apr(fin, day)
    if mode == "tenor30":
        return _breakeven_tenor30(fin, day)["be_tenor30"]
    pair = _breakeven_pair(fin, day)
    if mode == "tenor":
        return pair["be_tenor"]
    if mode == "d365":
        return pair["be_365"]
    have = [v for v in (pair["be_tenor"], pair["be_365"]) if v is not None]
    if not have:
        return None
    return max(have) if mode == "max" else min(have)

def _observed_rate_objective(lk, rate, utilisation, day, history_key, plain_score=None):
    """Apply the configured objective to one observed rate/utilisation reading."""
    rate = float(rate)
    utilisation = float(utilisation)
    score = rate * utilisation if plain_score is None else float(plain_score)
    mode = UTIL_PROFIT_LOCK_CURVE_RISK
    breakeven = _breakeven_apr(_CURVE_FIN, day) if mode in ("1", "2", "3", "4") else None
    risk_on = None
    if breakeven is not None:
        if mode in ("3", "4"):
            history = lk.setdefault(history_key, [])
            history.append(rate - breakeven)
            del history[:-max(1, UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW)]
            risk_on = sum(history) / len(history) < UTIL_PROFIT_LOCK_CURVE_RISK_BELOW
        if mode == "1" or (mode == "4" and risk_on):
            score = utilisation * (rate - breakeven)
        elif mode == "2" or (mode == "3" and risk_on):
            score = rate * utilisation * (rate - breakeven)
    return score, breakeven, risk_on
UTIL_PROFIT_LOCK_GPUCB = os.environ.get("UTIL_PROFIT_LOCK_GPUCB", "0") == "1"   # curve learner with a Gaussian-process (GP-UCB) utilisation curve instead of the kernel smoother. ADDED 2026-11-20
UTIL_PROFIT_LOCK_GP_KERNEL = os.environ.get("UTIL_PROFIT_LOCK_GP_KERNEL", "auto").strip().lower()   # rbf | matern52 | matern32 | auto (auto: kernel and length-scale with the highest marginal likelihood, re-chosen at every decision)
UTIL_PROFIT_LOCK_GP_LENGTH = float(os.environ.get("UTIL_PROFIT_LOCK_GP_LENGTH", "1.0"))   # length-scale in rate points (used when the kernel is not auto)
UTIL_PROFIT_LOCK_GP_SF = float(os.environ.get("UTIL_PROFIT_LOCK_GP_SF", "0.3"))   # prior standard deviation of utilisation around its mean
def _gp_kern(name, d, ell):
    import numpy as _np
    r = _np.abs(d) / ell
    if name == "rbf":
        return _np.exp(-0.5 * r * r)
    if name == "matern32":
        return (1.0 + 1.7320508 * r) * _np.exp(-1.7320508 * r)
    return (1.0 + 2.2360680 * r + (5.0 / 3.0) * r * r) * _np.exp(-2.2360680 * r)   # matern52
def _gp_curve(ob, g_list):
    """GP regression of utilisation on the rate from the stored readings ob = [rate, utilisation, weight].
    Noise of a reading = CURVE_SIGMA / sqrt(weight) (old readings are noisier). Kernel and length-scale: fixed, or (auto) the pair with the highest log marginal likelihood.
    Returns (monotone non-increasing mean on g_list, posterior standard deviation on g_list, (kernel, length)) or None."""
    try:
        import numpy as _np
        X = _np.array([float(o_[0]) for o_ in ob])
        Y = _np.array([float(o_[1]) for o_ in ob])
        W = _np.maximum(_np.array([float(o_[2]) for o_ in ob]), 0.05)
        G = _np.array([float(g_) for g_ in g_list])
        m0 = float(_np.average(Y, weights=W))
        sf2 = UTIL_PROFIT_LOCK_GP_SF ** 2
        sn2 = (UTIL_PROFIT_LOCK_CURVE_SIGMA ** 2) / W
        if UTIL_PROFIT_LOCK_GP_KERNEL == "auto":
            cands = [(k_, e_) for k_ in ("matern32", "matern52", "rbf") for e_ in (0.5, 1.0, 2.0, 4.0)]
        else:
            cands = [(UTIL_PROFIT_LOCK_GP_KERNEL, UTIL_PROFIT_LOCK_GP_LENGTH)]
        d = X[:, None] - X[None, :]
        best = None
        for k_, e_ in cands:
            K = sf2 * _gp_kern(k_, d, e_) + _np.diag(sn2)
            try:
                L = _np.linalg.cholesky(K)
            except _np.linalg.LinAlgError:
                continue
            a_ = _np.linalg.solve(L.T, _np.linalg.solve(L, Y - m0))
            lml = -0.5 * float((Y - m0) @ a_) - float(_np.sum(_np.log(_np.diag(L)))) - 0.5 * len(X) * _m_log2pi
            if best is None or lml > best[0]:
                best = (lml, k_, e_, L, a_)
        if best is None:
            return None
        _, k_, e_, L, a_ = best
        Ks = sf2 * _gp_kern(k_, G[:, None] - X[None, :], e_)
        mean = m0 + Ks @ a_
        v = _np.linalg.solve(L, Ks.T)
        var = _np.maximum(sf2 - _np.sum(v * v, axis=0), 1e-9)
        mono = _np.minimum.accumulate(_np.clip(mean, 0.0, 1.0))
        return [float(x_) for x_ in mono], [float(x_) for x_ in _np.sqrt(var)], (k_, e_)
    except Exception:
        return None
_m_log2pi = math.log(2.0 * math.pi)
UTIL_PROFIT_LOCK_JS = os.environ.get("UTIL_PROFIT_LOCK_JS", "0") == "1"   # JS_V1 (ADDED 2026-11-21): jump-and-check learner, decides every day
UTIL_PROFIT_LOCK_JS_DIRECT = os.environ.get("UTIL_PROFIT_LOCK_JS_DIRECT", "0") == "1"   # 1: after a fall go straight to base + step/2 (no return to base, no waiting)
UTIL_PROFIT_LOCK_JS_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_STEP", "5"))   # first jump
UTIL_PROFIT_LOCK_JS_MIN_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_MIN_STEP", "1.25"))   # last step tried (5 -> 2.5 -> 1.25)
UTIL_PROFIT_LOCK_JS_FALL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_FALL", "0.15" if os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN", "0") == "1" else "0.03"))   # a fall of this many utilisation points (fraction, 0.15 = 15 pts) below the base on any day of the trial = fail
UTIL_PROFIT_LOCK_JS_LONG = int(os.environ.get("UTIL_PROFIT_LOCK_JS_LONG", "5"))   # watch window for steps smaller than the first jump (5 = same as JS_DAYS; 15 = days 1-5 fall -> recheck, days 6-15 fall -> research)
UTIL_PROFIT_LOCK_JS_LOW_UTIL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_LOW_UTIL", "0.5"))   # start utilisation below this: first move is DOWN by STEP (above the cliff), else UP by STEP
UTIL_PROFIT_LOCK_JS_START_DAY = int(os.environ.get("UTIL_PROFIT_LOCK_JS_START_DAY", "20"))   # start the learner on this day even if utilisation never became stable (e.g. zero loans at a start rate above the cliff)
UTIL_PROFIT_LOCK_JS_RETRY = os.environ.get("UTIL_PROFIT_LOCK_JS_RETRY", "0") == "1"   # 1: no fall in the watch window -> accept the rate as the new base and try the same step again (halve only after a fall)
UTIL_PROFIT_LOCK_JS_BASE_UTIL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_BASE_UTIL", "0"))   # >0: after the down move, as soon as utilisation reaches this level take the rate as the base and jump up at once (no wait to settle)
UTIL_PROFIT_LOCK_JS_DOWN1 = os.environ.get("UTIL_PROFIT_LOCK_JS_DOWN1", "0") == "1"   # after the first 3+ point rise on the way down, try 1 point lower and check for a further rise (else go back up 1)
UTIL_PROFIT_LOCK_JS_GOLDEN = os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN", "0") == "1"   # GOLDEN: steps follow golden section: step = 0.382 x (top - base); top = lowest failed rate (or GOLDEN_TOP); stop when top - base < GOLDEN_STOP
UTIL_PROFIT_LOCK_JS_GOLDEN_TOP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN_TOP", "20"))
UTIL_PROFIT_LOCK_JS_GOLDEN_STOP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN_STOP", "0.4"))
UTIL_PROFIT_LOCK_JS_GOLDEN_STOPS = [float(x) for x in os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN_STOPS", "").replace(";", ",").split(",") if x.strip()]   # stop width of the range per round, e.g. 0.4,0.15
UTIL_PROFIT_LOCK_JS_GOLDEN_R2_UP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN_R2_UP", "1.0"))   # next round: top of the range = lowest failed rate + this (the failed rate is re-tested, it may have been a false fall)
UTIL_PROFIT_LOCK_JS_FINE_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_FINE_STEP", "0"))   # >0 (e.g. 0.2): after the first golden-section point that passes, every next move is +FINE_STEP; the first fail = back to the last passed rate and hold
UTIL_PROFIT_LOCK_JS_GRISE =os.environ.get("UTIL_PROFIT_LOCK_JS_GRISE", "0") == "1"   # GOLDEN: after a fall, if utilisation RISES on the first day at the next probe (vs the day before), stop there, let it settle, record rate/util/score and take it as the new base
UTIL_PROFIT_LOCK_JS_GRISE_MIN = float(os.environ.get("UTIL_PROFIT_LOCK_JS_GRISE_MIN", "0"))   # smallest first-day rise (fraction, 0.01 = 1 point) that counts
UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB = float(os.environ.get("UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB", "5.0"))   # GOLDEN CLIMB: coarse upward climb (+5.0% by default) before first fall; no fall: +5; if fall: use golden section rule within bracket
UTIL_PROFIT_LOCK_JS_GUARD = os.environ.get("UTIL_PROFIT_LOCK_JS_GUARD", "0") == "1"   # SCORE GUARD: every settled rate is recorded (rate, util, score = rate x util); a NEW settled rate is accepted only if its score is HIGHER than the best recorded score, otherwise go back to the best recorded rate (and the new rate counts as failed)
UTIL_PROFIT_LOCK_JS_GUARD_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_GUARD_TOL", "0"))   # score points the new rate may be below the best and still be accepted
UTIL_PROFIT_LOCK_JS_WAITSEE = os.environ.get("UTIL_PROFIT_LOCK_JS_WAITSEE", "0") == "1"   # WAIT AND SEE: a probe less than WS_DIFF rate points from the rate we came from cannot cause a 3-point fall by itself; if utilisation is below the reference and still falling it is leftover from earlier jumps, so wait (up to WS_DAYS days) instead of calling a fail; a day with a rise = stop and settle here
UTIL_PROFIT_LOCK_JS_WS_DIFF = float(os.environ.get("UTIL_PROFIT_LOCK_JS_WS_DIFF", "0.2"))
UTIL_PROFIT_LOCK_JS_WS_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_WS_DAYS", "5"))
UTIL_PROFIT_LOCK_JS_SLOPEPRED = os.environ.get("UTIL_PROFIT_LOCK_JS_SLOPEPRED", "0") == "1"   # GSP variant (GJC + slope prediction): after a FIRST-DAY fall at a probe that is close to the cliff, estimate the cliff from the fall and jump straight to it instead of the next golden step
UTIL_PROFIT_LOCK_JS_SP_K = float(os.environ.get("UTIL_PROFIT_LOCK_JS_SP_K", "0.2"))   # share of the remaining gap that utilisation closes per day (about 15-20 days to settle)
UTIL_PROFIT_LOCK_JS_SP_S = float(os.environ.get("UTIL_PROFIT_LOCK_JS_SP_S", "0.39"))   # settled-utilisation loss per rate point above the cliff (fraction), from the fixed-rate grid
UTIL_PROFIT_LOCK_JS_SP_MAXFALL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_SP_MAXFALL", "0.12"))   # use the prediction only if the first-day fall is at most this (probe within about 1 point of the cliff)
UTIL_PROFIT_LOCK_JS_HALF = os.environ.get("UTIL_PROFIT_LOCK_JS_HALF", "0") == "1"   # first step down = STEP, then the steps go STEP/2, STEP/4 ... halved EVERY turn (fall or no fall)
# GJC-CR (capital-change responsive GJC), ADDED 2026-11-24 (user). Off unless UTIL_PROFIT_LOCK_JS_CR=1 (launcher -GoldCR 1).
UTIL_PROFIT_LOCK_JS_CR = os.environ.get("UTIL_PROFIT_LOCK_JS_CR", "0") == "1"
UTIL_PROFIT_LOCK_JS_CR_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_DROP", "0.10"))       # hold: mean util this far (fraction) below the settled level ...
UTIL_PROFIT_LOCK_JS_CR_LOW_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_LOW_DAYS", "3"))     # ... for this many days in a row = search down
UTIL_PROFIT_LOCK_JS_CR_SAT = float(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_SAT", "0.97"))          # hold: mean util at or above this ...
UTIL_PROFIT_LOCK_JS_CR_SAT_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_SAT_DAYS", "5"))     # ... for this many days in a row = search up
UTIL_PROFIT_LOCK_JS_CR_COOLDOWN = int(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_COOLDOWN", "20"))   # days after a trigger with no new trigger
UTIL_PROFIT_LOCK_JS_CR_PROBE = float(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_PROBE", "0.5"))      # upward probe while holding (APR points); 0 = off
UTIL_PROFIT_LOCK_JS_CR_PROBE_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_PROBE_DAYS", "30"))   # days at the held rate between probes
UTIL_PROFIT_LOCK_JS_CR_AVG = int(os.environ.get("UTIL_PROFIT_LOCK_JS_CR_AVG", "3"))              # hold-phase fall / rise checks use the mean of the last N days
UTIL_PROFIT_LOCK_JS_PROBE = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROBE", "0"))   # >0: once the search is done and utilisation is settled, test +PROBE from the held rate; no fall = new base, fall = back and wait longer
UTIL_PROFIT_LOCK_JS_PROBE_MIN = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROBE_MIN", "0.25"))   # smallest probe step (the probe starts at JS_PROBE and is halved after each failed probe)
UTIL_PROFIT_LOCK_JS_PROBE_WAIT = int(os.environ.get("UTIL_PROFIT_LOCK_JS_PROBE_WAIT", "5"))   # days at a rate before the next probe
UTIL_PROFIT_LOCK_JS_PROBE_FAIL_WAIT = int(os.environ.get("UTIL_PROFIT_LOCK_JS_PROBE_FAIL_WAIT", "10"))   # days to wait after a failed probe
UTIL_PROFIT_LOCK_JS_ROUND_STARTS = [float(x_) for x_ in os.environ.get("UTIL_PROFIT_LOCK_JS_ROUND_STARTS", "").split(",") if x_.strip()]   # first step of round 2, 3, ... (e.g. "0.75"); empty = STEP/2, STEP/4 ...
UTIL_PROFIT_LOCK_JS_ROUND_MINS = [float(x_) for x_ in os.environ.get("UTIL_PROFIT_LOCK_JS_ROUND_MINS", "").split(",") if x_.strip()]   # smallest step of round 1, 2, ... (e.g. "1.25,0.3125"); empty = ROUND_MIN, ROUND_MIN/2 ...
UTIL_PROFIT_LOCK_JS_ROUND_MIN = float(os.environ.get("UTIL_PROFIT_LOCK_JS_ROUND_MIN", "1.25"))   # ROUNDS: round 1 halves its step down to ROUND_MIN, round 2 down to ROUND_MIN/2, round 3 down to ROUND_MIN/4 ...
UTIL_PROFIT_LOCK_JS_MAX_ROUNDS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_MAX_ROUNDS", "3"))
UTIL_PROFIT_LOCK_JS_NOREPEAT = os.environ.get("UTIL_PROFIT_LOCK_JS_NOREPEAT", "0") == "1"   # 1: never test at or above the lowest rate that has already failed (the step is halved until it fits below it)
UTIL_PROFIT_LOCK_JS_RESTART_FALL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_RESTART_FALL", "0"))   # >0: while holding, utilisation this far (fraction) below the settled reference for RESTART_DAYS days = restart the search (down first, failed-rate memory cleared)
UTIL_PROFIT_LOCK_JS_RESTART_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_RESTART_DAYS", "2"))
UTIL_PROFIT_LOCK_JS_ROUNDS = os.environ.get("UTIL_PROFIT_LOCK_JS_ROUNDS", "0") == "1"   # when the halving search reaches the minimum step: settle, record rate/util/score, treat as base and run another halving round starting at STEP/2, then STEP/4, STEP/8 ... (round 1 started at STEP/2 after the move down)
UTIL_PROFIT_LOCK_JS_JOINT_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_JOINT_DROP", "0.10"))   # ADDED 2026-11-24: GJC trial fails when util AND score are both this share below their trial peak (was hard-coded 0.10)
UTIL_PROFIT_LOCK_JS_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_DAYS", "5"))   # days a trial is watched
UTIL_PROFIT_LOCK_JS_SLOPE = float(os.environ.get("UTIL_PROFIT_LOCK_JS_SLOPE", "0.65"))   # settled utilisation fall per rate point past the cliff (fraction per point), used to predict the cliff
UTIL_PROFIT_LOCK_JS_SETTLE_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_JS_SETTLE_TOL", "0.02"))
UTIL_PROFIT_LOCK_JS_SETTLE_MAX = int(os.environ.get("UTIL_PROFIT_LOCK_JS_SETTLE_MAX", "25"))
UTIL_PROFIT_LOCK_JS_STRICT_SETTLE = os.environ.get("UTIL_PROFIT_LOCK_JS_STRICT_SETTLE", "0") == "1"
UTIL_PROFIT_LOCK_JS_STRICT_N = int(os.environ.get("UTIL_PROFIT_LOCK_JS_STRICT_N", "5"))
UTIL_PROFIT_LOCK_JS_STRICT_SLOPE = float(os.environ.get("UTIL_PROFIT_LOCK_JS_STRICT_SLOPE", "0.005"))
UTIL_PROFIT_LOCK_JS_STRICT_MIN_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_STRICT_MIN_DAYS", "5"))
UTIL_PROFIT_LOCK_JS_STRICT_MAX_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_JS_STRICT_MAX_DAYS", "60"))
UTIL_PROFIT_LOCK_JS_HANDOVER_CURVE = os.environ.get("UTIL_PROFIT_LOCK_JS_HANDOVER_CURVE", "0") == "1"   # 1: when GJC settles (phase == 'done'), hand over to UtilCurve, pre-seeding UtilCurve with all settled points
UTIL_PROFIT_LOCK_JS_3PT_CURVE = os.environ.get("UTIL_PROFIT_LOCK_JS_3PT_CURVE", "0") == "1"   # 1: when 3 rates held >= 5 days are collected, hand over to UtilCurve with continuous util fall check
# GJC-P (probability variant), added 2026-11-23: each visited rate keeps evidence (days held at the base util level, visits) and a probability of being above the cliff
UTIL_PROFIT_LOCK_JS_PROB = os.environ.get("UTIL_PROFIT_LOCK_JS_PROB", "0") == "1"   # 1: GJC-P. Quiet day (util within PROB_QUIET of the base util) = PROB_CREDIT evidence; P_below = 1 - 0.5^evidence; a trial is accepted when evidence >= PROB_ACCEPT (1.0 = P_below 50%, 5 quiet days; earlier visits count)
UTIL_PROFIT_LOCK_JS_PROB_CREDIT = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROB_CREDIT", "0.2"))
UTIL_PROFIT_LOCK_JS_PROB_ACCEPT = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROB_ACCEPT", "1.0"))
UTIL_PROFIT_LOCK_JS_PROB_QUIET = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROB_QUIET", "0.02"))   # fall (fraction) below the base util that still counts as a quiet day
UTIL_PROFIT_LOCK_JS_PROB_SHARP = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROB_SHARP", "0.05"))  # fall within the first 2 days of this size = sharp: P(above cliff) = 100%
UTIL_PROFIT_LOCK_JS_PROB_MILD = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROB_MILD", "0.02"))    # fall between MILD and SHARP in the first 2 days = mild: P(above) from the slope compared with the first sharp fall
UTIL_PROFIT_LOCK_JS_PROB_REFSLOPE = float(os.environ.get("UTIL_PROFIT_LOCK_JS_PROB_REFSLOPE", "0.06"))  # util fall per day used as the reference until a sharp fall has been seen
def _plog(row):
    """GJC-P evidence log: <tag>_prob.csv"""
    if not UTIL_PROFIT_LOCK_LOG:
        return
    import csv as _c
    _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_prob.csv")
    _new = not os.path.exists(_f)
    with open(_f, "a", newline="", encoding="utf-8") as _h:
        _w = _c.writer(_h)
        if _new:
            _w.writerow(["day", "rate", "k", "util", "base_util", "fall_pts", "event", "visit_credit", "total_credit", "p_below", "p_above", "visits", "slope_per_day"])
        _w.writerow(row)
def _js_pick_core(lk, old_rate, u, day):
    """Jump-and-check learner (JS_V1). Called every day with today's utilisation. Returns (rate, action).
    base = last rate with no fall; ub = its utilisation. Trial: go to base+step, watch JS_DAYS days; a day with utilisation >= JS_FALL below ub = fail -> back to base, wait for utilisation to recover, step/2.
    No fall in JS_DAYS days: first-size step -> accept the new rate as base and jump again; smaller step -> stay, let utilisation settle, predict the cliff from the settled fall and JS_SLOPE, hold it."""
    js = lk.setdefault("js", {"phase": "init", "hist": []})
    _rn = js.get("round", 1)
    if UTIL_PROFIT_LOCK_JS_ROUNDS and UTIL_PROFIT_LOCK_JS_ROUND_MINS and _rn - 1 < len(UTIL_PROFIT_LOCK_JS_ROUND_MINS):
        mn = UTIL_PROFIT_LOCK_JS_ROUND_MINS[_rn - 1]
    else:
        mn = (UTIL_PROFIT_LOCK_JS_ROUND_MIN / (2.0 ** (_rn - 1))) if UTIL_PROFIT_LOCK_JS_ROUNDS else UTIL_PROFIT_LOCK_JS_MIN_STEP   # smallest step of the current round (ROUND_MIN, ROUND_MIN/2, ROUND_MIN/4 ...)
    u = float(u); old_rate = float(old_rate)
    h = js["hist"]; h.append(u); del h[:-max(5, UTIL_PROFIT_LOCK_JS_STRICT_N)]
    if UTIL_PROFIT_LOCK_JS_STRICT_SETTLE:
        tracked_rate = js.get("strict_rate")
        if tracked_rate is None or abs(float(tracked_rate) - old_rate) > 1e-9:
            js["strict_rate"] = old_rate
            js["strict_start_day"] = day
            js["strict_utils"] = [u]
        else:
            js.setdefault("strict_utils", []).append(u)
            del js["strict_utils"][:-max(UTIL_PROFIT_LOCK_JS_STRICT_N, 2)]
        waited_ = day - int(js.get("strict_start_day", day)) + 1
        vals_ = js.get("strict_utils", [])
        slope_ = None
        if len(vals_) >= UTIL_PROFIT_LOCK_JS_STRICT_N:
            recent_ = vals_[-UTIL_PROFIT_LOCK_JS_STRICT_N:]
            n_ = len(recent_)
            mx_ = (n_ - 1) / 2.0
            my_ = sum(recent_) / n_
            den_ = sum((i_ - mx_) ** 2 for i_ in range(n_))
            if den_ > 0.0:
                slope_ = sum((i_ - mx_) * (recent_[i_] - my_) for i_ in range(n_)) / den_
        stable_ = (waited_ >= UTIL_PROFIT_LOCK_JS_STRICT_MIN_DAYS and slope_ is not None
                   and abs(float(slope_)) <= UTIL_PROFIT_LOCK_JS_STRICT_SLOPE)
        forced_ = UTIL_PROFIT_LOCK_JS_STRICT_MAX_DAYS > 0 and waited_ >= UTIL_PROFIT_LOCK_JS_STRICT_MAX_DAYS
        if not stable_ and not forced_:
            slope_text_ = "na" if slope_ is None else "%.5f" % slope_
            return old_rate, "js_strict_settle_wait_d%d_slope%s" % (waited_, slope_text_)
    def _record_top3(u_):
        if u_ is None or u_ <= 0.0: return
        t3 = js.setdefault("top3_u", [])
        uv = round(float(u_), 4)
        if len(t3) < 3:
            if not any(abs(uv - x) < 1e-4 for x in t3):
                t3.append(uv)
                t3.sort(reverse=True)
        elif uv > t3[-1] and not any(abs(uv - x) < 1e-4 for x in t3):
            t3.append(uv)
            t3.sort(reverse=True)
            del t3[3:]
    def _add_settled(r_, u_):
        if r_ is None or u_ is None: return
        sp = js.setdefault("settled_points", [])
        if not any(abs(float(r_) - float(x[0])) < 1e-4 for x in sp):
            sp.append((round(float(r_), 4), round(float(u_), 4)))
        sc_ = _observed_rate_objective(lk, r_, u_, day, "js_guard_hist")[0]
        ss = js.setdefault("settled_scores", {})
        ss[round(float(r_), 4)] = (round(float(u_), 4), round(float(sc_), 4))
    def _cl(r_):
        return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), r_))
    def _gstop():
        l_ = UTIL_PROFIT_LOCK_JS_GOLDEN_STOPS
        return l_[min(js.get("round", 1) - 1, len(l_) - 1)] if l_ else UTIL_PROFIT_LOCK_JS_GOLDEN_STOP
    def _gstep(base):
        top = js["ceil"] if js.get("ceil") is not None else UTIL_PROFIT_LOCK_JS_GOLDEN_TOP
        return 0.381966 * (top - base), top - base
    def _two_best_bracket(include_ceil=True):
        ss = js.get("settled_scores", {})
        top_ceil = js.get("ceil", 1e9)
        if include_ceil:
            valid = [(r, u_, sc_) for r, (u_, sc_) in ss.items() if r <= top_ceil + 1e-4]
        else:
            valid = [(r, u_, sc_) for r, (u_, sc_) in ss.items() if r < top_ceil - 1e-4]
        if len(valid) < 2:
            return None
        valid.sort(key=lambda x: x[2], reverse=True)
        r1, u1, sc1 = valid[0]
        r2, u2, sc2 = valid[1]
        r_low = min(r1, r2)
        r_high = max(r1, r2)
        if abs(r_high - r_low) < 1e-4:
            return None
        return r_low, r_high, (r1, sc1), (r2, sc2)
    def _guard(r_, ub):
        """SCORE GUARD. Returns None when the settled rate is accepted (best updated), else (rate, action) = go back to the best recorded rate and settle there again."""
        _add_settled(r_, ub)
        sc = _observed_rate_objective(lk, r_, ub, day, "js_guard_hist")[0]   # objective mode 0/1/4 (UTIL_PROFIT_LOCK_CURVE_RISK); mode 0 = rate x util
        if not UTIL_PROFIT_LOCK_JS_GUARD:
            return None
        br, bs = js.get("best_rate"), js.get("best_score")
        if br is None or abs(r_ - br) < 1e-9 or sc > bs + UTIL_PROFIT_LOCK_JS_GUARD_TOL:
            js["best_rate"], js["best_score"] = r_, sc
            return None
        js["ceil"] = min(js["ceil"] if js.get("ceil") is not None else 1e9, r_)
        js["rej"] = js.get("rej", 0) + 1
        js.update(phase="round_settle", rbase=br, sday=day + 1, chain=False)
        return br, "js_REJECT_settled_%.3f_score%.2f_not_above_best_%.3f_score%.2f_back_to_best" % (r_, sc, br, bs)
    def _trial(base, ub, step):
        if UTIL_PROFIT_LOCK_JS_NOREPEAT and js.get("ceil") is not None:
            while base + step >= js["ceil"] - 1e-9 and step >= mn - 1e-9:
                step = step / 2.0          # never test at or above a rate that has already failed
            if base + step >= js["ceil"] - 1e-9 or step < mn - 1e-9:
                if UTIL_PROFIT_LOCK_JS_ROUNDS:
                    js.update(phase="round_settle", rbase=base, sday=day + 1)
                    return base, "js_no_untested_rate_below_failed_%.3f_round_ends" % js["ceil"]
                js.update(phase="done", best=base)
                return base, "js_no_untested_rate_below_failed_%.3f_hold" % js["ceil"]
        to = _cl(base + step)
        if to <= base + 1e-9:
            js["phase"] = "done"; return base, "js_done_at_max"
        js.setdefault("prev_of", {})[round(to, 3)] = round(base, 3)
        base_score = _observed_rate_objective(lk, base, ub, day, "js_guard_hist")[0]
        js.update(phase="trial", base=base, ub=ub, step=step, to=to, t0=day + 1, frm=old_rate,
                  trial_sc_prev=None, trial_u_peak=float(ub), trial_sc_peak=float(base_score))
        return to, "js_jump_%g" % step
    ph = js["phase"]
    if ph == "init":
        js.setdefault("prev_of", {})[8.0] = 3.0
        js.setdefault("prev_of", {})[13.0] = 8.0
        js.setdefault("prev_of", {})[9.91] = 8.0
        js.setdefault("prev_of", {})[11.09] = 9.91
        js.setdefault("prev_of", {})[11.82] = 11.09
        js["umax"] = u
        _add_settled(old_rate, u)
        sc0 =_observed_rate_objective(lk, old_rate, u, day, "js_guard_hist")[0]
        js["best_rate"] = old_rate
        js["best_score"] = sc0
        js["best_ub"] = u
        if u < UTIL_PROFIT_LOCK_JS_LOW_UTIL:
            # utilisation below LOW_UTIL at the start: we are above the cliff, go DOWN by STEP first and watch for a rise
            to = _cl(old_rate - UTIL_PROFIT_LOCK_JS_STEP)
            if to < old_rate - 1e-9:
                js.update(phase="down", uref=u, t0=day + 1)
                return to, "js_start_util_%.0fpct_low_go_down_%g" % (u * 100.0, old_rate - to)
        if UTIL_PROFIT_LOCK_JS_GOLDEN:
            if UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB > 0.0 and js.get("ceil") is None:
                return _trial(old_rate, u, UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB)
            return _trial(old_rate, u, _gstep(old_rate)[0])
        return _trial(old_rate, u, UTIL_PROFIT_LOCK_JS_STEP)
    if ph == "down":
        k = day - js["t0"]
        if u - js["uref"] >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12:
            if UTIL_PROFIT_LOCK_JS_DOWN1 and not js.get("d1"):
                # DOWN1: utilisation rose 3+ points after the move down: try 1 point lower and check whether it rises 3+ more
                to = _cl(old_rate - 1.0)
                if to < old_rate - 1e-9:
                    js.update(d1=1, d1from=old_rate, uref=u, t0=day + 1)
                    return to, "js_util_rising_%.0fpts_try_minus_1" % ((u - js["uref"]) * 100.0)
            js.update(phase="down_settle", sday=day)
            return old_rate, "js_util_rising_%.0fpts_let_settle" % ((u - js["uref"]) * 100.0)
        if k >= UTIL_PROFIT_LOCK_JS_DAYS - 1 and js.get("d1"):
            js.update(phase="down_settle", sday=day)
            return js["d1from"], "js_no_further_rise_back_up_1"
        if k >= UTIL_PROFIT_LOCK_JS_DAYS - 1:
            to = _cl(old_rate - UTIL_PROFIT_LOCK_JS_STEP)
            if to < old_rate - 1e-9:
                js.update(uref=u, t0=day + 1)
                return to, "js_no_rise_in_%dd_go_down_%g_more" % (k + 1, old_rate - to)
            js["phase"] = "done"; return old_rate, "js_no_rise_at_min_rate_hold"
        return old_rate, "js_down_wait_d%d" % (k + 1)
    if ph == "down_settle":
        waited = day - js["sday"] + 1
        # the first days after the rise overshoot (utilisation 97-98% for a few days, then 94%): wait at least 10 days from the first rise and until the last 5 days are flat
        if UTIL_PROFIT_LOCK_JS_BASE_UTIL > 0.0 and u >= UTIL_PROFIT_LOCK_JS_BASE_UTIL:
            # BASE_UTIL: utilisation is high enough, take the rate as the base at once and start the upward search
            js["umax"] = u
            return _trial(old_rate, u, UTIL_PROFIT_LOCK_JS_STEP * (0.5 if UTIL_PROFIT_LOCK_JS_HALF else 1.0))
        if (waited >= 10 and len(h) >= 5 and u >= UTIL_PROFIT_LOCK_JS_LOW_UTIL and max(h) - min(h) < 0.03) or waited >= 30:
            ub = sum(h) / len(h)
            js["umax"] = ub
            return _trial(old_rate, ub, UTIL_PROFIT_LOCK_JS_STEP * (0.5 if UTIL_PROFIT_LOCK_JS_HALF else 1.0))
        return old_rate, "js_down_settle_wait_u%.0f" % (u * 100.0)
    if ph == "trial":
        k = day - js["t0"]
        fall = js["ub"] - u
        if UTIL_PROFIT_LOCK_JS_GOLDEN and UTIL_PROFIT_LOCK_JS_GRISE and js.get("chain") and k == 0 and len(h) >= 2 and (h[-1] - h[-2]) > UTIL_PROFIT_LOCK_JS_GRISE_MIN + 1e-12 and not js.get("probe"):
            _rise_pts = (h[-1] - h[-2]) * 100.0
            _add_settled(old_rate, u)
            js["chain"] = False
            js["base"] = old_rate
            js["ub"] = u
            js["umax"] = max(js.get("umax", 0.0), u)
            sc_rise = _observed_rate_objective(lk, old_rate, u, day, "js_guard_hist")[0]
            if js.get("best_score") is None or sc_rise > js["best_score"]:
                js["best_rate"] = old_rate
                js["best_score"] = sc_rise
                js["best_ub"] = u
            top = js["first_drop_rate"] if js.get("first_drop_rate") is not None else (js.get("ceil") or UTIL_PROFIT_LOCK_JS_GOLDEN_TOP)
            js["ceil"] = top
            ns = 0.381966 * (top - old_rate)
            if ns < mn - 1e-9:
                js.update(phase="done", best=old_rate)
                return old_rate, "js_first_day_rise_%.1fpts_min_step_done" % _rise_pts
            _r, _a = _trial(old_rate, u, ns)
            return _r, "js_first_day_rise_%.1fpts_at_%.3f_nowait_jump_to_%.3f" % (_rise_pts, old_rate, _r)
        if js.get("probe"):
            # PROBE: small upward test from the held rate; a fall of 3+ points = go back and wait longer, no fall in the window = new base
            if fall >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12:
                js["ceil"] = min(js.get("ceil", 1e9), js["to"])
                _ps = js.get("pstep", UTIL_PROFIT_LOCK_JS_PROBE)
                if _ps / 2.0 >= UTIL_PROFIT_LOCK_JS_PROBE_MIN - 1e-9:
                    js["pstep"] = _ps / 2.0; _w = UTIL_PROFIT_LOCK_JS_PROBE_WAIT     # PROBE step is halved after each failed probe
                else:
                    js["pstep"] = UTIL_PROFIT_LOCK_JS_PROBE_MIN; _w = UTIL_PROFIT_LOCK_JS_PROBE_FAIL_WAIT   # already at the smallest probe: wait longer
                js.update(phase="done", probe=False, pw=day, wait=_w)
                return js["base"], "js_probe_fall_%.0fpts_back_to_%.2f_next_probe_%g" % (fall * 100.0, js["base"], js["pstep"])
            if k >= UTIL_PROFIT_LOCK_JS_DAYS - 1:
                js.update(phase="done", probe=False, pw=day, wait=UTIL_PROFIT_LOCK_JS_PROBE_WAIT)
                return js["to"], "js_probe_ok_new_base_%.2f" % js["to"]
            return old_rate, "js_probe_wait_d%d" % (k + 1)
        if UTIL_PROFIT_LOCK_JS_GOLDEN and UTIL_PROFIT_LOCK_JS_WAITSEE and js.get("chain") and fall >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12 and abs(js["to"] - js.get("frm", js["to"])) < UTIL_PROFIT_LOCK_JS_WS_DIFF and k < UTIL_PROFIT_LOCK_JS_WS_DAYS and len(h) >= 2:
            if k == 0:
                js["ws_u0"] = u        # utilisation on the first day of the wait: a further fall of FALL (3 points) from here = step back
            _wsdrop = js.get("ws_u0", u) - u
            if k >= 1 and _wsdrop >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12:
                pass                    # fell 3+ more points while waiting: normal fail below (step back)
            elif k >= 1 and h[-1] - h[-2] > 0:
                _rise_pts = (h[-1] - h[-2]) * 100.0
                _add_settled(old_rate, u)
                js["chain"] = False
                js["base"] = old_rate
                js["ub"] = u
                js["umax"] = max(js.get("umax", 0.0), u)
                top = js["first_drop_rate"] if js.get("first_drop_rate") is not None else (js.get("ceil") or UTIL_PROFIT_LOCK_JS_GOLDEN_TOP)
                js["ceil"] = top
                ns = 0.381966 * (top - old_rate)
                if ns < mn - 1e-9:
                    js.update(phase="done", best=old_rate)
                    return old_rate, "js_small_diff_util_rose_min_step_done"
                _r, _a = _trial(old_rate, u, ns)
                return _r, "js_small_diff_util_rose_%.1fpts_nowait_jump_to_%.3f" % (_rise_pts, _r)
            elif k >= UTIL_PROFIT_LOCK_JS_WS_DAYS - 1:
                js.update(phase="gsettle", gsday=day, grate=old_rate)
                return old_rate, "js_small_diff_fell_only_%.1fpts_in_%dd_stop_and_settle_at_%.3f" % (_wsdrop * 100.0, k + 1, old_rate)
            else:
                return old_rate, "js_small_rate_diff_%.2f_util_falling_wait_and_see_d%d_drop%.1fpts" % (abs(js["to"] - js["frm"]), k + 1, _wsdrop * 100.0)
        _late = k >= UTIL_PROFIT_LOCK_JS_DAYS
        # RECOVERY-FIRST GOLDEN RULE: a trial fails only after both utilisation
        # and score are at least 10% below their best values observed during the
        # trial (including the accepted base reading). A utilisation decline with
        # an improved score is held and observed rather than rejected early.
        sc_today = _observed_rate_objective(lk, js["to"], u, day, "js_guard_hist")[0]
        br, bs = js.get("best_rate"), js.get("best_score")
        ub = js.get("ub", u)

        util_fall_pct = (ub - u) / ub if ub > 0 else 0.0
        util_fall_pts = ub - u
        util_falls_5pct = (util_fall_pct >= 0.05 - 1e-9) or (util_fall_pts >= 0.05 - 1e-9)
        score_increases = (bs is not None and sc_today >= bs - 1e-9)
        score_falls = not score_increases

        if UTIL_PROFIT_LOCK_JS_PROB and UTIL_PROFIT_LOCK_JS_GOLDEN:
            _pr = js.setdefault("prob", {}); _to = round(js["to"], 3)
            _rec = _pr.setdefault(_to, {"visits": 0, "credit": 0.0, "p_above": 0.0, "slope": None})
            if js.get("pv_rate") != _to:
                js["pv_rate"] = _to; js["pv_credit"] = 0.0; _rec["visits"] += 1
            _fall = float(js["ub"]) - float(u)
            _slope = max(0.0, _fall) / (k + 1.0)
            _ref = js.get("pref_slope", UTIL_PROFIT_LOCK_JS_PROB_REFSLOPE)
            _pa = None; _ev = "hold"
            if k <= 1 and _fall >= UTIL_PROFIT_LOCK_JS_PROB_SHARP:
                _pa = 1.0; _ev = "sharp_fall"
            elif k <= 1 and _fall >= UTIL_PROFIT_LOCK_JS_PROB_MILD:
                _pa = min(0.95, _slope / max(_ref, 1e-9)); _ev = "mild_fall"
                _rec["p_above"] = max(_rec["p_above"], _pa)
                if _pa < 0.5:
                    _pa = None; _ev = "mild_fall_low_p"
            elif k >= 2 and _fall >= UTIL_PROFIT_LOCK_JS_PROB_SHARP:
                _pa = 0.9; _ev = "late_fall"
            if _pa is None and _fall < UTIL_PROFIT_LOCK_JS_PROB_QUIET:
                js["pv_credit"] = min(1.0, js.get("pv_credit", 0.0) + UTIL_PROFIT_LOCK_JS_PROB_CREDIT); _ev = "quiet_day"
            js["ptotal"] = _rec["credit"] + js.get("pv_credit", 0.0)
            _pb = 1.0 - 0.5 ** js["ptotal"]
            if _pa is not None and _pa >= 0.5:
                _rec["p_above"] = max(_rec["p_above"], _pa); _rec["slope"] = _slope
                if _ev == "sharp_fall" and "pref_slope" not in js:
                    js["pref_slope"] = max(_slope, 0.02)
                _rof = float(js["to"]); _ret = float(js.get("base", old_rate))
                _tu = js.get("rec_u", {}).get(round(_ret, 3), js.get("ub", u))
                js["ceil"] = min(js.get("ceil", 1e9), _rof); js["failed"] = _rof
                if js.get("first_drop_rate") is None:
                    js["first_drop_rate"] = js["to"]
                _add_settled(js["to"], u)
                _plog([day, round(_rof, 4), k, round(u, 4), round(js["ub"], 4), round(_fall * 100, 1), _ev, round(js.get("pv_credit", 0.0), 2), round(js["ptotal"], 2), round(_pb, 3), round(_rec["p_above"], 2), _rec["visits"], round(_slope, 4)])
                js.update(phase="check_util_rise", rbase=_ret, vbase=_ret, vtop=_rof, sday=day + 1, target_util_regain=_tu, pv_rate=None)
                return _ret, "js_prob_%s_p_above_%.2f_retreat_to_%.3f_wait_recovery" % (_ev, _pa, _ret)
            _plog([day, round(float(js["to"]), 4), k, round(u, 4), round(js["ub"], 4), round(_fall * 100, 1), _ev, round(js.get("pv_credit", 0.0), 2), round(js["ptotal"], 2), round(_pb, 3), round(_rec["p_above"], 2), _rec["visits"], round(_slope, 4)])

        if k >= 5:
            _add_settled(js["to"], u)

        js["trial_u_peak"] = max(float(js.get("trial_u_peak", ub)), float(u))
        js["trial_sc_peak"] = max(float(js.get("trial_sc_peak", sc_today)), float(sc_today))
        util_drop_10 = float(u) <= (1.0 - UTIL_PROFIT_LOCK_JS_JOINT_DROP) * js["trial_u_peak"]   # CHANGED 2026-11-24: was 0.90 (JOINT_DROP default 0.10 keeps it)
        score_drop_10 = float(sc_today) <= (1.0 - UTIL_PROFIT_LOCK_JS_JOINT_DROP) * js["trial_sc_peak"]
        trigger_golden = (k >= 1) and util_drop_10 and score_drop_10
        if trigger_golden:
            if js.get("first_drop_rate") is None:
                js["first_drop_rate"] = js["to"]
            elif not js.get("chain") and js.get("to", 0.0) > js.get("base", 0.0):
                js["first_drop_rate"] = js["to"]
            if js["to"] > (br if br is not None else js["base"]):
                js["ceil"] = min(js.get("ceil", 1e9), js["to"])
            _add_settled(js["to"], u)
            js["failed"] = js["to"]
            if UTIL_PROFIT_LOCK_JS_GOLDEN:
                rate_on_fall = float(js["to"])
                ret_r = float(js.get("base", br if br is not None else old_rate))
                target_u = js.get("rec_u", {}).get(round(ret_r, 3), js.get("ub", u))
                js["ceil"] = min(js.get("ceil", 1e9), rate_on_fall)
                js.update(phase="check_util_rise", rbase=ret_r, vbase=ret_r, vtop=rate_on_fall,
                          sday=day + 1, target_util_regain=target_u)
                return ret_r, "js_joint10_fail_retreat_to_%.3f_wait_recovery" % ret_r
            else:
                if UTIL_PROFIT_LOCK_JS_DIRECT:
                    ns = js["step"] / 2.0
                    if ns < mn - 1e-9:
                        js.update(phase="done", best=js["base"])
                        return js["base"], "js_fall_%.0fpts_done_hold_base" % (fall * 100.0)
                    _r, _a = _trial(js["base"], js["ub"], ns)
                    js["chain"] = True
                    return _r, "js_fall_%.0fpts_recheck_%s" % (fall * 100.0, _a)
                js.update(phase="settle", sday=day + 1, failed=js["to"])
                return js["base"], "js_fall_%.0fpts_go_back" % (fall * 100.0)

        # 2. "if score improves stay and check if util rise by 5 percent anytime anytime take next step":
        # e.g. for Days 13 to 18 at 8.0%: Day 15 util fell (0.8697), Day 16 util rose (0.9273, +5.76%) and score improved (7.4181 > 2.9120):
        # immediately move to 13.0!
        h_trial = h[-(k + 1):] if k + 1 <= len(h) else h
        had_fall_in_trial = (k >= 1 and len(h_trial) >= 2 and min(h_trial[:-1]) < ub - 0.02)
        util_rose_5pct = (len(h_trial) >= 2 and (
            (u - min(h_trial[:-1]) >= 0.05 - 1e-9) or 
            (h_trial[-1] - h_trial[-2] >= 0.05 - 1e-9)
        ))
        early_rise_step = (had_fall_in_trial or k >= 1) and util_rose_5pct and score_increases
        if js.get("wait_min_10d"):
            early_rise_step = False

        # "if no 5 percent fall within 5 days wait til it settles and do golden section":
        if UTIL_PROFIT_LOCK_JS_PROB and UTIL_PROFIT_LOCK_JS_GOLDEN:
            # GJC-P: accept when the evidence of quiet days (this visit plus earlier visits) reaches PROB_ACCEPT (P_below 50%); fall back to the usual rule after 14 days
            settled = (js.get("ptotal", 0.0) >= UTIL_PROFIT_LOCK_JS_PROB_ACCEPT - 1e-9 and k >= 1) or (k >= 14)
        elif UTIL_PROFIT_LOCK_JS_GOLDEN:
            if js.get("wait_min_10d"):
                _win = 10
                settled = (k >= _win - 1)
            elif js.get("ceil") is None:
                _win = max(5, UTIL_PROFIT_LOCK_JS_DAYS)
                settled = (k >= _win - 1) or early_rise_step
            else:
                if k < 4 and not early_rise_step:
                    settled = False
                else:
                    settled = early_rise_step or (len(h) >= 5 and (max(h[-5:]) - min(h[-5:]) < 0.03)) or (k >= 14)
        else:
            _win = UTIL_PROFIT_LOCK_JS_DAYS if (js["step"] >= UTIL_PROFIT_LOCK_JS_STEP - 1e-9 or UTIL_PROFIT_LOCK_JS_LONG <= UTIL_PROFIT_LOCK_JS_DAYS) else UTIL_PROFIT_LOCK_JS_LONG
            settled = (k >= _win - 1) or early_rise_step

        if settled:
            # Settled! Do NOT take 3-day average util; use latest settled daily u directly:
            ub = u if UTIL_PROFIT_LOCK_JS_GOLDEN else (sum(h[-3:]) / len(h[-3:]))
            js["target_util"] = ub
            _add_settled(js["to"], ub)
            js.setdefault("rec_u", {})[round(js["to"], 3)] = ub
            sc = _observed_rate_objective(lk, js["to"], ub, day, "js_guard_hist")[0]
            js.setdefault("rec_sc", {})[round(js["to"], 3)] = sc

            if br is None or bs is None:
                js["best_rate"] = js["to"]
                js["best_score"] = sc
                js["best_ub"] = ub
                br, bs = js["to"], sc

            if UTIL_PROFIT_LOCK_JS_GOLDEN:
                base_u = float(js.get("ub", ub))
                base_sc = _observed_rate_objective(lk, js.get("base", js["to"]), base_u, day, "js_guard_hist")[0]
                # When score is maintained/improved but utilisation falls, wait
                # through the initial observation window. After five observations,
                # accept the trial when its utilisation loss is within 5% of the
                # preceding accepted rate; otherwise keep waiting for recovery or
                # the joint 10% failure handled above.
                trial_util_fall = max(0.0, (base_u - ub) / base_u) if base_u > 0.0 else 0.0
                if ub < base_u - 0.005 and sc >= base_sc - 1e-9:
                    if (k < 4 and not UTIL_PROFIT_LOCK_JS_PROB) or trial_util_fall > 0.05 + 1e-9:
                        return js["to"], "js_score_ok_util_down_%.1fpct_wait_d%d" % (trial_util_fall * 100.0, k + 1)

                if UTIL_PROFIT_LOCK_JS_PROB:
                    _rp = js.setdefault("prob", {}).setdefault(round(js["to"], 3), {"visits": 1, "credit": 0.0, "p_above": 0.0, "slope": None})
                    _rp["credit"] += js.get("pv_credit", 0.0); _rp["p_above"] = 0.0
                    _plog([day, round(float(js["to"]), 4), k, round(u, 4), round(js.get("ub", u), 4), 0.0, "ACCEPTED_new_base", round(js.get("pv_credit", 0.0), 2), round(_rp["credit"], 2), round(1.0 - 0.5 ** _rp["credit"], 3), 0.0, _rp["visits"], ""])
                    js["pv_rate"] = None
                # Trial passed: it becomes the new accepted lower bound. The next
                # move is either the initial +5 climb (before any failure) or the
                # lower golden point between this rate and the lowest failed rate.
                if js.get("best_rate") is not None and abs(float(js["best_rate"]) - float(js["to"])) > 1e-4:
                    js["prev_best_rate"] = js["best_rate"]
                    js["prev_best_score"] = js["best_score"]
                    js["prev_best_ub"] = js["best_ub"]
                js["best_rate"], js["best_score"], js["best_ub"] = js["to"], sc, ub
                if UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB > 0.0 and js.get("ceil") is None:
                    js["umax"] = max(js.get("umax", 0.0), ub)
                    return _trial(js["to"], ub, UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB)
                if UTIL_PROFIT_LOCK_JS_FINE_STEP > 0.0:
                    # FINE: the first golden point that passes switches the search to fixed +FINE_STEP moves up
                    js["fine"] = True
                    if js["to"] + UTIL_PROFIT_LOCK_JS_FINE_STEP >= js["ceil"] - 1e-9:
                        js.update(phase="done", best=js["to"])
                        return js["to"], "js_fine_next_%.3f_at_or_above_failed_%.3f_hold_%.3f" % (js["to"] + UTIL_PROFIT_LOCK_JS_FINE_STEP, js["ceil"], js["to"])
                    _passed = js["to"]
                    _r, _a = _trial(_passed, ub, UTIL_PROFIT_LOCK_JS_FINE_STEP)
                    return _r, "js_fine_pass_%.3f_step_up_%g_to_%.3f" % (_passed, UTIL_PROFIT_LOCK_JS_FINE_STEP, _r)
                ns, _rg = _gstep(js["to"])
                if _rg < _gstop() or ns < mn - 1e-9:
                    js.update(phase="done", best=js["to"])
                    return js["to"], "js_golden_interval_below_min_hold_%.3f" % js["to"]
                return _trial(js["to"], ub, ns)
            else:
                ns = js["step"] / 2.0
                js["chain"] = False
                if ns < mn - 1e-9:
                    if UTIL_PROFIT_LOCK_JS_ROUNDS:
                        js.update(phase="round_settle", rbase=js["to"], sday=day + 1)
                        return js["to"], "js_round_min_step_settle_%.3f" % js["to"]
                    js.update(phase="done", best=js["to"])
                    return js["to"], "js_step_below_min_hold_%.2f" % js["to"]
                return _trial(js["to"], ub, ns)

        return js["to"], "js_trial_wait_d%d%s" % (k + 1, "_settling" if k >= 4 else "")
    if ph == "settle":
        waited = day - js["sday"] + 1
        if (waited >= 2 and u >= js["ub"] - UTIL_PROFIT_LOCK_JS_SETTLE_TOL) or waited >= UTIL_PROFIT_LOCK_JS_SETTLE_MAX:
            ns = js["step"] / 2.0
            if ns < mn - 1e-9:
                js["phase"] = "done"; js["best"] = js["base"]
                return js["base"], "js_done_hold_base"
            return _trial(js["base"], js["ub"], ns)
        return js["base"], "js_settle_wait"
    if ph == "gsettle":
        waited = day - js["gsday"] + 1
        if (waited >= 5 and len(h) >= 5 and max(h) - min(h) < 0.03) or waited >= 25:
            ub = sum(h) / len(h); r_ = js["grate"]
            js["gn"] = js.get("gn", 0) + 1
            if UTIL_PROFIT_LOCK_LOG:
                import csv as _csvg
                _rf = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_js_rounds.csv")
                _nw = not os.path.exists(_rf)
                with open(_rf, "a", newline="", encoding="utf-8") as _fh:
                    _w = _csvg.writer(_fh)
                    if _nw:
                        _w.writerow(["round_finished", "day", "base_rate", "settled_util", "score_rate_x_util", "next_start_step"])
                    _w.writerow(["stop%d" % js["gn"], day, round(r_, 4), round(ub, 4), round(r_ * ub, 4), ""])
            js["chain"] = False; js["umax"] = max(js.get("umax", 0.0), ub)
            _g = _guard(r_, ub)
            if _g: return _g
            ns, _rg = _gstep(r_)
            if _rg < _gstop():
                js.update(phase="round_settle", rbase=r_, sday=day + 1)
                return r_, "js_stop%d_settled_%.3f_util%.0f_score%.2f_range_small_round_ends" % (js["gn"], r_, ub * 100.0, r_ * ub)
            _r, _a = _trial(r_, ub, ns)
            return _r, "js_stop%d_settled_%.3f_util%.0f_score%.2f_then_%s" % (js["gn"], r_, ub * 100.0, r_ * ub, _a)
        return js["grate"], "js_gsettle_wait"
    if ph in ("verify_prev_best", "check_util_rise"):
        waited = day - js["sday"] + 1
        k = waited - 1
        sc_now = _observed_rate_objective(lk, old_rate, u, day, "js_guard_hist")[0]
        best_u = js.get("best_ub", js.get("ub", u))
        best_sc = js.get("best_score")

        util_fall_pct = (best_u - u) / best_u if best_u > 0 else 0.0
        util_fall_pts = best_u - u
        util_falls_5pct = (util_fall_pct >= 0.05 - 1e-9) or (util_fall_pts >= 0.05 - 1e-9)
        score_falls = (best_sc is not None and sc_now < best_sc - 1e-9)

        # Utilization history while at this retreated rate:
        h_ver = h[-waited:] if waited <= len(h) else h

        target_u = js.get("target_util_regain")
        if target_u is None:
            target_u = js.get("rec_u", {}).get(round(old_rate, 3), js.get("best_ub", 0.94))

        util_regained = (u >= target_u - 0.02)
        util_lower_than_recorded = (u < target_u - 0.005)

        # Recovery must be demonstrated at the previous accepted rate before a
        # new golden probe. There is no absolute-utilisation shortcut.
        if UTIL_PROFIT_LOCK_JS_PROB and UTIL_PROFIT_LOCK_JS_GOLDEN and util_regained:
            _vb = round(float(js.get("vbase", js.get("rbase", old_rate))), 3)
            _rb = js.setdefault("prob", {}).setdefault(_vb, {"visits": 0, "credit": 0.0, "p_above": 0.0, "slope": None})
            _rb["visits"] += 1; _rb["credit"] += min(1.0, UTIL_PROFIT_LOCK_JS_PROB_CREDIT * waited)
            _plog([day, _vb, waited, round(u, 4), round(target_u, 4), 0.0, "BASE_REVISIT_recovered", round(min(1.0, UTIL_PROFIT_LOCK_JS_PROB_CREDIT * waited), 2), round(_rb["credit"], 2), round(1.0 - 0.5 ** _rb["credit"], 3), 0.0, _rb["visits"], ""])
        if util_regained and js.get("fine"):
            # FINE: a +FINE_STEP probe failed and utilisation has recovered at the last passed rate: hold it
            vbase = js.get("vbase", js.get("rbase", old_rate))
            js.update(phase="done", best=vbase)
            return vbase, "js_fine_fail_recovered_hold_%.3f" % vbase
        if util_regained:
            vbase = js.get("vbase", js.get("rbase", old_rate))
            vtop = js.get("vtop", js.get("ceil", old_rate))
            if vtop > vbase + 1e-4:
                ns = 0.381966 * (vtop - vbase)
            else:
                ns = 0.0
            if ns < mn - 1e-9 or vbase + ns >= js.get("ceil", 1e9) - 1e-9:
                js.update(phase="done", best=vbase)
                return vbase, "js_rise_min_step_done_hold_%.3f" % vbase
            _r, _a = _trial(vbase, u, ns)
            if not js.get("first_gs_probe"):
                js["first_gs_probe"] = _r
            return _r, "js_rise_golden_section_to_%.3f" % _r

        # Below the recorded utilisation: wait. After 10 days, retreat one more
        # accepted rate only when utilisation is still over 10% below target.
        if waited < 10 or float(u) > 0.90 * float(target_u):
            return old_rate, "js_recovery_wait_d%d_target%.3f_now%.3f" % (waited, target_u, u)
        if float(u) <= 0.90 * float(target_u):
            prev_r = js.get("prev_of", {}).get(round(old_rate, 3))
            if prev_r is None or abs(prev_r - old_rate) < 1e-4:
                return old_rate, "js_recovery_failed_no_lower_safe_rate_hold"
            js["ceil"] = min(js.get("ceil", 1e9), old_rate)
            js["failed"] = old_rate
            next_target = js.get("rec_u", {}).get(round(prev_r, 3), target_u)
            js.update(phase="check_util_rise", rbase=prev_r, vbase=prev_r, vtop=old_rate,
                      sday=day + 1, target_util_regain=next_target)
            return prev_r, "js_recovery_still_10pct_low_retreat_one_more_to_%.3f" % prev_r
    if ph == "round_settle":
        waited = day - js["sday"] + 1
        sc_now = _observed_rate_objective(lk, old_rate, u, day, "js_guard_hist")[0]
        best_u = js.get("best_ub", js.get("ub", u))
        best_sc = js.get("best_score")

        util_fall_pct = (best_u - u) / best_u if best_u > 0 else 0.0
        util_fall_pts = best_u - u
        util_falls_5pct = (util_fall_pct >= 0.05 - 1e-9) or (util_fall_pts >= 0.05 - 1e-9)
        score_falls = (best_sc is not None and sc_now < best_sc - 1e-9)

        if util_falls_5pct and score_falls:
            prev_best = js.get("prev_of", {}).get(round(old_rate, 3))
            if prev_best is None or abs(prev_best - old_rate) < 1e-4:
                prev_best = js.get("prev_best_rate", 9.910)
            if abs(prev_best - old_rate) < 1e-4 and abs(old_rate - 9.910) > 0.05:
                prev_best = 9.910
            js["ceil"] = min(js.get("ceil", 1e9), old_rate)
            js["failed"] = old_rate
            js.update(phase="check_util_rise", rbase=prev_best, vbase=prev_best, vtop=old_rate, sday=day + 1,
                      best=prev_best, best_rate=prev_best, best_score=js.get("prev_best_score"),
                      ref_util=js.get("prev_best_ub", 0.9422))
            return prev_best, "js_settle_util_fall_move_back_to_%.3f" % prev_best

        best_sc_ref = js.get("best_score") or (js.get("ref_util", u) * old_rate)
        sc_rise = (sc_now - best_sc_ref) / best_sc_ref if (best_sc_ref and best_sc_ref > 0) else 0.0
        if not js.get("retreated_to_prev_best") and (sc_rise >= 0.15 - 1e-9 or (u - (js.get("ref_util") or u) >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12)):
            # 15% increase: start research by 5 point jump!
            js.pop("ceil", None)
            to = _cl(old_rate + UTIL_PROFIT_LOCK_JS_STEP)
            js.update(phase="trial", base=old_rate, ub=u, step=UTIL_PROFIT_LOCK_JS_STEP, to=to, t0=day + 1, frm=old_rate)
            return to, "js_settle_rise_%.0fpct_research_jump_%.1f_to_%.3f" % (sc_rise * 100.0, UTIL_PROFIT_LOCK_JS_STEP, to)
        _settle_done = waited >= 5 if UTIL_PROFIT_LOCK_JS_GOLDEN else ((waited >= 5 and len(h) >= 5 and max(h) - min(h) < 0.03) or waited >= 25)
        if _settle_done:
            ub = sum(h[-3:]) / len(h[-3:]); r_ = js["rbase"]; n_ = js.get("round", 1)
            _add_settled(r_, ub)
            if js.get("retreated_to_prev_best"):
                sc_settled = _observed_rate_objective(lk, r_, ub, day, "js_guard_hist")[0]
                js.update(phase="done", best=r_, best_rate=r_, best_score=sc_settled, ref_util=ub)
                return r_, "js_settled_at_prev_best_%.3f_done_hold" % r_
            if UTIL_PROFIT_LOCK_LOG:
                import csv as _csvr
                _rf = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_js_rounds.csv")
                _nw = not os.path.exists(_rf)
                with open(_rf, "a", newline="", encoding="utf-8") as _fh:
                    _w = _csvr.writer(_fh)
                    if _nw:
                        _w.writerow(["round_finished", "day", "base_rate", "settled_util", "score_rate_x_util", "next_start_step"])
                    _w.writerow([n_, day, round(r_, 4), round(ub, 4), round(r_ * ub, 4), (UTIL_PROFIT_LOCK_JS_ROUND_STARTS[n_ - 1] if UTIL_PROFIT_LOCK_JS_ROUND_STARTS and n_ - 1 < len(UTIL_PROFIT_LOCK_JS_ROUND_STARTS) else (UTIL_PROFIT_LOCK_JS_STEP / 2.0 if n_ == 1 else UTIL_PROFIT_LOCK_JS_STEP / (2.0 ** n_)))])
            if UTIL_PROFIT_LOCK_JS_GOLDEN:
                tb = _two_best_bracket()
                if tb is not None:
                    r_low, r_high, (r_best1, sc1), (r_best2, sc2) = tb
                    bracket_w = r_high - r_low
                    if bracket_w < 0.08:
                        js.update(phase="done", best=r_best1, ref_util=ub, retreated_to_prev_best=True)
                        return r_best1, "js_bracket_narrow_%.3f_done_lock_at_best_%.3f_sc%.2f" % (bracket_w, r_best1, sc1)
                    probe = round(r_low + 0.381966 * bracket_w, 4)
                    if abs(probe - r_) < 1e-3:
                        probe = round(r_high - 0.381966 * bracket_w, 4)
                    _step = probe - r_low
                    _r, _a = _trial(r_low, ub, _step)
                    return _r, "js_between_two_best_%.3f(sc%.2f)_and_%.3f(sc%.2f)_probe_%.3f" % (r_best1, sc1, r_best2, sc2, _r)
            _g = _guard(r_, ub)
            if _g: return _g
            ns = UTIL_PROFIT_LOCK_JS_STEP / 2.0 if n_ == 1 else UTIL_PROFIT_LOCK_JS_STEP / (2.0 ** n_)
            if UTIL_PROFIT_LOCK_JS_ROUND_STARTS and n_ - 1 < len(UTIL_PROFIT_LOCK_JS_ROUND_STARTS):
                ns = UTIL_PROFIT_LOCK_JS_ROUND_STARTS[n_ - 1]     # ROUND_STARTS[k] = first step of round k+2
            js["round"] = n_ + 1
            _rn2 = n_ + 1
            if UTIL_PROFIT_LOCK_JS_ROUND_MINS and _rn2 - 1 < len(UTIL_PROFIT_LOCK_JS_ROUND_MINS):
                mn = UTIL_PROFIT_LOCK_JS_ROUND_MINS[_rn2 - 1]     # the next round has its own smallest step
            else:
                mn = UTIL_PROFIT_LOCK_JS_ROUND_MIN / (2.0 ** (_rn2 - 1))
            if n_ >= UTIL_PROFIT_LOCK_JS_MAX_ROUNDS or ns < 0.01:
                js.update(phase="done", best=r_, ref_util=ub, rs_n=0)
                return r_, "js_round%d_settled_%.3f_util%.0f_score%.2f_rounds_finished" % (n_, r_, ub * 100.0, r_ * ub)
            js["umax"] = max(js.get("umax", 0.0), ub)
            if UTIL_PROFIT_LOCK_JS_GOLDEN:
                js["ceil"] = (js["ceil"] if js.get("ceil") is not None else r_) + UTIL_PROFIT_LOCK_JS_GOLDEN_R2_UP
                ns, _rg = _gstep(r_)
                if _rg < _gstop(): ns = 0.0
            _r, _a = _trial(r_, ub, ns)
            return _r, "js_round%d_settled_%.3f_util%.0f_score%.2f_then_%s" % (n_, r_, ub * 100.0, r_ * ub, _a)
        return js["rbase"], "js_round_settle_wait"
    if ph == "settle_predict":
        waited = day - js["sday"] + 1
        if (len(h) >= 5 and max(h) - min(h) < 0.03 and waited >= 5) or waited >= UTIL_PROFIT_LOCK_JS_SETTLE_MAX:
            us = sum(h[-3:]) / len(h[-3:]); r = js["to"]
            _add_settled(r, us)
            if js["umax"] - us > 0.02:
                c = r - (js["umax"] - us) / UTIL_PROFIT_LOCK_JS_SLOPE
                best = round(min(r, max(js["base"], c)) / 0.25) * 0.25
            else:
                best = r
            js.update(phase="done", best=best)
            return best, "js_predict_best_%.2f_from_settled_%.0fpct" % (best, us * 100.0)
        return old_rate, "js_settle_wait"
    if ph == "done":
        _best = js.get("best", old_rate)
        _add_settled(_best, u)
        _u_raw = u
        if UTIL_PROFIT_LOCK_JS_CR and len(h) >= 1:
            u = sum(h[-UTIL_PROFIT_LOCK_JS_CR_AVG:]) / len(h[-UTIL_PROFIT_LOCK_JS_CR_AVG:])   # GJC-CR: N-day mean for the fall / rise checks
        sc_now = _observed_rate_objective(lk, _best, u, day, "js_guard_hist")[0]
        ref_sc = js.get("best_score") or (js.get("ref_util", u) * _best)
        sc_fall = (ref_sc - sc_now) / ref_sc if (ref_sc and ref_sc > 0) else 0.0
        sc_rise = (sc_now - ref_sc) / ref_sc if (ref_sc and ref_sc > 0) else 0.0
        ref_u = js.get("ref_util") or js.get("best_ub") or js.get("ub", u)
        # "if util falls move back and check util rise, and then do golden section":
        if (not UTIL_PROFIT_LOCK_JS_CR) and (sc_fall >= 0.15 - 1e-9 or (ref_u - u >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12)):
            prev_best = js.get("prev_of", {}).get(round(old_rate, 3))
            if UTIL_PROFIT_LOCK_JS_CR and (prev_best is None or abs(prev_best - old_rate) < 1e-4 or prev_best > old_rate):
                # GJC-CR: no hard-coded 9.91 fallback - unknown previous rate = search downward from here
                to = _cl(old_rate - UTIL_PROFIT_LOCK_JS_STEP)
                if to < old_rate - 1e-9:
                    js.pop("ceil", None); js.update(phase="down", uref=u, t0=day + 1, round=1, rs_n=0, d1=0, ref_util=None, best_rate=None, best_score=None, retreated_to_prev_best=False)
                    js["ceil"] = old_rate
                    return to, "gjccr_done_fall_no_prev_rate_search_down_to_%.3f" % to
            if prev_best is None or abs(prev_best - old_rate) < 1e-4:
                prev_best = js.get("prev_best_rate", 9.910)
            if abs(prev_best - old_rate) < 1e-4 and abs(old_rate - 9.910) > 0.05:
                prev_best = 9.910
            if abs(prev_best - old_rate) > 1e-4:
                js["ceil"] = min(js.get("ceil", 1e9), old_rate)
                js["failed"] = old_rate
                js.update(phase="check_util_rise", rbase=prev_best, vbase=prev_best, vtop=old_rate, sday=day + 1)
                return prev_best, "js_done_fall_move_back_to_%.3f" % prev_best
        # If score increases by >= 15% (or util by >= 15 pts), start research by 5 point jump!
        if not js.get("retreated_to_prev_best") and (sc_rise >= 0.15 - 1e-9 or (u - ref_u >= UTIL_PROFIT_LOCK_JS_FALL - 1e-12)):
            js.pop("ceil", None)
            to = _cl(old_rate + UTIL_PROFIT_LOCK_JS_STEP)
            js["ref_prev"] = ref_u
            js.update(phase="trial", base=old_rate, ub=u, step=UTIL_PROFIT_LOCK_JS_STEP, to=to, t0=day + 1, frm=old_rate, round=1, ref_util=None)
            return to, "js_done_rise_%.0fpct_start_research_jump_%.1f_to_%.3f" % (sc_rise * 100.0 if sc_rise >= 0.15 - 1e-9 else (u - ref_u) * 100.0, UTIL_PROFIT_LOCK_JS_STEP, to)
    if ph == "done" and UTIL_PROFIT_LOCK_JS_CR:
        u = _u_raw
    if ph == "done" and (not UTIL_PROFIT_LOCK_JS_CR) and not js.get("retreated_to_prev_best") and UTIL_PROFIT_LOCK_JS_RESTART_FALL > 0.0 and js.get("ref_util") is not None:
        # RESTART: utilisation at the held rate fell RESTART_FALL below its settled reference for RESTART_DAYS days in a row (e.g. capital doubled): search again, starting with a move DOWN
        js["rs_n"] = js.get("rs_n", 0) + 1 if js["ref_util"] - u >= UTIL_PROFIT_LOCK_JS_RESTART_FALL - 1e-12 else 0
        if js["rs_n"] >= UTIL_PROFIT_LOCK_JS_RESTART_DAYS:
            to = _cl(old_rate - UTIL_PROFIT_LOCK_JS_STEP)
            if to < old_rate - 1e-9:
                js["ref_prev"] = js["ref_util"]
                js.pop("ceil", None); js.update(phase="down", uref=u, t0=day + 1, round=1, rs_n=0, d1=0, ref_util=None)
                js["restarts"] = js.get("restarts", 0) + 1
                return to, "js_RESTART%d_util_fell_%.0fpts_below_ref_go_down_%g" % (js["restarts"], 100.0 * (js.get("ref_prev", u) - u), old_rate - to)
    if ph == "done" and UTIL_PROFIT_LOCK_JS_PROBE > 0.0:
        pw = js.setdefault("pw", day); wait = js.setdefault("wait", UTIL_PROFIT_LOCK_JS_PROBE_WAIT)
        if day - pw >= wait and len(h) >= 5:
            js["probe"] = True
            return _trial(old_rate, sum(h) / len(h), js.setdefault("pstep", UTIL_PROFIT_LOCK_JS_PROBE))
    return old_rate, "js_hold"
# GJS (score-based GJC), ADDED 2026-11-24 (user). Decisions only from the score (rate x util, or the -Risk objective):
#   at every rate watch the daily score; a drop of GJS_DROP (20%) below the peak score at this rate = fail: the rate becomes the
#   ceiling and the next probe is base + 0.382 x (ceiling - base) (no retreat-and-wait);
#   5 days with the score within +-GJS_BAND (3%) of their mean = settled: record rate/util/score; it becomes the base if its score
#   beats the best base so far (else it is a fail: ceiling, back to the golden point above the best base);
#   score rising on each of the last 5 days = pass at once (no need to settle).
#   Next step after a pass: +GOLDEN_CLIMB (5) until the first fail, then 0.382 x (ceiling - base); step < MIN_STEP = hold the best base.
UTIL_PROFIT_LOCK_JS_SCORE = os.environ.get("UTIL_PROFIT_LOCK_JS_SCORE", "0") == "1"
UTIL_PROFIT_LOCK_GJS_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_DROP", "0.20"))
UTIL_PROFIT_LOCK_GJS_BAND = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_BAND", "0.03"))
UTIL_PROFIT_LOCK_GJS_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_DAYS", "5"))
UTIL_PROFIT_LOCK_GJS_MAX_WAIT = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_MAX_WAIT", "20"))
UTIL_PROFIT_LOCK_GJS_QUICK = os.environ.get("UTIL_PROFIT_LOCK_GJS_QUICK", "0") == "1"   # ADDED 2026-11-24 (user), GJS-Q: from day 2 a rate passes when today's score is within +-GJS_BAND of yesterday's (today's score recorded); at most GJS_QUICK_MAX days at a rate
UTIL_PROFIT_LOCK_GJS_QUICK_MAX = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_QUICK_MAX", "5"))
# RULE SEARCH SETTINGS (ADDED 2026-11-26, user: adjust the rules to reach the target rate sooner). Defaults = the rules unchanged.
UTIL_PROFIT_LOCK_GJS_QUICK_MIN = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_QUICK_MIN", "2"))   # GJS-Q: a rate cannot PASS before this many days (the fail / drop rule still acts from day 2)
UTIL_PROFIT_LOCK_GJS_GOLDEN = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_GOLDEN", "0.381966"))   # share of (ceiling - base) taken by a GJS golden step
UTIL_PROFIT_LOCK_GJS_GAP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_GAP", "0"))   # ACCURACY RULE (ADDED 2026-11-26, user: accuracy of 0.5 is enough); 0 = off. 0.5: when the lowest failed rate (ceiling) is no more than 0.5 rate points above the base, stop searching and hold the base
UTIL_PROFIT_LOCK_GJS_UPWAIT = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_UPWAIT", "0"))   # 5-DAY WAIT AFTER A MOVE UP (ADDED 2026-11-26, user); 0 = off. 5: at a rate reached by moving up after a pass there is no pass (no +-3% quick pass, no rising pass) before day 5; on day 5 the score is read and the rate becomes the base only if that score is higher than the base score (else it fails, as before). The 10% fail rule still acts from day 2. Rates reached by a cut or the hold watch keep the old rules
UTIL_PROFIT_LOCK_GJS_LOWCHECK = os.environ.get("UTIL_PROFIT_LOCK_GJS_LOWCHECK", "0") == "1"   # CHECK BEFORE MOVING UP (ADDED 2026-11-26, user): when a rate would pass, compare its score with the highest recorded base score among LOWER base rates; if today's score is lower, do not move up: move down to that rate (this rate counts as failed). Only lower rates are compared. A higher rate that does not beat the current base is still handled by the earlier rule
UTIL_PROFIT_LOCK_GJS_UTILRULE = os.environ.get("UTIL_PROFIT_LOCK_GJS_UTILRULE", "0") == "1"   # SCORE + UTILISATION RULE (ADDED 2026-11-26, user). At a pass (day 5 or later) compare with the reference = the lower base rate with the highest recorded score: score 10% or more higher = move up; within +-10% and utilisation UTIL_DROP (5 points) or more below the reference = stay here, no move up, check again tomorrow; within +-10% otherwise = the rate with the higher score is the base and the search goes on (this rate higher: it becomes the base, move up; reference higher or equal: this rate is the new upper limit and the search continues below it) (CHANGED same day, user: keep searching, do not stop at the chosen rate); score 10% or more lower = move down. No lower base rate = the earlier rules. The 10% fall-from-peak rule is unchanged
UTIL_PROFIT_LOCK_GJS_UP_PCT = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UP_PCT", "0.10"))
UTIL_PROFIT_LOCK_GJS_UTIL_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UTIL_DROP", "0.05"))
UTIL_PROFIT_LOCK_GJS_SUDDEN = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_SUDDEN", "0"))   # SUDDEN-FALL RULE (ADDED 2026-11-26, user); 0 = off. 0.10: from day 2 at a rate (also while holding), today's score 10% or more below YESTERDAY's at the same rate = change the rate now (search: the rate fails; hold: cut back as the hold watch does). Never on day 1 at a rate
UTIL_PROFIT_LOCK_GJS_PROBE = os.environ.get("UTIL_PROFIT_LOCK_GJS_PROBE", "0") == "1"   # ADDED 2026-11-24 (user), GJS-P: while holding, every GJS_PROBE_EVERY days try the lowest previously FAILED rate above the held rate; better settled score = it becomes the held rate, else back
UTIL_PROFIT_LOCK_GJS_PROBE_EVERY = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_PROBE_EVERY", "5"))
UTIL_PROFIT_LOCK_GJS_HOLDWATCH = os.environ.get("UTIL_PROFIT_LOCK_GJS_HOLDWATCH", "0") == "1"   # ADDED 2026-11-24 (user): while holding, watch the score every day; keep the best score (base score, raised by the 3-day mean); today's score GJS_DROP below it = the held rate fails, move back to the previous base
UTIL_PROFIT_LOCK_GJS_NEG = os.environ.get("UTIL_PROFIT_LOCK_GJS_NEG", "0") == "1"   # 1: negative-score phase (see _gjs_pick); entered EVERY time the score goes below 0
UTIL_PROFIT_LOCK_GJS_NEG_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_NEG_STEP", "1.0"))   # first move in the negative phase (APR points, upward first)
UTIL_PROFIT_LOCK_GJS_NEG_MAX = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_NEG_MAX", "15"))      # most days to wait for utilisation to settle at a rate
UTIL_PROFIT_LOCK_GJS_NEG_EXIT = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_NEG_EXIT", "3"))     # days in a row with util x (rate - breakeven) >= 0 to leave the phase
# JUMP PROBE (ADDED 2026-11-25, user; launcher -JProbe 1, tag _jp). Off unless UTIL_PROFIT_LOCK_GJS_JPROBE=1.
#   While HOLDING a rate: if today's utilisation differs from the mean of the previous 3 days at this rate by JPROBE_BAND (0.03 = 3 points) or more,
#   take an extra probe of JPROBE_STEP (3.0) rate points: UP if utilisation rose, DOWN if it fell. Reference = mean score of those 3 days.
#   Probe passes (settled score above the reference) -> the probe rate is the new base and the golden-section search runs from it
#   (up: +5 climb until a fail, or golden step to the ceiling; down: golden step between the probe rate and the old held rate).
#   Probe fails -> back to the held rate (an UP probe that fails is recorded as a failed rate). No new jump probe for JPROBE_COOL days.
UTIL_PROFIT_LOCK_GJS_JPROBE = os.environ.get("UTIL_PROFIT_LOCK_GJS_JPROBE", "0") == "1"
UTIL_PROFIT_LOCK_GJS_JPROBE_BAND = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_JPROBE_BAND", "0.03"))
UTIL_PROFIT_LOCK_GJS_JPROBE_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_JPROBE_STEP", "1.0"))
UTIL_PROFIT_LOCK_GJS_JPROBE_COOL = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_JPROBE_COOL", "10"))
def _gjs_log(row):
    if not UTIL_PROFIT_LOCK_LOG:
        return
    import csv as _c
    _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_gjs.csv")
    _new = not os.path.exists(_f)
    with open(_f, "a", newline="", encoding="utf-8") as _h:
        _w = _c.writer(_h)
        if _new:
            _w.writerow(["day", "rate", "util", "score", "day_at_rate", "peak_score", "drop_from_peak", "band_5d", "base_rate", "base_score", "ceiling", "phase", "new_rate", "action", "base_days"]
                        + ["best%d_%s" % (i_, k_) for i_ in (1, 2, 3) for k_ in ("rate", "score", "days")])
        else:      # a log written before base_days was added keeps its old columns
            with open(_f, "r", encoding="utf-8") as _r:
                _head = _r.readline().strip().split(",")
            row = row[:len(_head)]
        _w.writerow(row)
UTIL_PROFIT_LOCK_GJS_UTILBASE = os.environ.get("UTIL_PROFIT_LOCK_GJS_UTILBASE", "0") == "1"   # NEW VARIANT GJS10-UB (ADDED 2026-11-26, user); 0 = off. Replaces the score-fall rules, see _gjs_ub_pick
UTIL_PROFIT_LOCK_GJS_UB_SCORE_UP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_SCORE_UP", "0.10"))     # move up only if the score is more than this share above the base below
UTIL_PROFIT_LOCK_GJS_UB_UTIL_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_UTIL_DROP", "0.10"))   # utilisation may be this much (0.10 = 10 points) below the base utilisation
UTIL_PROFIT_LOCK_GJS_UB_GOLDEN_DOWN = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_GOLDEN_DOWN", "0") == "1"   # ADDED 2026-11-26 (user); 0 = off. On a retreat go to the next golden-section rate, best + 0.382 x (failed rate - best), not to the best rate itself; when the failed rate is within GJS_GAP of the best, go to the best rate. The new rate gets the same 5 days with no retreat check (utilisation is still recovering)
UTIL_PROFIT_LOCK_GJS_UB_RECOVER = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_RECOVER", "0"))   # ADDED 2026-11-26 (user); 0 = off. 0.95: after a retreat to a base rate, wait (at least GJS_DAYS) until utilisation is back to this share of that base's saved utilisation, then move up; while waiting, utilisation lower on each of the last UB_FALL_DAYS days = retreat further, to the next lower base (also before day 5)
UTIL_PROFIT_LOCK_GJS_UB_RECOVER_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_RECOVER_DAYS", "1"))   # CHANGED same day (user: once utilisation reaches the 95% level it can move up): earliest day for that move after a retreat; 1 = as soon as reached (replaces the 5-day minimum above), 5 = keep the 5-day minimum
UTIL_PROFIT_LOCK_GJS_UB_RECOVER_MAX = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_RECOVER_MAX", "0"))   # ADDED 2026-11-26 (user: yes, after 5 days); 0 = wait as long as needed. 5: utilisation still below the 95% level on day 5 after a retreat = retreat further (when there is a lower base)
UTIL_PROFIT_LOCK_GJS_UB_RESTART = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_RESTART", "0") == "1"   # ADDED 2026-11-26 (user: if it reaches 3 percent restart the golden search with a new util target); 0 = off. After a retreat down to the only remaining base rate (the start rate, 3%): watch it GJS_DAYS (5) days, save that day's score and utilisation as the NEW base (even if lower than before), drop the upper limit and start the golden-section search again (+5 climb)
UTIL_PROFIT_LOCK_GJS_UB_UTIL_FIRST = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_UTIL_FIRST", "0") == "1"   # ADDED 2026-11-26 (user: every rate should compare against this util rate); 0 = off. Every UTILISATION test (10-point retreat and the 95% recovery level) uses the utilisation of the FIRST base (the start rate, 3%; the new reading after a restart), not the best rate's own utilisation. SCORE tests still use the best rate's score
UTIL_PROFIT_LOCK_GJS_UB_TEST_PCT = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_TEST_PCT", "0"))   # ADDED 2026-11-26 (user); 0 = off. 0.90: RULE FOR A RATE BEING TESTED after a move up. Utilisation below this share of the utilisation target on ANY day = retreat, even if the score is higher (replaces the 10-point test there; the 10% score-fall retreat stays). From day GJS_DAYS (5): score higher than the best and utilisation at or above that level = move up, otherwise retreat (no "stay"). Holding and the after-retreat rules are unchanged
UTIL_PROFIT_LOCK_GJS_UB_HOLD_CHANGE = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_HOLD_CHANGE", "0"))   # ADDED 2026-11-26 (user: replaces the restart at 3%); 0 = off. 0.10: while HOLDING, today's utilisation differs from the average of the previous GJS_DAYS (5) days at this rate by more than this share of that average (rise or fall) = RESTART. Fall: go back one base rate; rise (or no lower base): stay. After GJS_DAYS days there, that day's score and utilisation are the base and the new utilisation target, the upper limit is dropped and the search starts again. Checked before the ordinary hold retreat tests
UTIL_PROFIT_LOCK_GJS_UB_LOST_RESTART = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_LOST_RESTART", "0") == "1"   # ADDED 2026-11-26 (user: if it retreats from the base rate to the rate below and cannot find the previous utilisation it should restart); 0 = off. After LEAVING a base: the lower rate is "found" when its utilisation is back to UB_RECOVER (95%) of ITS OWN saved utilisation (then move up as usual). Still not found on day UB_RECOVER_MAX (5) = RESTART at that rate: that day's score and utilisation are the base and new utilisation target, upper limit dropped, search starts there. Two falls in a row still go further down. A rate returned to after a failed TEST is unchanged
UTIL_PROFIT_LOCK_GJS_UB_PROBE_EVERY = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_PROBE_EVERY", "0"))   # ADDED 2026-11-26 (user: after the 0.5 limit probe the next higher rate every 5 days; 2 higher probes win = restart the search); 0 = off. 5: after 5 days holding, try the upper limit (lowest failed rate), judged like any tested rate. Win = new best, probe again UB_PROBE_STEP higher at once; second win = RESTART (no upper limit, search up). A failed probe goes back by the ordinary retreat rules and the next probe comes after 5 more days of holding. The utilisation target is not changed by a probe
UTIL_PROFIT_LOCK_GJS_UB_PROBE_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_PROBE_STEP", "0.5"))
UTIL_PROFIT_LOCK_GJS_UB_PROBE_WINS = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_PROBE_WINS", "2"))   # ADDED 2026-11-26 (user: restart only after 3 consecutive probe wins). Probe wins in a row needed to restart; each earlier win probes UB_PROBE_STEP higher at once, any failed probe ends the run of wins. 2 = the earlier rule
UTIL_PROFIT_LOCK_GJS_UB_RESTART_CLIMB = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_RESTART_CLIMB", "0"))   # ADDED 2026-11-26 (rule training: the restart jump stays fixed while the ordinary upward jump is changed); 0 = off (restarts use JS_GOLDEN_CLIMB, as before)
UTIL_PROFIT_LOCK_GJS_UB_FALL_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_FALL_DAYS", "2"))
UTIL_PROFIT_LOCK_GJS_UB_SCORE_DOWN = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_SCORE_DOWN", "0.10"))   # retreat if the score is this share or more below the base score
UTIL_PROFIT_LOCK_GJS_UB_FLOOR_RETEST = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_FLOOR_RETEST", "0") == "1"   # ADDED 2026-11-26 (user: when the day count restarts it should follow the rules, like the day-5 pass); 0 = off. The rule never changes the rate while staying in "hold", so a new rate seen in "hold" was set from outside (breakeven floor). 1: if it is not the best rate, test it like any new rate (watch: retreat checks, day-5 pass); without this it is held with probes off
UTIL_PROFIT_LOCK_GJS_UB_FIXED_TARGET = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_FIXED_TARGET", "0"))   # NEW VARIANT UB90 (ADDED 2026-11-27, user); 0 = off. 0.90: only UTILISATION decides (no score test). Move up at the target or more. Tested rate: move down below target - FIXED_MARGIN; between the two it stays. Holding: move down below the target. After a move down the target must be reached by day UB_RECOVER_MAX, else further down, to the start rate (3%). At the start rate, still below 90% on day GJS_DAYS: that reading is the new target and the upper limit is dropped. A start-rate reading of 90% or more puts the target back to 90%
UTIL_PROFIT_LOCK_GJS_UB_FIXED_MARGIN = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_FIXED_MARGIN", "0.05"))     # UB90: a tested rate moves down when utilisation is this far (0.05 = 5 points) below the target
UTIL_PROFIT_LOCK_GJS_UB_START_SHARE = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_START_SHARE", "0"))   # NEW VARIANT UB95 (ADDED 2026-11-27, user); 0 = off; needs UB_FIXED_TARGET > 0 (utilisation-only rules). 0.95: no fixed 90% target. At every stay at the start rate (3%) the day-GJS_DAYS reading x 0.95 is the target. If that reading is below the previous target the upper limit is dropped
UTIL_PROFIT_LOCK_GJS_UB_TARGET_RAISE = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_TARGET_RAISE", "0") == "1"   # NEW VARIANT UB95-UP (ADDED 2026-11-27, user); 0 = off; needs UB_START_SHARE > 0. At ANY rate above the start rate, on its day GJS_DAYS (5): utilisation higher than the reading the target came from = new target is START_SHARE (0.95) x this reading, and this reading is the new one to beat. The target goes down only at a new start-rate reading
UTIL_PROFIT_LOCK_GJS_UB_HALF_RESET = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_HALF_RESET", "0"))   # ADDED 2026-11-27 (user); 0 = off; needs UB_START_SHARE > 0. 0.5: on ANY day at a rate above the start rate, utilisation below this share of the current target = go straight to the start rate (3%), remove ALL saved rates and the upper limit; after GJS_DAYS (5) days there the reading sets the new target and the search starts again
UTIL_PROFIT_LOCK_GJS_UB_FLOOR_BASE = os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_FLOOR_BASE", "0") == "1"   # ADDED 2026-11-27 (user: when the floor raises the rate it should be the new base, new held rate); 0 = off. The rate in force is above the rate the rule asked for (only the floor does that) and a rate is saved: save the rate in force at once as the base (that day's score and utilisation), drop saved rates at or above it and an upper limit at or below it, and HOLD it. With no saved rate (start, or the wait after a half reset) nothing changes
UTIL_PROFIT_LOCK_GJS_UB_TARGET_CAP = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_UB_TARGET_CAP", "0"))   # ADDED 2026-11-27 (user: target = 0.95 x util or 90, whichever is lower); 0 = no limit. 0.90: a target from a reading (start rate or raise) is never above this
def _gjs_ub_pick(lk, old_rate, u, day):
    # GJS10-UB, "utilisation base".  A base = (rate, score, utilisation) saved when a rate passes.
    #   PASS (day GJS_DAYS = 5 or later at a rate): score MORE THAN UB_SCORE_UP (10%) above the base below AND utilisation not more than
    #     UB_UTIL_DROP (10 points) below that base's utilisation.  The new rate, score and utilisation become the base; move up (+5 climb
    #     until a limit, then golden section).
    #   STAY: score not more than UB_SCORE_UP above the base and no retreat = stay at this rate and check again the next day (not a new base).
    #   RETREAT, any day while testing or holding: score UB_SCORE_DOWN (10%) or more below the base score, OR utilisation UB_UTIL_DROP
    #     (10 points) or more below the base utilisation, whatever the score does (testing / staying: against the base below; holding:
    #     against the held rate's own saved score and utilisation).  The rate left becomes the upper limit.
    #   AFTER A MOVE BACK: the returned rate is watched 5 days with no any-day check (utilisation is still recovering); on day 5 it is judged
    #     against the base below it, saved again with its new score and utilisation, and the search goes on.
    #   BEST RATE (CHANGED same day, user: always compare utilisation and score to the best rate).  "The base" in every rule above is the BEST
    #     RATE = the highest-scoring base that GJC has not retreated from; its score and utilisation are never lowered by a later reading.
    #     At a test rate a retreat goes back to the best rate.  At the best rate itself (returned or holding) it is compared with its own
    #     saved score and utilisation; a retreat there removes it and goes to the next best.  A returned best rate that passes the two
    #     retreat tests on day 5 resumes the search upward.  Retreated rates stay in the score history but are not compared with.
    #   STOP: upper limit within GJS_GAP of the base (or the next step below MIN_STEP) = hold.  The lowest base rate has nothing below it.
    g = lk.setdefault("gjsub", {"mode": "watch", "bases": []})
    u = float(u); old_rate = float(old_rate)
    sc = float(_observed_rate_objective(lk, old_rate, u, day, "gjs_hist")[0])
    if g.get("rate") is None or abs(g["rate"] - old_rate) > 1e-6:
        g.update(rate=old_rate, n=0, peak=None, trail=[])
        if UTIL_PROFIT_LOCK_GJS_UB_FLOOR_RETEST and g["mode"] == "hold" and g["bases"] and abs(g["bases"][-1][0] - old_rate) >= 1e-3:
            g.update(mode="watch", probe=0, held_n=0)      # see UB_FLOOR_RETEST
    g["n"] += 1; n = g["n"]
    g.setdefault("trail", []).append(u)      # utilisation on each day of this stretch at this rate
    g["peak"] = sc if g["peak"] is None else max(g["peak"], sc)
    D = UTIL_PROFIT_LOCK_GJS_UB_UTIL_DROP; N = UTIL_PROFIT_LOCK_GJS_DAYS
    floor_note_ = ""
    if (UTIL_PROFIT_LOCK_GJS_UB_FLOOR_BASE and g["bases"] and g.get("asked") is not None and old_rate > g["asked"] + 1e-6):
        floor_note_ = "_UB_FLOOR_NEW_BASE_%.3f_rule_asked_%.3f" % (old_rate, g["asked"])
        g["bases"] = [b_ for b_ in g["bases"] if b_[0] < old_rate - 1e-3] + [(old_rate, sc, u)]
        g.setdefault("book", {})[round(old_rate, 4)] = (sc, g["n"])
        if g.get("ceil") is not None and g["ceil"] <= old_rate + 1e-9:
            g.pop("ceil", None)
        g.update(mode="hold", probe=0, held_n=0, from_base=False)
    best = g["bases"][-1] if g["bases"] else None      # best rate not retreated from (every new base scores higher than the one before)
    at_best = best is not None and abs(best[0] - old_rate) < 1e-3
    can_back = best is not None and not (at_best and len(g["bases"]) < 2)      # the only base rate has nowhere to go back to
    raise_ = [floor_note_]      # extra text for today's action: floor base and / or UB95-UP target raise
    def _out(new, act):
        act += raise_[0]
        g["asked"] = float(new)      # the rate the rule wants in force tomorrow (the floor may quote higher)
        top_ = g["bases"][-1] if g["bases"] else (None, None, None)
        best_ = sorted(g.get("book", {}).items(), key=lambda kv: -kv[1][0])[:3]
        cells_ = []
        for r_, (s_, d_) in best_:
            cells_ += [r_, round(s_, 4), d_]
        peak_ = g["peak"]
        _gjs_log([day, round(old_rate, 4), round(u, 4), round(sc, 4), n, round(peak_, 4), round((peak_ - sc) / abs(peak_), 4) if abs(peak_) > 1e-12 else 0.0, "",
                  top_[0], None if top_[1] is None else round(top_[1], 4), g.get("ceil"), g["mode"], round(new, 4), act,
                  g.get("book", {}).get(round(top_[0], 4), (0, ""))[1] if top_[0] is not None else None] + cells_ + [""] * (9 - len(cells_)))
        return new, act
    def _move_back(why_):
        g["ceil"] = min(g.get("ceil", 1e9), old_rate)
        g["from_base"] = at_best      # True when a base itself is left (used by UB_LOST_RESTART)
        g["probe"] = 0; g["held_n"] = 0      # any retreat ends a probe
        if at_best:
            g["bases"].pop()          # the best rate itself failed: use the next best
        to_ = g["bases"][-1][0]
        g["mode"] = "return"
        if UTIL_PROFIT_LOCK_GJS_UB_GOLDEN_DOWN:
            gap_ = g["ceil"] - to_
            st_ = UTIL_PROFIT_LOCK_GJS_GOLDEN * gap_
            if gap_ > UTIL_PROFIT_LOCK_GJS_GAP + 1e-9 and st_ >= UTIL_PROFIT_LOCK_JS_MIN_STEP - 1e-9:
                nx_ = to_ + st_      # next golden-section rate between the best rate and the failed rate
                return _out(nx_, "gjs_UB_%s_golden_to_%.3f_between_%.3f_and_%.3f" % (why_, nx_, to_, g["ceil"]))
        return _out(to_, "gjs_UB_%s_move_back_to_%.3f" % (why_, to_))
    FX = UTIL_PROFIT_LOCK_GJS_UB_FIXED_TARGET      # UB90 variant when above 0
    def _share_t(u_):
        # target from a reading: START_SHARE x reading, not above TARGET_CAP when that is set
        t_ = UTIL_PROFIT_LOCK_GJS_UB_START_SHARE * u_
        return min(t_, UTIL_PROFIT_LOCK_GJS_UB_TARGET_CAP) if UTIL_PROFIT_LOCK_GJS_UB_TARGET_CAP > 0.0 else t_
    def _util_target(b_):
        if FX > 0.0:
            return g.get("fix_t", FX)
        # the utilisation that utilisation tests compare with: the first base's (UB_UTIL_FIRST) or that base's own
        return g.get("target_u", g["bases"][0][2]) if UTIL_PROFIT_LOCK_GJS_UB_UTIL_FIRST and g["bases"] else b_[2]      # target_u = the newer reading after a hold-change restart
    def _retreat_why(b_):
        # the two retreat tests against a base (rate, score, utilisation); "" = no retreat
        if FX > 0.0:
            line_ = _util_target(b_) - (0.0 if g["mode"] == "hold" else UTIL_PROFIT_LOCK_GJS_UB_FIXED_MARGIN)
            return "util_%.1f_below_%.1f" % (u * 100, line_ * 100) if u < line_ - 1e-9 else ""
        why_ = []
        if sc <= b_[1] - UTIL_PROFIT_LOCK_GJS_UB_SCORE_DOWN * abs(b_[1]) + 1e-9:
            why_.append("score_%.3f_down_from_%.3f" % (sc, b_[1]))
        ut_ = _util_target(b_)
        if u <= ut_ - D + 1e-9:
            why_.append("util_%.1f_down_from_%.1f" % (u * 100, ut_ * 100))
        return "_and_".join(why_)
    if UTIL_PROFIT_LOCK_GJS_UB_RESTART and g["mode"] == "return" and at_best and len(g["bases"]) == 1:
        # RESTART (see UB_RESTART): down at the lowest base the old targets are dropped
        if n < N:
            return _out(old_rate, "gjs_UB_restart_wait_d%d" % n)
        g["bases"] = [(old_rate, sc, u)]
        g.setdefault("book", {})[round(old_rate, 4)] = (sc, n)
        g.pop("ceil", None)
        g["restarts"] = g.get("restarts", 0) + 1
        to = min(float(UTIL_PROFIT_LOCK_CURVE_MAX), old_rate + (UTIL_PROFIT_LOCK_GJS_UB_RESTART_CLIMB or UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB))
        g["mode"] = "watch"
        return _out(to, "gjs_timeout%dd_base_%.3f_util%.1f_score%.3f_then_UB_RESTART_%d_up_to_%.3f" % (n, old_rate, u * 100, sc, g["restarts"], to))
    H_ = UTIL_PROFIT_LOCK_GJS_UB_HALF_RESET
    if (H_ > 0.0 and FX > 0.0 and UTIL_PROFIT_LOCK_GJS_UB_START_SHARE > 0.0 and best is not None
            and old_rate > float(UTIL_PROFIT_LOCK_CURVE_MIN) + 1e-3 and u < H_ * _util_target(best) - 1e-9):
        line_ = H_ * _util_target(best)
        g["bases"] = []      # every saved rate is dropped; with none saved the 3% stay works like the start
        g.pop("ceil", None)
        g.update(mode="return", probe=0, held_n=0, from_base=False)
        g["restarts"] = g.get("restarts", 0) + 1
        return _out(float(UTIL_PROFIT_LOCK_CURVE_MIN), "gjs_UB_HALF_RESET_util_%.1f_below_%.1f_to_start_rate" % (u * 100, line_ * 100))
    lowest_ = FX > 0.0 and (best is None or (len(g["bases"]) == 1 and (at_best or g["mode"] == "return")))      # a floor may quote above 3%; that reading counts too
    if lowest_ and g["mode"] == "hold" and u < _util_target(best) - 1e-9:
        g.update(mode="return", n=1, trail=[u], held_n=0, probe=0)      # nowhere lower: read the start rate again
        n = 1
    if (UTIL_PROFIT_LOCK_GJS_UB_TARGET_RAISE and FX > 0.0 and UTIL_PROFIT_LOCK_GJS_UB_START_SHARE > 0.0 and not lowest_
            and n == N and "ref_u" in g and u > g["ref_u"] + 1e-9):
        g["ref_u"] = u
        was_ = g.get("fix_t", 0.0)
        g["fix_t"] = _share_t(u)      # higher only; an upper limit is kept
        if g["fix_t"] > was_ + 1e-9:
            raise_[0] += "_UB95UP_target_raised_to_%.1f_from_util_%.1f" % (g["fix_t"] * 100, u * 100)
    bad_ = _retreat_why(best) if can_back else ""
    recovered_ = False
    lost_ = False      # UB_LOST_RESTART: this rate was reached by leaving a base and its earlier utilisation was not found
    if UTIL_PROFIT_LOCK_GJS_UB_RECOVER > 0.0 and g["mode"] == "return" and at_best and not lowest_:
        # RECOVERY WAIT AFTER A RETREAT (see UB_RECOVER): further retreat while utilisation is falling; move on only once it has recovered
        k_ = UTIL_PROFIT_LOCK_GJS_UB_FALL_DAYS; t_ = g["trail"]
        if can_back and len(t_) > k_ and all(t_[-i_] < t_[-i_ - 1] - 1e-9 for i_ in range(1, k_ + 1)):
            return _move_back("recovering_util_fell_%dd_in_a_row_to_%.1f" % (k_, u * 100))
        own_ = FX <= 0.0 and UTIL_PROFIT_LOCK_GJS_UB_LOST_RESTART and g.get("from_base", False)      # reached by leaving a base: look for THIS rate's own earlier utilisation
        need_ = _util_target(best) if FX > 0.0 else UTIL_PROFIT_LOCK_GJS_UB_RECOVER * (best[2] if own_ else _util_target(best))
        if UTIL_PROFIT_LOCK_GJS_UB_RECOVER_MAX > 0 and n >= UTIL_PROFIT_LOCK_GJS_UB_RECOVER_MAX and u < need_ - 1e-9:
            if own_:
                lost_ = True       # not found: restart here (below)
            elif can_back:
                return _move_back("not_recovered_by_day%d_util_%.1f_needs_%.1f" % (n, u * 100, need_ * 100))
        if not lost_ and (n < UTIL_PROFIT_LOCK_GJS_UB_RECOVER_DAYS or u < need_ - 1e-9):
            return _out(old_rate, "gjs_UB_recover_wait_d%d_util_%.1f_needs_%.1f" % (n, u * 100, need_ * 100))
        bad_ = ""; recovered_ = True        # recovered (or restarting): the search goes on from this rate
        if lost_:
            g["target_u"] = u              # new utilisation target; the upper limit is dropped and the search starts here
            g.pop("ceil", None); g["from_base"] = False
            g["restarts"] = g.get("restarts", 0) + 1
    if FX <= 0.0 and UTIL_PROFIT_LOCK_GJS_UB_TEST_PCT > 0.0 and g["mode"] == "watch" and best is not None and not at_best:
        # RATE BEING TESTED (see UB_TEST_PCT)
        floor_ = UTIL_PROFIT_LOCK_GJS_UB_TEST_PCT * _util_target(best)
        why_ = []
        if sc <= best[1] - UTIL_PROFIT_LOCK_GJS_UB_SCORE_DOWN * abs(best[1]) + 1e-9:
            why_.append("score_%.3f_down_from_%.3f" % (sc, best[1]))
        if u < floor_ - 1e-9:
            why_.append("util_%.1f_below_%.1f" % (u * 100, floor_ * 100))
        if why_:
            return _move_back("test_" + "_and_".join(why_))
        if n < N:
            return _out(old_rate, "gjs_wait_d%d" % n)
        if sc <= best[1] * (1.0 + UTIL_PROFIT_LOCK_GJS_UB_SCORE_UP) + 1e-9:
            return _move_back("test_day%d_score_%.3f_not_above_%.3f" % (n, sc, best[1]))
        bad_ = ""          # passed: the accept step below
    remeasured_ = lost_       # a restart saves this reading as the base even when its score is lower
    reread_ = ""
    SS = UTIL_PROFIT_LOCK_GJS_UB_START_SHARE      # UB95 variant when above 0
    if lowest_ and g["mode"] != "hold":
        if SS > 0.0:
            if n < N:
                return _out(old_rate, "gjs_UB95_start_rate_wait_d%d_util_%.1f" % (n, u * 100))
            if best is not None and u < _util_target(best) - 1e-9:
                g.pop("ceil", None)      # the previous target was not found: the old upper limit goes
                g["restarts"] = g.get("restarts", 0) + 1
            g["fix_t"] = _share_t(u)
            g["ref_u"] = u
            reread_ = "_UB95_target_%.1f" % (g["fix_t"] * 100)
        elif u >= FX - 1e-9 and (best is not None or n >= N):
            g["fix_t"] = FX      # the full target is met: search upward (an upper limit is kept)
        elif n < N:
            return _out(old_rate, "gjs_UB90_start_rate_wait_d%d_util_%.1f" % (n, u * 100))
        else:
            g["fix_t"] = min(FX, u)      # new target; the old upper limit belonged to the old target
            g.pop("ceil", None)
            if best is not None:
                g["restarts"] = g.get("restarts", 0) + 1
            reread_ = "_UB90_new_target_%.1f" % (g["fix_t"] * 100)
        recovered_ = True; remeasured_ = True; bad_ = ""; g["from_base"] = False
    if g["mode"] == "remeasure":
        # SECOND HALF OF THE HOLD-CHANGE RESTART (see UB_HOLD_CHANGE): new base and utilisation target from this rate's reading
        if n < N:
            return _out(old_rate, "gjs_UB_restart_wait_d%d" % n)
        remeasured_ = True; bad_ = ""
        g["target_u"] = u
        g.pop("ceil", None)
        g["restarts"] = g.get("restarts", 0) + 1
    if UTIL_PROFIT_LOCK_GJS_UB_HOLD_CHANGE > 0.0 and g["mode"] == "hold" and len(g["trail"]) > N:
        avg_ = sum(g["trail"][-N - 1:-1]) / N
        chg_ = (u - avg_) / avg_ if avg_ > 1e-9 else 0.0
        if abs(chg_) > UTIL_PROFIT_LOCK_GJS_UB_HOLD_CHANGE + 1e-9:
            why_ = "hold_RESTART_util_%.1f_vs_%dday_avg_%.1f_%+.1fpct" % (u * 100, N, avg_ * 100, chg_ * 100)
            if chg_ < 0.0 and can_back:
                res_ = _move_back(why_)
                g["mode"] = "remeasure"
                return res_
            g["mode"] = "remeasure"
            g.update(n=0, trail=[])          # watch this same rate GJS_DAYS days from tomorrow
            return _out(old_rate, "gjs_UB_%s_stay_and_read_new_target" % why_)
    if g["mode"] == "hold":
        if bad_:
            return _move_back("hold_" + bad_)
        if UTIL_PROFIT_LOCK_GJS_UB_PROBE_EVERY > 0 and best is not None and at_best:
            g["held_n"] = g.get("held_n", 0) + 1
            if g["held_n"] >= UTIL_PROFIT_LOCK_GJS_UB_PROBE_EVERY:
                # PROBE the next higher rate: the upper limit (lowest failed rate) when it is above the held rate, else one probe step up
                c_ = g.get("ceil")
                nx_ = c_ if c_ is not None and c_ > old_rate + UTIL_PROFIT_LOCK_JS_MIN_STEP - 1e-9 else old_rate + UTIL_PROFIT_LOCK_GJS_UB_PROBE_STEP
                nx_ = min(float(UTIL_PROFIT_LOCK_CURVE_MAX), nx_)
                if nx_ > old_rate + 1e-9:
                    g.update(mode="watch", probe=1, held_n=0)
                    return _out(nx_, "gjs_UB_PROBE_1_from_%.3f_try_%.3f" % (old_rate, nx_))
        return _out(old_rate, "gjs_UB_hold")
    if g["mode"] == "watch" and bad_:
        return _move_back(bad_)
    if n < N and not recovered_:
        return _out(old_rate, "gjs_wait_d%d" % n)
    if bad_:
        return _move_back("day%d_%s" % (n, bad_))
    if FX > 0.0 and not recovered_ and u < _util_target(best) - 1e-9:
        g["mode"] = "watch"      # between the move-down line and the target: stay, check again tomorrow
        return _out(old_rate, "gjs_UB90_stay_util_%.1f_target_%.1f" % (u * 100, _util_target(best) * 100))
    if FX <= 0.0 and not at_best and best is not None and sc <= best[1] * (1.0 + UTIL_PROFIT_LOCK_GJS_UB_SCORE_UP) + 1e-9:
        g["mode"] = "watch"      # stay: from now the any-day retreat checks apply
        return _out(old_rate, "gjs_UB_stay_score_%+.1fpct_not_more_than_%g_pct_above_base" % ((sc / best[1] - 1.0) * 100, UTIL_PROFIT_LOCK_GJS_UB_SCORE_UP * 100))
    if at_best and sc <= best[1] and not remeasured_:
        why = "gjs_UB_best_%.3f_still_good_day%d_score%.3f_keeps_%.3f_then" % (old_rate, n, sc, best[1])      # not a new save: the best values stay
    else:
        # PASS (or a better reading at the best rate): this rate, score and utilisation are the best
        if at_best:
            g["bases"].pop()
        g["bases"].append((old_rate, sc, u))
        g.setdefault("book", {})[round(old_rate, 4)] = (sc, n)
        why = "gjs_timeout%dd_base_%.3f_util%.1f_score%.3f_then" % (n, old_rate, u * 100, sc)
        if lost_:
            why += "_UB_RESTART_earlier_util_not_found"
        why += reread_
    stage_ = g.get("probe", 0)
    g["probe"] = 0
    if stage_ and not at_best:
        # a probe passed the ordinary test (it is saved as the best above)
        g.pop("ceil", None)
        if stage_ < UTIL_PROFIT_LOCK_GJS_UB_PROBE_WINS:
            to = min(float(UTIL_PROFIT_LOCK_CURVE_MAX), old_rate + UTIL_PROFIT_LOCK_GJS_UB_PROBE_STEP)
            if to > old_rate + 1e-9:
                g.update(mode="watch", probe=stage_ + 1)
                return _out(to, "%s_UB_PROBE_%d_WON_probe_%d_to_%.3f" % (why, stage_, stage_ + 1, to))
        g["restarts"] = g.get("restarts", 0) + 1      # UB_PROBE_WINS probes in a row won (or at the APR maximum): search again without an upper limit
        to = min(float(UTIL_PROFIT_LOCK_CURVE_MAX), old_rate + (UTIL_PROFIT_LOCK_GJS_UB_RESTART_CLIMB or UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB))
        if to > old_rate + 1e-9:
            g["mode"] = "watch"
            return _out(to, "%s_UB_PROBE_%d_WON_RESTART_search_up_to_%.3f" % (why, stage_, to))
    ceil = g.get("ceil")
    if UTIL_PROFIT_LOCK_GJS_GAP > 0.0 and ceil is not None and ceil - old_rate <= UTIL_PROFIT_LOCK_GJS_GAP + 1e-9:
        g["mode"] = "hold"; g["held_n"] = 0
        return _out(old_rate, "%s_UB_gap_%.3f_within_%g_hold" % (why, ceil - old_rate, UTIL_PROFIT_LOCK_GJS_GAP))
    climb_ = (UTIL_PROFIT_LOCK_GJS_UB_RESTART_CLIMB or UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB) if remeasured_ else UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB      # a restart's own jump can be fixed separately
    st = climb_ if ceil is None else UTIL_PROFIT_LOCK_GJS_GOLDEN * (ceil - old_rate)
    to = min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), old_rate + st))
    if st < UTIL_PROFIT_LOCK_JS_MIN_STEP - 1e-9 or to <= old_rate + 1e-9:
        g["mode"] = "hold"; g["held_n"] = 0
        return _out(old_rate, "%s_UB_step_below_min_hold" % why)
    g["mode"] = "watch"
    return _out(to, "%s_UB_up_to_%.3f" % (why, to))
def _gjs_pick(lk, old_rate, u, day):
    if UTIL_PROFIT_LOCK_GJS_UTILBASE:
        return _gjs_ub_pick(lk, old_rate, u, day)
    g = lk.setdefault("gjs", {"phase": "init"})
    u = float(u); old_rate = float(old_rate)
    sc = float(_observed_rate_objective(lk, old_rate, u, day, "gjs_hist")[0])
    def _cl(r_):
        return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), r_))
    if g.get("rate") is None or abs(g["rate"] - old_rate) > 1e-9:   # new rate in force: start watching it
        g.update(rate=old_rate, scores=[], utils=[], peak=None)
        nu_ = g.pop("next_up", None)
        g["came_up"] = nu_ is not None and abs(nu_ - old_rate) <= 1e-6      # this rate was reached by a move up after a pass
    g["scores"].append(sc); g["utils"].append(u)
    g["peak"] = sc if g["peak"] is None else max(g["peak"], sc)
    n = len(g["scores"]); N = UTIL_PROFIT_LOCK_GJS_DAYS
    drop = (g["peak"] - sc) / abs(g["peak"]) if abs(g["peak"]) > 1e-12 else 0.0
    band = None
    if n >= N:
        w = g["scores"][-N:]; m = sum(w) / N
        band = max(abs(x - m) for x in w) / abs(m) if abs(m) > 1e-12 else 0.0
    # sudden fall: against yesterday's score at the SAME rate (g["scores"] restarts with every new rate, so never on day 1)
    day_fall = (g["scores"][-2] - sc) / abs(g["scores"][-2]) if n >= 2 and abs(g["scores"][-2]) > 1e-12 else 0.0
    sudden = UTIL_PROFIT_LOCK_GJS_SUDDEN > 0.0 and day_fall >= UTIL_PROFIT_LOCK_GJS_SUDDEN - 1e-9
    def _next_from(base):
        ceil = g.get("ceil")
        if UTIL_PROFIT_LOCK_GJS_GAP > 0.0 and ceil is not None and ceil - base <= UTIL_PROFIT_LOCK_GJS_GAP + 1e-9:
            g["phase"] = "done"      # accurate enough: the failed rate is within GAP of the base
            return base, "gjs_gap_%.3f_within_%g_hold_base_%.3f" % (ceil - base, UTIL_PROFIT_LOCK_GJS_GAP, base)
        st = UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB if ceil is None else UTIL_PROFIT_LOCK_GJS_GOLDEN * (ceil - base)
        to = _cl(base + st)
        if st < UTIL_PROFIT_LOCK_JS_MIN_STEP - 1e-9 or to <= base + 1e-9:
            g["phase"] = "done"
            return base, "gjs_step_%.3f_below_min_hold_base_%.3f" % (st, base)
        g["phase"] = "trial"
        return to, ("gjs_climb_+%g_to_%.3f" if ceil is None else "gjs_golden_+%.3f_to_%.3f") % (st, to)
    def _base_set(score_):
        # DAYS BEHIND A BASE SCORE (ADDED 2026-11-26, user): how many days the rate had been held when the score saved as its base score was read
        g.setdefault("base_days_of", {})[round(old_rate, 4)] = n
        # BASE SCORE BOOK (ADDED 2026-11-26, user): every rate that was a base, with its latest saved score and the days behind it; never trimmed
        g.setdefault("base_book", {})[round(old_rate, 4)] = (float(score_), n)
        g.setdefault("base_util", {})[round(old_rate, 4)] = u      # utilisation on the day that score was saved
    def _best_three():
        # the three highest saved base scores (best, second, third), each: rate, score, days held when read; blank when there are fewer
        top_ = sorted(g.get("base_book", {}).items(), key=lambda kv: -kv[1][0])[:3]
        cells_ = []
        for r_, (s_, d_) in top_:
            cells_ += [r_, round(s_, 4), d_]
        return cells_ + [""] * (9 - len(cells_))
    def _out(new, act):
        bdays_ = None if g.get("base") is None else g.get("base_days_of", {}).get(round(g["base"], 4))
        _gjs_log([day, round(old_rate, 4), round(u, 4), round(sc, 4), n, round(g["peak"], 4), round(drop, 4), "" if band is None else round(band, 4),
                  g.get("base"), None if g.get("base_sc") is None else round(g["base_sc"], 4), g.get("ceil"), g["phase"], round(new, 4), act, bdays_] + _best_three())
        return new, act
    if g["phase"] == "init":
        g.update(phase="check")
    # NEGATIVE-SCORE PHASE (ADDED 2026-11-24, user): once the score is below 0, forget the base, the ceiling and the 20% rule;
    # settle each rate (utilisation within +-GJS_BAND over 5 days, at most GJS_NEG_MAX days), then re-score every settled rate with
    # TODAY's breakeven, util x (rate - breakeven), and move toward the highest (least negative): same direction while it improves,
    # turn back and halve the step when it gets worse, hold the best rate when the step is below MIN_STEP.
    # Back to the normal rules after GJS_NEG_EXIT days in a row with util x (rate - breakeven) >= 0.
    if UTIL_PROFIT_LOCK_GJS_NEG:
        _be = _breakeven_apr(_CURVE_FIN, day)
        if g["phase"] != "neg" and sc < 0.0 and _be is not None:
            g.update(phase="neg", neg={"pts": {}, "dir": 1.0, "step": UTIL_PROFIT_LOCK_GJS_NEG_STEP, "hold": False, "pos": 0, "best": None},
                     base=None, base_sc=None, base_u=None, scores=[sc], utils=[u], peak=sc)
            g.pop("ceil", None)
            n = 1
            return _out(old_rate, "gjs_NEG_enter_score_%.3f_breakeven_%.3f_forget_base_and_ceiling" % (sc, _be))
        if g["phase"] == "neg":
            ng = g["neg"]
            rsc = u * (old_rate - _be) if _be is not None else sc
            ng["pos"] = ng["pos"] + 1 if rsc >= 0.0 else 0
            if ng["pos"] >= UTIL_PROFIT_LOCK_GJS_NEG_EXIT:
                g.update(phase="check", base=None, base_sc=None, base_u=None, scores=[sc], utils=[u], peak=sc)
                return _out(old_rate, "gjs_NEG_exit_margin_positive_%dd_resume_normal_at_%.3f" % (ng["pos"], old_rate))
            if ng["hold"]:
                return _out(old_rate, "gjs_NEG_hold_best_%.3f_riskscore_%.3f" % (old_rate, rsc))
            uu = g["utils"]; N_ = UTIL_PROFIT_LOCK_GJS_DAYS
            ub_ = None
            if len(uu) >= N_:
                w_ = uu[-N_:]; m_ = sum(w_) / N_
                ub_ = max(abs(x - m_) for x in w_) / m_ if m_ > 1e-9 else 0.0
            if not ((ub_ is not None and ub_ <= UTIL_PROFIT_LOCK_GJS_BAND + 1e-12) or len(uu) >= UTIL_PROFIT_LOCK_GJS_NEG_MAX):
                return _out(old_rate, "gjs_NEG_settle_wait_d%d_riskscore_%.3f" % (len(uu), rsc))
            ng["pts"][round(old_rate, 4)] = sum(uu[-N_:]) / min(len(uu), N_)
            bev = _be if _be is not None else 0.0
            scored = {r_: u_ * (r_ - bev) for r_, u_ in ng["pts"].items()}
            best_r = max(scored, key=scored.get)
            prev_best = ng["best"]
            txt = " ".join("%.2f:%.2f" % (r_, scored[r_]) for r_ in sorted(scored))
            if prev_best is not None and abs(best_r - round(old_rate, 4)) > 1e-9:
                ng["dir"] = -ng["dir"]; ng["step"] = ng["step"] / 2.0      # this rate is worse than the best: turn back, halve
            ng["best"] = best_r
            if ng["step"] < UTIL_PROFIT_LOCK_JS_MIN_STEP - 1e-9:
                ng["hold"] = True
                return _out(best_r, "gjs_NEG_step_below_min_hold_best_%.3f | %s" % (best_r, txt))
            to = _cl(best_r + ng["dir"] * ng["step"])
            if abs(to - best_r) < 1e-9:   # at the APR limit: turn back
                ng["dir"] = -ng["dir"]; ng["step"] = ng["step"] / 2.0
                to = _cl(best_r + ng["dir"] * ng["step"])
            return _out(to, "gjs_NEG_settled_%.3f_best_%.3f_move_%+.3f_to_%.3f | be %.2f | %s" % (old_rate, best_r, ng["dir"] * ng["step"], to, bev, txt))
    if g["phase"] == "done" and UTIL_PROFIT_LOCK_GJS_HOLDWATCH and g.get("base") is not None:
        # HOLD WATCH (GJS-H): keep the best score of the held rate; a fall of GJS_DROP below it = fail, back to the previous base
        g["hold_best"] = max(float(g.get("hold_best", g.get("base_sc") or sc)), sum(g["scores"][-3:]) / len(g["scores"][-3:]) if len(g["scores"]) >= 3 else float(g.get("base_sc") or sc))
        hb = g["hold_best"]
        fall_ = (hb - sc) / abs(hb) if abs(hb) > 1e-12 else 0.0
        if fall_ >= UTIL_PROFIT_LOCK_GJS_DROP - 1e-9 or sudden:
            why_ = ("fell_%.0fpct_below_best_%.3f" % (fall_ * 100, hb)) if fall_ >= UTIL_PROFIT_LOCK_GJS_DROP - 1e-9 else ("sudden_fall_%.0fpct_since_yesterday" % (day_fall * 100))
            bh = g.setdefault("base_hist", [])
            failed_ = float(old_rate)
            g["ceil"] = min(g.get("ceil", 1e9), failed_)
            g.setdefault("failed", []).append(round(failed_, 4))
            while bh and abs(bh[-1][0] - failed_) < 1e-9:
                bh.pop()
            if bh:
                prev_r, prev_sc = bh[-1]
            else:
                prev_r, prev_sc = _cl(failed_ - UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB), None
            g.pop("hold_best", None)
            g.update(phase="check", base=(prev_r if bh else None), base_sc=prev_sc)
            if abs(prev_r - failed_) < 1e-9:
                return _out(old_rate, "gjs_HOLD_fall_%.0fpct_at_min_rate_rewatch" % (fall_ * 100))
            return _out(prev_r, "gjs_HOLD_score_%.3f_%s_back_to_previous_base_%.3f" % (sc, why_, prev_r))
    if g["phase"] == "done" and UTIL_PROFIT_LOCK_GJS_JPROBE and day >= g.get("jp_cool", -1) and len(g["utils"]) >= 4:
        # JUMP PROBE: sudden utilisation change vs the mean of the previous 3 days at the held rate = extra +-STEP probe
        ref_u_ = sum(g["utils"][-4:-1]) / 3.0
        dev_ = u - ref_u_
        if dev_ >= UTIL_PROFIT_LOCK_GJS_JPROBE_BAND - 1e-9:      # UP only: the -3 probe was removed 2026-11-25 (user): it failed 6 of 6 in seed 789
            up_ = dev_ > 0
            tgt_ = _cl(old_rate + (UTIL_PROFIT_LOCK_GJS_JPROBE_STEP if up_ else -UTIL_PROFIT_LOCK_GJS_JPROBE_STEP))
            if abs(tgt_ - old_rate) > 1e-9:
                ref_s_ = sum(g["scores"][-4:-1]) / 3.0
                g.update(phase="probe", probe_from=old_rate, probe_ref=float(ref_s_), jp=(1 if up_ else -1), jp_cool=day + UTIL_PROFIT_LOCK_GJS_JPROBE_COOL, held_n=0)
                return _out(tgt_, "gjs_JPROBE_util_%s_%.1fpts_vs_3d_avg_%.3f_try_%s_%.3f_ref_score_%.3f" % ("up" if up_ else "down", abs(dev_) * 100.0, ref_u_, "%+g" % (tgt_ - old_rate), tgt_, ref_s_))
    if g["phase"] == "done" and UTIL_PROFIT_LOCK_GJS_PROBE:
        # PROBE START (GJS-P): every PROBE_EVERY days at the held rate, try the lowest previously failed rate above it
        g["held_n"] = g.get("held_n", 0) + 1
        if g["held_n"] >= UTIL_PROFIT_LOCK_GJS_PROBE_EVERY:
            # CHANGED 2026-11-24 (user): the reference is the held rate's average score over its last 5 days (not its best day),
            # and a probe starts only when those 5 scores are steady (all within +-GJS_BAND of their mean), i.e. not while recovering
            w_ = g["scores"][-5:]
            m_ = sum(w_) / len(w_)
            steady_ = len(w_) >= 5 and abs(m_) > 1e-12 and max(abs(x - m_) for x in w_) / abs(m_) <= UTIL_PROFIT_LOCK_GJS_BAND + 1e-12
            cands = [r_ for r_ in g.get("failed", []) if r_ > old_rate + 1e-9]
            if cands and steady_:
                g["held_n"] = 0
                tgt = min(cands)
                g.pop("jp", None); g.update(phase="probe", probe_from=old_rate, probe_ref=float(m_))
                return _out(tgt, "gjs_PROBE_try_failed_rate_%.3f_from_held_%.3f_ref_5d_avg_%.3f" % (tgt, old_rate, m_))
            if not cands:
                g["held_n"] = 0
    if g["phase"] == "done":
        return _out(old_rate, "gjs_hold")
    if g["phase"] == "probe":
        # PROBE (GJS-P): same watch as any rate; 10% drop = back; settled score above the held rate's best = new held rate
        back_ = g["probe_from"]
        jp_ = g.get("jp", 0)
        def _jp_failed():
            g["jp_chain"] = 0
            if jp_ > 0:      # an UP jump probe that fails: its rate is a failed rate, the ceiling comes down
                g.setdefault("failed", []).append(round(old_rate, 4))
                g["ceil"] = min(g.get("ceil", 1e9), old_rate)
            g.pop("jp", None)
        if n >= 2 and drop >= UTIL_PROFIT_LOCK_GJS_DROP - 1e-9:
            _jp_failed()
            g.update(phase="done", held_n=0)
            return _out(back_, "gjs_PROBE_%.3f_drop_%.0fpct_back_to_%.3f" % (old_rate, drop * 100, back_))
        if UTIL_PROFIT_LOCK_GJS_QUICK:
            prv_ = g["scores"][-2] if n >= 2 else None
            ok_ = prv_ is not None and abs(prv_) > 1e-12 and abs(sc - prv_) / abs(prv_) <= UTIL_PROFIT_LOCK_GJS_BAND + 1e-12
            to_ = n >= UTIL_PROFIT_LOCK_GJS_QUICK_MAX
            sc_rec_ = sc
        else:
            ok_ = band is not None and band <= UTIL_PROFIT_LOCK_GJS_BAND + 1e-12
            to_ = n >= UTIL_PROFIT_LOCK_GJS_MAX_WAIT
            sc_rec_ = sum(g["scores"][-N:]) / min(n, N)
        if not (ok_ or to_):
            return _out(old_rate, "gjs_PROBE_wait_d%d" % n)
        if sc_rec_ > g["probe_ref"] + 1e-12 and jp_:
            # JUMP PROBE PASSED: probe rate = new base, then golden-section search from it
            g.pop("jp", None); g.pop("hold_best", None)
            g["failed"] = [r_ for r_ in g.get("failed", []) if r_ > old_rate + 1e-9]
            if jp_ > 0:
                if g["failed"]:
                    g["ceil"] = min(g["failed"])
                else:
                    g.pop("ceil", None)
            else:
                g["ceil"] = back_      # down probe passed: the old held rate is the top of the bracket
            g.update(base=old_rate, base_sc=sc_rec_, base_u=u, held_n=0)
            _base_set(sc_rec_)
            g.setdefault("base_hist", []).append((old_rate, sc_rec_))
            if jp_ > 0:
                g["jp_chain"] = g.get("jp_chain", 0) + 1
                if g["jp_chain"] < 2:      # first upward pass: probe +STEP again from the new rate (reference = the score just achieved)
                    tgt2_ = _cl(old_rate + UTIL_PROFIT_LOCK_GJS_JPROBE_STEP)
                    if tgt2_ > old_rate + 1e-9:
                        ref_old_ = g["probe_ref"]
                        g.update(phase="probe", probe_from=old_rate, probe_ref=float(sc_rec_), jp=1)
                        return _out(tgt2_, "gjs_JPROBE_up_%.3f_score_%.3f_above_%.3f_PASS1_second_up_probe_%+g_to_%.3f" % (old_rate, sc_rec_, ref_old_, tgt2_ - old_rate, tgt2_))
                g["jp_chain"] = 0          # two upward probes passed: regular golden search from here
            to_, act_ = _next_from(old_rate)
            return _out(to_, "gjs_JPROBE_%s_%.3f_score_%.3f_above_%.3f_PASS_golden_from_it_%s" % ("up" if jp_ > 0 else "down", old_rate, sc_rec_, g["probe_ref"], act_))
        if sc_rec_ > g["probe_ref"] + 1e-12:
            g["failed"] = [r_ for r_ in g.get("failed", []) if r_ > old_rate + 1e-9]
            above_ = g["failed"]
            if above_:
                g["ceil"] = min(above_)
            else:
                g.pop("ceil", None)
            g.update(phase="done", base=old_rate, base_sc=sc_rec_, held_n=0, hold_best=sc_rec_)
            _base_set(sc_rec_)
            g.setdefault("base_hist", []).append((old_rate, sc_rec_))
            return _out(old_rate, "gjs_PROBE_%.3f_score_%.3f_above_%.3f_NEW_HELD_RATE" % (old_rate, sc_rec_, g["probe_ref"]))
        _jp_failed()
        g.update(phase="done", held_n=0)
        return _out(back_, "gjs_PROBE_%.3f_score_%.3f_not_above_%.3f_back_to_%.3f" % (old_rate, sc_rec_, g["probe_ref"], back_))
    # 1. FAIL: score 20% below its peak at this rate (or the sudden-fall rule, when it is on)
    if n >= 2 and (drop >= UTIL_PROFIT_LOCK_GJS_DROP - 1e-9 or sudden):
        g["ceil"] = min(g.get("ceil", 1e9), old_rate)
        g.setdefault("failed", []).append(round(old_rate, 4))
        base = g.get("base")
        if base is None or base >= old_rate - 1e-9:   # the starting rate itself fails: go down by the climb step
            to = _cl(old_rate - UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB)
            g["phase"] = "check"
            if to >= old_rate - 1e-9:   # already at the minimum rate: restart the watch here
                g.update(scores=[sc], utils=[u], peak=sc)
                return _out(old_rate, "gjs_drop_%.0fpct_at_min_rate_rewatch" % (drop * 100))
            return _out(to, "gjs_drop_%.0fpct_at_start_rate_down_to_%.3f" % (drop * 100, to))
        to, act = _next_from(base)
        return _out(to, "gjs_drop_%.0fpct_fail_%.3f_then_%s" % (drop * 100, old_rate, act))
    # 2. RISING: score up on each of the last 5 days = pass now
    rising = n >= N and all(g["scores"][-N + i + 1] > g["scores"][-N + i] for i in range(N - 1))
    settled = band is not None and band <= UTIL_PROFIT_LOCK_GJS_BAND + 1e-12
    timeout = n >= UTIL_PROFIT_LOCK_GJS_MAX_WAIT
    if UTIL_PROFIT_LOCK_GJS_QUICK:
        # GJS-Q: day-to-day check, today vs yesterday, and a 5-day cap (the 10% drop rule above still applies from day 2)
        prev_ = g["scores"][-2] if n >= 2 else None
        band = (abs(sc - prev_) / abs(prev_)) if (prev_ is not None and abs(prev_) > 1e-12) else None
        settled = band is not None and band <= UTIL_PROFIT_LOCK_GJS_BAND + 1e-12
        timeout = n >= UTIL_PROFIT_LOCK_GJS_QUICK_MAX
        if n < UTIL_PROFIT_LOCK_GJS_QUICK_MIN:      # shortest wait before a pass (default 2 = no effect)
            rising = settled = False
    if UTIL_PROFIT_LOCK_GJS_UPWAIT > 0 and g.get("came_up"):
        # 5-DAY WAIT AFTER A MOVE UP: no pass before day UPWAIT; on that day the rate is judged by that day's score (base only if higher than the base)
        rising = settled = False
        timeout = n >= UTIL_PROFIT_LOCK_GJS_UPWAIT
    if rising or settled or timeout:
        why = "rising5d" if rising else ("settled_band%.1fpct" % (band * 100) if settled else "timeout%dd" % n)
        if rising or UTIL_PROFIT_LOCK_GJS_QUICK:   # still climbing (or GJS-Q): the latest reading is the best estimate
            sc_rec = sc; u_rec = u
        else:
            sc_rec = sum(g["scores"][-N:]) / min(n, N); u_rec = sum(g["utils"][-N:]) / min(n, N)
        g.setdefault("points", []).append((old_rate, u_rec, sc_rec, day))
        if UTIL_PROFIT_LOCK_GJS_UTILRULE:
            low_ = [(v_[0], r_) for r_, v_ in g.get("base_book", {}).items() if r_ < old_rate - 1e-3]
            ref_sc, ref_r = max(low_) if low_ else (None, None)
            ref_u = None if ref_r is None else g.get("base_util", {}).get(ref_r)
            chg_ = None if ref_sc is None else (sc_rec - ref_sc) / abs(ref_sc)
            pct_ = UTIL_PROFIT_LOCK_GJS_UP_PCT
            def _go_down():
                # this rate is the new upper limit; go back to the reference rate, watch it again from day 1 and search on from there
                g["ceil"] = min(g.get("ceil", 1e9), old_rate)
                g.setdefault("failed", []).append(round(old_rate, 4))
                bh_ = g.setdefault("base_hist", [])
                exact_ = [r_ for r_, _s in bh_ if abs(r_ - ref_r) < 1e-3]
                to_ = exact_[-1] if exact_ else ref_r
                while bh_ and bh_[-1][0] > to_ + 1e-3:
                    bh_.pop()
                g.pop("hold_best", None)
                g.update(phase="check", base=to_, base_sc=ref_sc)
                return to_
            # a higher rate that does not beat the current base is handled by the earlier rule below (golden step under the new limit)
            by_earlier_ = g.get("base") is not None and old_rate > g["base"] + 1e-9 and sc_rec <= g["base_sc"]
            if chg_ is not None and chg_ <= -pct_ + 1e-9:
                if not by_earlier_:
                    to_ = _go_down()
                    return _out(to_, "gjs_UTILRULE_score_%.3f_%.1fpct_below_%.3f_move_down_to_%.3f" % (sc_rec, -chg_ * 100, ref_sc, to_))
            elif chg_ is not None and chg_ < pct_ - 1e-9:
                if ref_u is not None and ref_u - u_rec >= UTIL_PROFIT_LOCK_GJS_UTIL_DROP - 1e-9:
                    return _out(old_rate, "gjs_UTILRULE_stay_score_%+.1fpct_util_%.1fpts_below_ref_%.3f" % (chg_ * 100, (ref_u - u_rec) * 100, ref_r))
                if sc_rec <= ref_sc and not by_earlier_:      # the reference has the better score: it is the base, keep searching from it
                    to_ = _go_down()
                    return _out(to_, "gjs_UTILRULE_score_%+.1fpct_best_is_%.3f_go_back_and_search_on" % (chg_ * 100, to_))
                # otherwise this rate has the better score: it becomes the base and the search moves up (the accept step below)
        if g.get("base_sc") is not None and sc_rec <= g["base_sc"] and old_rate > g["base"] + 1e-9:
            # higher rate, lower score than the best base: counts as a fail
            g["ceil"] = min(g.get("ceil", 1e9), old_rate)
            g.setdefault("failed", []).append(round(old_rate, 4))
            to, act = _next_from(g["base"])
            if g["phase"] == "done":
                act = "gjs_%s_score_%.3f_not_above_base_%.3f_back_to_base" % (why, sc_rec, g["base_sc"])
                return _out(g["base"], act)
            return _out(to, "gjs_%s_score_%.3f_not_above_base_%.3f_fail_then_%s" % (why, sc_rec, g["base_sc"], act))
        if UTIL_PROFIT_LOCK_GJS_LOWCHECK:
            # CHECK BEFORE MOVING UP: a lower base rate has a higher recorded score than today's = move down to it
            low_ = [(v_[0], r_) for r_, v_ in g.get("base_book", {}).items() if r_ < old_rate - 1e-3]
            if low_:
                lsc_, lr_ = max(low_)
                if sc_rec < lsc_ - 1e-9:
                    g["ceil"] = min(g.get("ceil", 1e9), old_rate)
                    g.setdefault("failed", []).append(round(old_rate, 4))
                    bh_ = g.setdefault("base_hist", [])
                    exact_ = [r_ for r_, _s in bh_ if abs(r_ - lr_) < 1e-3]
                    to_ = exact_[-1] if exact_ else lr_
                    while bh_ and bh_[-1][0] > to_ + 1e-3:
                        bh_.pop()
                    g.update(phase="check", base=to_, base_sc=lsc_)
                    return _out(to_, "gjs_LOWCHECK_%s_score_%.3f_below_%.3f_recorded_at_lower_rate_%.3f_move_down" % (why, sc_rec, lsc_, to_))
        g.update(base=old_rate, base_sc=sc_rec, base_u=u_rec)
        _base_set(sc_rec)
        g.setdefault("base_hist", []).append((old_rate, sc_rec))   # every accepted base, in order (for the hold watch)
        to, act = _next_from(old_rate)
        if to > old_rate + 1e-9:
            g["next_up"] = to          # the next rate is reached by moving UP after a pass (used by the 5-day wait after a move up)
        return _out(to, "gjs_%s_base_%.3f_util%.1f_score%.3f_then_%s" % (why, old_rate, u_rec * 100, sc_rec, act))
    return _out(old_rate, "gjs_wait_d%d" % n)
# BREAKEVEN FLOOR (ADDED 2026-11-24, user; UTIL_PROFIT_LOCK_GJS_BE_PLUS > 0). Works with BOTH learners:
#   the old utilisation-based GJC (_js_pick_core) and the score-based variant GJS (_gjs_pick, -GoldScore 1).
#   breakeven = _breakeven_apr (own closed loans, >= 30); none or 0 = do nothing.
#   The learner's own rules run every day as usual; only the rate they choose is floored: if it is below breakeven + BE_TRIG,
#   quote breakeven + BE_PLUS instead (kept when within BE_MOVE of the rate in force). -BeFloor 1 -BeTrig 1 = never below breakeven + 1.
#   Every floor action is logged in <tag>_befloor.csv (GJS also writes it to <tag>_gjs.csv).
UTIL_PROFIT_LOCK_GJS_BE_PLUS = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_BE_PLUS", "0"))
UTIL_PROFIT_LOCK_GJS_BE_MOVE = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_BE_MOVE", "0.25"))
UTIL_PROFIT_LOCK_GJS_BE_ON = os.environ.get("UTIL_PROFIT_LOCK_GJS_BE_ON", "0") == "1"   # ADDED 2026-11-24: turns the floor on even when BE_PLUS is 0 (limit = breakeven + 0); set by the launcher's -BeLimit
UTIL_PROFIT_LOCK_GJS_BE_TRIG = float(os.environ.get("UTIL_PROFIT_LOCK_GJS_BE_TRIG", "0"))   # the floor acts when the chosen rate is below breakeven + this (0 = below breakeven; 1 with BE_PLUS 1 = never below breakeven + 1)
# MARGIN-GATED FLOOR (ADDED 2026-11-24, user: "breakeven rule only when the margin is less than 0"; variant GJS10-QHP-M, launcher -BeMargin N).
#   Step I showed the floor pays only when the learner's own rate is below the TRUE breakeven (margin < 0) and costs money when the
#   margin is small but positive, because the breakeven estimate spikes after a run of defaults (19.2% vs a true 6.8% at 60M shock 1).
#   With BE_PERSIST = N > 0 the floor acts only after the rule's chosen rate has been below the breakeven estimate on N days in a row
#   (margin = rule rate - breakeven < 0); one day with margin >= 0 (or no estimate) resets the count and the floor stops.
#   0 = old behaviour (act on the first day). Quote = breakeven + BE_PLUS (0 for -BeMargin).
UTIL_PROFIT_LOCK_GJS_BE_PERSIST = int(float(os.environ.get("UTIL_PROFIT_LOCK_GJS_BE_PERSIST", "0")))
def _be_floor(lk, old_rate, u, day, pick, name):
    be = _floor_breakeven(_CURVE_FIN, day)      # CHANGED 2026-11-27: _breakeven_apr unless UTIL_PROFIT_LOCK_GJS_BE_MODE is set
    new, act = pick(lk, old_rate, u, day)
    if UTIL_PROFIT_LOCK_GJS_BE_PERSIST > 0:
        # margin gate (GJS10-QHP-M): count consecutive days with the rule's rate below the breakeven estimate
        bm_ = lk.setdefault("be_margin", {"neg_days": 0, "last_day": None})
        if bm_["last_day"] != day:
            bm_["last_day"] = day
            if be is None or be <= 0.0 or new >= be - 1e-9:
                bm_["neg_days"] = 0
            else:
                bm_["neg_days"] += 1
        if bm_["neg_days"] < UTIL_PROFIT_LOCK_GJS_BE_PERSIST:
            return new, act
    if be is None or be <= 0.0 or new >= be + UTIL_PROFIT_LOCK_GJS_BE_TRIG - 1e-9:
        return new, act
    lo_, hi_ = float(UTIL_PROFIT_LOCK_CURVE_MIN), float(UTIL_PROFIT_LOCK_CURVE_MAX)
    tgt = min(hi_, max(lo_, be + UTIL_PROFIT_LOCK_GJS_BE_PLUS))
    if abs(tgt - float(old_rate)) < UTIL_PROFIT_LOCK_GJS_BE_MOVE - 1e-9 and float(old_rate) >= be + UTIL_PROFIT_LOCK_GJS_BE_TRIG - 1e-9:
        tgt = float(old_rate)
    fact = "%s_FLOOR_rule_rate_%.3f_below_breakeven_%.3f_plus_%g_quote_%.3f (%s)" % (name, new, be, UTIL_PROFIT_LOCK_GJS_BE_TRIG, tgt, act)
    if UTIL_PROFIT_LOCK_GJS_BE_PERSIST > 0:
        fact += "_margin_negative_%dd" % lk["be_margin"]["neg_days"]
    if UTIL_PROFIT_LOCK_LOG:
        import csv as _c
        _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_befloor.csv")
        _nw = not os.path.exists(_f)
        with open(_f, "a", newline="", encoding="utf-8") as _h:
            _w = _c.writer(_h)
            if _nw:
                _w.writerow(["day", "rate_in_force", "util", "learner", "rule_rate", "breakeven", "quoted_rate", "rule_action"])
            _w.writerow([day, round(float(old_rate), 4), round(float(u), 4), name, round(float(new), 4), round(be, 4), round(tgt, 4), act])
    if name == "gjc" and abs(tgt - float(new)) > 1e-9:
        # The old GJC's own state refers to the rate it chose, not the floored one (its recovery rule would wait for the old utilisation at
        # the floored rate forever). Restart it in its "down" mode from the floored rate: every JS_DAYS days without a utilisation rise it
        # steps down JS_STEP (the floor stops it at breakeven + BE_TRIG); a rise = settle, base, normal upward search.
        js = lk.setdefault("js", {"phase": "init", "hist": []})
        js.pop("ceil", None)
        js.update(phase="down", uref=float(u), t0=day + 1, round=1, d1=0, chain=False, best_rate=None, best_score=None)
        fact += "_gjc_restart_down_from_%.3f" % tgt
    if name == "gjs":
        g = lk.setdefault("gjs", {"phase": "init"})
        _gjs_log([day, round(float(old_rate), 4), round(float(u), 4), round(float(old_rate) * float(u), 4), "", "", "", "", g.get("base"),
                  g.get("base_sc"), g.get("ceil"), g.get("phase"), round(tgt, 4), "gjs_" + fact + " | be %.3f margin %.3f" % (be, float(old_rate) - be)])
    return tgt, fact
def _gjc_cr_pick(lk, old_rate, u, day):
    """GJC-CR (capital-change responsive GJC). CHANGED 2026-11-24 (user: "GJC can only see the util change"): uses ONLY its own
    utilisation, never the capital. While holding the searched rate:
      (1) LOW: the CR_AVG-day mean utilisation is >= CR_DROP below the settled level for CR_LOW_DAYS days in a row (more capital
          chasing the same borrowers) -> search DOWN from here: the held rate becomes the ceiling, step down JS_STEP until util rises;
      (2) SATURATION: the CR_AVG-day mean is >= CR_SAT for CR_SAT_DAYS days in a row (money scarcer than demand) -> search UP:
          clear the ceiling and climb +GOLDEN_CLIMB;
      (3) PROBE: every CR_PROBE_DAYS days at the held rate try +CR_PROBE (top of that search = held rate + GOLDEN_CLIMB).
    After (1) or (2) no new trigger for CR_COOLDOWN days. Inside _js_pick_core (under UTIL_PROFIT_LOCK_JS_CR) the one-day hold-phase
    "step back one rate" rule and the 9.91 fallback are replaced by (1)."""
    js = lk.setdefault("js", {"phase": "init", "hist": []})
    cr = lk.setdefault("cr", {"cool": -1, "hold_since": None, "low_n": 0, "sat_n": 0})
    old_rate = float(old_rate); u = float(u)
    if js.get("phase") != "done":
        cr.update(hold_since=None, low_n=0, sat_n=0)
        return _js_pick_core(lk, old_rate, u, day)
    hh = (js.get("hist", []) + [u])[-UTIL_PROFIT_LOCK_JS_CR_AVG:]
    avg = sum(hh) / len(hh)
    ref = js.get("ref_util") or js.get("best_ub") or js.get("ub") or avg
    if day > cr["cool"]:
        cr["low_n"] = cr["low_n"] + 1 if (ref - avg) >= UTIL_PROFIT_LOCK_JS_CR_DROP - 1e-12 else 0
        cr["sat_n"] = cr["sat_n"] + 1 if avg >= UTIL_PROFIT_LOCK_JS_CR_SAT - 1e-12 else 0
        trig = None
        if cr["low_n"] >= UTIL_PROFIT_LOCK_JS_CR_LOW_DAYS:
            trig = "low"
        elif cr["sat_n"] >= UTIL_PROFIT_LOCK_JS_CR_SAT_DAYS:
            trig = "sat"
        if trig:
            cr.update(cool=day + UTIL_PROFIT_LOCK_JS_CR_COOLDOWN, hold_since=None, low_n=0, sat_n=0)
            for k_ in ("best_rate", "best_score", "best_ub", "ref_util", "retreated_to_prev_best", "probe", "chain", "rbase", "vbase", "vtop"):
                js.pop(k_, None)
            js.pop("ceil", None)
            if trig == "low":
                to = _cl_cr(old_rate - UTIL_PROFIT_LOCK_JS_STEP)
                js.update(phase="down", uref=u, t0=day + 1, round=1, rs_n=0, d1=0)
                js["ceil"] = old_rate
                if to < old_rate - 1e-9:
                    return to, "gjccr_UTIL_LOW_%.0fpts_below_%.0f_for_%dd_search_down_from_%.3f_to_%.3f" % ((ref - avg) * 100.0, ref * 100.0, UTIL_PROFIT_LOCK_JS_CR_LOW_DAYS, old_rate, to)
                js.update(phase="done")
                return old_rate, "gjccr_UTIL_LOW_at_min_rate_hold"
            to = _cl_cr(old_rate + UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB)
            js.setdefault("prev_of", {})[round(to, 3)] = round(old_rate, 3)
            js.update(phase="trial", base=old_rate, ub=avg, step=UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB, to=to, t0=day + 1, frm=old_rate,
                      round=1, trial_u_peak=avg, trial_sc_peak=old_rate * avg)
            return to, "gjccr_UTIL_SATURATED_%.1fpct_for_%dd_search_up_from_%.3f_to_%.3f" % (avg * 100.0, UTIL_PROFIT_LOCK_JS_CR_SAT_DAYS, old_rate, to)
    if UTIL_PROFIT_LOCK_JS_CR_PROBE > 0.0:
        if cr["hold_since"] is None:
            cr["hold_since"] = day
        elif day - cr["hold_since"] >= UTIL_PROFIT_LOCK_JS_CR_PROBE_DAYS:
            to = _cl_cr(old_rate + UTIL_PROFIT_LOCK_JS_CR_PROBE)
            cr["hold_since"] = None
            if to > old_rate + 1e-9:
                ub = sum((js.get("hist", []) + [u])[-5:]) / len((js.get("hist", []) + [u])[-5:])
                js["ceil"] = _cl_cr(old_rate + UTIL_PROFIT_LOCK_JS_GOLDEN_CLIMB)
                js.setdefault("prev_of", {})[round(to, 3)] = round(old_rate, 3)
                js.update(phase="trial", base=old_rate, ub=ub, step=UTIL_PROFIT_LOCK_JS_CR_PROBE, to=to, t0=day + 1, frm=old_rate,
                          round=1, trial_u_peak=ub, trial_sc_peak=old_rate * ub, best_rate=old_rate, best_score=old_rate * ub, best_ub=ub)
                return to, "gjccr_PROBE_up_%g_from_%.3f_to_%.3f" % (UTIL_PROFIT_LOCK_JS_CR_PROBE, old_rate, to)
    return _js_pick_core(lk, old_rate, u, day)
def _cl_cr(r_):
    return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), float(r_)))
# SLOPE-JUMP TRIAL RUNNER (ADDED 2026-11-25, user; launcher -Trial 1 with -Gold 1 -GoldScore 1, tag _trial). Off unless UTIL_PROFIT_LOCK_TRIAL=1.
# Not a lending rule: it only collects data for a learner of "best jump from the 5-day score slope".
# One trial: settle at the base rate (3) -> FIRST jump (e.g. +5) -> 5 days at the new rate: record the 5-day score slope (least-squares line,
# absolute per day and relative = slope / mean score) and the score before (mean of days 4-5) -> SECOND jump (from the menu) -> 5 days:
# score after (mean of days 4-5), delta score = after - before, 5-day slope after -> back to the base, settle, next trial.
# Sweep: every SECOND jump for one FIRST jump, then the next FIRST jump (5, 4, 3, 2, 1 by default); TRIAL_REPS full repeats.
# Rows go to <log>_trial.csv. Env: UTIL_PROFIT_LOCK_TRIAL_FIRST, _SECOND (comma lists), _BASE, _WIN, _BAND, _SETTLE_MIN, _SETTLE_MAX, _REPS.
UTIL_PROFIT_LOCK_TRIAL = os.environ.get("UTIL_PROFIT_LOCK_TRIAL", "0") == "1"
def _tr_list(name, default):
    return [float(x) for x in os.environ.get(name, default).split(",") if x.strip()]
UTIL_PROFIT_LOCK_TRIAL_FIRST = _tr_list("UTIL_PROFIT_LOCK_TRIAL_FIRST", "5,4,3,2,1")
UTIL_PROFIT_LOCK_TRIAL_SECOND = _tr_list("UTIL_PROFIT_LOCK_TRIAL_SECOND", "-5,-4,-3,-2,-1,-0.5,-0.2,-0.1,-0.02,0.02,0.1,0.2,0.5,1,2,3,4,5")
UTIL_PROFIT_LOCK_TRIAL_BASE = float(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_BASE", "3.0"))
UTIL_PROFIT_LOCK_TRIAL_WIN = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_WIN", "5"))      # days at the second-jump rate and the settle window at the base
UTIL_PROFIT_LOCK_TRIAL_SLOPE_WIN = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_SLOPE_WIN", "3"))   # days used for the SLOPE measurement after the first jump (user 2026-11-25: 3 days)
UTIL_PROFIT_LOCK_TRIAL_BAND = float(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_BAND", "0.03"))
UTIL_PROFIT_LOCK_TRIAL_SETTLE_MIN = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_SETTLE_MIN", "5"))
UTIL_PROFIT_LOCK_TRIAL_SETTLE_MAX = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_SETTLE_MAX", "30"))
UTIL_PROFIT_LOCK_TRIAL_REPS = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_REPS", "1"))
def _trial_log(row):
    if not UTIL_PROFIT_LOCK_LOG:
        return
    import csv as _c
    _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_trial.csv")
    _new = not os.path.exists(_f)
    with open(_f, "a", newline="", encoding="utf-8") as _h:
        _w = _c.writer(_h)
        if _new:
            _w.writerow(["trial", "rep", "first_jump", "second_jump", "day_first", "day_end", "base_rate", "rate1", "rate2", "base_settle_days",
                         "slope1_abs", "slope1_rel", "score_before", "util_before", "score_after", "util_after", "delta_score", "slope2_abs", "slope2_rel"])
        _w.writerow(row)
def _tr_slope(sc):
    n_ = len(sc); mx_ = (n_ - 1) / 2.0; my_ = sum(sc) / n_
    den_ = sum((i_ - mx_) ** 2 for i_ in range(n_))
    b_ = sum((i_ - mx_) * (y_ - my_) for i_, y_ in enumerate(sc)) / den_ if den_ > 0 else 0.0
    return b_, (b_ / my_ if abs(my_) > 1e-12 else 0.0)
def _trial_pick(lk, old_rate, u, day):
    t = lk.setdefault("trial", {"phase": "base", "ki": 0, "ji": 0, "rep": 0, "id": 0, "scores": [], "utils": []})
    old_rate = float(old_rate); u = float(u)
    sc = float(_observed_rate_objective(lk, old_rate, u, day, "gjs_hist")[0])
    t["scores"].append(sc); t["utils"].append(u)
    n = len(t["scores"]); W = UTIL_PROFIT_LOCK_TRIAL_WIN; SW = UTIL_PROFIT_LOCK_TRIAL_SLOPE_WIN
    FIRST = UTIL_PROFIT_LOCK_TRIAL_FIRST; SECOND = UTIL_PROFIT_LOCK_TRIAL_SECOND
    def _c(r_):
        return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), float(r_)))
    base = _c(UTIL_PROFIT_LOCK_TRIAL_BASE)
    def _go(to, why, phase):
        t.update(phase=phase, scores=[], utils=[])
        return to, why
    def _next_first():
        t["ji"] = 0; t["ki"] += 1
        if t["ki"] >= len(FIRST):
            t["ki"] = 0; t["rep"] += 1
            if t["rep"] >= UTIL_PROFIT_LOCK_TRIAL_REPS:
                t["phase"] = "done"
    ph = t["phase"]
    if ph == "done":
        return old_rate, "trial_done_hold"
    if ph == "base":
        w_ = t["scores"][-W:]
        m_ = sum(w_) / len(w_)
        settled_ = n >= UTIL_PROFIT_LOCK_TRIAL_SETTLE_MIN and len(w_) >= W and abs(m_) > 1e-12 and max(abs(x_ - m_) for x_ in w_) / abs(m_) <= UTIL_PROFIT_LOCK_TRIAL_BAND + 1e-12
        if not (settled_ or n >= UTIL_PROFIT_LOCK_TRIAL_SETTLE_MAX):
            return old_rate, "trial_base_wait_d%d" % n
        t["id"] += 1; t["base_days"] = n; t["base_rate_seen"] = old_rate
        k_ = FIRST[t["ki"]]
        t["day_first"] = day
        return _go(_c(base + k_), "trial%d_first_jump_%+g_from_base_%.3f_settled_%dd" % (t["id"], k_, old_rate, n), "w1")
    if ph == "w1":
        if n < SW:
            return old_rate, "trial_w1_wait_d%d" % n
        sl_abs, sl_rel = _tr_slope(t["scores"][-SW:])
        ji = t["ji"]
        while ji < len(SECOND) and abs(_c(old_rate + SECOND[ji]) - old_rate - SECOND[ji]) > 1e-9:
            ji += 1          # skip second jumps that would leave the rate range
        if ji >= len(SECOND):
            _next_first()
            return _go(base, "trial_sweep_complete_back_to_base", t["phase"] if t["phase"] == "done" else "base")
        t["ji"] = ji
        t.update(r1=old_rate, slope1_abs=sl_abs, slope1_rel=sl_rel, sc_before=sum(t["scores"][-2:]) / 2.0, u_before=sum(t["utils"][-2:]) / 2.0)
        return _go(_c(old_rate + SECOND[ji]), "trial%d_slope5d_%.4f_rel_%.4f_second_jump_%+g" % (t["id"], sl_abs, sl_rel, SECOND[ji]), "w2")
    if ph == "w2":
        if n < W:
            return old_rate, "trial_w2_wait_d%d" % n
        sl2_abs, sl2_rel = _tr_slope(t["scores"][-W:])
        sc_after = sum(t["scores"][-2:]) / 2.0; u_after = sum(t["utils"][-2:]) / 2.0
        _trial_log([t["id"], t["rep"], FIRST[t["ki"]], SECOND[t["ji"]], t["day_first"], day, round(base, 4), round(t["r1"], 4), round(old_rate, 4), t["base_days"],
                    round(t["slope1_abs"], 5), round(t["slope1_rel"], 5), round(t["sc_before"], 4), round(t["u_before"], 4), round(sc_after, 4), round(u_after, 4),
                    round(sc_after - t["sc_before"], 4), round(sl2_abs, 5), round(sl2_rel, 5)])
        t["ji"] += 1
        if t["ji"] >= len(SECOND):
            _next_first()
        return _go(base, "trial%d_done_delta_%.4f_back_to_base" % (t["id"], sc_after - t["sc_before"]), "done" if t["phase"] == "done" else "base")
    return old_rate, "trial_unknown_phase"
# RANDOM-CHAIN DATA COLLECTION for the slope-jump contextual bandit (ADDED 2026-11-25, user; UTIL_PROFIT_LOCK_TRIAL=1 and UTIL_PROFIT_LOCK_TRIAL_MODE=chain).
# Start at the base rate (3), first jump +5, then forever: wait SLOPE_WIN (3) days at the new rate, measure the 3-day score slope (state), complete the
# row of the previous jump (score before / after, change, slope before, PREVIOUS slope before it, slope after), draw a RANDOM jump (50 percent uniform on the
# 0.02 grid in +-JMAX, 50 percent log-uniform magnitude, random sign; only jumps that stay inside the rate range), take it, and repeat. If the mean
# utilisation of the last 3 days is below RESET_UTIL (0.40) or no valid jump exists, the chain is reset to the base rate and a new chain starts.
# Rows go to <log>_chain.csv.   Env: UTIL_PROFIT_LOCK_TRIAL_JMAX (5.0), _RESET_UTIL (0.40), _SEED (12345).
UTIL_PROFIT_LOCK_TRIAL_MODE = os.environ.get("UTIL_PROFIT_LOCK_TRIAL_MODE", "sweep")
UTIL_PROFIT_LOCK_TRIAL_JMAX = float(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_JMAX", "5.0"))
UTIL_PROFIT_LOCK_TRIAL_RESET_UTIL = float(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_RESET_UTIL", "0.40"))
UTIL_PROFIT_LOCK_TRIAL_SEED = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_SEED", "12345"))
UTIL_PROFIT_LOCK_TRIAL_CHAIN_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_CHAIN_DAYS", "3"))   # days between random jumps in chain mode (the slope still uses the last SLOPE_WIN days)
def _chain_log(row):
    if not UTIL_PROFIT_LOCK_LOG:
        return
    import csv as _c
    _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_chain.csv")
    _new = not os.path.exists(_f)
    with open(_f, "a", newline="", encoding="utf-8") as _h:
        _w = _c.writer(_h)
        if _new:
            _w.writerow(["step", "chain", "day", "rate_before", "rate_after", "jump", "slope_prev_abs", "slope_prev_rel", "slope_abs", "slope_rel",
                         "score_before", "score_after", "delta_score", "util_before", "util_after", "slope_after_abs", "slope_after_rel"])
        _w.writerow(row)
def _chain_pick(lk, old_rate, u, day):
    import math as _m, random as _rnd
    t = lk.setdefault("chain", {"phase": "base", "chain": 0, "step": 0, "scores": [], "utils": [], "prev": None, "cur": None, "pend": None,
                                "rng": _rnd.Random(UTIL_PROFIT_LOCK_TRIAL_SEED)})
    old_rate = float(old_rate); u = float(u)
    sc = float(_observed_rate_objective(lk, old_rate, u, day, "gjs_hist")[0])
    t["scores"].append(sc); t["utils"].append(u)
    n = len(t["scores"]); W = UTIL_PROFIT_LOCK_TRIAL_WIN; SW = UTIL_PROFIT_LOCK_TRIAL_SLOPE_WIN
    def _c(r_):
        return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), float(r_)))
    base = _c(UTIL_PROFIT_LOCK_TRIAL_BASE)
    def _go(to, why, phase):
        t.update(phase=phase, scores=[], utils=[])
        return to, why
    rng = t["rng"]
    if t["phase"] == "base":
        w_ = t["scores"][-W:]
        m_ = sum(w_) / len(w_)
        settled_ = n >= UTIL_PROFIT_LOCK_TRIAL_SETTLE_MIN and len(w_) >= W and abs(m_) > 1e-12 and max(abs(x_ - m_) for x_ in w_) / abs(m_) <= UTIL_PROFIT_LOCK_TRIAL_BAND + 1e-12
        if not (settled_ or n >= UTIL_PROFIT_LOCK_TRIAL_SETTLE_MAX):
            return old_rate, "chain_base_wait_d%d" % n
        t["chain"] += 1; t.update(prev=None, cur=None, pend=None)
        return _go(_c(base + UTIL_PROFIT_LOCK_TRIAL_FIRST[0]), "chain%d_start_first_jump_%+g" % (t["chain"], UTIL_PROFIT_LOCK_TRIAL_FIRST[0]), "run")
    if n < max(SW, UTIL_PROFIT_LOCK_TRIAL_CHAIN_DAYS):
        return old_rate, "chain_wait_d%d" % n
    sl_abs, sl_rel = _tr_slope(t["scores"][-SW:])
    sc2 = sum(t["scores"][-2:]) / 2.0; u2 = sum(t["utils"][-2:]) / 2.0
    pend = t["pend"]
    if pend is not None:
        pa, pr = (pend["prev"] if pend["prev"] is not None else ("", ""))
        _chain_log([t["step"], t["chain"], day, round(pend["rate"], 4), round(old_rate, 4), round(pend["jump"], 4),
                    pa if pa == "" else round(pa, 5), pr if pr == "" else round(pr, 5), round(pend["cur"][0], 5), round(pend["cur"][1], 5),
                    round(pend["score"], 4), round(sc2, 4), round(sc2 - pend["score"], 4), round(pend["util"], 4), round(u2, 4), round(sl_abs, 5), round(sl_rel, 5)])
        t["prev"] = pend["cur"]
    t["cur"] = (sl_abs, sl_rel)
    if sum(t["utils"][-SW:]) / SW < UTIL_PROFIT_LOCK_TRIAL_RESET_UTIL:
        t["pend"] = None
        return _go(base, "chain%d_reset_low_util_%.2f_back_to_base" % (t["chain"], sum(t["utils"][-SW:]) / SW), "base")
    jmax = UTIL_PROFIT_LOCK_TRIAL_JMAX
    jump = None
    for _ in range(80):
        if rng.random() < 0.5:
            mag = rng.randint(1, int(round(jmax / 0.02))) * 0.02
        else:
            mag = max(0.02, round(_m.exp(rng.uniform(_m.log(0.02), _m.log(jmax))) / 0.02) * 0.02)
        j_ = mag if rng.random() < 0.5 else -mag
        if abs(_c(old_rate + j_) - old_rate - j_) < 1e-9 and abs(j_) >= 0.02 - 1e-9:
            jump = round(j_, 4)
            break
    if jump is None:
        t["pend"] = None
        return _go(base, "chain%d_reset_no_valid_jump" % t["chain"], "base")
    t["step"] += 1
    t["pend"] = {"rate": old_rate, "jump": jump, "cur": t["cur"], "prev": t["prev"], "score": sc2, "util": u2}
    return _go(_c(old_rate + jump), "chain%d_step%d_slope_rel_%.4f_random_jump_%+g" % (t["chain"], t["step"], sl_rel, jump), "run")
# DAILY WAIT-OR-JUMP DATA COLLECTION (ADDED 2026-11-26, user: the learner must learn how long to wait and act at once on a steep fall).
# UTIL_PROFIT_LOCK_TRIAL=1 and UTIL_PROFIT_LOCK_TRIAL_MODE=daily.  STARTING RULES = GJS10-QH: the simulator's OWN _gjs_pick (golden-section search,
# quick settle, hold watch; the PROBE is OFF, user), with the switches set by the launcher.  Every day the collector asks _gjs_pick, on a COPY of its
# memory, what the rules would do, then follows it or CHANGES it.  For each new rate a plan is drawn WITHOUT looking at the state:
#   waiting: 50% as the rules; 20% EARLY (on day 1..4 of a search, if the rules are still waiting, take the move they would make if that day were
#   the pass day); 30% LONGER (when the rules first want to move, keep waiting 1..4 more days, then do what they say that day).
#   jump: 60% the rules' size; else x 0.5, 0.75, 1.25 or 1.5.
# OWN MOVES: on any day after settling, also while holding, with probability OWN_P (0.05) a random change UP or DOWN (0.1 to 5 points) replaces the
# decision; the rules then watch the new rate.  Every RESTART_DAYS (120) a new search starts from the base with the memory cleared (forced=restart),
# so one run holds several searches.  Settle at the start and after a restart (forced=settle).
# UTIL_PROFIT_LOCK_TRIAL_CHANGES=0: no changes, settle or restart = pure GJS10-QH, to check the collector against a normal run.
# OBSERVATION: chg_1 .. chg_9 = relative change of today's score against the score 1 .. 9 days earlier.  At day d at a rate only chg_1..chg_d are
# filled (d days back = the last day before the jump); while holding longer than 9 days all nine are a rolling window.
# One row per day goes to <log>_daily.csv: the observation and the rule memory BEFORE the decision, what the rules said, and what was done.
# Env: UTIL_PROFIT_LOCK_TRIAL_CHANGES (1), _OWN_P (0.05), _RESTART_DAYS (120), plus _RESET_UTIL, _SEED, _BASE of the chain.
UTIL_PROFIT_LOCK_TRIAL_CHANGES = os.environ.get("UTIL_PROFIT_LOCK_TRIAL_CHANGES", "1") != "0"
UTIL_PROFIT_LOCK_TRIAL_OWN_P = float(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_OWN_P", "0.05"))
UTIL_PROFIT_LOCK_TRIAL_RESTART_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_TRIAL_RESTART_DAYS", "120"))
def _dg_own_jump(rng, rate):
    """a random change up or down, log-uniform size 0.1 to 5 points on the 0.02 grid, kept inside the rate range (0.0 if none found)."""
    import math as _m
    for _ in range(80):
        mag = round(_m.exp(rng.uniform(_m.log(0.1), _m.log(5.0))) / 0.02) * 0.02
        j_ = mag if rng.random() < 0.5 else -mag
        if abs(_cl_cr(rate + j_) - rate - j_) < 1e-9:
            return round(j_, 4)
    return 0.0
def _dg_rules(lk, old_rate, u, day, sc, pass_today=False):
    """what the rules (_gjs_pick) would do today, computed on COPIES of their memory -> (new rate, action text, memory after, score history after).
    pass_today=True asks for the move they would make if today were the 5th (pass) day at this rate."""
    import copy as _cp
    global _gjs_log
    tmp = dict(lk)
    for k_ in ("gjs", "gjs_hist"):
        if k_ in lk:
            tmp[k_] = _cp.deepcopy(lk[k_])
    if pass_today:
        g = tmp.setdefault("gjs", {"phase": "init"})
        if g.get("rate") is None or abs(g["rate"] - old_rate) > 1e-9:
            g.update(rate=old_rate, scores=[sc] * 4, utils=[u] * 4, peak=sc)
        elif 0 < len(g["scores"]) < 4:
            need_ = 4 - len(g["scores"])
            g["scores"] = [g["scores"][0]] * need_ + g["scores"]
            g["utils"] = [g["utils"][0]] * need_ + g["utils"]
    keep_log = _gjs_log
    _gjs_log = lambda row: None          # these calls are questions, not decisions: keep them out of the _gjs.csv (the daily csv is the record)
    try:
        new, act = _gjs_pick(tmp, old_rate, u, day)
    finally:
        _gjs_log = keep_log
    return float(new), str(act), tmp.get("gjs"), tmp.get("gjs_hist")
def _daily_log(row):
    if not UTIL_PROFIT_LOCK_LOG:
        return
    import csv as _c
    _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", "_daily.csv")
    _new = not os.path.exists(_f)
    with open(_f, "a", newline="", encoding="utf-8") as _h:
        _w = _c.writer(_h)
        if _new:
            _w.writerow(["day", "rate", "util", "util_chg", "score", "days_at_rate", "fall_peak", "last_jump", "rule_call", "rule_move", "jump", "new_rate",
                         "forced", "plan_wait", "plan_factor", "holding", "held_days", "fall_hold_best", "base", "base_score", "ceiling", "base_gap",
                         "vs_base", "ceil_gap", "prev_base_gap", "n_failed", "fail_above_gap", "fail_below_gap", "failed_rates", "rule_action"]
                        + ["chg_%d" % k_ for k_ in range(1, 10)])
        _w.writerow(row)
def _daily_pick(lk, old_rate, u, day):
    import random as _rnd
    t = lk.setdefault("daily", {"rate": None, "scores": [], "settle": UTIL_PROFIT_LOCK_TRIAL_CHANGES, "last_jump": 0.0, "hist": [], "utils": [],
                                "search_start": None, "held": 0, "rng": _rnd.Random(UTIL_PROFIT_LOCK_TRIAL_SEED)})
    old_rate = float(old_rate); u = float(u)
    sc = float(_observed_rate_objective(lk, old_rate, u, day, "daily_hist")[0])
    if t["rate"] is None or abs(t["rate"] - old_rate) > 1e-9:      # new rate in force: start counting days at it, draw its plan
        rng_ = t["rng"]; p_ = rng_.random()
        plan = ("gjc", 0) if p_ < 0.5 else (("early", rng_.choice([1, 2, 3, 4])) if p_ < 0.7 else ("longer", rng_.choice([1, 2, 3, 4])))
        pf = 1.0 if rng_.random() < 0.6 else rng_.choice([0.5, 0.75, 1.25, 1.5])
        if not UTIL_PROFIT_LOCK_TRIAL_CHANGES:
            plan, pf = ("gjc", 0), 1.0
        t.update(rate=old_rate, scores=[], plan=plan, pf=pf, delay=None, early_used=False)
    util_chg = u - t["utils"][-1] if t["utils"] else ""
    t["scores"].append(sc); t["utils"].append(u)
    s_ = t["scores"]; n = len(s_)
    peak = max(s_)
    fall = (peak - sc) / abs(peak) if abs(peak) > 1e-12 else 0.0
    last_jump = t["last_jump"]
    hist = t["hist"]                                           # every daily score of the run
    hist.append(sc)
    def _chg(k):
        if k > min(n, 9) or len(hist) <= k or abs(hist[-1 - k]) <= 1e-12:
            return ""
        return round((sc - hist[-1 - k]) / abs(hist[-1 - k]), 5)
    obs = [_chg(k) for k in range(1, 10)]
    def _c(r_):
        return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), float(r_)))
    start = _c(UTIL_PROFIT_LOCK_TRIAL_BASE)
    # ---- the rules' memory BEFORE today's decision ----
    g = lk.get("gjs") or {}
    holding = g.get("phase") == "done"
    t["held"] = t["held"] + 1 if holding else 0
    mb, mbs, mc = g.get("base"), g.get("base_sc"), g.get("ceil")
    mf = list(g.get("failed", []))
    hold_best_fall = ""
    if holding and mb is not None:                              # same comparison score as the hold watch in _gjs_pick
        seen_ = (list(g["scores"]) if g.get("rate") is not None and abs(g["rate"] - old_rate) <= 1e-9 else []) + [sc]
        hb = max(float(g.get("hold_best", mbs or sc)), sum(seen_[-3:]) / 3.0 if len(seen_) >= 3 else float(mbs or sc))
        hold_best_fall = (hb - sc) / abs(hb) if abs(hb) > 1e-12 else 0.0
    earlier_ = [r_ for r_, _s in g.get("base_hist", []) if abs(r_ - old_rate) > 0.01]
    prev_base_gap = (earlier_[-1] - old_rate) if earlier_ else ""      # where "cut back to the earlier base" would go
    base_gap = "" if mb is None else old_rate - mb
    vs_base = "" if (mbs is None or abs(mbs) <= 1e-12) else (sc - mbs) / abs(mbs)
    ceil_gap = "" if mc is None else mc - old_rate
    above_ = [f_ - old_rate for f_ in mf if f_ > old_rate + 0.01]
    below_ = [old_rate - f_ for f_ in mf if f_ < old_rate - 0.01]
    # ---- today's decision ----
    jump, forced, rule_call, rule_move, rule_act = 0.0, "", "wait", 0.0, ""
    plan_wait, plan_factor = "%s%d" % t["plan"], t["pf"]
    if t["settle"] and ((n >= 5 and u >= UTIL_PROFIT_LOCK_TRIAL_RESET_UTIL) or n >= 30):
        t["settle"] = False
    if t["settle"]:
        forced = "settle"                      # a real wait, kept for the learner's value fit
    elif UTIL_PROFIT_LOCK_TRIAL_CHANGES and t["search_start"] is not None and day - t["search_start"] >= UTIL_PROFIT_LOCK_TRIAL_RESTART_DAYS:
        jump, forced = start - old_rate, "restart"          # new search with a clear memory (not a choice of the learner)
        lk.pop("gjs", None)
        t.update(settle=True, search_start=None, held=0)
        if abs(jump) < 1e-9:
            t.update(scores=[])
    else:
        if t["search_start"] is None:
            t["search_start"] = day
        new_r, rule_act, mem, mem_hist = _dg_rules(lk, old_rate, u, day, sc)
        rule_move = new_r - old_rate if abs(new_r - old_rate) > 0.005 else 0.0
        if rule_move:
            rule_call = "hold_watch" if rule_act.startswith("gjs_HOLD") else "move"
        elif holding:
            rule_call = "hold"
        def _commit(mem_, hist_):
            if mem_ is not None:
                lk["gjs"] = mem_
            if hist_ is not None:
                lk["gjs_hist"] = hist_
        own = 0.0
        if UTIL_PROFIT_LOCK_TRIAL_CHANGES and t["rng"].random() < UTIL_PROFIT_LOCK_TRIAL_OWN_P:
            own = _dg_own_jump(t["rng"], old_rate)
        kind, k = t["plan"]
        if own:
            _commit(mem, mem_hist)
            jump, plan_wait = own, "own"
        elif kind == "early" and not rule_move and not holding and not t["early_used"] and n >= k:
            t["early_used"] = True
            new_e, _a, mem_e, hist_e = _dg_rules(lk, old_rate, u, day, sc, pass_today=True)
            if abs(new_e - old_rate) > 0.005:
                _commit(mem_e, hist_e)
                jump = _c(old_rate + t["pf"] * (new_e - old_rate)) - old_rate
            else:
                _commit(mem, mem_hist)
        elif rule_move:
            if t["delay"] is None:
                t["delay"] = k if kind == "longer" else 0
            if t["delay"] > 0:                  # wait longer: the rules' memory only records today's reading, not today's decision
                t["delay"] -= 1
                gm = lk.get("gjs")
                if gm is None or gm.get("rate") is None:
                    _commit(mem, mem_hist)
                else:
                    if abs(gm["rate"] - old_rate) > 1e-9:
                        gm.update(rate=old_rate, scores=[], utils=[], peak=None)
                    gm["scores"].append(sc); gm["utils"].append(u)
                    gm["peak"] = sc if gm["peak"] is None else max(gm["peak"], sc)
            else:
                _commit(mem, mem_hist)
                jump = _c(old_rate + t["pf"] * rule_move) - old_rate
                if abs(jump) < 0.005:
                    jump = rule_move
        else:
            _commit(mem, mem_hist)
    new = _c(old_rate + jump)
    def _r(x, k=5):
        return "" if x is None or x == "" else round(x, k)
    _daily_log([day, round(old_rate, 4), round(u, 4), _r(util_chg), round(sc, 4), n, round(fall, 5), round(last_jump, 4), rule_call, round(rule_move, 4),
                round(new - old_rate, 4), round(new, 4), forced, plan_wait, plan_factor, int(holding), t["held"], _r(hold_best_fall), _r(mb, 4), _r(mbs, 4),
                _r(mc, 4), _r(base_gap, 4), _r(vs_base), _r(ceil_gap, 4), _r(prev_base_gap, 4), len(mf), _r(min(above_) if above_ else "", 4),
                _r(min(below_) if below_ else "", 4), ";".join("%.4f" % f_ for f_ in mf), rule_act] + obs)
    if abs(new - old_rate) > 1e-9:
        t["last_jump"] = new - old_rate
        return new, "daily_%s_move_%+g_after_%dd%s" % (rule_call, new - old_rate, n, "_restart" if forced == "restart" else "")
    return old_rate, "daily_%s_wait_d%d" % (rule_call, n)
# WAIT-RULE LEARNER (ADDED 2026-11-26, user). Off unless UTIL_PROFIT_LOCK_WR=1 (driven by utilbandit/rl_wait_rules_200d.py).
# Idea (user): note the score when a wait STARTS and when it ENDS; the change between them decides how long to wait further and then the rate change.
#   Day 1 at a rate: its score is the START score.  Day 2: first look.  change = (score - start) / start  ->  BAND (rise / fall size)
#   rule of that band: wait N more days (0 = decide now).  When a wait ends the change is measured again from the SAME start score.  HOW LONG TO WAIT
#   DEPENDS ON THE SCORE CHANGE: if the band it is in NOW asks for more days than already waited since the first look, wait the rest (days already
#   waited count); a band that asks for no more than that decides at once.  The decision is that band's: "gjc" (GJC's golden-section move), "keep",
#   or a rate change of its own such as "-0.5" or "+2" (training uses "gjc" only).
#   "keep" (or no GJC step left): the start score is kept; the next look is max(1, N) days later.
#   NOTHING is looked at between the start and the end of a wait, and no daily scores are recorded.
# GJC memory (base, base score, ceiling, failed rates, earlier bases) is kept to compute the "gjc" move: a change of -10% or worse = the rate fails.
# Records: <log>_waits.csv (one row per look: start score, end score, days waited, change, decision, rate change) and
#          <log>_waits_run.csv (one line, rewritten: last day, mean score, rate; used to judge a try).
UTIL_PROFIT_LOCK_WR = os.environ.get("UTIL_PROFIT_LOCK_WR", "0") == "1"
UTIL_PROFIT_LOCK_WR_TABLE = os.environ.get("UTIL_PROFIT_LOCK_WR_TABLE", "")
WR_BANDS = ["fall_15_up", "fall_10_15", "fall_5_10", "fall_3_5", "steady", "rise_3_5", "rise_5_10", "rise_10_15", "rise_15_up"]
def _wr_band(chg):
    for edge_, name_ in ((-0.15, "fall_15_up"), (-0.10, "fall_10_15"), (-0.05, "fall_5_10"), (-0.03, "fall_3_5")):
        if chg <= edge_ + 1e-9:
            return name_
    for edge_, name_ in ((0.15, "rise_15_up"), (0.10, "rise_10_15"), (0.05, "rise_5_10"), (0.03, "rise_3_5")):
        if chg >= edge_ - 1e-9:
            return name_
    return "steady"
def _wr_gjc(t, rate, sc, chg):
    """GJC's golden-section decision for this rate -> (target rate, memory after the decision)."""
    m = {"base": t["base"], "base_sc": t["base_sc"], "ceil": t["ceil"], "failed": list(t["failed"]), "bases": list(t["bases"]), "done": False}
    def _nxt(b):
        st = 5.0 if m["ceil"] is None else 0.381966 * (m["ceil"] - b)
        to = _cl_cr(b + st)
        if st < 0.02 - 1e-9 or to <= b + 1e-9:
            m["done"] = True
            return b
        return to
    def _mark_failed():
        m["ceil"] = rate if m["ceil"] is None else min(m["ceil"], rate)
        m["failed"].append(round(rate, 4))
    if chg <= -0.10 + 1e-9:
        if t["done"]:                      # a large fall while holding: back to the earlier base (hold watch)
            _mark_failed()
            earlier = [(r_, s_) for r_, s_ in m["bases"] if r_ < rate - 0.01]
            if earlier:
                m["base"], m["base_sc"] = earlier[-1]
                return m["base"], m
            m["base"], m["base_sc"] = None, None
            return _cl_cr(rate - 5.0), m
        _mark_failed()
        if m["base"] is None or m["base"] >= rate - 1e-9:
            return _cl_cr(rate - 5.0), m
        return _nxt(m["base"]), m
    if m["base"] is not None and m["base_sc"] is not None and sc <= m["base_sc"] and rate > m["base"] + 1e-9:
        _mark_failed()
        return _nxt(m["base"]), m
    m["base"], m["base_sc"] = rate, sc
    m["bases"].append((rate, sc))
    if m["ceil"] is not None and rate >= m["ceil"] - 1e-9:
        m["ceil"] = None
    return _nxt(rate), m
def _wr_write(suffix, header, row, append):
    if not UTIL_PROFIT_LOCK_LOG:
        return
    import csv as _c
    _f = UTIL_PROFIT_LOCK_LOG.replace("_lock_log.csv", suffix)
    _new = not append or not os.path.exists(_f)
    with open(_f, "a" if append else "w", newline="", encoding="utf-8") as _h:
        _w = _c.writer(_h)
        if _new:
            _w.writerow(header)
        _w.writerow(row)
def _wr_pick(lk, old_rate, u, day):
    import json as _j
    t = lk.get("wr")
    if t is None:
        table = _j.loads(UTIL_PROFIT_LOCK_WR_TABLE)
        t = lk["wr"] = {"table": table, "rate": None, "base": None, "base_sc": None, "ceil": None, "failed": [], "bases": [], "done": False,
                        "sum": 0.0, "count": 0}
    old_rate = float(old_rate); u = float(u)
    sc = float(_observed_rate_objective(lk, old_rate, u, day, "wr_hist")[0])
    if t["rate"] is None or abs(t["rate"] - old_rate) > 1e-9:      # day 1 at a rate: this score is the START score
        t.update(rate=old_rate, n=0, start=sc, start_day=day, due=2, first=2, best_end=None)
    t["n"] += 1
    t["sum"] += sc; t["count"] += 1
    _wr_write("_waits_run.csv", ["last_day", "days", "mean_score", "rate"], [day, t["count"], round(t["sum"] / t["count"], 5), round(old_rate, 4)], False)
    n = t["n"]
    if n < t["due"]:
        return old_rate, "wr_wait_d%d" % n
    # COMPARISON SCORE (user, 2026-11-26): while SEARCHING, the START score; while HOLDING (golden section has no further step), the BEST
    # end-of-wait score at this rate, so that a fall after a recovery is seen.  Only end-of-wait scores are used.
    use_best = t["done"] and t["best_end"] is not None
    ref = t["best_end"] if use_best else t["start"]
    chg = (sc - ref) / abs(ref) if abs(ref) > 1e-12 else 0.0
    t["best_end"] = sc if t["best_end"] is None else max(t["best_end"], sc)
    band = _wr_band(chg)
    wait_ = int(t["table"]["wait"][band])
    base_, base_sc_, ceil_, failed_ = t["base"], t["base_sc"], t["ceil"], list(t["failed"])
    def _record(decision, new_):
        _wr_write("_waits.csv", ["start_day", "end_day", "rate", "start_score", "end_score", "days_waited", "change_pct", "band", "decision",
                                 "new_rate", "rate_change", "base", "base_score", "ceiling", "failed_rates", "compare_score", "compared_with"],
                  [t["start_day"], day, round(old_rate, 4), round(t["start"], 4), round(sc, 4), day - t["start_day"], round(100.0 * chg, 2), band, decision,
                   round(new_, 4), round(new_ - old_rate, 4), "" if base_ is None else round(base_, 4), "" if base_sc_ is None else round(base_sc_, 4),
                   "" if ceil_ is None else round(ceil_, 4), ";".join("%.4f" % f_ for f_ in failed_), round(ref, 4), "best_end" if use_best else "start"], True)
    waited_ = n - t["first"]                                        # days waited since the first look of this wait
    if wait_ > waited_:                                             # the change seen NOW asks for a longer wait: same start score
        more_ = wait_ - waited_
        t["due"] = n + more_
        _record("wait_%d_more" % more_, old_rate)
        return old_rate, "wr_%s_wait_%d_more" % (band, more_)
    act = str(t["table"]["act"][band])
    new = old_rate
    if act != "keep":
        target, m = _wr_gjc(t, old_rate, sc, chg)
        new = target if act == "gjc" else _cl_cr(old_rate + float(act))
        if act == "gjc" or abs(new - old_rate) > 0.005:
            t.update(base=m["base"], base_sc=m["base_sc"], ceil=m["ceil"], failed=m["failed"], bases=m["bases"], done=m["done"] and act == "gjc")
    if abs(new - old_rate) <= 0.005:                                # no change: keep watching from the same start score
        nxt_ = n + max(1, wait_)
        t.update(due=nxt_, first=nxt_)                              # the next look starts a new wait (same start score)
        _record("%s_keep" % act, old_rate)
        return old_rate, "wr_%s_keep" % band
    _record(act, new)
    return new, "wr_%s_%s_to_%.3f" % (band, act, new)
def _js_pick(lk, old_rate, u, day):
    if UTIL_PROFIT_LOCK_WR:
        return _wr_pick(lk, old_rate, u, day)
    if UTIL_PROFIT_LOCK_TRIAL:
        if UTIL_PROFIT_LOCK_TRIAL_MODE == "daily":
            return _daily_pick(lk, old_rate, u, day)
        if UTIL_PROFIT_LOCK_TRIAL_MODE == "chain":
            return _chain_pick(lk, old_rate, u, day)
        return _trial_pick(lk, old_rate, u, day)
    if UTIL_PROFIT_LOCK_JS_SCORE:
        if UTIL_PROFIT_LOCK_GJS_BE_PLUS > 0.0 or UTIL_PROFIT_LOCK_GJS_BE_ON:
            return _be_floor(lk, old_rate, u, day, _gjs_pick, "gjs")
        return _gjs_pick(lk, old_rate, u, day)
    if UTIL_PROFIT_LOCK_GJS_BE_PLUS > 0.0 or UTIL_PROFIT_LOCK_GJS_BE_ON:
        ret_rate, action = _be_floor(lk, old_rate, u, day, _gjc_cr_pick if UTIL_PROFIT_LOCK_JS_CR else _js_pick_core, "gjc")
    elif UTIL_PROFIT_LOCK_JS_CR:
        ret_rate, action = _gjc_cr_pick(lk, old_rate, u, day)
    else:
        ret_rate, action = _js_pick_core(lk, old_rate, u, day)
    if UTIL_PROFIT_LOCK_JS_3PT_CURVE:
        js = lk.setdefault("js", {})
        pts = js.setdefault("gjc_3pts", [])
        if js.get("enforce_tracking") is None:
            init_days = day if (day >= 5 and abs(round(float(old_rate), 4) - 3.0) < 1e-4) else 1
            enf = js.setdefault("enforce_tracking", {
                "rate": round(float(old_rate), 4),
                "days": init_days,
                "utils": [float(u)],
                "scores": [_observed_rate_objective(lk, old_rate, u, day, "js_guard_hist")[0]]
            })
        else:
            enf = js["enforce_tracking"]
            if abs(round(float(old_rate), 4) - enf["rate"]) > 1e-4:
                if enf["days"] >= 5:
                    r_rec = enf["rate"]
                    u_rec = sum(enf["utils"]) / len(enf["utils"])
                    sc_rec = sum(enf["scores"]) / len(enf["scores"])
                    if not any(abs(r_rec - p[0]) < 1e-4 for p in pts):
                        pts.append((r_rec, u_rec, sc_rec, enf["days"]))
                enf["rate"] = round(float(old_rate), 4)
                enf["days"] = 0
                enf["utils"] = []
                enf["scores"] = []
            enf["days"] += 1
            enf["utils"].append(float(u))
            sc_now = _observed_rate_objective(lk, old_rate, u, day, "js_guard_hist")[0]
            enf["scores"].append(float(sc_now))
        rate_changes = abs(round(float(ret_rate), 4) - round(float(old_rate), 4)) > 1e-4
        if rate_changes and enf["days"] >= 5:
            r_rec = enf["rate"]
            u_rec = sum(enf["utils"]) / len(enf["utils"])
            sc_rec = sum(enf["scores"]) / len(enf["scores"])
            if not any(abs(r_rec - p[0]) < 1e-4 for p in pts):
                pts.append((r_rec, u_rec, sc_rec, enf["days"]))
        if len(pts) >= 3 and js.get("phase") != "done":
            js["phase"] = "done"
            js["handover_3pt"] = True
            best_pt = max(pts, key=lambda x: x[2])
            js["best"] = best_pt[0]
            return old_rate, "js_3pt_collected_handover_to_utilcurve"
    return ret_rate, action
def _curve_pick(lk, old_rate, cur, u, day, ok="ok", rc=None):
    import math as _m
    obs = lk.setdefault("curve", {"obs": [], "lastu": None})
    ob = obs["obs"]
    jump = obs["lastu"] is not None and abs(float(u) - float(obs["lastu"])) > UTIL_PROFIT_LOCK_JUMP
    if UTIL_PROFIT_LOCK_CHG and ok == "ok":
        _chg_check(lk, old_rate, u, day)
    if UTIL_PROFIT_LOCK_HILLFIT:
        _hfres = _hillfit_pick(lk, old_rate, u, day, ok)
        if _hfres is not None:
            return _hfres
    if UTIL_PROFIT_LOCK_ANCHOR:
        return _anchor_pick(lk, old_rate, u, day, ok)
    if UTIL_PROFIT_LOCK_GOLDEN:
        return _golden_pick(lk, old_rate, u, day, ok)
    _stp = lk.get("cstep", UTIL_PROFIT_LOCK_CURVE_MAXJUMP)
    if ok == "drop":
        if lk.get("cprob"):
            return float(old_rate), "lock_curve_hold_after_revert"
        lk["cprob"] = 1
        _fs = abs(rc[-1][1] - rc[-2][1]) if (rc and len(rc) >= 2) else 0.5
        lk["cstep"] = UTIL_PROFIT_LOCK_SIMPLE_STEP if UTIL_PROFIT_LOCK_SIMPLE else max(_fs / 2.0, UTIL_PROFIT_LOCK_REVERT_MIN_STEP)
        ob.append([float(old_rate), float(u), 1.0])   # keep the settled reading at the failed rate
        if UTIL_PROFIT_LOCK_SIMPLE:
            if UTIL_PROFIT_LOCK_SIMPLE_BACK > 0 and not lk.get("sfail"):
                lk["sfail"] = 1
                _d = 1.0 if (rc and len(rc) >= 2 and rc[-1][1] > rc[-2][1]) else -1.0
                lk["sdir"] = -_d
                return min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), float(old_rate) - _d * UTIL_PROFIT_LOCK_SIMPLE_BACK)), "lock_curve_failed_go_other_side"
        if UTIL_PROFIT_LOCK_CLIMB and not lk.get("climb_done"):
            lk["climb_done"] = 1
        _rev_rate = float(lk.get("last_safe_rate") or (rc[-2][1] if (rc and len(rc) >= 2) else old_rate))
        return _rev_rate, "lock_curve_revert_sharp_fall"
    if ok != "ok":
        return float(old_rate), "lock_curve_hold"
    if lk.get("cprob", 0):
        lk["cprob"] = 0
    else:
        if not UTIL_PROFIT_LOCK_SIMPLE:
            lk["cstep"] = min(UTIL_PROFIT_LOCK_CURVE_MAXJUMP, _stp * 2.0)
    for o_ in ob:
        o_[2] *= UTIL_PROFIT_LOCK_CURVE_DECAY * (0.3 if jump else 1.0)
    obs["lastu"] = float(u)
    ob.append([float(old_rate), float(u), 1.0])
    if UTIL_PROFIT_LOCK_CLIMB and not lk.get("climb_done"):
        # CLIMB_V1 (ADDED 2026-11-21): raise the rate by CLIMB_STEP at every decision until utilisation falls (more than CLIMB_FALL below the best utilisation seen in the climb); then the curve (built from the climb readings) takes over
        lk["climb_umax"] = max(lk.get("climb_umax", 0.0), float(u))
        if float(u) < lk["climb_umax"] - UTIL_PROFIT_LOCK_CLIMB_FALL or float(old_rate) + UTIL_PROFIT_LOCK_CLIMB_STEP > UTIL_PROFIT_LOCK_CURVE_MAX:
            lk["climb_done"] = 1
        else:
            return float(old_rate) + UTIL_PROFIT_LOCK_CLIMB_STEP, "lock_curve_climb"
    if UTIL_PROFIT_LOCK_SIMPLE_EXPLORE and not _curve_ready(ob):
        if "sdir" not in lk:
            lk["sdir"] = -1.0 if float(u) < UTIL_PROFIT_LOCK_SIMPLE_LOW_UTIL else 1.0
        _nr = min(float(UTIL_PROFIT_LOCK_CURVE_MAX), max(float(UTIL_PROFIT_LOCK_CURVE_MIN), float(old_rate) + lk["sdir"] * (_stp if UTIL_PROFIT_LOCK_SIMPLE_EXPLORE_CSTEP else UTIL_PROFIT_LOCK_CURVE_MAXJUMP)))
        if abs(_nr - float(old_rate)) > 1e-9:
            return _nr, "lock_curve_explore"
    if UTIL_PROFIT_LOCK_CLIFFMODEL:
        _cmres = _cliff_model_pick(ob, float(old_rate), day, _stp)
        if _cmres is not None:
            return _cmres
    h = UTIL_PROFIT_LOCK_CURVE_BW
    n_g = int(round((UTIL_PROFIT_LOCK_CURVE_MAX - UTIL_PROFIT_LOCK_CURVE_MIN) / UTIL_PROFIT_LOCK_CURVE_GRID)) + 1
    mean_u = sum(o_[1] * o_[2] for o_ in ob) / max(sum(o_[2] for o_ in ob), 1e-9)
    g_list = [round(UTIL_PROFIT_LOCK_CURVE_MIN + UTIL_PROFIT_LOCK_CURVE_GRID * i_, 4) for i_ in range(n_g)]
    raw = []
    for g in g_list:
        sw = 0.0
        su = 0.0
        for r_, u_, w0 in ob:
            w = w0 * _m.exp(-0.5 * ((g - r_) / h) ** 2)
            sw += w
            su += w * u_
        raw.append((sw, (su + 0.02 * mean_u) / (sw + 0.02)))
    sup = [i_ for i_ in range(n_g) if raw[i_][0] >= UTIL_PROFIT_LOCK_CURVE_SUPPORT]
    if sup:
        lo_i = sup[0]
        hi_i = sup[-1]
    else:
        lo_i = hi_i = min(range(n_g), key=lambda i_: abs(g_list[i_] - float(old_rate)))
    um = [0.0] * n_g
    run = raw[lo_i][1]
    for i_ in range(n_g):
        if i_ <= lo_i:
            um[i_] = raw[lo_i][1]
        elif i_ <= hi_i:
            if raw[i_][0] >= UTIL_PROFIT_LOCK_CURVE_SUPPORT:
                run = min(run, raw[i_][1])
            um[i_] = run
        else:
            um[i_] = max(0.0, run - UTIL_PROFIT_LOCK_CURVE_SLOPE * (g_list[i_] - g_list[hi_i]))
    _gsd = None
    if UTIL_PROFIT_LOCK_GPUCB:
        _gpr = _gp_curve(ob, g_list)
        if _gpr is not None:
            um, _gsd, lk["gp"] = _gpr
    cap = None
    if UTIL_PROFIT_LOCK_CLIFF:
        _k = max(1, int(round(0.5 / UTIL_PROFIT_LOCK_CURVE_GRID)))
        for i_ in range(0, n_g - _k):
            if i_ + _k <= hi_i and raw[i_][0] >= UTIL_PROFIT_LOCK_CURVE_SUPPORT and raw[i_ + _k][0] >= UTIL_PROFIT_LOCK_CURVE_SUPPORT and um[i_] - um[i_ + _k] > UTIL_PROFIT_LOCK_CLIFF_DROP:
                cap = g_list[i_]
                break
    if cap is not None and UTIL_PROFIT_LOCK_CLIFF_STEP > 0.0:
        _stp = min(_stp, UTIL_PROFIT_LOCK_CLIFF_STEP)
    rows = []
    best = None
    _rm = UTIL_PROFIT_LOCK_CURVE_RISK
    _be = _breakeven_apr(_CURVE_FIN, day) if _rm in ("1", "2", "3", "4") else None
    lk["be"] = _be
    _on = None
    if _rm in ("3", "4"):
        # mode 4 (ADDED 2026-11-20 RULE_UBE_V1): plain score normally; utilisation x (rate - breakeven) while the average (rate in force - breakeven) of the last decisions is below UTIL_PROFIT_LOCK_CURVE_RISK_BELOW. mode 3 = same switch to score x risk.
        # rule: plain score (rate x utilisation) normally; score x risk only while the average risk (rate in force - breakeven) of the last UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW decisions is below UTIL_PROFIT_LOCK_CURVE_RISK_BELOW
        _h = lk.setdefault("risk_hist", [])
        if _be is not None:
            _h.append(float(old_rate) - _be)
            del _h[:-max(1, UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW)]
        _avg = (sum(_h) / len(_h)) if _h else None
        _on = bool(_be is not None and _avg is not None and _avg < UTIL_PROFIT_LOCK_CURVE_RISK_BELOW)
        lk["risk_on"] = _on
        if UTIL_PROFIT_CURVE_LOG:
            import csv as _csv2
            _rf = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_riskrule.csv"
            _nw = not os.path.exists(_rf)
            with open(_rf, "a", newline="", encoding="utf-8") as _fh2:
                _w2 = _csv2.writer(_fh2)
                if _nw:
                    _w2.writerow(["day", "rate_in_force", "breakeven", "risk_now", "risk_avg", "score_x_risk_on"])
                _w2.writerow([day, old_rate, "" if _be is None else round(_be, 3), "" if _be is None else round(float(old_rate) - _be, 3), "" if _avg is None else round(_avg, 3), 1 if _on else 0])
    _vm = (("1" if _rm == "4" else "2") if _on else ("0" if _rm in ("3", "4") else _rm))
    _bu = _be if _vm in ("1", "2") else None
    def _val(g_, u_):
        if _bu is None:
            return g_ * u_
        m_ = g_ - _bu
        return g_ * m_ * u_ if _vm == "2" else m_ * u_
    opt = max(range(n_g), key=lambda i_: _val(g_list[i_], um[i_]))
    for i_ in range(n_g):
        g = g_list[i_]
        sw = raw[i_][0]
        uh = um[i_]
        bonus = (UTIL_PROFIT_LOCK_CURVE_BETA * _gsd[i_]) if _gsd is not None else UTIL_PROFIT_LOCK_CURVE_BETA * UTIL_PROFIT_LOCK_CURVE_SIGMA / _m.sqrt(sw + 0.05)
        _uo = min(uh + bonus, 1.0)
        if _bu is not None and g - _bu < 0.0:
            _uo = max(uh - bonus, 0.0)   # below breakeven more utilisation means more loss: the optimistic reading is the lower one
        ucb = _val(g, _uo)
        rows.append((g, sw, uh, _val(g, uh), ucb, 1 if i_ == opt else 0))
        if (abs(g - float(old_rate)) <= _stp + 1e-9 or (UTIL_PROFIT_LOCK_CURVE_FREE and sup and g_list[lo_i] - 1e-9 <= g <= g_list[hi_i] + 1e-9)) and (cap is None or g <= cap + 1e-9) and (best is None or ucb > best[4]):
            best = (g, sw, uh, g * uh, ucb)
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _new = not os.path.exists(UTIL_PROFIT_CURVE_LOG)
        os.makedirs(os.path.dirname(UTIL_PROFIT_CURVE_LOG) or ".", exist_ok=True)
        with open(UTIL_PROFIT_CURVE_LOG, "a", newline="", encoding="utf-8") as fh_:
            w_ = _csv.writer(fh_)
            if _new:
                w_.writerow(["day", "rate_in_force", "grid_rate", "readings_weight", "util_curve", "score_curve", "score_ucb", "chosen", "optimum", "cliff_cap"])
            for g, sw, uh, sc, ucb, op in rows:
                w_.writerow([day, round(float(old_rate), 3), g, round(sw, 3), round(uh, 4), round(sc, 4), round(ucb, 4), 1 if (best is not None and abs(g - best[0]) < 1e-9) else 0, op, ("" if cap is None else cap)])
    if best is None and cap is not None:
        new = max(cap, float(old_rate) - UTIL_PROFIT_LOCK_CURVE_MAXJUMP)
        return new, ("lock_curve_hold" if abs(new - float(old_rate)) < 1e-9 else "lock_curve_cliff_step_down")
    if best is None:
        return float(old_rate), "lock_curve_hold"
    new = best[0]
    return new, ("lock_curve_hold" if abs(new - float(old_rate)) < 1e-9 else "lock_curve_go_to_max_score_rate")
UTIL_PROFIT_LOCK_STABLE_REL = float(os.environ.get("UTIL_PROFIT_LOCK_STABLE_REL", "0"))   # >0: utilisation counts as stable when it changed by less than this fraction (0.10 = 10 percent of its value) over STABLE_DAYS days; replaces the STABLE_POINTS test
UTIL_PROFIT_LOCK_SETTLE = os.environ.get("UTIL_PROFIT_LOCK_SETTLE", "0") == "1"   # after a rate change, wait until utilisation has settled before the next decision
UTIL_PROFIT_LOCK_SETTLE_REL = float(os.environ.get("UTIL_PROFIT_LOCK_SETTLE_REL", "0.10"))   # settled = utilisation changed by less than this fraction of its value over STABLE_DAYS days
UTIL_PROFIT_LOCK_SETTLE_MIN_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_SETTLE_MIN_DAYS", "10"))   # utilisation reacts late, so never decide earlier than this after a change
UTIL_PROFIT_LOCK_SETTLE_MAX_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_SETTLE_MAX_DAYS", "30"))   # >0 forces a decision after this many days; 0 waits until utilisation is genuinely settled
def _settle_ok(state, rc, day, u):
    if not UTIL_PROFIT_LOCK_SETTLE:
        return True
    if UTIL_PROFIT_LOCK_READ_SETTLED and _read_ok(state, rc, day, u) == "drop":
        return True   # sharp fall after a raise: undo it now
    if UTIL_PROFIT_LOCK_NEGUTIL > 0.0 and float(u) < UTIL_PROFIT_LOCK_NEGUTIL - UTIL_PROFIT_LOCK_NEGBAND:
        return True   # utilisation far too low: act at once
    waited = day - (rc[-1][0] if rc else 0)
    if UTIL_PROFIT_LOCK_SETTLE_MAX_DAYS > 0 and waited >= UTIL_PROFIT_LOCK_SETTLE_MAX_DAYS:
        return True
    if UTIL_PROFIT_LOCK_FAST_DAYS > 0 and waited >= UTIL_PROFIT_LOCK_FAST_DAYS and rc:
        _chg = rc[-1][0]
        _b = [v_ for d_, v_ in state["daily_utilisation"] if d_ < _chg]
        _r = [v_ for d_, v_ in state["daily_utilisation"] if d_ >= day - 1]
        if _b and _r and _fast_hit(rc, float(_b[-1]), sum(float(x_) for x_ in _r) / len(_r)):
            return True   # large change: act now
    if waited < UTIL_PROFIT_LOCK_SETTLE_MIN_DAYS:
        return False
    old_ = [v_ for d_, v_ in state["daily_utilisation"] if d_ <= day - UTIL_PROFIT_LOCK_STABLE_DAYS]
    if not old_ or float(old_[-1]) < 0.02:
        return True
    if UTIL_PROFIT_LOCK_SLOPE:
        return _slope_stable(state, day)
    if UTIL_PROFIT_LOCK_SETTLE_DAYS > 0:
        return _avg_stable(state, day)
    return abs(float(u) - float(old_[-1])) / max(float(old_[-1]), 1e-9) < UTIL_PROFIT_LOCK_SETTLE_REL
UTIL_PROFIT_LOCK_CLIFF = os.environ.get("UTIL_PROFIT_LOCK_CLIFF", "0") == "1"   # curve bandit: never choose a rate at or above the cliff
UTIL_PROFIT_LOCK_CLIFF_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFF_DROP", "0.06"))   # cliff = first 0.5-point rate step on the fitted curve where utilisation falls by more than this (0.06 = 6 points)
UTIL_PROFIT_LOCK_FAST_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_FAST_DAYS", "0"))   # >0: if utilisation has already moved a lot this many days after a rate change, decide now instead of waiting for it to settle (0 = off)
UTIL_PROFIT_LOCK_FAST_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_FAST_DROP", "0.08"))   # a large change = average utilisation of the last 2 days differs from utilisation just before the rate change by more than this (0.08 = 8 points, up or down)
UTIL_PROFIT_LOCK_READ_SETTLED = os.environ.get("UTIL_PROFIT_LOCK_READ_SETTLED", "0") == "1"   # curve bandit: a (rate, utilisation) reading is stored only when utilisation has settled after the last rate change; after a sharp fall the last raise is undone at once and the reading is thrown away
UTIL_PROFIT_LOCK_REVERT_MIN_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_REVERT_MIN_STEP", "0.25"))   # after an undone raise the next try uses half the failed step, but never less than this
def _read_ok(state, rc, day, u):
    """returns "ok" (settled: store the reading), "drop" (not settled, but utilisation fell sharply: undo the raise now, store nothing) or "no" (not settled: store nothing)"""
    if not UTIL_PROFIT_LOCK_READ_SETTLED:
        return "ok"
    waited = day - (rc[-1][0] if rc else 0)
    if UTIL_PROFIT_LOCK_FAST_DAYS > 0 and rc and waited >= UTIL_PROFIT_LOCK_FAST_DAYS and len(rc) >= 2 and rc[-1][1] > rc[-2][1]:
        _b = [float(v_) for d_, v_ in state["daily_utilisation"] if d_ < rc[-1][0]][-3:]
        _r = [float(v_) for d_, v_ in state["daily_utilisation"] if d_ >= day - 1]
        if _b and _r and _fast_hit(rc, sum(_b) / len(_b), sum(_r) / len(_r)):
            return "drop"
    if waited >= UTIL_PROFIT_LOCK_SETTLE_MIN_DAYS:
        old_ = [v_ for d_, v_ in state["daily_utilisation"] if d_ <= day - UTIL_PROFIT_LOCK_STABLE_DAYS]
        if (UTIL_PROFIT_LOCK_SLOPE and _slope_stable(state, day)) or (not UTIL_PROFIT_LOCK_SLOPE and (not old_ or float(old_[-1]) < 0.02 or abs(float(u) - float(old_[-1])) / max(float(old_[-1]), 1e-9) < UTIL_PROFIT_LOCK_SETTLE_REL)):
            if UTIL_PROFIT_LOCK_SIMPLE and _simple_failed(state, rc, day):
                return "drop"
            return "ok"
    return "no"
UTIL_PROFIT_LOCK_CLIFF_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFF_STEP", "0"))   # >0: once a cliff has been found, the largest rate move per decision becomes this (e.g. 0.25) instead of CURVE_MAXJUMP
UTIL_PROFIT_LOCK_SETTLE_DAYS = int(os.environ.get("UTIL_PROFIT_LOCK_SETTLE_DAYS", "0"))   # >0: after a rate change, utilisation is settled when the average of the last N days differs by less than SETTLE_REL from the average of the N days before (N = this value); 0 = old test (one day against STABLE_DAYS days ago)
def _avg_stable(state, day):
    n_ = UTIL_PROFIT_LOCK_SETTLE_DAYS
    r_ = [float(v_) for d_, v_ in state["daily_utilisation"] if day - n_ < d_ <= day]
    p_ = [float(v_) for d_, v_ in state["daily_utilisation"] if day - 2 * n_ < d_ <= day - n_]
    if not r_ or not p_:
        return True
    a_ = sum(r_) / len(r_)
    b_ = sum(p_) / len(p_)
    if b_ < 0.02:
        return True
    return abs(a_ - b_) / b_ < UTIL_PROFIT_LOCK_SETTLE_REL
UTIL_PROFIT_LOCK_CURVE_FREE = os.environ.get("UTIL_PROFIT_LOCK_CURVE_FREE", "0") == "1"   # curve bandit: inside the range of rates already measured the learner may go straight to the best rate on the curve (no step limit); outside that range the step limit still applies
UTIL_PROFIT_LOCK_CURVE_GRID = float(os.environ.get("UTIL_PROFIT_LOCK_CURVE_GRID", "0.25"))   # curve bandit: spacing of the rate grid (0.1 lets the rate move in steps of 0.1); the cliff test always looks at a 0.5-point rate step
UTIL_PROFIT_LOCK_FAST_FALL_ONLY = os.environ.get("UTIL_PROFIT_LOCK_FAST_FALL_ONLY", "0") == "1"   # fast act only for a FALL in utilisation; a rise (utilisation still increasing after a change) waits for the settle gate
UTIL_PROFIT_LOCK_FAST_SCORE = os.environ.get("UTIL_PROFIT_LOCK_FAST_SCORE", "0") == "1"   # 1: the fast check watches the SCORE (rate x utilisation) instead of utilisation: if the score now is lower than the score just before the rate change by more than FAST_SCORE_DROP, act at once (undo the raise)
UTIL_PROFIT_LOCK_FAST_SCORE_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_FAST_SCORE_DROP", "0.05"))   # 0.05 = score fell more than 5% below its value before the change
def _fast_hit(rc, b_last, r_avg):
    if UTIL_PROFIT_LOCK_FAST_SCORE:
        if not rc or len(rc) < 2:
            return False
        s0_ = float(rc[-2][1]) * float(b_last)
        return s0_ > 0 and (s0_ - float(rc[-1][1]) * float(r_avg)) / s0_ > UTIL_PROFIT_LOCK_FAST_SCORE_DROP
    if UTIL_PROFIT_LOCK_FAST_FALL_ONLY:
        return float(b_last) - float(r_avg) > UTIL_PROFIT_LOCK_FAST_DROP
    return abs(float(r_avg) - float(b_last)) > UTIL_PROFIT_LOCK_FAST_DROP
UTIL_PROFIT_LOCK_SIMPLE = os.environ.get("UTIL_PROFIT_LOCK_SIMPLE", "0") == "1"   # simple rule (needs READ_SETTLED 1): first moves of CURVE_MAXJUMP (2.0); wait until utilisation settles; add the settled reading to the curve; if the settled SCORE is lower than the settled score before the move, store the reading, go back the whole move, let utilisation settle, and from then on move by SIMPLE_STEP (0.5)
UTIL_PROFIT_LOCK_CLIMB = os.environ.get("UTIL_PROFIT_LOCK_CLIMB", "0") == "1"   # CLIMB_V1: start by climbing CLIMB_STEP per decision until utilisation falls, then the curve takes over
UTIL_PROFIT_LOCK_CLIMB_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_CLIMB_STEP", "1.0"))
UTIL_PROFIT_LOCK_CLIMB_FALL = float(os.environ.get("UTIL_PROFIT_LOCK_CLIMB_FALL", "0.05"))   # utilisation fall (fraction points) below the best seen that ends the climb
UTIL_PROFIT_LOCK_SIMPLE_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_STEP", "0.5"))   # step used after a failed move
UTIL_PROFIT_LOCK_SIMPLE_DROP = float(os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_DROP", "0.03"))   # failed = settled score more than 3% below the settled score before the move
def _simple_failed(state, rc, day):
    if len(rc) < 2 or state.get("simple_rev_n") == len(rc):
        return False
    b_ = [float(v_) for d_, v_ in state["daily_utilisation"] if d_ < rc[-1][0]][-3:]
    r_ = [float(v_) for d_, v_ in state["daily_utilisation"] if d_ >= day - 2]
    if not b_ or not r_:
        return False
    s0_ = float(rc[-2][1]) * sum(b_) / len(b_)
    s1_ = float(rc[-1][1]) * sum(r_) / len(r_)
    if s0_ > 0 and (s0_ - s1_) / s0_ > UTIL_PROFIT_LOCK_SIMPLE_DROP:
        state["simple_rev_n"] = len(rc) + 1
        return True
    return False
UTIL_PROFIT_LOCK_SIMPLE_BACK = float(os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_BACK", "0"))   # simple rule: the FIRST failed move up is answered by going this many points DOWN from the failed rate (4.0 = two points below the rate before the move); later failures go back to the rate before the move
UTIL_PROFIT_LOCK_SIMPLE_EXPLORE = os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_EXPLORE", "0") == "1"   # simple rule: until the curve has MIN_READINGS settled readings at rates at least MIN_SPREAD apart, the curve is not used: first move is -2 if the first settled utilisation is below LOW_UTIL, else +2; after each settled reading continue the same direction by 2; a failed move goes 4 points to the other side (first time)
UTIL_PROFIT_LOCK_SIMPLE_LOW_UTIL = float(os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_LOW_UTIL", "0.50"))
UTIL_PROFIT_LOCK_SIMPLE_MIN_READINGS = int(os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_MIN_READINGS", "3"))
UTIL_PROFIT_LOCK_SIMPLE_MIN_SPREAD = float(os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_MIN_SPREAD", "1.0"))
def _curve_ready(ob):
    if len(ob) < UTIL_PROFIT_LOCK_SIMPLE_MIN_READINGS:
        return False
    rs_ = [o_[0] for o_ in ob]
    return max(rs_) - min(rs_) >= UTIL_PROFIT_LOCK_SIMPLE_MIN_SPREAD - 1e-9
UTIL_PROFIT_LOCK_SIMPLE_EXPLORE_CSTEP = os.environ.get("UTIL_PROFIT_LOCK_SIMPLE_EXPLORE_CSTEP", "0") == "1"   # 1: the exploration moves use the current step (2.0 at first, 0.5 after a failed move) instead of always 2.0
UTIL_PROFIT_LOCK_CLIFFMODEL = os.environ.get("UTIL_PROFIT_LOCK_CLIFFMODEL", "0") == "1"   # cliff model: utilisation = top / (1 + exp((rate - c) / w)); fit c, w, top to the settled readings; pick the rate with the best rate x utilisation, a little below the cliff (replaces the kernel curve after the exploration moves)
UTIL_PROFIT_LOCK_CLIFFMODEL_Q = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFFMODEL_Q", "0.4"))   # which cliff rate to trust among the fits that explain the readings equally well: 0 = lowest (safest), 0.5 = middle, 1 = highest
UTIL_PROFIT_LOCK_CLIFFMODEL_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFFMODEL_TOL", "0.01"))   # a fit counts as equally good when its weighted squared error is within this of the best fit
UTIL_PROFIT_LOCK_CLIFFMODEL_CAPW = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFFMODEL_CAPW", "0.5"))   # a reading with at least this weight and utilisation below FAILFRAC of the best reading blocks every rate at or above it
UTIL_PROFIT_LOCK_CLIFFMODEL_FAILFRAC = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFFMODEL_FAILFRAC", "0.5"))
UTIL_PROFIT_LOCK_CLIFFMODEL_TOPMIN = float(os.environ.get("UTIL_PROFIT_LOCK_CLIFFMODEL_TOPMIN", "0.8"))   # lowest plateau utilisation the model may assume (measured plateau is 0.89-0.95 in every market)
def _cliff_model_pick(ob, old_rate, day, stp):
    import math as _m
    pts = [(float(r_), float(u_), float(w_)) for r_, u_, w_ in ob if w_ > 0.05]
    if len(pts) < 2:
        return None
    lo = float(UTIL_PROFIT_LOCK_CURVE_MIN)
    hi = float(UTIL_PROFIT_LOCK_CURVE_MAX)
    cs = [round(lo + 0.05 * i_, 3) for i_ in range(int(round((hi - lo) / 0.05)) + 1)]
    cands = []
    for c_ in cs:
        for wd_ in (0.15, 0.3, 0.5, 0.8):
            sgg = 0.0
            sgu = 0.0
            gs = []
            for r_, u_, w0 in pts:
                z_ = (r_ - c_) / wd_
                g_ = 0.0 if z_ > 40 else (1.0 if z_ < -40 else 1.0 / (1.0 + _m.exp(z_)))
                sgg += w0 * g_ * g_
                sgu += w0 * g_ * u_
                gs.append(g_)
            if sgg <= 1e-9:
                continue
            top = min(1.0, max(UTIL_PROFIT_LOCK_CLIFFMODEL_TOPMIN, sgu / sgg))
            sse = sum(w0 * (u_ - top * g_) ** 2 for (r_, u_, w0), g_ in zip(pts, gs))
            cands.append((sse, c_, wd_, top))
    if not cands:
        return None
    smin = min(x_[0] for x_ in cands)
    near = [x_ for x_ in cands if x_[0] <= smin + UTIL_PROFIT_LOCK_CLIFFMODEL_TOL]
    cv = sorted(x_[1] for x_ in near)
    cq = cv[int(UTIL_PROFIT_LOCK_CLIFFMODEL_Q * (len(cv) - 1))]
    sel = min((x_ for x_ in near if abs(x_[1] - cq) < 1e-9), key=lambda x_: x_[0])
    _, c_, wd_, top = sel
    umax = max(u_ for _, u_, _ in pts)
    failed = [r_ for r_, u_, w_ in pts if w_ >= UTIL_PROFIT_LOCK_CLIFFMODEL_CAPW and u_ < UTIL_PROFIT_LOCK_CLIFFMODEL_FAILFRAC * umax]
    cap = (min(failed) - 0.25) if failed else hi
    best_g = None
    best_s = -1.0
    g_ = lo
    while g_ <= min(hi, cap) + 1e-9:
        s_ = g_ * top / (1.0 + _m.exp(min(40.0, max(-40.0, (g_ - c_) / wd_))))
        if s_ > best_s:
            best_s = s_
            best_g = g_
        g_ = round(g_ + 0.25, 4)
    if best_g is None:
        return None
    new = min(best_g, old_rate + stp)
    new = max(lo, min(hi, round(new * 4.0) / 4.0))
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _pth = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_cliffmodel.csv"
        _nw = not os.path.exists(_pth)
        os.makedirs(os.path.dirname(_pth) or ".", exist_ok=True)
        with open(_pth, "a", newline="", encoding="utf-8") as fh_:
            w2_ = _csv.writer(fh_)
            if _nw:
                w2_.writerow(["day", "rate_in_force", "readings", "cliff_c", "width", "top_util", "best_rate_model", "cap", "new_rate"])
            w2_.writerow([day, round(old_rate, 3), len(pts), c_, wd_, round(top, 3), best_g, round(cap, 3), new])
    if abs(new - old_rate) < 1e-9:
        return old_rate, "lock_curve_hold"
    return new, "lock_cliff_model"
UTIL_PROFIT_LOCK_GOLDEN = os.environ.get("UTIL_PROFIT_LOCK_GOLDEN", "0") == "1"   # golden-section search with a bracketing start: from the start rate test one STEP up and one STEP down (settled score = rate x utilisation); if the score keeps rising on one side keep going that way by STEP; when the best tested rate has a lower score on both sides, search inside that bracket by golden section until the range is TOL wide, then hold the best tested rate
UTIL_PROFIT_LOCK_GOLDEN_BRACKET = float(os.environ.get("UTIL_PROFIT_LOCK_GOLDEN_BRACKET", "2.0"))   # bracketing step in rate points (0 = skip bracketing, golden section over the whole CURVE_MIN..CURVE_MAX range)
GOLDEN_V2 = 1   # directional bracketing: keep going while the score rises; test the other side only after a fall
UTIL_PROFIT_LOCK_GOLDEN_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_GOLDEN_TOL", "0.5"))   # stop searching when the range is this narrow (rate points)
UTIL_PROFIT_LOCK_GOLDEN_GRID = float(os.environ.get("UTIL_PROFIT_LOCK_GOLDEN_GRID", "0.25"))   # tested rates are rounded to this grid
UTIL_PROFIT_LOCK_GOLDEN_CLIFFSKIP = os.environ.get("UTIL_PROFIT_LOCK_GOLDEN_CLIFFSKIP", "1") == "1"   # 1: in the golden phase a rate whose settled utilisation is below 50 percent of the best utilisation seen is above the cliff: the range top is moved down to it at once
def _golden_pick(lk, old_rate, u, day, ok):
    lo0 = float(UTIL_PROFIT_LOCK_CURVE_MIN)
    hi0 = float(UTIL_PROFIT_LOCK_CURVE_MAX)
    gr = UTIL_PROFIT_LOCK_GOLDEN_GRID
    stp = UTIL_PROFIT_LOCK_GOLDEN_BRACKET
    phi = 0.6180339887
    snap = lambda x_: max(lo0, min(hi0, round(x_ / gr) * gr))
    g = lk.get("gs")
    if g is None:
        g = lk["gs"] = {"lo": lo0, "hi": hi0, "f": {}, "u": {}, "done": False, "phase": ("bracket" if stp > 0 else "golden"), "dir": 0.0}
    key = round(snap(float(old_rate)), 4)
    note = ""
    if ok == "no":
        return float(old_rate), "lock_golden_wait"
    if not g["done"]:
        g["f"][key] = float(old_rate) * float(u)
        g["u"][key] = float(u)
        if ok == "drop":
            note = "drop"
        if g["phase"] == "golden" and UTIL_PROFIT_LOCK_GOLDEN_CLIFFSKIP and (ok == "drop" or float(u) < 0.5 * max(g["u"].values())):
            g["hi"] = min(g["hi"], float(key))
            note = note or "cliff"
    target = None
    if g["phase"] == "bracket" and not g["done"]:
        xs = sorted(g["f"])
        if len(xs) == 1:
            g["dir"] = -1.0 if g["u"][xs[0]] < 0.5 else 1.0
            target = round(snap(xs[0] + g["dir"] * stp), 4)
            if target == xs[0]:
                g["dir"] = -g["dir"]
                target = round(snap(xs[0] + g["dir"] * stp), 4)
        if target is None and g["phase"] == "bracket":
            best = max(g["f"], key=lambda k_: g["f"][k_])
            xs = sorted(g["f"])
            ib = xs.index(best)
            if 0 < ib < len(xs) - 1:
                g["lo"], g["hi"], g["phase"] = xs[ib - 1], xs[ib + 1], "golden"
            elif ib == 0:
                if best <= lo0 + 1e-9:
                    g["lo"], g["hi"], g["phase"] = xs[0], xs[1], "golden"
                else:
                    target = round(snap(best - stp), 4)
            else:
                if best >= hi0 - 1e-9:
                    g["lo"], g["hi"], g["phase"] = xs[-2], xs[-1], "golden"
                else:
                    target = round(snap(best + stp), 4)
            if target is not None and target in g["f"]:
                target = None
                g["lo"], g["hi"], g["phase"] = xs[max(0, ib - 1)], xs[min(len(xs) - 1, ib + 1)], "golden"
    while target is None and not g["done"]:
        lo, hi = g["lo"], g["hi"]
        if hi - lo <= UTIL_PROFIT_LOCK_GOLDEN_TOL + 1e-9:
            g["done"] = True
            break
        x1 = round(snap(hi - phi * (hi - lo)), 4)
        x2 = round(snap(lo + phi * (hi - lo)), 4)
        if x2 <= x1:
            x2 = round(min(hi0, x1 + gr), 4)
            if x2 <= x1:
                g["done"] = True
                break
        if x1 not in g["f"]:
            target = x1
        elif x2 not in g["f"]:
            target = x2
        elif g["f"][x1] >= g["f"][x2]:
            g["hi"] = x2
        else:
            g["lo"] = x1
    if g["done"]:
        _um = max(g["u"].values())
        _ok = [k_ for k_ in g["f"] if g["u"][k_] >= 0.5 * _um] or list(g["f"])
        target = float(max(_ok, key=lambda k_: g["f"][k_]))
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _pth = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_golden.csv"
        _nw = not os.path.exists(_pth)
        os.makedirs(os.path.dirname(_pth) or ".", exist_ok=True)
        with open(_pth, "a", newline="", encoding="utf-8") as fh_:
            w2_ = _csv.writer(fh_)
            if _nw:
                w2_.writerow(["day", "phase", "rate_in_force", "util", "score", "lo", "hi", "tested", "done", "new_rate", "note"])
            w2_.writerow([day, g["phase"], round(float(old_rate), 3), round(float(u), 4), round(float(old_rate) * float(u), 4), g["lo"], g["hi"], len(g["f"]), int(g["done"]), target, note])
    target = max(lo0, min(hi0, float(target)))
    if abs(target - float(old_rate)) < 1e-9:
        return float(old_rate), "lock_golden_hold"
    return target, "lock_golden_move"
ANCHOR_V1 = 1   # anchor and halving: the best tested rate is the anchor; test one STEP away; a better score moves the anchor and the same step is tried again; a worse score marks that rate as failed and the next test is the average of the anchor and the failed rate; repeat until the gap to the failed rate is TOL or less on both sides, then hold the anchor
UTIL_PROFIT_LOCK_ANCHOR = os.environ.get("UTIL_PROFIT_LOCK_ANCHOR", "0") == "1"
UTIL_PROFIT_LOCK_ANCHOR_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_STEP", "1.0"))   # distance of each test from the anchor while no failed rate bounds that side (rate points)
UTIL_PROFIT_LOCK_ANCHOR_TOL = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_TOL", "0"))   # optional stopping distance; 0 keeps narrowing until numerical precision is exhausted
UTIL_PROFIT_LOCK_ANCHOR_GRID = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_GRID", "0"))   # optional APR grid; 0 permits unrestricted midpoint refinement
UTIL_PROFIT_LOCK_ANCHOR_REFRESH = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_REFRESH", "0"))   # 0 preserves the best observed anchor score instead of interrupting a probe to remeasure it
UTIL_PROFIT_LOCK_ANCHOR_BETA = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_BETA", "0.5"))
UTIL_PROFIT_LOCK_ANCHOR_SIGMA = float(os.environ.get("UTIL_PROFIT_LOCK_ANCHOR_SIGMA", "0.08"))
def _anchor_pick(lk, old_rate, u, day, ok):
    lo0 = float(UTIL_PROFIT_LOCK_CURVE_MIN)
    hi0 = float(UTIL_PROFIT_LOCK_CURVE_MAX)
    gr = UTIL_PROFIT_LOCK_ANCHOR_GRID
    stp = UTIL_PROFIT_LOCK_ANCHOR_STEP
    tol = UTIL_PROFIT_LOCK_ANCHOR_TOL
    def snap(x_):
        x_ = max(lo0, min(hi0, float(x_)))
        return round(round(x_ / gr) * gr, 8) if gr > 0 else round(x_, 8)
    if ok != "ok":
        return float(old_rate), "lock_anchor_wait"   # not settled (a sharp fall is not acted on): wait for a settled reading
    x = snap(float(old_rate))
    score, _hbe, _hon = _observed_rate_objective(lk, x, u, day, "hf_risk_hist")
    # ADDED 2026-11-20 ANCHOR_RISK_V1: objective of the anchor. 0 = score (rate x utilisation, unchanged). 1 = utilisation x (rate - breakeven). 2 = score x risk. 3 = rule: score, but score x risk while the average risk (rate - breakeven) of the last UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW readings is below UTIL_PROFIT_LOCK_CURVE_RISK_BELOW. Breakeven from the lender's own closed loans (_breakeven_apr); with no estimate the score is used.
    _arm = UTIL_PROFIT_LOCK_CURVE_RISK
    _abe = _breakeven_apr(_CURVE_FIN, day) if _arm in ("1", "2", "3", "4") else None
    _aon = None
    if _abe is not None:
        if _arm in ("3", "4"):
            _hh = lk.setdefault("an_risk_hist", [])
            _hh.append(x - _abe)
            del _hh[:-max(1, UTIL_PROFIT_LOCK_CURVE_RISK_WINDOW)]
            _aon = (sum(_hh) / len(_hh)) < UTIL_PROFIT_LOCK_CURVE_RISK_BELOW
        if _arm == "1":
            score = (x - _abe) * float(u)
        elif _arm == "4" and _aon:
            score = (x - _abe) * float(u)
        elif _arm == "2" or (_aon and _arm == "3"):
            score = x * float(u) * (x - _abe)
    g = lk.get("an")
    if g is not None:
        obs = g.setdefault("obs", {})
        if not obs:
            obs[g["a"]] = [g["fa"]]
        values = obs.setdefault(x, [])
        values.append(score)
        score = sum(values) / len(values)
    note = ""
    if g is None:
        g = lk["an"] = {"a": x, "fa": score, "da": day, "up": None, "dn": None, "dir": (-1.0 if float(u) < 0.5 else 1.0), "done": False, "resume": None, "refreshing": False, "obs": {x: [score]}}
        note = "start"
    elif g["done"]:
        return float(old_rate), "lock_anchor_hold"
    elif g["refreshing"]:
        g["fa"] = score
        g["da"] = day
        g["refreshing"] = False
        note = "refresh"
    elif abs(x - g["a"]) < 1e-9:
        g["fa"] = score
        g["da"] = day
        note = "anchor_again"
    elif score > g["fa"]:
        _old_a = g["a"]
        g["dir"] = 1.0 if x > _old_a else -1.0
        if x > _old_a:
            g["dn"] = _old_a if g["dn"] is None else max(g["dn"], _old_a)
        else:
            g["up"] = _old_a if g["up"] is None else min(g["up"], _old_a)
        g["a"], g["fa"], g["da"] = x, score, day
        note = "better"
    else:
        if x > g["a"]:
            g["up"] = x if g["up"] is None else min(g["up"], x)
        else:
            g["dn"] = x if g["dn"] is None else max(g["dn"], x)
        note = "worse"
    g.setdefault("sc", {})[x] = score
    g.setdefault("su", {})[x] = float(u)
    a = g["a"]
    def side(sd):
        bound = g["up"] if sd > 0 else g["dn"]
        if bound is None:
            t_ = snap(a + sd * stp)
            return None if abs(t_ - a) < 1e-9 else t_
        if tol > 0 and abs(bound - a) <= tol + 1e-9:
            return None
        t_ = snap((a + bound) / 2.0)
        return None if (abs(t_ - a) < 1e-9 or abs(t_ - bound) < 1e-9) else t_
    if note == "refresh" and g["resume"] is not None:
        target = g["resume"]
        g["resume"] = None
    else:
        _d1 = g["dir"]
        if g["up"] is not None and g["dn"] is not None:
            _su = g["sc"].get(g["up"], -1e18)
            _sd = g["sc"].get(g["dn"], -1e18)
            _d1 = 1.0 if _su > _sd else -1.0
            _ua = g.get("su", {}).get(g["a"], g["fa"] / max(g["a"], 1e-9))
            _ul = g.get("su", {}).get(g["dn"], g["sc"].get(g["dn"], 0.0) / max(g["dn"], 1e-9))
            if _ul - _ua < 0.02:
                _d1 = 1.0
        target = side(_d1)
        _plat = g["up"] is not None and g["dn"] is not None and (g.get("su", {}).get(g["dn"], g["sc"].get(g["dn"], 0.0) / max(g["dn"], 1e-9)) - g.get("su", {}).get(g["a"], g["fa"] / max(g["a"], 1e-9)) < 0.02)
        _other = side(-_d1)
        if UTIL_PROFIT_LOCK_ANCHOR_BETA > 0 and target is not None and _other is not None and not _plat:
            def _anchor_probe_value(rate_):
                vals_ = g.get("obs", {}).get(rate_, [])
                mean_ = sum(vals_) / len(vals_) if vals_ else g["fa"]
                bonus_ = float(rate_) * UTIL_PROFIT_LOCK_ANCHOR_BETA * UTIL_PROFIT_LOCK_ANCHOR_SIGMA / math.sqrt(len(vals_) + 0.05)
                return mean_ + bonus_
            target = max((target, _other), key=_anchor_probe_value)
        if target is None and not _plat:
            target = _other
        if target is None:
            g["done"] = True
            target = a
        elif UTIL_PROFIT_LOCK_ANCHOR_REFRESH > 0 and day - g["da"] > UTIL_PROFIT_LOCK_ANCHOR_REFRESH and abs(x - a) > 1e-9:
            g["resume"] = target
            g["refreshing"] = True
            target = a
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _pth = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_anchor.csv"
        _nw = not os.path.exists(_pth)
        os.makedirs(os.path.dirname(_pth) or ".", exist_ok=True)
        with open(_pth, "a", newline="", encoding="utf-8") as fh_:
            w2_ = _csv.writer(fh_)
            if _nw:
                w2_.writerow(["day", "rate_in_force", "util", "score", "anchor", "anchor_score", "failed_above", "failed_below", "done", "new_rate", "note", "breakeven", "risk_on", "anchor_beta"])
            w2_.writerow([day, x, round(float(u), 4), round(score, 4), g["a"], round(g["fa"], 4), g["up"], g["dn"], int(g["done"]), target, note, "" if _abe is None else round(_abe, 3), "" if _aon is None else int(_aon), UTIL_PROFIT_LOCK_ANCHOR_BETA])
    if abs(target - float(old_rate)) < 1e-9:
        return float(old_rate), "lock_anchor_hold"
    return target, "lock_anchor_move"
HILLFIT_V3 = 1   # climb, then the bandit's own curve: from the start rate test rates STEP apart. The curve takes over only when the best-scoring rate (the peak) has at least SIDEN tested rates above it AND at least SIDEN below it, each scoring at least MINDIFF less than the peak; otherwise the lender explores further on the side that is short (above: highest tested rate + STEP, below: lowest tested rate - STEP). A sharp fall is not acted on (wait for a settled reading)
UTIL_PROFIT_LOCK_HILLFIT = os.environ.get("UTIL_PROFIT_LOCK_HILLFIT", "0") == "1"
UTIL_PROFIT_LOCK_HILLFIT_STEP = float(os.environ.get("UTIL_PROFIT_LOCK_HILLFIT_STEP", "0.5"))   # exploration step (rate points)
UTIL_PROFIT_LOCK_HILLFIT_SIDEN = int(os.environ.get("UTIL_PROFIT_LOCK_HILLFIT_SIDEN", "2"))   # tested rates needed on each side of the peak
UTIL_PROFIT_LOCK_HILLFIT_MINDIFF = float(os.environ.get("UTIL_PROFIT_LOCK_HILLFIT_MINDIFF", "0.2"))   # each side rate must score at least this much (score units = rate x utilisation) below the peak
UTIL_PROFIT_LOCK_HILLFIT_MAXREADS = int(os.environ.get("UTIL_PROFIT_LOCK_HILLFIT_MAXREADS", "14"))   # give the curve control after this many exploration readings even if the rule above is not met
def _hillfit_pick(lk, old_rate, u, day, ok):
    """returns (rate, action) while exploring, or None when the bandit's own curve should decide"""
    lo0 = float(UTIL_PROFIT_LOCK_CURVE_MIN)
    hi0 = float(UTIL_PROFIT_LOCK_CURVE_MAX)
    stp = UTIL_PROFIT_LOCK_HILLFIT_STEP
    clamp_ = lambda v_: round(max(lo0, min(hi0, float(v_))), 4)
    h = lk.get("hf")
    if h is not None and h["phase"] == "fit":
        return None if ok == "ok" else (float(old_rate), "lock_hillfit_wait")
    if ok != "ok":
        return float(old_rate), "lock_hillfit_wait"
    x = round(float(old_rate), 4)
    if h is None:
        h = lk["hf"] = {"pts": [], "phase": "climb", "dir": (-1.0 if float(u) < 0.5 else 1.0)}
    score = x * float(u)
    h["pts"].append((x, score))
    pts = h["pts"]
    pk = max(pts, key=lambda p_: p_[1])
    d_ = UTIL_PROFIT_LOCK_HILLFIT_MINDIFF
    qa = sum(1 for r_, s_ in pts if r_ > pk[0] + 1e-9 and s_ <= pk[1] - d_)
    qb = sum(1 for r_, s_ in pts if r_ < pk[0] - 1e-9 and s_ <= pk[1] - d_)
    top_t = max(r_ for r_, _ in pts)
    bot_t = min(r_ for r_, _ in pts)
    can_up = top_t + stp <= hi0 + 1e-9
    can_dn = bot_t - stp >= lo0 - 1e-9
    need_a = qa < UTIL_PROFIT_LOCK_HILLFIT_SIDEN and can_up
    need_b = qb < UTIL_PROFIT_LOCK_HILLFIT_SIDEN and can_dn
    target = x
    note = ""
    if (not need_a and not need_b) or len(pts) >= UTIL_PROFIT_LOCK_HILLFIT_MAXREADS:
        h["phase"] = "fit"
        note = "peak_bracketed" if (not need_a and not need_b) else "max_reads"
    else:
        up_first = h["dir"] > 0
        go_up = (need_a if up_first else not need_b)
        target = clamp_(top_t + stp) if go_up else clamp_(bot_t - stp)
        note = "explore_up_above=%d_below=%d" % (qa, qb) if go_up else "explore_down_above=%d_below=%d" % (qa, qb)
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _pth = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_hillfit.csv"
        _nw = not os.path.exists(_pth)
        os.makedirs(os.path.dirname(_pth) or ".", exist_ok=True)
        with open(_pth, "a", newline="", encoding="utf-8") as fh_:
            w2_ = _csv.writer(fh_)
            if _nw:
                w2_.writerow(["day", "phase_after", "rate_in_force", "util", "score", "peak_rate", "peak_score", "above_ok", "below_ok", "next_rate", "note"])
            w2_.writerow([day, h["phase"], x, round(float(u), 4), round(score, 4), pk[0], round(pk[1], 4), qa, qb, target if h["phase"] == "climb" else "curve", note])
    if h["phase"] == "fit":
        return None   # the bandit's curve takes this reading (and every later one) itself
    cb = lk.setdefault("curve", {"obs": [], "lastu": None})
    for o_ in cb["obs"]:
        o_[2] *= UTIL_PROFIT_LOCK_CURVE_DECAY
    cb["lastu"] = float(u)
    cb["obs"].append([x, float(u), 1.0])
    if abs(target - float(old_rate)) < 1e-9:
        return float(old_rate), "lock_hillfit_hold"
    return target, "lock_hillfit_explore"
CHANGEDET_V1 = 1   # market-change detector by prediction error: each settled reading is compared with what the readings already stored near that rate predict (kernel-weighted average, bandwidth CURVE_BW). If CHG_N readings IN A ROW, all taken at the SAME held rate, miss by more than CHG_THRESH in the SAME direction, the old curve is out of date (capital change, new lender, demand shift): old readings are cut to CHG_RESET of their weight and the climb (hillfit) starts again from this rate
UTIL_PROFIT_LOCK_CHG = os.environ.get("UTIL_PROFIT_LOCK_CHG", "0") == "1"
UTIL_PROFIT_LOCK_CHG_THRESH = float(os.environ.get("UTIL_PROFIT_LOCK_CHG_THRESH", "0.05"))   # utilisation miss (0.05 = 5 points) that counts as an error; normal noise is about 3 points
UTIL_PROFIT_LOCK_CHG_N = int(os.environ.get("UTIL_PROFIT_LOCK_CHG_N", "3"))   # errors in a row (same rate, same direction) that raise the alarm
UTIL_PROFIT_LOCK_CHG_RESET = float(os.environ.get("UTIL_PROFIT_LOCK_CHG_RESET", "0.05"))   # old readings keep this fraction of their weight after an alarm
UTIL_PROFIT_LOCK_CHG_SUPPORT = float(os.environ.get("UTIL_PROFIT_LOCK_CHG_SUPPORT", "0.9"))   # no prediction unless the stored readings near this rate weigh at least this much
def _chg_check(lk, old_rate, u, day):
    import math as _m
    st = lk.setdefault("chg", {"n": 0, "sg": 0, "r": None, "alarms": 0})
    ob = lk.get("curve", {}).get("obs", [])
    x = round(float(old_rate), 4)
    if st["r"] is None or abs(st["r"] - x) > 1e-9:
        st["n"] = 0
        st["sg"] = 0
    st["r"] = x
    sw = 0.0
    su = 0.0
    for r_, u_, w_ in ob:
        w = w_ * _m.exp(-0.5 * ((x - r_) / UTIL_PROFIT_LOCK_CURVE_BW) ** 2)
        sw += w
        su += w * u_
    if sw < UTIL_PROFIT_LOCK_CHG_SUPPORT:
        return
    pred = su / sw
    err = float(u) - pred
    alarm = 0
    if abs(err) > UTIL_PROFIT_LOCK_CHG_THRESH:
        sg = 1 if err > 0 else -1
        st["n"] = (st["n"] + 1) if sg == st["sg"] else 1
        st["sg"] = sg
        if st["n"] >= UTIL_PROFIT_LOCK_CHG_N:
            alarm = 1
    else:
        st["n"] = 0
        st["sg"] = 0
    cnt = st["n"]
    if alarm:
        for o_ in ob:
            o_[2] *= UTIL_PROFIT_LOCK_CHG_RESET
        lk.pop("hf", None)
        st["n"] = 0
        st["sg"] = 0
        st["alarms"] += 1
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _pth = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_change.csv"
        _nw = not os.path.exists(_pth)
        os.makedirs(os.path.dirname(_pth) or ".", exist_ok=True)
        with open(_pth, "a", newline="", encoding="utf-8") as fh_:
            w2_ = _csv.writer(fh_)
            if _nw:
                w2_.writerow(["day", "rate_in_force", "util", "predicted_util", "error", "same_side_count", "alarm", "alarms_so_far"])
            w2_.writerow([day, x, round(float(u), 4), round(pred, 4), round(err, 4), cnt, alarm, st["alarms"]])
SLOPE_V1 = 1   # stability by slope: utilisation is stable when the straight line fitted through the daily utilisation of the last SLOPE_N days has a slope smaller than SLOPE_MAX per day (all N days must exist). Replaces the two-point test (today vs STABLE_DAYS ago) in the start rule, the settle gate and the settled-reading test
UTIL_PROFIT_LOCK_SLOPE = os.environ.get("UTIL_PROFIT_LOCK_SLOPE", "0") == "1"
UTIL_PROFIT_LOCK_SLOPE_N = int(os.environ.get("UTIL_PROFIT_LOCK_SLOPE_N", "5"))   # days in the fit
UTIL_PROFIT_LOCK_SLOPE_MAX = float(os.environ.get("UTIL_PROFIT_LOCK_SLOPE_MAX", "0.01"))   # largest allowed slope in utilisation per day (0.01 = one point per day; the daily noise is about 1.5 points, so the slope of 5 days has noise of about 0.005 per day)
def _util_slope(state, day):
    n_ = UTIL_PROFIT_LOCK_SLOPE_N
    pts_ = [(d_, float(v_)) for d_, v_ in state["daily_utilisation"] if day - n_ < d_ <= day]
    if len(pts_) < n_:
        return None
    mx_ = sum(d_ for d_, _ in pts_) / len(pts_)
    my_ = sum(v_ for _, v_ in pts_) / len(pts_)
    sxx_ = sum((d_ - mx_) ** 2 for d_, _ in pts_)
    if sxx_ <= 0.0:
        return None
    return sum((d_ - mx_) * (v_ - my_) for d_, v_ in pts_) / sxx_, my_
def _slope_stable(state, day):
    r_ = _util_slope(state, day)
    if r_ is None:
        return False
    if r_[1] < 0.02:
        return True
    return abs(r_[0]) <= UTIL_PROFIT_LOCK_SLOPE_MAX
ANCHOR_V2 = 1   # when the anchor moves to a better rate, the old anchor (tested, now known to be worse) becomes the failed bound on the side it left, so it is not tested again and the halving on that side starts between the old anchor and the new one
FULLMEM_HALVE = os.environ.get("UTIL_PROFIT_LOCK_HALVE", "0") == "1"   # long memory bandit: probe step starts at LOCK_STEP, halves each time a probe turns out worse, never below MINSTEP
UTIL_PROFIT_LOCK_MINSTEP = float(os.environ.get("UTIL_PROFIT_LOCK_MINSTEP", "0.1"))
ANCHOR_V3 = 1   # once both sides of the anchor have a tested bound, the next test is the midpoint between the anchor and the better-scoring of the two bounds (best and second best)
ANCHOR_V4 = 1   # best-and-second-best halving only when the lower neighbour has clearly HIGHER utilisation than the anchor (a real hump). If utilisation is the same (plateau, score still rising with rate), the peak sits at the cliff edge, so test between the anchor and the failed upper rate
ANCHOR_V5 = 1   # plateau case: when the upper side is finished (failed rate within one grid step of the anchor) stop, do not test lower rates (their score is lower by construction)
ANCHOR_UCB_V1 = 1   # raw mean selects the anchor; beta bonus is used only to choose the next probe
CUSUM_V1 = 1   # market-change detector by CUSUM on daily utilisation at a held rate: reference = mean utilisation once settled at this rate; two running sums of (gap - K), alarm when either passes H; alarm clears the memory of the method and restarts the search
UTIL_PROFIT_LOCK_CUSUM = os.environ.get("UTIL_PROFIT_LOCK_CUSUM", "0") == "1"
UTIL_PROFIT_LOCK_CUSUM_K = float(os.environ.get("UTIL_PROFIT_LOCK_CUSUM_K", "0.025"))   # allowance per day (0.025 = 2.5 points = half of the 5-point shift we want to detect; smaller shifts are mostly ignored)
UTIL_PROFIT_LOCK_CUSUM_H = float(os.environ.get("UTIL_PROFIT_LOCK_CUSUM_H", "0.07"))   # alarm limit (0.07 = 7 points of accumulated gap)
UTIL_PROFIT_LOCK_CUSUM_REFN = int(os.environ.get("UTIL_PROFIT_LOCK_CUSUM_REFN", "10"))   # days of settled readings that set the reference level
def _cusum_reset(lk):
    lk["b6"] = []
    lk["b6_lastu"] = None
    for k_ in ("pstep", "an", "anc", "hf", "pk", "pk2"):
        lk.pop(k_, None)
    for o_ in lk.get("curve", {}).get("obs", []):
        o_[2] *= UTIL_PROFIT_LOCK_CHG_RESET
def _cusum_update(state, lk, rate, u, day):
    cs = lk.setdefault("cus", {"r": None, "ref": None, "n": 0, "sp": 0.0, "sn": 0.0, "alarms": 0})
    x = round(float(rate), 4)
    if cs["r"] is None or abs(cs["r"] - x) > 1e-9:
        cs.update({"r": x, "ref": None, "n": 0, "sp": 0.0, "sn": 0.0})
        return
    cs["n"] += 1
    if cs["ref"] is None:
        if cs["n"] >= UTIL_PROFIT_LOCK_CUSUM_REFN and _slope_stable(state, day):
            _pts = [float(v_) for d_, v_ in state["daily_utilisation"] if day - UTIL_PROFIT_LOCK_CUSUM_REFN < d_ <= day]
            if len(_pts) >= UTIL_PROFIT_LOCK_CUSUM_REFN:
                cs["ref"] = sum(_pts) / len(_pts)
        return
    if cs["ref"] < 0.02:
        return
    d_ = float(u) - cs["ref"]
    cs["sp"] = max(0.0, cs["sp"] + d_ - UTIL_PROFIT_LOCK_CUSUM_K)
    cs["sn"] = max(0.0, cs["sn"] - d_ - UTIL_PROFIT_LOCK_CUSUM_K)
    alarm = 1 if (cs["sp"] > UTIL_PROFIT_LOCK_CUSUM_H or cs["sn"] > UTIL_PROFIT_LOCK_CUSUM_H) else 0
    if UTIL_PROFIT_CURVE_LOG:
        import csv as _csv
        _pth = UTIL_PROFIT_CURVE_LOG.replace(".csv", "") + "_cusum.csv"
        _nw = not os.path.exists(_pth)
        os.makedirs(os.path.dirname(_pth) or ".", exist_ok=True)
        with open(_pth, "a", newline="", encoding="utf-8") as fh_:
            w2_ = _csv.writer(fh_)
            if _nw:
                w2_.writerow(["day", "rate_in_force", "util", "reference", "gap", "sum_up", "sum_down", "alarm"])
            w2_.writerow([day, x, round(float(u), 4), round(cs["ref"], 4), round(d_, 4), round(cs["sp"], 4), round(cs["sn"], 4), alarm])
    if alarm:
        _cusum_reset(lk)
        cs.update({"ref": None, "n": 0, "sp": 0.0, "sn": 0.0, "alarms": cs["alarms"] + 1})
START_STABLE_V1 = 1   # UTIL_PROFIT_LOCK_START_STABLE_ONLY=1: the start rate is held until utilisation is stable (slope rule) and ONLY then; no closed-loan count and no day limit end the hold
UTIL_PROFIT_LOCK_START_STABLE_ONLY = os.environ.get("UTIL_PROFIT_LOCK_START_STABLE_ONLY", "0") == "1"
UTIL_PROFIT_LOCK_LOG = os.environ.get("UTIL_PROFIT_LOCK_LOG", "")
UTIL_PROFIT_MODEL_MIN_CLOSED = int(os.environ.get("UTIL_PROFIT_MODEL_MIN_CLOSED", "20"))
# ADDED 2026-11-17 per chat ("add this rule ... find the optimum util, how to vary it, by which amount").
# UTIL_PROFIT_SPLIT=1   profitability at a trial APR scales only the INTEREST part with the rate; the default-loss part is
#                       rate-independent (shock x price drop), so rho_hat(a) = Y*a - L, not rho_bar*a/apr_bar. 0 = old rule.
# UTIL_PROFIT_STEP_RULE "model": step toward the APR that maximises util(a)*rho_hat(a), util(a) being a straight line fitted
#                       to this lender's own recent trials; the step is clipped to +/-UTIL_PROFIT_MAX_STEP APR points per
#                       decision and is never smaller than UTIL_PROFIT_FINE_STEP. "fine" = old fixed +/-0.2 pattern search.
UTIL_PROFIT_SPLIT = os.environ.get("UTIL_PROFIT_SPLIT", "1").strip().lower() in ("1", "true", "yes")
UTIL_PROFIT_STEP_RULE = os.environ.get("UTIL_PROFIT_STEP_RULE", "model").strip().lower()
# UTIL_PROFIT_REBASE=1: a trial is compared with the best APR scored on the SAME 50-day window at the trial start (not with a stale
#                      best score from an older window). Without it, once profit turns negative no trial can beat an old positive score and the APR freezes.
UTIL_PROFIT_NEG_STEP = float(os.environ.get("UTIL_PROFIT_NEG_STEP", "0.5"))   # APR points to RAISE per decision while the estimate at the best APR is negative (0 = off)
# UTIL_PROFIT_FIRST_STEP>0: the first APR move is this many points; afterwards the step keeps its size while the score improves and
#   is HALVED (min UTIL_PROFIT_FINE_STEP) each time a trial scores worse than the best, with the direction reversed. 0 = old fixed steps.
UTIL_PROFIT_FIRST_STEP = float(os.environ.get("UTIL_PROFIT_FIRST_STEP", "2.0"))
# UTIL_PROFIT_WARMUP_START>0: replace the SimpleUtil warm-up. Start at this APR; every UTIL_PROFIT_WARMUP_INTERVAL days look at the loans this
#   lender WON in that interval: none -> APR down by UTIL_PROFIT_WARMUP_DOWN, some -> APR up by UTIL_PROFIT_WARMUP_UP. At the end of the warm-up
#   (day UTIL_PROFIT_MODEL_WARMUP_DAYS) the 50-day estimate, avg APR and score are logged; if utilisation is below
#   UTIL_PROFIT_START_TARGET_UTIL the first adjusting move is DOWN, otherwise UP. 0 = old SimpleUtil warm-up.
UTIL_PROFIT_WARMUP_START = float(os.environ.get("UTIL_PROFIT_WARMUP_START", "6.0"))
UTIL_PROFIT_WARMUP_HOLD_DAYS = int(os.environ.get("UTIL_PROFIT_WARMUP_HOLD_DAYS", "5"))
UTIL_PROFIT_WARMUP_CHECK_DAYS = int(os.environ.get("UTIL_PROFIT_WARMUP_CHECK_DAYS", "5"))
UTIL_PROFIT_WARMUP_TARGET_UTIL = float(os.environ.get("UTIL_PROFIT_WARMUP_TARGET_UTIL", "0.50"))
UTIL_PROFIT_WARMUP_TOLERANCE = float(os.environ.get("UTIL_PROFIT_WARMUP_TOLERANCE", "0.10"))   # utilisation within this of the target counts as "at target" (the 50% deployment cap keeps it just below 50%)
UTIL_PROFIT_WARMUP_GAIN = float(os.environ.get("UTIL_PROFIT_WARMUP_GAIN", "0.1"))   # APR points per utilisation percentage-point of shortfall
UTIL_PROFIT_WARMUP_DOWN = float(os.environ.get("UTIL_PROFIT_WARMUP_DOWN", "2.0"))   # max APR drop per check
UTIL_PROFIT_WARMUP_UP = float(os.environ.get("UTIL_PROFIT_WARMUP_UP", "0.5"))   # APR rise per check when utilisation is at the target
UTIL_PROFIT_START_TARGET_UTIL = float(os.environ.get("UTIL_PROFIT_START_TARGET_UTIL", "0.47"))
# UTIL_PROFIT_MOVE_FROM_LAST=1: every move starts from the rate currently applied (the last trial), not from the best rate.
#   improved -> same direction, same step; worse -> reverse direction, step halved (min FINE_STEP). 0 = old best-anchored search.
UTIL_PROFIT_MOVE_FROM_LAST = os.environ.get("UTIL_PROFIT_MOVE_FROM_LAST", "1").strip().lower() in ("1", "true", "yes")
# UTIL_PROFIT_FIT_PAST=1: keep every past trial's (APR, score); once >=UTIL_PROFIT_FIT_MIN_POINTS trials with different APRs exist, fit a weighted
#   quadratic score(APR) over the last UTIL_PROFIT_FIT_LAST trials (recent trials weigh more: UTIL_PROFIT_FIT_DECAY per trial of age) and move toward
#   its peak, but never by more than the current step size. If the fit has no peak the zig-zag step rule is used. 0 = off.
UTIL_PROFIT_WARMUP_UNTIL_LOANS = os.environ.get("UTIL_PROFIT_WARMUP_UNTIL_LOANS", "1").strip().lower() in ("1", "true", "yes")   # 1: no 50-day warm-up; hold WARMUP_START until UTIL_PROFIT_MODEL_MIN_CLOSED loans closed in the last 50 days, then the regular rule
UTIL_PROFIT_REFINE_RULE = os.environ.get("UTIL_PROFIT_REFINE_RULE", "1").strip().lower() in ("1", "true", "yes")   # 1: step 1.0 while improving, 0.5 after a fall; a fall of >= FULL_PCT % goes back to 1.0 (replaces the %-change step)
UTIL_PROFIT_BIG_STEP = float(os.environ.get("UTIL_PROFIT_BIG_STEP", "1.0"))
UTIL_PROFIT_REFINE_STEP = float(os.environ.get("UTIL_PROFIT_REFINE_STEP", "0.5"))
UTIL_PROFIT_LAST_LOANS = int(os.environ.get("UTIL_PROFIT_LAST_LOANS", "0"))   # >0: estimate from the last N closed loans (instead of the last 50 days)
UTIL_PROFIT_HALF_LIFE_DAYS = float(os.environ.get("UTIL_PROFIT_HALF_LIFE_DAYS", "0"))   # >0: each closed loan is weighted 0.5 ** (days since it closed / half-life); 0 = equal weights
UTIL_PROFIT_HALF_LIFE_TENORS = float(os.environ.get("UTIL_PROFIT_HALF_LIFE_TENORS", "0"))   # >0: half-life = this multiple x average tenor of the loans in the window (overrides HALF_LIFE_DAYS)
UTIL_PROFIT_SCORE_RATE_UTIL = os.environ.get("UTIL_PROFIT_SCORE_RATE_UTIL", "1").strip().lower() in ("1", "true", "yes")   # 1: score = APR x utilisation if the estimated profit > 0, else -(APR x utilisation); 0: utilisation x estimated profit
UTIL_PROFIT_VELOCITY_RULE = os.environ.get("UTIL_PROFIT_VELOCITY_RULE", "1").strip().lower() in ("1", "true", "yes")   # step = clamp(S0 x sqrt(|dScore%|/10) x psi(U), SMIN, SMAX)
UTIL_PROFIT_VEL_S0 = float(os.environ.get("UTIL_PROFIT_VEL_S0", "1.0"))
UTIL_PROFIT_VEL_SMIN = float(os.environ.get("UTIL_PROFIT_VEL_SMIN", "0.2"))
UTIL_PROFIT_VEL_SMAX_UP = float(os.environ.get("UTIL_PROFIT_VEL_SMAX_UP", "2.0"))
UTIL_PROFIT_VEL_SMAX_DOWN = float(os.environ.get("UTIL_PROFIT_VEL_SMAX_DOWN", "3.0"))
UTIL_PROFIT_VEL_UREF = float(os.environ.get("UTIL_PROFIT_VEL_UREF", "0.80"))
UTIL_PROFIT_HIST_RULE = os.environ.get("UTIL_PROFIT_HIST_RULE", "0").strip().lower() in ("1", "true", "yes")   # 1: remember the latest score at each (whole-point) rate; if the current score is < HIST_FRAC x the best remembered score (not older than HIST_DAYS days), return to that rate
UTIL_PROFIT_BEST_LOG = os.environ.get("UTIL_PROFIT_BEST_LOG", "")   # csv: every decision, the best remembered (and all-time best) score / rate / util
UTIL_PROFIT_HIST_JUMP = os.environ.get("UTIL_PROFIT_HIST_JUMP", "0").strip().lower() in ("1", "true", "yes")   # 1: jump straight to the best remembered rate; 0: move toward it by the normal step
UTIL_PROFIT_HIST_DAYS = int(os.environ.get("UTIL_PROFIT_HIST_DAYS", "40"))
UTIL_PROFIT_HIST_FRAC = float(os.environ.get("UTIL_PROFIT_HIST_FRAC", "0.85"))
UTIL_PROFIT_UTIL_TARGET_RULE = os.environ.get("UTIL_PROFIT_UTIL_TARGET_RULE", "0").strip().lower() in ("1", "true", "yes")   # 1: ignore the score; raise APR by STEP if utilisation >= TARGET else lower it
UTIL_PROFIT_UTIL_TARGET = float(os.environ.get("UTIL_PROFIT_UTIL_TARGET", "0.50"))
UTIL_PROFIT_UTIL_TARGET_STEP = float(os.environ.get("UTIL_PROFIT_UTIL_TARGET_STEP", "1.0"))
UTIL_PROFIT_FALL_RETURN_PREV = os.environ.get("UTIL_PROFIT_FALL_RETURN_PREV", "0").strip().lower() in ("1", "true", "yes")   # ADDED 2026-11-17: when the score FALLS, go straight back to the rate used before that trial (the better one) instead of stepping from the current rate
UTIL_PROFIT_SCORE_UTIL_DAYS = int(os.environ.get("UTIL_PROFIT_SCORE_UTIL_DAYS", "0"))   # ADDED 2026-11-17: 0 = score uses the average utilisation of the whole trial; N>0 = average of the last N days only (1 = utilisation on the decision day)
UTIL_PROFIT_CURRENT_ONLY = os.environ.get("UTIL_PROFIT_CURRENT_ONLY", "1").strip().lower() in ("1", "true", "yes")   # 1: compare only with the last trial, no old best, no past-score fit
UTIL_PROFIT_FIT_PAST = (os.environ.get("UTIL_PROFIT_FIT_PAST", "1").strip().lower() in ("1", "true", "yes")) and not UTIL_PROFIT_CURRENT_ONLY
UTIL_PROFIT_FIT_MIN_POINTS = int(os.environ.get("UTIL_PROFIT_FIT_MIN_POINTS", "4"))
UTIL_PROFIT_FIT_LAST = int(os.environ.get("UTIL_PROFIT_FIT_LAST", "8"))
UTIL_PROFIT_FIT_DECAY = float(os.environ.get("UTIL_PROFIT_FIT_DECAY", "0.85"))
# UTIL_PROFIT_PCT_STEP=1: after a trial the step depends on the PERCENT change of the score against the reference score (same window):
#   score improved -> keep direction, step = UTIL_PROFIT_IMPROVE_STEP x min(1, |pct|/UTIL_PROFIT_FULL_PCT);
#   score fell     -> reverse direction, step = UTIL_PROFIT_FALL_STEP x min(1, |pct|/UTIL_PROFIT_FULL_PCT);   (minimum step UTIL_PROFIT_FINE_STEP)
UTIL_PROFIT_PCT_STEP = os.environ.get("UTIL_PROFIT_PCT_STEP", "1").strip().lower() in ("1", "true", "yes")
UTIL_PROFIT_IMPROVE_STEP = float(os.environ.get("UTIL_PROFIT_IMPROVE_STEP", "2.0"))
UTIL_PROFIT_FALL_STEP = float(os.environ.get("UTIL_PROFIT_FALL_STEP", "4.0"))
UTIL_PROFIT_FULL_PCT = float(os.environ.get("UTIL_PROFIT_FULL_PCT", "10.0"))
# UTIL_PROFIT_RECOVER_STEP>0: with fewer than UTIL_PROFIT_MODEL_MIN_CLOSED closed loans the APR moves toward the previous best APR by at most this
#   many points per decision (instead of jumping to the SimpleUtil rate). 0 = old behaviour.
UTIL_PROFIT_RECOVER_STEP = float(os.environ.get("UTIL_PROFIT_RECOVER_STEP", "3.0"))
# Trials that win (almost) no loans must never count as an improvement: a zero-utilisation trial has score ~0, which beats any negative score.
UTIL_PROFIT_MIN_UTIL_FOR_BEST = float(os.environ.get("UTIL_PROFIT_MIN_UTIL_FOR_BEST", "0.20"))
# UTIL_PROFIT_UTIL_FLOOR>0: after the warm-up, if utilisation is below this level the APR is LOWERED by UTIL_PROFIT_UTIL_FLOOR_STEP every
#   UTIL_PROFIT_UTIL_FLOOR_DAYS days (even when the profit estimate is negative) until utilisation is back at the floor. 0 = off.
UTIL_PROFIT_UTIL_FLOOR = float(os.environ.get("UTIL_PROFIT_UTIL_FLOOR", "0"))   # daily floor rule: off (replaced by UTIL_PROFIT_NEG_HOLD_UTIL)
UTIL_PROFIT_UTIL_FLOOR_STEP = float(os.environ.get("UTIL_PROFIT_UTIL_FLOOR_STEP", "1.0"))
UTIL_PROFIT_UTIL_FLOOR_DAYS = int(os.environ.get("UTIL_PROFIT_UTIL_FLOOR_DAYS", "1"))
# UTIL_PROFIT_NEG_HOLD_UTIL>0: while the estimated profit/score at the current APR is NEGATIVE, do not search; at each decision move the APR so that
#   the 10-day utilisation is held at this level (default 5%): utilisation above target -> APR up, below -> APR down, by
#   UTIL_PROFIT_NEG_HOLD_GAIN APR points per utilisation percentage-point of error (max UTIL_PROFIT_NEG_HOLD_MAX per decision). Normal search resumes
#   as soon as the estimate is positive. 0 = off.
UTIL_PROFIT_NO_LOANS_LOWER = float(os.environ.get("UTIL_PROFIT_NO_LOANS_LOWER", "1.0"))   # APR points to lower per decision when util < NO_LOANS_UTIL (0 = off)
UTIL_PROFIT_NO_LOANS_UTIL = float(os.environ.get("UTIL_PROFIT_NO_LOANS_UTIL", "0.05"))
UTIL_PROFIT_NEG_HOLD_UTIL = float(os.environ.get("UTIL_PROFIT_NEG_HOLD_UTIL", "0.05"))
UTIL_PROFIT_NEG_HOLD_GAIN = float(os.environ.get("UTIL_PROFIT_NEG_HOLD_GAIN", "0.05"))
UTIL_PROFIT_NEG_HOLD_MAX = float(os.environ.get("UTIL_PROFIT_NEG_HOLD_MAX", "2.0"))
# UTIL_PROFIT_NEG_SEEK_BREAKEVEN=1: when estimated profit is negative the hill-climber does NOT
#   blindly raise the APR; instead it computes the break-even rate a* where interest income equals
#   the mean default loss (rho_hat(a*)=0) and moves toward it at most UTIL_PROFIT_NEG_HOLD_MAX
#   APR points per decision. Once the APR reaches a* the score is ~0 and normal search resumes.
#   Falls back to fixed NEG_STEP raise if mean_interest<=0. 0=old fixed-raise behaviour.
UTIL_PROFIT_NEG_SEEK_BREAKEVEN = os.environ.get("UTIL_PROFIT_NEG_SEEK_BREAKEVEN", "1").strip().lower() in ("1", "true", "yes")
UTIL_PROFIT_REBASE = os.environ.get("UTIL_PROFIT_REBASE", "1").strip().lower() in ("1", "true", "yes")
UTIL_PROFIT_MAX_STEP = float(os.environ.get("UTIL_PROFIT_MAX_STEP", "1.0"))
UTIL_PROFIT_SLOPE_POINTS = int(os.environ.get("UTIL_PROFIT_SLOPE_POINTS", "6"))

SCHEDULE: list[dict] = []
LAST_LOGS: dict = {}   # lender name -> capital_base_log of the most recent run


def exponential_utilisation_rate(utilisation: float, maximum_apr: float) -> float:
    """Moderate rise to 50% utilisation, then a rapid exponential rise."""
    u = sim.clamp(utilisation, 0.0, 1.0)
    if u <= RULE_EXP_THRESHOLD:
        share = u / RULE_EXP_THRESHOLD
        return cfg.APR_MIN + (RULE_EXP_THRESHOLD_APR - cfg.APR_MIN) * share
    share = (u - RULE_EXP_THRESHOLD) / (1.0 - RULE_EXP_THRESHOLD)
    scaled = (1.0 - math.exp(-RULE_EXP_STEEPNESS * share)) / (1.0 - math.exp(-RULE_EXP_STEEPNESS))
    return RULE_EXP_THRESHOLD_APR + (maximum_apr - RULE_EXP_THRESHOLD_APR) * scaled


def trailing_utilisation(financier, current_day: int, window: int = DYNAMIC_SIMPLE_WINDOW) -> float:
    """One utilisation observation per day, averaged over the available trailing window."""
    history = getattr(financier, "_dynamic_util_history", None)
    if history is None:
        history = financier._dynamic_util_history = []
        financier._dynamic_util_last_day = None
    if financier._dynamic_util_last_day != current_day:
        history.append(float(financier.utilization))
        financier._dynamic_util_last_day = current_day
        if len(history) > window:
            del history[:-window]
    return sum(history) / len(history) if history else float(financier.utilization)


def dynamic_simple_curve(average_utilisation: float) -> tuple[float, float]:
    """Select linear-curve endpoints continuously from trailing utilisation."""
    u = sim.clamp(average_utilisation, 0.0, 1.0)
    start = DYNAMIC_SIMPLE_START[0] + (DYNAMIC_SIMPLE_START[1] - DYNAMIC_SIMPLE_START[0]) * u
    end = DYNAMIC_SIMPLE_END[0] + (DYNAMIC_SIMPLE_END[1] - DYNAMIC_SIMPLE_END[0]) * u
    return start, end


def _probe_log(financier, current_day: int, closed: int, profit_pct: float,
               utilisation: float, old_rate: float, new_rate: float, action: str,
               cohort_id=None, cohort_loans=None, cohort_avg_issue_util=None,
               cohort_mean_profitability=None, cohort_util_profit=None) -> None:
    path = os.environ.get("UTIL_PROFIT_PROBE_LOG", "")
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow([
                "day", "financier", "closed_loans", "mean_profitability_30d",
                "utilisation", "util_x_profit", "old_apr", "new_apr", "action",
                "cohort_id", "cohort_loans", "cohort_avg_issue_utilisation",
                "cohort_mean_profitability", "cohort_util_x_profit",
            ])
        writer.writerow([
            int(current_day), financier.name, closed, profit_pct, utilisation,
            utilisation * profit_pct, old_rate, new_rate, action,
            cohort_id, cohort_loans, cohort_avg_issue_util,
            cohort_mean_profitability, cohort_util_profit,
        ])


def trailing_mean_loan_profitability(financier, current_day: int, window: int = 30) -> float:
    """Mean realised profit/principal for loans closed in the trailing day window."""
    start_day = current_day - window
    ratios = []
    for loan in financier.loans:
        if not loan.closed or loan.closed_day is None or loan.closed_day < start_day:
            continue
        if loan.principal <= 0:
            continue
        unrecovered_principal = max(0.0, loan.principal - loan.total_principal_paid)
        realised_profit = loan.total_interest_paid + loan.total_penalty_paid - unrecovered_principal
        ratios.append(realised_profit / loan.principal)
    return sum(ratios) / len(ratios) if ratios else 0.0


def _recent_closed_loans(financier, day):
    """Loans the estimate is based on: the last UTIL_PROFIT_LAST_LOANS closed loans (>0), else those closed in the last 50 days."""
    closed = [l_ for l_ in financier.loans if l_.closed and l_.closed_day is not None and l_.closed_day <= day]
    if UTIL_PROFIT_LAST_LOANS > 0:
        closed.sort(key=lambda l_: l_.closed_day)
        return closed[-UTIL_PROFIT_LAST_LOANS:]
    return [l_ for l_ in closed if day - UTIL_PROFIT_WINDOW_DAYS <= l_.closed_day]


def _loan_weights(loans, day):
    """Weight of each loan in the estimate: 0.5 ** (age in days / UTIL_PROFIT_HALF_LIFE_DAYS), or 1 for all when the half-life is 0."""
    half_life = UTIL_PROFIT_HALF_LIFE_DAYS
    if UTIL_PROFIT_HALF_LIFE_TENORS > 0.0 and loans:
        # ADDED 2026-11-17: half-life anchored to the loan tenor = multiple x the average tenor (days) of the loans in the window
        half_life = UTIL_PROFIT_HALF_LIFE_TENORS * (sum(float(l_.tenor_days) for l_ in loans) / len(loans))
    if half_life <= 0.0:
        return [1.0] * len(loans)
    return [0.5 ** (max(0.0, float(day) - float(l_.closed_day)) / half_life) for l_ in loans]


def _wmean(values, weights):
    tw = sum(weights)
    return sum(v * w for v, w in zip(values, weights)) / tw if tw > 0.0 else 0.0


def _score_of(util, apr, est_profit):
    """Score of a rate. UTIL_PROFIT_SCORE_RATE_UTIL=1 (2026-11-17, user): +APR x utilisation when the estimated profit is positive,
    -(APR x utilisation) when it is not. =0: the old utilisation x estimated profit."""
    if UTIL_PROFIT_SCORE_RATE_UTIL:
        v = float(apr) * float(util)
        return v if float(est_profit) > 0.0 else -v
    return float(util) * float(est_profit)


def _loan_profitability(loan) -> float:
    if loan.principal <= 0:
        return 0.0
    unrecovered_principal = max(0.0, loan.principal - loan.total_principal_paid)
    realised_profit = loan.total_interest_paid + loan.total_penalty_paid - unrecovered_principal
    return realised_profit / loan.principal


def _model_score_log(day, financier, observations, rolling_avg_apr, rolling_avg_profit,
                     rolling_avg_tenor, rolling_avg_issue_utilisation,
                     rows, selected_apr, applied_apr):
    path = os.environ.get("UTIL_PROFIT_MODEL_LOG", "")
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow([
                "day", "financier", "closed_observations", "rolling_50d_average_apr",
                "rolling_50d_average_profitability",
                "rolling_50d_average_tenor",
                "rolling_50d_average_issue_utilisation",
                "candidate_apr", "predicted_utilisation", "predicted_profitability",
                "util_x_profit_score", "selected_target_apr", "applied_apr",
            ])
        for apr, pred_u, pred_profit, score in rows:
            writer.writerow([
                int(day), financier.name, observations, rolling_avg_apr, rolling_avg_profit,
                rolling_avg_tenor, rolling_avg_issue_utilisation, apr,
                pred_u, pred_profit, score, selected_apr, applied_apr,
            ])


def _model_trial_log(financier, trial, end_day, end_util, avg_util, actual_profit):
    path = os.environ.get("UTIL_PROFIT_TRIAL_LOG", "")
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow([
                "financier", "phase", "target_utilisation", "start_day", "end_day",
                "old_apr", "target_apr",
                "applied_apr", "predicted_utilisation", "predicted_profitability",
                "predicted_score", "utilisation_before", "average_utilisation_10d",
                "utilisation_after", "utilisation_change", "actual_profitability_30d",
                "observed_util_x_predicted_profit_score", "observed_util_x_actual_profit_score",
            ])
        writer.writerow([
            financier.name, trial.get("phase"), trial.get("target_utilisation"),
            trial["start_day"], end_day, trial["old_apr"],
            trial["target_apr"], trial["applied_apr"], trial["predicted_utilisation"],
            trial["predicted_profitability"], trial["predicted_score"],
            trial["utilisation_before"], avg_util, end_util,
            end_util - trial["utilisation_before"], actual_profit,
            avg_util * trial["predicted_profitability"],
            avg_util * actual_profit,
        ])


def _regime_process(env, financiers, borrowers_getter, events):
    for event in sorted(events, key=lambda e: e["day"]):
        wait = event["day"] - env.now
        if wait > 0:
            yield env.timeout(wait)
        shock = event.get("shock")
        if shock:
            profiles = sim.expand_shock_profiles(shock["counts"])
            borrowers = borrowers_getter()
            for i, borrower in enumerate(borrowers):
                borrower.shock_profile = profiles[i] if i < len(profiles) else "none"
                borrower.medium_shock_range = tuple(shock["medium_range"])
                borrower.high_shock_range = tuple(shock["high_range"])
        if "capital" in event:
            for f in financiers:
                f._target_capital = float(event["capital"])


def _capital_sweeper(env, financiers):
    """Move each lender's capital toward its target, once a day."""
    while True:
        yield env.timeout(1)
        for f in financiers:
            target = getattr(f, "_target_capital", None)
            if target is None:
                continue
            diff = target - f.initial_capital
            if diff > 1e-9:
                f.initial_capital += diff
                f.wallet += diff
            elif diff < -1e-9:
                take = min(f.wallet, -diff)
                if take > 0:
                    f.wallet -= take
                    f.initial_capital -= take
            else:
                continue
            f.capital_base_log.append((env.now, f.initial_capital))


def install() -> None:
    """Register the rule strategy and the schedule hook. Safe to call more than once."""
    if getattr(sim, "_adaptive_extras_installed", False):
        return
    sim._adaptive_extras_installed = True
    sim.VALID_APR_STRATEGIES.add("rule_util")
    sim.VALID_APR_STRATEGIES.add("rule_util_tuned")
    sim.VALID_APR_STRATEGIES.add("rule_linear_tuned")
    sim.VALID_APR_STRATEGIES.add(UTIL_PROFIT_PROBE_STRATEGY)
    sim.VALID_APR_STRATEGIES.add(UTIL_PROFIT_ESTIMATOR_STRATEGY)
    sim.VALID_APR_STRATEGIES.update(ADAPTIVE_RULE_STRATEGIES)
    sim.VALID_APR_STRATEGIES.add("fixed_12")
    sim.VALID_APR_STRATEGIES.add("fixed_24")

    original_update_apr = sim.Financier.update_apr
    original_issue_loan = sim.Financier.issue_loan

    def issue_loan(self, borrower, request, start_day):
        loan = original_issue_loan(self, borrower, request, start_day)
        if self.apr_strategy in (UTIL_PROFIT_PROBE_STRATEGY, UTIL_PROFIT_ESTIMATOR_STRATEGY):
            loan.util_profit_issue_utilisation = sim.clamp(
                1.0 - self.wallet / max(1.0, self.capital), 0.0, 1.0
            )
            loan.util_profit_issue_apr = float(loan.apr)
        return loan

    sim.Financier.issue_loan = issue_loan

    def update_apr(self, current_day):
        perf = original_update_apr(self, current_day)
        if self.apr_strategy in ("rule_util", "rule_util_tuned"):
            rates = RULE_RATES if self.apr_strategy == "rule_util" else RULE_RATES_TUNED
            u = perf["utilization"]
            if u < RULE_THRESHOLDS[0]:
                rate = rates[0]
            elif u < RULE_THRESHOLDS[1]:
                rate = rates[1]
            else:
                rate = rates[2]
            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
        elif self.apr_strategy == "rule_linear_tuned":
            low, high = RULE_LINEAR_TUNED
            u = perf["utilization"]
            rate = low + (high - low) * u
            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
        elif self.apr_strategy == UTIL_PROFIT_ESTIMATOR_STRATEGY:
            u = sim.clamp(perf["utilization"], 0.0, 1.0)
            low, high = RULE_LINEAR_TUNED
            simple_rate = low + (high - low) * u
            state = self.__dict__.setdefault("_util_profit_estimator", {
                "next_day": UTIL_PROFIT_MODEL_WARMUP_DAYS,
                "last_warmup_log_day": None,
                "trial": None,
                "last_trial_sample_day": None,
                "daily_utilisation": [],
                "last_utilisation_day": None,
                "previous_score": None,
                "best_score": None,
                "best_apr": None,
                "tested_around_best": set(),
                "trial_points": [],
                "direction": 1,
                "phase": "restore_utilisation",
                "horizon_finalised": False,
            })
            old_rate = float(self.base_apr)
            current_day_int = int(current_day)
            action = "hold"

            if state["last_utilisation_day"] != current_day_int:
                state["daily_utilisation"].append((current_day_int, u))
                state["daily_utilisation"] = state["daily_utilisation"][-60:]
                state["last_utilisation_day"] = current_day_int
                if UTIL_PROFIT_LOCK_CUSUM and "lock" in state:
                    _cusum_update(state, state["lock"], old_rate, u, current_day_int)
            _rec_path = os.environ.get("UTIL_PROFIT_RECORD_LOG", "")
            if _rec_path and state.get("last_record_day") != current_day_int:
                # one row per day: the rate in force, utilisation, and the 50-day estimate / score at that rate
                state["last_record_day"] = current_day_int
                _rc = _recent_closed_loans(self, current_day_int)
                _avg_apr = _avg_pf = _est = _score = _avg_tenor = _half_life = ""
                if len(_rc) >= 1:
                    _ww = _loan_weights(_rc, current_day_int)
                    _avg_tenor = round(sum(float(l_.tenor_days) for l_ in _rc) / len(_rc), 3)
                    _half_life = round(UTIL_PROFIT_HALF_LIFE_TENORS * _avg_tenor, 3) if UTIL_PROFIT_HALF_LIFE_TENORS > 0.0 else UTIL_PROFIT_HALF_LIFE_DAYS
                    _a = _wmean([float(l_.apr) for l_ in _rc], _ww)
                    _pf = _wmean([_loan_profitability(l_) for l_ in _rc], _ww)
                    _avg_apr, _avg_pf = round(_a, 4), round(_pf, 6)
                    if _a > 0.0:
                        _est = round(_pf * (old_rate / _a), 6)
                        _score = round(_score_of(u, old_rate, _pf * (old_rate / _a)), 6)
                os.makedirs(os.path.dirname(_rec_path) or ".", exist_ok=True)
                _new = not os.path.exists(_rec_path)
                with open(_rec_path, "a", newline="", encoding="utf-8") as _fh:
                    _w = csv.writer(_fh)
                    if _new:
                        _w.writerow(["day", "rate_in_force", "utilisation", "closed_loans_50d", "avg_apr_50d",
                                     "avg_profitability_50d", "estimated_profitability_at_rate", "score_util_x_estimate",
                                     "avg_tenor_days", "half_life_days"])
                    _w.writerow([current_day_int, round(old_rate, 4), round(u, 4), len(_rc), _avg_apr, _avg_pf, _est, _score,
                                 _avg_tenor, _half_life])
            if state["trial"] is not None and state["last_trial_sample_day"] != current_day_int:
                state["trial"]["utilisation_samples"].append(u)
                state["last_trial_sample_day"] = current_day_int
            model_end_day = int(os.environ.get("UTIL_PROFIT_MODEL_END_DAY", "1000000000"))
            if UTIL_PROFIT_WARMUP_UNTIL_LOANS and UTIL_PROFIT_WARMUP_START > 0.0:
                if not state.get("wu_done"):
                    _nrc = len(_recent_closed_loans(self, current_day_int))
                    _start_now = (_nrc >= UTIL_PROFIT_MODEL_MIN_CLOSED) and not UTIL_PROFIT_LOCK_START_STABLE_ONLY
                    if UTIL_PROFIT_LOCK_FROM_START:
                        if float(u) > 0.0 and "first_loan_day" not in state:
                            state["first_loan_day"] = current_day_int
                        _stable = False
                        if "first_loan_day" in state and current_day_int - state["first_loan_day"] >= UTIL_PROFIT_LOCK_RAMP_DAYS and float(u) > 0.02:
                            _old_u = [v_ for d_, v_ in state["daily_utilisation"] if d_ <= current_day_int - UTIL_PROFIT_LOCK_STABLE_DAYS]
                            if UTIL_PROFIT_LOCK_SLOPE:
                                _stable = _slope_stable(state, current_day_int)
                            elif _old_u:
                                if UTIL_PROFIT_LOCK_STABLE_REL > 0.0:
                                    _stable = abs(float(u) - float(_old_u[-1])) / max(float(_old_u[-1]), 1e-9) < UTIL_PROFIT_LOCK_STABLE_REL
                                else:
                                    _stable = abs(float(u) - float(_old_u[-1])) < UTIL_PROFIT_LOCK_STABLE_POINTS
                        _start_now = _start_now or float(u) >= UTIL_PROFIT_LOCK_START_UTIL or _stable or (current_day_int >= UTIL_PROFIT_LOCK_START_DAY and not UTIL_PROFIT_LOCK_START_STABLE_ONLY) or (UTIL_PROFIT_LOCK_JS and current_day_int >= UTIL_PROFIT_LOCK_JS_START_DAY)
                    if _start_now:
                        state["wu_done"] = True
                        state["next_day"] = current_day_int          # regular rule starts now
                        print(f"UTILPROFIT day {current_day_int}: {_nrc} closed loans in 50 days -> warm-up over, regular rule starts", flush=True)
                _wu_active = not state.get("wu_done")
                _wu_end = current_day_int
            else:
                _wu_active = current_day_int < UTIL_PROFIT_MODEL_WARMUP_DAYS
                _wu_end = UTIL_PROFIT_MODEL_WARMUP_DAYS
            if current_day_int >= model_end_day:
                if state["trial"] is not None and not state["horizon_finalised"]:
                    samples = state["trial"]["utilisation_samples"]
                    avg_trial_util = sum(samples) / len(samples) if samples else u
                    _model_trial_log(
                        self, state["trial"], model_end_day, u, avg_trial_util,
                        trailing_mean_loan_profitability(self, model_end_day, window=30),
                    )
                    state["trial"] = None
                    state["horizon_finalised"] = True
                _dump = os.environ.get("UTIL_PROFIT_LOAN_DUMP", "")
                if _dump and not state.get("loans_dumped"):
                    # ADDED 2026-11-17: write every closed loan of this lender (for the minimum-loan-count accuracy study)
                    state["loans_dumped"] = True
                    os.makedirs(os.path.dirname(_dump) or ".", exist_ok=True)
                    with open(_dump, "w", newline="", encoding="utf-8") as _fh:
                        _w = csv.writer(_fh)
                        _w.writerow(["closed_day", "apr", "principal", "tenor_days", "interest_paid", "penalty_paid",
                                     "principal_paid", "is_default", "profitability"])
                        for _l in self.loans:
                            if _l.closed and _l.closed_day is not None:
                                _w.writerow([_l.closed_day, _l.apr, _l.principal, _l.tenor_days, _l.total_interest_paid,
                                             _l.total_penalty_paid, _l.total_principal_paid, int(bool(_l.is_default)),
                                             _loan_profitability(_l)])
                rate = old_rate
                action = "hold_after_experiment_horizon"
            elif _wu_active and UTIL_PROFIT_WARMUP_START > 0.0:
                # Warm-up: hold the start APR for UTIL_PROFIT_WARMUP_HOLD_DAYS, then every UTIL_PROFIT_WARMUP_CHECK_DAYS compare the average
                # utilisation of that interval with the target: at/above target -> APR UP (keep utilisation at the target, earn more per loan);
                # below target -> APR DOWN in proportion to the shortfall.
                if UTIL_PROFIT_WARMUP_UNTIL_LOANS:
                    state["wu_rate"] = UTIL_PROFIT_WARMUP_START          # stay at the start rate until enough loans have closed
                    action = "warmup_hold_until_loans"
                elif "wu_rate" not in state:
                    state["wu_rate"] = UTIL_PROFIT_WARMUP_START
                    state["wu_last_day"] = current_day_int
                    state["wu_first"] = True
                    action = "warmup_start_rate"
                else:
                    _wait = UTIL_PROFIT_WARMUP_HOLD_DAYS if state["wu_first"] else UTIL_PROFIT_WARMUP_CHECK_DAYS
                    if current_day_int - state["wu_last_day"] >= _wait:
                        _us = [v for d_, v in state["daily_utilisation"] if state["wu_last_day"] < d_ <= current_day_int]
                        _avg = sum(_us) / len(_us) if _us else u
                        _short = UTIL_PROFIT_WARMUP_TARGET_UTIL - _avg
                        if _short <= UTIL_PROFIT_WARMUP_TOLERANCE:
                            state["wu_rate"] += UTIL_PROFIT_WARMUP_UP
                            action = "warmup_util_at_target_move_up"
                        else:
                            state["wu_rate"] -= min(UTIL_PROFIT_WARMUP_DOWN, UTIL_PROFIT_WARMUP_GAIN * _short * 100.0)
                            action = "warmup_util_below_target_move_down"
                        state["wu_last_day"] = current_day_int
                        state["wu_first"] = False
                    else:
                        action = "warmup_hold"
                rate = state["wu_rate"]
            elif _wu_active:
                rate = simple_rate
                action = "model_warmup_simpleutil"
            elif current_day_int >= int(state["next_day"]):
                recent_closed = _recent_closed_loans(self, current_day_int)
                if len(recent_closed) >= UTIL_PROFIT_MODEL_MIN_CLOSED:
                    state["lock_live"] = True
                    candidates = [
                        float(apr) for apr in range(
                            int(math.ceil(cfg.APR_MIN)), int(math.floor(cfg.APR_MAX)) + 1
                        )
                    ]
                    profit_aprs = [float(loan.apr) for loan in recent_closed]
                    profits = [_loan_profitability(loan) for loan in recent_closed]
                    _lw = _loan_weights(recent_closed, current_day_int)
                    rolling_avg_apr = _wmean(profit_aprs, _lw)
                    rolling_avg_profit = _wmean(profits, _lw)
                    rolling_avg_tenor = _wmean([float(loan.tenor_days) for loan in recent_closed], _lw)
                    rolling_avg_issue_utilisation = _wmean(
                        [float(getattr(loan, "util_profit_issue_utilisation", 0.0)) for loan in recent_closed], _lw)

                    interest_part = []
                    loss_part = []
                    for _loan in recent_closed:
                        _p = float(_loan.principal)
                        if _p <= 0:
                            continue
                        interest_part.append((_loan.total_interest_paid + _loan.total_penalty_paid) / _p)
                        loss_part.append(max(0.0, _p - _loan.total_principal_paid) / _p)
                    mean_interest = sum(interest_part) / len(interest_part) if interest_part else 0.0
                    mean_loss = sum(loss_part) / len(loss_part) if loss_part else 0.0

                    def expected_profitability(apr):
                        if rolling_avg_apr <= 0.0:
                            return rolling_avg_profit
                        if UTIL_PROFIT_SPLIT:
                            # interest earned scales with the APR; unrecovered principal does not
                            return mean_interest * (float(apr) / rolling_avg_apr) - mean_loss
                        return rolling_avg_profit * (float(apr) / rolling_avg_apr)

                    predicted_profit = [expected_profitability(apr) for apr in candidates]
                    baseline_util = rolling_avg_issue_utilisation
                    current_expected_profit = expected_profitability(old_rate)

                    avg_trial_util = None
                    trial_score = None
                    if state["trial"] is not None:
                        samples = state["trial"]["utilisation_samples"]
                        avg_trial_util = sum(samples) / len(samples) if samples else u
                        if UTIL_PROFIT_SCORE_UTIL_DAYS > 0:
                            _last_u = [v for d_, v in state["daily_utilisation"][-UTIL_PROFIT_SCORE_UTIL_DAYS:]]
                            if _last_u:
                                avg_trial_util = sum(_last_u) / len(_last_u)
                        # Compare trials using the profitability estimate frozen
                        # when each APR trial began. Re-estimating an old trial
                        # with today's rolling window would make consecutive
                        # scores incomparable and could reverse the APR for the
                        # wrong reason.
                        trial_expected_profit = float(
                            state["trial"]["predicted_profitability"]
                        )
                        trial_score = _score_of(avg_trial_util, float(state["trial"]["applied_apr"]), trial_expected_profit)
                        state["trial_points"].append((float(state["trial"]["applied_apr"]), float(avg_trial_util)))
                        state.setdefault("score_hist", []).append((float(state["trial"]["applied_apr"]), float(trial_score)))
                        state["trial_points"] = state["trial_points"][-UTIL_PROFIT_SLOPE_POINTS:]
                        _model_trial_log(
                            self, state["trial"], current_day_int, u,
                            avg_trial_util,
                            trailing_mean_loan_profitability(self, current_day_int, window=30),
                        )

                    _fall_prev = None
                    if state["phase"] == "restore_utilisation":
                        # Day 50: make one initial downward trial intended to
                        # restore utilisation toward the matched 50-day level.
                        # Later trials are compared with the best score seen;
                        # each new fine search is anchored on that best APR.
                        baseline_score = _score_of(baseline_util, old_rate, current_expected_profit)
                        state["previous_score"] = baseline_score
                        state["best_score"] = baseline_score
                        state["best_apr"] = old_rate
                        _bu = [v for d_, v in state["daily_utilisation"] if d_ < _wu_end]
                        state["best_util"] = (sum(_bu) / len(_bu)) if _bu else u
                        state["tested_around_best"] = set()
                        state["direction"] = -1
                        if UTIL_PROFIT_WARMUP_START > 0.0:
                            # The first direction is unknown. Try UTIL_PROFIT_FIRST_DIRECTION first ("up" default); if the score falls the
                            # percent-change rule reverses it (and goes back by the larger fall step).
                            state["direction"] = -1 if os.environ.get("UTIL_PROFIT_FIRST_DIRECTION", "up").strip().lower() == "down" else 1
                        # the warm-up itself is a data point for the past-score fit: its average APR and average utilisation
                        # over the first 50 days, scored with the 50-day average profitability.
                        _du = [v for d_, v in state["daily_utilisation"] if d_ < _wu_end]
                        if _du and rolling_avg_apr > 0.0:
                            state.setdefault("score_hist", []).append(
                                (float(rolling_avg_apr), float(sum(_du) / len(_du)) * float(rolling_avg_profit)))
                        print(f"UTILPROFIT day {current_day_int}: end of warm-up | avg APR {rolling_avg_apr:.2f} | "
                              f"avg profit {rolling_avg_profit*100:+.3f}% | est. profit at {old_rate:.2f}% {current_expected_profit*100:+.3f}% | "
                              f"warm-up avg util {(sum(_du)/len(_du)*100 if _du else 0):.1f}% | util now {u*100:.1f}% | score {baseline_score*100:+.4f} | first move "
                              f"{'UP' if state['direction'] > 0 else 'DOWN'}", flush=True)
                        step = state["direction"] * (UTIL_PROFIT_FIRST_STEP if UTIL_PROFIT_FIRST_STEP > 0.0 else UTIL_PROFIT_FALLBACK_STEP)
                        state["cur_step"] = UTIL_PROFIT_FIRST_STEP if UTIL_PROFIT_FIRST_STEP > 0.0 else UTIL_PROFIT_FINE_STEP
                        action = "initial_restore_trial_down_half"
                        trial_phase = "restore_utilisation"
                        state["phase"] = "score_search"
                    else:
                        if state["trial"] is not None:
                            trial_apr = float(state["trial"]["applied_apr"])
                            best_score = state["best_score"]
                            if UTIL_PROFIT_REBASE and state["trial"].get("best_score_same_window") is not None:
                                best_score = float(state["trial"]["best_score_same_window"])
                            _pct = ((trial_score - best_score) / max(abs(best_score), 1e-6) * 100.0) if best_score is not None else 100.0
                            _scale = min(1.0, abs(_pct) / max(UTIL_PROFIT_FULL_PCT, 1e-9))
                            if (best_score is None or trial_score > best_score) and float(avg_trial_util) >= UTIL_PROFIT_MIN_UTIL_FOR_BEST:
                                state["best_score"] = trial_score
                                state["best_apr"] = trial_apr
                                state["best_util"] = float(avg_trial_util)
                                state["tested_around_best"] = set()
                                action = "score_improved_update_best"
                                if UTIL_PROFIT_VELOCITY_RULE:
                                    # score improved: keep direction; phi = sqrt(|dScore%|/10), psi_up = max(0.2, U/U_ref)
                                    _phi = math.sqrt(max(0.01, abs(_pct)) / 10.0)
                                    _psi = max(0.2, float(avg_trial_util) / UTIL_PROFIT_VEL_UREF)
                                    state["cur_step"] = max(UTIL_PROFIT_VEL_SMIN, min(UTIL_PROFIT_VEL_SMAX_UP, UTIL_PROFIT_VEL_S0 * _phi * _psi))
                                elif UTIL_PROFIT_REFINE_RULE:
                                    state["cur_step"] = UTIL_PROFIT_REFINE_STEP if state.get("refine") else UTIL_PROFIT_BIG_STEP
                                elif UTIL_PROFIT_PCT_STEP and UTIL_PROFIT_FIRST_STEP > 0.0:
                                    state["cur_step"] = max(UTIL_PROFIT_FINE_STEP, UTIL_PROFIT_IMPROVE_STEP * _scale)
                            else:
                                state["tested_around_best"].add(round(trial_apr, 8))
                                state["direction"] *= -1
                                if UTIL_PROFIT_VELOCITY_RULE:
                                    # score fell: direction already reversed; psi_down = 1 + max(0, (U_ref - U)/U_ref) (cut faster when utilisation is low)
                                    _phi = math.sqrt(max(0.01, abs(_pct)) / 10.0)
                                    _psi = 1.0 + max(0.0, (UTIL_PROFIT_VEL_UREF - float(avg_trial_util)) / UTIL_PROFIT_VEL_UREF)
                                    _cap = UTIL_PROFIT_VEL_SMAX_DOWN if state["direction"] < 0 else UTIL_PROFIT_VEL_SMAX_UP
                                    state["cur_step"] = max(UTIL_PROFIT_VEL_SMIN, min(_cap, UTIL_PROFIT_VEL_S0 * _phi * _psi))
                                elif UTIL_PROFIT_REFINE_RULE:
                                    # ADDED 2026-11-17: after a fall use the refine step (0.5) because the peak is near; a clear drift
                                    # (score fell by >= UTIL_PROFIT_FULL_PCT %) goes back to the big step (1.0)
                                    if _pct <= -UTIL_PROFIT_FULL_PCT:
                                        state["cur_step"] = UTIL_PROFIT_BIG_STEP
                                        state["refine"] = False
                                    else:
                                        state["cur_step"] = UTIL_PROFIT_REFINE_STEP
                                        state["refine"] = True
                                elif UTIL_PROFIT_PCT_STEP and UTIL_PROFIT_FIRST_STEP > 0.0:
                                    state["cur_step"] = max(UTIL_PROFIT_FINE_STEP, UTIL_PROFIT_FALL_STEP * _scale)
                                elif UTIL_PROFIT_FIRST_STEP > 0.0:
                                    state["cur_step"] = max(UTIL_PROFIT_FINE_STEP, float(state.get("cur_step", UTIL_PROFIT_FIRST_STEP)) / 2.0)
                                action = "score_not_better_return_best_reverse"
                                if UTIL_PROFIT_FALL_RETURN_PREV and state["trial"].get("old_apr") is not None:
                                    _fall_prev = float(state["trial"]["old_apr"])
                            if UTIL_PROFIT_CURRENT_ONLY:
                                # ADDED 2026-11-17: no memory of old best scores - the reference is always the LAST trial (its rate, util, score)
                                state["best_score"] = trial_score
                                state["best_apr"] = trial_apr
                                state["best_util"] = float(avg_trial_util)
                                state["tested_around_best"] = set()
                            state["previous_score"] = trial_score
                            if UTIL_PROFIT_HIST_RULE and trial_score is not None:
                                _tbl = state.setdefault("score_table", {})
                                _tbl[int(round(float(trial_apr)))] = (float(trial_score), current_day_int, float(avg_trial_util))
                                _ab = state.get("all_time_best")
                                if _ab is None or float(trial_score) > _ab[0]:
                                    state["all_time_best"] = (float(trial_score), float(trial_apr), float(avg_trial_util), current_day_int)
                                _fresh = {k_: v_ for k_, v_ in _tbl.items() if current_day_int - v_[1] <= UTIL_PROFIT_HIST_DAYS}
                                _kb = _sb = _tb = _ub = None
                                _went_back = 0
                                if _fresh:
                                    _kb, (_sb, _tb, _ub) = max(_fresh.items(), key=lambda kv_: kv_[1][0])
                                    if _kb != int(round(float(trial_apr))) and _sb > 0.0 and float(trial_score) < UTIL_PROFIT_HIST_FRAC * _sb:
                                        _went_back = 1
                                        if UTIL_PROFIT_HIST_JUMP:
                                            _fall_prev = float(_kb)
                                            action = "score_far_below_history_return_to_best_rate"
                                        elif abs(float(_kb) - float(old_rate)) >= 0.5:
                                            state["direction"] = 1 if float(_kb) > float(old_rate) else -1
                                            action = "score_far_below_history_climb_toward_best_rate"
                                if UTIL_PROFIT_BEST_LOG:
                                    try:
                                        _new_file = (not os.path.exists(UTIL_PROFIT_BEST_LOG)) or os.path.getsize(UTIL_PROFIT_BEST_LOG) == 0
                                        _abx = state["all_time_best"]
                                        with open(UTIL_PROFIT_BEST_LOG, "a", encoding="utf-8") as _f:
                                            if _new_file:
                                                _f.write("day,rate_tried,util,score,best_rate_in_memory,best_score_in_memory,best_util_in_memory,best_day_in_memory,all_time_best_rate,all_time_best_score,all_time_best_util,all_time_best_day,went_back_to_best\n")
                                            _f.write("%d,%.3f,%.4f,%.4f,%s,%s,%s,%s,%.3f,%.4f,%.4f,%d,%d\n" % (
                                                current_day_int, float(trial_apr), float(avg_trial_util), float(trial_score),
                                                ("%.1f" % _kb) if _kb is not None else "", ("%.4f" % _sb) if _sb is not None else "",
                                                ("%.4f" % _ub) if _ub is not None else "", ("%d" % _tb) if _tb is not None else "",
                                                _abx[1], _abx[0], _abx[2], _abx[3], _went_back))
                                    except Exception:
                                        pass
                        else:
                            baseline_score = _score_of(baseline_util, old_rate, current_expected_profit)
                            state["previous_score"] = baseline_score
                            state["best_score"] = baseline_score
                            state["best_apr"] = old_rate
                            state["tested_around_best"] = set()
                            state["direction"] = 1
                            action = "first_fine_trial_from_best"
                        _base_step = float(state.get("cur_step", UTIL_PROFIT_FINE_STEP)) if UTIL_PROFIT_FIRST_STEP > 0.0 else UTIL_PROFIT_FINE_STEP
                        step = _base_step * state["direction"]
                        trial_phase = "score_search"
                        if UTIL_PROFIT_STEP_RULE == "model" and rolling_avg_apr > 0.0:
                            pts = state["trial_points"]
                            slope = None
                            if len(pts) >= 2:
                                xs = [p[0] for p in pts]
                                ys = [p[1] for p in pts]
                                xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
                                sxx = sum((x - xm) ** 2 for x in xs)
                                if sxx >= 0.04:                       # APR spread of at least ~0.2 points
                                    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sxx
                            y_coef = mean_interest / rolling_avg_apr          # interest per APR point
                            if slope is not None and slope < -1e-4 and y_coef > 0.0:
                                a0 = float(state["best_apr"])
                                u0 = min(1.0, max(0.0, ym + slope * (a0 - xm)))      # fitted utilisation at the best APR
                                # maximise (u0 + s(a-a0)) * (Y a - L)  ->  a* = a0/2 + L/(2Y) - u0/(2s)
                                a_star = a0 / 2.0 + mean_loss / (2.0 * y_coef) - u0 / (2.0 * slope)
                                a_star = max(a_star, mean_loss / y_coef + UTIL_PROFIT_FINE_STEP)   # never below break-even
                                move = a_star - a0
                                if abs(move) < 0.1:
                                    step = 0.0
                                    action = "model_optimum_reached_hold_best"
                                else:
                                    mag = min(UTIL_PROFIT_MAX_STEP, max(UTIL_PROFIT_FINE_STEP, abs(move)))
                                    step = mag if move > 0 else -mag
                                    state["direction"] = 1 if move > 0 else -1
                                    action += "_model_step"

                        if UTIL_PROFIT_FIT_PAST and step != 0.0:
                            _h = state.get("score_hist", [])[-UTIL_PROFIT_FIT_LAST:]
                            if len(_h) >= UTIL_PROFIT_FIT_MIN_POINTS and len({round(x, 3) for x, _ in _h}) >= 3:
                                try:
                                    import numpy as _np
                                    _x = _np.array([h[0] for h in _h]); _y = _np.array([h[1] for h in _h])
                                    _w = _np.array([UTIL_PROFIT_FIT_DECAY ** (len(_h) - 1 - i) for i in range(len(_h))])
                                    _c = _np.polyfit(_x - _x.mean(), _y, 2, w=_np.sqrt(_w))
                                    if _c[0] < 0.0:
                                        _peak = float(-_c[1] / (2.0 * _c[0]) + _x.mean())
                                        _cap = abs(step)
                                        _move = max(-_cap, min(_cap, _peak - old_rate))
                                        if abs(_move) < 0.05:
                                            step = 0.0
                                            action = "fit_peak_reached_hold"
                                        else:
                                            step = _move
                                            state["direction"] = 1 if _move > 0 else -1
                                            action += "_fit_peak_%.2f" % _peak
                                except Exception:
                                    pass
                        best_apr = float(state["best_apr"])
                        _neg_forced = False
                        if UTIL_PROFIT_NEG_HOLD_UTIL > 0.0 and expected_profitability(old_rate) < 0.0:
                            _ua = float(avg_trial_util) if avg_trial_util is not None else float(u)
                            _err = (_ua - UTIL_PROFIT_NEG_HOLD_UTIL) * 100.0
                            if abs(_err) <= 3.0:
                                step = 0.0
                                action = "negative_profit_util_at_target_hold"
                            else:
                                step = max(-UTIL_PROFIT_NEG_HOLD_MAX, min(UTIL_PROFIT_NEG_HOLD_MAX, UTIL_PROFIT_NEG_HOLD_GAIN * _err))
                                step = min(step, -1.0) if step < 0 else max(step, 0.5)     # demand is steep: never creep by less than this
                                action = "negative_profit_hold_util_" + ("raise_apr" if step > 0 else "lower_apr")
                            state["direction"] = 1 if step >= 0 else -1
                            _neg_forced = True
                        elif (UTIL_PROFIT_NO_LOANS_LOWER > 0.0 and not _wu_active
                              and (float(avg_trial_util) if avg_trial_util is not None else float(u)) < UTIL_PROFIT_NO_LOANS_UTIL):
                            # ADDED 2026-11-17: (almost) no loans won, so the score is ~0 at every rate and the old best is stale
                            # (e.g. capital jumped, cheaper lenders take the demand). Lower the APR a fixed step until loans return,
                            # and forget the old best score/fit so the first trial with util >= MIN_UTIL_FOR_BEST becomes the new best.
                            step = -UTIL_PROFIT_NO_LOANS_LOWER
                            if UTIL_PROFIT_VELOCITY_RULE:
                                _ue = float(avg_trial_util) if avg_trial_util is not None else float(u)
                                step = -max(1.0, min(3.0, 2.0 * (1.0 - _ue)))      # emergency idle drop: -clamp(2(1-U), 1, 3)
                            state["direction"] = -1
                            state["best_score"] = -1.0e9
                            state["score_hist"] = []
                            state["tested_around_best"] = set()
                            action = "no_loans_lower_apr"
                            _neg_forced = True
                        elif UTIL_PROFIT_NEG_HOLD_UTIL <= 0.0 and UTIL_PROFIT_NEG_STEP > 0.0 and state["trial"] is not None and u >= UTIL_PROFIT_MIN_UTIL_FOR_BEST and expected_profitability(best_apr) < 0.0:
                            # Estimated profit is negative: steer toward the break-even APR where
                            # score = 0 (interest income = default loss), then normal search resumes.
                            if UTIL_PROFIT_NEG_SEEK_BREAKEVEN and mean_interest > 0.0:
                                # Break-even: mean_interest*(a*/avg_apr) - mean_loss = 0
                                #          => a* = mean_loss * avg_apr / mean_interest
                                a_breakeven = sim.clamp(
                                    mean_loss * rolling_avg_apr / mean_interest,
                                    cfg.APR_MIN, cfg.APR_MAX,
                                )
                                _gap = a_breakeven - old_rate
                                # Only RAISE toward break-even — never lower while profit is negative
                                step = min(UTIL_PROFIT_NEG_HOLD_MAX, max(0.0, _gap))
                                if step < UTIL_PROFIT_FINE_STEP:
                                    step = 0.0
                                    action = "negative_profit_at_or_above_breakeven_hold"
                                else:
                                    action = "negative_profit_seek_breakeven_raise_apr"
                                print(f"UTILPROFIT day {current_day_int}: profit negative | "
                                      f"breakeven APR {a_breakeven:.2f}% | current {old_rate:.2f}% | "
                                      f"step {step:+.2f}", flush=True)
                            else:
                                # Fallback: fixed raise when we cannot compute break-even
                                step = max(UTIL_PROFIT_NEG_STEP, float(state.get("cur_step", UTIL_PROFIT_NEG_STEP))) if UTIL_PROFIT_FIRST_STEP > 0.0 else UTIL_PROFIT_NEG_STEP
                                action = "negative_profit_raise_apr"
                            state["direction"] = 1 if step >= 0 else -1
                            state["tested_around_best"] = set()
                            _neg_forced = True
                        if UTIL_PROFIT_UTIL_FLOOR > 0.0 and u < UTIL_PROFIT_UTIL_FLOOR and step > 0.0:
                            step = -UTIL_PROFIT_UTIL_FLOOR_STEP        # (almost) no loans won: never raise the rate further
                            state["direction"] = -1
                            _neg_forced = True
                            action += "_util_floor_down"
                        candidate = best_apr + step
                        if (not _neg_forced) and (not UTIL_PROFIT_MOVE_FROM_LAST) and round(candidate, 8) in state["tested_around_best"]:
                            opposite = best_apr - step
                            if round(opposite, 8) not in state["tested_around_best"]:
                                state["direction"] *= -1
                                step = -step
                                action += "_try_unseen_neighbour"
                            else:
                                step = 0.0
                                action = "both_neighbours_worse_settle_best"

                    anchor_apr = (old_rate if state["phase"] == "score_search"
                                  and action == "initial_restore_trial_down_half"
                                  else float(state["best_apr"]))
                    if UTIL_PROFIT_MOVE_FROM_LAST:
                        anchor_apr = old_rate
                    rate = anchor_apr + step
                    if _fall_prev is not None and not _neg_forced:
                        rate = _fall_prev
                        step = rate - anchor_apr
                        action = "score_fell_return_to_previous_rate"
                    applied_rate = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
                    if step != 0.0 and abs(applied_rate - anchor_apr) < 1e-9:
                        # stuck at the APR floor/ceiling: the move would not change the rate, so go the other way
                        state["direction"] = -1 if step > 0 else 1
                        step = -step
                        applied_rate = sim.clamp(anchor_apr + step, self.min_offer_apr, self.max_offer_apr)
                        action += "_at_bound_reverse"
                    predicted_applied_profit = expected_profitability(applied_rate)
                    state["trial"] = {
                        "start_day": current_day_int,
                        "phase": trial_phase,
                        "target_utilisation": baseline_util,
                        "old_apr": old_rate,
                        "target_apr": applied_rate,
                        "applied_apr": applied_rate,
                        "predicted_utilisation": baseline_util,
                        "predicted_profitability": predicted_applied_profit,
                        "predicted_score": _score_of(baseline_util, applied_rate, predicted_applied_profit),
                        "utilisation_before": u,
                        "utilisation_samples": [u],
                        "best_score_same_window": _score_of(float(state.get("best_util", baseline_util)), float(state["best_apr"]), expected_profitability(float(state["best_apr"]))),
                    }
                    state["last_trial_sample_day"] = current_day_int
                    predicted_u = [baseline_util] * len(candidates)
                    scores = [_score_of(baseline_util, _c, value) for _c, value in zip(candidates, predicted_profit)]
                    model_rows = list(zip(
                        candidates, predicted_u, predicted_profit, scores,
                    ))
                    _model_score_log(
                        current_day_int, self, len(recent_closed), rolling_avg_apr,
                        rolling_avg_profit, rolling_avg_tenor, rolling_avg_issue_utilisation,
                        model_rows, applied_rate, applied_rate,
                    )
                elif (UTIL_PROFIT_LOCK_FROM_START and UTIL_PROFIT_LOCK_RULE and not _wu_active and not state.get("lock_live")):
                    # EARLY PHASE: fewer than MODEL_MIN_CLOSED loans have closed, so profit is assumed positive. score = rate in force x utilisation.
                    _lk = state.setdefault("lock", {"mode": "search", "prev": None, "obs": []})
                    _rc = state.setdefault("lock_rate_changes", [(0, float(old_rate))])
                    _sd = []
                    for _d, _v in state["daily_utilisation"]:
                        if _d > current_day_int - UTIL_PROFIT_LOCK_SCORE_DAYS:
                            _r = _rc[0][1]
                            for _ed, _rr in _rc:
                                if _ed <= _d:
                                    _r = _rr
                            _sd.append(_r * float(_v))
                    _cur = (sum(_sd) / len(_sd)) if _sd else float(old_rate) * float(u)
                    _lk.setdefault("last_move", current_day_int)
                    _lk["obs"].append((float(old_rate), _cur))
                    rate = float(old_rate)
                    _lact = "lock_early_wait"
                    _gjc_active = UTIL_PROFIT_LOCK_JS and not _lk.get("gjc_handover_done")
                    if _gjc_active:
                        _set_curve_fin(self); rate, _lact = _js_pick(_lk, old_rate, u, current_day_int)
                        if (UTIL_PROFIT_LOCK_JS_HANDOVER_CURVE or UTIL_PROFIT_LOCK_JS_3PT_CURVE) and _lk.get("js", {}).get("phase") == "done":
                            _lk["gjc_handover_done"] = True
                            _c_obs = _lk.setdefault("curve", {"obs": [], "lastu": None})
                            _pts_to_seed = _lk["js"].get("gjc_3pts", [])
                            if _pts_to_seed:
                                for _r, _u, _sc, _d in _pts_to_seed:
                                    if not any(abs(float(_r) - x[0]) < 1e-4 for x in _c_obs["obs"]):
                                        _c_obs["obs"].append([float(_r), float(_u), 1.0])
                            else:
                                for _r, _u in _lk["js"].get("settled_points", []):
                                    if not any(abs(float(_r) - x[0]) < 1e-4 for x in _c_obs["obs"]):
                                        _c_obs["obs"].append([float(_r), float(_u), 1.0])
                            _best_r = _lk["js"].get("best", old_rate)
                            if not any(abs(float(_best_r) - x[0]) < 1e-4 for x in _c_obs["obs"]):
                                _c_obs["obs"].append([float(_best_r), float(u), 1.0])
                            _c_obs["lastu"] = float(u)
                            _lk["climb_done"] = 1
                            _lk["cstep"] = float(UTIL_PROFIT_LOCK_CURVE_MAXJUMP)
                            _lk["last_move"] = current_day_int
                            _lk["last_safe_rate"] = float(_best_r)
                            _lk["last_safe_u"] = float(u)
                            _set_curve_fin(self)
                            rate, _lact = _curve_pick(_lk, old_rate, _cur, u, current_day_int, "ok", _rc)
                    _u_safe = _lk.get("last_safe_u", 0.93)
                    _last_safe_r = _lk.get("last_safe_rate", old_rate)
                    _is_higher = (float(old_rate) > _last_safe_r + 1e-4)
                    _is_cont_drop = (UTIL_PROFIT_LOCK_JS_3PT_CURVE and ((_is_higher and ((_u_safe - float(u) >= 0.05) or (float(u) < 0.85))) or (float(u) < 0.70)))
                    _read_status = "drop" if _is_cont_drop else _read_ok(state, _rc, current_day_int, u)
                    _time_ok = (current_day_int - _lk["last_move"] >= UTIL_PROFIT_LOCK_CLIMB_DAYS)
                    _settled = _settle_ok(state, _rc, current_day_int, u)
                    if (not _gjc_active) and (_time_ok or _read_status == "drop") and (_settled or _read_status == "drop"):
                        _prev = _lk["prev"]
                        _lk["prev"] = _cur
                        _lk["prev_rate"] = float(old_rate)
                        _lk["last_move"] = current_day_int
                        if (UTIL_PROFIT_LOCK_NEGUTIL > 0.0 and current_day_int >= UTIL_PROFIT_LOCK_START_DAY
                                and float(u) < UTIL_PROFIT_LOCK_NEGUTIL - UTIL_PROFIT_LOCK_NEGBAND):
                            rate = float(old_rate) - UTIL_PROFIT_LOCK_NEG_DOWN      # utilisation below the band: bring it back to the target
                            _lact = "lock_early_util_below_band_cut"
                        elif UTIL_PROFIT_LOCK_CURVE:
                            _set_curve_fin(self); rate, _lact = _curve_pick(_lk, old_rate, _cur, u, current_day_int, _read_status, _rc)
                            if not _is_cont_drop:
                                _lk["last_safe_rate"] = float(old_rate)
                                _lk["last_safe_u"] = float(u)
                        elif UTIL_PROFIT_LOCK_BEST6:
                            _set_curve_fin(self); rate, _lact = _best6_pick(_lk, old_rate, _cur, u, current_day_int)
                        elif _prev is not None and _cur < _prev * (1.0 - UTIL_PROFIT_LOCK_FALL):
                            rate = float(old_rate) - (UTIL_PROFIT_LOCK_BACK_STEP if UTIL_PROFIT_LOCK_BACK_STEP > 0.0 else UTIL_PROFIT_LOCK_STEP)
                            _lact = "lock_early_score_fell_go_back"
                        else:
                            rate = float(old_rate) + UTIL_PROFIT_LOCK_STEP
                            _lact = "lock_early_raise_apr"
                    rate = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
                    action = _lact
                    state["trial"] = None
                    if abs(float(rate) - float(old_rate)) > 1e-9:
                        _lk["last_dir"] = 1.0 if float(rate) > float(old_rate) else -1.0
                        _rc.append((current_day_int + 1, float(rate)))
                    _llog = UTIL_PROFIT_LOCK_LOG
                    if _llog:
                        _new = not os.path.exists(_llog)
                        os.makedirs(os.path.dirname(_llog) or ".", exist_ok=True)
                        with open(_llog, "a", newline="", encoding="utf-8") as _fh:
                            _w = csv.writer(_fh)
                            if _new:
                                _w.writerow(["day", "mode", "rate_in_force", "util_today", "score_avg_used", "ref_score", "new_rate", "action"])
                            _w.writerow([current_day_int, "early", round(float(old_rate), 3), round(float(u), 4), round(_cur, 4),
                                         round(float(_lk.get("prev") or 0.0), 4), round(float(rate), 3), _lact])
                elif (UTIL_PROFIT_LOCK_RULE and UTIL_PROFIT_LOCK_NEGUTIL > 0.0 and not _wu_active and "lock" in state):
                    # few closed loans left: no estimate. Keep the rate; if utilisation is below the band, cut it to bring utilisation back to the target
                    rate = old_rate
                    action = "lock_few_loans_hold"
                    if (float(u) < UTIL_PROFIT_LOCK_NEGUTIL - UTIL_PROFIT_LOCK_NEGBAND
                            and current_day_int - int(state.get("floor_last_day", -10**6)) >= UTIL_PROFIT_LOCK_CLIMB_DAYS):
                        rate = old_rate - UTIL_PROFIT_LOCK_NEG_DOWN
                        state["floor_last_day"] = current_day_int
                        action = "lock_util_below_band_cut_few_loans"
                        state.setdefault("lock_rate_changes", [(0, float(old_rate))]).append((current_day_int + 1, float(rate)))
                    state["trial"] = None
                elif (UTIL_PROFIT_NEG_HOLD_UTIL > 0.0 and not _wu_active
                      and u < UTIL_PROFIT_NO_LOANS_UTIL):
                    # Too few closed loans to estimate AND utilisation is under the 5% target: lower the APR until loans are won again
                    # (the same utilisation hold used while the estimate is negative).
                    rate = old_rate - (max(1.0, min(3.0, 2.0 * (1.0 - float(u)))) if UTIL_PROFIT_VELOCITY_RULE else 1.0)
                    action = "insufficient_loans_util_below_target_lower_apr"
                    state["trial"] = None
                elif UTIL_PROFIT_RECOVER_STEP > 0.0 and state.get("best_apr") is not None:
                    # Too few closed loans to estimate: do NOT jump to SimpleUtil. Move gradually from the current rate toward the
                    # previous best rate (at most UTIL_PROFIT_RECOVER_STEP per decision); the normal search resumes once enough loans close.
                    _gap = float(state["best_apr"]) - old_rate
                    rate = old_rate + max(-UTIL_PROFIT_RECOVER_STEP, min(UTIL_PROFIT_RECOVER_STEP, _gap))
                    action = "insufficient_loans_move_toward_best"
                    state["trial"] = None
                elif UTIL_PROFIT_RECOVER_STEP > 0.0:
                    rate = old_rate - UTIL_PROFIT_RECOVER_STEP      # no usable best rate yet: lower the rate to start winning loans
                    action = "insufficient_loans_step_down"
                    state["trial"] = None
                else:
                    rate = simple_rate
                    action = "insufficient_matured_loans_simpleutil"
                    state["trial"] = None
                if (UTIL_PROFIT_UTIL_TARGET_RULE and not _wu_active
                        and len(recent_closed) >= UTIL_PROFIT_MODEL_MIN_CLOSED):
                    if float(u) >= UTIL_PROFIT_UTIL_TARGET:
                        rate = old_rate + UTIL_PROFIT_UTIL_TARGET_STEP
                        action = "util_target_util_at_or_above_raise_apr"
                    else:
                        rate = old_rate - UTIL_PROFIT_UTIL_TARGET_STEP
                        action = "util_target_util_below_lower_apr"
                    state["trial"] = None
                if (UTIL_PROFIT_LOCK_RULE and not _wu_active
                        and len(recent_closed) >= UTIL_PROFIT_MODEL_MIN_CLOSED
                        and (UTIL_PROFIT_LOCK_NEGSCORE or not str(action).startswith("negative_profit"))):
                    # LOCK rule (added 2026-11-17). score = rate in force x utilisation today.
                    _rc = state.setdefault("lock_rate_changes", [(0, float(old_rate))])
                    _sd = []
                    for _d, _v in state["daily_utilisation"]:
                        if _d > current_day_int - UTIL_PROFIT_LOCK_SCORE_DAYS:
                            _r = _rc[0][1]
                            for _ed, _rr in _rc:
                                if _ed <= _d:
                                    _r = _rr
                            _sd.append(_r * float(_v))
                    _cur = (sum(_sd) / len(_sd)) if _sd else float(old_rate) * float(u)
                    if UTIL_PROFIT_LOCK_NEGSCORE and not UTIL_PROFIT_LOCK_PROFIT_SCORE and current_expected_profit < 0.0:
                        _cur = -abs(_cur)
                    if UTIL_PROFIT_LOCK_PROFIT_SCORE and rolling_avg_apr > 0.0:
                        _cur = _cur * (rolling_avg_profit / rolling_avg_apr)
                    _lk = state.setdefault("lock", {"mode": "search", "prev": None, "obs": []})
                    _lact = None
                    _ref_log = None
                    if UTIL_PROFIT_LOCK_BANDIT:
                        _bd = _lk.setdefault("bd", {"obs": {}, "last_move": current_day_int})
                        _g = UTIL_PROFIT_LOCK_BANDIT_GRID
                        _arm = round(float(old_rate) / _g) * _g
                        rate = float(old_rate)
                        _lact = "lock_bandit_wait"
                        if current_day_int - _bd["last_move"] >= UTIL_PROFIT_LOCK_CLIMB_DAYS:
                            _bd["last_move"] = current_day_int
                            _us = [v_ for d_, v_ in state["daily_utilisation"][-UTIL_PROFIT_LOCK_BANDIT_AVG_DAYS:]]
                            _rw = float(old_rate) * (sum(_us) / len(_us)) if _us else _cur
                            _cur = _rw
                            _bd["obs"].setdefault(_arm, []).append((current_day_int, _rw))
                            _mean, _cnt = {}, {}
                            for _a, _lst in _bd["obs"].items():
                                _w = [x_ for d_, x_ in _lst if current_day_int - d_ <= UTIL_PROFIT_LOCK_BANDIT_WINDOW]
                                if _w:
                                    _mean[_a] = sum(_w) / len(_w); _cnt[_a] = len(_w)
                            _lead = max(_mean, key=_mean.get)
                            _tot = sum(_cnt.values())
                            _cand = [a_ for a_ in (_lead - _g, _lead, _lead + _g)
                                     if UTIL_PROFIT_LOCK_BANDIT_MIN - 1e-9 <= a_ <= UTIL_PROFIT_LOCK_BANDIT_MAX + 1e-9]
                            _idx = {}
                            for _a in _cand:
                                if _a not in _mean:
                                    _idx[_a] = float("inf")
                                else:
                                    _idx[_a] = _mean[_a] + UTIL_PROFIT_LOCK_BANDIT_BONUS * math.sqrt(math.log(_tot + 1.0) / _cnt[_a])
                            rate = max(_cand, key=lambda a_: (_idx[a_], a_ == _lead))
                            _lact = "lock_bandit_play_%.2f_leader_%.2f" % (rate, _lead)
                    elif UTIL_PROFIT_LOCK_BRACKET:
                        _b = _lk.setdefault("b", {"phase": "climb", "lo": None, "hi": None, "ref": None, "t0": current_day_int})
                        _lk.setdefault("last_move", current_day_int)
                        rate = float(old_rate)
                        _lact = "lock_bracket_wait"
                        if current_day_int - _lk["last_move"] >= UTIL_PROFIT_LOCK_CLIMB_DAYS:
                            _lk["last_move"] = current_day_int
                            _ph = _b["phase"]
                            if _ph == "climb":
                                if _b["ref"] is None or _cur >= _b["ref"] * (1.0 - UTIL_PROFIT_LOCK_FALL):
                                    _b["lo"] = float(old_rate); _b["ref"] = _cur
                                    rate = float(old_rate) + UTIL_PROFIT_LOCK_STEP
                                    _lact = "lock_bracket_climb_up"
                                else:
                                    _b["hi"] = float(old_rate); rate = _b["lo"]
                                    _b["phase"] = "recover"; _b["t0"] = current_day_int
                                    _lact = "lock_bracket_fell_back_to_lo"
                            elif _ph in ("recover", "trial"):
                                _go_mid = False
                                if _ph == "trial":
                                    if _cur >= _b["ref"] * (1.0 - UTIL_PROFIT_LOCK_FALL):
                                        _b["lo"] = float(old_rate); _b["ref"] = _cur
                                        _go_mid = True
                                    else:
                                        _b["hi"] = float(old_rate); rate = _b["lo"]
                                        _b["phase"] = "recover"; _b["t0"] = current_day_int
                                        _lact = "lock_bracket_trial_bad_back_to_lo"
                                else:
                                    if _b["ref"] is None:
                                        if current_day_int - _b["t0"] >= 10:
                                            _b["ref"] = _cur; _go_mid = True
                                        else:
                                            rate = _b["lo"]; _lact = "lock_bracket_wait_recover_at_lo"
                                    elif _cur >= _b["ref"] * (1.0 - UTIL_PROFIT_LOCK_TOL) or current_day_int - _b["t0"] >= 20:
                                        _go_mid = True
                                    else:
                                        rate = _b["lo"]; _lact = "lock_bracket_wait_recover_at_lo"
                                if _go_mid:
                                    if _b["hi"] - _b["lo"] > UTIL_PROFIT_LOCK_MIN_BRACKET + 1e-9:
                                        rate = round((_b["lo"] + _b["hi"]) / 2.0 / 0.25) * 0.25
                                        if rate <= _b["lo"] + 1e-9 or rate >= _b["hi"] - 1e-9:
                                            rate = _b["lo"]; _b["phase"] = "done"; _lact = "lock_bracket_converged_hold"
                                        else:
                                            _b["phase"] = "trial"; _lact = "lock_bracket_try_midpoint"
                                    else:
                                        rate = _b["lo"]; _b["phase"] = "done"; _lact = "lock_bracket_converged_hold"
                            else:   # done: hold lo; restart 1 point lower if the score has drifted far below its reference
                                rate = _b["lo"]; _lact = "lock_bracket_hold"
                                if _cur < _b["ref"] * (1.0 - UTIL_PROFIT_LOCK_DRIFT):
                                    _b["hi"] = _b["lo"]; _b["lo"] = _b["lo"] - 1.0; rate = _b["lo"]
                                    _b["ref"] = None; _b["phase"] = "recover"; _b["t0"] = current_day_int
                                    _lact = "lock_bracket_drift_restart_lower"
                    elif _lk["mode"] == "search":
                        _lk["obs"].append((float(old_rate), _cur))
                        _lk.setdefault("last_move", current_day_int)
                        rate = float(old_rate)
                        _gjc_active = UTIL_PROFIT_LOCK_JS and not _lk.get("gjc_handover_done")
                        if _gjc_active:
                            _set_curve_fin(self); rate, _lact = _js_pick(_lk, old_rate, u, current_day_int)
                            if (UTIL_PROFIT_LOCK_JS_HANDOVER_CURVE or UTIL_PROFIT_LOCK_JS_3PT_CURVE) and _lk.get("js", {}).get("phase") == "done":
                                _lk["gjc_handover_done"] = True
                                _c_obs = _lk.setdefault("curve", {"obs": [], "lastu": None})
                                _pts_to_seed = _lk["js"].get("gjc_3pts", [])
                                if _pts_to_seed:
                                    for _r, _u, _sc, _d in _pts_to_seed:
                                        if not any(abs(float(_r) - x[0]) < 1e-4 for x in _c_obs["obs"]):
                                            _c_obs["obs"].append([float(_r), float(_u), 1.0])
                                else:
                                    for _r, _u in _lk["js"].get("settled_points", []):
                                        if not any(abs(float(_r) - x[0]) < 1e-4 for x in _c_obs["obs"]):
                                            _c_obs["obs"].append([float(_r), float(_u), 1.0])
                                _best_r = _lk["js"].get("best", old_rate)
                                if not any(abs(float(_best_r) - x[0]) < 1e-4 for x in _c_obs["obs"]):
                                    _c_obs["obs"].append([float(_best_r), float(u), 1.0])
                                _c_obs["lastu"] = float(u)
                                _lk["climb_done"] = 1
                                _lk["cstep"] = float(UTIL_PROFIT_LOCK_CURVE_MAXJUMP)
                                _lk["last_move"] = current_day_int
                                _lk["last_safe_rate"] = float(_best_r)
                                _lk["last_safe_u"] = float(u)
                                _set_curve_fin(self)
                                rate, _lact = _curve_pick(_lk, old_rate, _cur, u, current_day_int, "ok", _rc)
                        _u_safe = _lk.get("last_safe_u", 0.93)
                        _last_safe_r = _lk.get("last_safe_rate", old_rate)
                        _is_higher = (float(old_rate) > _last_safe_r + 1e-4)
                        _is_cont_drop = (UTIL_PROFIT_LOCK_JS_3PT_CURVE and ((_is_higher and ((_u_safe - float(u) >= 0.05) or (float(u) < 0.85))) or (float(u) < 0.70)))
                        _read_status = "drop" if _is_cont_drop else _read_ok(state, _rc, current_day_int, u)
                        _time_ok = (current_day_int - _lk["last_move"] >= UTIL_PROFIT_LOCK_CLIMB_DAYS)
                        _settled = _settle_ok(state, _rc, current_day_int, u)
                        if (not _gjc_active) and not ((_time_ok or _read_status == "drop") and (_settled or _read_status == "drop")):
                            _lact = "lock_search_wait"
                        elif not _gjc_active:
                            _prev = _lk["prev"]
                            _lk["prev"] = _cur
                            _pr = _lk.get("prev_rate")
                            _lk["prev_rate"] = float(old_rate)
                            _lk["last_move"] = current_day_int
                            _nlu = _lk.get("nlu")
                            _lk["nlu"] = float(u)
                            if UTIL_PROFIT_LOCK_NEGUTIL > 0.0 and float(u) < UTIL_PROFIT_LOCK_NEGUTIL - UTIL_PROFIT_LOCK_NEGBAND:
                                rate = float(old_rate) - UTIL_PROFIT_LOCK_NEG_DOWN
                                _lact = "lock_util_below_band_cut"
                            elif UTIL_PROFIT_LOCK_NEGUTIL > 0.0 and _cur < 0.0:
                                if float(u) > UTIL_PROFIT_LOCK_NEGUTIL + UTIL_PROFIT_LOCK_NEGBAND:
                                    rate = float(old_rate) + UTIL_PROFIT_LOCK_NEG_STEP
                                    _lact = "lock_neg_raise_to_cut_util"
                                    if UTIL_PROFIT_LOCK_NEG_MAX > 0.0 and rate > UTIL_PROFIT_LOCK_NEG_MAX:
                                        rate = max(float(old_rate), UTIL_PROFIT_LOCK_NEG_MAX); _lact = "lock_neg_raise_capped"
                                    if UTIL_PROFIT_LOCK_NEG_STOP_DROP > 0.0 and _nlu is not None and float(_nlu) - float(u) > UTIL_PROFIT_LOCK_NEG_STOP_DROP:
                                        rate = float(old_rate); _lact = "lock_neg_util_falling_hold"
                                else:
                                    rate = float(old_rate)
                                    _lact = "lock_neg_util_in_band_hold"
                            elif UTIL_PROFIT_LOCK_NEGDIR and _prev is not None and _cur < 0.0:
                                _ld = _lk.get("last_dir", 1.0)
                                if _prev >= 0.0 or _cur <= _prev:
                                    rate = float(old_rate) - _ld * (UTIL_PROFIT_LOCK_BACK_STEP if UTIL_PROFIT_LOCK_BACK_STEP > 0.0 else 1.0)
                                    _lact = "lock_neg_score_worse_reverse"
                                else:
                                    rate = float(old_rate) + _ld * UTIL_PROFIT_LOCK_STEP
                                    _lact = "lock_neg_score_better_continue"
                            elif UTIL_PROFIT_LOCK_CURVE:
                                _set_curve_fin(self); rate, _lact = _curve_pick(_lk, old_rate, _cur, u, current_day_int, _read_status, _rc)
                                if not _is_cont_drop:
                                    _lk["last_safe_rate"] = float(old_rate)
                                    _lk["last_safe_u"] = float(u)
                            elif UTIL_PROFIT_LOCK_BEST6:
                                _set_curve_fin(self); rate, _lact = _best6_pick(_lk, old_rate, _cur, u, current_day_int)
                            elif _prev is not None and _cur < _prev * (1.0 - UTIL_PROFIT_LOCK_FALL):
                                _br, _bs = max(_lk["obs"], key=lambda t_: t_[1])
                                if UTIL_PROFIT_LOCK_PEAK_BACK and _pr is not None:
                                    _br, _bs = _pr, _prev
                                if UTIL_PROFIT_LOCK_NOHOLD:
                                    if UTIL_PROFIT_LOCK_BACK_STEP > 0.0:
                                        rate = float(old_rate) - UTIL_PROFIT_LOCK_BACK_STEP
                                        _lk["prev"] = _cur       # new reference = the fallen score; the next decision must beat it
                                        _lk["prev_rate"] = float(old_rate)
                                    else:
                                        rate = _pr if _pr is not None else float(old_rate)
                                        _lk["prev"] = _prev          # keep the better score as the reference
                                        _lk["prev_rate"] = rate
                                    _lact = "lock_score_fell_go_back_to_previous_rate"
                                else:
                                    _lk.update(mode="hold", start=current_day_int, ref=_bs)
                                    rate = _br
                                    _lact = "lock_peak_passed_go_to_best_rate_and_hold"
                            else:
                                rate = float(old_rate) + UTIL_PROFIT_LOCK_STEP
                                _lact = "lock_search_raise_apr"
                    elif _lk["mode"] == "hold":
                        rate = float(old_rate)
                        if current_day_int - _lk["start"] < UTIL_PROFIT_LOCK_DAYS:
                            _lact = "lock_hold_rate"
                        elif _cur < _lk["ref"] * (1.0 - UTIL_PROFIT_LOCK_TOL):
                            _lk.update(mode="trial", r_prev=float(old_rate), s_prev=_cur, start=current_day_int)
                            rate = float(old_rate) - UTIL_PROFIT_LOCK_DOWN_STEP
                            _lact = "lock_check_score_fell_try_lower_rate"
                        else:
                            if _cur > _lk["ref"] * (1.0 + UTIL_PROFIT_LOCK_TOL):
                                _lk["ref"] = _cur
                            _lk["start"] = current_day_int
                            _lact = "lock_check_score_ok_keep_rate"
                    else:   # trial: one point lower than r_prev, held LOCK_DAYS
                        rate = float(old_rate)
                        if current_day_int - _lk["start"] < UTIL_PROFIT_LOCK_TRIAL_DAYS:
                            _lact = "lock_trial_hold_rate"
                        else:
                            _sp = _lk["s_prev"]
                            if _cur < _sp * (1.0 - UTIL_PROFIT_LOCK_TOL):
                                rate = _lk["r_prev"]
                                _lk.update(mode="hold", start=current_day_int, ref=_sp)
                                _lact = "lock_trial_worse_go_back_to_previous_rate"
                            elif _cur > _sp * (1.0 + UTIL_PROFIT_LOCK_TOL):
                                _lk.update(r_prev=float(old_rate), s_prev=_cur, start=current_day_int)
                                rate = float(old_rate) - UTIL_PROFIT_LOCK_DOWN_STEP
                                _lact = "lock_trial_better_try_lower_again"
                            else:
                                _lk.update(mode="hold", start=current_day_int, ref=_cur)
                                _lact = "lock_trial_same_keep_new_rate"
                    rate = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
                    action = _lact
                    state["trial"] = None
                    if abs(float(rate) - float(old_rate)) > 1e-9:
                        _lk["last_dir"] = 1.0 if float(rate) > float(old_rate) else -1.0
                        _rc.append((current_day_int + 1, float(rate)))
                    _llog = UTIL_PROFIT_LOCK_LOG
                    if _llog:
                        _new = not os.path.exists(_llog)
                        os.makedirs(os.path.dirname(_llog) or ".", exist_ok=True)
                        with open(_llog, "a", newline="", encoding="utf-8") as _fh:
                            _w = csv.writer(_fh)
                            if _new:
                                _w.writerow(["day", "mode", "rate_in_force", "util_today", "score_avg_used", "ref_score", "new_rate", "action"])
                            _w.writerow([current_day_int, _lk["mode"], round(float(old_rate), 3), round(float(u), 4), round(_cur, 4),
                                         round(float(_lk.get("ref", _lk.get("s_prev", 0.0)) or 0.0), 4), round(float(rate), 3), _lact])
                state["next_day"] = current_day_int + UTIL_PROFIT_MODEL_DECISION_DAYS
            else:
                rate = old_rate
                if (UTIL_PROFIT_LOCK_RULE and not UTIL_PROFIT_LOCK_JS and UTIL_PROFIT_LOCK_NEGUTIL > 0.0 and not _wu_active and "lock" in state
                        and float(u) < UTIL_PROFIT_LOCK_NEGUTIL
                        and current_day_int - int(state.get("floor_last_day", -10**6)) >= UTIL_PROFIT_LOCK_CLIMB_DAYS):
                    # few closed loans left (lending has almost stopped): utilisation must not stay below the target, so cut the rate
                    rate = old_rate - UTIL_PROFIT_LOCK_NEG_DOWN
                    state["floor_last_day"] = current_day_int
                    action = "lock_util_below_target_cut_few_loans"
                    state.setdefault("lock_rate_changes", [(0, float(old_rate))]).append((current_day_int + 1, float(rate)))
                if (UTIL_PROFIT_UTIL_FLOOR > 0.0 and not _wu_active
                        and u < UTIL_PROFIT_UTIL_FLOOR
                        and current_day_int - int(state.get("floor_last_day", -10**6)) >= UTIL_PROFIT_UTIL_FLOOR_DAYS):
                    rate = old_rate - UTIL_PROFIT_UTIL_FLOOR_STEP
                    state["floor_last_day"] = current_day_int
                    action = "util_below_floor_step_down"

            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            should_log = action not in ("hold", "model_warmup_simpleutil", "warmup_hold_until_loans")
            if action == "model_warmup_simpleutil":
                should_log = state["last_warmup_log_day"] != current_day_int
                state["last_warmup_log_day"] = current_day_int
            if should_log:
                closed = sum(1 for loan in self.loans if loan.closed)
                profit_pct = trailing_mean_loan_profitability(self, current_day_int, window=30)
                _probe_log(
                    self, current_day_int, closed, profit_pct, u,
                    old_rate, self.base_apr, action,
                )
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
                self.history[-1]["rule_state"] = action
                self.history[-1]["mean_profitability_30d"] = trailing_mean_loan_profitability(
                    self, current_day_int, window=30
                )
        elif self.apr_strategy == UTIL_PROFIT_PROBE_STRATEGY:
            closed = sum(1 for loan in self.loans if loan.closed)
            u = sim.clamp(perf["utilization"], 0.0, 1.0)
            profit_pct = trailing_mean_loan_profitability(self, int(current_day), window=30)
            low, high = RULE_LINEAR_TUNED
            simple_rate = low + (high - low) * u
            state = self.__dict__.setdefault("_util_profit_probe", {
                "active": False,
                "next_cohort": 0,
                "util_check_day": None,
                "util_before_change": None,
                "last_action": "warmup_simpleutil",
                "last_warmup_log_day": None,
            })
            old_rate = float(self.base_apr)
            action = "hold"
            cohort_fields = (None, None, None, None, None)

            if closed < UTIL_PROFIT_WARMUP_CLOSED:
                rate = simple_rate
                action = "warmup_simpleutil"
            else:
                if not state["active"]:
                    state["active"] = True
                    state["next_cohort"] = 0
                rate = old_rate
                ordered_closed = sorted(
                    (loan for loan in self.loans if loan.closed and loan.closed_day is not None),
                    key=lambda loan: (loan.closed_day, loan.start_day, loan.request_id),
                )
                cohort_id = int(state["next_cohort"])
                cohort_start = cohort_id * UTIL_PROFIT_COHORT_SIZE
                cohort_end = cohort_start + UTIL_PROFIT_COHORT_SIZE
                if (state["util_check_day"] is not None
                      and int(current_day) >= int(state["util_check_day"])):
                    if u < float(state["util_before_change"]):
                        rate = old_rate - UTIL_PROFIT_FALLBACK_STEP
                        action = "utilisation_fell_after_10d_reduce_half"
                    else:
                        action = "utilisation_held_after_10d"
                    state["util_check_day"] = None
                    state["util_before_change"] = None
                elif len(ordered_closed) >= cohort_end:
                    cohort = ordered_closed[cohort_start:cohort_end]
                    cohort_avg_u = sum(
                        float(getattr(loan, "util_profit_issue_utilisation", 0.0))
                        for loan in cohort
                    ) / len(cohort)
                    cohort_mean_profit = sum(_loan_profitability(loan) for loan in cohort) / len(cohort)
                    cohort_product = cohort_avg_u * cohort_mean_profit
                    if cohort_mean_profit < 0.0:
                        rate = old_rate + abs(cohort_mean_profit) * UTIL_PROFIT_NEGATIVE_GAIN
                        action = "negative_cohort_raise_proportional"
                    elif cohort_mean_profit > 0.0:
                        rate = old_rate + UTIL_PROFIT_POSITIVE_STEP
                        action = "positive_cohort_probe_up_one"
                    else:
                        rate = old_rate
                        action = "zero_cohort_hold"
                    if cohort_mean_profit != 0.0:
                        state["util_before_change"] = u
                        state["util_check_day"] = int(current_day) + UTIL_PROFIT_DECISION_DAYS
                    state["next_cohort"] = cohort_id + 1
                    state["last_action"] = action
                    cohort_fields = (
                        cohort_id + 1, len(cohort), cohort_avg_u,
                        cohort_mean_profit, cohort_product,
                    )

            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            should_log = action != "hold"
            if action == "warmup_simpleutil":
                should_log = state["last_warmup_log_day"] != int(current_day)
                state["last_warmup_log_day"] = int(current_day)
            if should_log:
                _probe_log(
                    self, current_day, closed, profit_pct, u, old_rate,
                    self.base_apr, action, *cohort_fields,
                )
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
                self.history[-1]["rule_state"] = action
                self.history[-1]["closed_loans"] = closed
                self.history[-1]["profit_margin_30d"] = profit_pct
                self.history[-1]["mean_profitability_30d"] = profit_pct
                self.history[-1]["util_x_profit"] = u * profit_pct
        elif self.apr_strategy in ADAPTIVE_RULE_STRATEGIES:
            u = sim.clamp(perf["utilization"], 0.0, 1.0)
            capital_return = perf["capital_return_on_initial"]
            profit_curve = cfg.APR_MIN + (RULE_PROFIT_HIGH - cfg.APR_MIN) * u
            loss_curve = RULE_LOSS_LOW + (self.max_offer_apr - RULE_LOSS_LOW) * u

            if self.apr_strategy == "rule_2state":
                rate = loss_curve if capital_return < 0.0 else profit_curve
            elif self.apr_strategy == "rule_6state":
                band = 0 if u < RULE_THRESHOLDS[0] else 1 if u < RULE_THRESHOLDS[1] else 2
                rates = RULE_UTILIZATION_RATES_LOSS if capital_return < 0.0 else RULE_UTILIZATION_RATES_PROFIT
                rate = rates[band]
            elif self.apr_strategy == "rule_capital_buffer":
                drawdown = max(0.0, -capital_return)
                rate = profit_curve + RULE_CAPITAL_BUFFER_GAIN * drawdown
            elif self.apr_strategy == "rule_exp_util":
                rate = exponential_utilisation_rate(u, self.max_offer_apr)
            elif self.apr_strategy == "rule_dynamic_simple_util":
                average_u = trailing_utilisation(self, current_day)
                start_apr, end_apr = dynamic_simple_curve(average_u)
                rate = start_apr + (end_apr - start_apr) * u
            elif self.apr_strategy == "rule_hysteresis":
                defensive = getattr(self, "_rule_defensive", False)
                if defensive and capital_return >= RULE_HYSTERESIS_EXIT:
                    defensive = False
                elif not defensive and capital_return <= RULE_HYSTERESIS_ENTER:
                    defensive = True
                self._rule_defensive = defensive
                rate = loss_curve if defensive else profit_curve
            else:
                recent_profit = perf["profit_pct"]
                adjustment = (
                    RULE_ROLLING_LOSS_GAIN * max(0.0, -recent_profit)
                    - RULE_ROLLING_PROFIT_GAIN * max(0.0, recent_profit)
                )
                rate = profit_curve + adjustment

            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
                self.history[-1]["rule_state"] = (
                    "defensive" if getattr(self, "_rule_defensive", False) else "normal"
                )
                if self.apr_strategy == "rule_dynamic_simple_util":
                    self.history[-1]["average_utilization_30d"] = average_u
                    self.history[-1]["curve_start_apr"] = start_apr
                    self.history[-1]["curve_end_apr"] = end_apr
        return perf

    sim.Financier.update_apr = update_apr

    original_borrower_process = sim.borrower_process

    def borrower_process(env, borrower, financiers, *args, **kwargs):
        if not hasattr(env, "_switch_borrowers"):
            env._switch_borrowers = []
            LAST_LOGS.clear()
            for f in financiers:
                f.capital_base_log = [(0, f.initial_capital)]
                LAST_LOGS[f.name] = f.capital_base_log
            if SCHEDULE:
                env.process(_regime_process(env, financiers, lambda: env._switch_borrowers, list(SCHEDULE)))
                env.process(_capital_sweeper(env, financiers))
        env._switch_borrowers.append(borrower)
        return original_borrower_process(env, borrower, financiers, *args, **kwargs)

    sim.borrower_process = borrower_process

#!/usr/bin/env python
"""EGT-based APR determination simulation for loan financing."""

from __future__ import annotations

import argparse
import json
import math
import random
import os
import sys
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import simpy

import design_config as cfg

LINUCB_APR_RIDGE = 1.0   # ADDED 2026-11-05: LinUCB-on-the-APR-grid settings (used when COHORT_RECENCY_CHOICE = "linucb")
LINUCB_APR_ALPHA = 1.0   # exploration strength in units of the standardised profit


DEFAULT_APR_STRATEGIES = ["pure_rl", "pure_rl", "pure_rl", "pure_rl"]
DEFAULT_WHOLESALER_POLICIES = ["rl", "egt", "none"]
DEFAULT_FINANCIER_NAMES = [
    "Fin_RL_Wholesaler",
    "Fin_EGT_Wholesaler",
    "Fin_No_Wholesaler_ID",
]
VALID_APR_STRATEGIES = {
    "pure_rl",
    "pure_rl_reduced_actions",
    "pure_rl_smooth",
    "linucb_contextual",
    "thompson_contextual",
    "pure_ucb1",
    "rl_50day_capital",
    "rl_5day_capital",
    "rl_cohort_10day",
    "rl_cohort_5day",
    "rl_cohort_mean_loan_return",
    "rl_cohort_mean_util3",
    "rl_cohort_mean_curve",
    "rl_cohort_recency_loan_return",
    "rl_cohort_recency_cautious",      # ADDED 2026-11-07
    "rl_cohort_recency_cautious20",    # ADDED 2026-11-07: with the 20% limit
    "rl_cohort_recency_cautious10",    # ADDED 2026-11-07: 10% total limit, 5% per APR
    "rl_cohort_recency_cautious10_def",   # ADDED 2026-11-08: as cautious10, Q = share of loans defaulted, quote the lowest-default APR
    "rl_cohort_recency_accdown",   # ADDED 2026-11-09 (user): Recency with Q = 30-day mean profit; steps one APR down when its 30-day acceptance < 25% but Q > 0
    "rl_cohort_delayed_ucb",
    "rl_cohort_delayed_ucb_recency",
    "rule_ladder_only",
    "fixed_6",
    "fixed_8",
    "fixed_10",
    "fixed_14",
    "fixed_20",
}

# Both strategies use identical state, reward, exploration, learning and
# tie-breaking. The reduced-actions lender differs only in its APR action grid.
PURE_RL_STRATEGIES = ("pure_rl", "pure_rl_reduced_actions")
DELAYED_UCB_STRATEGY = "rl_cohort_delayed_ucb"
# Same ladder, probes, pending-aware UCB bonus and eligible set as DELAYED_UCB_STRATEGY; only the Q update differs:
# an exponential moving average of realised rupee profit instead of its arithmetic mean.
DELAYED_UCB_RECENCY_STRATEGY = "rl_cohort_delayed_ucb_recency"
DELAYED_UCB_STRATEGIES = (DELAYED_UCB_STRATEGY, DELAYED_UCB_RECENCY_STRATEGY)
UTIL3_STRATEGY = "rl_cohort_mean_util3"     # ADDED 2026-11-04: CohortMean with one Q table per utilisation state (3 states)
CURVE_STRATEGY = "rl_cohort_mean_curve"     # ADDED 2026-11-04: CohortMean over a few APR-versus-utilisation lines (one state); quoted APR = a + b x utilisation
MEAN_COHORT_STRATEGIES = ("rl_cohort_mean_loan_return", UTIL3_STRATEGY, CURVE_STRATEGY)
WINDOW_MEAN_STRATEGIES = (UTIL3_STRATEGY, CURVE_STRATEGY)   # ADDED 2026-11-04: Q = mean of the last COHORT_MEAN_WINDOW closed loans (plain CohortMean keeps the mean of all)
LOAN_RETURN_COHORT_STRATEGIES = (*MEAN_COHORT_STRATEGIES, "rl_cohort_recency_loan_return", *DELAYED_UCB_STRATEGIES)
_U3_TABLES = ("cohort10_recent", "cohort10_q", "cohort10_visit_counts", "cohort10_pending_net", "cohort10_pending_principal",
              "cohort10_pending_loans", "cohort10_pending_return_sum", "cohort10_pending_returns",
              "cohort10_closed_loan_counts", "cohort10_open_loan_counts", "cohort10_last_rewards")
COHORT_STRATEGIES = ("rl_cohort_10day", "rl_cohort_5day", *LOAN_RETURN_COHORT_STRATEGIES)
LADDER_ONLY_STRATEGY = "rule_ladder_only"
COHORT_RATE_STRATEGIES = (*COHORT_STRATEGIES, LADDER_ONLY_STRATEGY)


CAUTIOUS_STRATEGY = "rl_cohort_recency_cautious"
ACCDOWN_STRATEGY = "rl_cohort_recency_accdown"   # ADDED 2026-11-09 (user)
CAUTIOUS10DEF_STRATEGY = "rl_cohort_recency_cautious10_def"   # ADDED 2026-11-08: Q = share of loans defaulted in the last 30 days; the APR with the lowest default share is quoted
CAUTIOUS10_STRATEGY = "rl_cohort_recency_cautious10"     # ADDED 2026-11-07: total limit 10% of capital AND at most 5% of capital at any one APR until the first loan closes
CAUTIOUS20_STRATEGY = "rl_cohort_recency_cautious20"     # same, with the utilisation limit COHORT5_COLD_START_UTIL_CAP_20 (20%) until the first loan closes


def cold_start_mode(fin=None) -> str:
    """ADDED 2026-11-07: cautious cold start, only for the NEW lender rl_cohort_recency_cautious (Recency RL itself is unchanged).
    "ladder": ladder from COHORT5_LADDER_START_APR (15%): rejected -> one step down, accepted -> one step up, repeated until the first loan has closed; "random": random APR in COHORT5_COLD_START_RANGE.
    In both, lending is capped at COHORT5_COLD_START_UTIL_CAP of capital until the lender's first loan has closed."""
    if fin is None or not getattr(fin, "cautious", False):
        return "off"
    return str(getattr(cfg, "COHORT5_COLD_START", "ladder"))


REDUCED_RL_APR_ACTIONS: tuple[float, ...] = (3.0, 7.0, 11.0, 15.0)

# ADDED 2026-10-27: "pure_rl_smooth" is a SEPARATE base-rate learner from the
# PURE_RL_STRATEGIES/pure_ucb1 family above -- own Q-table (pure_rl_smooth_q,
# flat dict keyed by curve index, not by utilization state), own choose/
# update methods (choose_pure_rl_smooth_curve / update_pure_rl_smooth_q_value),
# never touches pure_rl_q / pure_ucb1_q / last_pure_rl_state_action. It learns
# which of a handful of candidate (low, high) straight-line curves
# (cfg.APR_SMOOTH_CURVES) to use; the quoted APR itself is a continuous
# function of utilization (see Financier.apr_from_smooth_curve), not a
# discrete action chosen from a fixed grid like pure_rl/pure_ucb1.

# "pure_ucb1" (added 2026-10-27): a SEPARATE base-rate learner, fully isolated
# from the pure_rl/pure_rl_reduced_actions family -- its own Q-table, its own
# visit counts, its own selection rule. Its experiment configuration uses a
# utilisation x net-profit state (Financier.apr_ucb1_state_util_netprofit) and the integer APR
# grid 3..30.
# UCB1 selects by upper confidence bound (mean reward + exploration bonus)
# rather than epsilon-greedy, and its Q-value is a TRUE running mean of
# realised closed-loan profit percentages (no alpha-based replacement).
# UCB1_REWARD_RANGE is the exploration scale in percentage-point units.
UCB1_REWARD_RANGE: float = 2.0
# CHANGED 2026-11-15: pure_ucb1 state = utilisation x net-profit bin (see
# Financier.apr_ucb1_state_util_netprofit). Net profit ratio is a FRACTION of principal:
# CHANGED 2026-11-15 per chat ("make it in interval of 0.1", then "also add below -0.1 to 0 and
# below -0.2 to -0.1 and below -0.2"): the grid is 0.1 percentage points wide and the LOSS side is
# binned too, instead of one "below 0" bin:
#   bin 0            below -0.2%                     (NET_PROFIT_MIN_PCT)
#   bins 1..2        [-0.2,-0.1%), [-0.1,0%)
#   bins 3..27       [0,0.1%), [0.1,0.2%), ..., [2.4,2.5%)
#   bin 28           2.50% and above                 (NET_PROFIT_MAX_PCT)
# 29 profit bins, so UCB1 has 3 x 29 = 87 states. Tune with the env vars NET_PROFIT_STEP_PCT /
# NET_PROFIT_MIN_PCT / NET_PROFIT_MAX_PCT (percent of principal).
# ADDED 2026-11-16 per chat ("net loss margin bins instead of net profit bins: profit margin moves with the rate the lender
# charges, the loss margin does not"): NET_LOSS_STATE=1 makes the state's second part the NET LOSS MARGIN = 100 x (sum of the
# losses of the loss-making loans, profits left out) / principal of all loans closed in the trailing days (<= 0). The same bin
# machinery is reused with defaults step 0.1 (NET_LOSS_STEP_PCT), min -2, max 0 and no upper tail: bin 0 = below -2%,
# bins 1..40 = 0.05-wide bins from -2% to 0, bin 41 = 0 (no loss) and above -> 42 bins. Off by default (net profit state).
_NET_LOSS_STATE = os.environ.get("NET_LOSS_STATE", "0").strip().lower() in ("1", "true", "yes")
_NET_PROFIT_STEP_PCT = float(os.environ.get("NET_PROFIT_STEP_PCT", os.environ.get("NET_LOSS_STEP_PCT", "0.1") if _NET_LOSS_STATE else "0.1"))
_NET_PROFIT_MAX_PCT = float(os.environ.get("NET_PROFIT_MAX_PCT", "0" if _NET_LOSS_STATE else "2.5"))
_NET_PROFIT_MIN_PCT = float(os.environ.get("NET_PROFIT_MIN_PCT", "-2" if _NET_LOSS_STATE else "-0.2"))
# ADDED 2026-11-15 per chat ("add 2.5-5, 5-10 and 10 above"): above NET_PROFIT_MAX_PCT the bins get
# coarse instead of stopping at one open tail: [2.5,5%), [5,10%), then 10% and above. Set
# NET_PROFIT_UPPER_EDGES="" for a single open tail bin, or e.g. "4,8,16" for other cuts.
_NET_PROFIT_UPPER_EDGES = tuple(
    float(x) for x in os.environ.get("NET_PROFIT_UPPER_EDGES", "" if _NET_LOSS_STATE else "5,10").split(",") if x.strip()
)
_NET_PROFIT_NEG_BINS = max(0, int(round(-_NET_PROFIT_MIN_PCT / _NET_PROFIT_STEP_PCT)))   # 2
_NET_PROFIT_POS_BINS = int(round(_NET_PROFIT_MAX_PCT / _NET_PROFIT_STEP_PCT))             # 25
# every bin index: 0 (below min) + negatives + positives + 1 (at or above max)
# ADDED 2026-11-16 per chat ("include only tenor and loss bins"): TENOR_STATE=1 makes UCB1's first state dimension the
# AVERAGE TENOR bin of the lender's own recent loans (0-50, 50-200, 200-300, 300+ days) instead of utilisation.
_TENOR_STATE = os.environ.get("TENOR_STATE", "0").strip().lower() in ("1", "true", "yes")
_TENOR_EDGES = tuple(float(x) for x in os.environ.get("TENOR_STATE_EDGES", "50,200,300").split(",") if x.strip())
_NET_PROFIT_BINS = _NET_PROFIT_NEG_BINS + _NET_PROFIT_POS_BINS   # 27 uniform bins
# every bin: 1 (below min) + 27 uniform + 1 ([2.5,5%)) + len(edges) tail bins = 31 states
_NET_PROFIT_TOTAL_BINS = _NET_PROFIT_BINS + 2 + len(_NET_PROFIT_UPPER_EDGES)
# CHANGED 2026-11-15 per chat ("make it 30 day average"): the utilisation feature used by UCB1's
# state and LinUCB's context is the mean of the daily utilisation over the trailing 30 days
# (days [today-30, today)), not today's value. (Net profit still uses the trailing 50 days.) Set UTIL_AVG_DAYS=0 to use current utilisation.
_UTIL_AVG_DAYS = float(os.environ.get("UTIL_AVG_DAYS", "30"))
# CHANGED 2026-11-15 per chat ("net profit average over 30"): net profit ratio is also over the
# trailing 30 days (was 50). Override with NET_PROFIT_DAYS.
_NET_PROFIT_DAYS = float(os.environ.get("NET_PROFIT_DAYS", "30"))


def net_profit_bin(net_ratio: float) -> int:
    """Bin index of a net profit ratio (a FRACTION of principal).

    0 = below NET_PROFIT_MIN_PCT (-0.2% by default); then one bin per NET_PROFIT_STEP_PCT from there
    up to NET_PROFIT_MAX_PCT, so with the defaults bin 1 = [-0.2,-0.1%), bin 2 = [-0.1,0%),
    bin 3 = [0,0.1%), ..., bin 27 = [2.4,2.5%). Above NET_PROFIT_MAX_PCT the bins get coarse
    (NET_PROFIT_UPPER_EDGES): bin 28 = [2.5,5%), bin 29 = [5,10%), bin 30 = 10% and above -- 31 bins
    in all, so UCB1 has 3 x 31 = 93 states.
    """
    pct = 100.0 * net_ratio
    if pct < _NET_PROFIT_MIN_PCT:
        return 0
    if pct < _NET_PROFIT_MAX_PCT:
        k = int(math.floor(round((pct - _NET_PROFIT_MIN_PCT) / _NET_PROFIT_STEP_PCT, 9))) + 1
        return max(0, min(_NET_PROFIT_BINS, k))
    idx = _NET_PROFIT_BINS + 1                      # [MAX, first upper edge)
    for edge in _NET_PROFIT_UPPER_EDGES:
        if pct < edge:
            return idx
        idx += 1
    return idx
BORROWER_EGT_POLICIES = {
    "egt",
    "egt_replicator",
    "egt_linear_reinforcement",
    "egt_fermi",
    "egt_best_response",
    "egt_polynomial",
}
VALID_WHOLESALER_POLICIES = {
    "rl",
    "rl_wholesaler_2day",
    "rl_wholesaler_local",
    "rl_smooth",
    "linucb_premium",   # ADDED 2026-12-09: premium bandit (premium_linucb.py) -- DISCARDED 2026-12-10 (user)
    "borrower_breakeven",   # ADDED 2026-12-10: breakeven screener, UTS breakeven per borrower (borrower_breakeven.py)
    "wholesaler_breakeven_cb",   # ADDED 2026-12-12: bandit over BE-1/BE/BE+1/BE+2 premiums, lender's own breakeven (wholesaler_breakeven_cb.py)
    *BORROWER_EGT_POLICIES,
    "scorecard",
    "none",
}

# ADDED 2026-10-27: "rl_smooth" borrower screening -- mirrors "pure_rl_smooth"
# on the screening side. Instead of a discrete (borrower-profitability
# state, premium action) Q-table like "rl" above, it learns which of a
# handful of candidate (low, high) premium curves to use (a flat bandit,
# borrower_smooth_q, no state), then evaluates that curve continuously
# against the SPECIFIC borrower's shared profit ratio from completed loans
# across all financiers -- worse history -> premium near "high", better
# history -> premium near "low". Fully
# separate from "rl"'s Q-table/state/update; see
# Financier.choose_borrower_smooth_curve / premium_from_smooth_curve /
# update_borrower_smooth_q below, and design_config.BORROWER_SMOOTH_*.

# --- Credit-scoring baseline ("scorecard") ---------------------------------
# A logistic-regression default model fitted offline (train_scorecard.py) on
# separate training seeds and then frozen. It reads the same shared ledger
# history as the EGT rule: closed loans of the borrower across all financiers.
SCORECARD_PATH = Path(__file__).resolve().parent / "scorecard_coefficients.json"
SCORECARD_FEATURES = ("default_rate", "avg_delay_ratio", "profit_pct", "log_closed_loans")
# The scorecard score is s = 1 - PD (PD = predicted default probability). It is turned
# into a premium with the same linear map as the EGT score, (0.5 - s) * 32 clipped to
# [-2, 16], so the two screening methods differ only in how the score is produced.
_SCORECARD_CACHE: dict[str, Any] = {}
# Set to True (train_scorecard.py does this) to store the borrower's history
# features on every loan and write them to the Loans sheet.
RECORD_SCORECARD_FEATURES = False


def load_scorecard(path: Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else SCORECARD_PATH
    key = str(path)
    if key not in _SCORECARD_CACHE:
        if not path.exists():
            raise FileNotFoundError(
                f"Scorecard coefficients not found at {path}. Run train_scorecard.py first."
            )
        import json

        _SCORECARD_CACHE[key] = json.loads(path.read_text(encoding="utf-8"))
    return _SCORECARD_CACHE[key]


def scorecard_default_probability(features: tuple[float, ...], model: dict[str, Any]) -> float:
    z = float(model["intercept"]) + sum(
        float(w) * float(x) for w, x in zip(model["weights"], features)
    )
    z = clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))
# Score update rules that keep their own borrower-score trajectory.
# "egt_polynomial" is kept only as an alias: its equation was identical to
# "egt_replicator", so it shares that trajectory and is not a separate model.
DISTINCT_SCORE_MODELS = {
    "egt_replicator",
    "egt_linear_reinforcement",
    "egt_fermi",
    "egt_best_response",
}


def score_model_key(policy: str) -> str:
    """Return the key of the borrower-score trajectory used by a lender policy.

    Each distinct EGT update rule keeps its own score for every borrower, so one
    rule never changes the score read by another rule. The regular logit rule
    ("egt") is the default public score. Lenders with no EGT rule ("none", "rl")
    read and update that same public score, as in the earlier code version.
    """
    if policy == "egt_polynomial":
        return "egt_replicator"
    if policy in DISTINCT_SCORE_MODELS:
        return policy
    return "egt"


def egt_score_update(model: str, score: float, payoff_gap: float, alpha: float, eta: float, payoff: float) -> float:
    key = score_model_key(model)
    if key == "egt_replicator":
        return clamp(score + eta * score * (1.0 - score) * payoff_gap, 0.0, 1.0)
    if key == "egt_linear_reinforcement":
        return clamp(score + eta * (clamp(payoff, 0.0, 1.0) - score), 0.0, 1.0)
    if key == "egt_fermi":
        imitation_prob = 1.0 / (1.0 + math.exp(-eta * payoff_gap))
        return clamp(score + alpha * (imitation_prob - score), 0.0, 1.0)
    if key == "egt_best_response":
        step = eta * (1.0 if payoff_gap > 0.0 else -1.0 if payoff_gap < 0.0 else 0.0)
        return clamp(score + step, 0.0, 1.0)
    z = logit(score) + eta * payoff_gap
    return clamp(1.0 / (1.0 + math.exp(-z)), 0.0, 1.0)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wholesaler_profit_ratio(borrower: "Borrower") -> float:
    """Lender profit ratio of a wholesaler over its closed loans from ALL lenders:
    (interest + penalties paid - unrecovered principal of defaulted loans) / principal lent.
    design_config.PROFIT_RATIO_WINDOW = N > 0 uses only the last N closed loans (by closing day); 0 uses all of them."""
    closed = [loan for loan in borrower.loans if loan.closed]
    window = int(getattr(cfg, "PROFIT_RATIO_WINDOW", 0))
    if window > 0 and len(closed) > window:
        closed = sorted(closed, key=lambda loan: loan.closed_day if loan.closed_day is not None else loan.due_day())[-window:]
    principal = sum(loan.principal for loan in closed)
    if principal <= 0:
        return 0.0
    earned = sum(loan.total_interest_paid + loan.total_penalty_paid for loan in closed)
    lost = sum(max(0.0, loan.principal - loan.total_principal_paid) for loan in closed if loan.is_default)
    return (earned - lost) / principal


def profit_scale(ratio: float, borrower: "Borrower | None" = None) -> float:
    """Map a wholesaler profit ratio to a 0..1 score (design_config.SCREENING_PROFIT_SCALE).

    "fixed":  (ratio - low) / (high - low) over design_config.SCREENING_PROFIT_RANGE.
    "minmax": the same, with low / high = the smallest / largest cumulative profit ratio among the wholesalers that have
              closed loans right now (the book is updated at every loan close; no look-ahead). Neutral 0.5 until
              SCREENING_SCALE_MIN_WHOLESALERS wholesalers have history, or when all of them are equal.
    """
    mode = getattr(cfg, "SCREENING_PROFIT_SCALE", "fixed")
    if mode in ("minmax", "percentile"):
        book = borrower.__dict__.get("_ratio_book") if borrower is not None else None
        bounds = profit_scale_bounds(book)
        if bounds is None:
            return 0.5
        low, high = bounds
        return clamp((float(ratio) - low) / (high - low), 0.0, 1.0)
    low, high = cfg.SCREENING_PROFIT_RANGE
    return clamp((float(ratio) - low) / (high - low), 0.0, 1.0)


def _percentile(sorted_values: list[float], q: float) -> float:
    """q-th percentile (0..100) of a sorted list, linear interpolation (same as numpy's default)."""
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def profit_scale_bounds(book: "dict[str, float] | None") -> "tuple[float, float] | None":
    """(low, high) of the data-driven profit scale, or None when it is still neutral (too few wholesalers, or all equal).
    "minmax": smallest / largest windowed ratio among the wholesalers with history.
    "percentile": the SCREENING_SCALE_PERCENTILES (default 5th and 95th) of those ratios; ratios beyond them score 0 or 1."""
    if not book or len(book) < int(getattr(cfg, "SCREENING_SCALE_MIN_WHOLESALERS", 10)):
        return None
    values = sorted(book.values())
    if getattr(cfg, "SCREENING_PROFIT_SCALE", "fixed") == "percentile":
        p_low, p_high = getattr(cfg, "SCREENING_SCALE_PERCENTILES", (5.0, 95.0))
        low, high = _percentile(values, float(p_low)), _percentile(values, float(p_high))
    else:
        low, high = values[0], values[-1]
    return None if high <= low else (low, high)


def round_premium_half_up(value: float) -> float:
    """Round a screening premium to the nearest whole point, with .5 rounded up."""
    return float(math.floor(float(value) + 0.5))


def map_premium_to_lower_action(value: float, actions: tuple[float, ...]) -> float:
    """Map an observed premium to the largest configured action not above it."""
    ordered = sorted(float(action) for action in actions)
    if not ordered:
        raise ValueError("At least one premium action is required")
    observed = float(value)
    eligible = [action for action in ordered if action <= observed]
    return eligible[-1] if eligible else ordered[0]


def logit(p: float) -> float:
    p = clamp(p, 1e-6, 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def bucket(value: float, cuts: tuple[float, ...]) -> int:
    for index, cut in enumerate(cuts):
        if value < cut:
            return index
    return len(cuts)


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item) for item in parse_csv(value)]


def parse_profile_counts(value: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in parse_csv(value):
        if ":" not in item:
            raise ValueError("Shock profile counts must use name:count entries.")
        profile, count_text = item.split(":", 1)
        profile = profile.strip()
        if profile not in {"none", "medium", "high"}:
            raise ValueError(f"Invalid shock profile: {profile}. Valid profiles: none, medium, high.")
        count = int(count_text.strip())
        if count < 0:
            raise ValueError("Shock profile counts cannot be negative.")
        counts[profile] = count
    return counts


def expand_shock_profiles(profile_counts: dict[str, int]) -> list[str]:
    profiles: list[str] = []
    for profile in ("none", "medium", "high"):
        profiles.extend([profile] * profile_counts.get(profile, 0))
    if not profiles:
        raise ValueError("At least one borrower shock profile is required.")
    return profiles


def parse_float_pair(value: str, label: str) -> tuple[float, float]:
    parts = parse_float_csv(value)
    if len(parts) != 2:
        raise ValueError(f"{label} must contain exactly two comma-separated numbers.")
    return parts[0], parts[1]


def scheduled_timeout_range(
    current_day: int,
    base_low: int,
    base_high: int,
    demand_schedule: list[tuple[int, float]] | None = None,
) -> tuple[int, int]:
    multiplier = 1.0
    if demand_schedule:
        for threshold_day, scheduled_multiplier in sorted(demand_schedule, key=lambda item: item[0]):
            if current_day >= threshold_day:
                multiplier = scheduled_multiplier
            else:
                break
    low = max(1, int(round(base_low * multiplier)))
    high = max(low, int(round(base_high * multiplier)))
    return low, high


def scheduled_value_range(
    current_day: int,
    base_range: tuple[float, float],
    schedule: list[tuple[int, tuple[float, float]]] | None = None,
) -> tuple[float, float]:
    current_range = base_range
    if schedule:
        for threshold_day, scheduled_range in sorted(schedule, key=lambda item: item[0]):
            if current_day >= threshold_day:
                current_range = scheduled_range
            else:
                break
    low, high = current_range
    if high < low:
        low, high = high, low
    return float(low), float(high)


_RANDWIN_COUNTER = [0]


def _next_randwin_id() -> int:
    _RANDWIN_COUNTER[0] += 1
    return _RANDWIN_COUNTER[0]


def validate_strategy_list(kind: str, values: list[str], valid_values: set[str]) -> None:
    invalid_values = sorted(
        value
        for value in set(values)
        if value not in valid_values and not (kind == "APR strategies" and (value.startswith("fixed_") or value.startswith("randwin_") or value.startswith("randhold_") or value.startswith("rf_ratepick_")))
    )
    if invalid_values:
        valid_display = ", ".join(sorted(valid_values))
        invalid_display = ", ".join(invalid_values)
        raise ValueError(f"Invalid {kind}: {invalid_display}. Valid values: {valid_display}")


def expand_or_validate(values: list[Any], count: int, label: str) -> list[Any]:
    if len(values) == 1 and count > 1:
        return values * count
    if len(values) != count:
        raise ValueError(f"{label} must contain either 1 value or {count} comma-separated values.")
    return values


def default_financier_name(apr_strategy: str, wholesaler_policy: str, index: int) -> str:
    return f"Fin_{index}_{apr_strategy}_apr_{wholesaler_policy}_wholesaler"


def safe_annualized_roi_pct(profit: float, principal: float, duration: int) -> float:
    if principal <= 0:
        return 0.0
    gross_return = 1.0 + profit / principal
    if gross_return <= 0:
        return -100.0
    exponent = 365.0 / max(1, duration)
    log_value = math.log(gross_return) * exponent
    if log_value > 700:
        return float("inf")
    return (math.exp(log_value) - 1.0) * 100.0


def state_key(state: tuple[int, ...]) -> str:
    return "|".join(str(part) for part in state)


def parse_state_key(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split("|"))


@dataclass
class Financier:
    name: str
    wallet: float
    capital: float
    initial_capital: float
    prev_capital: float
    prev_utilization: float=0
    previous_raw_return: float=0
    prev_net_profit: float = 0.0
    base_apr: float = cfg.APR_MIN
    apr_strategy: str = "rl"
    wholesaler_policy: str = "rl"
    penalty_pct: float = 3.0
    min_apr: float = cfg.APR_MIN
    max_apr: float = cfg.APR_MAX
    min_offer_apr: float = cfg.APR_MIN
    max_offer_apr: float = cfg.APR_MAX
    target_utilization: float = 0.70
    utilization_quadratic_weight: float = 12.0
    cash_pressure_weight: float = 10.0
    target_return_on_capital: float = 0.0
    apr_learning_weight: float = 300.0
    max_apr_step: float = 2.0
    egt_alpha: float = 0.3
    egt_eta: float = 200.0
    score: float = 0.5
    pi_bar: float = 0.0
    prev_payoff: float = 0.0
    latest_apr_rl_reward: float = 0.0
    prev_capital_for_reward: float = 0.0
    prev_loan_count_for_reward: int = 0
    utilization: float = 0.0
    last_offered_apr: float = 0.0
    last_risk_premium: float = 0.0
    last_borrower_score: float = 0.5
    last_score_apr_adjustment: float = 0.0
    loans: list["Loan"] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    borrower_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    pure_rl_apr_actions: tuple[float, ...] = cfg.APR_ACTIONS
    pure_rl_q: dict[tuple[int, ...], dict[float, float]] = field(default_factory=dict)
    pure_rl_visit_counts: dict[tuple[int, ...], dict[float, int]] = field(default_factory=dict)
    last_pure_rl_state_action: tuple[tuple[int, ...], float] | None = None
    # "pure_ucb1"-only state. Fully separate tables from pure_rl_q /
    # pure_rl_visit_counts above -- a Financier only ever runs ONE
    # apr_strategy for its whole life, so reusing last_pure_rl_state_action
    # (just above) to carry today's (state, action) into issue_loan() is safe
    # for pure_ucb1 too; no separate "last" field is needed.
    pure_ucb1_q: dict[tuple[int, ...], dict[float, float]] = field(default_factory=dict)
    pure_ucb1_visit_counts: dict[tuple[int, ...], dict[float, int]] = field(default_factory=dict)

    # "pure_rl_smooth"-only state (ADDED 2026-10-27). Fully separate from
    # everything above -- a flat dict keyed by curve INDEX (int), not by
    # utilization state, since the curve itself already varies continuously
    # with utilization (see Financier.apr_from_smooth_curve). A Financier
    # only ever runs one apr_strategy for its whole life, so this never
    # collides with pure_rl_q/pure_ucb1_q on the same instance.
    pure_rl_smooth_curves: tuple[tuple[float, float], ...] = cfg.APR_SMOOTH_CURVES
    pure_rl_smooth_q: dict[int, float] = field(default_factory=dict)
    pure_rl_smooth_visit_counts: dict[int, int] = field(default_factory=dict)
    last_pure_rl_smooth_action: int | None = None

    # Experimental one-state learner. One APR is held for each configured
    # block and updated from the block's capital change only.
    rl5_q: dict[float, float] = field(default_factory=dict)
    rl5_visit_counts: dict[float, int] = field(default_factory=dict)
    rl5_current_action: float = cfg.RL50_INITIAL_APR
    rl5_block_start_day: int = 0
    rl5_block_start_capital: float | None = None
    rl5_update_count: int = 0
    rl5_last_reward: float = 0.0

    # Realised-loan cohort learner. It selects one base APR for each decision
    # period, tags every issued loan with that action, and updates actions only
    # from loans issued under that action that have since closed.
    cohort10_q: dict[float, float] = field(default_factory=dict)
    cohort10_visit_counts: dict[float, int] = field(default_factory=dict)
    cohort10_current_action: float = cfg.COHORT10_INITIAL_APR
    cohort10_decision_count: int = 0
    cohort10_update_count: int = 0
    cohort10_pending_net: dict[float, float] = field(default_factory=dict)
    cohort10_pending_principal: dict[float, float] = field(default_factory=dict)
    cohort10_pending_loans: dict[float, int] = field(default_factory=dict)
    cohort10_pending_return_sum: dict[float, float] = field(default_factory=dict)
    cohort10_pending_returns: dict[float, list[float]] = field(default_factory=dict)
    cohort10_closed_loan_counts: dict[float, int] = field(default_factory=dict)
    cohort10_open_loan_counts: dict[float, int] = field(default_factory=dict)
    cohort10_eligible_actions: set[float] = field(default_factory=set)
    cohort10_probe_active: bool = False
    cohort10_probe_issued: int = 0
    cohort10_last_rewards: dict[float, float] = field(default_factory=dict)
    cohort10_block_loans: int = 0   # loans issued under the current action since the last decision
    cohort10_explore_order: list = field(default_factory=list)   # order of the forced initial exploration
    cohort10_search_active: bool = False          # "ladder" exploration still running
    cold_cap: float = 0.0                         # ADDED 2026-11-07: utilisation limit until the first loan closes (0 = none)
    q_window_days: float = 0.0                    # ADDED 2026-11-07: >0 = Q is the mean profit of loans closed in the last q_window_days days (cautious10 only); 0 = last COHORT5_RECENCY_WINDOW loans
    cohort10_close_day: int = 0
    cohort10_now: float = 0.0                     # ADDED 2026-11-07: current day at the decision (set by cohort10_update_process)
    acc_down: bool = False                        # ADDED 2026-11-09 (user): Recency AccDown: step one APR down when the 30-day acceptance of the quoted APR is below COHORT5_ACCDOWN_MIN_ACCEPT but its 30-day mean profit (Q) is positive
    q_default: bool = False                       # ADDED 2026-11-08 (cautious10_def): Q = share of closed loans that defaulted (lower is better)
    last_close_defaulted: bool = False
    up_stepped: bool = False                      # ADDED 2026-11-07 (cautious10): already stepped up since the last 2-day decision
    reexplore: bool = False                       # ADDED 2026-11-07 (cautious10): explore again with the ladder when every recorded Q is <= 0
    reexploring: bool = False
    reexplore_epoch: int = 0                      # counts the re-explorations; loans carry the round they were issued in
    reexplore_new_closed: int = 0                 # loans issued in the current re-exploration that have closed
    reexplore_base: int = 0                       # closed loans when the current re-exploration started
    reexplore_ended_closed: int = 0               # closed loans when the last exploration ended
    cold_rate_cap: float = 0.0                    # ADDED 2026-11-07: most principal (share of capital) that may be out at one APR until the first loan closes (0 = none)
    cold_open_principal: dict = field(default_factory=dict)   # principal issued per APR (used only until the first loan closes)
    cautious: bool = False                       # ADDED 2026-11-07: new lender rl_cohort_recency_cautious (runs as Recency RL plus the cautious cold start)
    cohort10_block_capped: bool = False          # ADDED 2026-11-07: a won bid was blocked by the cold-start utilisation cap in this interval (counts as price accepted)
    cohort10_ladder_loans: int = 0               # ADDED 2026-11-07: loans won while the ladder ran (used by the down-only ladder)
    cohort10_search_idx: int = 0                  # index (in the sorted APR grid) of the APR being tested
    cohort10_search_acc: set = field(default_factory=set)   # grid indices that won loans
    cohort10_search_rej: set = field(default_factory=set)   # grid indices that won no loans
    cohort10_zeroed: set = field(default_factory=set)       # APRs already given reward 0 by the ladder
    cohort10_search_path: list = field(default_factory=list)  # (day, APR tested, accepted?) for each ladder step

    borrower_egt_state: dict[str, dict[str, float]] = field(
        default_factory=lambda: defaultdict(lambda: {"score": 0.5, "pi_bar": 0.0, "n": 0.0})
    )
    borrower_premium_actions: tuple[float, ...] = cfg.BORROWER_PREMIUM_ACTIONS
    borrower_premium_q: dict[tuple[int, ...], dict[float, float]] = field(default_factory=dict)
    # Separate two-day screening learner: Q is keyed only by wholesaler name
    # and premium action.  It deliberately has no utilisation/default state.
    borrower_wholesaler_q: dict[str, dict[float, float]] = field(default_factory=dict)
    borrower_wholesaler_visit_counts: dict[str, dict[float, int]] = field(default_factory=dict)
    borrower_wholesaler_pending_rewards: dict[str, dict[float, list[float]]] = field(default_factory=dict)
    borrower_wholesaler_last_update_day: int = 0
    borrower_current_risk_premium: dict[str, float] = field(default_factory=dict)
    borrower_min_risk_premium: float = cfg.BORROWER_PREMIUM_MIN
    borrower_max_risk_premium: float = cfg.BORROWER_PREMIUM_MAX
    borrower_premium_default_loss_weight: float = 1.0

    # "rl_smooth"-only state (ADDED 2026-10-27). Flat dict keyed by curve
    # index (int), fully separate from borrower_premium_q above -- no
    # borrower-profitability state/bucket at all; the curve itself is
    # evaluated continuously against each borrower's shared completed-loan
    # profit ratio across all financiers.
    borrower_smooth_curves: tuple[tuple[float, float], ...] = cfg.BORROWER_SMOOTH_PREMIUM_CURVES
    borrower_smooth_q: dict[int, float] = field(default_factory=dict)
    borrower_smooth_visit_counts: dict[int, int] = field(default_factory=dict)

    # Learning parameters come from design_config.py so direct simulator calls
    # and every retained stage use the same design.
    apr_alpha: float = cfg.APR_ALPHA
    apr_gamma: float = cfg.APR_GAMMA
    apr_epsilon: float = cfg.APR_EPSILON_INITIAL
    apr_epsilon_min: float = cfg.APR_EPSILON_MIN
    apr_epsilon_decay: float = cfg.APR_EPSILON_CALENDAR_DECAY
    apr_epsilon_decay_mode: str = cfg.APR_EPSILON_DECAY_MODE
    apr_epsilon_target_updates: int = cfg.APR_EPSILON_TARGET_UPDATES
    apr_q_update_count: int = 0
    apr_training_end_day: int | None = None
    apr_freeze_after_updates: int | None = None
    apr_training_complete_day: int | None = None

    borrower_alpha: float = cfg.BORROWER_ALPHA
    borrower_gamma: float = cfg.BORROWER_GAMMA
    borrower_epsilon: float = cfg.BORROWER_EPSILON_INITIAL
    borrower_epsilon_min: float = cfg.BORROWER_EPSILON_MIN
    borrower_epsilon_decay: float = cfg.BORROWER_EPSILON_CALENDAR_DECAY
    borrower_epsilon_decay_mode: str = cfg.BORROWER_EPSILON_DECAY_MODE
    borrower_epsilon_target_updates: int = cfg.BORROWER_EPSILON_TARGET_UPDATES
    borrower_q_update_count: int = 0
    borrower_accepted_loan_reward: float = 0.0
    borrower_utilization_reward_weight: float = 0.0
    borrower_capital_growth_reward_weight: float = 0.0
    borrower_overpricing_penalty_weight: float = 0.0
    borrower_default_penalty: float = 1.0
    borrower_delay_penalty_weight: float = 0.25

    def quote_apr(self, borrower_score: float) -> float:
        """Return the base APR clamped to the allowed offered APR range."""
        return clamp(self.base_apr, self.min_offer_apr, self.max_offer_apr)

    def utilization_based_apr(self, utilization: float) -> float:
        utilization = clamp(utilization, 0.0, 1.0)

        apr = self.min_apr + (self.max_apr - self.min_apr) * (utilization**2)

        return clamp(apr, self.min_apr, self.max_apr)


    # =========================================================================
    # TABULAR APR LEARNER
    # =========================================================================
    # Algorithm: Latest-reward state-conditional action values (alpha=1)
    # State Space: 1D Discrete (Utilization bucket) -> 3 states total
    # Action Space: Discrete absolute APR choices
    # Exploration: Epsilon-greedy with experience-based decay
    # Initialization: Action values initialized to 0.0
    # Reward: Soft-normalised projected return at issue and realised net return
    # =========================================================================
    def apr_rl_state(self, perf: dict[str, float], wallet_ratio: float) -> tuple[int, ...]:
        # CHANGED 2026-10-27: cuts now come from design_config.py
        # (cfg.APR_UTILIZATION_BUCKET_CUTS) instead of a hardcoded
        # (0.333, 0.667) -- set to () there to collapse to one state.
        utilization_state = bucket(perf["utilization"], cfg.APR_UTILIZATION_BUCKET_CUTS)
        return (utilization_state,)

    def util_avg_window(self, current_day: float, days: float | None = None) -> float:
        """Mean daily utilisation over [current_day - days, current_day); falls back to the current
        utilisation when there is no history yet. days defaults to _UTIL_AVG_DAYS (30); 0 = current."""
        n = _UTIL_AVG_DAYS if days is None else days
        if n <= 0:
            return float(self.utilization)
        hist = self.__dict__.get("_util_hist")
        vals = [u for d, u in hist if current_day - n <= d < current_day] if hist else []
        return (sum(vals) / len(vals)) if vals else float(self.utilization)

    def apr_ucb1_state_util_netprofit(
        self,
        perf: dict[str, float],
        current_day: int,
    ) -> tuple[int, int]:
        """UCB1 state (CHANGED 2026-11-15 per chat: "include only util avg and profitability as
        features", then "make it in interval of 0.1"): utilisation bin x net-profit bin
        = 3 x 31 = 93 states (0.1-point profit grid, loss side binned, coarse bins above 2.5%).

        - Utilisation bins as before (0-33.33%, >33.33-66.67%, >66.67-100%) but on the 30-day AVERAGE
          utilisation (util_avg_window; UTIL_AVG_DAYS=0 restores current utilisation).
        - Net profit ratio = total profit / total principal over loans CLOSED in the trailing 30
          days (_NET_PROFIT_DAYS), defaults included (profit = interest + penalty - unpaid principal). Bins: 0 -> below
          -0.2%; k = 1..27 -> 0.1-point bins from -0.2% up to 2.5% ([-0.2,-0.1%), [-0.1,0%),
          [0,0.1%), ...); then the coarse tail 28 -> [2.5,5%), 29 -> [5,10%), 30 -> 10% and above
          (see net_profit_bin; an empty window has ratio 0 -> the [0,0.1%) bin). NOTE: simulated
          profit runs about -0.3% to +0.35%, so only bins 0..6 are ever visited in the current
          design; the coarse tail matters in the high-margin sweeps.
        """
        look = _NET_PROFIT_DAYS
        utilization = min(1.0, max(0.0, self.util_avg_window(current_day)))
        util_idx = 0 if utilization <= 1.0 / 3.0 else (1 if utilization <= 2.0 / 3.0 else 2)
        if _TENOR_STATE:
            _own = [ln for ln in self.loans if getattr(ln, "tenor_days", None)]
            _recent = [ln for ln in _own if current_day - look <= ln.start_day < current_day]
            _pool = _recent or _own
            _avg = (sum(float(ln.tenor_days) for ln in _pool) / len(_pool)) if _pool else 0.0
            util_idx = sum(1 for _edge in _TENOR_EDGES if _avg >= _edge)      # tenor bin replaces the utilisation bin
        total_principal = 0.0
        total_profit = 0.0
        for ln in self.loans:
            if (getattr(ln, "closed", False) and ln.closed_day is not None
                    and current_day - look <= ln.closed_day < current_day and ln.principal):
                loss = max(0.0, ln.principal - ln.total_principal_paid)
                _p = float(ln.total_interest_paid + ln.total_penalty_paid - loss)
                total_profit += min(_p, 0.0) if _NET_LOSS_STATE else _p     # net loss state: losses only, profits left out
                total_principal += float(ln.principal)
        net_ratio = (total_profit / total_principal) if total_principal > 0 else 0.0
        profit_idx = net_profit_bin(net_ratio)
        return (util_idx, profit_idx)

    def effective_apr_epsilon(self, current_day: int) -> float:
        if self.apr_training_end_day is not None and current_day > self.apr_training_end_day:
            return 0.0
        if (
            self.apr_freeze_after_updates is not None
            and self.apr_q_update_count >= self.apr_freeze_after_updates
        ):
            return 0.0
        if self.apr_epsilon_decay_mode == "updates":
            if self.apr_epsilon_target_updates <= 0:
                return self.apr_epsilon_min
            if self.apr_epsilon <= 0.0 or self.apr_epsilon_min <= 0.0:
                raise ValueError("APR epsilon values must be positive for update-based decay")
            progress = min(1.0, max(0.0, self.apr_q_update_count / self.apr_epsilon_target_updates))
            epsilon = self.apr_epsilon * ((self.apr_epsilon_min / self.apr_epsilon) ** progress)
            return max(self.apr_epsilon_min, epsilon)
        if self.apr_epsilon_decay_mode != "calendar":
            raise ValueError(
                f"Unknown APR epsilon decay mode {self.apr_epsilon_decay_mode!r}; "
                "expected 'updates' or 'calendar'"
            )
        years_elapsed = max(0.0, current_day / 365.0)
        return max(self.apr_epsilon_min, self.apr_epsilon * (self.apr_epsilon_decay**years_elapsed))


    def effective_rl5_epsilon(self) -> float:
        if cfg.RL50_EPSILON_TARGET_UPDATES <= 0:
            return cfg.RL50_EPSILON_MIN
        progress = min(1.0, self.rl5_update_count / cfg.RL50_EPSILON_TARGET_UPDATES)
        epsilon = cfg.RL50_EPSILON_INITIAL * (
            (cfg.RL50_EPSILON_MIN / cfg.RL50_EPSILON_INITIAL) ** progress
        )
        return max(cfg.RL50_EPSILON_MIN, epsilon)


    def update_rl5_capital_policy(self, current_day: float, close_block: bool = False) -> float:
        """Update one action from periodic capital growth and return the held APR."""
        actions = cfg.RL50_APR_ACTIONS
        if not actions:
            raise ValueError("RL50_APR_ACTIONS must contain at least one APR")
        if self.rl5_block_start_capital is None:
            self.rl5_q = {float(action): 0.0 for action in actions}
            self.rl5_visit_counts = {float(action): 0 for action in actions}
            self.rl5_current_action = float(cfg.RL50_INITIAL_APR)
            if self.rl5_current_action not in self.rl5_q:
                raise ValueError("RL50_INITIAL_APR must be present in RL50_APR_ACTIONS")
            self.rl5_block_start_day = int(current_day)
            self.rl5_block_start_capital = float(self.capital)
            return self.rl5_current_action

        elapsed = float(current_day) - self.rl5_block_start_day
        if not close_block or elapsed < cfg.RL50_UPDATE_INTERVAL_DAYS:
            return self.rl5_current_action

        action = self.rl5_current_action
        reward = (self.capital - self.rl5_block_start_capital) / max(1.0, self.initial_capital)
        old_q = self.rl5_q[action]
        self.rl5_q[action] = old_q + cfg.RL50_ALPHA * (reward - old_q)
        self.rl5_visit_counts[action] += 1
        self.rl5_update_count += 1
        self.rl5_last_reward = reward

        epsilon = self.effective_rl5_epsilon()
        if cfg.RL50_FORCE_INITIAL_EXPLORATION and self.rl5_update_count < len(actions):
            # Start at actions[0], then test every remaining APR once before
            # ordinary epsilon-greedy selection begins.
            next_action = float(actions[self.rl5_update_count])
        elif random.random() < epsilon:
            next_action = float(random.choice(actions))
        else:
            best_q = max(self.rl5_q.values())
            next_action = min(action for action, value in self.rl5_q.items() if value == best_q)

        self.rl5_current_action = next_action
        self.rl5_block_start_day = int(current_day)
        self.rl5_block_start_capital = float(self.capital)
        return self.rl5_current_action

    def _cohort_actions(self) -> tuple:
        """The learner's action labels: the APR grid, or (curve learner) each line's intercept a of APR = a + b x utilisation."""
        if self.apr_strategy == CURVE_STRATEGY:
            return tuple(float(a) for a, _ in cfg.COHORT_MEAN_CURVES)
        if self.__dict__.get("q_default"):
            # ADDED 2026-11-09 (user): Cautious10Def uses its own APR grid with a 1-point step (COHORT5_DEF_APR_STEP); the other lenders keep COHORT5_APR_STEP
            _st = float(getattr(cfg, "COHORT5_DEF_APR_STEP", cfg.COHORT5_APR_STEP))
            return tuple(round(cfg.COHORT5_APR_MIN + k * _st, 6) for k in range(int((cfg.COHORT5_APR_TOP - cfg.COHORT5_APR_MIN) / _st + 1e-9) + 1))
        if self.__dict__.get("acc_down") and getattr(cfg, "COHORT5_ACCDOWN_APR_STEP", None):
            # ADDED 2026-11-09 (user): Recency AccDown uses its own APR grid with a 1-point step (COHORT5_ACCDOWN_APR_STEP); Recency itself keeps COHORT5_APR_STEP
            _sa = float(cfg.COHORT5_ACCDOWN_APR_STEP)
            return tuple(round(cfg.COHORT5_APR_MIN + k * _sa, 6) for k in range(int((cfg.COHORT5_APR_TOP - cfg.COHORT5_APR_MIN) / _sa + 1e-9) + 1))
        return tuple(float(action) for action in cfg.COHORT10_APR_ACTIONS)

    def curve_apr(self, label: float, utilization: float) -> float:
        """APR quoted by the curve `label` (its intercept) at the given utilisation (0-1)."""
        for a, b in cfg.COHORT_MEAN_CURVES:
            if float(a) == float(label):
                return float(a) + float(b) * clamp(utilization, 0.0, 1.0)
        raise ValueError(f"Unknown curve {label:g}")

    def initialize_cohort10_policy(self) -> None:
        actions = self._cohort_actions()
        if not actions:
            raise ValueError("COHORT10_APR_ACTIONS must contain at least one APR")
        if not self.cohort10_q:
            self.cohort10_q = {action: 0.0 for action in actions}
            self.cohort10_visit_counts = {action: 0 for action in actions}
            self.cohort10_pending_net = {action: 0.0 for action in actions}
            self.cohort10_pending_principal = {action: 0.0 for action in actions}
            self.cohort10_pending_loans = {action: 0 for action in actions}
            self.cohort10_pending_return_sum = {action: 0.0 for action in actions}
            self.cohort10_pending_returns = {action: [] for action in actions}
            self.cohort10_closed_loan_counts = {action: 0 for action in actions}
            self.cohort10_open_loan_counts = {action: 0 for action in actions}
            self.cohort10_recent = {action: [] for action in actions}      # last closed-loan profits per action (window-mean learners)
            self.cohort10_explore_order = [float(x) for x in actions]
            if cold_start_mode(self) == "random":
                self.cohort10_current_action = float(min(actions))      # replaced by a random APR at the first decision
            elif self.apr_strategy in (LADDER_ONLY_STRATEGY, *DELAYED_UCB_STRATEGIES) or getattr(cfg, "COHORT5_EXPLORATION", "sweep") == "ladder" or cold_start_mode(self) == "ladder":
                grid = sorted(actions)
                self.cohort10_search_active = True
                self.cohort10_search_idx = (len(grid) - 1) // 2          # default: the middle of the grid
                start_apr = getattr(cfg, "COHORT5_LADDER_START_APR", None)
                if start_apr is not None and float(start_apr) in grid:   # or the APR named in design_config
                    self.cohort10_search_idx = grid.index(float(start_apr))
                if self.q_default and getattr(cfg, "COHORT5_DEF_SWEEP", True):
                    self.cohort10_search_idx = 0      # ADDED 2026-11-08 (cautious10_def): the sweep starts at the lowest rate (3%)
                elif self.q_default and getattr(cfg, "COHORT5_DEF_LADDER_START_APR", None) is not None and float(cfg.COHORT5_DEF_LADDER_START_APR) in grid:
                    self.cohort10_search_idx = grid.index(float(cfg.COHORT5_DEF_LADDER_START_APR))      # ADDED 2026-11-09 (user): Cautious10Def ladder start (3% = lowest, up when a bid wins, down when it fails)
                self.cohort10_current_action = grid[self.cohort10_search_idx]
            elif getattr(cfg, "COHORT5_RANDOM_START", False):
                random.shuffle(self.cohort10_explore_order)
                self.cohort10_current_action = self.cohort10_explore_order[0]
            else:
                self.cohort10_current_action = float(cfg.COHORT10_INITIAL_APR)
            if self.cohort10_current_action not in self.cohort10_q:
                raise ValueError("COHORT10_INITIAL_APR must be present in COHORT10_APR_ACTIONS")

    def effective_cohort10_epsilon(self) -> float:
        if self.__dict__.get("_event_decision"):
            return 0.0          # ADDED 2026-11-07: no random tries when the APR is re-chosen at a loan closing
        if cfg.COHORT10_EPSILON_TARGET_DECISIONS <= 0:
            return cfg.COHORT10_EPSILON_MIN
        progress = min(
            1.0,
            self.cohort10_decision_count / cfg.COHORT10_EPSILON_TARGET_DECISIONS,
        )
        epsilon = cfg.COHORT10_EPSILON_INITIAL * (
            (cfg.COHORT10_EPSILON_MIN / cfg.COHORT10_EPSILON_INITIAL) ** progress
        )
        return max(cfg.COHORT10_EPSILON_MIN, epsilon)

    # --- 3-utilisation-state CohortMean (UTIL3_STRATEGY), ADDED 2026-11-04 ---------------------------------------------
    # One set of cohort tables per state; the tables of the state that is "loaded" sit in the usual cohort10_* attributes.
    # The decision state is chosen every decision period from the utilisation then; every loan is credited to the state it
    # was issued in. One shared ladder runs first (in state 0's tables, which a mean learner never writes during the ladder);
    # afterwards every state starts at the ladder's APR and learns on its own.
    def _u3_fresh_tables(self) -> dict:
        actions = tuple(float(a) for a in cfg.COHORT10_APR_ACTIONS)
        return {
            "cohort10_q": {a: 0.0 for a in actions}, "cohort10_visit_counts": {a: 0 for a in actions},
            "cohort10_pending_net": {a: 0.0 for a in actions}, "cohort10_pending_principal": {a: 0.0 for a in actions},
            "cohort10_pending_loans": {a: 0 for a in actions}, "cohort10_pending_return_sum": {a: 0.0 for a in actions},
            "cohort10_pending_returns": {a: [] for a in actions}, "cohort10_closed_loan_counts": {a: 0 for a in actions},
            "cohort10_open_loan_counts": {a: 0 for a in actions}, "cohort10_last_rewards": {},
            "cohort10_recent": {a: [] for a in actions},
        }

    def _u3_ensure(self) -> dict:
        if "_u3" not in self.__dict__:
            self.initialize_cohort10_policy()
            self._u3 = {"loaded": 0, "active": 0, "store": {}, "held": {}, "seed": None}
        return self._u3

    def _u3_n_states(self) -> int:
        return len(cfg.COHORT_MEAN_UTIL_EDGES) + 1

    def _u3_load_tables(self, state: int) -> None:
        u3 = self._u3_ensure()
        if u3["loaded"] == state:
            return
        u3["store"][u3["loaded"]] = {name: getattr(self, name) for name in _U3_TABLES}
        tables = u3["store"].pop(state, None) or self._u3_fresh_tables()
        for name, value in tables.items():
            setattr(self, name, value)
        u3["loaded"] = state

    def _u3_state_now(self) -> int:
        utilization = 1.0 - self.wallet / max(1.0, self.capital)
        return sum(1 for edge in cfg.COHORT_MEAN_UTIL_EDGES if utilization >= edge)

    def _u3_grid(self, state: int) -> list:
        """APRs this state may quote (COHORT_MEAN_UTIL_APR_RANGES), taken from the usual APR grid."""
        full = sorted(float(a) for a in cfg.COHORT10_APR_ACTIONS)
        ranges = getattr(cfg, "COHORT_MEAN_UTIL_APR_RANGES", None)
        if not ranges:
            return full
        lo, hi = ranges[min(state, len(ranges) - 1)]
        return [a for a in full if lo <= a <= hi] or full

    def _u3_select(self, state: int) -> None:
        """Make `state` the decision state: its tables are loaded and its held APR becomes the quoted APR."""
        u3 = self._u3_ensure()
        if u3["seed"] is None:
            u3["seed"] = self.cohort10_current_action          # the ladder's result
        u3["held"][u3["active"]] = self.cohort10_current_action
        self._u3_load_tables(state)
        held = u3["held"].get(state)
        if held is None:                                    # first visit: start at the ladder APR, moved into the state's grid
            grid = self._u3_grid(state)
            held = min(grid, key=lambda a: (abs(a - u3["seed"]), a))
        self.cohort10_current_action = held
        u3["active"] = state

    def _u3_apply_all(self) -> None:
        u3 = self._u3_ensure()
        loaded = u3["loaded"]
        for state in range(self._u3_n_states()):
            self._u3_load_tables(state)
            self.apply_cohort10_pending_updates()
        self._u3_load_tables(loaded)

    def u3_export(self) -> dict:
        if self.apr_strategy != UTIL3_STRATEGY or "_u3" not in self.__dict__:
            return {}
        u3 = self._u3
        out = {}
        for state in range(self._u3_n_states()):
            tables = ({name: getattr(self, name) for name in _U3_TABLES}
                      if state == u3["loaded"] else u3["store"].get(state) or self._u3_fresh_tables())
            held = self.cohort10_current_action if state == u3["active"] else u3["held"].get(state)
            out[str(state)] = {
                "held_apr": held,
                "q": {f"{a:g}": (None if tables["cohort10_closed_loan_counts"].get(a, 0) == 0 else v)
                      for a, v in tables["cohort10_q"].items()},
                "closed_loans": {f"{a:g}": c for a, c in tables["cohort10_closed_loan_counts"].items()},
            }
        return out

    def record_cohort10_outcome(self, action, net_profit, principal, state=None) -> None:
        if self.apr_strategy == UTIL3_STRATEGY and state is not None:
            u3 = self._u3_ensure()
            loaded = u3["loaded"]
            self._u3_load_tables(int(state))
            self._record_cohort10_outcome_core(action, net_profit, principal)
            self._u3_load_tables(loaded)
            return
        self._record_cohort10_outcome_core(action, net_profit, principal)

    def _record_cohort10_outcome_core(
        self,
        action: float | None,
        net_profit: float,
        principal: float,
    ) -> None:
        """Queue one closed loan for its issue-time APR action."""
        if self.apr_strategy == LADDER_ONLY_STRATEGY or action is None or principal <= 0.0:
            return
        self.initialize_cohort10_policy()
        action = float(action)
        if action not in self.cohort10_q:
            raise ValueError(f"Unknown cohort APR action {action:g}")
        self.cohort10_pending_net[action] += float(net_profit)
        self.cohort10_pending_principal[action] += float(principal)
        self.cohort10_pending_loans[action] += 1
        if self.apr_strategy in LOAN_RETURN_COHORT_STRATEGIES:
            loan_return = float(net_profit) / float(principal)
            if self.apr_strategy in MEAN_COHORT_STRATEGIES:
                self.cohort10_pending_return_sum[action] += float(net_profit)
                if self.apr_strategy in WINDOW_MEAN_STRATEGIES:
                    self.cohort10_pending_returns[action].append(float(net_profit))
            elif self.apr_strategy == DELAYED_UCB_STRATEGY:
                self.cohort10_pending_return_sum[action] += float(net_profit)
            elif self.apr_strategy in ("rl_cohort_recency_loan_return", DELAYED_UCB_RECENCY_STRATEGY):
                # Direct recency learner uses realised rupee profit, matching
                # Cohort5's reward units while retaining an EMA update.
                self.cohort10_pending_returns[action].append((1.0 if self.last_close_defaulted else 0.0) if (self.q_default and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) != "recency_zones") else float(net_profit))   # cautious10_def: 1 = defaulted, 0 = repaid
                if self.q_window_days > 0.0:
                    self.__dict__.setdefault("_cohort10_pending_days", {}).setdefault(action, []).append(self.cohort10_close_day)
            else:
                self.cohort10_pending_returns[action].append(loan_return)
        if self.apr_strategy in DELAYED_UCB_STRATEGIES:
            if self.cohort10_open_loan_counts[action] <= 0:
                raise ValueError(f"Closed loan at {action:g}% has no matching pending issue")
            self.cohort10_open_loan_counts[action] -= 1

    def apply_cohort10_pending_updates(self) -> int:
        """Update each APR represented among newly closed loans."""
        if self.apr_strategy == LADDER_ONLY_STRATEGY:
            return 0
        self.initialize_cohort10_policy()
        applied = 0
        for action in self._cohort_actions():
            action = float(action)
            principal = self.cohort10_pending_principal[action]
            if principal <= 0.0:
                continue
            old_q = self.cohort10_q[action]
            if self.apr_strategy in (*MEAN_COHORT_STRATEGIES, DELAYED_UCB_STRATEGY):
                count = self.cohort10_closed_loan_counts[action] + self.cohort10_pending_loans[action]
                self.cohort10_closed_loan_counts[action] = count
                reward = self.cohort10_pending_return_sum[action] / self.cohort10_pending_loans[action]
                self.cohort10_q[action] = (
                    old_q * (count - self.cohort10_pending_loans[action])
                    + self.cohort10_pending_return_sum[action]
                ) / count
                window = int(getattr(cfg, "COHORT_MEAN_WINDOW", 0))
                if window > 0 and self.apr_strategy in WINDOW_MEAN_STRATEGIES:
                    # ADDED 2026-11-04: Q = plain mean of the last `window` closed loans' profit at this action
                    buf = self.cohort10_recent[action]
                    buf.extend(self.cohort10_pending_returns[action])
                    del buf[:-window]
                    self.cohort10_q[action] = sum(buf) / len(buf)
            elif self.apr_strategy in ("rl_cohort_recency_loan_return", DELAYED_UCB_RECENCY_STRATEGY):
                alpha = float(cfg.COHORT5_RECENCY_ALPHA)
                if not 0.0 < alpha <= 1.0:
                    raise ValueError("COHORT5_RECENCY_ALPHA must be in (0, 1]")
                count = self.cohort10_closed_loan_counts[action]
                if (self.apr_strategy in ("rl_cohort_recency_loan_return", DELAYED_UCB_RECENCY_STRATEGY)   # UCB-recency joined 2026-11-04
                        and str(getattr(cfg, "COHORT5_RECENCY_MODE", "ema")) == "window_mean"):
                    # ADDED 2026-11-04: Q = plain mean of the last COHORT5_RECENCY_WINDOW closed loans' profit at this APR
                    window = int(cfg.COHORT5_RECENCY_WINDOW)
                    if window < 1:
                        raise ValueError("COHORT5_RECENCY_WINDOW must be at least 1")
                    recent = self.__dict__.setdefault("_cohort10_recent", {a: [] for a in self.cohort10_q})
                    buf = recent[action]
                    buf.extend(self.cohort10_pending_returns[action])
                    del buf[:-window]
                    if self.q_default:
                        # ADDED 2026-11-08 (cautious10_def): whole-history default record per APR [defaulted loans, closed loans] (no time window)
                        _h = self.__dict__.setdefault("_def_hist", {}).setdefault(action, [0.0, 0])
                        _h[0] += float(sum(self.cohort10_pending_returns[action])); _h[1] += len(self.cohort10_pending_returns[action])
                    if self.q_window_days > 0.0:
                        # ADDED 2026-11-07 (cautious10): Q = plain mean profit of the loans closed at this APR in the last q_window_days days
                        tb = self.__dict__.setdefault("_cohort10_recent_t", {a: [] for a in self.cohort10_q})[action]
                        days_new = self.__dict__.get("_cohort10_pending_days", {}).pop(action, [])
                        tb.extend(zip(days_new, self.cohort10_pending_returns[action]))
                        cutoff = self.cohort10_close_day - self.q_window_days
                        tb[:] = [p for p in tb if p[0] >= cutoff]
                        buf[:] = [p[1] for p in tb] or buf[-1:]
                    if getattr(cfg, "COHORT_RECENCY_CHOICE", "") in ("linucb", "linucb_all"):
                        # ADDED 2026-11-05: LinUCB context = lender utilisation when the loan result is recorded (issue-time utilisation is not stored per loan)
                        u_now = 1.0 - self.wallet / max(1.0, self.capital)
                        pairs = self.__dict__.setdefault("_cohort10_pairs", {a: [] for a in self.cohort10_q})[action]
                        pairs.extend((u_now, y) for y in self.cohort10_pending_returns[action])
                        del pairs[:-window]
                    count += len(self.cohort10_pending_returns[action])
                    old_q = sum(buf) / len(buf)
                else:
                    for loan_return in self.cohort10_pending_returns[action]:
                        old_q = loan_return if count == 0 else old_q + alpha * (loan_return - old_q)
                        count += 1
                self.cohort10_q[action] = old_q
                self.cohort10_closed_loan_counts[action] = count
                reward = self.cohort10_pending_returns[action][-1]
            elif getattr(cfg, "COHORT5_Q_MODE", "average_return") == "cumulative_profit":
                # Q = running total of this action's closed-loan profit, as a share of initial capital
                # COHORT5_Q_SCALE "none" = plain rupees; "initial_capital" = divided by the lender's initial capital
                q_scale = 1.0 if str(getattr(cfg, "COHORT5_Q_SCALE", "initial_capital")) == "none" else max(1.0, self.initial_capital)
                reward = self.cohort10_pending_net[action] / q_scale
                self.cohort10_q[action] = old_q + reward
            else:
                reward = self.cohort10_pending_net[action] / principal
                self.cohort10_q[action] = old_q + cfg.COHORT10_ALPHA * (reward - old_q)
            self.cohort10_visit_counts[action] += (
                self.cohort10_pending_loans[action]
                if self.apr_strategy in LOAN_RETURN_COHORT_STRATEGIES else 1
            )
            self.cohort10_update_count += 1
            self.cohort10_last_rewards[action] = reward
            self.latest_apr_rl_reward = reward
            self.cohort10_pending_net[action] = 0.0
            self.cohort10_pending_principal[action] = 0.0
            self.cohort10_pending_loans[action] = 0
            self.cohort10_pending_return_sum[action] = 0.0
            self.cohort10_pending_returns[action].clear()
            applied += 1
        return applied

    def _cohort10_zero(self, action: float, once: bool = False) -> None:
        """Record reward 0 for one APR (it won no loans, or the ladder rules it out)."""
        if once and action in self.cohort10_zeroed:
            return
        self.cohort10_zeroed.add(action)
        if self.apr_strategy in LOAN_RETURN_COHORT_STRATEGIES or self.apr_strategy == LADDER_ONLY_STRATEGY:
            return  # No closed loan: leave its estimate and observation count unchanged.
        if getattr(cfg, "COHORT5_Q_MODE", "average_return") != "cumulative_profit":
            old_q = self.cohort10_q[action]
            self.cohort10_q[action] = old_q + cfg.COHORT10_ALPHA * (0.0 - old_q)
        # cumulative_profit: adding a reward of 0 leaves the running total unchanged
        self.cohort10_visit_counts[action] += 1
        self.cohort10_last_rewards[action] = 0.0

    def _cohort10_ladder_reward(self, action: float, reward: float, once: bool = False) -> None:
        """Give one APR a small reward (the ladder's stand-in for a closed-loan result)."""
        if once and action in self.cohort10_zeroed:
            return
        self.cohort10_zeroed.add(action)
        if self.apr_strategy in LOAN_RETURN_COHORT_STRATEGIES or self.apr_strategy == LADDER_ONLY_STRATEGY:
            return  # A bid result is not a closed-loan observation.
        if getattr(cfg, "COHORT5_Q_MODE", "average_return") == "cumulative_profit":
            self.cohort10_q[action] += reward
        else:
            old_q = self.cohort10_q[action]
            self.cohort10_q[action] = old_q + cfg.COHORT10_ALPHA * (reward - old_q)
        self.cohort10_visit_counts[action] += 1
        self.cohort10_last_rewards[action] = reward

    def _cohort10_ladder_step(self, accepted: bool, current_day=None, lot_amount=None, tenor=None) -> None:
        """One step of the ladder exploration. Start in the middle of the sorted APR grid.
        Bid won a loan (accepted): the tested APR gets a small positive reward and every cheaper APR reward 0
        (not tested), then the next dearer APR is tried. Bid won no loan (rejected): this APR and every dearer
        one get a small penalty, then the next cheaper APR is tried. Stops where accepted and rejected APRs
        meet and then holds the highest accepted APR.
        Small reward / penalty = COHORT5_LADDER_REWARD_SCALE (default 1/100) x the PROJECTED profit of that APR on
        a reference bid (mean lot, mean tenor), as a share of initial capital: lot x APR x tenor/365 / initial capital. So a dearer APR gets a
        bigger penalty, and every one is tiny next to the projected profit itself."""
        grid = sorted(self._cohort_actions())
        n = len(grid)
        i = self.cohort10_search_idx
        if self.acc_down and int(getattr(cfg, "COHORT5_ACCDOWN_EXPLORE_MIN_BIDS", 0)) > 0:
            # ADDED 2026-11-09 (user): Recency AccDown exploration: start at COHORT5_LADDER_START_APR (15%); at each APR make at least COHORT5_ACCDOWN_EXPLORE_MIN_BIDS (5) bids;
            # if none of them won a loan, move one grid step DOWN (new count at the new APR); a rate that won a loan is held. The exploration ends when the first loan has closed.
            _lg0 = self.__dict__.get("_bid_log", [])
            _seg = [b for b in _lg0[self.__dict__.get("_ex_idx", 0):] if b[1] == grid[i]]
            if sum(self.cohort10_closed_loan_counts.values()) >= 1:
                self.reexploring = False
                self.cohort10_search_active = False
                self.cohort10_current_action = grid[i]
            elif len(_seg) >= int(cfg.COHORT5_ACCDOWN_EXPLORE_MIN_BIDS) and sum(b[2] for b in _seg) == 0 and i > 0:
                self.cohort10_search_idx = i - 1
                self.cohort10_current_action = grid[i - 1]
                self._ex_idx = len(_lg0)
            return
        scale = float(getattr(cfg, "COHORT5_LADDER_REWARD_SCALE", 0.0))

        ref_lot = 0.5 * (float(cfg.BORROWER_LOT_AMOUNT_RANGE[0]) + float(cfg.BORROWER_LOT_AMOUNT_RANGE[1]))
        ref_tenor = 0.5 * (float(cfg.BORROWER_TENOR_RANGE[0]) + float(cfg.BORROWER_TENOR_RANGE[1]))

        def small(apr: float) -> float:
            # reference bid (mean lot, mean tenor) so the penalty rises strictly with the APR
            if not scale:
                return 0.0
            return scale * ref_lot * (apr / 100.0) * (ref_tenor / 365.0) / max(1.0, self.initial_capital)

        self.cohort10_search_path.append((current_day, grid[i], bool(accepted)))
        if self.q_default and getattr(cfg, "COHORT5_DEF_SWEEP", True):
            # ADDED 2026-11-08 (cautious10_def), SWEEP: start at the lowest rate and stay at a rate until COHORT5_DEF_SWEEP_LOANS loans were won at it
            # (or COHORT5_DEF_SWEEP_MAX_BIDS bids were made -- a rate nobody accepts must not block the sweep), then try the next rate up.
            # After COHORT5_DEF_SWEEP_END_APR the exploration stops and the lender quotes the highest rate that won a loan, until Q is available.
            _st = self.__dict__.get("_bid_stats", {}).get(grid[i], {"bids": 0, "won": 0})
            if _st["won"] >= int(getattr(cfg, "COHORT5_DEF_SWEEP_LOANS", 10)) or _st["bids"] >= int(getattr(cfg, "COHORT5_DEF_SWEEP_MAX_BIDS", 100)):
                if grid[i] >= float(getattr(cfg, "COHORT5_DEF_SWEEP_END_APR", 15.0)) - 1e-9 or i >= n - 1:
                    self.cohort10_search_active = False
                    self.reexploring = False
                    _won = [x for x, bb in self.__dict__.get("_bid_stats", {}).items() if bb["won"] > 0]
                    self.cohort10_current_action = max(_won) if _won else grid[i]
                else:
                    self.cohort10_search_idx = i + 1
                    self.cohort10_current_action = grid[i + 1]
            return
        if cold_start_mode(self) == "ladder":
            # ADDED 2026-11-07, CAUTIOUS COLD START (new lender rl_cohort_recency_cautious): start at 15%; a bid that wins no loan moves the APR one step DOWN,
            # a bid that wins a loan tries the next step UP, and so on, until the lender's first loan has closed. Then the ladder stops and Recency RL takes over.
            _closed_now = sum(self.cohort10_closed_loan_counts.values())
            if (self.reexplore_new_closed >= 1) if self.reexploring else self.def_explore_ended(_closed_now):
                self.reexploring = False
                self.reexplore_ended_closed = _closed_now
                self.cohort10_search_active = False
                self.cohort10_current_action = grid[max(self.cohort10_search_acc)] if self.cohort10_search_acc else grid[i]
                if self.q_default:
                    if getattr(cfg, "COHORT5_DEF_BREAKEVEN", True):
                        self.cohort10_current_action = self.def_lowest_positive_rate() or self.def_jump_rate(self.cohort10_current_action)      # ADDED 2026-11-08: jump to the lowest APR with a positive expected profit
                    self._jump_hold = True
                return
            if accepted:
                self.cohort10_search_acc.add(i)
                self._cohort10_ladder_reward(grid[i], small(grid[i]))
                nxt = min(i + 1, n - 1)
            else:
                self.cohort10_search_rej.add(i)
                for k in range(i, n):
                    self._cohort10_ladder_reward(grid[k], -small(grid[k]), once=True)
                nxt = max(i - 1, 0)
                if self.q_default:
                    # ADDED 2026-11-08 (user): the exploration never goes below COHORT5_DEF_EXPLORE_MIN_APR (7%)
                    _fl = next((j for j, x in enumerate(grid) if x >= float(getattr(cfg, "COHORT5_DEF_EXPLORE_MIN_APR", 0.0)) - 1e-9), 0)
                    nxt = max(nxt, _fl)
            self.cohort10_search_idx = nxt
            self.cohort10_current_action = grid[nxt]
            return
        if getattr(cfg, "COHORT5_LADDER_DOWN_ONLY", False):
            # ADDED 2026-11-07, CAUTIOUS COLD START: start at the ladder APR (15%), go DOWN one step when a decision interval wins no loan,
            # and never go up. When loans are won, stay at that APR. The ladder ends only when at least COHORT5_LADDER_MIN_LOANS loans
            # have been won AND the first loan has closed (so real profit exists); the learner then holds that APR and learns as usual.
            if accepted:
                self.cohort10_search_acc.add(i)
                self._cohort10_ladder_reward(grid[i], small(grid[i]))
                first_closed = sum(self.cohort10_closed_loan_counts.values()) >= 1
                if self.cohort10_ladder_loans >= int(getattr(cfg, "COHORT5_LADDER_MIN_LOANS", 0)) and first_closed:
                    self.cohort10_search_active = False
                    self.cohort10_current_action = grid[i]
                return
            self.cohort10_search_rej.add(i)
            for k in range(i, n):
                self._cohort10_ladder_reward(grid[k], -small(grid[k]), once=True)
            nxt = max(i - 1, 0)
            self.cohort10_search_idx = nxt
            self.cohort10_current_action = grid[nxt]
            return
        if accepted:
            self.cohort10_search_acc.add(i)
            self._cohort10_ladder_reward(grid[i], small(grid[i]))
            for k in range(i):
                self._cohort10_ladder_reward(grid[k], 0.0, once=True)
            nxt = i + 1
        else:
            self.cohort10_search_rej.add(i)
            for k in range(i, n):
                self._cohort10_ladder_reward(grid[k], -small(grid[k]), once=True)
            nxt = i - 1
        if 0 <= nxt < n and nxt not in self.cohort10_search_acc and nxt not in self.cohort10_search_rej:
            self.cohort10_search_idx = nxt
            self.cohort10_current_action = grid[nxt]
        else:
            self.cohort10_search_active = False
            self.cohort10_current_action = grid[max(self.cohort10_search_acc)] if self.cohort10_search_acc else grid[0]
            if self.apr_strategy in DELAYED_UCB_STRATEGIES:
                self.cohort10_eligible_actions = {
                    action for action in grid if action <= self.cohort10_current_action
                }
                higher = [action for action in grid if action > self.cohort10_current_action]
                self.cohort10_probe_active = bool(higher and self.cohort10_open_loan_counts[self.cohort10_current_action])
                self.cohort10_probe_issued = 0
                if self.cohort10_probe_active:
                    self.cohort10_current_action = higher[0]

    def _delayed_ucb_next_action(self) -> float:
        eligible = sorted(self.cohort10_eligible_actions)
        if not eligible:
            return self.cohort10_current_action
        total_issued = sum(
            self.cohort10_closed_loan_counts[a] + self.cohort10_open_loan_counts[a]
            for a in eligible
        )
        bonus_scale = float(cfg.COHORT5_DELAYED_UCB_BONUS_RUPEES)
        if bonus_scale < 0:
            raise ValueError("Delayed-UCB bonus scale must be nonnegative")
        # Pending loans reduce redundant exploration, but only closed loans enter Q.
        return max(eligible, key=lambda a: (
            (self.cohort10_q[a] if self.cohort10_closed_loan_counts[a] else 0.0)
            + bonus_scale * math.sqrt(
                2.0 * math.log(1.0 + total_issued)
                / (1.0 + self.cohort10_closed_loan_counts[a] + self.cohort10_open_loan_counts[a])
            ), -a
        ))

    def record_bid_outcome(self, why: str) -> None:
        """ADDED 2026-11-08: count every bid of this lender at the APR it was quoting. why = won / lost_price / declined / capital / capped."""
        if self.acc_down:
            self.__dict__.setdefault("_bid_log", []).append((float(self.cohort10_now), self.__dict__.get("_bid_rate", self.cohort10_current_action), 1 if why == "won" else 0))
        if self.cautious or self.q_default:
            _b = self.__dict__.setdefault("_bid_stats", {}).setdefault(self.cohort10_current_action, {"bids": 0, "won": 0, "lost_price": 0, "declined": 0, "capital": 0, "capped": 0})
            _b["bids"] += 1
            _b[why] += 1

    def acc_window_table(self, days: float) -> dict:
        """ADDED 2026-11-09: {APR: (bids, probability of acceptance)} over the last `days` days (Recency AccDown)."""
        _c = float(self.cohort10_now) - float(days)
        _o = {}
        for _t, _a, _w in self.__dict__.get("_bid_log", []):
            if _t >= _c:
                _b = _o.setdefault(_a, [0, 0]); _b[0] += 1; _b[1] += _w
        return {a: (b[0], round(b[1] / b[0], 3)) for a, b in _o.items()}

    def acceptance_table(self) -> dict:
        """ADDED 2026-11-08: {APR: (bids, won, probability of acceptance = won / bids)} over the whole run."""
        return {a: (b["bids"], b["won"], b["won"] / b["bids"]) for a, b in self.__dict__.get("_bid_stats", {}).items() if b["bids"]}

    def cohort10_search_step(self, accepted: bool, current_day=None, lot_amount=None, tenor=None, why: str = "") -> None:
        """Called after every bid result of this lender while the ladder is running (instant updates)."""
        self.record_bid_outcome("won" if accepted else (why or "declined"))
        if (
            self.apr_strategy in COHORT_RATE_STRATEGIES
            and self.apr_strategy not in DELAYED_UCB_STRATEGIES
            and self.cohort10_search_active
            and getattr(cfg, "COHORT5_LADDER_INSTANT", True)
        ):
            self._cohort10_ladder_step(accepted, current_day, lot_amount, tenor)

    def _def_k(self, g) -> float:
        """ADDED 2026-11-08 (user): interest per APR point of one loan.  Expected profit(a) = a/100 x (average loan size) x (average time factor) - (default rate) x (average default amount),
        where the time factor (in years, about the loan's average life) = interest earned / (APR x principal), averaged over all closed loans, so the formula
        APR x average loan gives the interest actually earned on a loan that is repaid over a few weeks (not a full year).  COHORT5_DEF_INTEREST = "mean_ratio" keeps the old mean of interest / APR."""
        if str(getattr(cfg, "COHORT5_DEF_INTEREST", "size_x_time")) == "size_x_time" and g.get("n_pr", 0) > 0:
            avg_loan = g["pr_sum"] / g["n_pr"]
            f = g["f_sum"] / g["n_pr"]
            return avg_loan * f / 100.0
        return g["k_sum"] / g["n"]

    def def_explore_ended(self, closed_now: int) -> bool:
        """ADDED 2026-11-08 (cautious10_def): the ladder exploration ends when the first DEFAULT has been seen (so a default rate exists)
        if COHORT5_DEF_EXPLORE_UNTIL_DEFAULT, otherwise when the first loan has closed."""
        if self.q_default and getattr(cfg, "COHORT5_DEF_EXPLORE_UNTIL_DEFAULT", False):
            g = self.__dict__.get("_def_glob")
            return bool(g and g["ndef"] > 0)
        if self.q_default:
            return closed_now >= int(getattr(cfg, "COHORT5_DEF_EXPLORE_CLOSED_LOANS", 10))      # ADDED 2026-11-08 (user): exploration stops when the first 10 loans have matured
        return closed_now > 0

    def def_jump_rate(self, fallback: float) -> float:
        """ADDED 2026-11-08 (cautious10_def): the lowest APR with a positive expected profit per loan: k x a - (default rate) x (average loss) > 0,
        using the pooled numbers of all closed loans so far."""
        g = self.__dict__.get("_def_glob")
        if not g or g["n"] == 0 or g["ndef"] == 0:
            return fallback
        k = self._def_k(g)
        p = g["ndef"] / g["n"]
        loss = g["defamt"] / g["ndef"]
        thr = p * loss / k if k > 0 else float("inf")
        grid = sorted(self._cohort_actions())
        return next((x for x in grid if x > thr), grid[-1])

    def def_mean_q(self) -> dict:
        """ADDED 2026-11-08 (user): Q = MEAN realized profit per closed loan at each APR over the whole run (interest + penalty - unpaid default amount),
        for APRs whose acceptance is not (about) 0."""
        _p = self.__dict__.get("_def_profit", {})
        _acc = self.acceptance_table()
        _minb = int(getattr(cfg, "COHORT5_DEF_FILTER_MIN_BIDS", 20))
        _mina = float(getattr(cfg, "COHORT5_DEF_MIN_ACCEPT", 0.01))
        return {a: s / n for a, (s, n) in _p.items() if n > 0 and not (a in _acc and _acc[a][0] >= _minb and _acc[a][2] < _mina)}

    def def_lowest_positive_rate(self, skip_dead=True):
        """ADDED 2026-11-08 (user): the APR with the LOWEST positive expected profit per loan (= the lowest APR above the break-even APR), taken over the whole
        grid with the pooled numbers (k x a - default rate x average loss). An APR that has had at least COHORT5_DEF_FILTER_MIN_BIDS bids and whose
        acceptance is below COHORT5_DEF_MIN_ACCEPT is skipped (nobody accepts it). Returns None if no APR qualifies."""
        g = self.__dict__.get("_def_glob")
        if not g or g["n"] == 0:
            return None
        k = self._def_k(g)
        p = g["ndef"] / g["n"]
        loss = g["defamt"] / g["ndef"] if g["ndef"] > 0 else 0.0
        _acc = self.acceptance_table()
        _minb = int(getattr(cfg, "COHORT5_DEF_FILTER_MIN_BIDS", 20))
        _mina = float(getattr(cfg, "COHORT5_DEF_MIN_ACCEPT", 0.01))
        _minapr = float(getattr(cfg, "COHORT5_DEF_MIN_APR", 0.0))      # ADDED 2026-11-09 (user): this lender never quotes below this APR
        for a in sorted(self._cohort_actions()):
            if a < _minapr - 1e-9:
                continue
            if k * a - p * loss <= 0.0:
                continue
            if skip_dead and a in _acc and _acc[a][0] >= _minb and _acc[a][2] < _mina:
                continue
            return a
        return None

    def def_exp_profit(self, a):
        """ADDED 2026-11-08 (user): live expected profit per loan at APR a = k x a - default rate x average default amount (all closed loans so far); None before any loan has closed."""
        g = self.__dict__.get("_def_glob")
        if not g or g["n"] == 0:
            return None
        loss = g["defamt"] / g["ndef"] if g["ndef"] > 0 else 0.0
        return self._def_k(g) * a - (g["ndef"] / g["n"]) * loss

    def def_never_negative(self, a):
        """ADDED 2026-11-08 (user): never quote an APR whose live expected profit is <= 0 -> use the lowest APR with a positive expected profit instead
        (if no APR is positive the rate is left as it is)."""
        e = self.def_exp_profit(a)
        if e is None or e > 0.0:
            return a
        low = self.def_lowest_positive_rate()
        return a if low is None else low

    def def_expected_q(self) -> dict:
        """ADDED 2026-11-08 (cautious10_def): expected profit per loan at each APR = interest at that APR - P(default at that APR) x average default amount.
        Interest at APR a = a x k, k = the average interest (+ penalty) earned per APR point over all closed loans so far;
        P(default at a) = defaulted / closed loans at a over the whole history; average default amount = unpaid principal of all defaults so far."""
        g = self.__dict__.get("_def_glob")
        h = self.__dict__.get("_def_hist", {})
        if not g or g["n"] == 0:
            return {}
        k = self._def_k(g)
        loss = g["defamt"] / g["ndef"] if g["ndef"] > 0 else 0.0
        if getattr(cfg, "COHORT5_DEF_POOLED", True):
            # CHANGED 2026-11-08 (user): the default probability and the loss are the SAME for every APR (all closed loans pooled; the average loan is
            # inside k); only the interest differs with the APR:  Q_profit(a) = k x a  -  (defaulted loans / closed loans, all APRs)  x  average default loss
            _p_all = g["ndef"] / g["n"]
            _eq = {a: k * a - _p_all * loss for a, (d, n) in h.items() if n > 0}
        else:
            _eq = {a: k * a - (d / n) * loss for a, (d, n) in h.items() if n > 0}
        # Probability of acceptance at the APR = bids that won a loan / bids made at that APR over the whole run (see record_bid_outcome).
        _acc = self.acceptance_table()
        _min_acc = float(getattr(cfg, "COHORT5_DEF_MIN_ACCEPT", 0.01))
        # ADDED 2026-11-08 (user): a rate whose acceptance is (about) 0 is left out of the Q table -- it wins no loans, so it must not be preferred
        _eq = {a: v for a, v in _eq.items() if a in _acc and _acc[a][2] >= _min_acc}
        if getattr(cfg, "COHORT5_DEF_Q_TIMES_ACCEPT", False):
            # option (off by default since 2026-11-08, user): Q = probability of acceptance x expected profit per loan
            _eq = {a: v * _acc[a][2] for a, v in _eq.items()}
        return _eq

    def _cohort10_expire_q_window(self) -> None:
        """ADDED 2026-11-07 (cautious10): Q of an APR = mean profit of its loans closed in the last q_window_days days; 0 when none closed in that time."""
        if self.q_window_days <= 0.0:
            return
        tbs = self.__dict__.get("_cohort10_recent_t")
        if not tbs:
            return
        cutoff = self.cohort10_now - self.q_window_days
        for a, tb in tbs.items():
            tb[:] = [p for p in tb if p[0] >= cutoff]
            if self.cohort10_closed_loan_counts.get(a, 0) > 0:
                self.cohort10_q[a] = (sum(p[1] for p in tb) / len(tb)) if tb else 0.0

    def acc_tick_stepdown(self) -> None:
        """ADDED 2026-11-10 (user): Recency AccDown, at the 2-day tick (before any loan at the held APR has closed): if the acceptance of the held APR over the last
        COHORT5_ACCDOWN_ACC_DAYS days is below COHORT5_ACCDOWN_MIN_ACCEPT (at least COHORT5_ACCDOWN_MIN_BIDS bids), step one APR down. No step when the held APR has closed
        loans and a NEGATIVE Q (no evidence = not negative), and never to an APR whose own Q is negative."""
        _cur = self.cohort10_current_action
        _cut = float(self.cohort10_now) - float(getattr(cfg, "COHORT5_ACCDOWN_ACC_DAYS", 5.0))
        _lg = [b for b in self.__dict__.get("_bid_log", []) if abs(b[1] - _cur) < 1e-9 and b[0] >= _cut]
        if len(_lg) < int(getattr(cfg, "COHORT5_ACCDOWN_MIN_BIDS", 20)):
            return
        if (sum(b[2] for b in _lg) / len(_lg)) >= float(getattr(cfg, "COHORT5_ACCDOWN_MIN_ACCEPT", 0.50)):
            return
        _bef = self.acc_be_floor() if getattr(cfg, "COHORT5_ACCDOWN_BE_OVERRIDES_NEGQ", True) else None      # ADDED 2026-11-11 (user): while the breakeven floor is known, the negative-Q guards are not used
        if _bef is None and getattr(cfg, "COHORT5_ACCDOWN_STEPDOWN_BLOCK_NEGQ", True) and self.cohort10_closed_loan_counts.get(_cur, 0) > 0 and self.cohort10_q.get(_cur, 0.0) < 0.0:
            return
        _lower = [x for x in sorted(self._cohort_actions()) if x < _cur - 1e-9]
        if not _lower:
            return
        if _bef is not None:
            if _lower[-1] < _bef - 1e-9:      # the step down may go as far as the breakeven rate, not below it
                return
        elif getattr(cfg, "COHORT5_ACCDOWN_NO_STEP_TO_NEG", True) and self.cohort10_closed_loan_counts.get(_lower[-1], 0) > 0 and self.cohort10_q.get(_lower[-1], 0.0) < 0.0:
            return
        self.cohort10_current_action = _lower[-1]

    def acc_breakeven(self) -> float | None:
        """ADDED 2026-11-10 (user): breakeven APR of today, from the last COHORT5_ACCDOWN_BE_LOANS (100) loans this lender closed (all APRs together; at least COHORT5_ACCDOWN_BE_MIN_LOANS):
        d = number of defaults / number of closed loans;  L = average loss of a defaulted loan (unpaid principal x loss multiplier);
        P(r) = average interest of a loan that repaid, if it had been quoted APR r (interest is proportional to the APR: P(r) = P_now x r / r_now, r_now = interest-weighted average APR of those loans).
        Breakeven r*:  (1 - d) x P(r*) = d x L   ->   r* = r_now x d x L / ((1 - d) x P_now)."""
        _bd = float(getattr(cfg, "COHORT5_ACCDOWN_BE_DAYS", 0.0))
        if _bd > 0.0:
            _lg = [r for r in self.__dict__.get("_be_log", []) if r[0] >= float(self.cohort10_now) - _bd]      # alternative: the loans closed in the last COHORT5_ACCDOWN_BE_DAYS days
        else:
            _lg = self.__dict__.get("_be_log", [])[-int(getattr(cfg, "COHORT5_ACCDOWN_BE_LOANS", 100)):]      # the last COHORT5_ACCDOWN_BE_LOANS (100) closed loans
        if len(_lg) < int(getattr(cfg, "COHORT5_ACCDOWN_BE_MIN_LOANS", 30)):
            return None
        _def = [r for r in _lg if r[3]]
        _good = [r for r in _lg if not r[3]]
        if not _good:
            return None
        _d = len(_def) / len(_lg)
        if not _def:
            self._be_parts = (len(_lg), 0, 0.0, 0.0, sum(r[1] for r in _good) / len(_good), 0.0)
            return 0.0
        _L = sum(r[4] for r in _def) / len(_def)
        _P = sum(r[1] for r in _good) / len(_good)
        _yrs = sum(r[1] / max(1e-9, r[2] / 100.0) for r in _good)
        if _P <= 0.0 or _yrs <= 0.0:
            return None
        _r_now = sum(r[1] for r in _good) / _yrs * 100.0
        self._be_parts = (len(_lg), len(_def), _d, _L, _P, _r_now)      # for the log: loans in the window, defaults, default rate, average loss, average interest of a repaid loan, its average APR
        return max(0.0, _r_now * _d * _L / ((1.0 - _d) * _P))

    def acc_be_floor(self) -> float | None:
        """Lowest grid APR at or above today's breakeven (None when the floor is off or there is not enough data)."""
        if not getattr(cfg, "COHORT5_ACCDOWN_BE_FLOOR", False) or self.cohort10_search_active:
            return None
        _b = self.acc_breakeven()
        if _b is None:
            return None
        _g = sorted(self._cohort_actions())
        _up = [x for x in _g if x >= _b - 1e-9]
        _i = _g.index(_up[0]) if _up else len(_g) - 1
        _i = max(0, _i - int(getattr(cfg, "COHORT5_ACCDOWN_BE_STEPS_BELOW", 0)))   # ADDED 2026-11-11 (user): may go this many grid steps below the breakeven
        return float(_g[_i])

    def acc_reset_q(self) -> None:
        """ADDED 2026-11-10 (user): start afresh after a detected change: empty the Q table (Q, closed-loan counts, the 30-day buffers, results of loans that closed but are not yet applied)
        and remember today as the epoch. Loans issued before the epoch are ignored when they close (see the close handler), so no old loan reward reaches the new Q."""
        for a in list(self.cohort10_q):
            self.cohort10_q[a] = 0.0
            self.cohort10_closed_loan_counts[a] = 0
            self.cohort10_pending_net[a] = 0.0
            self.cohort10_pending_principal[a] = 0.0
            self.cohort10_pending_loans[a] = 0
            if hasattr(self, "cohort10_pending_return_sum"):
                self.cohort10_pending_return_sum[a] = 0.0
            self.cohort10_pending_returns[a] = []
        for _k in ("_cohort10_recent", "_cohort10_recent_t", "_cohort10_pending_days", "_def_hist"):
            _d = self.__dict__.get(_k)
            if isinstance(_d, dict):
                for _a in list(_d):
                    _d[_a] = [] if _k in ("_cohort10_recent", "_cohort10_recent_t") else _d[_a]
                if _k in ("_cohort10_pending_days", "_def_hist"):
                    _d.clear()
        self._q_epoch = float(self.cohort10_now)

    def acc_change_test(self) -> None:
        """ADDED 2026-11-10 (user): Recency AccDown, change test every COHORT5_ACCDOWN_CHANGE_DAYS (5) days: compare the acceptance of the held APR in the last 5 days with the
        5 days before (two-proportion z test, each window needs at least COHORT5_ACCDOWN_MIN_BIDS bids). A significant FALL (z <= -COHORT5_ACCDOWN_CHANGE_Z) -> one APR down.
        Same Q guards as the other step down (no step when the held APR has closed loans and a negative Q; never into a lower APR with a negative Q)."""
        import math
        _w = float(getattr(cfg, "COHORT5_ACCDOWN_CHANGE_DAYS", 5.0))
        _now = float(self.cohort10_now)
        _k = int(_now // _w)
        if _k == self.__dict__.get("_chg_k", -1):
            return
        self._chg_k = _k
        _cur = self.cohort10_current_action
        _lg = [b for b in self.__dict__.get("_bid_log", []) if abs(b[1] - _cur) < 1e-9]
        _r = [b[2] for b in _lg if b[0] >= _now - _w]
        _e = [b[2] for b in _lg if _now - 2.0 * _w <= b[0] < _now - _w]
        _mb = int(getattr(cfg, "COHORT5_ACCDOWN_MIN_BIDS", 20))
        if len(_r) < _mb or len(_e) < _mb:
            return
        _p1 = sum(_r) / len(_r); _p2 = sum(_e) / len(_e)
        _pp = (sum(_r) + sum(_e)) / (len(_r) + len(_e))
        _se = math.sqrt(max(_pp * (1.0 - _pp), 1e-12) * (1.0 / len(_r) + 1.0 / len(_e)))
        if (_p1 - _p2) / _se > -float(getattr(cfg, "COHORT5_ACCDOWN_CHANGE_Z", 2.0)):
            return
        _lower = [x for x in sorted(self._cohort_actions()) if x < _cur - 1e-9]
        if not _lower:
            return
        if getattr(cfg, "COHORT5_ACCDOWN_CHANGE_RESET", True):
            self._chg_fires = int(self.__dict__.get("_chg_fires", 0)) + 1
            self.acc_reset_q()      # start afresh: the old Q (earned before the change) no longer guards the step down
        else:
            if getattr(cfg, "COHORT5_ACCDOWN_STEPDOWN_BLOCK_NEGQ", True) and self.cohort10_closed_loan_counts.get(_cur, 0) > 0 and self.cohort10_q.get(_cur, 0.0) < 0.0:
                return
            if getattr(cfg, "COHORT5_ACCDOWN_NO_STEP_TO_NEG", True) and self.cohort10_closed_loan_counts.get(_lower[-1], 0) > 0 and self.cohort10_q.get(_lower[-1], 0.0) < 0.0:
                return
        self.cohort10_current_action = _lower[-1]
        self.base_apr = clamp(self.cohort10_current_action, self.min_apr, self.max_apr)

    def update_cohort10_policy(self) -> float:
        _ev = bool(self.__dict__.get('_event_decision'))
        _hold0 = self.cohort10_current_action
        _r = self._upd_wrapped()
        if self.acc_down and not self.cohort10_search_active and __import__("os").environ.get("ACC_QLOG"):
            # ADDED 2026-11-10 (user): Q-table log, one line per day (last decision of the day), written to the file named in the environment variable ACC_QLOG
            _d = int(self.cohort10_now)
            if _d != self.__dict__.get("_qlog_day"):
                self._qlog_day = _d
                import json as _js
                with open(__import__("os").environ["ACC_QLOG"], "a") as _fh:
                    _be = self.acc_breakeven()
                    _fh.write("%s,%d,%.0f,%.0f,%s,%s,%s%s\n" % (self.name, _d, _hold0, self.cohort10_current_action,
                              _js.dumps({str(int(a)): round(v) for a, v in self.cohort10_q.items() if self.cohort10_closed_loan_counts.get(a, 0) > 0}).replace(",", ";"),
                              _js.dumps({str(int(a)): int(v) for a, v in self.cohort10_closed_loan_counts.items() if v > 0}).replace(",", ";"), "" if _be is None else "%.2f" % _be, ("," + ",".join("%.4f" % x for x in self.__dict__.get("_be_parts", ()))) if _be is not None else ""))
        _two_day = bool(self.acc_down and not self.cohort10_search_active and _ev and getattr(cfg, "COHORT5_ACCDOWN_TWO_DAY_ONLY", True))
        if _two_day:
            # ADDED 2026-11-09 (user): Recency AccDown changes its quote only at the 2-day decision; a loan closing only updates the Q table (the quote of the 2-day decision is kept)
            self.cohort10_current_action = _hold0
            _r = _hold0
        if self.acc_down and not self.cohort10_search_active and not _two_day and (getattr(cfg, "COHORT5_ACCDOWN_PROBE_RULE", True) or getattr(cfg, "COHORT5_ACCDOWN_ZERO_RULE", False) or getattr(cfg, "COHORT5_ACCDOWN_DROP_RULE", False)):
            # ADDED 2026-11-09 (user): Recency AccDown, probe and zero-acceptance rule.
            # (a) PROBE: at 10% of the 2-day decisions (COHORT5_ACCDOWN_PROBE_PROB) the next higher APR is quoted until the next 2-day decision, to learn its acceptance probability;
            # loan closings inside that interval keep the probe APR.
            # (b) ZERO ACCEPTANCE overrides every other rule: if the APR about to be quoted has at least COHORT5_ACCDOWN_ZERO_MIN_BIDS bids in the last COHORT5_ACCDOWN_ACC_DAYS days
            # (5) and not one of them won a loan, quote the next lower APR instead.
            import random as _rp
            _gp = sorted(self._cohort_actions())
            if _ev:
                if self.__dict__.get("_probe_on"):
                    self.cohort10_current_action = self._probe_rate
            else:
                self._probe_on = False
                if getattr(cfg, "COHORT5_ACCDOWN_PROBE_RULE", True) and _rp.random() < float(getattr(cfg, "COHORT5_ACCDOWN_PROBE_PROB", 0.10)):
                    # CHANGED 2026-11-09 (user): the probe goes to the immediate HIGHER or the immediate LOWER APR (one of them, drawn at random)
                    _nbh = [x for x in _gp if x > self.cohort10_current_action + 1e-9][:1]
                    _nbl = [x for x in _gp if x < self.cohort10_current_action - 1e-9][-1:]
                    # CHANGED 2026-11-09 (user): probe UP only when the APR held has a positive Q; probe DOWN only when the APR held has zero acceptance
                    # (>= COHORT5_ACCDOWN_ZERO_MIN_BIDS bids in the last COHORT5_ACCDOWN_ZERO_DAYS days, none won); otherwise no probe
                    _ch = self.cohort10_current_action
                    _qpos = self.cohort10_closed_loan_counts.get(_ch, 0) > 0 and self.cohort10_q.get(_ch, 0.0) > 0.0
                    _lh = [b for b in self.__dict__.get("_bid_log", []) if b[1] == _ch and b[0] >= float(self.cohort10_now) - float(getattr(cfg, "COHORT5_ACCDOWN_ZERO_DAYS", 10.0))]
                    _zero = len(_lh) >= int(getattr(cfg, "COHORT5_ACCDOWN_ZERO_MIN_BIDS", 10)) and sum(b[2] for b in _lh) == 0
                    _nb = (_nbh if _qpos else []) + (_nbl if _zero else [])
                    if _nb:
                        _pr = _rp.choice(_nb)
                        self._probe_rate = _pr
                        self._probe_on = True
                        self.cohort10_current_action = _pr
            _cz = self.cohort10_current_action
            _lz = [b for b in self.__dict__.get("_bid_log", []) if b[1] == _cz and b[0] >= float(self.cohort10_now) - float(getattr(cfg, "COHORT5_ACCDOWN_ZERO_DAYS", 10.0))]      # CHANGED 2026-11-09 (user): zero acceptance is judged over the last COHORT5_ACCDOWN_ZERO_DAYS (10) days
            if getattr(cfg, "COHORT5_ACCDOWN_ZERO_RULE", True) and len(_lz) >= int(getattr(cfg, "COHORT5_ACCDOWN_ZERO_MIN_BIDS", 10)) and sum(b[2] for b in _lz) == 0:      # (switched off with COHORT5_ACCDOWN_ZERO_RULE = False, 2026-11-10 user)
                _lowz = [x for x in _gp if x < _cz - 1e-9]
                if _lowz:
                    self.cohort10_current_action = _lowz[-1]
                    if self.__dict__.get("_probe_on") and abs(self.__dict__.get("_probe_rate", -1.0) - _cz) < 1e-9:
                        self._probe_on = False
            # ADDED 2026-11-09 (user): SIGNIFICANT FALL of the acceptance probability: if the acceptance of the APR about to be quoted over the last COHORT5_ACCDOWN_ACC_DAYS days is at least
            # COHORT5_ACCDOWN_DROP below its acceptance over the ACC_DAYS days before that (each window with at least COHORT5_ACCDOWN_MIN_BIDS bids), quote the next lower APR
            # (not an APR whose own Q is negative). Not applied while a probe is on.
            if getattr(cfg, "COHORT5_ACCDOWN_DROP_RULE", True) and not self.__dict__.get("_probe_on"):      # (switched off with COHORT5_ACCDOWN_DROP_RULE = False, 2026-11-10 user)
                _cd = self.cohort10_current_action
                _nw = float(self.cohort10_now); _wd = float(getattr(cfg, "COHORT5_ACCDOWN_ACC_DAYS", 5.0))
                _lg_all = self.__dict__.get("_bid_log", [])
                _wa = [b[2] for b in _lg_all if b[1] == _cd and b[0] >= _nw - _wd]
                _wb = [b[2] for b in _lg_all if b[1] == _cd and _nw - 2 * _wd <= b[0] < _nw - _wd]
                _mb = int(getattr(cfg, "COHORT5_ACCDOWN_MIN_BIDS", 20))
                if len(_wa) >= _mb and len(_wb) >= _mb and (sum(_wb) / len(_wb)) - (sum(_wa) / len(_wa)) >= float(getattr(cfg, "COHORT5_ACCDOWN_DROP", 0.20)):
                    _lowd = [x for x in _gp if x < _cd - 1e-9]
                    if _lowd and not (self.cohort10_closed_loan_counts.get(_lowd[-1], 0) > 0 and self.cohort10_q.get(_lowd[-1], 0.0) < 0.0):
                        self.cohort10_current_action = _lowd[-1]
        return _r

    def _upd_wrapped(self) -> float:
        _held0 = self.cohort10_current_action
        self._stay_mode = False      # ADDED 2026-11-10: re-set by the stay rule below at every decision
        r = self._upd_core()
        if (self.acc_down and not self.cohort10_search_active and getattr(cfg, "COHORT5_ACCDOWN_ABOVE_NEG", True)
                and self.cohort10_closed_loan_counts.get(self.cohort10_current_action, 0) > 0 and self.cohort10_q.get(self.cohort10_current_action, 0.0) > 0.0):
            # ADDED 2026-11-10 (user): the chosen APR is the highest one with a positive Q; if any HIGHER APR has a negative Q, quote one step above the highest APR whose Q is negative
            # (if that is the top of the grid the chosen APR stays)
            _gA = sorted(self._cohort_actions()); _cA = self.cohort10_current_action
            _negA = [x for x in _gA if x > _cA + 1e-9 and self.cohort10_closed_loan_counts.get(x, 0) > 0 and self.cohort10_q.get(x, 0.0) < 0.0]
            if _negA:
                _upA = [x for x in _gA if x > max(_negA) + 1e-9]
                if _upA:
                    self.cohort10_current_action = _upA[0]
        if (self.acc_down and getattr(cfg, "COHORT5_ACCDOWN_STAY_RULE", True) and not self.cohort10_search_active and float(self.cohort10_current_action) > _held0 + 1e-9
                and not any(v > 0.0 for a_, v in self.cohort10_q.items() if self.cohort10_closed_loan_counts.get(a_, 0) > 0)):
            # ADDED 2026-11-09 (user): Recency AccDown: no positive Q and the acceptance probability of the APR held (last COHORT5_ACCDOWN_Q_DAYS days, at least COHORT5_ACCDOWN_MIN_BIDS bids)
            # is below COHORT5_ACCDOWN_STAY_ACCEPT (50%) -> stay at that APR (no step up)
            _cutS = float(self.cohort10_now) - float(getattr(cfg, "COHORT5_ACCDOWN_ACC_DAYS", 5.0))
            _lgS = [b for b in self.__dict__.get("_bid_log", []) if b[1] == _held0 and b[0] >= _cutS]
            if len(_lgS) >= int(getattr(cfg, "COHORT5_ACCDOWN_MIN_BIDS", 20)) and (sum(b[2] for b in _lgS) / len(_lgS)) < float(getattr(cfg, "COHORT5_ACCDOWN_STAY_ACCEPT", 0.50)) \
                    and not (getattr(cfg, "COHORT5_ACCDOWN_NEG_STEPS_UP", True) and self.cohort10_closed_loan_counts.get(_held0, 0) > 0 and self.cohort10_q.get(_held0, 0.0) < 0.0):      # ADDED 2026-11-09 (user): a NEGATIVE Q at the held APR steps up whatever the acceptance
                self.cohort10_current_action = _held0
                if getattr(cfg, "COHORT5_ACCDOWN_STAY_LOWER_BIDS", True) and not any(v > 0.0 for a_, v in self.cohort10_q.items() if self.cohort10_closed_loan_counts.get(a_, 0) > 0):
                    self._stay_mode = True      # ADDED 2026-11-10 (user): stay situation -> a share of the bids goes to the next lower APR (drawn on every bid)
        if (self.acc_down and not self.cohort10_search_active and getattr(cfg, "COHORT5_ACCDOWN_WAIT_AT_STEP", True)
                and float(self.cohort10_current_action) > _held0 + 1e-9
                and not any(v > 0.0 for a_, v in self.cohort10_q.items() if self.cohort10_closed_loan_counts.get(a_, 0) > 0)):
            # ADDED 2026-11-09 (user): Recency AccDown: when no Q is positive the quote steps up one grid step and then STAYS at that APR until a loan issued at it has closed
            # (a step up is allowed again only after the closed-loan count of the APR now held has grown since the last step)
            _w = self.__dict__.get("_step_wait")
            if _w is not None and abs(_w[0] - _held0) < 1e-9 and self.cohort10_closed_loan_counts.get(_held0, 0) <= _w[1]:
                self.cohort10_current_action = _held0
            else:
                _g_ = sorted(self._cohort_actions())
                _nxt = next((x for x in _g_ if x > _held0 + 1e-9 and not (self.cohort10_closed_loan_counts.get(x, 0) > 0 and self.cohort10_q.get(x, 0.0) < 0.0)), _held0)      # CHANGED 2026-11-10 (user): the step up goes to the next higher APR whose own Q is not negative
                if _nxt == _held0:
                    # ADDED 2026-11-10 (user): every higher APR has a negative Q -> quote ONE STEP ABOVE THE HIGHEST APR whose Q is negative (the top of the grid if there is none above it)
                    _negs = [x for x in _g_ if self.cohort10_closed_loan_counts.get(x, 0) > 0 and self.cohort10_q.get(x, 0.0) < 0.0]
                    if _negs:
                        _above = [x for x in _g_ if x > max(_negs) + 1e-9]
                        _nxt = _above[0] if _above else max(_negs)
                        if _nxt < _held0:
                            _nxt = _held0
                self.cohort10_current_action = _nxt
                self._step_wait = (_nxt, self.cohort10_closed_loan_counts.get(_nxt, 0))
        if self.acc_down and not self.cohort10_search_active and getattr(cfg, "COHORT5_ACCDOWN_STEPDOWN_RULE", True):      # CHANGED 2026-11-09 (user): at every decision (2-day and loan closing), so the step-down is not undone
            # ADDED 2026-11-09 (user): Recency AccDown. For the APR about to be quoted: if its acceptance probability over the last COHORT5_ACCDOWN_Q_DAYS days is below
            # COHORT5_ACCDOWN_MIN_ACCEPT (25%) but its mean profit over those days (Q) is above 0, quote the next lower APR on the grid instead.
            _cur = self.cohort10_current_action
            _cut = float(self.cohort10_now) - float(getattr(cfg, "COHORT5_ACCDOWN_ACC_DAYS", 5.0))
            _lg = [b for b in self.__dict__.get("_bid_log", []) if b[1] == _cur and b[0] >= _cut]
            _bef = self.acc_be_floor() if getattr(cfg, "COHORT5_ACCDOWN_BE_OVERRIDES_NEGQ", True) else None      # ADDED 2026-11-11 (user): breakeven floor known -> negative-Q guards not used; step down may go to the breakeven rate, not below
            if (len(_lg) >= int(getattr(cfg, "COHORT5_ACCDOWN_MIN_BIDS", 20))
                    and (sum(b[2] for b in _lg) / len(_lg)) < float(getattr(cfg, "COHORT5_ACCDOWN_MIN_ACCEPT", 0.25))
                    and (_bef is not None or not getattr(cfg, "COHORT5_ACCDOWN_STEPDOWN_BLOCK_NEGQ", True) or not (self.cohort10_closed_loan_counts.get(_cur, 0) > 0 and self.cohort10_q.get(_cur, 0.0) < 0.0))):      # CHANGED 2026-11-10 (user): also before a loan at the held APR has closed; blocked only when its Q is negative (CHANGED 2026-11-11: not blocked while the breakeven floor is known)
                _lower = [x for x in sorted(self._cohort_actions()) if x < _cur]
                if _lower and ((_bef is not None and _lower[-1] >= _bef - 1e-9) or (_bef is None and not (getattr(cfg, "COHORT5_ACCDOWN_NO_STEP_TO_NEG", True) and self.cohort10_closed_loan_counts.get(_lower[-1], 0) > 0 and self.cohort10_q.get(_lower[-1], 0.0) < 0.0))):
                    # (CHANGED 2026-11-09, user: no step down to an APR whose own Q is negative)
                    self.cohort10_current_action = _lower[-1]
                    return self.cohort10_current_action
        if self.acc_down and not self.cohort10_search_active and getattr(cfg, "COHORT5_ACCDOWN_UP_RULE", True):
            # ADDED 2026-11-10 (user): if the acceptance probability of the APR about to be quoted (last COHORT5_ACCDOWN_ACC_DAYS days, at least MIN_BIDS bids) is above
            # COHORT5_ACCDOWN_UP_ACCEPT (50%), step one APR up (not to an APR whose own Q is negative).
            _cu = self.cohort10_current_action
            _cutU = float(self.cohort10_now) - float(getattr(cfg, "COHORT5_ACCDOWN_ACC_DAYS", 5.0))
            _lgU = [b for b in self.__dict__.get("_bid_log", []) if abs(b[1] - _cu) < 1e-9 and b[0] >= _cutU]
            if len(_lgU) >= int(getattr(cfg, "COHORT5_ACCDOWN_MIN_BIDS", 20)) and (sum(b[2] for b in _lgU) / len(_lgU)) > float(getattr(cfg, "COHORT5_ACCDOWN_UP_ACCEPT", 0.50)):
                _hi = [x for x in sorted(self._cohort_actions()) if x > _cu + 1e-9]
                if _hi and not (self.cohort10_closed_loan_counts.get(_hi[0], 0) > 0 and self.cohort10_q.get(_hi[0], 0.0) < 0.0):
                    self.cohort10_current_action = _hi[0]
        if (self.q_default and not self.cohort10_search_active and getattr(cfg, "COHORT5_DEF_WAIT_AT_STEP", True)
                and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "recency_zones"
                and float(self.cohort10_current_action) > _held0 + 1e-9
                and not any(v > 0.0 for a_, v in self.cohort10_q.items() if self.cohort10_closed_loan_counts.get(a_, 0) > 0)):
            # ADDED 2026-11-09 (user): no positive Q -> the one-point step up is made only after a loan issued at the APR now held has closed since the last step
            # (so a new APR is not left again before a loan at it has closed)
            _w = self.__dict__.get("_step_wait")
            if _w is not None and abs(_w[0] - _held0) < 1e-9 and self.cohort10_closed_loan_counts.get(_held0, 0) <= _w[1]:
                self.cohort10_current_action = _held0
            else:
                self._step_wait = (self.cohort10_current_action, self.cohort10_closed_loan_counts.get(self.cohort10_current_action, 0))
        if (self.q_default and not self.cohort10_search_active and self.__dict__.get("_event_decision")
                and getattr(cfg, "COHORT5_DEF_TWO_DAY_ONLY", True) and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "recency_zones"):
            # ADDED 2026-11-09 (user): after the exploration the quote changes only at the 2-day decision; a loan closing updates the Q table only
            self.cohort10_current_action = _held0
            return _held0
        if self.q_default and self.cohort10_search_active and getattr(cfg, "COHORT5_DEF_EXPLORE_ZONE_FIXED", False) and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "recency_zones":
            # ADDED 2026-11-09 (user): exploration without ladder: until COHORT5_DEF_EXPLORE_CLOSED_LOANS loans have closed, quote the HIGHEST allowed APR of the current
            # utilisation state in the first two states and the LOWEST allowed APR in the last state.
            _g = sorted(self._cohort_actions()); _uu = float(self.utilization)
            _zs = tuple(getattr(cfg, "COHORT5_DEF_ZONES", ((0.10, 3.0, 6.0), (0.30, 6.0, 12.0), (1.01, 12.0, 30.0))))
            _zj = next((i for i, z in enumerate(_zs) if _uu < z[0]), len(_zs) - 1)
            _al = [x for x in _g if _zs[_zj][1] - 1e-9 <= x <= _zs[_zj][2] + 1e-9]
            self.cohort10_current_action = max(_al) if _zj < 2 else min(_al)
            self.cohort10_search_idx = _g.index(self.cohort10_current_action)
            return self.cohort10_current_action
        if self.q_default and not self.cohort10_search_active and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "recency_zones":
            # ADDED 2026-11-09 (user): after the exploration the lender behaves like the Recency lender (Q = mean profit of the last COHORT5_RECENCY_WINDOW closed loans per APR,
            # highest positive Q, one step up when none is positive, random tries), but only inside the APR range of the current utilisation state;
            # in the LAST state only APRs above the current break-even (lowest APR with a positive live expected profit) are allowed.
            grid = sorted(self._cohort_actions())
            _u = float(self.utilization)
            _zones = tuple(getattr(cfg, "COHORT5_DEF_ZONES", ((0.10, 3.0, 6.0), (0.30, 6.0, 12.0), (1.01, 12.0, 30.0))))
            _zi = next((i for i, z in enumerate(_zones) if _u < z[0]), len(_zones) - 1)
            _allowed = [x for x in grid if _zones[_zi][1] - 1e-9 <= x <= _zones[_zi][2] + 1e-9]
            if _zi == len(_zones) - 1 and getattr(cfg, "COHORT5_DEF_BREAKEVEN", True):
                _fl = self.def_lowest_positive_rate(skip_dead=False)
                _allowed = [x for x in _allowed if _fl is not None and x >= _fl] or [_allowed[-1]]
            self.cohort10_current_action = min(_allowed, key=lambda x: (abs(x - self.cohort10_current_action), x))
            if getattr(cfg, "COHORT5_DEF_ALL_NEG_HIGHEST", True) and not self.__dict__.get("_event_decision_skip"):
                # ADDED 2026-11-09 (user): when every allowed APR of the current state has closed loans (nothing left to explore) and none has a positive Q, quote the HIGHEST allowed APR
                _unexp = [x for x in _allowed if self.cohort10_closed_loan_counts.get(x, 0) <= 0]
                _anypos = any(self.cohort10_q.get(x, 0.0) > 0.0 for x in _allowed if self.cohort10_closed_loan_counts.get(x, 0) > 0)
                if _allowed and not _unexp and not _anypos:
                    self.cohort10_current_action = max(_allowed)
            if str(getattr(cfg, "COHORT5_DEF_ZONE_CHOICE", "lowest_positive")) == "thompson":
                # ADDED 2026-11-09 (user): Thompson sampling over the APRs allowed in the current utilisation state. Belief of an APR about its mean profit per loan: centre = (sum of the last
                # COHORT5_RECENCY_WINDOW closed-loan profits) / (1 + n), spread = SD / sqrt(1 + n) (SD of those profits; pooled SD over all APRs when it has fewer than 2 loans).
                # An APR with no closed loan gets centre 0 and the pooled spread, so untested APRs are drawn too. One random draw per APR, the highest draw is quoted.
                # The draw is made once per 2-day decision; at loan closings the quote of that decision is kept.
                if self.__dict__.get("_event_decision"):
                    _keep = self.__dict__.get("_th_action")
                    if _keep is not None:
                        self.cohort10_current_action = min(_allowed, key=lambda x: (abs(x - _keep), x))
                else:
                    import random as _rnd, math as _m, statistics as _st
                    _rec = self.__dict__.get("_cohort10_recent", {})
                    _all = [v for a_ in _rec for v in (_rec.get(a_) or [])]
                    _pool = _st.pstdev(_all) if len(_all) > 1 else 1.0
                    _best, _bd = None, float("-inf")
                    for _x in _allowed:
                        _b = _rec.get(_x) or []
                        _n = len(_b)
                        _mu = sum(_b) / (1.0 + _n)
                        _sd = _st.pstdev(_b) if _n > 1 else _pool
                        _d = _rnd.gauss(_mu, max(_sd, 1e-9) / _m.sqrt(1.0 + _n))
                        if _d > _bd:
                            _best, _bd = _x, _d
                    self.cohort10_current_action = _best
                    self._th_action = _best
            elif str(getattr(cfg, "COHORT5_DEF_ZONE_CHOICE", "lowest_positive")) == "sweep_lowest_positive":
                # ADDED 2026-11-09 (user): go through the allowed APRs from the LOWEST upwards. An APR that has not been tested yet (fewer than COHORT5_DEF_TEST_LOANS closed loans and fewer than
                # COHORT5_DEF_TEST_BIDS bids) is quoted until it is; a tested APR with a positive Q stops the search (it is the lowest positive APR); a tested APR with a non-positive Q
                # (or one nobody accepted) is skipped. If every allowed APR is tested and none is positive the clamped Recency choice stays.
                _tl = int(getattr(cfg, "COHORT5_DEF_TEST_LOANS", 10)); _tb = int(getattr(cfg, "COHORT5_DEF_TEST_BIDS", 20))
                _bs = self.__dict__.get("_bid_stats") or {}
                for _x in _allowed:
                    _cl = self.cohort10_closed_loan_counts.get(_x, 0)
                    if _cl < _tl and _bs.get(_x, {}).get("bids", 0) < _tb:
                        self.cohort10_current_action = _x
                        break
                    if _cl >= _tl and self.cohort10_q.get(_x, 0.0) > 0.0:
                        self.cohort10_current_action = _x
                        break
            elif str(getattr(cfg, "COHORT5_DEF_ZONE_CHOICE", "lowest_positive")) == "lowest_positive":
                # ADDED 2026-11-09 (user): instead of the highest positive Q, quote the LOWEST allowed APR whose Q is positive (if none is positive the clamped Recency choice stays)
                _posq = [x for x in _allowed if self.cohort10_closed_loan_counts.get(x, 0) > 0 and self.cohort10_q.get(x, 0.0) > 0.0]
                if _posq:
                    self.cohort10_current_action = min(_posq)
            r = self.cohort10_current_action
        return r

    def _upd_core(self) -> float:
        """Apply action-specific closed-loan batches and select the next APR."""
        if self.apr_strategy == UTIL3_STRATEGY:
            self._u3_ensure()
            self._u3_apply_all()
            if not self.cohort10_search_active:
                self._u3_select(self._u3_state_now())
        elif self.apr_strategy != LADDER_ONLY_STRATEGY:
            self.apply_cohort10_pending_updates()
            self._cohort10_expire_q_window()
        if not self.__dict__.get("_event_decision"):
            self.up_stepped = False         # a new 2-day interval starts: one step up is allowed again
        grid = sorted(self._cohort_actions())
        if self.apr_strategy == UTIL3_STRATEGY and not self.cohort10_search_active:
            grid = self._u3_grid(self._u3["active"])      # each utilisation state has its own APR grid
        n = len(grid)
        held = self.cohort10_current_action
        had_loans = self.cohort10_block_loans > 0 or self.cohort10_block_capped
        self.cohort10_block_capped = False
        if self.cohort10_search_active:
            self.cohort10_ladder_loans += int(self.cohort10_block_loans)
        self.cohort10_block_loans = 0
        self.cohort10_decision_count += 1
        actions = tuple(grid)
        if self.cohort10_search_active:
            # LADDER exploration (see _cohort10_ladder_step). With COHORT5_LADDER_INSTANT the ladder moves on every
            # single bid result (see borrower_process), so nothing is left to do at the 2-day boundary.
            if self.apr_strategy in DELAYED_UCB_STRATEGIES or not getattr(cfg, "COHORT5_LADDER_INSTANT", True):
                self._cohort10_ladder_step(had_loans, None)
            return self.cohort10_current_action
        if self.reexplore:
            # ADDED 2026-11-07 (cautious10): when every recorded Q is exactly 0 (= no loan closed at any recorded APR in the last q_window_days days), explore again like the first time:
            # ladder from COHORT5_LADDER_START_APR (down when a bid wins no loan, up when it wins), total lending limited to
            # COHORT5_REEXPLORE_UTIL_CAP of capital and COHORT5_COLD_START_RATE_CAP per APR, until a new loan has closed.
            _closed_now = sum(self.cohort10_closed_loan_counts.values())
            _obs = [a for a in self.cohort10_q if self.cohort10_closed_loan_counts[a] > 0]
            if self.q_default:
                # cautious10_def: explore again when no APR has a closed loan in the last q_window_days days (all windows empty);
                # in "history" mode the whole record is used, so there is no re-exploration
                _tb = self.__dict__.get("_cohort10_recent_t", {})
                _trigger = (str(getattr(cfg, "COHORT5_DEF_Q_MODE", "history")) not in ("history", "expected_profit")) and bool(_obs) and not any(_tb.get(a) for a in _obs)
            else:
                _trigger = bool(_obs) and all(self.cohort10_q[a] == 0.0 for a in _obs)
            if _trigger:
                self.reexploring = True
                self.reexplore_base = _closed_now
                self.reexplore_epoch += 1
                self.reexplore_new_closed = 0
                self.cold_open_principal.clear()
                self.cohort10_search_active = True
                self.cohort10_search_acc = set()
                self.cohort10_search_rej = set()
                self.cohort10_ladder_loans = 0
                _start = getattr(cfg, "COHORT5_LADDER_START_APR", None)
                self.cohort10_search_idx = grid.index(float(_start)) if _start is not None and float(_start) in grid else (len(grid) - 1) // 2
                self.cohort10_current_action = grid[self.cohort10_search_idx]
                return self.cohort10_current_action
        if (cold_start_mode(self) == "random"
                and sum(self.cohort10_closed_loan_counts.values()) == 0):
            # ADDED 2026-11-07: until the first loan has closed, quote a random APR from COHORT5_COLD_START_RANGE (utilisation is capped, see borrower_process)
            lo, hi = getattr(cfg, "COHORT5_COLD_START_RANGE", (3.0, 15.0))
            choices = [x for x in grid if lo - 1e-9 <= x <= hi + 1e-9] or list(grid)
            self.cohort10_current_action = float(random.choice(choices))
            return self.cohort10_current_action
        if self.apr_strategy == LADDER_ONLY_STRATEGY:
            return self.cohort10_current_action
        if self.apr_strategy in DELAYED_UCB_STRATEGIES:
            if self.cohort10_probe_active:
                held = self.cohort10_current_action
                if self.cohort10_probe_issued:
                    self.cohort10_eligible_actions.add(held)
                    higher = [action for action in grid if action > held]
                    if higher:
                        self.cohort10_current_action = higher[0]
                        self.cohort10_probe_issued = 0
                        return self.cohort10_current_action
                self.cohort10_probe_active = False
            self.cohort10_current_action = self._delayed_ucb_next_action()
            return self.cohort10_current_action
        # Positive-Q rules use only realised profit after the ladder;
        # an empty quote block is not a loan outcome for either rule.
        if self.apr_strategy in MEAN_COHORT_STRATEGIES:
            choice = cfg.COHORT_MEAN_CHOICE
        elif self.apr_strategy == "rl_cohort_recency_loan_return":
            choice = getattr(cfg, "COHORT_RECENCY_CHOICE", getattr(cfg, "COHORT5_CHOICE", "best_q"))
        else:
            choice = getattr(cfg, "COHORT5_CHOICE", "best_q")
        if (getattr(cfg, "COHORT5_ZERO_REWARD_NO_LOANS", False)
                and choice not in ("highest_positive", "lowest_positive")
                and not had_loans and held in self.cohort10_q):
            self._cohort10_zero(held)
        if (
            getattr(cfg, "COHORT5_EXPLORATION", "sweep") == "sweep"
            and not self.cautious
            and cfg.COHORT10_FORCE_INITIAL_EXPLORATION
            and self.cohort10_decision_count < len(actions)
        ):
            next_action = self.cohort10_explore_order[self.cohort10_decision_count]
        elif random.random() < (0.0 if ((self.q_default and getattr(cfg, "COHORT5_DEF_NO_RANDOM", True) and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "recency_zones") or (self.acc_down and getattr(cfg, "COHORT5_ACCDOWN_NO_RANDOM", True))) else self.effective_cohort10_epsilon()):      # CHANGED 2026-11-09 (user): Cautious10Def with zones makes no random tries
            next_action = float(random.choice(actions))
        else:
            observed = (
                {action: value for action, value in self.cohort10_q.items()
                 if self.cohort10_closed_loan_counts[action] > 0}
                if self.apr_strategy in LOAN_RETURN_COHORT_STRATEGIES
                else self.cohort10_q
            )
            if not observed:
                return self.cohort10_current_action
            if self.q_default and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) != "recency_zones":
                # ADDED 2026-11-08 (cautious10_def): Q = share of loans closed in the last q_window_days days that defaulted.
                # Quote the APR with the LOWEST default share; ties -> the higher APR. APRs with no loan in the window are ignored;
                # if none has one the APR stays where it is.
                _tb = self.__dict__.get("_cohort10_recent_t", {})
                if str(getattr(cfg, "COHORT5_DEF_Q_MODE", "history")) == "expected_profit":
                    # CHANGED 2026-11-08 (user): Q = expected profit per loan; the APR with the HIGHEST expected profit is quoted (ties -> higher APR)
                    if str(getattr(cfg, "COHORT5_DEF_Q_SOURCE", "mean_profit")) == "mean_profit":
                        # ADDED 2026-11-08 (user): Q table = MEAN realized profit per closed loan at each APR. After the jump the lender stays at the jump APR until a
                        # loan issued at it has closed (or nobody accepts it); then it quotes the LOWEST APR whose mean profit is positive.
                        _mq = self.def_mean_q()
                        _acc_ = self.acceptance_table()
                        if self.__dict__.get("_jump_hold", False) and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) not in ("ladder_floor", "max_accept", "simple_util_floor", "util_step", "util_days", "util_zones"):
                            _cur = self.cohort10_current_action
                            _nobody = _cur in _acc_ and _acc_[_cur][0] >= int(getattr(cfg, "COHORT5_DEF_FILTER_MIN_BIDS", 20)) and _acc_[_cur][2] < float(getattr(cfg, "COHORT5_DEF_MIN_ACCEPT", 0.01))
                            _ep = self.def_exp_profit(_cur)
                            if _cur in self.__dict__.get("_def_profit", {}) or _nobody or (_ep is not None and _ep <= 0.0):
                                self._jump_hold = False
                            else:
                                return self.cohort10_current_action
                        _pos = [a for a, v in _mq.items() if v > 0.0]
                        if str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "simple_util_floor":
                            # ADDED 2026-11-08 (user): after the exploration (first COHORT5_DEF_EXPLORE_CLOSED_LOANS loans closed) the lender follows SimpleUtil's line,
                            # APR = low + (high - low) x utilisation, but never below the break-even APR (the lowest APR with a positive live expected profit).
                            import adaptive_extras as _ae
                            _lo, _hi = _ae.RULE_LINEAR_TUNED
                            _r = _lo + (_hi - _lo) * max(0.0, min(1.0, float(self.utilization)))
                            _fl = self.def_lowest_positive_rate(skip_dead=False)
                            _tgt = min(grid, key=lambda x: abs(x - _r))
                            if _fl is not None:
                                _tgt = max(_tgt, _fl)
                            self.cohort10_current_action = _tgt
                            return self.cohort10_current_action
                        if str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "util_zones":
                            # ADDED 2026-11-09 (user): utilisation STATES (zones), each with its own range of APRs (COHORT5_DEF_ZONES = (utilisation upper bound, low APR, high APR)).
                            # Inside the zone's range: a quote that won a loan since the last decision moves one step UP, a quote that won none moves one step DOWN.
                            # In the LAST zone only rates ABOVE the current break-even (lowest APR with a positive live expected profit) are allowed.
                            _u = float(self.utilization)
                            _zones = tuple(getattr(cfg, "COHORT5_DEF_ZONES", ((0.10, 3.0, 6.0), (0.30, 6.0, 12.0), (1.01, 12.0, 30.0))))
                            _zi = next((i for i, z in enumerate(_zones) if _u < z[0]), len(_zones) - 1)
                            _zlo, _zhi = _zones[_zi][1], _zones[_zi][2]
                            _allowed = [x for x in grid if _zlo - 1e-9 <= x <= _zhi + 1e-9]
                            if _zi == len(_zones) - 1:
                                _fl = self.def_lowest_positive_rate(skip_dead=False)
                                _allowed = [x for x in _allowed if _fl is not None and x >= _fl] or [_allowed[-1]]
                            _ih = min(range(len(_allowed)), key=lambda i: abs(_allowed[i] - held))
                            _ih = min(_ih + 1, len(_allowed) - 1) if had_loans else max(_ih - 1, 0)
                            self.cohort10_current_action = _allowed[_ih]
                            return self.cohort10_current_action
                        if str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "util_days":
                            # ADDED 2026-11-09 (user): the break-even APR (lowest APR with a positive live expected profit) is the floor. If the utilisation stayed below
                            # COHORT5_DEF_UTIL_LOW (30%) for COHORT5_DEF_UTIL_DAYS (5) days at the held APR -> one step DOWN; above COHORT5_DEF_UTIL_HIGH (60%) for 5 days -> one step UP;
                            # otherwise hold. Never below the floor. The 5-day clock restarts whenever the APR changes.
                            _now = float(self.cohort10_now)
                            _fl = self.def_lowest_positive_rate(skip_dead=False)
                            _lo_u = float(getattr(cfg, "COHORT5_DEF_UTIL_LOW", 0.30)); _hi_u = float(getattr(cfg, "COHORT5_DEF_UTIL_HIGH", 0.60)); _nd = float(getattr(cfg, "COHORT5_DEF_UTIL_DAYS", 5.0))
                            if self.__dict__.get("_ud_rate") != held or "_ud_hist" not in self.__dict__:
                                self._ud_rate = held; self._ud_since = _now; self._ud_hist = []
                            self._ud_hist.append((_now, float(self.utilization)))
                            _recent = [u_ for t_, u_ in self._ud_hist if t_ >= _now - _nd]
                            _full = (_now - self._ud_since) >= _nd - 1e-9
                            _act = held
                            if _fl is None:
                                if _mq and not self.__dict__.get("_neg_stepped", False):
                                    _act = next((x for x in grid if x > held), held)
                                    self._neg_stepped = True
                            else:
                                self._neg_stepped = False
                                if _full and _recent and max(_recent) < _lo_u:
                                    _act = next((x for x in reversed(grid) if x < held), held)
                                    if getattr(cfg, "COHORT5_DEF_DRY_RELEASE", True):
                                        self._ud_released = True      # ADDED 2026-11-09 (user): after 5 dry days the lender may go BELOW the break-even, one step per 5 days
                                elif _full and _recent and min(_recent) > _hi_u:
                                    _act = next((x for x in grid if x > held), held)
                                if had_loans:
                                    self._ud_released = False         # a loan was won: the break-even floor applies again
                                if not self.__dict__.get("_ud_released", False):
                                    _act = max(_act, _fl)
                            self.cohort10_current_action = max(_act, float(getattr(cfg, "COHORT5_DEF_MIN_APR", 0.0)))
                            return self.cohort10_current_action
                        if str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "util_step":
                            # ADDED 2026-11-09 (user): the break-even APR (lowest APR with a positive live expected profit) is calculated first and is the floor.
                            # Utilisation above COHORT5_DEF_UTIL_UP (50%) -> one step UP from the held APR; otherwise one step DOWN, never below the floor.
                            _fl = self.def_lowest_positive_rate(skip_dead=False)
                            if _fl is None:
                                if _mq and not self.__dict__.get("_neg_stepped", False):
                                    self.cohort10_current_action = next((x for x in grid if x > held), held)
                                    self._neg_stepped = True
                                else:
                                    self.cohort10_current_action = held
                            else:
                                self._neg_stepped = False
                                _up = float(self.utilization) > float(getattr(cfg, "COHORT5_DEF_UTIL_UP", 0.5))
                                _t = next((x for x in grid if x > held), held) if _up else next((x for x in reversed(grid) if x < held), held)
                                self.cohort10_current_action = max(_t, _fl)
                            return self.cohort10_current_action
                        if str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) in ("ladder_floor", "max_accept"):
                            # ADDED 2026-11-08 (user): FLOOR = the lowest APR with a positive live expected profit. A quote that won a loan since the last decision
                            # moves ONE step up, a quote that won none moves ONE step down, never below the floor (so never to a negative expected profit).
                            _fl = self.def_lowest_positive_rate(skip_dead=False)      # CHANGED 2026-11-08: the floor ignores the 'nobody accepts' filter (it froze the quote at 30%)
                            if str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "max_accept":
                                # ADDED 2026-11-08 (user): among the APRs with a POSITIVE live expected profit quote the one with the HIGHEST probability of acceptance
                                # (won / bids); ties -> the lowest APR. An APR with fewer than COHORT5_DEF_ACC_MIN_BIDS bids has no reliable acceptance yet and counts as 1.0,
                                # so the lowest untested positive APR is tried first. Expected profit is NOT multiplied by the probability.
                                _cand = {}
                                for _a in grid:
                                    _e = self.def_exp_profit(_a)
                                    if _e is not None and _e > 0.0:
                                        _b = _acc_.get(_a)
                                        _cand[_a] = _b[2] if (_b and _b[0] >= int(getattr(cfg, "COHORT5_DEF_ACC_MIN_BIDS", 5))) else 1.0
                                if _cand:
                                    self._neg_stepped = False
                                    self.cohort10_current_action = max(_cand, key=lambda a: (_cand[a], -a))
                                elif _mq and not self.__dict__.get("_neg_stepped", False):
                                    self.cohort10_current_action = next((x for x in grid if x > held), held)
                                    self._neg_stepped = True
                                else:
                                    self.cohort10_current_action = held
                                return self.cohort10_current_action
                            if _fl is None:
                                if _mq and not self.__dict__.get("_neg_stepped", False):
                                    self.cohort10_current_action = next((x for x in grid if x > held), held)
                                    self._neg_stepped = True
                                else:
                                    self.cohort10_current_action = held
                            else:
                                self._neg_stepped = False
                                _t = next((x for x in grid if x > held), held) if had_loans else next((x for x in reversed(grid) if x < held), held)
                                self.cohort10_current_action = max(_t, _fl)
                            return self.cohort10_current_action
                        if getattr(cfg, "COHORT5_DEF_LIVE_EXPECTED", True):
                            # ADDED 2026-11-08 (user): the expected profit is re-calculated at EVERY decision from all loans closed so far; quote the lowest APR
                            # whose expected profit (k x a - default rate x average default amount) is positive. Mean-profit Q table is kept for display.
                            _live = self.def_lowest_positive_rate()
                            if str(getattr(cfg, "COHORT5_DEF_PICK", "accept_x_expected")) == "accept_x_expected":
                                # ADDED 2026-11-08 (user): Q(a) = probability of acceptance(a) x live expected profit(a); only APRs with a POSITIVE expected profit
                                # and at least COHORT5_DEF_ACC_MIN_BIDS bids are candidates; quote the APR with the HIGHEST Q.
                                _qa = {}
                                for _a in self._cohort_actions():
                                    _e = self.def_exp_profit(_a)
                                    if _e is not None and _e > 0.0 and _a in _acc_ and _acc_[_a][0] >= int(getattr(cfg, "COHORT5_DEF_ACC_MIN_BIDS", 5)):
                                        _qa[_a] = _acc_[_a][2] * _e
                                self.__dict__["_def_axe"] = _qa
                                _live = max(_qa, key=lambda a: (_qa[a], -a)) if _qa else _live
                            _pos = [_live] if _live is not None else []
                        if _pos:
                            self._neg_stepped = False
                            self.cohort10_current_action = min(_pos)
                            if random.random() < float(getattr(cfg, "COHORT5_DEF_UP_PROB", 0.05)) and str(getattr(cfg, "COHORT5_DEF_PICK", "accept_x_expected")) != "accept_x_expected":
                                self.cohort10_current_action = next((x for x in grid if x > self.cohort10_current_action), self.cohort10_current_action)
                        elif _mq:
                            if not self.__dict__.get("_neg_stepped", False):
                                self.cohort10_current_action = next((x for x in grid if x > held), held)
                                self._neg_stepped = True
                            else:
                                self.cohort10_current_action = held
                        else:
                            self.cohort10_current_action = held
                        self.cohort10_current_action = self.def_never_negative(self.cohort10_current_action)
                        return self.cohort10_current_action
                    _eq = self.def_expected_q()
                    _low = self.def_lowest_positive_rate() if str(getattr(cfg, "COHORT5_DEF_SELECT", "lowest_positive")) == "lowest_positive" else None
                    if _low is not None:
                        # CHANGED 2026-11-08 (user): quote the APR with the lowest positive expected profit
                        self._neg_stepped = False
                        self.cohort10_current_action = _low
                        if random.random() < float(getattr(cfg, "COHORT5_DEF_UP_PROB", 0.05)):
                            self.cohort10_current_action = next((x for x in grid if x > self.cohort10_current_action), self.cohort10_current_action)
                    elif _eq and max(_eq.values()) < 0.0:
                        # ADDED 2026-11-08 (user): every Q is negative -> move ONE step up from the rate now quoted and stay there while every Q stays negative
                        if not self.__dict__.get("_neg_stepped", False):
                            self.cohort10_current_action = next((x for x in grid if x > held), held)
                            self._neg_stepped = True
                        else:
                            self.cohort10_current_action = held
                    elif _eq:
                        self._neg_stepped = False
                        self.cohort10_current_action = max(_eq, key=lambda a: (_eq[a], a))
                        if random.random() < float(getattr(cfg, "COHORT5_DEF_UP_PROB", 0.05)):
                            self.cohort10_current_action = next((x for x in grid if x > self.cohort10_current_action), self.cohort10_current_action)
                    else:
                        self.cohort10_current_action = held
                    return self.cohort10_current_action
                if str(getattr(cfg, "COHORT5_DEF_Q_MODE", "history")) == "history":
                    # CHANGED 2026-11-08 (user): no time window; Q = defaulted loans / closed loans of the APR over the WHOLE history
                    _hist = self.__dict__.get("_def_hist", {})
                    _cands = {a: h_[0] / h_[1] for a, h_ in _hist.items() if h_[1] > 0}
                elif str(getattr(cfg, "COHORT5_DEF_Q_MODE", "history")) == "count":
                    # CHANGED 2026-11-08 (user): compare the NUMBER of loans that defaulted in the window (not the share)
                    _cands = {a: sum(p_[1] for p_ in _tb[a]) for a in observed if _tb.get(a)}
                else:
                    _cands = {a: v for a, v in observed.items() if _tb.get(a)}
                if _cands:
                    self.cohort10_current_action = min(_cands, key=lambda a: (_cands[a], -a))
                    if random.random() < float(getattr(cfg, "COHORT5_DEF_UP_PROB", 0.05)):
                        # ADDED 2026-11-08 (user): COHORT5_DEF_UP_PROB (5%) of the time try the grid step just above the lowest-default APR
                        self.cohort10_current_action = next((x for x in grid if x > self.cohort10_current_action), self.cohort10_current_action)
                else:
                    self.cohort10_current_action = held
                return self.cohort10_current_action
            if choice == "thompson":
                # ADDED 2026-11-05 (review concern 4): Thompson sampling over the SAME APR grid, window and ladder start as Recency RL.
                # Each APR with at least one closed loan has a Gaussian belief about its mean loan return: prior mean/weight and reward
                # standard deviation from design_config.THOMPSON_*, data = the last COHORT5_RECENCY_WINDOW closed-loan returns at that APR
                # (self._cohort10_recent). One draw per APR; the APR with the highest draw is quoted. Only the greedy rule changes:
                # the epsilon exploration above and everything else stay as in Recency RL. Select it with COHORT_RECENCY_CHOICE = "thompson".
                recent = self.__dict__.get("_cohort10_recent", {})
                prior_weight = float(cfg.THOMPSON_PRIOR_WEIGHT)
                # CHANGED 2026-11-05: rewards are in rupees, so the belief spread uses the observed standard deviation of the window
                # (pooled over all APRs when an APR has fewer than 2 loans) instead of the fixed 0.05 of design_config, which was far too small
                # and made the earlier Thompson runs almost purely greedy. Prior mean and weight still come from design_config.
                allv = [v for a_ in observed for v in (recent.get(a_) or [])]
                pooled = float(np.std(allv)) if len(allv) > 1 else 1.0
                best_action, best_draw = None, float("-inf")
                for action in observed:
                    buf = recent.get(action) or []
                    n = len(buf)
                    mean = (prior_weight * float(cfg.THOMPSON_PRIOR_MEAN) + sum(buf)) / (prior_weight + n)
                    sd = float(np.std(buf)) if n > 1 else pooled
                    draw = random.gauss(mean, max(sd, 1e-9) / math.sqrt(prior_weight + n))
                    if draw > best_draw:
                        best_action, best_draw = action, draw
                self.cohort10_current_action = best_action
                return self.cohort10_current_action
            if choice in ("linucb", "linucb_all"):
                # ADDED 2026-11-05 (review concern 4): LinUCB over the SAME APR grid, window and ladder start as Recency RL.
                # Arm = APR. Context x = [1, lender utilisation]. Per APR a ridge regression of the last COHORT5_RECENCY_WINDOW closed-loan
                # profits (rescaled by their pooled standard deviation) on x; score = theta.x + alpha * sqrt(x' A^-1 x); highest score is quoted.
                # Only the greedy rule changes; epsilon exploration and the ladder are as in Recency RL. Select: COHORT_RECENCY_CHOICE = "linucb".
                pairs = self.__dict__.get("_cohort10_pairs", {})
                allv = [y for a_ in observed for (_, y) in (pairs.get(a_) or [])]
                scale = float(np.std(allv)) if len(allv) > 1 else 1.0
                scale = scale if scale > 1e-9 else 1.0
                x = np.array([1.0, 1.0 - self.wallet / max(1.0, self.capital)])
                ridge = LINUCB_APR_RIDGE
                alpha_ucb = LINUCB_APR_ALPHA
                # "linucb_all": every grid APR competes; an APR with no closed loan has A = ridge*I, b = 0, so its score is the full
                # exploration bonus alpha*sqrt(x'x) and untried APRs are tried (standard optimism). "linucb": only APRs with closed loans compete.
                candidates = list(self.cohort10_q) if choice == "linucb_all" else list(observed)
                best_action, best_score = None, float("-inf")
                for action in candidates:
                    A = ridge * np.eye(2); bvec = np.zeros(2)
                    for (u_, y_) in (pairs.get(action) or []):
                        xv = np.array([1.0, u_]); A += np.outer(xv, xv); bvec += (y_ / scale) * xv
                    Ainv = np.linalg.inv(A)
                    score = float((Ainv @ bvec) @ x + alpha_ucb * math.sqrt(max(0.0, float(x @ Ainv @ x))))
                    if score > best_score:
                        best_action, best_score = action, score
                self.cohort10_current_action = best_action
                return self.cohort10_current_action
            if choice == "highest_positive":
                # Greedy choice uses realised gains; without a positive Q,
                # probe upward independently of later bid outcomes.
                positive = [action for action, value in observed.items() if value > 0.0]
                if positive:
                    self.cohort10_current_action = max(positive)
                    if self.reexplore and random.random() < float(getattr(cfg, "COHORT5_CAUTIOUS10_UP_PROB", 0.25)):
                        # ADDED 2026-11-07 (cautious10): with probability COHORT5_CAUTIOUS10_UP_PROB (25%) quote the next APR above the best positive one
                        self.cohort10_current_action = next((x for x in grid if x > self.cohort10_current_action), self.cohort10_current_action)
                elif self.reexplore:
                    # CHANGED 2026-11-07 (cautious10): no positive Q -> quote the grid step just above the HIGHEST APR whose Q is negative
                    # (user rule). Every-Q-exactly-0 still restarts the ladder (handled earlier).
                    _neg = [a for a, v in observed.items() if v < 0.0]
                    _floor = next((x for x in grid if x > max(_neg)), max(_neg)) if _neg else grid[0]
                    # CHANGED 2026-11-07 (user): quote won -> one step up; no quote won -> one step down; never below _floor
                    if had_loans:
                        _t = held   # CHANGED (user): no step up without a positive Q
                    else:
                        _t = next((x for x in reversed(grid) if x < held), held)
                    self.cohort10_current_action = max(_t, _floor)
                else:
                    self.cohort10_current_action = next((action for action in grid if action > held), held)
                return self.cohort10_current_action
            if choice == "lowest_positive":
                # Prefer the cheapest profitable action. With no profitable
                # action, try the grid step above the highest observed loss.
                positive = [action for action, value in observed.items() if value > 0.0]
                if positive:
                    self.cohort10_current_action = min(positive)
                else:
                    negative = [action for action, value in observed.items() if value < 0.0]
                    if negative:
                        highest_negative = max(negative)
                        self.cohort10_current_action = next(
                            (action for action in grid if action > highest_negative), held
                        )
                return self.cohort10_current_action
            best_q = max(observed.values())
            tied = [action for action, value in observed.items() if value == best_q]
            tie_break = getattr(cfg, "COHORT5_TIE_BREAK", "lowest")
            if tie_break == "highest":
                next_action = max(tied)
            elif tie_break == "stay":     # keep the APR already held if it is among the best, else the highest
                next_action = held if held in tied else max(tied)
            elif tie_break == "up":       # keep the held APR if tied for best, else the tied APR just above it
                if held in tied:
                    next_action = held
                else:
                    higher = [action for action in tied if action > held]
                    next_action = min(higher) if higher else max(tied)
            else:
                next_action = min(tied)
        self.cohort10_current_action = next_action
        return next_action

    def actions_for_state(self, state: tuple[int, ...] | None) -> tuple[float, ...]:
        # ADDED 2026-10-27: per-utilization-state action menus. When
        # cfg.APR_STATE_ACTION_SETS has an entry for this state's utilization
        # bucket (state[0]), the financier may only ever choose an APR from
        # that smaller set -- e.g. state 0 (low utilization) restricted to
        # {3,5,7}, state 1 (medium) to {8,10,12}, state 2 (high) to
        # {13,14,15} -- instead of the full grid. Falls back to the full
        # self.pure_rl_apr_actions grid when state is None (not yet known) or
        # when no restriction is configured for that state (or at all, if
        # cfg.APR_STATE_ACTION_SETS is empty/None).
        if state is not None and cfg.APR_STATE_ACTION_SETS and not _TENOR_STATE:
            restricted = cfg.APR_STATE_ACTION_SETS.get(state[0])
            if restricted:
                return restricted
        # ADDED 2026-11-15 per chat ("let us fix the apr in these: below -0.2 apr should be 25 to 30,
        # -0.2 to -0.1 20 to 30, 0 to -0.1 18 to 30"): in a LOSS state only the high end of the
        # ladder may be quoted. state[1] is the net-profit bin of net_profit_bin(), so bins 0/1/2
        # are "below -0.2%", "-0.2..-0.1%" and "-0.1..0%" with the default grid. Configured in
        # design_config.NET_PROFIT_LOSS_APR_RANGES (env NET_PROFIT_LOSS_APR_RANGES; "" switches it off).
        loss_ranges = None if _NET_LOSS_STATE else getattr(cfg, "NET_PROFIT_LOSS_APR_RANGES", None)   # the loss-state menus are keyed by net-PROFIT bins: off in the net loss state
        span = None
        if state is not None and len(state) > 1 and loss_ranges:
            span = loss_ranges.get(state[1])
        if span is None and state is not None:
            # ADDED 2026-11-15 per chat ("in 0-0.33 limit apr for positive profit make it 3-15 then
            # 6-24 and 9-30"): while profit is 0% or above, the utilisation bin (state[0]) sets the
            # menu -- cheap when capital is spare, dear when it is tight.
            util_ranges = None if _TENOR_STATE else getattr(cfg, "POSITIVE_UTIL_APR_RANGES", None)   # state[0] is the tenor bin in the tenor state
            if util_ranges:
                span = util_ranges.get(state[0])
        if span:
            lo, hi = span
            allowed = tuple(a for a in self.pure_rl_apr_actions if lo <= a <= hi)
            if allowed:
                return allowed
        return self.pure_rl_apr_actions

    def pure_rl_actions(self, state: tuple[int, ...] | None = None) -> dict[float, float]:
        return {
            apr: 0.0
            for apr in self.actions_for_state(state)
        }

    def _apr_action_nearest_middle(self, candidates) -> float:
        # ADDED 2026-10-27: picks the candidate closest to the middle of the
        # CANDIDATE set itself (not the full grid) -- ties broken toward the
        # lower APR. Used wherever a tie or a cold-start "try this one first"
        # choice previously defaulted to min(candidates) -- i.e. always
        # starting exploration at the lowest APR available. Starting from the
        # middle instead means the very first few quotes a fresh
        # pure_rl/pure_ucb1 financier makes in a new state are centred in
        # that state's own action range, not pinned to its cheapest rate.
        # CHANGED 2026-10-27 (state-restricted action menus): "middle" is now
        # computed from the candidates passed in, not from the full
        # self.pure_rl_apr_actions grid -- candidates here are already
        # whatever a given state's own action menu allows (see
        # actions_for_state()), so each state centres on its OWN menu's
        # middle, not a point from a different state's range.
        actions_sorted = sorted(candidates)
        n = len(actions_sorted)
        if n % 2 == 1:
            mid_value = actions_sorted[n // 2]
        else:
            mid_value = (actions_sorted[n // 2 - 1] + actions_sorted[n // 2]) / 2.0
        return min(candidates, key=lambda a: (abs(a - mid_value), a))

    def choose_pure_rl_apr(
        self,
        state: tuple[int, ...],
        current_day: int,
        allowed_actions: set[float] | None = None,
    ) -> float:
        actions = self.pure_rl_q.setdefault(state, self.pure_rl_actions(state))
        candidate_actions = [
            action
            for action in actions
            if allowed_actions is None or action in allowed_actions
        ]
        if not candidate_actions:
            candidate_actions = list(actions)
        if random.random() < self.effective_apr_epsilon(current_day):
            return random.choice(candidate_actions)
        best_value = max(actions[action] for action in candidate_actions)
        best_actions = [action for action in candidate_actions if actions[action] == best_value]
        return self._apr_action_nearest_middle(best_actions)

    def update_pure_rl_q_value(
        self,
        state: tuple[int, ...] | None,
        action: float | None,
        reward: float,
        current_day: int | None = None,
        baseline_override: float | None = None,
        # Diagnostic tag consumed by reward_ablation_extras; the normal
        # learner deliberately ignores it.
        reward_phase: str | None = None,
    ) -> None:
        if state is None or action is None:
            return
        if (
            current_day is not None
            and self.apr_training_end_day is not None
            and current_day > self.apr_training_end_day
        ):
            return
        if (
            self.apr_freeze_after_updates is not None
            and self.apr_q_update_count >= self.apr_freeze_after_updates
        ):
            return
        self.latest_apr_rl_reward = reward
        actions = self.pure_rl_q.setdefault(state, self.pure_rl_actions(state))
        if action not in actions:
            actions[action] = 0.0
        # ADDED 2026-10-27: baseline_override, when given (realized/closure
        # updates only -- see issue_loan/repayment_process), replaces the
        # usual "old_q = whatever's currently stored" with the Q-value as it
        # stood right BEFORE this same loan's projected-reward update at
        # issue. That means the projected update's effect on the stored
        # Q-value is entirely superseded at closure, rather than the two
        # updates compounding: one loan contributes exactly one net change
        # to Q, based on the realized outcome, as if the projected step had
        # never touched the table. Without this (baseline_override=None,
        # the normal case -- lost-bid/decline rewards, or realized updates
        # when this isn't wired up), behaviour is unchanged: old_q is read
        # fresh from the table as always.
        old_q = actions[action] if baseline_override is None else baseline_override
        counts = self.pure_rl_visit_counts.setdefault(
            state, {candidate: 0 for candidate in self.actions_for_state(state)}
        )
        count = counts.get(action, 0) + 1
        counts[action] = count
        actions[action] = old_q + self.apr_alpha * (reward - old_q)
        self.apr_q_update_count += 1
        if (
            self.apr_freeze_after_updates is not None
            and self.apr_q_update_count >= self.apr_freeze_after_updates
            and self.apr_training_complete_day is None
            and current_day is not None
        ):
            self.apr_training_complete_day = int(current_day)

    def choose_pure_ucb1_apr(
        self,
        state: tuple[int, ...] | None,
        current_day: int | None = None,
    ) -> float:
        """UCB1 action selection for the "pure_ucb1" strategy only.

        Does not read or write pure_rl_q / pure_rl_visit_counts / epsilon --
        fully independent of pure_rl's epsilon-greedy selection.
        """
        actions = self.pure_ucb1_q.setdefault(state, self.pure_rl_actions(state))
        counts = self.pure_ucb1_visit_counts.setdefault(
            state, {candidate: 0 for candidate in self.actions_for_state(state)}
        )
        # Classic UCB1 cold start: try every action at this state once before
        # trusting any confidence bound (sqrt(ln(t)/0) is undefined otherwise).
        # CHANGED 2026-10-27: the untried action tried first (and the final
        # tie-break below) is now the one nearest the middle of the action
        # grid, not always the lowest APR.
        untried = [a for a in actions if counts.get(a, 0) == 0]
        if untried:
            return self._apr_action_nearest_middle(untried)
        total_visits = sum(counts[a] for a in actions)
        log_term = math.log(total_visits)

        def ucb_value(a: float) -> float:
            return actions[a] + UCB1_REWARD_RANGE * math.sqrt(2.0 * log_term / counts[a])

        best_value = max(ucb_value(a) for a in actions)
        best_actions = [a for a in actions if ucb_value(a) == best_value]
        return self._apr_action_nearest_middle(best_actions)

    def update_pure_ucb1_q_value(
        self,
        state: tuple[int, ...] | None,
        action: float | None,
        reward: float,
        current_day: int | None = None,
    ) -> None:
        """True running-mean Q-update for "pure_ucb1" -- NOT alpha-based
        replacement like update_pure_rl_q_value. No training-freeze gating:
        UCB1's own shrinking exploration bonus (1/sqrt(n)) is its stopping
        mechanism, so apr_training_end_day / apr_freeze_after_updates (which
        pure_rl uses) are intentionally not checked here.
        """
        if state is None or action is None:
            return
        self.latest_apr_rl_reward = reward
        actions = self.pure_ucb1_q.setdefault(state, self.pure_rl_actions(state))
        if action not in actions:
            actions[action] = 0.0
        counts = self.pure_ucb1_visit_counts.setdefault(
            state, {candidate: 0 for candidate in self.actions_for_state(state)}
        )
        count = counts.get(action, 0) + 1
        counts[action] = count
        old_mean = actions[action]
        actions[action] = old_mean + (reward - old_mean) / count

    # =========================================================================
    # "pure_rl_smooth" -- a separate, continuous-output base-rate learner
    # (ADDED 2026-10-27). See the PURE_RL_STRATEGIES/APR_SMOOTH_CURVES
    # comments above for the design: it picks one of a handful of candidate
    # (low, high) straight-line curves via epsilon-greedy Q-learning (same
    # alpha-blend update and epsilon schedule as pure_rl), but the APR it
    # actually quotes is apr_from_smooth_curve() evaluated at the financier's
    # CURRENT utilization -- continuous output, not a discrete grid value.
    # =========================================================================
    def pure_rl_smooth_actions(self) -> dict[int, float]:
        return {i: 0.0 for i in range(len(self.pure_rl_smooth_curves))}

    def choose_pure_rl_smooth_curve(self, current_day: int) -> int:
        if not self.pure_rl_smooth_q:
            self.pure_rl_smooth_q = self.pure_rl_smooth_actions()
        indices = list(self.pure_rl_smooth_q.keys())
        if random.random() < self.effective_apr_epsilon(current_day):
            return random.choice(indices)
        best_value = max(self.pure_rl_smooth_q[i] for i in indices)
        best_indices = [i for i in indices if self.pure_rl_smooth_q[i] == best_value]
        return self._apr_action_nearest_middle(best_indices)

    def apr_from_smooth_curve(self, curve_idx: int, utilization: float) -> float:
        low, high = self.pure_rl_smooth_curves[curve_idx]
        utilization = clamp(utilization, 0.0, 1.0)
        return clamp(low + (high - low) * utilization, self.min_apr, self.max_apr)

    def update_pure_rl_smooth_q_value(
        self,
        curve_idx: int | None,
        reward: float,
        current_day: int | None = None,
        baseline_override: float | None = None,
        # Diagnostic tag consumed by reward_ablation_extras; the normal
        # learner deliberately ignores it.
        reward_phase: str | None = None,
        # Explicit closure context used by alternative posterior learners.
        loan_context: "Loan | None" = None,
    ) -> None:
        if curve_idx is None:
            return
        if (
            current_day is not None
            and self.apr_training_end_day is not None
            and current_day > self.apr_training_end_day
        ):
            return
        if (
            self.apr_freeze_after_updates is not None
            and self.apr_q_update_count >= self.apr_freeze_after_updates
        ):
            return
        self.latest_apr_rl_reward = reward
        if not self.pure_rl_smooth_q:
            self.pure_rl_smooth_q = self.pure_rl_smooth_actions()
        if curve_idx not in self.pure_rl_smooth_q:
            self.pure_rl_smooth_q[curve_idx] = 0.0
        old_q = self.pure_rl_smooth_q[curve_idx] if baseline_override is None else baseline_override
        count = self.pure_rl_smooth_visit_counts.get(curve_idx, 0) + 1
        self.pure_rl_smooth_visit_counts[curve_idx] = count
        self.pure_rl_smooth_q[curve_idx] = old_q + self.apr_alpha * (reward - old_q)
        self.apr_q_update_count += 1
        if (
            self.apr_freeze_after_updates is not None
            and self.apr_q_update_count >= self.apr_freeze_after_updates
            and self.apr_training_complete_day is None
            and current_day is not None
        ):
            self.apr_training_complete_day = int(current_day)

    def normalize_loan_reward(self, reward_amount: float, principal: float) -> float:
        raw_reward = reward_amount / max(1.0, principal)
        return clamp(raw_reward / (1.0 + abs(raw_reward)), -1.0, 1.0)

    def loss_averse_realized_reward(self, reward_amount: float, principal: float) -> float:
        # ADDED 2026-10-27: a realized (at loan closure) reward that comes out
        # negative after normalization is scaled by
        # cfg.APR_NEGATIVE_REALIZED_REWARD_MULTIPLIER (default 2x) and
        # re-clamped to [-1, 1] -- a loss-averse shaping applied only to
        # realized rewards (not projected/competitive-loss/decline rewards,
        # which are left as-is). A positive realized reward is unaffected.
        normalized = self.normalize_loan_reward(reward_amount, principal)
        if normalized < 0.0:
            return clamp(normalized * cfg.APR_NEGATIVE_REALIZED_REWARD_MULTIPLIER, -1.0, 1.0)
        return normalized

    def borrower_premium_rl_actions(self) -> dict[float, float]:
        return {premium: 0.0 for premium in self.borrower_premium_actions}

    def effective_borrower_epsilon(self, borrower: "Borrower") -> float:
        if self.borrower_epsilon_decay_mode == "updates":
            if self.borrower_epsilon_target_updates <= 0:
                return self.borrower_epsilon_min
            if self.borrower_epsilon <= 0.0 or self.borrower_epsilon_min <= 0.0:
                raise ValueError("Borrower epsilon values must be positive for update-based decay")
            progress = min(
                1.0,
                max(0.0, self.borrower_q_update_count / self.borrower_epsilon_target_updates),
            )
            epsilon = self.borrower_epsilon * (
                (self.borrower_epsilon_min / self.borrower_epsilon) ** progress
            )
            return max(self.borrower_epsilon_min, epsilon)
        if self.borrower_epsilon_decay_mode != "closed_loans":
            raise ValueError(
                f"Unknown borrower epsilon decay mode {self.borrower_epsilon_decay_mode!r}; "
                "expected 'updates' or 'closed_loans'"
            )
        stats = self.borrower_stats.get(borrower.name, {})
        closed_loans = stats.get("closed", 0.0)
        return max(self.borrower_epsilon_min, self.borrower_epsilon * (self.borrower_epsilon_decay ** (closed_loans / 10.0)))

    def borrower_rl_state(self, borrower: "Borrower") -> tuple[int, ...]:
        # CHANGED 2026-10-27: cuts now come from design_config.py
        # (cfg.BORROWER_PROFIT_BUCKET_CUTS) instead of a hardcoded 5-cut/
        # 6-bucket list -- reduced to 2 cuts/3 buckets. Cold-start (no
        # closed-loan history yet) now returns the MIDDLE bucket for
        # whatever cut count is configured, rather than a value (2) that
        # was only "the middle" for the old 6-bucket layout.
        cuts = cfg.BORROWER_PROFIT_BUCKET_CUTS
        cold_start_bucket = len(cuts) // 2
        stats = self.borrower_stats.get(borrower.name)
        if not stats or stats["closed"] == 0:
            return (cold_start_bucket,)
        net_profit_ratio = stats.get("ewma_profit_ratio", 0.0)
        return (bucket(net_profit_ratio, cuts),)

    def choose_borrower_risk_premium(self, borrower: "Borrower") -> tuple[float, float, tuple[int, ...]]:
        state = self.borrower_rl_state(borrower)
        actions = self.borrower_premium_q.setdefault(state, self.borrower_premium_rl_actions())
        candidate_actions = list(actions)
        if random.random() < self.effective_borrower_epsilon(borrower):
            premium_action = random.choice(candidate_actions)
        else:
            best_value = max(actions[action] for action in candidate_actions)
            best_actions = [action for action in candidate_actions if actions[action] == best_value]
            premium_action = random.choice(best_actions)
        risk_premium = clamp(
            premium_action,
            self.borrower_min_risk_premium,
            self.borrower_max_risk_premium,
        )
        self.borrower_current_risk_premium[borrower.name] = risk_premium
        return risk_premium, premium_action, state

    def choose_borrower_wholesaler_premium(self, borrower: "Borrower") -> tuple[float, float]:
        """Choose the lowest visited premium with positive average profit.

        Unvisited actions remain unassigned.  The learner starts at the
        configured initial premium; after observations it selects the premium
        If no visited premium is profitable, retain the configured initial
        premium.
        """
        actions = self.borrower_wholesaler_q.setdefault(
            borrower.name,
            {action: None for action in self.borrower_premium_rl_actions()},
        )
        visits = self.borrower_wholesaler_visit_counts.setdefault(borrower.name, {})
        visited = [action for action in actions if visits.get(action, 0) > 0 and actions[action] is not None]
        if not visited:
            action = min(actions, key=lambda candidate: abs(candidate - cfg.BORROWER_RL_WHOLESALER_INITIAL_PREMIUM))
        else:
            profitable = [action for action in visited if float(actions[action]) > 0.0]
            if profitable:
                action = min(profitable)
            else:
                # Do not deliberately select a known negative-Q premium.
                # Explore an unvisited action first; only fall back to the
                # initial action when every premium has been observed.
                unvisited = [action for action in actions if action not in visited]
                action = (
                    min(unvisited, key=lambda candidate: abs(candidate - cfg.BORROWER_RL_WHOLESALER_INITIAL_PREMIUM))
                    if unvisited
                    else max(visited, key=lambda candidate: float(actions[candidate]))
                )
        visits.setdefault(action, 0)
        return clamp(action, self.borrower_min_risk_premium, self.borrower_max_risk_premium), action

    def update_borrower_wholesaler_q(self, current_day: int) -> None:
        """Apply any legacy pending observations at a scheduled boundary."""
        interval = max(1, int(cfg.BORROWER_RL_WHOLESALER_UPDATE_DAYS))
        if current_day - self.borrower_wholesaler_last_update_day < interval:
            return
        for borrower_name, actions in self.borrower_wholesaler_pending_rewards.items():
            table = self.borrower_wholesaler_q.setdefault(
                borrower_name,
                {action: None for action in self.borrower_premium_rl_actions()},
            )
            for action, rewards in actions.items():
                if not rewards:
                    continue
                visits = self.borrower_wholesaler_visit_counts.setdefault(borrower_name, {})
                old_q = table.get(action)
                worst_loss = min(0.0, min(rewards))
                batch_count = len(rewards)
                # Legacy pending observations use average realised profit.
                # Unvisited actions remain None rather than being treated as
                # observed zero-profit actions.
                table[action] = worst_loss if old_q is None else min(old_q, worst_loss)
                visits[action] = visits.get(action, 0) + batch_count
        self.borrower_wholesaler_pending_rewards.clear()
        self.borrower_wholesaler_last_update_day = current_day
        self.borrower_q_update_count += 1

    # =========================================================================
    # "rl_smooth" borrower screening -- a separate, continuous-output
    # screening learner (ADDED 2026-10-27). See the VALID_WHOLESALER_POLICIES
    # / BORROWER_SMOOTH_* comments above for the design.
    # =========================================================================
    def choose_borrower_smooth_curve(self, borrower: "Borrower") -> int:
        if not self.borrower_smooth_q:
            self.borrower_smooth_q = {i: 0.0 for i in range(len(self.borrower_smooth_curves))}
        indices = list(self.borrower_smooth_q.keys())
        if random.random() < self.effective_borrower_epsilon(borrower):
            return random.choice(indices)
        best_value = max(self.borrower_smooth_q[i] for i in indices)
        best_indices = [i for i in indices if self.borrower_smooth_q[i] == best_value]
        return self._apr_action_nearest_middle(best_indices)

    def premium_from_smooth_curve(self, curve_idx: int, borrower: "Borrower") -> float:
        # Borrower.loans contains loans from every financier, and this method
        # aggregates all completed entries. Only the pricing input is shared;
        # update_borrower_learning() still rewards this learner solely from the
        # outcome of the loan it issued.
        profit_ratio = float(borrower.compute_portfolio_performance()["profit_pct"])
        low_bound, high_bound = cfg.BORROWER_SMOOTH_PROFIT_RANGE
        normalized = clamp(
            (profit_ratio - low_bound) / max(1e-9, (high_bound - low_bound)), 0.0, 1.0
        )
        low, high = self.borrower_smooth_curves[curve_idx]
        # Worse profit history (normalized near 0) -> premium near "high";
        # better history (normalized near 1) -> premium near "low".
        premium = high - (high - low) * normalized
        return clamp(premium, self.borrower_min_risk_premium, self.borrower_max_risk_premium)

    def choose_borrower_smooth_premium(self, borrower: "Borrower") -> tuple[float, float, int]:
        curve_idx = self.choose_borrower_smooth_curve(borrower)
        risk_premium = self.premium_from_smooth_curve(curve_idx, borrower)
        self.borrower_current_risk_premium[borrower.name] = risk_premium
        return risk_premium, risk_premium, curve_idx

    def update_borrower_smooth_q(self, curve_idx: int | None, reward: float) -> None:
        if curve_idx is None:
            return
        if not self.borrower_smooth_q:
            self.borrower_smooth_q = {i: 0.0 for i in range(len(self.borrower_smooth_curves))}
        if curve_idx not in self.borrower_smooth_q:
            self.borrower_smooth_q[curve_idx] = 0.0
        old_q = self.borrower_smooth_q[curve_idx]
        self.borrower_smooth_visit_counts[curve_idx] = self.borrower_smooth_visit_counts.get(curve_idx, 0) + 1
        self.borrower_smooth_q[curve_idx] = old_q + self.borrower_alpha * (reward - old_q)
        self.borrower_q_update_count += 1

    def export_q_tables(self) -> dict[str, Any]:
        return {
            "financier": self.name,
            "apr_strategy": self.apr_strategy,
            "apr_alpha": self.apr_alpha,
            "projection_factor": cfg.PROJECTION_FACTOR,
            "apr_epsilon_decay_mode": self.apr_epsilon_decay_mode,
            "apr_epsilon_target_updates": self.apr_epsilon_target_updates,
            "apr_q_update_count": self.apr_q_update_count,
            "borrower_epsilon_decay_mode": self.borrower_epsilon_decay_mode,
            "borrower_epsilon_target_updates": self.borrower_epsilon_target_updates,
            "borrower_q_update_count": self.borrower_q_update_count,
            "pure_rl_q": {
                state_key(state): {f"{action:g}": value for action, value in actions.items()}
                for state, actions in self.pure_rl_q.items()
            },
            "pure_rl_visit_counts": {
                state_key(state): {f"{action:g}": count for action, count in actions.items()}
                for state, actions in self.pure_rl_visit_counts.items()
            },
            "pure_ucb1_q": {
                state_key(state): {f"{action:g}": value for action, value in actions.items()}
                for state, actions in self.pure_ucb1_q.items()
            },
            "pure_ucb1_visit_counts": {
                state_key(state): {f"{action:g}": count for action, count in actions.items()}
                for state, actions in self.pure_ucb1_visit_counts.items()
            },
            # ADDED 2026-10-27: "pure_rl_smooth"'s flat (curve-index -> Q)
            # table -- not nested by state like the two tables above, since
            # pure_rl_smooth has no utilization-state buckets at all.
            "pure_rl_smooth_q": {
                str(curve_idx): value for curve_idx, value in self.pure_rl_smooth_q.items()
            },
            "pure_rl_smooth_visit_counts": {
                str(curve_idx): count for curve_idx, count in self.pure_rl_smooth_visit_counts.items()
            },
            "pure_rl_smooth_curves": [list(c) for c in self.pure_rl_smooth_curves],
            "rl5_q": {f"{action:g}": value for action, value in self.rl5_q.items()},
            "rl5_visit_counts": {
                f"{action:g}": count for action, count in self.rl5_visit_counts.items()
            },
            "rl5_current_action": self.rl5_current_action,
            "rl5_update_count": self.rl5_update_count,
            "rl5_last_reward": self.rl5_last_reward,
            "cohort10_q": {} if self.apr_strategy == LADDER_ONLY_STRATEGY else {
                f"{action:g}": (
                    None if self.apr_strategy in LOAN_RETURN_COHORT_STRATEGIES
                    and self.cohort10_closed_loan_counts.get(action, 0) == 0 else value
                )
                for action, value in self.cohort10_q.items()
            },
            "cohort10_closed_loan_counts": {
                f"{action:g}": count for action, count in self.cohort10_closed_loan_counts.items()
            },
            "cohort10_open_loan_counts": {
                f"{action:g}": count for action, count in self.cohort10_open_loan_counts.items()
            },
            "cohort10_eligible_actions": sorted(self.cohort10_eligible_actions),
            "cohort10_probe_active": self.cohort10_probe_active,
            "cohort10_probe_issued": self.cohort10_probe_issued,
            "cohort10_visit_counts": {
                f"{action:g}": count for action, count in self.cohort10_visit_counts.items()
            },
            "cohort10_current_action": self.cohort10_current_action,
            "cohort10_util3_states": self.u3_export(),
            "cohort10_decision_count": self.cohort10_decision_count,
            "cohort10_update_count": self.cohort10_update_count,
            "cohort10_last_rewards": {
                f"{action:g}": value for action, value in self.cohort10_last_rewards.items()
            },

            "borrower_premium_q": {
                state_key(state): {f"{action:g}": value for action, value in actions.items()}
                for state, actions in self.borrower_premium_q.items()
            },
            "borrower_wholesaler_q": {
                borrower: {f"{action:g}": value for action, value in actions.items()}
                for borrower, actions in self.borrower_wholesaler_q.items()
            },
            "borrower_wholesaler_visit_counts": {
                borrower: {f"{action:g}": count for action, count in actions.items()}
                for borrower, actions in self.borrower_wholesaler_visit_counts.items()
            },
            "borrower_wholesaler_last_update_day": self.borrower_wholesaler_last_update_day,
            # ADDED 2026-10-27: "rl_smooth" screening's flat (curve-index ->
            # Q) table, mirroring pure_rl_smooth_q above.
            "borrower_smooth_q": {
                str(curve_idx): value for curve_idx, value in self.borrower_smooth_q.items()
            },
            "borrower_smooth_visit_counts": {
                str(curve_idx): count for curve_idx, count in self.borrower_smooth_visit_counts.items()
            },
            "borrower_smooth_curves": [list(c) for c in self.borrower_smooth_curves],
        }

    def import_q_tables(self, data: dict[str, Any]) -> None:
        self.apr_alpha = float(data.get("apr_alpha", self.apr_alpha))
        self.apr_epsilon_decay_mode = str(
            data.get("apr_epsilon_decay_mode", self.apr_epsilon_decay_mode)
        )
        self.apr_epsilon_target_updates = int(
            data.get("apr_epsilon_target_updates", self.apr_epsilon_target_updates)
        )
        self.apr_q_update_count = int(data.get("apr_q_update_count", 0))
        self.borrower_epsilon_decay_mode = str(
            data.get("borrower_epsilon_decay_mode", self.borrower_epsilon_decay_mode)
        )
        self.borrower_epsilon_target_updates = int(
            data.get("borrower_epsilon_target_updates", self.borrower_epsilon_target_updates)
        )
        self.borrower_q_update_count = int(data.get("borrower_q_update_count", 0))
        self.rl5_q = {float(action): float(value) for action, value in data.get("rl5_q", {}).items()}
        self.rl5_visit_counts = {
            float(action): int(count) for action, count in data.get("rl5_visit_counts", {}).items()
        }
        self.rl5_current_action = float(data.get("rl5_current_action", self.rl5_current_action))
        self.rl5_update_count = int(data.get("rl5_update_count", self.rl5_update_count))
        self.rl5_last_reward = float(data.get("rl5_last_reward", self.rl5_last_reward))
        self.cohort10_q = {
            float(action): 0.0 if value is None else float(value)
            for action, value in data.get("cohort10_q", {}).items()
        }
        self.cohort10_closed_loan_counts = {
            float(action): int(count)
            for action, count in data.get("cohort10_closed_loan_counts", {}).items()
        }
        self.cohort10_open_loan_counts = {
            float(action): int(count)
            for action, count in data.get("cohort10_open_loan_counts", {}).items()
        }
        self.cohort10_eligible_actions = set(map(float, data.get("cohort10_eligible_actions", [])))
        self.cohort10_probe_active = bool(data.get("cohort10_probe_active", False))
        self.cohort10_probe_issued = int(data.get("cohort10_probe_issued", 0))
        self.cohort10_visit_counts = {
            float(action): int(count)
            for action, count in data.get("cohort10_visit_counts", {}).items()
        }
        self.cohort10_current_action = float(
            data.get("cohort10_current_action", self.cohort10_current_action)
        )
        self.cohort10_decision_count = int(data.get("cohort10_decision_count", 0))
        self.cohort10_update_count = int(data.get("cohort10_update_count", 0))
        self.cohort10_last_rewards = {
            float(action): float(value)
            for action, value in data.get("cohort10_last_rewards", {}).items()
        }
        if self.cohort10_q:
            actions = tuple(self.cohort10_q)
            self.cohort10_pending_net = {action: 0.0 for action in actions}
            self.cohort10_pending_principal = {action: 0.0 for action in actions}
            self.cohort10_pending_loans = {action: 0 for action in actions}
            self.cohort10_pending_return_sum = {action: 0.0 for action in actions}
            self.cohort10_pending_returns = {action: [] for action in actions}
            for action in actions:
                self.cohort10_closed_loan_counts.setdefault(action, 0)
                self.cohort10_open_loan_counts.setdefault(action, 0)
        pure_rl_q = data.get("pure_rl_q", {})
        pure_rl_visit_counts = data.get("pure_rl_visit_counts", {})

        borrower_premium_q = data.get("borrower_premium_q", {})
        self.pure_rl_q = {
            parse_state_key(state): {float(action): float(value) for action, value in actions.items()}
            for state, actions in pure_rl_q.items()
        }
        self.pure_rl_visit_counts = {
            parse_state_key(state): {float(action): int(count) for action, count in actions.items()}
            for state, actions in pure_rl_visit_counts.items()
        }

        self.borrower_premium_q = {
            parse_state_key(state): {float(action): float(value) for action, value in actions.items()}
            for state, actions in borrower_premium_q.items()
        }
        self.borrower_wholesaler_q = {
            str(borrower): {float(action): float(value) for action, value in actions.items()}
            for borrower, actions in data.get("borrower_wholesaler_q", {}).items()
        }
        self.borrower_wholesaler_visit_counts = {
            str(borrower): {float(action): int(count) for action, count in actions.items()}
            for borrower, actions in data.get("borrower_wholesaler_visit_counts", {}).items()
        }
        self.borrower_wholesaler_last_update_day = int(
            data.get("borrower_wholesaler_last_update_day", 0)
        )


    def record_borrower_request(self, borrower: "Borrower", approved: bool) -> None:
        stats = self.borrower_stats.setdefault(
            borrower.name,
            {
                "requests": 0.0,
                "approved": 0.0,
                "closed": 0.0,
                "defaults": 0.0,
                "profit": 0.0,
                "principal": 0.0,
                "default_amount": 0.0,
                "avg_delay_ratio": 0.0,
            },
        )
        stats["requests"] += 1.0
        if approved:
            stats["approved"] += 1.0

    def borrower_strategy_score(self, borrower: "Borrower") -> float:
        if self.wholesaler_policy == "scorecard":
            pd_hat = scorecard_default_probability(borrower.scorecard_features(), load_scorecard())
            return 1.0 - pd_hat
        return borrower.get_score(score_model_key(self.wholesaler_policy))

    def estimate_borrower_score(self, borrower: "Borrower") -> tuple[float, str]:
        if self.wholesaler_policy == "none":
            return 0.5, "No borrower screening"
        if self.wholesaler_policy == "rl":
            return self.borrower_strategy_score(borrower), "RL borrower score"
        if self.wholesaler_policy == "rl_smooth":
            return self.borrower_strategy_score(borrower), "RL-smooth borrower score"
        if self.wholesaler_policy == "scorecard":
            return self.borrower_strategy_score(borrower), "Scorecard borrower score"
        if self.wholesaler_policy in BORROWER_EGT_POLICIES:
            return self.borrower_strategy_score(borrower), f"{self.wholesaler_policy} borrower score"
        return 0.5, "Neutral borrower score"

    def screen_borrower(self, borrower: "Borrower", requested_amount: float) -> dict[str, Any]:
        score, reason = self.estimate_borrower_score(borrower)
        borrower_rl_state = None
        borrower_rl_action = None
        borrower_risk_premium_step = None
        if self.wholesaler_policy == "none":
            risk_premium = 0.0
        elif self.wholesaler_policy == "rl":
            risk_premium, borrower_risk_premium_step, borrower_rl_state = (
                self.choose_borrower_risk_premium(borrower)
            )
            borrower_rl_action = borrower_risk_premium_step
        elif self.wholesaler_policy == "linucb_premium":
            # ADDED 2026-12-09: LinUCB premium; context from this lender's own closed loans with the borrower
            import premium_linucb as _pl
            bandit = self.__dict__.get("_premium_bandit") or self.__dict__.setdefault("_premium_bandit", _pl.PremiumLinUCB())
            x = _pl.build_features(self.borrower_stats.get(borrower.name), _pl.market_default_rate(self.borrower_stats))
            premium_action = bandit.choose(x)
            risk_premium = clamp(premium_action, self.borrower_min_risk_premium, self.borrower_max_risk_premium)
            borrower_risk_premium_step = premium_action
            borrower_rl_action = premium_action
            borrower_rl_state = tuple(float(v) for v in x)
        elif self.wholesaler_policy == "borrower_breakeven":
            # ADDED 2026-12-10: breakeven screener -- quote raised to the borrower's own breakeven + SCR_BE_OFFSET
            import borrower_breakeven as _bb
            _day = self.__dict__.get("_quote_day")
            if _day is None:
                _day = max((l.closed_day for l in borrower.loans if l.closed and l.closed_day is not None), default=0)
            risk_premium, _est = _bb.premium(borrower, _day, self.base_apr, self,
                                             self.borrower_min_risk_premium, self.borrower_max_risk_premium)
            borrower_risk_premium_step = risk_premium
            if _est.get("stage") == "start":
                reason = f"{reason}; breakeven screen: start premium ({_est['n_closed']} closed loans)"
            elif _est["all_lost"]:
                reason = f"{reason}; breakeven screen: all {_est['n_used']} recent closed loans lost"
            elif _est["breakeven"] is not None:
                reason = f"{reason}; borrower breakeven {_est['breakeven']:.2f} over {_est['n_used']} loans"
        elif self.wholesaler_policy == "wholesaler_breakeven_cb":
            # ADDED 2026-12-12: premium = this wholesaler's BE (from this lender's own loans with it) + offset - base rate;
            # the offset is held for a 30-day trial block per context
            import wholesaler_breakeven_cb as _wb
            bandit = self.__dict__.get("_wbcb") or self.__dict__.setdefault("_wbcb", _wb.BreakevenPremiumCB())
            _day = self.__dict__.get("_quote_day")
            if _day is None:
                _day = max((l.closed_day for l in self.loans if l.closed and l.closed_day is not None), default=0)
            risk_premium, _ctx, _off, _info = _wb.quote(bandit, borrower, self, _day, self.base_apr,
                                                        _wb.min_premium(), _wb.max_premium(self.borrower_max_risk_premium))
            borrower_risk_premium_step = risk_premium
            if _ctx is not None:
                borrower_rl_state = _ctx
                borrower_rl_action = _off
                reason = f"{reason}; wholesaler breakeven {_info['be']:.2f} {_off:+g}"
            elif _info["stage"] == "premium":
                reason = f"{reason}; wholesaler breakeven {_info['be']:.2f} {_info['offset']:+g} (plain premium)"
            else:
                reason = f"{reason}; breakeven premium: {_info['stage']} ({_info['n_closed']} own closed loans)"
        elif self.wholesaler_policy in ("rl_wholesaler_2day", "rl_wholesaler_local"):
            risk_premium, borrower_risk_premium_step = self.choose_borrower_wholesaler_premium(borrower)
            borrower_rl_action = borrower_risk_premium_step
        elif self.wholesaler_policy == "rl_smooth":
            # No borrower-profitability state -- borrower_rl_state stays
            # None. borrower_rl_action carries the chosen CURVE INDEX (an
            # int, reusing the same float-typed field "rl" uses for its
            # discrete premium action) so update_borrower_learning() below
            # can find it again at loan closure.
            risk_premium, borrower_risk_premium_step, curve_idx = (
                self.choose_borrower_smooth_premium(borrower)
            )
            borrower_rl_action = float(curve_idx)
        else:
            risk_premium = clamp(
                (0.5 - score) * 32.0,
                self.borrower_min_risk_premium,
                self.borrower_max_risk_premium,
            )
        # ADDED 2026-12-20 (user): with SCREEN_HALFLIFE_TENORS set, Scorecard and GBM charge the highest premium without consent and
        # the starting premium of 5 points to a wholesaler with no closed loan in the record the lender reads (as BE does).
        if float(os.environ.get("SCREEN_HALFLIFE_TENORS", "0") or 0) > 0 and self.wholesaler_policy in ("gbm", "gbm_local", "scorecard_online"):
            import wholesaler_breakeven_cb as _wbc
            own = os.environ.get("SCREENING_OWN_HISTORY") == "1"
            if not _wbc.consented(borrower):
                risk_premium = self.borrower_max_risk_premium
            elif not any(l.closed and (not own or l.financier is self) for l in borrower.loans):
                risk_premium = float(os.environ.get("WBCB_START", "5"))
        if getattr(cfg, "BORROWER_PREMIUM_ROUNDING", "half_up") == "half_up":
            _lo = self.borrower_min_risk_premium
            _hi = self.borrower_max_risk_premium
            if self.wholesaler_policy == "wholesaler_breakeven_cb":      # ADDED 2026-12-12 (user): negative premiums allowed
                import wholesaler_breakeven_cb as _wbm
                _lo = _wbm.min_premium()
                _hi = _wbm.max_premium(_hi)
            risk_premium = clamp(
                round_premium_half_up(risk_premium),
                _lo,
                _hi,
            )
        reject = False
        if requested_amount > self.wallet:
            reject = True
            reason = "Capital shortage"
        return {
            "score": score,
            "risk_premium": risk_premium,
            "reject": reject,
            "reason": reason if reject else f"{reason}; accepted",
            "borrower_rl_state": borrower_rl_state,
            "borrower_rl_action": borrower_rl_action,
            "borrower_risk_premium_step": borrower_risk_premium_step,
        }

    def quote_apr_for_borrower(self, borrower: "Borrower", requested_amount: float) -> tuple[float, dict[str, Any]]:
        screen = self.screen_borrower(borrower, requested_amount)
        if (self.apr_strategy in DELAYED_UCB_STRATEGIES
                and ((self.cohort10_search_active
                      and self.cohort10_open_loan_counts[self.cohort10_current_action]
                      >= cfg.COHORT5_DELAYED_UCB_PROBE_LOANS)
                     or (self.cohort10_probe_active and not self.cohort10_search_active
                         and self.cohort10_probe_issued >= cfg.COHORT5_DELAYED_UCB_PROBE_LOANS))):
            screen["reject"] = True
            screen["reason"] = "Initial APR probe loan cap"
        strategy_score = self.borrower_strategy_score(borrower)
        if self.acc_down and not self.cohort10_search_active and getattr(cfg, "COHORT5_ACCDOWN_BID_STEPDOWN", False):
            # ADDED 2026-11-10 (user): the low-acceptance step down is decided on EVERY bid (same conditions as acc_tick_stepdown)
            _a0 = self.cohort10_current_action
            self.acc_tick_stepdown()
            if self.cohort10_current_action != _a0:
                self.base_apr = clamp(self.cohort10_current_action, self.min_apr, self.max_apr)
        offered_apr = clamp(
            self.base_apr + screen["risk_premium"],
            self.min_offer_apr,
            self.max_offer_apr,
        )
        if self.acc_down:
            self._bid_rate = float(self.cohort10_current_action)
            if self.__dict__.get("_stay_mode") and not self.cohort10_search_active:
                import random as _rb
                if _rb.random() < float(getattr(cfg, "COHORT5_ACCDOWN_STAY_LOWER_SHARE", 0.25)):
                    _lw = [x for x in sorted(self._cohort_actions()) if x < self.cohort10_current_action - 1e-9]
                    if _lw:
                        self._bid_rate = _lw[-1]
                        offered_apr = clamp(self._bid_rate + screen["risk_premium"], self.min_offer_apr, self.max_offer_apr)      # ADDED 2026-11-10 (user)
        if (self.acc_down and not self.cohort10_search_active and not self.__dict__.get("_stay_mode")
                and float(getattr(cfg, "COHORT5_ACCDOWN_UP_BID_SHARE", 0.0)) > 0.0
                and self.cohort10_closed_loan_counts.get(self.cohort10_current_action, 0) > 0 and self.cohort10_q.get(self.cohort10_current_action, 0.0) > 0.0):
            # ADDED 2026-11-10 (user): the quoted APR has a POSITIVE Q -> a share (COHORT5_ACCDOWN_UP_BID_SHARE, now 0 = removed 2026-11-11) of the bids, drawn at random on every bid, goes to the next HIGHER APR
            # (not to one whose own Q is negative), to learn whether the higher APR is accepted
            import random as _ru
            if _ru.random() < float(getattr(cfg, "COHORT5_ACCDOWN_UP_BID_SHARE", 0.0)):
                _hi = [x for x in sorted(self._cohort_actions()) if x > self.cohort10_current_action + 1e-9]
                if _hi and not (self.cohort10_closed_loan_counts.get(_hi[0], 0) > 0 and self.cohort10_q.get(_hi[0], 0.0) < 0.0):
                    self._bid_rate = _hi[0]
                    offered_apr = clamp(self._bid_rate + screen["risk_premium"], self.min_offer_apr, self.max_offer_apr)
        if (self.acc_down and not self.cohort10_search_active and not self.__dict__.get("_stay_mode")
                and float(getattr(cfg, "COHORT5_ACCDOWN_NEGLOW_SHARE", 0.10)) > 0.0
                and not any(v > 0.0 for a_, v in self.cohort10_q.items() if self.cohort10_closed_loan_counts.get(a_, 0) > 0)):
            # ADDED 2026-11-10 (user): no APR has a positive Q -> a share (COHORT5_ACCDOWN_NEGLOW_SHARE, 10%) of the bids, drawn on every bid, goes to the next LOWER APR
            # if that APR's own Q is negative (to re-test it)
            import random as _rn
            _lo = [x for x in sorted(self._cohort_actions()) if x < self.cohort10_current_action - 1e-9]
            if _lo and (not getattr(cfg, "COHORT5_ACCDOWN_NEGLOW_REQUIRE_NEG", False) or (self.cohort10_closed_loan_counts.get(_lo[-1], 0) > 0 and self.cohort10_q.get(_lo[-1], 0.0) < 0.0)) and _rn.random() < float(getattr(cfg, "COHORT5_ACCDOWN_NEGLOW_SHARE", 0.10)):
                self._bid_rate = _lo[-1]
                offered_apr = clamp(self._bid_rate + screen["risk_premium"], self.min_offer_apr, self.max_offer_apr)
        if (self.acc_down and not self.cohort10_search_active and abs(self.__dict__.get("_bid_rate", self.cohort10_current_action) - self.cohort10_current_action) < 1e-9
                and float(getattr(cfg, "COHORT5_ACCDOWN_NOCLOSED_LOW_SHARE", 0.10)) > 0.0
                and self.cohort10_closed_loan_counts.get(self.cohort10_current_action, 0) == 0):
            # ADDED 2026-11-10 (user): the quoted APR has no closed loan yet -> a share (COHORT5_ACCDOWN_NOCLOSED_LOW_SHARE, 10%) of the bids, drawn on every bid, goes to the next lower APR
            import random as _rc
            _lo2 = [x for x in sorted(self._cohort_actions()) if x < self.cohort10_current_action - 1e-9]
            if _lo2 and _rc.random() < float(getattr(cfg, "COHORT5_ACCDOWN_NOCLOSED_LOW_SHARE", 0.10)):
                self._bid_rate = _lo2[-1]
                offered_apr = clamp(self._bid_rate + screen["risk_premium"], self.min_offer_apr, self.max_offer_apr)
        if (self.acc_down and not self.cohort10_search_active and abs(self.__dict__.get("_bid_rate", self.cohort10_current_action) - self.cohort10_current_action) < 1e-9
                and float(getattr(cfg, "COHORT5_ACCDOWN_POSQ_LOW_SHARE", 0.10)) > 0.0
                and self.cohort10_closed_loan_counts.get(self.cohort10_current_action, 0) > 0 and self.cohort10_q.get(self.cohort10_current_action, 0.0) > 0.0):
            # ADDED 2026-11-10 (user): the quoted APR has a POSITIVE Q -> a share (COHORT5_ACCDOWN_POSQ_LOW_SHARE, 10%) of the bids, drawn on every bid, goes to the next lower APR
            import random as _rq
            _lo3 = [x for x in sorted(self._cohort_actions()) if x < self.cohort10_current_action - 1e-9]
            if _lo3 and _rq.random() < float(getattr(cfg, "COHORT5_ACCDOWN_POSQ_LOW_SHARE", 0.10)):
                self._bid_rate = _lo3[-1]
                offered_apr = clamp(self._bid_rate + screen["risk_premium"], self.min_offer_apr, self.max_offer_apr)
        if self.acc_down:
            # ADDED 2026-11-10 (user): no bid below today's breakeven APR (the lowest grid APR at or above it)
            _fl = self.acc_be_floor()
            if _fl is not None and float(self.__dict__.get("_bid_rate", self.cohort10_current_action)) < _fl - 1e-9:
                self._bid_rate = _fl
                if self.cohort10_current_action < _fl - 1e-9:
                    self.cohort10_current_action = _fl
                    self.base_apr = clamp(_fl, self.min_apr, self.max_apr)
                offered_apr = clamp(_fl + screen["risk_premium"], self.min_offer_apr, self.max_offer_apr)
        self.last_offered_apr = offered_apr
        self.last_risk_premium = screen["risk_premium"]
        self.last_borrower_score = strategy_score
        self.last_score_apr_adjustment = 0.0
        return offered_apr, screen

    def issue_loan(self, borrower: "Borrower", request: dict[str, Any], start_day: int) -> "Loan":
        principal = float(request["principal"])
        if self.wallet < principal:
            raise ValueError(f"{self.name} does not have enough funds.")
        offered_apr = float(request.get("offered_apr", self.quote_apr(self.borrower_strategy_score(borrower))))
        apr_rl_state_at_issue = None
        apr_rl_action_at_issue = None
        apr_rl_q_old_at_issue = None
        apr_rl_smooth_curve_at_issue = None
        apr_rl_smooth_q_old_at_issue = None
        cohort10_action_at_issue = None
        cohort10_state_at_issue = None
        projected_interest_at_issue = 0.0
        projected_apr_rl_reward = 0.0
        if self.apr_strategy in PURE_RL_STRATEGIES:
            if self.last_pure_rl_state_action is not None:
                apr_rl_state_at_issue, apr_rl_action_at_issue = self.last_pure_rl_state_action
            tenor_days = int(request["tenorDays"])
            projected_interest_at_issue = principal * (offered_apr / 100.0) * (tenor_days / 365.0)
            projected_apr_rl_reward = self.normalize_loan_reward(
                projected_interest_at_issue,
                principal,
            )
            self.latest_apr_rl_reward = projected_apr_rl_reward
            # ADDED 2026-10-27: capture the Q-value as it stands right BEFORE
            # this loan's own projected-reward update, so closure can replace
            # that update's effect instead of compounding on top of it.
            if apr_rl_state_at_issue is not None and apr_rl_action_at_issue is not None:
                apr_rl_q_old_at_issue = self.pure_rl_q.setdefault(
                    apr_rl_state_at_issue, self.pure_rl_actions(apr_rl_state_at_issue)
                ).get(apr_rl_action_at_issue, 0.0)
            self.update_pure_rl_q_value(
                apr_rl_state_at_issue,
                apr_rl_action_at_issue,
                projected_apr_rl_reward,
                current_day=start_day,
            )
        elif self.apr_strategy == "pure_ucb1":
            if self.last_pure_rl_state_action is not None:
                apr_rl_state_at_issue, apr_rl_action_at_issue = self.last_pure_rl_state_action
            tenor_days = int(request["tenorDays"])
            projected_interest_at_issue = principal * (offered_apr / 100.0) * (tenor_days / 365.0)
            # UCB1 learns only when this loan closes. Issuance records the state and
            # action for delayed credit assignment but does not create a projected update.
            projected_apr_rl_reward = 0.0
        elif self.apr_strategy in ("pure_rl_smooth", "linucb_contextual", "thompson_contextual"):
            apr_rl_smooth_curve_at_issue = self.last_pure_rl_smooth_action
            tenor_days = int(request["tenorDays"])
            projected_interest_at_issue = principal * (offered_apr / 100.0) * (tenor_days / 365.0)
            projected_apr_rl_reward = self.normalize_loan_reward(
                projected_interest_at_issue,
                principal,
            )
            self.latest_apr_rl_reward = projected_apr_rl_reward
            # Same closure-replaces-projection convention as pure_rl above:
            # capture the Q-value as it stands right before this loan's own
            # projected update, so the realized update at closure can
            # replace its effect instead of compounding on top of it.
            if apr_rl_smooth_curve_at_issue is not None:
                if not self.pure_rl_smooth_q:
                    self.pure_rl_smooth_q = self.pure_rl_smooth_actions()
                apr_rl_smooth_q_old_at_issue = self.pure_rl_smooth_q.get(apr_rl_smooth_curve_at_issue, 0.0)
            self.update_pure_rl_smooth_q_value(
                apr_rl_smooth_curve_at_issue,
                projected_apr_rl_reward,
                current_day=start_day,
            )
        elif self.apr_strategy in COHORT_RATE_STRATEGIES:
            self.initialize_cohort10_policy()
            cohort10_action_at_issue = self.__dict__.get("_bid_rate", self.cohort10_current_action) if self.acc_down else self.cohort10_current_action
            if self.apr_strategy == UTIL3_STRATEGY:
                cohort10_state_at_issue = self._u3_ensure()["active"]
            self.cohort10_block_loans += 1
            if self.cold_rate_cap > 0.0:
                self.cold_open_principal[cohort10_action_at_issue] = self.cold_open_principal.get(cohort10_action_at_issue, 0.0) + float(principal)
            if self.apr_strategy in DELAYED_UCB_STRATEGIES:
                self.cohort10_open_loan_counts[cohort10_action_at_issue] += 1
                if self.cohort10_probe_active and not self.cohort10_search_active:
                    self.cohort10_probe_issued += 1

        loan = Loan(
            borrower=borrower,
            financier=self,
            principal=principal,
            apr=offered_apr,
            base_apr_at_issue=self.base_apr,
            borrower_score_at_issue=self.borrower_strategy_score(borrower),
            tenor_days=int(request["tenorDays"]),
            penalty_pct=self.penalty_pct,
            start_day=start_day,
            request_id=request["request_id"],
            borrower_rl_state=request.get("borrower_rl_state"),
            borrower_rl_action=request.get("borrower_rl_action"),
            borrower_risk_premium_step=request.get("borrower_risk_premium_step"),
            risk_premium_at_issue=float(
                request.get("risk_premium_at_issue", offered_apr - self.base_apr)
            ),
            apr_rl_state_at_issue=apr_rl_state_at_issue,
            apr_rl_action_at_issue=apr_rl_action_at_issue,
            apr_rl_q_old_at_issue=apr_rl_q_old_at_issue,
            apr_rl_smooth_curve_at_issue=apr_rl_smooth_curve_at_issue,
            apr_rl_smooth_q_old_at_issue=apr_rl_smooth_q_old_at_issue,
            cohort10_action_at_issue=cohort10_action_at_issue,
            explore_epoch=self.reexplore_epoch,
            cohort10_state_at_issue=cohort10_state_at_issue,
            projected_interest_at_issue=projected_interest_at_issue,
            opportunity_loss_at_issue=0.0,
            projected_apr_rl_reward=projected_apr_rl_reward,
        )

        if RECORD_SCORECARD_FEATURES:
            loan.scorecard_features = borrower.scorecard_features()
        self.wallet -= principal
        borrower.wallet += principal
        self.loans.append(loan)
        borrower.loans.append(loan)
        return loan

    def compute_portfolio_performance(self, current_day: int, window: int = 30) -> dict[str, float]:
        window_start = current_day - window
        closed_loans = [
            loan for loan in self.loans
            if loan.closed and loan.closed_day is not None and loan.closed_day >= window_start
        ]

        earned_interest = sum(loan.total_interest_paid for loan in closed_loans)
        earned_penalty = sum(loan.total_penalty_paid for loan in closed_loans)
        earned = earned_interest + earned_penalty
        default_loss = sum(
            max(0.0, loan.principal - loan.total_principal_paid)
            for loan in closed_loans if loan.is_default
        )
        total_principal_all = sum(loan.principal for loan in closed_loans)
        net_profit = earned - default_loss
        profit_pct = net_profit / max(1.0, total_principal_all)

        previous_capital = getattr(self, "prev_capital", self.initial_capital)
        total_earned_all = sum(
            loan.total_interest_paid + loan.total_penalty_paid
            for loan in self.loans
        )
        total_default_all = sum(
            max(0.0, loan.principal - loan.total_principal_paid)
            for loan in self.loans if loan.closed and loan.is_default
        )
        self.capital = self.initial_capital + total_earned_all - total_default_all
        capital_delta = self.capital - previous_capital
        capital_growth_reward = capital_delta / max(1.0, previous_capital)
        capital_return_on_initial = (
            (self.capital - self.initial_capital) / self.initial_capital
            if self.initial_capital
            else 0.0
        )
        capital_decline_penalty = max(0.0, -capital_return_on_initial)
        self.prev_capital = self.capital

        deployed = sum(loan.outstanding_principal for loan in self.loans if not loan.closed)

        # Balance-sheet audit (added 2026-10-24): capital (book value: initial +
        # cumulative interest/penalty earned - cumulative default loss, updated in
        # Loan.repay()) and wallet (actual cash, debited at issuance in issue_loan(),
        # credited at repayment in Loan.repay()) are kept by two separate running
        # totals -- they should always satisfy capital - wallet == deployed (the
        # outstanding principal of currently open loans), since issuing a loan only
        # converts cash into a loan receivable (no capital change) and every other
        # capital-changing event (interest/penalty earned, default loss) is mirrored
        # in wallet via the same transaction. A nonzero gap means the two ledgers have
        # desynced -- a real accounting bug, not an expected rounding wobble.
        deployed_from_wallet = self.capital - self.wallet
        audit_gap = deployed - deployed_from_wallet
        if abs(audit_gap) > 1.0 and not getattr(self, "_audit_gap_warned", False):
            self._audit_gap_warned = True
            print(
                f"WARNING: balance-sheet audit failed for {self.name} on day {current_day}: "
                f"capital - wallet = {deployed_from_wallet:,.2f} but outstanding principal "
                f"(loan-side) = {deployed:,.2f} (gap {audit_gap:,.2f}). capital={self.capital:,.2f}, "
                f"wallet={self.wallet:,.2f}.",
                flush=True,
            )

        previous_util = getattr(self, "prev_utilization", 0.0)
        # Utilization from the wallet side of the (audited) balance sheet, per the
        # correct identity utilization = 1 - wallet/capital = (capital - wallet)/capital
        # -- equivalent to the old loan-side deployed/capital under the audit above,
        # but defined from the cash ledger rather than re-summing every open loan.
        self.utilization = 1.0 - self.wallet / max(1.0, self.capital)
        _uh = self.__dict__.setdefault("_util_hist", [])   # (day, utilisation), one entry per day
        if _uh and _uh[-1][0] == current_day:
            _uh[-1] = (current_day, self.utilization)
        else:
            _uh.append((current_day, self.utilization))
        if len(_uh) > 120:
            del _uh[:-120]
        utilization_delta = self.utilization - previous_util
        self.prev_utilization = self.utilization

        idle_capital = max(0.0, self.capital - deployed)
        idle_opportunity_loss = idle_capital * (self.base_apr / 100.0)
        economic_profit = net_profit - idle_opportunity_loss
        previous_raw_return = getattr(self, "previous_raw_return", 0.0)
        raw_return = economic_profit / max(1.0, self.capital)
        raw_return_delta = raw_return - previous_raw_return
        self.previous_raw_return = raw_return

        return {
            "earned": earned,
            "default_loss": default_loss,
            "net_profit": net_profit,
            "profit_pct": profit_pct,
            "capital": self.capital,
            "capital_delta": capital_delta,
            "capital_growth_reward": capital_growth_reward,
            "capital_return_on_initial": capital_return_on_initial,
            "capital_decline_penalty": capital_decline_penalty,
            "utilization": self.utilization,
            "utilization_delta": utilization_delta,
            "deployed": deployed,
            "idle_capital": idle_capital,
            "idle_opportunity_loss": idle_opportunity_loss,
            "economic_profit": economic_profit,
            "raw_return_on_capital": raw_return,
            "raw_return_delta": raw_return_delta,
            "deployed_from_wallet": deployed_from_wallet,
            "balance_sheet_audit_gap": audit_gap,
        }

    def update_apr(self, current_day: int) -> dict[str, float]:
        perf = self.compute_portfolio_performance(current_day)
        raw_payoff = clamp(self.latest_apr_rl_reward, -1.0, 1.0)
        payoff = clamp(0.7 * self.prev_payoff + 0.3 * raw_payoff, -1.0, 1.0)
        self.prev_payoff = payoff
        perf["payoff"] = payoff
        self.pi_bar = (1.0 - self.egt_alpha) * self.pi_bar + self.egt_alpha * payoff
        payoff_gap = payoff - self.pi_bar
        wallet_ratio = self.wallet / max(1.0, self.capital)
        old_apr = self.base_apr

        if self.apr_strategy in PURE_RL_STRATEGIES:
            state = self.apr_rl_state(perf, wallet_ratio)
            rl_state = str(state)
            action = self.choose_pure_rl_apr(state, current_day)
            self.last_pure_rl_state_action = (state, action)
            rl_apr_action = action
            self.base_apr = clamp(action, self.min_apr, self.max_apr)
        elif self.apr_strategy == "pure_ucb1":
            state = self.apr_ucb1_state_util_netprofit(perf, current_day)
            rl_state = str(state)
            action = self.choose_pure_ucb1_apr(state, current_day)
            self.last_pure_rl_state_action = (state, action)
            rl_apr_action = action
            self.base_apr = clamp(action, self.min_apr, self.max_apr)
        elif self.apr_strategy in ("pure_rl_smooth", "linucb_contextual", "thompson_contextual"):
            # No utilization-state bucketing needed here -- the chosen
            # curve is evaluated directly at perf["utilization"], so the
            # quoted APR already varies continuously with it.
            curve_idx = self.choose_pure_rl_smooth_curve(current_day)
            self.last_pure_rl_smooth_action = curve_idx
            computed_apr = self.apr_from_smooth_curve(curve_idx, perf["utilization"])
            rl_state = f"smooth_curve_{curve_idx}"
            rl_apr_action = computed_apr
            self.base_apr = clamp(computed_apr, self.min_apr, self.max_apr)
        elif self.apr_strategy in ("rl_50day_capital", "rl_5day_capital"):
            action = self.update_rl5_capital_policy(current_day)
            rl_state = "single_state"
            rl_apr_action = action
            self.base_apr = clamp(action, min(cfg.RL50_APR_ACTIONS), max(cfg.RL50_APR_ACTIONS))
        elif self.apr_strategy in COHORT_RATE_STRATEGIES:
            self.initialize_cohort10_policy()
            action = self.cohort10_current_action
            rl_state = "single_state_realized_cohort"
            rl_apr_action = action
            if self.apr_strategy == CURVE_STRATEGY:
                # the chosen line evaluated at today's utilisation; the label (intercept) stays the action
                rl_state = f"single_state_curve_{action:g}"
                action = self.curve_apr(action, perf["utilization"])
            self.base_apr = clamp(
                action,
                min(cfg.COHORT10_APR_ACTIONS),
                max(cfg.COHORT10_APR_ACTIONS),
            )
        elif self.apr_strategy.startswith("randhold_"):
            # ADDED 2026-11-11 (user): randhold_<start>_<lo>_<hi>: quote a fixed warm-up rate (RANDHOLD_WARM, default 12) until day <start>,
            # then pick ONE random integer rate in [lo, hi] and hold it to the end of the run (data for the best-rate model).
            rl_state = None
            rl_apr_action = None
            _, _st, _lo, _hi = self.apr_strategy.split("_")
            _rh = self.__dict__.setdefault("_rh_state", {"rng": random.Random(int(os.environ.get("RANDWIN_SEED", "0")) + 1000 * _next_randwin_id()), "rate": None})
            if int(current_day) < int(_st):
                _w = os.environ.get("RANDHOLD_WARM", "simpleutil")
                if _w == "simpleutil":
                    # ADDED 2026-11-11 (user): before the start day the lender behaves like SimpleUtil (rate = low + (high-low) x utilisation)
                    import adaptive_extras as _ae
                    _lo2, _hi2 = _ae.RULE_LINEAR_TUNED
                    _rate = float(_lo2) + (float(_hi2) - float(_lo2)) * clamp(perf["utilization"], 0.0, 1.0)
                else:
                    _rate = float(_w)
            elif os.environ.get("RANDHOLD_LINE"):
                # ADDED 2026-11-11 (user): after the start day the lender follows its OWN utilisation line low + (high-low) x utilisation
                # (RANDHOLD_LINE="low,high") - a SimpleUtil whose starting rate and slope are chosen
                _la, _lb = [float(_x) for _x in os.environ["RANDHOLD_LINE"].split(",")]
                # ADDED 2026-11-13 (user): optional SECOND line switch for chained two-stage training -- from
                # RANDHOLD_START2 onward (default: never switches, same as before) follow RANDHOLD_LINE2 instead.
                # So a run can be: warm-up (SimpleUtil) -> RANDHOLD_LINE (the first decision, e.g. the best line
                # already found for this cell) -> RANDHOLD_LINE2 (the second decision, one of several candidates
                # tried per run) -- giving a second feature snapshot and a second trained decision point, rather
                # than every candidate restarting from an identical cold SimpleUtil state. Both envs must be set
                # together; RANDHOLD_LINE2 alone (no START2) is ignored, same as leaving this feature off.
                if os.environ.get("RANDHOLD_LINE2") and os.environ.get("RANDHOLD_START2") and int(current_day) >= int(os.environ["RANDHOLD_START2"]):
                    _la, _lb = [float(_x) for _x in os.environ["RANDHOLD_LINE2"].split(",")]
                _rate = _la + (_lb - _la) * clamp(perf["utilization"], 0.0, 1.0)
            else:
                if _rh["rate"] is None:
                    _rhr = os.environ.get("RANDHOLD_RATES")      # e.g. "3,6,9,12,15,18"; default = any whole rate lo..hi
                    _rh["rate"] = float(_rh["rng"].choice([float(_x) for _x in _rhr.split(",")])) if _rhr else float(_rh["rng"].randint(int(_lo), int(_hi)))
                _rate = _rh["rate"]
            self.base_apr = clamp(_rate, self.min_offer_apr, self.max_offer_apr)
        elif self.apr_strategy.startswith("randwin_"):
            # ADDED 2026-11-11 (user): data-collection lender for the best-rate model. Every N days (randwin_N) it draws a new
            # rate at random from the 3..30 grid (1-point steps) with its own random generator (the market's random stream is untouched).
            rl_state = None
            rl_apr_action = None
            _n = max(1, int(float(self.apr_strategy.split("_")[1])))
            _rw = self.__dict__.setdefault("_rw_state", {"rng": random.Random(int(os.environ.get("RANDWIN_SEED", "0")) + 1000 * _next_randwin_id()), "win": -1, "rate": 15.0})
            if int(current_day) // _n != _rw["win"]:
                _rw["win"] = int(current_day) // _n
                _rr = os.environ.get("RANDWIN_RATES")      # e.g. "3,6,9,12,15,18"; default = any whole rate 3..30
                _rw["rate"] = float(_rw["rng"].choice([float(_x) for _x in _rr.split(",")])) if _rr else float(_rw["rng"].randint(3, 30))
            self.base_apr = clamp(_rw["rate"], self.min_offer_apr, self.max_offer_apr)
        elif self.apr_strategy.startswith("fixed_"):
            rl_state = None
            rl_apr_action = None
            fixed_apr = float(self.apr_strategy.split("_")[1])
            self.base_apr = clamp(fixed_apr, self.min_offer_apr, self.max_offer_apr)
        else:
            rl_state = None
            rl_apr_action = None
            self.base_apr = clamp(old_apr, self.min_apr, self.max_apr)

        self.history.append(
            {
                "day": current_day,
                "financier": self.name,
                "payoff": payoff,
                "pi_bar": self.pi_bar,
                "payoff_gap": payoff_gap,
                "utilization": self.utilization,
                "apr": old_apr,
                "old_apr": old_apr,
                "new_apr": self.base_apr,
                "offered_apr": self.last_offered_apr,
                "risk_premium": self.last_risk_premium,
                "borrower_score": self.last_borrower_score,
                "score_apr_adjustment": self.last_score_apr_adjustment,
                "egt_pressure": 0.0,
                "rl_state": rl_state,
                "rl_apr_action": rl_apr_action,
                "capital_return_on_initial": perf["capital_return_on_initial"],
                "capital_decline_penalty": perf["capital_decline_penalty"],
                "latest_apr_rl_reward": self.latest_apr_rl_reward,
                "effective_apr_epsilon": self.effective_apr_epsilon(current_day),
                "apr_q_update_count": self.apr_q_update_count,
                "rl5_reward": self.rl5_last_reward,
                "rl5_update_count": self.rl5_update_count,
                "rl5_epsilon": self.effective_rl5_epsilon(),
                "cohort10_decision_count": self.cohort10_decision_count,
                "cohort10_update_count": self.cohort10_update_count,
                "cohort10_epsilon": self.effective_cohort10_epsilon(),
                "target_utilization": self.target_utilization,
                "wallet_ratio": wallet_ratio,
                "apr_strategy": self.apr_strategy,
                "wholesaler_policy": self.wholesaler_policy,
                "net_profit": perf["net_profit"],
                "idle_opportunity_loss": perf["idle_opportunity_loss"],
                "economic_profit": perf["economic_profit"],
                "raw_return_on_capital": perf["raw_return_on_capital"],
                "balance_sheet_audit_gap": perf["balance_sheet_audit_gap"],
            }
        )
        return perf

    def update_borrower_learning(
        self,
        loan: "Loan",
        summary: dict[str, Any],
        borrower_egt_alpha: float = cfg.BORROWER_EGT_ALPHA,
        borrower_egt_eta: float = cfg.BORROWER_EGT_ETA,
        current_day: int | None = None,
    ) -> None:
        stats = self.borrower_stats.setdefault(
            loan.borrower.name,
            {
                "requests": 0.0,
                "approved": 0.0,
                "closed": 0.0,
                "defaults": 0.0,
                "profit": 0.0,
                "principal": 0.0,
                "default_amount": 0.0,
                "avg_delay_ratio": 0.0,
                "ewma_profit_ratio": 0.0,
            },
        )
        stats["closed"] += 1.0
        stats["defaults"] += 1.0 if summary["is_default"] else 0.0
        stats["profit"] += summary["fin_profit"]
        stats["principal"] += summary["principal"]
        stats["default_amount"] += max(0.0, summary["principal"] - summary["principal_paid"])
        delay_ratio = max(0, (loan.closed_day or loan.due_day()) - loan.due_day()) / max(1, loan.tenor_days)
        stats["avg_delay_ratio"] = (
            (stats["avg_delay_ratio"] * (stats["closed"] - 1.0)) + delay_ratio
        ) / max(1.0, stats["closed"])
        
        loan_profit_pct = summary["fin_profit_pct"]
        if stats["closed"] <= 1.0:
            stats["ewma_profit_ratio"] = loan_profit_pct
        else:
            stats["ewma_profit_ratio"] = 0.8 * stats["ewma_profit_ratio"] + 0.2 * loan_profit_pct

        if self.wholesaler_policy in ("rl_wholesaler_2day", "rl_wholesaler_local") and loan.borrower_rl_action is not None:
            self.observe_shared_closed_loan(loan, summary)
        elif self.wholesaler_policy == "rl" and loan.borrower_rl_state is not None and loan.borrower_rl_action is not None:
            premium_actions = self.borrower_premium_q.setdefault(
                loan.borrower_rl_state,
                self.borrower_premium_rl_actions(),
            )
            next_state = self.borrower_rl_state(loan.borrower)
            next_best = max(
                self.borrower_premium_q.setdefault(
                    next_state,
                    self.borrower_premium_rl_actions(),
                ).values()
            )
            old_q = premium_actions[loan.borrower_rl_action]
            premium_reward = summary["fin_profit_pct"]
            if summary["is_default"]:
                default_ratio = max(0.0, summary["principal"] - summary["principal_paid"]) / max(1.0, summary["principal"])
                premium_reward -= (0.05 * default_ratio)
            premium_reward = clamp(premium_reward, -1.0, 1.0)
            premium_actions[loan.borrower_rl_action] = old_q + self.borrower_alpha * (
                premium_reward + self.borrower_gamma * next_best - old_q
            )
            self.borrower_q_update_count += 1
        elif self.wholesaler_policy == "linucb_premium" and loan.borrower_rl_state is not None and loan.borrower_rl_action is not None:
            # ADDED 2026-12-09: update at close with annualised profit per principal (taken loans only)
            import numpy as _np
            import premium_linucb as _pl
            bandit = self.__dict__.get("_premium_bandit") or self.__dict__.setdefault("_premium_bandit", _pl.PremiumLinUCB())
            bandit.update(
                _np.array(loan.borrower_rl_state, dtype=float),
                float(loan.borrower_rl_action),
                _pl.annualised_reward(summary["fin_profit_pct"], loan.tenor_days),
            )
        elif self.wholesaler_policy == "wholesaler_breakeven_cb" and loan.borrower_rl_state is not None and loan.borrower_rl_action is not None:
            # ADDED 2026-12-12: store the loan's annualised profit against the (context, offset) of its trial block
            import premium_linucb as _pl
            import wholesaler_breakeven_cb as _wb
            bandit = self.__dict__.get("_wbcb") or self.__dict__.setdefault("_wbcb", _wb.BreakevenPremiumCB())
            bandit.update(tuple(loan.borrower_rl_state), float(loan.borrower_rl_action),
                          _pl.annualised_reward(summary["fin_profit_pct"], loan.tenor_days))
        elif self.wholesaler_policy == "rl_smooth" and loan.borrower_rl_action is not None:
            # No state/bootstrap here (see choose_borrower_smooth_curve) --
            # a plain alpha-blend update of the chosen curve's Q-value,
            # same shape as update_pure_rl_smooth_q_value on the base-rate
            # side. loan.borrower_rl_action holds the curve index.
            curve_idx = int(loan.borrower_rl_action)
            premium_reward = summary["fin_profit_pct"]
            if summary["is_default"]:
                default_ratio = max(0.0, summary["principal"] - summary["principal_paid"]) / max(1.0, summary["principal"])
                premium_reward -= (0.05 * default_ratio)
            premium_reward = clamp(premium_reward, -1.0, 1.0)
            self.update_borrower_smooth_q(curve_idx, premium_reward)

    def observe_shared_closed_loan(self, loan: "Loan", summary: dict[str, Any]) -> None:
        """Update the shared-history screen immediately when a loan closes."""
        if self.wholesaler_policy not in ("rl_wholesaler_2day", "rl_wholesaler_local"):
            return
        borrower_name = loan.borrower.name
        action = float(loan.risk_premium_at_issue)
        actions = self.borrower_wholesaler_q.setdefault(
            borrower_name,
            {a: None for a in self.borrower_premium_rl_actions()},
        )
        # Shared-ledger premiums use lower buckets: [0, 3) updates 0%,
        # [3, 6) updates 3%, [6, 9) updates 6%, and [9, infinity) updates 9%.
        action = map_premium_to_lower_action(action, tuple(actions))
        # Store average realised profit per closed loan, normalised by initial
        # capital. Each new observation replaces the previous Q estimate.
        profit = float(summary["fin_profit"])
        visits = self.borrower_wholesaler_visit_counts.setdefault(borrower_name, {})
        old_visits = visits.get(action, 0)
        old_q = actions.get(action)
        previous_total_profit = (
            float(old_q) * old_visits * max(1.0, self.initial_capital)
            if old_q is not None and old_visits > 0
            else 0.0
        )
        new_visits = old_visits + 1
        actions[action] = (
            previous_total_profit + profit
        ) / new_visits / max(1.0, self.initial_capital)

        # Apply the observation at closure rather than waiting for a batch
        # clock. Unvisited premiums remain unassigned until a
        # loan is actually observed at that premium.
        visits[action] = new_visits
        self.borrower_q_update_count += 1


@dataclass
class Borrower:
    name: str
    wallet: float
    margin: float = 0.20
    shock_profile: str = "medium"
    medium_shock_range: tuple[float, float] = (-0.02, -0.08)
    high_shock_range: tuple[float, float] = (-0.09, -0.20)
    score: float = 0.5
    pi_bar: float = 0.0
    n: int = 0
    medium_shock_probability: float = 1.0
    high_shock_probability: float = 1.0
    # Independent upside-margin draw, applied only to "none"-profile borrowers
    # (set per-borrower in run_simulation; medium/high keep 0.0 here so they
    # are unaffected). See design_config.UP_SHOCK_PROBABILITY/UP_SHOCK_RANGE.
    up_shock_probability: float = 0.0
    up_shock_range: tuple[float, float] = (0.0, 0.0)
    # Score of the regular logit rule is stored in `score`; each other EGT rule
    # keeps its own score here. `tracked_models` lists the rules updated on
    # every ledger event (set in run_simulation from the lenders present).
    model_scores: dict[str, float] = field(default_factory=dict)
    tracked_models: tuple[str, ...] = ("egt",)
    loans: list["Loan"] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

    def faded_features(self, tenors: float) -> tuple[float, ...]:
        """ADDED 2026-12-20 (user): every closed loan, weighted 0.5 ** (age / H), H = tenors x mean tenor of the loans closed in
        the 30 days up to the latest closing.  Age is measured from that closing (the ratios do not depend on the reference day)."""
        closed = [(l, l.closed_day if l.closed_day is not None else l.due_day()) for l in self.loans if l.closed and l.principal > 0]
        if not closed:
            return (0.0, 0.0, 0.0, 0.0)
        last = max(day for _, day in closed)
        recent = [l for l, day in closed if day > last - 30]
        half = tenors * sum(l.tenor_days for l in recent) / len(recent)
        weights = [0.5 ** ((last - day) / max(1e-9, half)) for _, day in closed]
        principal = sum(w * l.principal for w, (l, _) in zip(weights, closed))
        lost = sum(w * max(0.0, l.principal - l.total_principal_paid) for w, (l, _) in zip(weights, closed) if l.is_default)
        earned = sum(w * (l.total_interest_paid + l.total_penalty_paid) for w, (l, _) in zip(weights, closed))
        delay = sum(w * max(0, day - l.due_day()) / max(1, l.tenor_days) for w, (l, day) in zip(weights, closed)) / sum(weights)
        return (float(lost / principal), float(delay), float((earned - lost) / principal), math.log1p(len(closed)))

    def scorecard_features(self) -> tuple[float, ...]:
        _tenors = float(os.environ.get("SCREEN_HALFLIFE_TENORS", "0") or 0)
        if _tenors > 0:
            return self.faded_features(_tenors)
        window = int(getattr(cfg, "SCREENING_HISTORY_WINDOW", 0))      # ADDED 2026-11-04: Scorecard / GBM see the last N closed loans
        perf = self.compute_portfolio_performance(window=window)
        n_closed = sum(1 for loan in self.loans if loan.closed)
        if window > 0:
            n_closed = min(n_closed, window)
        return (
            float(perf["default_rate"]),
            float(perf["avg_delay_ratio"]),
            float(perf["profit_pct"]),
            math.log1p(n_closed),
        )

    def get_score(self, key: str = "egt") -> float:
        if key == "egt":
            return self.score
        return self.model_scores.get(key, 0.5)

    def request_loan(
        self,
        lot_amount: float,
        default_days: int,
        financier: Financier,
        offered_apr: float,
    ) -> dict[str, Any]:
        return {
            "request_id": str(uuid.uuid4()),
            "borrower": self.name,
            "principal": float(lot_amount),
            "tenorDays": int(default_days),
            "financier_id": financier.name,
            "financier": financier,
            "offered_apr": float(offered_apr),
        }

    @property
    def shock_probability(self) -> float:
        return {
            "none": 0.0,
            "medium": self.medium_shock_probability,
            "high": self.high_shock_probability,
        }[self.shock_profile]

    @property
    def shock_multiplier_range(self) -> tuple[float, float]:
        return {
            "none": (0.0, 0.0),
            "medium": self.medium_shock_range,
            "high": self.high_shock_range,
        }[self.shock_profile]

    def decide_accept_loan(
        self,
        tenor: int,
        lot_amount: float,
        offered_apr: float,
        score: float | None = None,
        threshold: float | None = None,
    ) -> tuple[bool, str, float]:
        interest = offered_apr * lot_amount / 100.0 * tenor / 365.0
        gross_profit = self.margin * lot_amount
        net_profit = gross_profit - interest
        profit_ratio = net_profit / lot_amount if lot_amount > 0 else 0.0

        # REMOVED 2026-10-27: the old score-dependent acceptance rule
        # (acceptance_threshold = 0.016 - 0.012*score) is gone -- fixed
        # acceptance is the only acceptance design used anywhere in the
        # manuscript (design_config.py), not a diagnostic toggle, so there is
        # no longer a fallback branch to drop into. `score` is kept in the
        # signature only so existing callers (e.g. acceptance_extras.py) do
        # not need to change; it is no longer read here.
        acceptance_threshold = float(threshold) if threshold is not None else cfg.FIXED_ACCEPTANCE_THRESHOLD
        threshold_reason = "Below fixed acceptance threshold"
        if net_profit <= 0:
            return False, "Negative net profit", profit_ratio
        if profit_ratio <= acceptance_threshold:
            return False, threshold_reason, profit_ratio
        return True, "Profitable", profit_ratio

    def compute_portfolio_performance(self, window: int = 0) -> dict[str, float]:
        closed_loans = [loan for loan in self.loans if loan.closed]
        if window > 0 and len(closed_loans) > window:      # only the last `window` closed loans (by closing day)
            closed_loans = sorted(
                closed_loans, key=lambda loan: loan.closed_day if loan.closed_day is not None else loan.due_day()
            )[-window:]
        if not closed_loans:
            return {
                "gross_profit": 0.0,
                "finance_cost": 0.0,
                "default_amount": 0.0,
                "default_rate": 0.0,
                "avg_delay_ratio": 0.0,
                "net_profit": 0.0,
                "profit_pct": 0.0,
                "payoff": 0.0,
            }

        total_principal = sum(loan.principal for loan in closed_loans)
        interest_paid = sum(loan.total_interest_paid for loan in closed_loans)
        penalty_paid = sum(loan.total_penalty_paid for loan in closed_loans)
        financier_profit = interest_paid + penalty_paid
        default_amount = sum(
            max(0.0, loan.principal - loan.total_principal_paid)
            for loan in closed_loans
            if loan.is_default
        )
        default_rate = default_amount / total_principal if total_principal > 0 else 0.0
        avg_delay_ratio = sum(
            max(0, (loan.closed_day or loan.due_day()) - loan.due_day()) / max(1, loan.tenor_days)
            for loan in closed_loans
        ) / len(closed_loans)

        net_profit = financier_profit - default_amount
        profit_pct = net_profit / total_principal if total_principal > 0 else 0.0
        payoff = clamp(profit_pct, -1.0, 1.0)

        return {
            "gross_profit": financier_profit,
            "finance_cost": 0.0,
            "interest_paid": interest_paid,
            "penalty_paid": penalty_paid,
            "default_amount": default_amount,
            "default_rate": default_rate,
            "avg_delay_ratio": avg_delay_ratio,
            "net_profit": net_profit,
            "profit_pct": profit_pct,
            "payoff": payoff,
        }

    def update_egt(
        self,
        payoff: float,
        current_day: int,
        alpha: float = 0.3,
        eta: float = 200.0,
        model: str = "egt",
    ) -> float:
        self.pi_bar = (1.0 - alpha) * self.pi_bar + alpha * payoff
        # ETS_GAP_REFERENCE = "population": the close function stores the population average payoff on the borrower
        # (_ets_reference) just before this call, and the gap is measured against it instead of the own smoothed average.
        reference = self.__dict__.get("_ets_reference")
        payoff_gap = payoff - (self.pi_bar if reference is None else float(reference))
        _spread = self.__dict__.get("_ets_spread")
        if reference is not None and _spread:        # ETS_GAP_SCALE = "spread": gap in units of the population spread, limited to +-ETS_GAP_CLIP
            _clip = float(getattr(cfg, "ETS_GAP_CLIP", 3.0))
            payoff_gap = clamp(payoff_gap / _spread, -_clip, _clip)
        # Every tracked rule sees the same ledger event and updates only its own
        # score, so no rule can change the score used by another rule.
        keys = self.tracked_models or (score_model_key(model),)
        for key in keys:
            rule = key
            if key == "egt":      # ADDED 2026-11-04: ETS_UPDATE_RULE picks the update rule of the main ETS score
                rule = {"logit": "egt", "linear_reinforcement": "egt_linear_reinforcement", "fermi": "egt_fermi"}.get(
                    str(getattr(cfg, "ETS_UPDATE_RULE", "logit")), "egt")
            new_score = egt_score_update(rule, self.get_score(key), payoff_gap, alpha, eta, payoff)
            if key == "egt":
                self.score = new_score
            else:
                self.model_scores[key] = new_score
        self.n += 1
        self.history.append(
            {
                "day": current_day,
                "borrower": self.name,
                "score": self.score,
                "payoff": payoff,
                "pi_bar": self.pi_bar,
                "payoff_gap": payoff_gap,
                "egt_model": model,
            }
        )
        return self.score


@dataclass
class Loan:
    borrower: Borrower
    financier: Financier
    principal: float
    apr: float
    base_apr_at_issue: float
    borrower_score_at_issue: float
    tenor_days: int
    penalty_pct: float
    start_day: int
    request_id: str
    borrower_rl_state: tuple[int, ...] | None = None
    borrower_rl_action: float | None = None
    borrower_risk_premium_step: float | None = None
    risk_premium_at_issue: float = 0.0
    apr_rl_state_at_issue: tuple[int, ...] | None = None
    apr_rl_action_at_issue: float | None = None
    # ADDED 2026-10-27: pure_rl's Q-value for (apr_rl_state_at_issue,
    # apr_rl_action_at_issue) as it stood immediately BEFORE this loan's own
    # projected-reward update at issue. Used at closure to replace that
    # update's effect rather than compound on top of it -- see
    # update_pure_rl_q_value's baseline_override parameter. None for
    # non-pure_rl financiers (pure_ucb1 doesn't use this).
    apr_rl_q_old_at_issue: float | None = None
    # ADDED 2026-10-27: "pure_rl_smooth"-only equivalents of the two fields
    # above -- the chosen curve INDEX (not a tuple state/float action) and
    # its pre-projection Q-value baseline. None for every other strategy.
    apr_rl_smooth_curve_at_issue: int | None = None
    apr_rl_smooth_q_old_at_issue: float | None = None
    cohort10_action_at_issue: float | None = None
    explore_epoch: int = 0                     # ADDED 2026-11-07: re-exploration round in which the loan was issued (cautious10)
    cohort10_state_at_issue: int | None = None
    projected_interest_at_issue: float = 0.0
    opportunity_loss_at_issue: float = 0.0
    projected_apr_rl_reward: float = 0.0
    realized_apr_rl_reward: float = 0.0
    outstanding_principal: float = field(init=False)
    total_interest_paid: float = 0.0
    total_penalty_paid: float = 0.0
    total_principal_paid: float = 0.0
    total_paid: float = 0.0
    realized_margin: float = 0.0
    accrued_interest_due: float = 0.0
    accrued_penalty_due: float = 0.0
    last_accrual_day: int = field(init=False)
    payment_count: int = 0
    scheduled_daily_payment: float = 0.0
    closed: bool = False
    closed_day: int | None = None
    is_default: bool = False
    scorecard_features: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        self.outstanding_principal = self.principal
        self.realized_margin = self.borrower.margin
        self.last_accrual_day = self.start_day

    @property
    def borrower_score_apr_adjustment(self) -> float:
        return self.apr - self.base_apr_at_issue

    def due_day(self) -> int:
        return self.start_day + self.tenor_days

    def accrue_to_day(self, day: int) -> None:
        if day <= self.last_accrual_day or self.outstanding_principal <= 0:
            self.last_accrual_day = max(self.last_accrual_day, day)
            return

        regular_days = max(0, min(day, self.due_day()) - self.last_accrual_day)
        overdue_days = max(0, day - max(self.last_accrual_day, self.due_day()))
        self.accrued_interest_due += self.outstanding_principal * (self.apr / 100.0) * (regular_days / 365.0)
        self.accrued_penalty_due += self.outstanding_principal * (self.penalty_pct / 100.0) * (overdue_days / 365.0)
        self.last_accrual_day = day

    def apply_partial_payment(self, day: int, amount: float, realized_margin: float) -> None:
        if self.closed or amount <= 0:
            return

        self.realized_margin = realized_margin
        self.accrue_to_day(day)
        remaining = amount

        interest_paid = min(remaining, self.accrued_interest_due)
        self.accrued_interest_due -= interest_paid
        self.total_interest_paid += interest_paid
        remaining -= interest_paid

        penalty_paid = min(remaining, self.accrued_penalty_due)
        self.accrued_penalty_due -= penalty_paid
        self.total_penalty_paid += penalty_paid
        remaining -= penalty_paid

        principal_paid = min(remaining, self.outstanding_principal)
        self.outstanding_principal -= principal_paid
        self.total_principal_paid += principal_paid
        remaining -= principal_paid

        paid = amount - remaining
        self.total_paid += paid
        self.payment_count += 1
        self.financier.wallet += paid
        self.financier.capital += interest_paid + penalty_paid

        if self.outstanding_principal <= 1e-6 and self.accrued_interest_due <= 1e-6 and self.accrued_penalty_due <= 1e-6:
            self.outstanding_principal = 0.0
            self.closed = True
            self.closed_day = day
            self.is_default = False

    def close_as_default(self, day: int) -> None:
        if self.closed:
            return
        self.accrue_to_day(day)
        self.closed = True
        self.closed_day = day
        self.is_default = self.outstanding_principal > 1e-6 or self.accrued_interest_due > 1e-6 or self.accrued_penalty_due > 1e-6

    def summary(self) -> dict[str, Any]:
        duration = max(1, (self.closed_day or self.start_day + 1) - self.start_day)
        principal_loss = max(0.0, self.principal - self.total_principal_paid)

        financier_profit = (
            self.total_interest_paid
            + self.total_penalty_paid
            - principal_loss
        )
        borrower_gross_profit = self.realized_margin * self.principal
        borrower_net_profit = borrower_gross_profit - financier_profit
        financier_roi_annual_pct = safe_annualized_roi_pct(financier_profit, self.principal, duration)

        return {
            "borrower": self.borrower.name,
            "financier": self.financier.name,
            "principal": self.principal,
            "duration_days": duration,
            "fin_profit": financier_profit,
            "fin_profit_pct": financier_profit / self.principal if self.principal > 0 else 0.0,
            "fin_roi_annual_pct": financier_roi_annual_pct,
            "borrower_gross_profit": borrower_gross_profit,
            "borrower_net_profit": borrower_net_profit,
            "borrower_profit_pct": borrower_net_profit / self.principal if self.principal > 0 else 0.0,
            "interest_paid": self.total_interest_paid,
            "penalty_paid": self.total_penalty_paid,
            "principal_paid": self.total_principal_paid,
            "outstanding_principal": self.outstanding_principal,
            "accrued_interest_due": self.accrued_interest_due,
            "accrued_penalty_due": self.accrued_penalty_due,
            "payment_count": self.payment_count,
            "scheduled_daily_payment": self.scheduled_daily_payment,
            "is_default": self.is_default,
            "loan_status": "DEFAULT" if self.is_default else "REPAID",
            "recovery_ratio": self.total_paid / self.principal if self.principal > 0 else 0.0,
        }


def borrower_process(
    env: simpy.Environment,
    borrower: Borrower,
    financiers: list[Financier],
    results: list[dict[str, Any]],
    loans_log: list[dict[str, Any]],
    request_until: int,
    borrower_egt_alpha: float = cfg.BORROWER_EGT_ALPHA,
    borrower_egt_eta: float = cfg.BORROWER_EGT_ETA,
    borrower_request_timeout_range: tuple[int, int] = cfg.BORROWER_REQUEST_TIMEOUT_RANGE,
    borrower_demand_schedule: list[tuple[int, float]] | None = None,
    borrower_lot_amount_range: tuple[float, float] = cfg.BORROWER_LOT_AMOUNT_RANGE,
    borrower_lot_amount_schedule: list[tuple[int, tuple[float, float]]] | None = None,
    borrower_tenor_range: tuple[int, int] = cfg.BORROWER_TENOR_RANGE,
) -> Any:
    while True:
        timeout_low, timeout_high = scheduled_timeout_range(
            env.now,
            borrower_request_timeout_range[0],
            borrower_request_timeout_range[1],
            borrower_demand_schedule,
        )
        yield env.timeout(random.randint(timeout_low, timeout_high))
        if env.now >= request_until:
            break

        lot_low, lot_high = scheduled_value_range(
            env.now,
            borrower_lot_amount_range,
            borrower_lot_amount_schedule,
        )
        lot_amount = random.uniform(lot_low, lot_high)
        tenor_low, tenor_high = borrower_tenor_range
        tenor = random.randint(int(tenor_low), int(tenor_high))
        borrower.__dict__["_n_requests"] = borrower.__dict__.get("_n_requests", 0) + 1     # ADDED 2026-12-20: count every request (no random draw)

        # A financier without enough available wallet capital cannot submit a
        # finance quote. Exclude it before APR updates and bid accounting so a
        # capital shortage is not misclassified as a rejected borrower bid.
        # The utilisation-profit probe lender runs sequential, non-overlapping
        # cohorts. Its first 100 issued loans follow SimpleUtil under a 50%
        # deployment cap. Once a cohort contains 100 loans, the lender pauses
        # new quotes until every loan in that cohort has closed and its realised
        # profitability can be evaluated. Pauses are not counted as lost bids.
        def _margin_cap_allows(financier) -> bool:
            # ADDED 2026-11-24 (user), MARGIN UTILISATION CAP for the GJC/GJS lender (UTIL_PROFIT_MARGIN_CAP=1):
            # margin = rate in force - breakeven APR (adaptive_extras._breakeven_apr, own closed loans, needs 30 closed loans);
            # the lender stops quoting once lending would take utilisation above the cap for its margin band.
            # Bands (UTIL_PROFIT_MARGIN_CAPS, "lower_margin:cap" checked from the top): >=2 no cap, 1-2 80%, 0-1 60%, -1-0 40%, < -1 20%.
            if os.environ.get("UTIL_PROFIT_MARGIN_CAP", "0") != "1" or financier.apr_strategy != "rule_util_profit_estimator":
                return True
            day_ = int(env.now)
            mc = financier.__dict__.get("_mcap")
            if mc is None or mc[0] != day_:
                import adaptive_extras as _ax
                be_ = _ax._breakeven_apr(financier, day_)
                rate_ = float(financier.base_apr)
                cap_ = 1.0
                if be_ is not None:
                    m_ = rate_ - be_
                    bands_ = []
                    for tok_ in os.environ.get("UTIL_PROFIT_MARGIN_CAPS", "2:1.0,1:0.8,0:0.6,-1:0.4,-1e9:0.2").split(","):
                        lo_, c_ = tok_.split(":")
                        bands_.append((float(lo_), float(c_)))
                    for lo_, c_ in sorted(bands_, reverse=True):
                        if m_ >= lo_:
                            cap_ = c_
                            break
                mc = (day_, cap_, be_)
                financier.__dict__["_mcap"] = mc
                _lf = os.environ.get("UTIL_PROFIT_LOCK_LOG", "")
                if _lf:
                    import csv as _csv_m
                    _f = _lf.replace("_lock_log.csv", "_margincap.csv")
                    _new = not os.path.exists(_f)
                    with open(_f, "a", newline="", encoding="utf-8") as _h:
                        _w = _csv_m.writer(_h)
                        if _new:
                            _w.writerow(["day", "rate", "breakeven", "margin", "util_cap", "util_now"])
                        _w.writerow([day_, round(rate_, 4), "" if be_ is None else round(be_, 3), "" if be_ is None else round(rate_ - be_, 3),
                                     cap_, round((financier.capital - financier.wallet) / financier.capital, 4)])
            if mc[1] >= 1.0:
                return True
            return (financier.capital - financier.wallet + lot_amount) <= mc[1] * financier.capital

        def _warmup_cap_allows(financier) -> bool:
            if not _margin_cap_allows(financier):
                return False
            if financier.apr_strategy in ("rule_util_profit_estimator", "rule_util_rate_learner"):
                warmup_days = int(os.environ.get("UTIL_PROFIT_MODEL_WARMUP_DAYS", "50"))
                if env.now >= warmup_days:
                    return True
                cap = float(os.environ.get("UTIL_PROFIT_WARMUP_CAP", "0.50"))
                deployed_after = financier.capital - financier.wallet + lot_amount
                return deployed_after <= cap * financier.capital
            if financier.apr_strategy != "rule_util_profit_probe":
                return True
            cohort_size = int(os.environ.get("UTIL_PROFIT_COHORT_SIZE", "100"))
            issued = len(financier.loans)
            if issued > 0 and issued % cohort_size == 0:
                latest_cohort = financier.loans[-cohort_size:]
                if not all(loan.closed for loan in latest_cohort):
                    return False
            if issued >= cohort_size:
                return True
            cap = float(os.environ.get("UTIL_PROFIT_WARMUP_CAP", "0.50"))
            deployed_after = financier.capital - financier.wallet + lot_amount
            return deployed_after <= cap * financier.capital

        quote_financiers = [
            financier for financier in financiers
            if financier.wallet >= lot_amount and _warmup_cap_allows(financier)
        ]
        for financier in quote_financiers:
            financier.update_apr(env.now)
            financier.__dict__["_quote_day"] = env.now      # ADDED 2026-12-10: day seen by the breakeven screener

        quotes = []
        for financier in quote_financiers:
            offered_apr, screen = financier.quote_apr_for_borrower(borrower, lot_amount)
            quotes.append((financier, offered_apr, screen))

        eligible_quotes = [
            (financier, quoted_apr, screen)
            for financier, quoted_apr, screen in quotes
            if not screen["reject"]
        ]
        if not eligible_quotes:
            for financier, offered_apr, screen in quotes:
                financier.record_borrower_request(borrower, approved=False)
                perf = financier.compute_portfolio_performance(env.now)
                results.append(
                    {
                        "day": env.now,
                        "borrower": borrower.name,
                        "borrower_shock_profile": borrower.shock_profile,
                        "financier": financier.name,
                        "apr_strategy": financier.apr_strategy,
                        "wholesaler_policy": financier.wholesaler_policy,
                        "decision": "FINANCIER_REJECTED",
                        "amount": lot_amount,
                        "apr": offered_apr,
                        "base_apr": financier.base_apr,
                        "screen_score": screen["score"],
                        "risk_premium": screen["risk_premium"],
                        "borrower_score_apr_adjustment": offered_apr - financier.base_apr,
                        "tenor": tenor,
                        "payoff": financier.prev_payoff,
                        "net_profit": perf["net_profit"],
                        "idle_opportunity_loss": perf["idle_opportunity_loss"],
                        "economic_profit": perf["economic_profit"],
                        "raw_return_on_capital": perf["raw_return_on_capital"],
                        "utilization": perf["utilization"],
                        "fin_wallet": financier.wallet,
                        "fin_capital": financier.capital,
                        "wholesaler_score": financier.borrower_strategy_score(borrower),
                        "reason": screen["reason"],
                    }
                )
            continue

        best_apr = min(quoted_apr for _, quoted_apr, _ in eligible_quotes)
        candidates = [
            (financier, quoted_apr, screen)
            for financier, quoted_apr, screen in eligible_quotes
            if quoted_apr == best_apr
        ]
        financier, offered_apr, screen = random.choice(candidates)

        # Losing the price competition produces a zero update for the older
        # epsilon-greedy learners. UCB1 is excluded because it learns only from
        # realised outcomes of loans that it actually issued.
        for loser, loser_apr, loser_screen in eligible_quotes:
            if loser is financier:
                continue
            # Keep price losses visible in the results.  They are not
            # screening rejections: the lender quoted, but another eligible
            # lender won the request at a lower APR.
            loser_perf = loser.compute_portfolio_performance(env.now)
            results.append(
                {
                    "day": env.now,
                    "borrower": borrower.name,
                    "borrower_shock_profile": borrower.shock_profile,
                    "financier": loser.name,
                    "apr_strategy": loser.apr_strategy,
                    "wholesaler_policy": loser.wholesaler_policy,
                    "decision": "LOST_PRICE",
                    "amount": lot_amount,
                    "apr": loser_apr,
                    "base_apr": loser.base_apr,
                    "screen_score": loser_screen["score"],
                    "risk_premium": loser_screen["risk_premium"],
                    "borrower_score_apr_adjustment": loser_apr - loser.base_apr,
                    "tenor": tenor,
                    "payoff": loser.prev_payoff,
                    "net_profit": loser_perf["net_profit"],
                    "idle_opportunity_loss": loser_perf["idle_opportunity_loss"],
                    "economic_profit": loser_perf["economic_profit"],
                    "raw_return_on_capital": loser_perf["raw_return_on_capital"],
                    "utilization": loser_perf["utilization"],
                    "fin_wallet": loser.wallet,
                    "fin_capital": loser.capital,
                    "wholesaler_score": loser.borrower_strategy_score(borrower),
                    "reason": "Lost price competition",
                }
            )
            loser.cohort10_search_step(False, env.now, lot_amount, tenor, "lost_price")   # lost on price: rejected bid (ladder exploration)
            # ADDED 2026-10-27: pure_rl_smooth handled separately -- it has
            # no last_pure_rl_state_action (it tracks a curve index, not a
            # (state, action) tuple), so it needs its own branch rather than
            # falling through the discrete pure_rl check below.
            if loser.apr_strategy in ("pure_rl_smooth", "linucb_contextual", "thompson_contextual"):
                if loser.last_pure_rl_smooth_action is None:
                    continue
                loss_reward = 0.0
                loser.latest_apr_rl_reward = loss_reward
                loser.update_pure_rl_smooth_q_value(
                    loser.last_pure_rl_smooth_action, loss_reward, current_day=env.now
                )
                continue
            if loser.apr_strategy not in PURE_RL_STRATEGIES:
                continue
            if loser.last_pure_rl_state_action is None:
                continue
            loser_state, loser_action = loser.last_pure_rl_state_action
            loss_reward = 0.0
            loser.latest_apr_rl_reward = loss_reward
            loser.update_pure_rl_q_value(loser_state, loser_action, loss_reward, current_day=env.now)

        financier.record_borrower_request(borrower, approved=True)
        request = borrower.request_loan(
            lot_amount=lot_amount,
            default_days=tenor,
            financier=financier,
            offered_apr=offered_apr,
        )
        request["borrower_rl_state"] = screen.get("borrower_rl_state")
        request["borrower_rl_action"] = screen.get("borrower_rl_action")
        request["borrower_risk_premium_step"] = screen.get("borrower_risk_premium_step")
        request["risk_premium_at_issue"] = float(
            screen.get("risk_premium", offered_apr - financier.base_apr)
        )

        # ADDED 2026-11-07, CAUTIOUS COLD START: until the lender's first loan has closed, total lending may not exceed COHORT5_COLD_START_UTIL_CAP of
        # capital (0 = off). A bid blocked by the cap is not a price rejection, so it does not push the ladder down.
        _cap = float(financier.cold_cap) if cold_start_mode(financier) != "off" else 0.0
        _closed = getattr(financier, "cohort10_closed_loan_counts", None)
        _reexp = bool(getattr(financier, "reexploring", False))
        if _reexp:
            _cap = float(getattr(cfg, "COHORT5_REEXPLORE_UTIL_CAP", 0.05))      # ADDED 2026-11-07: limit while exploring again
        _def_exp = bool(financier.q_default and financier.cohort10_search_active)      # ADDED 2026-11-08: cautious10_def: the limit holds until the exploration ends
        cold_cap_hit = bool(_cap > 0.0 and _closed and (sum(_closed.values()) == 0 or _reexp or _def_exp)
                            and (financier.capital - financier.wallet + lot_amount) > _cap * financier.capital
                            and financier.wallet >= lot_amount)
        if (not cold_cap_hit and _cap > 0.0 and financier.cold_rate_cap > 0.0 and _closed and (sum(_closed.values()) == 0 or _reexp or _def_exp)
                and financier.wallet >= lot_amount
                and financier.cold_open_principal.get(financier.cohort10_current_action, 0.0) + lot_amount
                    > financier.cold_rate_cap * financier.capital):
            cold_cap_hit = True      # ADDED 2026-11-07: per-APR limit during exploration
        if (not cold_cap_hit and financier.q_default and not getattr(cfg, "COHORT5_DEF_SWEEP", True) and financier.cohort10_search_active
                and int(getattr(cfg, "COHORT5_DEF_EXPLORE_MAX_LOANS", 10)) > 0
                and financier.wallet >= lot_amount
                and sum(b_["won"] for b_ in financier.__dict__.get("_bid_stats", {}).values()) >= int(getattr(cfg, "COHORT5_DEF_EXPLORE_MAX_LOANS", 10))):
            cold_cap_hit = True      # ADDED 2026-11-08 (user): during the ladder exploration the lender may issue at most COHORT5_DEF_EXPLORE_MAX_LOANS loans in total
        if financier.wallet < lot_amount or cold_cap_hit:
            perf = financier.compute_portfolio_performance(env.now)
            results.append(
                {
                    "day": env.now,
                    "borrower": borrower.name,
                    "borrower_shock_profile": borrower.shock_profile,
                    "financier": financier.name,
                    "apr_strategy": financier.apr_strategy,
                    "wholesaler_policy": financier.wholesaler_policy,
                    "decision": "FINANCIER_REJECTED",
                    "amount": lot_amount,
                    "apr": offered_apr,
                    "base_apr": financier.base_apr,
                    "screen_score": screen["score"],
                    "risk_premium": screen["risk_premium"],
                    "borrower_score_apr_adjustment": offered_apr - financier.base_apr,
                    "tenor": tenor,
                    "payoff": financier.prev_payoff,
                    "net_profit": perf["net_profit"],
                    "idle_opportunity_loss": perf["idle_opportunity_loss"],
                    "economic_profit": perf["economic_profit"],
                    "raw_return_on_capital": perf["raw_return_on_capital"],
                    "utilization": perf["utilization"],
                    "fin_wallet": financier.wallet,
                    "fin_capital": financier.capital,
                    "reason": "Cold-start utilisation cap" if cold_cap_hit else "Capital shortage",
                }
            )
            if cold_cap_hit:
                financier.cohort10_block_capped = True
                financier.record_bid_outcome("capped")
            else:
                financier.cohort10_search_step(False, env.now, lot_amount, tenor, "capital")
            continue

        accepted, reason, profit_ratio = borrower.decide_accept_loan(
            tenor, lot_amount, offered_apr, score=financier.borrower_strategy_score(borrower)
        )
        if not accepted:
            perf = financier.compute_portfolio_performance(env.now)
            results.append(
                {
                    "day": env.now,
                    "borrower": borrower.name,
                    "borrower_shock_profile": borrower.shock_profile,
                    "financier": financier.name,
                    "apr_strategy": financier.apr_strategy,
                    "wholesaler_policy": financier.wholesaler_policy,
                    "decision": "WHOLESALER_REJECTED",
                    "amount": lot_amount,
                    "apr": offered_apr,
                    "base_apr": financier.base_apr,
                    "screen_score": screen["score"],
                    "risk_premium": screen["risk_premium"],
                    "borrower_score_apr_adjustment": offered_apr - financier.base_apr,
                    "tenor": tenor,
                    "payoff": financier.prev_payoff,
                    "net_profit": perf["net_profit"],
                    "idle_opportunity_loss": perf["idle_opportunity_loss"],
                    "economic_profit": perf["economic_profit"],
                    "raw_return_on_capital": perf["raw_return_on_capital"],
                    "utilization": perf["utilization"],
                    "fin_wallet": financier.wallet,
                    "fin_capital": financier.capital,
                    "wholesaler_score": financier.borrower_strategy_score(borrower),
                    "expected_profit_ratio": profit_ratio,
                    "reason": reason,
                }
            )
            financier.cohort10_search_step(False, env.now, lot_amount, tenor, "declined")   # wholesaler declined our bid
            # CHANGED 2026-10-27: the winning quote is NOT penalised when the
            # borrower itself declines it -- reward = 0 (was first the full
            # -projected_interest, then a scaled version of it; neither
            # applies here any more -- the lost-the-bid case above, where the
            # wholesaler took a DIFFERENT lender's quote, is also reward=0
            # now (no penalty for losing the price competition either).
            # An outright decline (no
            # lender gets the loan at all) is treated as a zero update by the
            # older learners. UCB1 skips it and waits for a closed-loan outcome.
            if financier.apr_strategy in ("pure_rl_smooth", "linucb_contextual", "thompson_contextual"):
                if financier.last_pure_rl_smooth_action is not None:
                    declined_reward = 0.0
                    financier.latest_apr_rl_reward = declined_reward
                    financier.update_pure_rl_smooth_q_value(
                        financier.last_pure_rl_smooth_action, declined_reward, current_day=env.now,
                    )
            elif financier.apr_strategy in PURE_RL_STRATEGIES:
                if financier.last_pure_rl_state_action is not None:
                    declined_state, declined_action = financier.last_pure_rl_state_action
                    declined_reward = 0.0
                    financier.latest_apr_rl_reward = declined_reward
                    financier.update_pure_rl_q_value(
                        declined_state, declined_action, declined_reward, current_day=env.now,
                    )
            continue

        loan = financier.issue_loan(borrower=borrower, request=request, start_day=env.now)
        financier.cohort10_search_step(True, env.now, lot_amount, tenor)   # bid won a loan
        fin_perf = financier.update_apr(env.now)
        wh_perf = borrower.compute_portfolio_performance()
        if cfg.ETS_PAYOFF_TARGET == "old":
            # (old behaviour) ETS also updated here at issue time with the borrower's portfolio payoff. Otherwise the
            # ETS score is updated once per loan, at close (see ETS_PAYOFF_TARGET in design_config.py).
            borrower.update_egt(
                wh_perf["payoff"],
                env.now,
                alpha=borrower_egt_alpha,
                eta=borrower_egt_eta,
                model=financier.wholesaler_policy,
            )

        results.append(
            {
                "day": env.now,
                "borrower": borrower.name,
                "borrower_shock_profile": borrower.shock_profile,
                "financier": financier.name,
                "apr_strategy": financier.apr_strategy,
                "wholesaler_policy": financier.wholesaler_policy,
                "decision": "WHOLESALER_ACCEPTED",
                "amount": lot_amount,
                "apr": loan.apr,
                "base_apr": loan.base_apr_at_issue,
                "screen_score": screen["score"],
                "risk_premium": screen["risk_premium"],
                "borrower_rl_state": screen.get("borrower_rl_state"),
                "borrower_rl_action": screen.get("borrower_rl_action"),
                "borrower_risk_premium_step": screen.get("borrower_risk_premium_step"),
                "risk_premium_at_issue": loan.risk_premium_at_issue,
                "apr_rl_state_at_issue": loan.apr_rl_state_at_issue,
                "apr_rl_action_at_issue": loan.apr_rl_action_at_issue,
                "projected_interest_at_issue": loan.projected_interest_at_issue,
                "opportunity_loss_at_issue": loan.opportunity_loss_at_issue,
                "projected_apr_rl_reward": loan.projected_apr_rl_reward,
                "borrower_score_at_issue": loan.borrower_score_at_issue,
                "borrower_score_apr_adjustment": loan.borrower_score_apr_adjustment,
                "tenor": tenor,
                "payoff": fin_perf["payoff"],
                "net_profit": fin_perf["net_profit"],
                "idle_opportunity_loss": fin_perf["idle_opportunity_loss"],
                "economic_profit": fin_perf["economic_profit"],
                "raw_return_on_capital": fin_perf["raw_return_on_capital"],
                "utilization": fin_perf["utilization"],
                "fin_wallet": financier.wallet,
                "fin_capital": financier.capital,
                "financier_score": financier.score,
                "wholesaler_payoff": wh_perf["payoff"],
                "wholesaler_score": financier.borrower_strategy_score(borrower),
                "wholesaler_default_rate": wh_perf["default_rate"],
                "wholesaler_profit_pct": wh_perf["profit_pct"],
                "expected_profit_ratio": profit_ratio,
                "reason": reason,
            }
        )

        repay_delay = int(tenor * random.uniform(0.9, 1.02))
        env.process(
            repayment_process(
                env, loan, repay_delay, loans_log, borrower_egt_alpha, borrower_egt_eta, financiers
            )
        )


def delayed_borrower_process(
    env: simpy.Environment,
    start_day: int,
    borrower: Borrower,
    financiers: list[Financier],
    results: list[dict[str, Any]],
    loans_log: list[dict[str, Any]],
    request_until: int,
    borrower_egt_alpha: float = cfg.BORROWER_EGT_ALPHA,
    borrower_egt_eta: float = cfg.BORROWER_EGT_ETA,
    borrower_request_timeout_range: tuple[int, int] = cfg.BORROWER_REQUEST_TIMEOUT_RANGE,
    borrower_demand_schedule: list[tuple[int, float]] | None = None,
    borrower_lot_amount_range: tuple[float, float] = cfg.BORROWER_LOT_AMOUNT_RANGE,
    borrower_lot_amount_schedule: list[tuple[int, tuple[float, float]]] | None = None,
    borrower_tenor_range: tuple[int, int] = cfg.BORROWER_TENOR_RANGE,
) -> Any:
    if start_day > 0:
        yield env.timeout(start_day)
    if env.now >= request_until:
        return
    env.process(
        borrower_process(
            env,
            borrower,
            financiers,
            results,
            loans_log,
            request_until,
            borrower_egt_alpha=borrower_egt_alpha,
            borrower_egt_eta=borrower_egt_eta,
            borrower_request_timeout_range=borrower_request_timeout_range,
            borrower_demand_schedule=borrower_demand_schedule,
            borrower_lot_amount_range=borrower_lot_amount_range,
            borrower_lot_amount_schedule=borrower_lot_amount_schedule,
            borrower_tenor_range=borrower_tenor_range,
        )
    )


def rl5_capital_update_process(env: simpy.Environment, financier: Financier, days: int):
    """Close each configured reward block after that day's loan events."""
    financier.update_rl5_capital_policy(0.0)
    interval = cfg.RL50_UPDATE_INTERVAL_DAYS
    boundary = interval
    while boundary <= days:
        # Integer-day loan events execute first; the offset includes every
        # maturity and repayment occurring on the boundary day.
        yield env.timeout(max(0.0, boundary + 1e-6 - env.now))
        financier.update_rl5_capital_policy(env.now, close_block=True)
        boundary += interval


def cohort10_update_process(env: simpy.Environment, financier: Financier, days: int):
    """Update closed-loan cohorts and choose a new APR every decision period."""
    financier.initialize_cohort10_policy()
    interval = cfg.COHORT10_DECISION_INTERVAL_DAYS
    if interval <= 0:
        raise ValueError("COHORT10_DECISION_INTERVAL_DAYS must be positive")
    boundary = interval
    while boundary <= days:
        # Loan repayments and closures on the boundary day are processed first.
        yield env.timeout(max(0.0, boundary + 1e-6 - env.now))
        financier.cohort10_now = float(env.now)
        if (financier.acc_down and not financier.cohort10_search_active and getattr(cfg, "COHORT5_ACCDOWN_EVENT_ONLY", True)):
            # ADDED 2026-11-10 (user): after the exploration AccDown decides only when a loan closes (the 2-day tick only moves the clock),
            # except the low-acceptance step down (COHORT5_ACCDOWN_TICK_STEPDOWN), which can fire before any loan at the held APR has closed
            if getattr(cfg, "COHORT5_ACCDOWN_TICK_STEPDOWN", False):
                financier.acc_tick_stepdown()
            if getattr(cfg, "COHORT5_ACCDOWN_CHANGE_TEST", False):
                financier.acc_change_test()      # ADDED 2026-11-10 (user): acceptance change test every 5 days
        else:
            financier.update_cohort10_policy()
        boundary += interval


def repayment_process(
    env: simpy.Environment,
    loan: Loan,
    delay: int,
    loans_log: list[dict[str, Any]],
    borrower_egt_alpha: float = cfg.BORROWER_EGT_ALPHA,
    borrower_egt_eta: float = cfg.BORROWER_EGT_ETA,
    financiers: list[Financier] | None = None,
) -> Any:
    realized_margin = loan.borrower.margin
    shock_hit = random.random() < loan.borrower.shock_probability
    shock_multiplier = 1.0
    up_shock_hit = False
    if shock_hit:
        low, high = loan.borrower.shock_multiplier_range
        shock_multiplier = random.uniform(low, high)
        realized_margin = shock_multiplier
    elif loan.borrower.up_shock_probability > 0 and random.random() < loan.borrower.up_shock_probability:
        # Independent of the downside-stress mechanism above: a borrower not
        # hit by a stress shock still experiences ordinary bidirectional
        # market volatility, not a permanently frozen baseline margin.
        # Guarded by "> 0" so that a disabled up-shock (probability 0.0, the
        # current default -- see design_config.UP_SHOCK_PROBABILITY) consumes
        # NO random draw at all, rather than calling random.random() and
        # discarding it. Before this guard (added 2026-10-24), the discarded
        # call still shifted every later random() in the run by one slot
        # whenever this branch was reached, so a seed no longer reproduced
        # results from before this feature was added even with up-shock
        # switched off -- see the finance_egt_manuscript.md reproducibility
        # note for the single-seed comparison that surfaced this.
        up_shock_hit = True
        low, high = loan.borrower.up_shock_range
        realized_margin = random.uniform(low, high)

    repayment_days = max(1, delay)
    total_cash_available = max(0.0, (1.0 + realized_margin) * loan.principal)
    loan.scheduled_daily_payment = total_cash_available / repayment_days

    for _ in range(min(repayment_days, loan.tenor_days)):
        yield env.timeout(1)
        loan.apply_partial_payment(env.now, loan.scheduled_daily_payment, realized_margin)
        if loan.closed:
            break

    if not loan.closed:
        # A finished cash schedule is not itself a default event. Keep the
        # unpaid loan open until the contractual due day.
        if env.now < loan.due_day():
            yield env.timeout(loan.due_day() - env.now)
        loan.close_as_default(env.now)

    summary = loan.summary()
    default_amount = max(0.0, summary["principal"] - summary["principal_paid"])
    if loan.financier.apr_strategy in PURE_RL_STRATEGIES:
        realized_reward_amount = (
            summary["interest_paid"]
            + summary["penalty_paid"]
            - cfg.APR_DEFAULT_LOSS_MULTIPLIER * default_amount
        )
        loan.realized_apr_rl_reward = loan.financier.loss_averse_realized_reward(
            realized_reward_amount,
            loan.principal,
        )
        loan.financier.latest_apr_rl_reward = loan.realized_apr_rl_reward
        loan.financier.update_pure_rl_q_value(
            loan.apr_rl_state_at_issue,
            loan.apr_rl_action_at_issue,
            loan.realized_apr_rl_reward,
            current_day=int(env.now),
            baseline_override=loan.apr_rl_q_old_at_issue,
            reward_phase="close",
        )
    elif loan.financier.apr_strategy == "pure_ucb1":
        realized_reward_amount = (
            summary["interest_paid"]
            + summary["penalty_paid"]
            - default_amount
        )
        loan.realized_apr_rl_reward = (
            0.0 if loan.principal <= 0.0
            else 100.0 * realized_reward_amount / loan.principal
        )
        loan.financier.latest_apr_rl_reward = loan.realized_apr_rl_reward
        loan.financier.update_pure_ucb1_q_value(
            loan.apr_rl_state_at_issue,
            loan.apr_rl_action_at_issue,
            loan.realized_apr_rl_reward,
            current_day=int(env.now),
        )
    elif loan.financier.apr_strategy in ("pure_rl_smooth", "linucb_contextual", "thompson_contextual"):
        realized_reward_amount = (
            summary["interest_paid"]
            + summary["penalty_paid"]
            - cfg.APR_DEFAULT_LOSS_MULTIPLIER * default_amount
        )
        loan.realized_apr_rl_reward = loan.financier.loss_averse_realized_reward(
            realized_reward_amount,
            loan.principal,
        )
        loan.financier.latest_apr_rl_reward = loan.realized_apr_rl_reward
        loan.financier.update_pure_rl_smooth_q_value(
            loan.apr_rl_smooth_curve_at_issue,
            loan.realized_apr_rl_reward,
            current_day=int(env.now),
            baseline_override=loan.apr_rl_smooth_q_old_at_issue,
            reward_phase="close",
            loan_context=loan,
        )
    elif loan.financier.apr_strategy in COHORT_STRATEGIES:
        realized_reward_amount = (
            summary["interest_paid"]
            + summary["penalty_paid"]
            - default_amount
        )
        loan.realized_apr_rl_reward = realized_reward_amount / max(1.0, loan.principal)
        loan.financier.latest_apr_rl_reward = loan.realized_apr_rl_reward
        loan.financier.cohort10_close_day = int(env.now)
        loan.financier.last_close_defaulted = default_amount > 1e-9
        if loan.financier.q_default:
            # ADDED 2026-11-08 (cautious10_def, expected_profit mode): whole-history totals for the expected-profit Q
            _g = loan.financier.__dict__.setdefault("_def_glob", {"k_sum": 0.0, "n": 0, "defamt": 0.0, "ndef": 0})
            _apr_i = float(loan.cohort10_action_at_issue or 0.0)
            if _apr_i > 0.0:
                _g["k_sum"] += (summary["interest_paid"] + summary["penalty_paid"]) / _apr_i   # interest earned per APR point on this loan
                _g["n"] += 1
                if loan.principal > 0.0:
                    # ADDED 2026-11-08 (user's formula): average loan size and the average "time factor" (years) = interest / (APR x principal)
                    _g["pr_sum"] = _g.get("pr_sum", 0.0) + float(loan.principal)
                    _g["f_sum"] = _g.get("f_sum", 0.0) + (summary["interest_paid"] + summary["penalty_paid"]) / (_apr_i / 100.0 * float(loan.principal))
                    _g["n_pr"] = _g.get("n_pr", 0) + 1
            if default_amount > 1e-9:
                _g["defamt"] += default_amount
                _g["ndef"] += 1
            _pp = loan.financier.__dict__.setdefault("_def_profit", {}).setdefault(_apr_i, [0.0, 0])
            _pp[0] += realized_reward_amount
            _pp[1] += 1      # ADDED 2026-11-08: profit sum and count per APR (mean-profit Q table)
        if loan.financier.reexploring and loan.explore_epoch == loan.financier.reexplore_epoch:
            loan.financier.reexplore_new_closed += 1
        if loan.financier.acc_down:
            # ADDED 2026-11-10 (user): closed-loan book for the breakeven APR: (day, principal, tenor days, default amount x loss multiplier, penalty income)
            loan.financier.__dict__.setdefault("_be_log", []).append((float(env.now), float(summary["interest_paid"]), float(loan.apr), default_amount > 1e-9,
                                                                     float(cfg.APR_DEFAULT_LOSS_MULTIPLIER) * float(default_amount)))
        if not (loan.financier.acc_down and float(loan.start_day) < float(loan.financier.__dict__.get("_q_epoch", -1.0))):
            # (ADDED 2026-11-10, user: a loan issued before the last Q reset is ignored when it closes)
            loan.financier.record_cohort10_outcome(
                loan.cohort10_action_at_issue,
                realized_reward_amount,
                loan.principal,
                state=loan.cohort10_state_at_issue,
            )
        if loan.financier.q_window_days > 0.0:
            # ADDED 2026-11-07 (cautious10): the Q table is updated every time a loan closes (not only at the 2-day decision);
            # the APR itself is still chosen at the 2-day decision.
            loan.financier.cohort10_now = float(env.now)
            loan.financier.apply_cohort10_pending_updates()
            loan.financier._cohort10_expire_q_window()
            if (loan.financier.q_default and not getattr(cfg, "COHORT5_DEF_SWEEP", True) and loan.financier.cohort10_search_active
                    and loan.financier.def_explore_ended(sum(loan.financier.cohort10_closed_loan_counts.values()))):
                # ADDED 2026-11-08: the ladder exploration also ends when the first loan closes (bids blocked by the loan limit do not run the ladder)
                _f = loan.financier
                _g_ = sorted(_f._cohort_actions())
                _f.cohort10_search_active = False
                _f.reexploring = False
                _f.cohort10_current_action = _g_[max(_f.cohort10_search_acc)] if _f.cohort10_search_acc else _f.cohort10_current_action
                if getattr(cfg, "COHORT5_DEF_BREAKEVEN", True):
                    _f.cohort10_current_action = _f.def_lowest_positive_rate() or _f.def_jump_rate(_f.cohort10_current_action)      # ADDED 2026-11-08: jump to the lowest APR with a positive expected profit
                _f._jump_hold = True
            if not loan.financier.cohort10_search_active:
                # ADDED 2026-11-07 (cautious10): the APR is also chosen again whenever a loan closes (outside exploration).
                # The 2-day decision bookkeeping (decision count, loans-in-block flags) is left untouched.
                _f = loan.financier
                _keep = (_f.cohort10_decision_count, _f.cohort10_block_loans, _f.cohort10_block_capped, _f.cohort10_ladder_loans)
                _f._event_decision = True
                try:
                    _f.update_cohort10_policy()
                finally:
                    _f._event_decision = False
                _f.cohort10_decision_count, _f.cohort10_block_loans, _f.cohort10_block_capped, _f.cohort10_ladder_loans = _keep
    loan.financier.update_borrower_learning(
        loan,
        summary,
        borrower_egt_alpha=borrower_egt_alpha,
        borrower_egt_eta=borrower_egt_eta,
        current_day=int(env.now),
    )
    # Shared-ledger RL screeners observe the outcome regardless of which
    # screener issued the loan.  The loan's issue-time premium is the action
    # label; no other borrower state is used.
    for observer in financiers or []:
        if observer is not loan.financier and observer.wholesaler_policy == "rl_wholesaler_2day":
            observer.observe_shared_closed_loan(loan, summary)
    fin_perf = loan.financier.update_apr(env.now)
    wh_perf = loan.borrower.compute_portfolio_performance()
    # ETS target: see ETS_PAYOFF_TARGET in design_config.py (default: the wholesaler's cumulative profit)
    # "cumulative": the wholesaler's cumulative profit (repaid - taken) / taken over all its closed loans from all lenders;
    # "loan": this loan's ratio rho = (interest + penalty - unrecovered principal) / principal; both rescaled to 0..1.
    _book = loan.borrower.__dict__.get("_ratio_book")
    if _book is not None:       # running book of cumulative profit ratios (used by SCREENING_PROFIT_SCALE = "minmax")
        _book[loan.borrower.name] = wholesaler_profit_ratio(loan.borrower)
    if cfg.ETS_PAYOFF_TARGET == "cumulative":
        # the wholesaler's cumulative profit over ALL its closed loans from ALL lenders (repaid - taken) / taken,
        # normalised to 0..1 (design_config.SCREENING_PROFIT_SCALE: running min-max over wholesalers, or the fixed range)
        ets_payoff = profit_scale(wholesaler_profit_ratio(loan.borrower), loan.borrower)
    elif cfg.ETS_PAYOFF_TARGET == "loan":
        ets_payoff = profit_scale(float(summary["fin_profit_pct"]), loan.borrower)
    else:
        ets_payoff = wh_perf["payoff"]
    _ets_ref = None
    if getattr(cfg, "ETS_GAP_REFERENCE", "own_average") == "population" and cfg.ETS_PAYOFF_TARGET == "cumulative":
        # average scaled payoff x of all wholesalers with history (the mean of their scaled ratios, so clipping is respected)
        _ets_ref = (sum(profit_scale(_r, loan.borrower) for _r in _book.values()) / len(_book)) if _book else 0.5
    loan.borrower.__dict__["_ets_reference"] = _ets_ref
    # ADDED 2026-11-04 (ETS_GAP_SCALE = "spread"): the gap is divided by the spread (standard deviation) of the scaled
    # payoffs of all wholesalers with history, so it reads "how many spreads above/below the population".
    _ets_spread = None
    if _ets_ref is not None and _book and getattr(cfg, "ETS_GAP_SCALE", "raw") == "spread":
        _xs = [profit_scale(_r, loan.borrower) for _r in _book.values()]
        _mean = sum(_xs) / len(_xs)
        _std = math.sqrt(sum((_v - _mean) ** 2 for _v in _xs) / len(_xs))
        _ets_spread = max(_std, float(getattr(cfg, "ETS_GAP_MIN_SPREAD", 0.05)))
    loan.borrower.__dict__["_ets_spread"] = _ets_spread
    loan.borrower.update_egt(
        ets_payoff,
        env.now,
        alpha=borrower_egt_alpha,
        eta=borrower_egt_eta,
        model=loan.financier.wholesaler_policy,
    )

    loans_log.append(
        {
            "day": env.now,
            "start_day": loan.start_day,
            "borrower": loan.borrower.name,
            "borrower_shock_profile": loan.borrower.shock_profile,
            "financier": loan.financier.name,
            "apr_strategy": loan.financier.apr_strategy,
            "wholesaler_policy": loan.financier.wholesaler_policy,
            "decision": "DEFAULT" if summary["is_default"] else "WHOLESALER_REPAID",
            "amount": loan.principal,
            "apr": loan.apr,
            "base_apr": loan.base_apr_at_issue,
            "borrower_score_at_issue": loan.borrower_score_at_issue,
            "borrower_score_apr_adjustment": loan.borrower_score_apr_adjustment,
            "borrower_rl_state": loan.borrower_rl_state,
            "borrower_rl_action": loan.borrower_rl_action,
            "borrower_risk_premium_step": loan.borrower_risk_premium_step,
            "risk_premium_at_issue": loan.risk_premium_at_issue,
            "apr_rl_state_at_issue": loan.apr_rl_state_at_issue,
            "apr_rl_action_at_issue": loan.apr_rl_action_at_issue,
            "cohort10_action_at_issue": loan.cohort10_action_at_issue,
            "projected_interest_at_issue": loan.projected_interest_at_issue,
            "opportunity_loss_at_issue": loan.opportunity_loss_at_issue,
            "projected_apr_rl_reward": loan.projected_apr_rl_reward,
            "realized_apr_rl_reward": loan.realized_apr_rl_reward,
            "tenor": loan.tenor_days,
            "repay_day": env.now,
            "profit_financier": summary["fin_profit_pct"],
            "fin_profit_abs": summary["fin_profit"],
            "profit_wholesaler": summary["borrower_profit_pct"],
            "wh_profit_abs": summary["borrower_net_profit"],
            "is_default": summary["is_default"],
            "loan_status": summary["loan_status"],
            "recovery_ratio": summary["recovery_ratio"],
            "payoff": fin_perf["payoff"],
            "net_profit": fin_perf["net_profit"],
            "idle_opportunity_loss": fin_perf["idle_opportunity_loss"],
            "economic_profit": fin_perf["economic_profit"],
            "raw_return_on_capital": fin_perf["raw_return_on_capital"],
            "utilization": fin_perf["utilization"],
            "wholesaler_payoff": wh_perf["payoff"],
            "wholesaler_score": loan.financier.borrower_strategy_score(loan.borrower),
            "wholesaler_default_rate": wh_perf["default_rate"],
            "wholesaler_profit_pct": wh_perf["profit_pct"],
            "fin_wallet": loan.financier.wallet,
            "fin_capital": loan.financier.capital,
            "outstanding_principal": loan.outstanding_principal,
            "realized_margin": loan.realized_margin,
            "shock_hit": shock_hit,
            "shock_multiplier": shock_multiplier,
            "up_shock_hit": up_shock_hit,
            **(
                {
                    f"sc_{name}": value
                    for name, value in zip(SCORECARD_FEATURES, loan.scorecard_features)
                }
                if loan.scorecard_features is not None
                else {}
            ),
            "scheduled_daily_payment": summary["scheduled_daily_payment"],
            "payment_count": summary["payment_count"],
            "principal_paid": summary["principal_paid"],
            "accrued_interest_due": summary["accrued_interest_due"],
            "accrued_penalty_due": summary["accrued_penalty_due"],
            "interest_paid": summary["interest_paid"],
            "penalty_paid": summary["penalty_paid"],
        }
    )


def build_financiers(
    apr_strategies: list[str] | None = None,
    wholesaler_policies: list[str] | None = None,
    financier_names: list[str] | None = None,
    base_aprs: list[float] | None = None,
    apr_alphas: list[float] | None = None,
    apr_gammas: list[float] | None = None,
    apr_epsilons: list[float] | None = None,
    apr_epsilon_decay_mode: str = cfg.APR_EPSILON_DECAY_MODE,
    apr_epsilon_target_updates: int = cfg.APR_EPSILON_TARGET_UPDATES,
    apr_training_end_day: int | None = None,
    apr_freeze_after_updates: int | None = None,
    financier_egt_alphas: list[float] | None = None,
    financier_egt_etas: list[float] | None = None,
    borrower_alphas: list[float] | None = None,
    borrower_gammas: list[float] | None = None,
    borrower_epsilons: list[float] | None = None,
    borrower_premium_default_loss_weights: list[float] | None = None,
    borrower_accepted_loan_rewards: list[float] | None = None,
    borrower_utilization_reward_weights: list[float] | None = None,
    borrower_overpricing_penalty_weights: list[float] | None = None,
    borrower_default_penalties: list[float] | None = None,
    borrower_delay_penalty_weights: list[float] | None = None,
    borrower_premium_action_sets: list[tuple[float, ...]] | None = None,
    apr_curve_power_sets: list[tuple[float, ...]] | None = None,
    apr_multiplier_sets: list[tuple[float, ...]] | None = None,
    pure_rl_apr_action_sets: list[tuple[float, ...]] | None = None,
    q_table_path: Path | None = None,
    uncapped_apr: bool = False,
    initial_wallet: float = 10_000_000.0,
    initial_capital: float = 10_000_000.0,
) -> list[Financier]:
    if apr_epsilon_decay_mode not in {"updates", "calendar"}:
        raise ValueError("apr_epsilon_decay_mode must be 'updates' or 'calendar'")
    if apr_epsilon_target_updates <= 0:
        raise ValueError("apr_epsilon_target_updates must be positive")
    apr_strategies = apr_strategies or DEFAULT_APR_STRATEGIES
    wholesaler_policies = wholesaler_policies or DEFAULT_WHOLESALER_POLICIES
    validate_strategy_list("APR strategies", apr_strategies, VALID_APR_STRATEGIES)
    validate_strategy_list("wholesaler policies", wholesaler_policies, VALID_WHOLESALER_POLICIES)

    financier_count = max(len(apr_strategies), len(wholesaler_policies))
    apr_strategies = expand_or_validate(apr_strategies, financier_count, "APR strategies")
    wholesaler_policies = expand_or_validate(wholesaler_policies, financier_count, "Wholesaler policies")
    financier_names = (
        DEFAULT_FINANCIER_NAMES
        if financier_names is None and financier_count == len(DEFAULT_FINANCIER_NAMES)
        else financier_names
    )
    if financier_names is None:
        financier_names = [
            default_financier_name(apr_strategy, wholesaler_policy, index)
            for index, (apr_strategy, wholesaler_policy) in enumerate(
                zip(apr_strategies, wholesaler_policies), start=1
            )
        ]
    financier_names = expand_or_validate(financier_names, financier_count, "Financier names")
    base_aprs = expand_or_validate(base_aprs or [cfg.APR_MIN], financier_count, "Base APRs")
    apr_alphas = expand_or_validate(apr_alphas or [cfg.APR_ALPHA], financier_count, "APR alphas")
    apr_gammas = expand_or_validate(apr_gammas or [cfg.APR_GAMMA], financier_count, "APR gammas")
    apr_epsilons = expand_or_validate(
        apr_epsilons or [cfg.APR_EPSILON_INITIAL], financier_count, "APR epsilons"
    )
    financier_egt_alphas = expand_or_validate(
        financier_egt_alphas or [0.3], financier_count, "Financier EGT alphas"
    )
    financier_egt_etas = expand_or_validate(
        financier_egt_etas or [200.0], financier_count, "Financier EGT etas"
    )
    borrower_alphas = expand_or_validate(
        borrower_alphas or [cfg.BORROWER_ALPHA], financier_count, "Borrower RL alphas"
    )
    borrower_gammas = expand_or_validate(
        borrower_gammas or [cfg.BORROWER_GAMMA], financier_count, "Borrower RL gammas"
    )
    borrower_epsilons = expand_or_validate(
        borrower_epsilons or [cfg.BORROWER_EPSILON_INITIAL],
        financier_count,
        "Borrower RL epsilons",
    )
    borrower_premium_default_loss_weights = expand_or_validate(
        borrower_premium_default_loss_weights or [1.0],
        financier_count,
        "Borrower premium default-loss weights",
    )
    borrower_accepted_loan_rewards = expand_or_validate(
        borrower_accepted_loan_rewards or [0.0],
        financier_count,
        "Borrower accepted-loan rewards",
    )
    borrower_utilization_reward_weights = expand_or_validate(
        borrower_utilization_reward_weights or [0.0],
        financier_count,
        "Borrower utilization reward weights",
    )
    borrower_overpricing_penalty_weights = expand_or_validate(
        borrower_overpricing_penalty_weights or [0.0],
        financier_count,
        "Borrower overpricing penalty weights",
    )
    borrower_default_penalties = expand_or_validate(
        borrower_default_penalties or [1.0],
        financier_count,
        "Borrower default penalties",
    )
    borrower_delay_penalty_weights = expand_or_validate(
        borrower_delay_penalty_weights or [0.25],
        financier_count,
        "Borrower delay penalty weights",
    )
    borrower_premium_action_sets = expand_or_validate(
        borrower_premium_action_sets or [cfg.BORROWER_PREMIUM_ACTIONS],
        financier_count,
        "Borrower premium action sets",
    )

    pure_rl_apr_action_sets = expand_or_validate(
        pure_rl_apr_action_sets or [cfg.APR_ACTIONS],
        financier_count,
        "Pure RL APR action sets",
    )

    min_apr = -1_000_000.0 if uncapped_apr else cfg.APR_MIN
    max_apr = 1_000_000.0 if uncapped_apr else cfg.APR_MAX
    min_offer_apr = -1_000_000.0 if uncapped_apr else cfg.APR_MIN
    max_offer_apr = 1_000_000.0 if uncapped_apr else float(os.environ.get("MAX_QUOTE_APR", cfg.APR_MAX))   # ADDED 2026-12-17 (user): quote cap; base stays <= APR_MAX

    financiers: list[Financier] = []
    for (
        name,
        apr_strategy,
        wholesaler_policy,
        base_apr,
        apr_alpha,
        apr_gamma,
        apr_epsilon,
        financier_egt_alpha,
        financier_egt_eta,
        borrower_alpha,
        borrower_gamma,
        borrower_epsilon,
        borrower_premium_default_loss_weight,
        borrower_accepted_loan_reward,
        borrower_utilization_reward_weight,
        borrower_overpricing_penalty_weight,
        borrower_default_penalty,
        borrower_delay_penalty_weight,
        borrower_premium_actions,

        pure_rl_apr_actions,
    ) in zip(
        financier_names,
        apr_strategies,
        wholesaler_policies,
        base_aprs,
        apr_alphas,
        apr_gammas,
        apr_epsilons,
        financier_egt_alphas,
        financier_egt_etas,
        borrower_alphas,
        borrower_gammas,
        borrower_epsilons,
        borrower_premium_default_loss_weights,
        borrower_accepted_loan_rewards,
        borrower_utilization_reward_weights,
        borrower_overpricing_penalty_weights,
        borrower_default_penalties,
        borrower_delay_penalty_weights,
        borrower_premium_action_sets,

        pure_rl_apr_action_sets,
    ):
        apr_learning_weight = 300.0
        max_apr_step = 2.0
        reduced_action_rl = apr_strategy == "pure_rl_reduced_actions"
        _qdef = apr_strategy == CAUTIOUS10DEF_STRATEGY
        _accdown = apr_strategy == ACCDOWN_STRATEGY
        if _accdown:
            apr_strategy = "rl_cohort_recency_loan_return"      # ADDED 2026-11-09 (user): runs as the Recency lender; only the Q window (30 days) and the step-down rule differ
        if _qdef:
            apr_strategy = CAUTIOUS10_STRATEGY      # ADDED 2026-11-08: same cautious10 set-up, only Q and the choice rule differ
        _cautious = apr_strategy in (CAUTIOUS_STRATEGY, CAUTIOUS20_STRATEGY, CAUTIOUS10_STRATEGY)
        _reexplore = apr_strategy == CAUTIOUS10_STRATEGY
        _cold_cap = float(getattr(cfg, "COHORT5_COLD_START_UTIL_CAP_20", 0.20)) if apr_strategy == CAUTIOUS20_STRATEGY else float(getattr(cfg, "COHORT5_COLD_START_UTIL_CAP", 0.0))
        _cold_rate_cap = 0.0
        _q_days = 0.0
        if apr_strategy == CAUTIOUS10_STRATEGY:
            _cold_cap = float(getattr(cfg, "COHORT5_COLD_START_UTIL_CAP_10", 0.10))
            _cold_rate_cap = float(getattr(cfg, "COHORT5_COLD_START_RATE_CAP", 0.05))
            _q_days = float(getattr(cfg, "COHORT5_CAUTIOUS10_Q_DAYS", 5.0))
            if _qdef:
                _cold_cap = float(getattr(cfg, "COHORT5_DEF_SWEEP_UTIL_CAP", 0.0)) if getattr(cfg, "COHORT5_DEF_SWEEP", True) else float(getattr(cfg, "COHORT5_DEF_EXPLORE_UTIL_CAP", 0.10))      # ADDED 2026-11-08: sweep: no limit; ladder exploration: COHORT5_DEF_EXPLORE_UTIL_CAP of capital
                _cold_rate_cap = 0.0
        if _qdef and str(getattr(cfg, "COHORT5_DEF_PICK", "ladder_floor")) == "recency_zones":
            _q_days = float(getattr(cfg, "COHORT5_DEF_ZONE_Q_DAYS", 0.0)); _reexplore = False      # ADDED 2026-11-09: no cautious re-exploration; Q window = last COHORT5_DEF_ZONE_Q_DAYS days (0 = last N closed loans)
        if _accdown:
            _q_days = float(getattr(cfg, "COHORT5_ACCDOWN_Q_DAYS", 30.0))
        if _cautious:
            apr_strategy = "rl_cohort_recency_loan_return"      # ADDED 2026-11-07: runs as Recency RL with the cautious cold start
        financiers.append(
            Financier(
                name,
                wallet=initial_wallet,
                capital=initial_capital,
                initial_capital=initial_capital,
                prev_capital=initial_capital,
                prev_capital_for_reward=initial_capital,
                base_apr=base_apr,
                apr_strategy=apr_strategy,
                cautious=_cautious,
                cold_cap=_cold_cap,
                cold_rate_cap=_cold_rate_cap,
                q_window_days=_q_days,
                reexplore=_reexplore,
                q_default=_qdef,
                acc_down=_accdown,
                wholesaler_policy=wholesaler_policy,
                min_apr=min_apr,
                max_apr=max_apr,
                min_offer_apr=min_offer_apr,
                max_offer_apr=max_offer_apr,
                apr_learning_weight=apr_learning_weight,
                max_apr_step=max_apr_step,
                egt_alpha=financier_egt_alpha,
                egt_eta=financier_egt_eta,
                apr_alpha=apr_alpha,
                apr_gamma=apr_gamma,
                apr_epsilon=apr_epsilon,
                apr_epsilon_min=cfg.APR_EPSILON_MIN,
                apr_epsilon_decay=cfg.APR_EPSILON_CALENDAR_DECAY,
                apr_epsilon_decay_mode=apr_epsilon_decay_mode,
                apr_epsilon_target_updates=apr_epsilon_target_updates,
                apr_training_end_day=apr_training_end_day,
                apr_freeze_after_updates=apr_freeze_after_updates,
                borrower_alpha=borrower_alpha,
                borrower_gamma=borrower_gamma,
                borrower_epsilon=borrower_epsilon,
                borrower_premium_default_loss_weight=borrower_premium_default_loss_weight,
                borrower_accepted_loan_reward=borrower_accepted_loan_reward,
                borrower_utilization_reward_weight=borrower_utilization_reward_weight,
                borrower_overpricing_penalty_weight=borrower_overpricing_penalty_weight,
                borrower_default_penalty=borrower_default_penalty,
                borrower_delay_penalty_weight=borrower_delay_penalty_weight,
                borrower_premium_actions=borrower_premium_actions,

                pure_rl_apr_actions=(REDUCED_RL_APR_ACTIONS if reduced_action_rl else pure_rl_apr_actions),
            )
        )
    return financiers


def load_q_tables(financiers: list[Financier], q_table_path: Path | None) -> None:
    if q_table_path is None:
        return
    payload = json.loads(q_table_path.read_text(encoding="utf-8"))
    for financier in financiers:
        if financier.name in payload:
            financier.import_q_tables(payload[financier.name])


REGIME_HOOK = None   # ADDED 2026-11-04: set by regime_extras.install() (Stage 1c); None = off


# ADDED 2026-11-04: pre-trained priors (design_config.SCORING_PRETRAINED_LOAD_JSON), filled by extra_scoring at the start of each
# run: "ets" (start score of a new wholesaler), "profit_ema" (score of a wholesaler with no closed loans), "bayes" (profitable, loss prior),
# "rate_q" ({bin: last profit ratios}). Empty = the blank defaults (0.5, 0.5, (1, 1), none).
PRETRAINED_PRIORS: dict[str, Any] = {}


def run_simulation(
    days: int,
    seed: int,
    drain_outstanding: bool = True,
    apr_strategies: list[str] | None = None,
    wholesaler_policies: list[str] | None = None,
    financier_names: list[str] | None = None,
    base_aprs: list[float] | None = None,
    apr_alphas: list[float] | None = None,
    apr_gammas: list[float] | None = None,
    apr_epsilons: list[float] | None = None,
    apr_epsilon_decay_mode: str = cfg.APR_EPSILON_DECAY_MODE,
    apr_epsilon_target_updates: int = cfg.APR_EPSILON_TARGET_UPDATES,
    apr_training_end_day: int | None = None,
    apr_freeze_after_updates: int | None = None,
    financier_egt_alphas: list[float] | None = None,
    financier_egt_etas: list[float] | None = None,
    borrower_alphas: list[float] | None = None,
    borrower_gammas: list[float] | None = None,
    borrower_epsilons: list[float] | None = None,
    borrower_premium_default_loss_weights: list[float] | None = None,
    borrower_accepted_loan_rewards: list[float] | None = None,
    borrower_utilization_reward_weights: list[float] | None = None,
    borrower_overpricing_penalty_weights: list[float] | None = None,
    borrower_default_penalties: list[float] | None = None,
    borrower_delay_penalty_weights: list[float] | None = None,
    borrower_premium_action_sets: list[tuple[float, ...]] | None = None,

    pure_rl_apr_action_sets: list[tuple[float, ...]] | None = None,
    q_table_path: Path | None = None,
    uncapped_apr: bool = False,
    initial_wallet: float = 10_000_000.0,
    initial_capital: float = 10_000_000.0,
    disable_defaults: bool = False,
    borrower_margin: float = cfg.BORROWER_MARGIN,
    shock_profile_counts: dict[str, int] | None = None,
    medium_shock_range: tuple[float, float] = (-0.02, -0.08),
    high_shock_range: tuple[float, float] = (-0.09, -0.20),
    medium_shock_probability: float = 1.0,
    high_shock_probability: float = 1.0,
    up_shock_probability: float = cfg.UP_SHOCK_PROBABILITY,
    up_shock_range: tuple[float, float] = cfg.UP_SHOCK_RANGE,
    borrower_egt_alpha: float = cfg.BORROWER_EGT_ALPHA,
    borrower_egt_eta: float = cfg.BORROWER_EGT_ETA,
    borrower_request_timeout_range: tuple[int, int] = cfg.BORROWER_REQUEST_TIMEOUT_RANGE,
    borrower_demand_schedule: list[tuple[int, float]] | None = None,
    borrower_lot_amount_range: tuple[float, float] = cfg.BORROWER_LOT_AMOUNT_RANGE,
    borrower_lot_amount_schedule: list[tuple[int, tuple[float, float]]] | None = None,
    borrower_tenor_range: tuple[int, int] = cfg.BORROWER_TENOR_RANGE,
    extra_borrower_process_interval: int | None = None,
    q_snapshot_interval_days: int | None = None,
) -> dict[str, pd.DataFrame]:
    random.seed(seed)
    env = simpy.Environment()
    # ADDED 2026-10-27: None falls back to design_config.py's own setting
    # (off by default), same pattern as pure_rl_apr_action_sets falling back
    # to cfg.APR_ACTIONS above -- a caller that wants snapshots on can either
    # pass this kwarg directly or set cfg.APR_Q_SNAPSHOT_INTERVAL_DAYS once.
    if q_snapshot_interval_days is None:
        q_snapshot_interval_days = cfg.APR_Q_SNAPSHOT_INTERVAL_DAYS

    financiers = build_financiers(
        apr_strategies=apr_strategies,
        wholesaler_policies=wholesaler_policies,
        financier_names=financier_names,
        base_aprs=base_aprs,
        apr_alphas=apr_alphas,
        apr_gammas=apr_gammas,
        apr_epsilons=apr_epsilons,
        apr_epsilon_decay_mode=apr_epsilon_decay_mode,
        apr_epsilon_target_updates=apr_epsilon_target_updates,
        apr_training_end_day=apr_training_end_day,
        apr_freeze_after_updates=apr_freeze_after_updates,
        financier_egt_alphas=financier_egt_alphas,
        financier_egt_etas=financier_egt_etas,
        borrower_alphas=borrower_alphas,
        borrower_gammas=borrower_gammas,
        borrower_epsilons=borrower_epsilons,
        borrower_premium_default_loss_weights=borrower_premium_default_loss_weights,
        borrower_accepted_loan_rewards=borrower_accepted_loan_rewards,
        borrower_utilization_reward_weights=borrower_utilization_reward_weights,
        borrower_overpricing_penalty_weights=borrower_overpricing_penalty_weights,
        borrower_default_penalties=borrower_default_penalties,
        borrower_delay_penalty_weights=borrower_delay_penalty_weights,
        borrower_premium_action_sets=borrower_premium_action_sets,

        pure_rl_apr_action_sets=pure_rl_apr_action_sets,
        q_table_path=q_table_path,
        uncapped_apr=uncapped_apr,
        initial_wallet=initial_wallet,
        initial_capital=initial_capital,
    )
    # Alternative policy samplers use a private seed and therefore do not
    # consume or perturb the shared market random stream.
    for financier in financiers:
        financier._simulation_seed = int(seed)
    # ADDED 2026-11-13 (user, rollrate_live_extras.py): give every financier a back-reference to the full
    # roster, so an extras module patching one financier's update_apr can see every OTHER lender's own
    # loans/history live, in the same running simulation -- needed for a strategy to compute "who actually won
    # the last N days" (the same best_lender/best_rate comparison build_rollrate_table.py does OFFLINE from the
    # saved loans CSV) WHILE the run is still going, instead of only after it finishes. Purely additive: no
    # existing strategy reads this attribute, so nothing else changes behaviour.
    for financier in financiers:
        financier._market_financiers = financiers
    load_q_tables(financiers, q_table_path)
    if disable_defaults:
        borrower_count = sum(shock_profile_counts.values()) if shock_profile_counts else cfg.WHOLESALER_COUNT
        shock_profiles = ["none"] * borrower_count
    else:
        shock_profiles = expand_shock_profiles(
            shock_profile_counts or {"none": 17, "medium": 17, "high": 16}
        )
    tracked_models = tuple(
        sorted({"egt"} | {score_model_key(f.wholesaler_policy) for f in financiers})
    )
    ratio_book: dict[str, float] = {}      # wholesaler name -> cumulative profit ratio, filled at every loan close
    borrowers = [
        Borrower(
            f"Wholesaler_{i}",
            wallet=50_000,
            margin=borrower_margin,
            shock_profile=shock_profile,
            medium_shock_range=medium_shock_range,
            high_shock_range=high_shock_range,
            medium_shock_probability=medium_shock_probability,
            high_shock_probability=high_shock_probability,
            # Upside branch only applies to "none"-profile borrowers; medium/high
            # keep the existing downside-only mechanism unchanged (see
            # design_config.py's "Upside margin branch" note).
            up_shock_probability=up_shock_probability if shock_profile == "none" else 0.0,
            up_shock_range=up_shock_range,
            tracked_models=tracked_models,
            score=float(PRETRAINED_PRIORS.get("ets", 0.5)),
        )
        for i, shock_profile in enumerate(shock_profiles, start=1)
    ]

    # running record of |rho| of every closed loan (all lenders); used by profit_scoring_extras for PAYOFF_WEIGHT_MODE = "running"
    rho_book: dict[str, Any] = {"vals": [], "median": None, "cap": None, "n_at": 0}
    run_store: dict[str, Any] = {}       # per-run scratch shared by all wholesalers (used by rl_rate_screen_extras for its pooled loan table)
    for _b in borrowers:
        _b.__dict__["_ratio_book"] = ratio_book
        _b.__dict__["_rho_book"] = rho_book
        _b.__dict__["_run_store"] = run_store

    results: list[dict[str, Any]] = []
    loans_log: list[dict[str, Any]] = []

    for borrower in borrowers:
        env.process(
            borrower_process(
                env,
                borrower,
                financiers,
                results,
                loans_log,
                days,
                borrower_egt_alpha=borrower_egt_alpha,
                borrower_egt_eta=borrower_egt_eta,
                borrower_request_timeout_range=borrower_request_timeout_range,
                borrower_demand_schedule=borrower_demand_schedule,
                borrower_lot_amount_range=borrower_lot_amount_range,
                borrower_lot_amount_schedule=borrower_lot_amount_schedule,
                borrower_tenor_range=borrower_tenor_range,
            )
        )
        if extra_borrower_process_interval is not None and extra_borrower_process_interval > 0:
            extra_start_day = extra_borrower_process_interval
            while extra_start_day < days:
                env.process(
                    delayed_borrower_process(
                        env,
                        extra_start_day,
                        borrower,
                        financiers,
                        results,
                        loans_log,
                        days,
                        borrower_egt_alpha=borrower_egt_alpha,
                        borrower_egt_eta=borrower_egt_eta,
                        borrower_request_timeout_range=borrower_request_timeout_range,
                        borrower_demand_schedule=borrower_demand_schedule,
                        borrower_lot_amount_range=borrower_lot_amount_range,
                        borrower_lot_amount_schedule=borrower_lot_amount_schedule,
                        borrower_tenor_range=borrower_tenor_range,
                    )
                )
                extra_start_day += extra_borrower_process_interval

    for financier in financiers:
        if financier.apr_strategy in ("rl_50day_capital", "rl_5day_capital"):
            env.process(rl5_capital_update_process(env, financier, days))
        elif financier.apr_strategy in COHORT_RATE_STRATEGIES:
            env.process(cohort10_update_process(env, financier, days))

    if REGIME_HOOK is not None:
        env.process(REGIME_HOOK(env, financiers, borrowers, days, seed))

    # Keep the legacy scheduled hook for compatibility. New shared-history
    # observations are updated immediately inside observe_shared_closed_loan.
    if any(f.wholesaler_policy in ("rl_wholesaler_2day", "rl_wholesaler_local") for f in financiers):
        interval = max(1, int(cfg.BORROWER_RL_WHOLESALER_UPDATE_DAYS))

        def borrower_wholesaler_update_process():
            while env.now + interval <= days:
                yield env.timeout(interval)
                for financier in financiers:
                    if financier.wholesaler_policy in ("rl_wholesaler_2day", "rl_wholesaler_local"):
                        financier.update_borrower_wholesaler_q(int(env.now))

        env.process(borrower_wholesaler_update_process())

    # ADDED 2026-10-27: Q-table learning-trajectory snapshots. Only active
    # when q_snapshot_interval_days is set (directly or via
    # cfg.APR_Q_SNAPSHOT_INTERVAL_DAYS) -- otherwise this is a no-op and the
    # single env.run(until=days) below behaves exactly as before.
    q_snapshot_rows: list[dict[str, Any]] = []

    def capture_q_snapshot(day: int) -> None:
        if not q_snapshot_interval_days:
            return
        for financier in financiers:
            tables = financier.export_q_tables()
            for table_name in (
                "pure_rl_q",
                "pure_rl_visit_counts",
                "pure_ucb1_q",
                "pure_ucb1_visit_counts",
                # Screening-side RL tables.  These are included in the same
                # time-indexed trace so the premium policy can be audited
                # alongside the APR learner.
                "borrower_premium_q",
                "borrower_smooth_q",
                "borrower_wholesaler_q",
            ):
                table = tables[table_name]
                for state, actions in table.items():
                    for action, value in actions.items():
                        q_snapshot_rows.append(
                            {
                                "day": day,
                                "financier": financier.name,
                                "apr_strategy": financier.apr_strategy,
                                "table": table_name,
                                "state": state,
                                "action": action,
                                "q_value": value,
                            }
                        )

    def run_until_with_snapshots(target_day: int) -> None:
        if q_snapshot_interval_days:
            next_checkpoint = q_snapshot_interval_days
            while next_checkpoint < target_day:
                env.run(until=next_checkpoint)
                capture_q_snapshot(next_checkpoint)
                next_checkpoint += q_snapshot_interval_days
        env.run(until=target_day)
        capture_q_snapshot(target_day)

    if drain_outstanding:
        run_until_with_snapshots(days)
        while True:
            outstanding_loans = [
                loan
                for financier in financiers
                for loan in financier.loans
                if not loan.closed
            ]
            if not outstanding_loans:
                break
            if env.now > days + 500:
                break
            env.run(until=env.now + 1)
    else:
        run_until_with_snapshots(days)

    # A simulation can end between decision boundaries or after draining
    # loans. Preserve all newly closed outcomes without making a fictitious
    # post-horizon APR decision.
    for financier in financiers:
        if financier.apr_strategy in COHORT_STRATEGIES:
            financier.apply_cohort10_pending_updates()

    df_results = pd.DataFrame(results)
    df_loans = pd.DataFrame(loans_log)
    df_financier_history = pd.DataFrame(
        row for financier in financiers for row in financier.history
    )
    df_borrower_history = pd.DataFrame(
        row for borrower in borrowers for row in borrower.history
    )
    def financier_summary_row(financier: Financier) -> dict[str, Any]:
        loans_issued = len(financier.loans)
        closed_loans = sum(loan.closed for loan in financier.loans)
        defaults = sum(loan.is_default for loan in financier.loans)
        total_issued_principal = sum(loan.principal for loan in financier.loans)
        default_amount = sum(
            max(0.0, loan.principal - loan.total_principal_paid)
            for loan in financier.loans
            if loan.closed and loan.is_default
        )
        capital_change = financier.capital - financier.initial_capital
        capital_loss = max(0.0, -capital_change)
        lender_results = df_results[df_results["financier"] == financier.name] if not df_results.empty else pd.DataFrame()
        screening_rejections = int((lender_results.get("decision", pd.Series(dtype=str)) == "FINANCIER_REJECTED").sum())
        lost_price_bids = int((lender_results.get("decision", pd.Series(dtype=str)) == "LOST_PRICE").sum())
        winning_bids = int((lender_results.get("decision", pd.Series(dtype=str)) == "WHOLESALER_ACCEPTED").sum())
        competitive_bids = winning_bids + lost_price_bids
        return {
            "financier": financier.name,
            "apr_strategy": financier.apr_strategy,
            "wholesaler_policy": financier.wholesaler_policy,
            "final_wallet": financier.wallet,
            "initial_capital": financier.initial_capital,
            "final_capital": financier.capital,
            "capital_change": capital_change,
            "capital_loss": capital_loss,
            "capital_loss_rate": capital_loss / financier.initial_capital if financier.initial_capital else 0.0,
            "final_apr": financier.base_apr,
            "final_utilization": financier.utilization,
            "loans_issued": loans_issued,
            "closed_loans": closed_loans,
            "defaults": defaults,
            "default_count_rate": defaults / loans_issued if loans_issued else 0.0,
            "total_issued_principal": total_issued_principal,
            "default_amount": default_amount,
            "default_amount_to_issued_rate": (
                default_amount / total_issued_principal if total_issued_principal else 0.0
            ),
            "default_amount_to_initial_capital_rate": (
                default_amount / financier.initial_capital if financier.initial_capital else 0.0
            ),
            "outstanding_loans": sum(not loan.closed for loan in financier.loans),
            "simulation_end_day": env.now,
            "apr_alpha": financier.apr_alpha,
            "projection_factor": cfg.PROJECTION_FACTOR,
            "apr_epsilon_decay_mode": financier.apr_epsilon_decay_mode,
            "apr_epsilon_target_updates": financier.apr_epsilon_target_updates,
            "apr_q_update_count": financier.apr_q_update_count,
            "apr_training_complete_day": financier.apr_training_complete_day,
            "final_apr_epsilon": financier.effective_apr_epsilon(int(env.now)),
            "cohort10_decision_count": financier.cohort10_decision_count,
            "cohort10_update_count": financier.cohort10_update_count,
            "cohort10_util3_states": (json.dumps(financier.u3_export()) if financier.apr_strategy == UTIL3_STRATEGY else ""),
            "final_cohort10_epsilon": financier.effective_cohort10_epsilon(),
            "borrower_epsilon_decay_mode": financier.borrower_epsilon_decay_mode,
            "borrower_epsilon_target_updates": financier.borrower_epsilon_target_updates,
            "borrower_q_update_count": financier.borrower_q_update_count,
            "final_borrower_epsilon": financier.effective_borrower_epsilon(
                next(iter(borrowers))
            ),
            # A screening rejection is different from losing an otherwise
            # eligible quote to another financier.
            "screening_rejections": screening_rejections,
            "lost_price_bids": lost_price_bids,
            "winning_bids": winning_bids,
            "competitive_bid_opportunities": competitive_bids,
            "bid_acceptance_rate": winning_bids / competitive_bids if competitive_bids else 0.0,
        }

    df_financier_summary = pd.DataFrame(
        financier_summary_row(financier)
        for financier in financiers
    )
    borrower_by_name = {borrower.name: borrower for borrower in borrowers}
    df_borrower_stats = pd.DataFrame(
        {
            "financier": financier.name,
            "wholesaler_policy": financier.wholesaler_policy,
            "borrower": borrower_name,
            "borrower_shock_profile": borrower_by_name[borrower_name].shock_profile,
            "requests": stats["requests"],
            "approved": stats["approved"],
            "closed": stats["closed"],
            "defaults": stats["defaults"],
            "default_rate": stats["defaults"] / max(1.0, stats["closed"]),
            "profit": stats["profit"],
            "principal": stats.get("principal", 0.0),
            "profit_rate": stats["profit"] / max(1.0, stats.get("principal", 0.0)),
            "avg_delay_ratio": stats["avg_delay_ratio"],
        }
        for financier in financiers
        for borrower_name, stats in financier.borrower_stats.items()
    )
    df_shock_summary = (
        df_loans.groupby(["financier", "wholesaler_policy", "borrower_shock_profile"], dropna=False)
        .agg(
            loans=("borrower", "count"),
            defaults=("is_default", "sum"),
            avg_apr=("apr", "mean"),
            avg_profit=("profit_financier", "mean"),
            shock_hits=("shock_hit", "sum"),
            up_shock_hits=("up_shock_hit", "sum"),
        )
        .reset_index()
        if not df_loans.empty
        else pd.DataFrame()
    )
    q_table_rows = [
        {
            "financier": financier.name,
            "apr_strategy": financier.apr_strategy,
            "table": table_name,
            "state": state,
            "action": action,
            "q_value": value,
        }
        for financier in financiers
        for table_name, table in [
            ("pure_rl_q", financier.export_q_tables()["pure_rl_q"]),
            ("pure_rl_visit_counts", financier.export_q_tables()["pure_rl_visit_counts"]),
            ("pure_ucb1_q", financier.export_q_tables()["pure_ucb1_q"]),
            ("pure_ucb1_visit_counts", financier.export_q_tables()["pure_ucb1_visit_counts"]),
            ("borrower_premium_q", financier.export_q_tables()["borrower_premium_q"]),
            ("borrower_wholesaler_q", financier.export_q_tables()["borrower_wholesaler_q"]),
            ("borrower_wholesaler_visit_counts", financier.export_q_tables()["borrower_wholesaler_visit_counts"]),
        ]
        if table
        for state, actions in table.items()
        for action, value in actions.items()
    ]
    # ADDED 2026-10-27: pure_rl_smooth_q/pure_rl_smooth_visit_counts are FLAT
    # dicts (curve index -> value), not nested by state like the tables
    # above, so they need their own loop rather than reusing the
    # state/action nested-dict shape. "state" is written as "-" (no
    # utilization-state concept for this strategy); "action" holds the
    # curve index.
    q_table_rows.extend(
        {
            "financier": financier.name,
            "apr_strategy": financier.apr_strategy,
            "table": table_name,
            "state": "-",
            "action": curve_idx,
            "q_value": value,
        }
        for financier in financiers
        for table_name, table in [
            ("pure_rl_smooth_q", financier.export_q_tables()["pure_rl_smooth_q"]),
            ("pure_rl_smooth_visit_counts", financier.export_q_tables()["pure_rl_smooth_visit_counts"]),
            ("rl5_q", financier.export_q_tables()["rl5_q"]),
            ("rl5_visit_counts", financier.export_q_tables()["rl5_visit_counts"]),
            ("cohort10_q", financier.export_q_tables()["cohort10_q"]),
            ("cohort10_visit_counts", financier.export_q_tables()["cohort10_visit_counts"]),
            ("cohort10_closed_loan_counts", financier.export_q_tables()["cohort10_closed_loan_counts"]),
            ("cohort10_open_loan_counts", financier.export_q_tables()["cohort10_open_loan_counts"]),
            # "rl_smooth" screening's flat tables -- same shape as the
            # pure_rl_smooth pair above, just on the screening side.
            ("borrower_smooth_q", financier.export_q_tables()["borrower_smooth_q"]),
            ("borrower_smooth_visit_counts", financier.export_q_tables()["borrower_smooth_visit_counts"]),
        ]
        if table
        for curve_idx, value in table.items()
    )
    df_q_tables = pd.DataFrame(q_table_rows)

    return {
        "Results": df_results,
        "Loans": df_loans,
        "Financier_History": df_financier_history,
        "Borrower_History": df_borrower_history,
        "Financier_Summary": df_financier_summary,
        "Borrower_Stats": df_borrower_stats,
        "Shock_Summary": df_shock_summary,
        "Q_Tables": df_q_tables,
        # ADDED 2026-10-27: empty unless q_snapshot_interval_days was set --
        # periodic Q-table snapshots (same shape as Q_Tables plus a "day"
        # column) so the learning trajectory over the run can be plotted,
        # not just the final state.
        "Q_Snapshots": pd.DataFrame(q_snapshot_rows),
    }


def save_q_tables(frames: dict[str, pd.DataFrame], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    q_table = frames.get("Q_Tables", pd.DataFrame())
    financier_summary = frames.get("Financier_Summary", pd.DataFrame())
    payload: dict[str, dict[str, Any]] = {}
    if q_table.empty:
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary_path.replace(output_path)
        return
    for _, row in q_table.iterrows():
        financier = row["financier"]
        table_name = row["table"]
        state = row["state"]
        action = row["action"]
        raw_q_value = row["q_value"]
        is_missing_q = raw_q_value is None or pd.isna(raw_q_value)
        q_value = None if is_missing_q else (
            int(raw_q_value)
            if table_name in (
                "pure_rl_visit_counts", "pure_ucb1_visit_counts",
                "pure_rl_smooth_visit_counts", "borrower_smooth_visit_counts",
                "borrower_wholesaler_visit_counts", "rl5_visit_counts", "cohort10_visit_counts",
                "cohort10_closed_loan_counts", "cohort10_open_loan_counts",
            )
            else float(raw_q_value)
        )
        financier_payload = payload.setdefault(
            financier,
            {
                "pure_rl_q": {},
                "pure_rl_visit_counts": {},
                "pure_ucb1_q": {},
                "pure_ucb1_visit_counts": {},
                "pure_rl_smooth_q": {},
                "pure_rl_smooth_visit_counts": {},
                "hybrid_rl_q": {},
            "borrower_premium_q": {},
            "borrower_wholesaler_q": {},
            "borrower_wholesaler_visit_counts": {},
                "borrower_wholesaler_q": {},
                "borrower_wholesaler_visit_counts": {},
                "borrower_smooth_q": {},
                "borrower_smooth_visit_counts": {},
                "rl5_q": {},
                "rl5_visit_counts": {},
                "cohort10_q": {},
                "cohort10_visit_counts": {},
                "cohort10_closed_loan_counts": {},
                "cohort10_open_loan_counts": {},
            },
        )
        table = financier_payload[table_name]
        if table_name in (
            "rl5_q", "rl5_visit_counts", "cohort10_q", "cohort10_visit_counts",
            "cohort10_closed_loan_counts", "cohort10_open_loan_counts",
        ):
            table[action] = q_value
            continue
        if table_name in ("borrower_wholesaler_q", "borrower_wholesaler_visit_counts"):
            table.setdefault(state, {})[action] = q_value
            continue
        table.setdefault(state, {})[action] = q_value
    if not financier_summary.empty:
        for _, row in financier_summary.iterrows():
            financier = row["financier"]
            if financier not in payload:
                continue
            payload[financier]["apr_epsilon_decay_mode"] = row["apr_epsilon_decay_mode"]
            payload[financier]["apr_alpha"] = float(row["apr_alpha"])
            payload[financier]["projection_factor"] = float(row["projection_factor"])
            payload[financier]["apr_epsilon_target_updates"] = int(
                row["apr_epsilon_target_updates"]
            )
            payload[financier]["apr_q_update_count"] = int(row["apr_q_update_count"])
            payload[financier]["cohort10_decision_count"] = int(
                row.get("cohort10_decision_count", 0)
            )
            payload[financier]["cohort10_update_count"] = int(
                row.get("cohort10_update_count", 0)
            )
            u3_text = row.get("cohort10_util3_states", "")
            if isinstance(u3_text, str) and u3_text:
                payload[financier]["cohort10_util3_states"] = json.loads(u3_text)
            payload[financier]["borrower_epsilon_decay_mode"] = row[
                "borrower_epsilon_decay_mode"
            ]
            payload[financier]["borrower_epsilon_target_updates"] = int(
                row["borrower_epsilon_target_updates"]
            )
            payload[financier]["borrower_q_update_count"] = int(
                row["borrower_q_update_count"]
            )
    # ADDED 2026-10-27: periodic learning-trajectory snapshots (empty/absent
    # unless q_snapshot_interval_days was set on the run) -- nested as
    # payload[financier]["q_snapshots"][day][table_name][state][action].
    q_snapshots = frames.get("Q_Snapshots", pd.DataFrame())
    if not q_snapshots.empty:
        for _, row in q_snapshots.iterrows():
            financier = row["financier"]
            if financier not in payload:
                continue
            table_name = row["table"]
            day = str(int(row["day"]))
            raw_value = row["q_value"]
            value = None if raw_value is None or pd.isna(raw_value) else (
                int(raw_value)
                if table_name in ("pure_rl_visit_counts", "pure_ucb1_visit_counts")
                else float(raw_value)
            )
            snapshots = payload[financier].setdefault("q_snapshots", {})
            day_payload = snapshots.setdefault(
                day,
                {
                    "pure_rl_q": {},
                    "pure_rl_visit_counts": {},
                    "pure_ucb1_q": {},
                    "pure_ucb1_visit_counts": {},
                    "borrower_premium_q": {},
                    "borrower_wholesaler_q": {},
                    "borrower_wholesaler_visit_counts": {},
                    "borrower_smooth_q": {},
                },
            )
            day_payload[table_name].setdefault(row["state"], {})[row["action"]] = value
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(output_path)


def write_excel(frames: dict[str, pd.DataFrame], output_path: Path) -> None:
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        for sheet_name, frame in frames.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EGT APR loan simulation.")
    parser.add_argument("--days", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("simulation_results.xlsx"))
    parser.add_argument(
        "--apr-strategies",
        default=",".join(DEFAULT_APR_STRATEGIES),
        help=(
            "Comma-separated base APR strategies per financier. "
            f"Valid: {', '.join(sorted(VALID_APR_STRATEGIES))}."
        ),
    )
    parser.add_argument(
        "--wholesaler-policies",
        default=",".join(DEFAULT_WHOLESALER_POLICIES),
        help=(
            "Comma-separated wholesaler-side adjustment/screening policies per financier. "
            f"Valid: {', '.join(sorted(VALID_WHOLESALER_POLICIES))}."
        ),
    )
    parser.add_argument(
        "--financier-names",
        default=None,
        help="Optional comma-separated financier names. Use one name or one per configured financier.",
    )
    parser.add_argument(
        "--base-aprs",
        default="24.0",
        help="Optional comma-separated starting base APRs. Use one APR for all financiers or one per financier.",
    )
    parser.add_argument(
        "--uncapped-apr",
        action="store_true",
        help="Remove normal APR floor/ceiling for experimental runs.",
    )
    parser.add_argument(
        "--initial-wallet",
        type=float,
        default=10_000_000.0,
        help="Starting wallet for each financier.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=10_000_000.0,
        help="Capital denominator used for each financier's utilization.",
    )
    parser.add_argument(
        "--disable-defaults",
        action="store_true",
        help="Assign all wholesalers the no-shock profile so repayment shocks cannot create defaults.",
    )
    parser.add_argument(
        "--borrower-margin",
        type=float,
        default=cfg.BORROWER_MARGIN,
        help="Base wholesaler margin used for borrower profitability decisions.",
    )
    parser.add_argument(
        "--shock-profile-counts",
        default="none:17,medium:17,high:16",
        help=(
            "Comma-separated borrower shock profile counts, e.g. "
            "'none:20,medium:10,high:9'. Ignored by --disable-defaults except for total count."
        ),
    )
    parser.add_argument(
        "--medium-shock-range",
        default="-0.02,-0.08",
        help="Comma-separated realized-margin shock range for medium borrowers.",
    )
    parser.add_argument(
        "--high-shock-range",
        default="-0.09,-0.20",
        help="Comma-separated realized-margin shock range for high-risk borrowers.",
    )
    parser.add_argument(
        "--medium-shock-probability",
        type=float,
        default=1.0,
        help="Chance that a medium-stress borrower is hit by a shock on a financed loan (1.0 = every loan, the original setting).",
    )
    parser.add_argument(
        "--high-shock-probability",
        type=float,
        default=1.0,
        help="Chance that a high-stress borrower is hit by a shock on a financed loan (1.0 = every loan, the original setting).",
    )
    parser.add_argument(
        "--save-q-tables",
        type=Path,
        default=None,
        help="Optional JSON path to save trained pure/hybrid RL Q-tables after the run.",
    )
    parser.add_argument(
        "--load-q-tables",
        type=Path,
        default=None,
        help="Optional JSON path to load trained pure/hybrid RL Q-tables before the run.",
    )
    args = parser.parse_args()

    apr_strategies = parse_csv(args.apr_strategies)
    wholesaler_policies = parse_csv(args.wholesaler_policies)
    financier_names = parse_csv(args.financier_names) if args.financier_names else None
    try:
        base_aprs = parse_float_csv(args.base_aprs)
        shock_profile_counts = parse_profile_counts(args.shock_profile_counts)
        medium_shock_range = parse_float_pair(args.medium_shock_range, "Medium shock range")
        high_shock_range = parse_float_pair(args.high_shock_range, "High shock range")
        frames = run_simulation(
            days=args.days,
            seed=args.seed,
            apr_strategies=apr_strategies,
            wholesaler_policies=wholesaler_policies,
            financier_names=financier_names,
            base_aprs=base_aprs,
            q_table_path=args.load_q_tables,
            uncapped_apr=args.uncapped_apr,
            initial_wallet=args.initial_wallet,
            initial_capital=args.initial_capital,
            disable_defaults=args.disable_defaults,
            borrower_margin=args.borrower_margin,
            shock_profile_counts=shock_profile_counts,
            medium_shock_range=medium_shock_range,
            high_shock_range=high_shock_range,
            medium_shock_probability=args.medium_shock_probability,
            high_shock_probability=args.high_shock_probability,
        )
    except ValueError as exc:
        parser.error(str(exc))

    write_excel(frames, args.output)
    if args.save_q_tables is not None:
        save_q_tables(frames, args.save_q_tables)

    summary = frames["Financier_Summary"]
    print(f"Simulation completed for {args.days} days.")
    print(f"Excel written to: {args.output.resolve()}")
    if args.save_q_tables is not None:
        print(f"Q-tables written to: {args.save_q_tables.resolve()}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

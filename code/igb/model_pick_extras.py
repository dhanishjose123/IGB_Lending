"""Model-pick lender: behaves like SimpleUtil for the first WARMUP days (default 50, matching the training data),
then every REFRESH days (default = WARMUP; can be shorter, e.g. 15, to re-decide more often) re-reads its own
trailing WINDOW days (default = WARMUP, so the features stay on the same scale the model was trained on) --
capital, utilisation, issued-loan rate/size, profit/default-loss amounts and ratios, open-exposure counts and
age -- asks the trained line model (stress_model.joblib, from train_stress_model.py) which utilisation line
(low, high) it predicts the highest gap for, and follows that line (rate = low + (high-low) x utilisation)
until the next refresh. The model is frozen (no retraining during the run).

Feature set and feature math match rf_rate_pick_extras.py and the current build_window_table.py /
train_stress_model.py exactly (capital_M, util_now, util_avg, avg_issued_rate, avg_profit_loans,
avg_default_loss, avg_profit_ratio, avg_default_loss_ratio, avg_issued_loan, n_closed, n_issued, n_open,
open_principal_share, avg_open_age). The feature NAMES and ORDER actually used at prediction time come from
the loaded model's own bundle["features"] list, not a hardcoded constant here, so a future retrain with a
different feature list still works without editing this file (as long as _features() below still computes
every name the bundle asks for).

Install with run_stage1_base_rate.py / run_stage1c_regime.py (env vars):
    MODEL_PICK_PATH=stress_model.joblib  MODEL_PICK_REFRESH=15  MODEL_PICK_WINDOW=50  MODEL_PICK_WARMUP=50
MODEL_PICK_REFRESH defaults to MODEL_PICK_WARMUP if not set (re-decide once, like before); set it shorter than
WINDOW/WARMUP to re-decide more often while each decision still looks back a full WINDOW days of its own data
(a too-short window, e.g. matching a 15-day refresh, gives noisy features the model never saw in training,
since most loans take 15-45 days to close -- at day 15 almost none of its own loans have matured yet).
Creates one lender, Fin_ModelPick, with apr_strategy "modelpick_<warmup>".

CAVEAT: the lender's own history row for the refresh day it just set may still show the fallback rate the
simulator's default branch set before this wrapper overrides self.base_apr -- the override happens correctly for
every lender decision (quoting, loan pricing) that reads self.base_apr afterward, only that one logged "new_apr"
value for the refresh day can lag by one day in the history table. Not a pricing bug, only a cosmetic log lag.
"""
from __future__ import annotations

# ADDED 2026-11-15 per chat ("can u build this rl variants also ... total 8"): the six extra
# contextual-bandit APR policies (lints, linucb_shared, gpucb, forest, knn, neural) live in their
# own module so this file keeps only the decision tick. Absent module = those policies are simply
# unavailable; every existing policy (cumq, linucb) is unaffected.
try:
    import bandit_extras as _bandits
    _BANDIT_POLICIES = tuple(_bandits.POLICIES)
except Exception:   # noqa: BLE001 - a missing/broken module must not stop the existing policies
    _bandits = None
    _BANDIT_POLICIES = ()

import math
import os
import random
import json
import csv
import atexit

import joblib
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

import egt_apr_simulation as sim
import adaptive_extras as ae

_S = {"installed": False}

# ADDED 2026-11-15 per chat ("this table should be able to continue in next sim"): LinUCB's
# per-(state,rate) ridge-regression evidence is kept here as SUFFICIENT STATISTICS for the
# regression (n, sum of x=[1,util], sum of outer(x,x)'s off-diagonal/diagonal terms, sum of
# profit*x) -- everything A and b need, with no raw Loan objects, so it can be written to a
# plain JSON file and read back by a LATER, separate process/run. "sessions" collects every
# financier state dict that uses the linucb policy this run, so the atexit save can merge
# each one's own online_q_loans into these same running sums before writing the file back out.
_LINUCB_SCHEMA = "linucb_profit_pct_v5_netprofit_step0p1_loss_and_tail_bins" + ("_netloss" if os.environ.get("NET_LOSS_STATE", "0").strip().lower() in ("1", "true", "yes") else "") + ("_tenor" if os.environ.get("TENOR_STATE", "0").strip().lower() in ("1", "true", "yes") else "")
_LINUCB = {"path": None, "prior": {}, "sessions": [], "atexit_registered": False}


def _load_linucb_state(path: str) -> dict[tuple[str, float], dict[str, float]]:
    """Load LinUCB sufficient statistics saved by a previous run. Missing/unreadable file ->
    empty prior (a fresh start), same tolerant pattern as _load_online_q_init() above."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("schema") != _LINUCB_SCHEMA:
            raise ValueError("incompatible LinUCB state: expected profit-percentage schema")
        out = {}
        for state, rates in payload["states"].items():
            for rate, item in rates.items():
                out[(state, float(rate))] = {
                    "n": float(item["n"]), "su": float(item["su"]), "suu": float(item["suu"]),
                    "sp": float(item["sp"]), "spu": float(item["spu"]),
                }
        return out
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"LinUCB state warm-start ignored ({path}): {exc}", flush=True)
        return {}


def _save_linucb_state() -> None:
    """atexit hook: merge every live session's online_q_loans (this run's own evidence) into
    the sums already loaded as _LINUCB['prior'], then overwrite _LINUCB['path'] with the
    combined totals -- so a second run pointed at the same path continues from here, a third
    keeps compounding, etc. Runs however the process ends (normal exit or an uncaught
    exception still reaching atexit); best-effort, never raises."""
    path = _LINUCB["path"]
    if not path:
        return
    try:
        merged: dict[tuple[str, float], dict[str, float]] = {
            k: dict(v) for k, v in _LINUCB["prior"].items()
        }
        for st in _LINUCB["sessions"]:
            for (state, rate), loans in st.get("online_q_loans", {}).items():
                closed = [(float(_profit_pct(loan)), float(util)) for loan, util in loans
                          if getattr(loan, "closed", False)]
                if not closed:
                    continue
                key = (state, round(float(rate), 6))
                acc = merged.setdefault(key, {"n": 0.0, "su": 0.0, "suu": 0.0, "sp": 0.0, "spu": 0.0})
                for profit, util in closed:
                    acc["n"] += 1.0
                    acc["su"] += util
                    acc["suu"] += util * util
                    acc["sp"] += profit
                    acc["spu"] += profit * util
        states: dict[str, dict[str, dict[str, float]]] = {}
        for (state, rate), acc in merged.items():
            states.setdefault(state, {})[f"{rate:g}"] = acc
        payload = {
            "schema": _LINUCB_SCHEMA,
            "reward": "mean_realized_profit_percentage_per_closed_loan",
            "states": states,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        n_pairs = sum(len(v) for v in states.values())
        print(f"LinUCB state saved: {len(states)} states, {n_pairs} (state,rate) pairs -> {path}", flush=True)
    except Exception as exc:  # best-effort persistence -- never let this crash the run's exit
        print(f"LinUCB state save failed ({path}): {exc}", flush=True)


def _profit(loan) -> float:
    loss = max(0.0, loan.principal - loan.total_principal_paid)
    return float(loan.total_interest_paid + loan.total_penalty_paid - loss)


def _profit_pct(loan) -> float:
    """Realised lender profit as percentage points of the issued principal."""
    principal = float(getattr(loan, "principal", 0.0) or 0.0)
    return 0.0 if principal <= 0.0 else 100.0 * _profit(loan) / principal


def _running_profit(loan) -> float:
    """Like _profit(), but safe to call on a loan that is still OPEN (not yet closed/matured): for a closed
    loan it's identical to _profit() (outstanding principal counted as realised loss). For an open loan it does
    NOT subtract outstanding principal as a loss -- that's unpaid because the loan isn't due yet, not because
    anything has gone wrong -- so it's just interest+penalties collected SO FAR. Without this, a loan that was
    won moments ago looks like it lost ~its entire principal (nothing repaid yet), which swamps any real signal
    for a rule checking performance over a short (e.g. 5-bid) window."""
    if getattr(loan, "closed", False):
        return _profit(loan)
    return float(loan.total_interest_paid + loan.total_penalty_paid)


# -- live state bucketing for the online rule's STATE-based Q(state, rate) table (mirrors analyze_randrate.py's
# offline binning exactly, so the live table and the after-the-run report use the same state definitions) --
_ONLINE_STATE_LOOK = 50.0   # trailing days of closed-loan history used for the 3 history-based features below
# CHANGED 2026-11-15 per chat: widened from 0-2%/2-4%/>4% to 0-1%/1-6%/>6% per explicit chat
# instruction. NOTE flagged to user: checked against rollrate_grid_table_v2feat_600d.csv (1044
# rows) -- avg_profit_ratio in that table never exceeds 0.50% (median 0.32%), so with these
# cuts ALL 1044 rows still land in "0-1%"; "1-6%"/">6%" are empty on that data too, same
# problem as the original 0-2%/2-4%/>4% scheme. Kept as given in case other cells/designs see
# higher margins than this one table did.
_PROFIT_EDGES = [0.0, 0.01, 0.06, 1e9]
_PROFIT_LABELS = ["0-1%", "1-6%", ">6%"]
# CHANGED 2026-11-15 per chat: superseded the earlier same-day "collapse to 3 bins" change
# (which merged the exact-zero case into "0-3%" to shrink the state space 108->81). Per chat,
# loss ratio is now explicit 6 bins: an exact-zero bucket, then 1-3% / 3-5% / 5-7% / 7-9% / >9%
# (finer, not coarser, than the original 4-bin scheme -- this INCREASES the state count).
# Exact zero is special-cased below (as it was before the same-day collapse); _LOSS_EDGES/
# _LOSS_LABELS below cover only the 5 non-zero sub-bins via _bucket().
_LOSS_EDGES = [0.0, 0.03, 0.05, 0.07, 0.09, 1e9]
_LOSS_LABELS = ["1-3%", "3-5%", "5-7%", "7-9%", ">9%"]
# CHANGED 2026-11-15 per chat: default rate widened from 3 bins (0-3%, 3-6%, 6%+) to 4
# (0-3%, 3-6%, 6-9%, >9%) -- also finer, not coarser.
_DEF_EDGES = [0.0, 0.03, 0.06, 0.09, 1e9]
_DEF_LABELS = ["0-3%", "3-6%", "6-9%", ">9%"]

def _bucket(value: float, edges: list[float], labels: list[str]) -> str:
    for i, lab in enumerate(labels):
        if value <= edges[i + 1]:
            return lab
    return labels[-1]


# CHANGED 2026-11-15 per chat ("include only util avg and profitability as features last 50
# days"): for the LinUCB policy ONLY (MODEL_PICK_ONLINE_POLICY=linucb) the discrete state is just
# the net-profit bin over the trailing 30 days -- 29 states on a 0.1-point grid (below -0.2%, then
# -0.2..-0.1%, -0.1..0.00%, 0.00..0.10% ... 2.40..2.50%, then 2.50%+). Utilisation is NOT in the state; it is
# the continuous context x=[1, utilisation] of each (state, APR) ridge arm. Net profit ratio =
# total profit / total principal of loans CLOSED in the window, defaults included. Bin width
# is NET_PROFIT_STEP_PCT (default 0.1) up to NET_PROFIT_MAX_PCT (default 2.5). Other policies (cumq) keep
# the older util x profit x loss x default state below unchanged.
# CHANGED 2026-11-15 per chat ("make it in interval of 0.1" and "also add below -0.1 to 0 and below
# -0.2 to -0.1 and below -0.2"): 0.1-point bins, and the loss side is binned as well.
# ADDED 2026-11-16: NET_LOSS_STATE=1 -> the state is the NET LOSS MARGIN (losses only / principal of all closed loans, <= 0);
# defaults step 0.05, min -2, max 0, no upper tail (42 bins). See egt_apr_simulation._NET_LOSS_STATE. Off by default.
_NET_LOSS_STATE = os.environ.get("NET_LOSS_STATE", "0").strip().lower() in ("1", "true", "yes")
_NETPROFIT_STEP_PCT = float(os.environ.get("NET_PROFIT_STEP_PCT", os.environ.get("NET_LOSS_STEP_PCT", "0.1") if _NET_LOSS_STATE else "0.1"))
_NETPROFIT_MIN_PCT = float(os.environ.get("NET_PROFIT_MIN_PCT", "-2" if _NET_LOSS_STATE else "-0.2"))
# ADDED 2026-11-15 per chat ("add 2.5-5, 5-10 and 10 above"): coarse bins above the fine grid.
_NETPROFIT_UPPER_EDGES = tuple(
    float(x) for x in os.environ.get("NET_PROFIT_UPPER_EDGES", "" if _NET_LOSS_STATE else "5,10").split(",") if x.strip()
)
# CHANGED 2026-11-15 per chat ("net profit average over 30"): net profit window is 30 days (was 50).
_NETPROFIT_DAYS = float(os.environ.get("NET_PROFIT_DAYS", "30"))
_NETPROFIT_MAX_PCT = float(os.environ.get("NET_PROFIT_MAX_PCT", "0" if _NET_LOSS_STATE else "2.5"))
_NETPROFIT_BINS = int(round((_NETPROFIT_MAX_PCT - _NETPROFIT_MIN_PCT) / _NETPROFIT_STEP_PCT))
# 27 uniform bins + "<-0.20%" + the coarse tail ([2.5,5%), [5,10%), >=10%) = 31 states


# ADDED 2026-11-16 per chat ("include only tenor and loss bins"): with TENOR_STATE=1 the LinUCB / bandit state key gets
# a second part, the AVERAGE TENOR of the lender's own recent loans (loans it issued in the last NET_PROFIT_DAYS days;
# all its loans if none yet): "tenor 0-50", "50-200", "200-300", "300+" days (TENOR_STATE_EDGES="50,200,300").
# The lender cannot see the margin; tenor is set by the borrowers, not by the lender's rate.
_TENOR_STATE = os.environ.get("TENOR_STATE", "0").strip().lower() in ("1", "true", "yes")
_TENOR_EDGES = tuple(float(x) for x in os.environ.get("TENOR_STATE_EDGES", "50,200,300").split(",") if x.strip())


def _tenor_context(fin, current_day: float) -> float:
    """Exact average recent tenor in days for continuous-context learners."""
    own = [ln for ln in fin.loans if getattr(ln, "tenor_days", None)]
    recent = [ln for ln in own if current_day - _NETPROFIT_DAYS <= ln.start_day < current_day]
    pool = recent or own
    return (sum(float(ln.tenor_days) for ln in pool) / len(pool)) if pool else 0.0


def _tenor_label(fin, current_day: float) -> str:
    avg = _tenor_context(fin, current_day)
    lo = 0.0
    for edge in _TENOR_EDGES:
        if avg < edge:
            return f"{lo:g}-{edge:g}"
        lo = edge
    return f"{lo:g}+"


def _linucb_state(fin, current_day: float) -> str:
    _s = _linucb_state_profit(fin, current_day)
    return f"{_s} | tenor {_tenor_label(fin, current_day)}" if _TENOR_STATE else _s


def _linucb_state_profit(fin, current_day: float) -> str:
    net_pct = _continuous_performance_pct(fin, current_day)
    if net_pct < _NETPROFIT_MIN_PCT:
        return f"netprofit <{_NETPROFIT_MIN_PCT:.2f}%"
    if net_pct >= _NETPROFIT_MAX_PCT:
        # the coarse tail: [2.5,5%), [5,10%), then 10% and above
        lo_tail = _NETPROFIT_MAX_PCT
        for edge in _NETPROFIT_UPPER_EDGES:
            if net_pct < edge:
                return f"netprofit {lo_tail:.2f}..{edge:.2f}%"
            lo_tail = edge
        return f"netprofit >={lo_tail:.2f}%"
    k = int(math.floor(round((net_pct - _NETPROFIT_MIN_PCT) / _NETPROFIT_STEP_PCT, 9)))
    lo = _NETPROFIT_MIN_PCT + _NETPROFIT_STEP_PCT * k
    # ".." separates the ends, so a negative bin reads as "-0.20..-0.10%" and not "-0.20--0.10%".
    return f"netprofit {lo:.2f}..{lo + _NETPROFIT_STEP_PCT:.2f}%"


def _continuous_performance_pct(fin, current_day: float) -> float:
    """Exact trailing net-profit or net-loss percentage before state binning."""
    total_principal = 0.0
    total_profit = 0.0
    for ln in fin.loans:
        if (getattr(ln, "closed", False) and ln.closed_day is not None
                and current_day - _NETPROFIT_DAYS <= ln.closed_day < current_day and ln.principal):
            _p = float(_profit(ln))
            total_profit += min(_p, 0.0) if _NET_LOSS_STATE else _p     # net loss state: losses only, profits left out
            total_principal += float(ln.principal)
    return 100.0 * (total_profit / total_principal) if total_principal > 0 else 0.0


def _util_ctx(fin, current_day: float) -> float:
    """Utilisation used as LinUCB's continuous context. CHANGED 2026-11-15 per chat ("make it 30 day
    average"): the 30-day average daily utilisation (Financier.util_avg_window); UTIL_AVG_DAYS=0
    restores the current utilisation."""
    fn = getattr(fin, "util_avg_window", None)
    return float(fn(current_day)) if fn is not None else float(fin.utilization)


def _online_state(fin, current_day: float) -> str:
    """Return the state key. LinUCB: the 52-bin net-profit key (_linucb_state), with utilisation
    supplied separately as the context x=[1, 30-day average utilisation]. Every other policy
    (the ModelPick cumulative-Q rule, which is not LinUCB) keeps its own 72-state history key
    below: 3 profit x 6 loss x 4 default bins."""
    _policy = os.environ.get("MODEL_PICK_ONLINE_POLICY", "cumq")
    # CHANGED 2026-11-15: the six bandit_extras policies share LinUCB's net-profit state key (their
    # own context adds utilisation, and for the shared-model ones the bin's numeric midpoint).
    if _policy == "linucb" or _policy in _BANDIT_POLICIES:
        return _linucb_state(fin, current_day)   # LinUCB uses the net-profit key only
    closed_recent = [ln for ln in fin.loans
                     if getattr(ln, "closed", False) and ln.closed_day is not None
                     and current_day - _ONLINE_STATE_LOOK <= ln.closed_day < current_day]
    n_closed = len(closed_recent)
    n_def = 0
    profit_ratios: list[float] = []
    loss_ratios: list[float] = []
    for ln in closed_recent:
        p = _profit(ln)
        if ln.is_default:
            n_def += 1
            if ln.principal:
                loss_ratios.append(max(0.0, -p) / ln.principal)
        if p > 0 and ln.principal:
            profit_ratios.append(p / ln.principal)
    def_rate = (n_def / n_closed) if n_closed else 0.0
    avg_profit_ratio = (sum(profit_ratios) / len(profit_ratios)) if profit_ratios else 0.0
    avg_default_loss_ratio = (sum(loss_ratios) / len(loss_ratios)) if loss_ratios else 0.0
    profit_bin = _bucket(min(0.2499, max(0.0, avg_profit_ratio)), _PROFIT_EDGES, _PROFIT_LABELS)
    # CHANGED 2026-11-15 per chat: exact-zero loss is its own bin again ("0"); any positive
    # value goes through _bucket over the 5 non-zero sub-bins in _LOSS_LABELS.
    loss_bin = "0" if avg_default_loss_ratio == 0.0 else _bucket(
        max(0.0, avg_default_loss_ratio), _LOSS_EDGES, _LOSS_LABELS
    )
    def_bin = _bucket(min(1.0, max(0.0, def_rate)), _DEF_EDGES, _DEF_LABELS)
    return f"profit {profit_bin} | loss {loss_bin} | def {def_bin}"


def _net_profit_state_bin(state: str) -> int | None:
    """Net-profit BIN INDEX of a 29-bin state label, or None if the label is not one.

    The labels are written by _linucb_state: "netprofit <-0.20%", "netprofit -0.20..-0.10%",
    "netprofit 0.00..0.10%", "netprofit >=2.50%". The index matches
    egt_apr_simulation.net_profit_bin, so one config can drive both the UCB1 state machine and this
    menu. Any other label (the 72-state cumulative-Q key, say) returns None and is left alone.
    """
    if not isinstance(state, str) or "netprofit" not in state:
        return None
    body = state.split("netprofit", 1)[1].split("|")[0].strip().rstrip("%")
    if body.startswith("<"):
        return 0
    if body.startswith(">="):
        return _NETPROFIT_BINS + 1 + len(_NETPROFIT_UPPER_EDGES)
    try:
        lo = float(body.split("..")[0])
    except (IndexError, ValueError):
        return None
    if lo >= _NETPROFIT_MAX_PCT:                     # a coarse tail bin
        idx = _NETPROFIT_BINS + 1
        for edge in _NETPROFIT_UPPER_EDGES:
            if lo < edge:
                return idx
            idx += 1
        return idx
    return int(math.floor(round((lo - _NETPROFIT_MIN_PCT) / _NETPROFIT_STEP_PCT, 9))) + 1


def _tick_logs_enabled() -> bool:
    """Whether the verbose per-decision, per-ARM CSVs are written.

    ADDED 2026-11-15 per chat ("should not save any intermediary tables, only the results of winners
    and necessary feature q table only"): OFF by default. With the logs off, the per-tick CSVs keep
    only the CHOSEN arm of each decision -- the winner trace -- instead of every arm of every tick.
    The learned table itself is unaffected: UCB1 and LinUCB still save their carried Q/state JSON,
    and the six bandit policies refit from the lender's own loan book, so they have no table to
    lose. Set ONLINE_TICK_LOGS=1 to get the full per-arm trace back for debugging.
    """
    return os.environ.get("ONLINE_TICK_LOGS", "0") == "1"


def _util_bin(util: float) -> int:
    """The 3 utilisation bins UCB1 uses: 0 = 0-33.3%, 1 = 33.3-66.7%, 2 = 66.7-100%."""
    u = min(1.0, max(0.0, float(util)))
    return 0 if u <= 1.0 / 3.0 else (1 if u <= 2.0 / 3.0 else 2)


def _online_rate_menu(state: str, util: float | None = None) -> tuple[float, ...]:
    """The APR grid for a state: 3, 4, ..., 30 by default, cut down by two rules.

    CHANGED 2026-11-15 per chat. In a LOSS state the menu is the high end of the ladder
    (design_config.NET_PROFIT_LOSS_APR_RANGES, keyed by net-profit bin: below -0.2% -> 25-30,
    -0.2..-0.1% -> 20-30, -0.1..0% -> 18-30). Otherwise, when the caller supplies the current
    utilisation, design_config.POSITIVE_UTIL_APR_RANGES applies instead ("in 0-0.33 limit apr for
    positive profit make it 3-15 then 6-24 and 9-30"): util bin 0 -> 3-15, 1 -> 6-24, 2 -> 9-30.
    Either config can be emptied (env NET_PROFIT_LOSS_APR_RANGES / POSITIVE_UTIL_APR_RANGES = "")
    to restore the full menu. The same two configs restrict UCB1 in Financier.actions_for_state, so
    every online learner -- UCB1, LinUCB and the six bandit policies, which are handed this menu as
    their arms -- is restricted identically.
    """
    step = int(float(os.environ.get("MODEL_PICK_ONLINE_RATE_STEP", "1")))
    lo = int(float(os.environ.get("MODEL_PICK_ONLINE_RATE_LO", "3")))
    hi = int(float(os.environ.get("MODEL_PICK_ONLINE_RATE_HI", "30")))
    menu = tuple(float(rate) for rate in range(lo, hi + 1, step))
    try:
        import design_config as _cfg
        loss_spans = None if _NET_LOSS_STATE else getattr(_cfg, "NET_PROFIT_LOSS_APR_RANGES", None)   # keyed by net-profit bins: off in the net loss state
        util_spans = None if _TENOR_STATE else getattr(_cfg, "POSITIVE_UTIL_APR_RANGES", None)   # util menus off in the tenor state
    except Exception:   # noqa: BLE001 - never let a config import break a decision tick
        loss_spans = util_spans = None
    span = None
    if loss_spans:
        idx = _net_profit_state_bin(state)
        if idx is not None:
            span = loss_spans.get(idx)
    if span is None and util_spans and util is not None and _net_profit_state_bin(state) is not None:
        span = util_spans.get(_util_bin(util))
    if span:
        allowed = tuple(r for r in menu if span[0] <= r <= span[1])
        if allowed:
            return allowed
    return menu


def _load_online_q_init() -> dict[tuple[str, float], tuple[float, int]]:
    """Load optional raw-profit Q(state, APR) means and observation counts."""
    path = os.environ.get("MODEL_PICK_ONLINE_Q_INIT")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        out = {}
        for state, rates in payload.items():
            for rate, item in rates.items():
                q = float(item["q"])
                n = int(item["n"])
                if n > 0:
                    out[(state, float(rate))] = (q, n)
        return out
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ModelPick Q warm-start ignored: {exc}", flush=True)
        return {}


def _features(fin, day: int, window: int) -> dict[str, float]:
    """Computes BOTH the old 8-feature schema (util_now, util_avg, avg_rate, def_rate, avg_loss, avg_profit,
    avg_tenor, avg_loan -- the original stress_model.joblib) and the newer schema matching
    rf_rate_pick_extras.py / the current build_window_table.py / train_stress_model.py (capital_M,
    avg_issued_rate, avg_profit_loans, avg_default_loss, avg_profit_ratio, avg_default_loss_ratio,
    avg_issued_loan, n_closed, n_issued, n_open, open_principal_share, avg_open_age), in one dict.
    _choose_line() only ever looks up the names the loaded model's own bundle["features"] actually asks for,
    so this works unchanged whichever schema stress_model.joblib currently has -- no edits needed here when
    it gets retrained with either feature set again."""
    start = day - window
    closed = [loan for loan in fin.loans if loan.closed_day is not None and start <= loan.closed_day < day]
    issued = [loan for loan in fin.loans if start <= loan.start_day < day]
    open_loans = [loan for loan in fin.loans if loan.start_day < day and not loan.closed]
    history = [row for row in fin.history if start <= row["day"] < day]
    profits = [_profit(loan) for loan in closed]               # signed profit per closed loan
    profitable = [p for p in profits if p > 0]
    losses_signed = [p for loan, p in zip(closed, profits) if loan.is_default]   # old-style: signed (negative)
    defaulted = [loan for loan in closed if loan.is_default]
    default_losses = [max(0.0, loan.principal - loan.total_principal_paid) for loan in defaulted]   # positive magnitude
    issued_rate = float(np.mean([loan.apr for loan in issued])) if issued else float(fin.base_apr)
    util_window = [float(row["utilization"]) for row in history]
    util_10d_avg = float(np.mean(util_window)) if util_window else float(fin.utilization)
    return {
        # shared
        "util_now": float(fin.utilization),
        "util_10d_avg": util_10d_avg,
        "util_avg": util_10d_avg,
        "n_closed": float(len(closed)),
        "n_issued": float(len(issued)),
        "n_open": float(len(open_loans)),
        "open_principal_share": float(sum(loan.outstanding_principal for loan in open_loans)) / max(1.0, float(fin.initial_capital)),
        "avg_open_age": float(np.mean([day - loan.start_day for loan in open_loans])) if open_loans else 0.0,
        "capital_M": float(fin.initial_capital) / 1e6,
        # old schema
        "avg_rate": issued_rate,
        "def_rate": (len(defaulted) / len(closed)) if closed else 0.0,
        "avg_loss": float(np.mean(losses_signed)) if losses_signed else 0.0,
        "avg_profit": float(np.mean(profits)) if profits else 0.0,
        "avg_tenor": float(np.mean([loan.tenor_days for loan in closed])) if closed else 30.0,
        "avg_loan": float(np.mean([loan.principal for loan in closed])) if closed else 500_000.0,
        # new schema
        "avg_issued_rate": issued_rate,
        "avg_profit_loans": float(np.mean(profitable)) if profitable else 0.0,
        "avg_default_loss": float(np.mean(default_losses)) if default_losses else 0.0,
        "avg_profit_ratio": float(np.mean([p / loan.principal for loan, p in zip(closed, profits) if p > 0])) if any(p > 0 for p in profits) else 0.0,
        "avg_default_loss_ratio": float(np.mean([loss / loan.principal for loan, loss in zip(defaulted, default_losses) if loss > 0])) if any(loss > 0 for loss in default_losses) else 0.0,
        "avg_issued_loan": float(np.mean([loan.principal for loan in issued])) if issued else 0.0,
    }


def _choose_line(model, feat: dict, lines, feats: list[str]) -> tuple[float, float]:
    base = [feat[f] for f in feats]
    best, best_p = lines[0], -1e18
    for lo, hi in lines:
        p = model.predict([base + [lo, hi]])[0]
        if p > best_p:
            best_p, best = p, (lo, hi)
    return best


def install(model_path: str | None = None, warmup: int = 50, refresh: int | None = None, window: int | None = None) -> None:
    if _S["installed"]:
        return
    _S["installed"] = True
    model_path = model_path or os.environ.get("MODEL_PICK_PATH", "stress_model.joblib")
    warmup = int(os.environ.get("MODEL_PICK_WARMUP", warmup))
    refresh = int(os.environ.get("MODEL_PICK_REFRESH", refresh or warmup))
    window = int(os.environ.get("MODEL_PICK_WINDOW", window or warmup))
    sim.VALID_APR_STRATEGIES.add(f"modelpick_{warmup}")   # run_stage1_base_rate.py names Fin_ModelPick's strategy
    # this way; nothing else registers it, so without this line validate_strategy_list() rejects it as invalid.
    # Warm-up mode: "flat" (default, unchanged) behaves like SimpleUtil (ae.RULE_LINEAR_TUNED) for the whole
    # warm-up. "ladder" (MODEL_PICK_WARMUP_MODE=ladder) instead starts at a single flat rate
    # (MODEL_PICK_LADDER_START, default 15%) and steps it DOWN by MODEL_PICK_LADDER_STEP (default 1 point) every
    # time MODEL_PICK_LADDER_MIN_BIDS (default 5) consecutive bid opportunities pass with no new loan won at the
    # current rate (floor MODEL_PICK_LADDER_FLOOR, default 3%). Winning a loan resets the bid counter and holds
    # the current rate. Self-contained: counts this lender's own update_apr calls -- which fire on every bid
    # opportunity for every financier, win or lose, before the quote is even made (see the borrower-request loop
    # in egt_apr_simulation.py) -- and watches its own len(self.loans) to detect a new win. No change to the
    # simulator itself is needed.
    ladder = os.environ.get("MODEL_PICK_WARMUP_MODE", "flat") == "ladder"
    ladder_start = float(os.environ.get("MODEL_PICK_LADDER_START", 15.0))
    ladder_step = float(os.environ.get("MODEL_PICK_LADDER_STEP", 1.0))
    ladder_min_bids = int(os.environ.get("MODEL_PICK_LADDER_MIN_BIDS", 5))
    ladder_floor = float(os.environ.get("MODEL_PICK_LADDER_FLOOR", 3.0))
    # MODEL_PICK_FORCE_LINE="LOW,HIGH" bypasses the trained model entirely after warm-up and just follows that one
    # fixed utilisation line for the rest of the run (no re-deciding, no stress_model.joblib needed) -- for
    # comparing a specific candidate line against whatever the model would have picked, without retraining anything.
    force_line_env = os.environ.get("MODEL_PICK_FORCE_LINE")
    force_line = tuple(float(x) for x in force_line_env.split(",")) if force_line_env else None
    # MODEL_PICK_RANDRATE_RATES="3,5,7,9,12,14,16" switches the lender into a completely separate exploration
    # mode, used ONLY to collect (features, rate, return) data for later analysis -- NOT for picking a good rate
    # live. From day 0 (no warm-up, no ladder, no model/line logic at all) it holds ONE flat rate -- not a
    # utilisation line, the same number regardless of utilization -- for MODEL_PICK_RANDRATE_WINDOW days (default
    # 10), then redraws a new rate uniformly at random from the candidate list for the next window, and so on for
    # the whole run. Every redraw is appended to WINDOW_LOG_DIR/rand_rate_log_seed<RANDWIN_SEED>.csv as
    # (window_start_day, rate), so a later script can line that up against build_window_table's per-window
    # features/returns to see how return varies with rate (and with the features active in that window).
    # Draws are made with a random.Random seeded from RANDWIN_SEED, so the same seed always gets the same rate
    # sequence (reproducible, and distinct seeds explore different sequences).
    randrate_env = os.environ.get("MODEL_PICK_RANDRATE_RATES")
    randrate_rates = [float(x) for x in randrate_env.split(",")] if randrate_env else None
    randrate_window = int(os.environ.get("MODEL_PICK_RANDRATE_WINDOW", 10))
    # MODEL_PICK_ONLINE_RULE=1 switches the lender into a live, REACTIVE online rule.
    #   COLD START: begins at MODEL_PICK_ONLINE_START (15% in the experiment
    #     launcher). Before the first loan matures, it evaluates five bid
    #     opportunities at a time: any win moves one menu step up, while a
    #     block with no win moves one menu step down. This prevents immature
    #     loans from being treated as Q evidence.
    #   MAIN POLICY: once a mature loan supplies Q evidence, the state-based
    #     Q policy below takes over.
    #   MAIN POLICY (after the first decision): CONTINUOUS -- no fixed bid window, every
    #     single bid is checked. PRIMARILY driven by a live, STATE-based Q(state, rate) table (mean
    #     _running_profit() over every loan ever won at each (state, rate) pair in THIS financier's own history,
    #     recomputed fresh each check since loan objects are live and keep earning interest). "state" uses the
    #     SAME (util_now, avg_profit_ratio, avg_default_loss_ratio, def_rate) bucketing analyze_randrate.py uses
    #     offline (see _online_state()). Acceptance is a rolling bid-win rate over
    #     MODEL_PICK_ONLINE_ACCEPT_WINDOW_BIDS recent bids and is recorded alongside Q in the log.
    #       no mature Q for the current state -> HOLD the current APR;
    #       positive Q exists -> select argmax_rate Q(this state, rate);
    #       all observed Q values are non-positive -> use the same bid-block
    #         up/down fallback ladder rather than selecting a negative Q.
    # The cold-start and main policy write to the same ground-truth log.
    online_rule = os.environ.get("MODEL_PICK_ONLINE_RULE", "0") == "1"
    online_start = float(os.environ.get("MODEL_PICK_ONLINE_START", 15.0))
    online_step = float(os.environ.get("MODEL_PICK_ONLINE_STEP", 1.0))
    online_floor = float(os.environ.get("MODEL_PICK_ONLINE_FLOOR", 3.0))
    online_ceil = float(os.environ.get("MODEL_PICK_ONLINE_CEIL", 30.0))
    online_accept_thresh = float(os.environ.get("MODEL_PICK_ONLINE_ACCEPT_THRESH", 0.5))
    online_accept_window_bids = max(1, int(os.environ.get("MODEL_PICK_ONLINE_ACCEPT_WINDOW_BIDS", "50")))
    online_accept_min_bids = max(1, int(os.environ.get("MODEL_PICK_ONLINE_ACCEPT_MIN_BIDS", "20")))
    online_decision_days = max(1, int(os.environ.get("MODEL_PICK_ONLINE_DECISION_DAYS", "1")))
    online_q_window = int(os.environ.get("MODEL_PICK_ONLINE_Q_WINDOW", "50"))
    online_cold_block_bids = max(1, int(os.environ.get("MODEL_PICK_ONLINE_COLD_BLOCK_BIDS", "1")))
    # ADDED 2026-11-15 per chat ("during 20 days can it be random"): during the cold-start
    # phase (before this lender's first loan matures -- typically ~15-45 days, loan tenor
    # dependent), the default is a deterministic win/loss ladder (see below). Setting this
    # draws a UNIFORM RANDOM rate from the current state's menu every online_cold_block_bids
    # bids instead -- pure exploration while there's no Q/LinUCB evidence to act on yet, so
    # once loans start maturing there's a wider spread of (state,rate) pairs already visited
    # (rather than the ladder's narrow walk from the start rate) for LinUCB to find evidence
    # for immediately, instead of having to explore from scratch.
    online_cold_random = os.environ.get("MODEL_PICK_ONLINE_COLD_RANDOM", "0") == "1"
    # ADDED 2026-11-14 (user): once the cold-start ladder hands off (first loan matures), decisions
    # move to this fixed DAY cadence instead of a bid-count cadence, and Q becomes a cumulative
    # mean over every closed loan ever recorded for (state, rate) -- see the post-cold-start block
    # below -- instead of a trailing MODEL_PICK_ONLINE_Q_WINDOW-day mean.
    online_post_cold_decision_days = max(1, int(os.environ.get("MODEL_PICK_ONLINE_POST_COLD_DECISION_DAYS", "5")))
    # ADDED 2026-11-14 (user): MODEL_PICK_ONLINE_POLICY selects how the post-cold-start decision
    # (every online_post_cold_decision_days) picks a rate within the current state. "cumq" (default,
    # unchanged) jumps to the argmax of cumulative mean profit, falling back to win/loss stepping when
    # no rate has positive Q yet. "linucb" instead runs one independent ridge-regression bandit PER
    # (state, rate) pair -- same 36 states as _online_state(), same 14-rate menu as the arms -- with
    # context x=[1, utilization] and score = theta.x + ALPHA*sqrt(x'A^-1 x); it always jumps to the
    # highest-scoring rate (no separate fallback needed: the exploration bonus already handles unseen
    # arms). See the "linucb" branch below for the exact math.
    online_policy = os.environ.get("MODEL_PICK_ONLINE_POLICY", "cumq")
    linucb_alpha = float(os.environ.get("MODEL_PICK_LINUCB_ALPHA", "0.25"))
    linucb_ridge = float(os.environ.get("MODEL_PICK_LINUCB_RIDGE", "1.0"))
    # ADDED 2026-11-15 per chat ("this table should be able to continue in next sim"): if set,
    # LinUCB's per-(state,rate) evidence (as sufficient statistics, see _LINUCB/_save_linucb_state
    # above) is loaded from this path as a prior at the START of this run, and the combined
    # evidence (prior + whatever this run itself observes) is written back to the SAME path when
    # the process exits -- so pointing a second, later run at the same path picks up exactly
    # where this one left off. Optional; with it unset, LinUCB behaves exactly as before
    # (purely in-memory, nothing persisted, nothing loaded).
    linucb_state_path = os.environ.get("MODEL_PICK_ONLINE_LINUCB_STATE_PATH")
    if linucb_state_path:
        _LINUCB["path"] = linucb_state_path
        _LINUCB["prior"] = _load_linucb_state(linucb_state_path)
        if _LINUCB["prior"]:
            n_pairs = len(_LINUCB["prior"])
            print(f"LinUCB state warm-start: {n_pairs} (state,rate) pairs loaded from "
                  f"{linucb_state_path}", flush=True)
        if not _LINUCB["atexit_registered"]:
            atexit.register(_save_linucb_state)
            _LINUCB["atexit_registered"] = True
    sgd_online = os.environ.get("MODEL_PICK_SGD", "0") == "1"
    sgd_decision_days = int(os.environ.get("MODEL_PICK_SGD_DECISION_DAYS", "10"))
    sgd_maturity_days = int(os.environ.get("MODEL_PICK_SGD_MATURITY_DAYS", "50"))
    sgd_window = int(os.environ.get("MODEL_PICK_SGD_WINDOW", "10"))
    sgd_min_samples = int(os.environ.get("MODEL_PICK_SGD_MIN_SAMPLES", "5"))
    sgd_training_days = int(os.environ.get("MODEL_PICK_SGD_TRAINING_DAYS", "1000"))
    sgd_rates = tuple(float(x) for x in os.environ.get(
        "MODEL_PICK_SGD_RATES", ",".join(str(rate) for rate in range(3, 31))
    ).split(","))
    if randrate_rates is not None or online_rule or sgd_online:
        model, lines, feats = None, [], []
    elif force_line is None:
        bundle = joblib.load(model_path)
        model, lines, feats = bundle["line_model"], bundle["lines"], list(bundle["features"])
    else:
        model, lines, feats = None, [force_line], []
    orig = sim.Financier.update_apr

    if online_rule:
        # Create the required evidence file even when a short run ends before
        # a post-maturity callback can append state rows.
        state_log_dir = os.path.join("stage_results", "state_q")
        os.makedirs(state_log_dir, exist_ok=True)
        state_q_path = os.path.join(state_log_dir, "state_q_table.csv")
        if not os.path.exists(state_q_path):
            with open(state_q_path, "w", newline="", encoding="utf-8") as state_fh:
                csv.writer(state_fh).writerow([
                    "day", "state", "rate", "q", "n_obs", "selected_rate",
                    "best_rate", "best_q", "block_wins", "acceptance",
                    "state_acceptance",
                ])

    def update_apr(self, current_day, *a, **kw):
        perf = orig(self, current_day, *a, **kw)
        if self.apr_strategy.startswith("modelpick_"):
            st = self.__dict__.setdefault("_mp_state", {"line": None, "win": -1,
                                                          "ladder_apr": ladder_start, "ladder_bids": 0, "ladder_loans": -1,
                                                          "rand_win": -1, "rand_apr": None, "rand_rng": None,
                                                          "online_apr": online_start, "online_loans": -1,
                                                          "online_main_apr": online_start,
                                                          "online_cold_bids": 0, "online_cold_wins": 0,
                                                          "online_cold_active": True,
                                                          "online_negative_q_mode": False,
                                                          "online_negative_q_bids": 0,
                                                          "online_negative_q_wins": 0,
                                                          "online_negative_q_table": {},
                                                          "online_negative_q_anchor": None,
                                                          "online_negative_q_lower": None,
                                                          "online_negative_q_down_done": False,
                                                          "online_negative_q_probe_active": False,
                                                          "online_negative_q_hold": False,
                                                          "online_q_block_bids": 0,
                                                          "online_q_block_wins": 0,
                                                          "online_q_block_due": False,
                                                          "online_probe_rng": random.Random(
                                                              int(os.environ.get("RANDWIN_SEED", "0")) + 99173
                                                          ),
                                                          # A supplied prior is retained even with a rolling
                                                          # Q window.  The window limits new observations; it
                                                          # must not silently disable the requested warm start.
                                                          "online_q_prior": _load_online_q_init(),
                                                          "online_p2_bids": 0, "online_p2_wins": 0,
                                                          "online_p2_history": [], "online_q_loans": {},
                                                          "online_accept": {}, "online_accept_history": {},
                                                          "online_last_state": None, "online_last_rate": None,
                                                          "online_last_util_ctx": None,
                                                          "online_last_perf_pct": None,
                                                          "online_last_tenor_ctx": None,
                                                          "_linucb_registered": False})
            # ADDED 2026-11-15 per chat: register this financier's state dict once so the
            # atexit LinUCB-state save (see _save_linucb_state above) can read its
            # online_q_loans when the process exits.
            if online_policy == "linucb" and linucb_state_path and not st["_linucb_registered"]:
                st["_linucb_registered"] = True
                _LINUCB["sessions"].append(st)
            if sgd_online:
                # A cohort starts at each 10-day decision. Its label is withheld
                # until every loan in that cohort has reached maturity.
                st.setdefault("sgd_model", SGDRegressor(
                    loss="huber", penalty="l2", alpha=1e-4,
                    learning_rate="constant", eta0=0.01,
                    random_state=int(os.environ.get("RANDWIN_SEED", "0")) + 317,
                ))
                st.setdefault("sgd_scaler", StandardScaler())
                st.setdefault("sgd_fitted", False)
                st.setdefault("sgd_samples", 0)
                st.setdefault("sgd_last_decision", None)
                st.setdefault("sgd_next_index", 0)
                st.setdefault("sgd_cohorts", {})

            if sgd_online:
                # Features are captured at issuance/decision time. The model
                # never receives repayment information before the cohort label
                # is released at the maturity gate.
                sgd_feature_names = (
                    "capital_M", "util_10d_avg", "util_avg", "avg_issued_rate",
                    "avg_profit_loans", "avg_default_loss", "avg_profit_ratio",
                    "avg_default_loss_ratio", "avg_issued_loan", "n_closed",
                    "n_issued", "n_open", "open_principal_share", "avg_open_age",
                )

                def sgd_vector(features, apr):
                    return [float(features[name]) for name in sgd_feature_names] + [float(apr)]

                def sgd_finish_cohorts(fin, now, state):
                    completed = []
                    for start, cohort in list(state["sgd_cohorts"].items()):
                        if now < start + sgd_maturity_days:
                            continue
                        loans = [loan for loan in fin.loans
                                 if start <= loan.start_day < start + sgd_decision_days]
                        if not loans or not all(getattr(loan, "closed", False) for loan in loans):
                            continue
                        total_profit = sum(_profit(loan) for loan in loans)
                        principal = sum(float(loan.principal) for loan in loans)
                        target_pct = 100.0 * total_profit / max(1.0, principal)
                        x = np.asarray([sgd_vector(cohort["features"], cohort["apr"])], dtype=float)
                        state["sgd_scaler"].partial_fit(x)
                        state["sgd_model"].partial_fit(state["sgd_scaler"].transform(x), [target_pct])
                        state["sgd_fitted"] = True
                        state["sgd_samples"] += 1
                        model_output = os.environ.get("MODEL_PICK_SGD_OUTPUT")
                        if model_output:
                            joblib.dump({
                                "model": state["sgd_model"],
                                "scaler": state["sgd_scaler"],
                                "feature_names": list(sgd_feature_names) + ["apr"],
                                "decision_days": sgd_decision_days,
                                "maturity_days": sgd_maturity_days,
                                "feature_window": sgd_window,
                                "samples": state["sgd_samples"],
                            }, model_output)
                        completed.append((start, cohort, len(loans), total_profit, target_pct))
                        del state["sgd_cohorts"][start]
                    if completed:
                        log_dir = os.environ.get("WINDOW_LOG_DIR", ".")
                        os.makedirs(log_dir, exist_ok=True)
                        path = os.path.join(log_dir, f"sgd_cohort_log_seed{os.environ.get('RANDWIN_SEED', '0')}.csv")
                        new_file = not os.path.exists(path)
                        with open(path, "a", encoding="utf-8") as fh:
                            if new_file:
                                fh.write("cohort_start,cohort_rate,n_loans,total_profit,return_pct,features,model_samples\n")
                            for start, cohort, n_loans, total_profit, target_pct in completed:
                                feature_text = json.dumps(cohort["features"], sort_keys=True).replace('"', '""')
                                fh.write(f'{start},{cohort["apr"]:g},{n_loans},{total_profit:.6f},{target_pct:.9f},"{feature_text}",{state["sgd_samples"]}\n')

                now = int(current_day)
                sgd_finish_cohorts(self, now, st)
                if st["sgd_last_decision"] != now and now % sgd_decision_days == 0:
                    features = _features(self, now, sgd_window)
                    if now >= sgd_training_days and st["sgd_samples"] >= sgd_min_samples:
                        candidates = np.asarray([sgd_vector(features, rate) for rate in sgd_rates], dtype=float)
                        predictions = st["sgd_model"].predict(st["sgd_scaler"].transform(candidates))
                        selected = float(sgd_rates[int(np.argmax(predictions))])
                        mode = "predicted"
                    if best_rate is not None:
                        selected = float(sgd_rates[st["sgd_next_index"] % len(sgd_rates)])
                        st["sgd_next_index"] += 1
                        mode = "training"
                    st["sgd_cohorts"][now] = {"features": features, "apr": selected}
                    st["sgd_last_decision"] = now
                    self.base_apr = sim.clamp(selected, self.min_offer_apr, self.max_offer_apr)
                    if self.history:
                        self.history[-1]["new_apr"] = self.base_apr
                        self.history[-1]["apr_strategy"] = self.apr_strategy
                    if os.environ.get("MODEL_PICK_LOG_FEATURES"):
                        print(f"MODEL_PICK_SGD day {now}: {mode}, APR={selected:g}%, "
                              f"completed_cohorts={st['sgd_samples']}", flush=True)
                elif st["sgd_last_decision"] is not None:
                    self.base_apr = sim.clamp(self.base_apr, self.min_offer_apr, self.max_offer_apr)
                return perf
            if online_rule:
                n_loans_now = len(self.loans)
                first_tick = st["online_loans"] < 0
                newly_won = []
                if first_tick:
                    st["online_loans"] = n_loans_now          # first tick ever: just record the baseline, no step
                    won_this_tick = False
                else:
                    won_this_tick = n_loans_now != st["online_loans"]
                    if won_this_tick:
                        newly_won = self.loans[st["online_loans"]:n_loans_now]
                    st["online_loans"] = n_loans_now

                    # Attribute the previous bid outcome to the state and APR that
                    # were actually quoted for that bid.
                    previous_key = (st["online_last_state"], st["online_last_rate"])
                    if previous_key[0] is not None and previous_key[1] is not None:
                        counts = st["online_accept"].setdefault(previous_key, [0, 0])
                        counts[0] += 1
                        counts[1] += int(won_this_tick)
                        st["online_accept_history"].setdefault(previous_key, []).append(
                            (int(current_day), int(won_this_tick))
                        )
                        st["online_p2_history"].append((int(current_day), int(won_this_tick)))
                        # FIXED 2026-11-15 per chat "fix the states": this used to only be recorded
                        # inside the decision_due block below (every online_post_cold_decision_days
                        # days), keyed by the state/rate computed AT THAT DECISION TICK -- so a loan
                        # won on any of the other ~4-out-of-5 days was silently discarded (newly_won
                        # is a local var, overwritten every call), and even a decision-day win got
                        # attributed to the state/rate about to be chosen next rather than the one
                        # actually quoted when the loan was won. Recording it here, every day, keyed
                        # by (online_last_state, online_last_rate) -- the same attribution already
                        # used for online_accept/online_accept_history/online_p2_history just above --
                        # fixes both: every win counts, and it's credited to the rate that earned it.
                        if won_this_tick and newly_won:
                            util_at_issue = st.get("online_last_util_ctx")
                            if util_at_issue is None:
                                util_at_issue = _util_ctx(self, current_day)
                            for loan in newly_won:
                                # Continuous-context learners must not reconstruct these values
                                # later from the midpoint of a discrete state bin.
                                loan._bandit_perf_pct_at_issue = st.get("online_last_perf_pct")
                                loan._bandit_tenor_ctx_at_issue = st.get("online_last_tenor_ctx")
                                st["online_q_loans"].setdefault(previous_key, []).append(
                                    (loan, float(util_at_issue))
                                )

                # Cold-start ladder: count this lender's bid opportunities until
                # the first CLOSED loan becomes available. A win anywhere in a
                # bid block moves up one permitted APR; a block with no
                # win moves down one. The result is deliberately independent of
                # the two-day Q logging cadence.
                mature_q_available = any(
                    getattr(loan, "closed", False) and getattr(loan, "closed_day", None) is not None
                    for loan in self.loans
                )
                if st.get("online_cold_active", True) and not mature_q_available:
                    # Persist cold-phase state observations as well. Q is
                    # intentionally blank here because no loan has matured;
                    # this prevents a run with no post-maturity callback from
                    # silently producing no state table at all.
                    state_log_dir = os.path.join("stage_results", "state_q")
                    os.makedirs(state_log_dir, exist_ok=True)
                    state_q_path = os.path.join(state_log_dir, "state_q_table.csv")
                    state_q_new = not os.path.exists(state_q_path)
                    with open(state_q_path, "a", newline="", encoding="utf-8") as state_fh:
                        state_writer = csv.writer(state_fh)
                        if state_q_new:
                            state_writer.writerow([
                                "day", "state", "rate", "q", "n_obs", "selected_rate",
                                "best_rate", "best_q", "block_wins", "acceptance",
                                "state_acceptance",
                            ])
                        state_writer.writerow([
                            int(current_day), _online_state(self, current_day),
                            round(float(st["online_apr"]), 6), "", 0, "", "", "",
                            st["online_cold_wins"], "", "",
                        ])
                    if not first_tick:
                        st["online_cold_bids"] += 1
                        st["online_cold_wins"] += int(won_this_tick)
                        if st["online_cold_bids"] >= online_cold_block_bids:
                            cold_state = _online_state(self, current_day)
                            cold_menu = _online_rate_menu(cold_state, _util_ctx(self, current_day))
                            previous_rate = float(st["online_apr"])
                            if online_cold_random:
                                # ADDED 2026-11-15 per chat: pure random exploration instead of
                                # the win/loss ladder below.
                                cold_rng = st.setdefault(
                                    "online_cold_rng",
                                    random.Random(int(os.environ.get("RANDWIN_SEED", "0")) + 73109),
                                )
                                next_rate = cold_rng.choice(cold_menu)
                                outcome = "RANDOM"
                            else:
                                current = min(
                                    cold_menu,
                                    key=lambda rate: abs(rate - float(st["online_apr"])),
                                )
                                current_idx = cold_menu.index(current)
                                direction = 1 if st["online_cold_wins"] > 0 else -1
                                next_idx = max(0, min(len(cold_menu) - 1, current_idx + direction))
                                next_rate = cold_menu[next_idx]
                                outcome = "WIN -> UP" if direction > 0 else "NO WIN -> DOWN"
                            st["online_apr"] = next_rate
                            st["online_main_apr"] = next_rate
                            if os.environ.get("MODEL_PICK_LOG_FEATURES"):
                                print(
                                    f"MODELPICK COLD {'RANDOM' if online_cold_random else 'LADDER'} day {current_day:g}: "
                                    f"{online_cold_block_bids} bids, wins={st['online_cold_wins']} "
                                    f"({outcome}) {previous_rate:g}% -> {next_rate:g}%",
                                    flush=True,
                                )
                            st["online_cold_bids"] = 0
                            st["online_cold_wins"] = 0

                    self.base_apr = sim.clamp(st["online_apr"], self.min_offer_apr, self.max_offer_apr)
                    if self.history:
                        self.history[-1]["new_apr"] = self.base_apr
                        self.history[-1]["apr_strategy"] = self.apr_strategy
                    return perf

                if st.get("online_cold_active", True):
                    st["online_cold_active"] = False
                    if os.environ.get("MODEL_PICK_LOG_FEATURES"):
                        print(
                            f"MODELPICK ONLINE day {current_day:g}: first mature loan available; "
                            f"switching from cold ladder at {st['online_apr']:g}% to Q policy",
                            flush=True,
                        )

                # SIMPLIFIED POLICY (rewritten 2026-11-14, user request): after the first loan
                # matures, decisions move from a bid-count cadence to a fixed DAY cadence
                # (MODEL_PICK_ONLINE_POST_COLD_DECISION_DAYS, default 5), and Q becomes a
                # CUMULATIVE mean over every closed loan ever recorded for (state, rate) -- no
                # trailing-day window, so evidence only accumulates and never ages out. If any
                # rate in the current state has positive cumulative Q, jump straight to the single
                # best one (argmax). Only when no rate has positive Q yet does it fall back to
                # plain win/loss stepping (any win since the last decision -> UP one step; no win
                # -> DOWN one step) to keep exploring until some rate's evidence turns positive.
                # This replaces the old bid-count cadence, the acceptance-based gating, and the
                # negative-Q probe/anchor machinery entirely.
                if not first_tick:
                    st["online_q_block_bids"] += 1
                    st["online_q_block_wins"] += int(won_this_tick)

                old_apr = st["online_apr"]
                stepped, q_for_log, acceptance_for_log, state_for_log = False, None, None, None
                state_acceptance = None
                decision_due = (
                    not first_tick
                    and int(current_day) % online_post_cold_decision_days == 0
                    and st.get("online_last_decision_day") != int(current_day)
                )
                if decision_due:
                    state = _online_state(self, current_day)
                    rate_menu = _online_rate_menu(state, _util_ctx(self, current_day))
                    # A state change can make the previously held APR invalid for
                    # the new utilisation menu.  Snap to the nearest permitted APR.
                    if st["online_apr"] not in rate_menu:
                        st["online_apr"] = min(rate_menu, key=lambda r: abs(r - st["online_apr"]))
                    if st["online_main_apr"] not in rate_menu:
                        st["online_main_apr"] = min(
                            rate_menu, key=lambda r: abs(r - st["online_main_apr"])
                        )
                    current_key = (state, round(st["online_apr"], 6))
                    def recent_acceptance(events):
                        recent = [won for _, won in events[-online_accept_window_bids:]]
                        if not recent:
                            return None, 0
                        lost_bids = len(recent) - sum(recent)
                        acceptance_rate = 1.0 - (lost_bids / len(recent))
                        return acceptance_rate, len(recent)

                    state_acceptance, state_recent_bids = recent_acceptance(
                        st["online_accept_history"].get(current_key, [])
                    )
                    state_for_log = state
                    st["online_p2_bids"] += 1
                    if won_this_tick:
                        st["online_p2_wins"] += 1
                        # REMOVED 2026-11-15 per chat "fix the states": this used to append
                        # newly_won into online_q_loans keyed by (state, old_apr) computed HERE
                        # (decision-tick time) -- but that's a double-count/mis-attribution of the
                        # SAME tick's win already recorded above (right after won_this_tick was
                        # computed) under (online_last_state, online_last_rate), the state/rate
                        # that was actually quoted when the loan was won. The old key here used the
                        # state/rate about to be chosen for the NEXT block, which is wrong, and it
                        # was also the only place any win ever got recorded at all (every non-
                        # decision-day win was silently dropped) -- see the fix above.
                    acceptance, recent_bids = recent_acceptance(st["online_p2_history"])
                    if acceptance is None:
                        acceptance = 0.0
                    acceptance_ready = recent_bids >= online_accept_min_bids
                    # CUMULATIVE Q (changed 2026-11-14): every closed loan ever recorded for this
                    # (state, rate), no day-window cutoff -- evidence only accumulates over the run.
                    q_stats = {}
                    closed_by_rate = {}   # rate -> [(loan, util_at_record), ...] for the current state; linucb only
                    for (s, r), loans in st["online_q_loans"].items():
                        if s == state and loans:
                            closed_loans = [(loan, util) for loan, util in loans if getattr(loan, "closed", False)]
                            if closed_loans:
                                closed_by_rate[r] = closed_loans
                                q_stats[r] = [
                                    sum(_profit(loan) for loan, _util in closed_loans),
                                    len(closed_loans),
                                ]
                    for (s, r), (prior_q, prior_n) in st["online_q_prior"].items():
                        if s == state:
                            total, count = q_stats.setdefault(r, [0.0, 0])
                            q_stats[r] = [total + prior_q * prior_n, count + prior_n]
                    q_table = {r: total / count for r, (total, count) in q_stats.items() if count}

                    # LinUCB (added 2026-11-14, user request): one independent ridge-regression bandit
                    # per (state, rate) pair over the states _online_state() produces (net-profit bins), with the
                    # same rate_menu as arms. Context x=[1, utilization]; theta=A^-1 b from every closed
                    # loan ever recorded for that (state, rate); score = theta.x + ALPHA*sqrt(x'A^-1 x).
                    # A brand-new state has every arm at A=ridge*I, b=0 -> theta=0 -> every arm's score
                    # reduces to the SAME exploration bonus ALPHA*sqrt(x'A^-1 x) (identical A for every
                    # untried arm) -- a true tie across all 14 rates, broken only by a tiny random
                    # jitter, so the first rate ever quoted in a new state is effectively a random draw
                    # from the whole menu. Only once loans close and start differentiating the arms'
                    # theta does the choice become informed.
                    linucb_table = {}
                    linucb_rows_for_log = []   # ADDED 2026-11-15: (rate, n, theta0, theta1, bonus, score) per arm
                    # ADDED 2026-11-15: the six extra bandits (bandit_extras.py). They score the same
                    # menu from the same evidence (st["online_q_loans"], keyed by (state, rate), each
                    # loan carrying the utilisation it was won at) and fill the same linucb_table, so
                    # the decision below is shared with LinUCB. Per-tick arm evidence is logged to
                    # stage_results/state_q/bandit_table.csv, the counterpart of linucb_table.csv.
                    if online_policy in _BANDIT_POLICIES and _bandits is not None:
                        st["bandit_current_perf_pct"] = _continuous_performance_pct(self, current_day)
                        st["bandit_current_tenor_ctx"] = _tenor_context(self, current_day) / 100.0
                        bandit_scores, bandit_rows = _bandits.score_arms(
                            online_policy, state,
                            _online_rate_menu(state, _util_ctx(self, current_day)),
                            _util_ctx(self, current_day), st["online_q_loans"], _profit_pct, st,
                        )
                        linucb_table = bandit_scores
                        st["online_linucb_table"] = linucb_table
                        bandit_log_dir = os.path.join("stage_results", "state_q")
                        os.makedirs(bandit_log_dir, exist_ok=True)
                        bandit_log_path = os.path.join(bandit_log_dir, "bandit_table.csv")
                        bandit_log_new = not os.path.exists(bandit_log_path)
                        with open(bandit_log_path, "a", newline="", encoding="utf-8") as bfh:
                            bwriter = csv.writer(bfh)
                            if bandit_log_new:
                                bwriter.writerow([
                                    "day", "policy", "state", "util_avg", "rate", "n_obs",
                                    "mean_estimate", "score", "chosen",
                                ])
                            chosen_b = max(linucb_table, key=linucb_table.get) if linucb_table else None
                            verbose_b = _tick_logs_enabled()
                            for rate_key, n_obs, mean_est, score in bandit_rows:
                                if not verbose_b and rate_key != chosen_b:
                                    continue      # winners only (see _tick_logs_enabled)
                                bwriter.writerow([
                                    int(current_day), online_policy, state,
                                    round(float(_util_ctx(self, current_day)), 6), rate_key, n_obs,
                                    round(float(mean_est), 6), round(float(score), 6),
                                    int(rate_key == chosen_b),
                                ])
                    if online_policy == "linucb":
                        linucb_rng = st.setdefault(
                            "online_linucb_rng",
                            random.Random(int(os.environ.get("RANDWIN_SEED", "0")) + 50321),
                        )
                        util_now = _util_ctx(self, current_day)
                        x_now = np.array([1.0, util_now])
                        for rate in _online_rate_menu(state, util_now):
                            rate_key = round(float(rate), 6)
                            A = linucb_ridge * np.eye(2)
                            b = np.zeros(2)
                            # ADDED 2026-11-15 per chat ("this table should be able to continue in next
                            # sim"): fold in sufficient statistics loaded from a PREVIOUS run (if any)
                            # before adding whatever this run has observed itself for this (state,rate).
                            prior = _LINUCB["prior"].get((state, rate_key))
                            n_prior = 0.0
                            if prior:
                                n_prior = prior["n"]
                                A += np.array([[prior["n"], prior["su"]], [prior["su"], prior["suu"]]])
                                b += np.array([prior["sp"], prior["spu"]])
                            n_this_run = 0
                            for loan, util in closed_by_rate.get(rate_key, []):
                                xr = np.array([1.0, float(util)])
                                A += np.outer(xr, xr)
                                b += _profit_pct(loan) * xr
                                n_this_run += 1
                            Ainv = np.linalg.inv(A)
                            theta = Ainv @ b
                            bonus = float(np.sqrt(max(0.0, x_now @ Ainv @ x_now)))
                            score = float(theta @ x_now) + linucb_alpha * bonus + linucb_rng.random() * 1e-9
                            linucb_table[rate_key] = score
                            linucb_rows_for_log.append(
                                (rate_key, n_prior + n_this_run, float(theta[0]), float(theta[1]),
                                 bonus, score)
                            )
                        st["online_linucb_table"] = linucb_table
                        # ADDED 2026-11-15 per chat ("let us see lintable"): a dedicated, readable
                        # per-decision-tick snapshot of every arm's evidence count, fitted intercept/
                        # slope, exploration bonus, and final score -- the earlier state_q_table.csv/
                        # online_q_progress*.csv logs never captured LinUCB's own theta/bonus/score,
                        # only the unrelated cumulative-Q policy's numbers.
                        linucb_log_dir = os.path.join("stage_results", "state_q")
                        os.makedirs(linucb_log_dir, exist_ok=True)
                        linucb_log_path = os.path.join(linucb_log_dir, "linucb_table.csv")
                        linucb_log_new = not os.path.exists(linucb_log_path)
                        with open(linucb_log_path, "a", newline="", encoding="utf-8") as lfh:
                            lwriter = csv.writer(lfh)
                            if linucb_log_new:
                                lwriter.writerow([
                                    "day", "state", "rate", "n_obs", "theta0", "theta1",
                                    "bonus", "score", "chosen",
                                ])
                            chosen_rate = max(linucb_table, key=linucb_table.get) if linucb_table else None
                            verbose_l = _tick_logs_enabled()
                            for rate_key, n_obs, theta0, theta1, bonus, score in linucb_rows_for_log:
                                if not verbose_l and rate_key != chosen_rate:
                                    continue      # winners only (see _tick_logs_enabled)
                                lwriter.writerow([
                                    int(current_day), state, rate_key, n_obs,
                                    round(theta0, 6), round(theta1, 6), round(bonus, 6),
                                    round(score, 6), int(rate_key == chosen_rate),
                                ])

                    best_rate = max(q_table, key=q_table.get) if q_table else None
                    best_q = q_table[best_rate] if best_rate is not None else None
                    current_rate_key = round(float(st["online_apr"]), 6)
                    current_q = q_table.get(current_rate_key)
                    st["online_negative_q_table"] = q_table
                    # Dedicated ModelPick state/APR evidence log. The generic
                    # Stage 1 Q-progress hook does not capture this table.
                    # Keep this required evidence under the run's own
                    # stage_results directory; optional window logging may be
                    # disabled or redirected by a launcher.
                    state_log_dir = os.path.join("stage_results", "state_q")
                    os.makedirs(state_log_dir, exist_ok=True)
                    state_q_path = os.path.join(state_log_dir, "state_q_table.csv")
                    state_q_new = not os.path.exists(state_q_path)
                    with open(state_q_path, "a", newline="", encoding="utf-8") as state_fh:
                        state_writer = csv.writer(state_fh)
                        if state_q_new:
                            state_writer.writerow([
                                "day", "state", "rate", "q", "n_obs", "selected_rate",
                                "best_rate", "best_q", "block_wins", "acceptance",
                                "state_acceptance",
                            ])
                        state_menu = _online_rate_menu(state, _util_ctx(self, current_day))
                        if q_table and (_tick_logs_enabled() or online_policy == "cumq"):
                            state_rates = state_menu            # the full per-arm trace
                        else:
                            state_rates = (current_rate_key,)   # winners only (see _tick_logs_enabled)
                        for rate in state_rates:
                            rate_key = round(float(rate), 6)
                            state_writer.writerow([
                                int(current_day), state, rate_key,
                                "" if rate_key not in q_table else q_table[rate_key],
                                0 if rate_key not in q_stats else q_stats[rate_key][1],
                                "", "" if best_rate is None else best_rate,
                                "" if best_q is None else best_q,
                                st["online_q_block_wins"],
                                acceptance,
                                "" if state_acceptance is None else state_acceptance,
                            ])
                    # SIMPLIFIED (2026-11-14): if any rate in this state has a positive cumulative
                    # Q, jump straight to the single best one. Otherwise fall back to plain
                    # win/loss stepping (any win since the last decision -> UP; no win -> DOWN)
                    # to keep exploring until some rate's cumulative evidence turns positive.
                    block_wins = st["online_q_block_wins"]
                    rate_menu = _online_rate_menu(state, _util_ctx(self, current_day))
                    current = min(rate_menu, key=lambda rate: abs(rate - float(st["online_apr"])))
                    current_idx = rate_menu.index(current)
                    if (online_policy == "linucb" or online_policy in _BANDIT_POLICIES) and linucb_table:
                        # Always jump to the highest-scoring rate -- no win/loss fallback needed:
                        # the exploration term already makes an untried arm competitive, and during
                        # cold start every arm ties, so the quote is a random draw from the menu.
                        candidate = max(linucb_table, key=linucb_table.get)
                        movement = (
                            "LinUCB: jump to highest-score rate (52-state ridge bandit)"
                            if online_policy == "linucb"
                            else f"{online_policy}: jump to highest-score rate (bandit_extras)"
                        )
                    elif best_q is not None and best_q > 0.0:
                        candidate = best_rate
                        movement = f"JUMP to highest positive cumulative-Q rate"
                    else:
                        direction = 1 if block_wins > 0 else -1
                        next_idx = max(0, min(len(rate_menu) - 1, current_idx + direction))
                        candidate = rate_menu[next_idx]
                        movement = ("no positive-Q rate yet: WIN -> UP" if direction > 0
                                    else "no positive-Q rate yet: NO WIN -> DOWN")
                    st["online_main_apr"] = candidate
                    st["online_apr"] = candidate
                    reason = (f"{online_post_cold_decision_days}-day block: wins={block_wins}/{st['online_q_block_bids']} -> {movement} "
                              f"to {candidate:g}% (current Q={'' if current_q is None else f'{current_q:.2f}'}) "
                              f"[state: {state}]")
                    stepped = True
                    st["online_q_block_bids"] = 0
                    st["online_q_block_wins"] = 0
                    st["online_q_block_due"] = False
                    q_for_log = q_table.get(round(st["online_apr"], 6))
                    acceptance_for_log = acceptance
                    if os.environ.get("MODEL_PICK_LOG_FEATURES"):
                        print(f"MODELPICK ONLINE day {current_day:g}: {reason}: "
                              f"{old_apr:.2f}% -> {st['online_apr']:.2f}%", flush=True)

                if stepped:
                    # Ground-truth (day, rate, q) log, independent of the simulator's own Financier.history "apr"
                    # field -- that field is only updated by orig() (the base update_apr, BEFORE our override
                    # runs each call) and does not get corrected to reflect this wrapper's override, so a day
                    # with no new loan issued falls back in build_window_table.one_market() to a stale snapshot
                    # instead of the rate actually in force. This log is what analyze_randrate.py should trust.
                    # q and acceptance are blank in phase 1 (no Q table / no phase-2 outcome yet),
                    # filled in phase 2. Acceptance fields report the configured rolling window.
                    log_dir = os.environ.get("WINDOW_LOG_DIR", ".")
                    os.makedirs(log_dir, exist_ok=True)
                    log_path = os.path.join(log_dir, f"online_rate_log_seed{os.environ.get('RANDWIN_SEED', '0')}.csv")
                    new_file = not os.path.exists(log_path)
                    with open(log_path, "a") as f:
                        if new_file:
                            f.write("day,state,rate,q,acceptance,state_bid_count,state_win_count,state_acceptance\n")
                        log_events = st["online_accept_history"].get(
                            (state_for_log, round(st["online_apr"], 6)), []
                        )
                        recent_log_events = [won for _, won in log_events[-online_accept_window_bids:]]
                        f.write(f"{int(current_day)},\"{state_for_log or ''}\",{st['online_apr']:g},"
                                f"{'' if q_for_log is None else f'{q_for_log:g}'},"
                                f"{'' if acceptance_for_log is None else f'{acceptance_for_log:g}'},"
                                f"{len(recent_log_events)},{sum(recent_log_events)},"
                                f"{'' if state_acceptance is None else f'{state_acceptance:g}'}\n")
                    q_progress_path = os.path.join(
                        log_dir, f"online_q_progress_seed{os.environ.get('RANDWIN_SEED', '0')}.csv"
                    )
                    q_progress_new = not os.path.exists(q_progress_path)
                    with open(q_progress_path, "a", newline="", encoding="utf-8") as qfh:
                        writer = csv.writer(qfh)
                        if q_progress_new:
                            writer.writerow([
                                "day", "state", "rate", "q", "n_obs", "selected_rate",
                                "best_rate", "best_q", "acceptance"
                            ])
                        for rate in rate_menu:
                            rate_key = round(rate, 6)
                            total, count = q_stats.get(rate_key, (None, 0))
                            writer.writerow([
                                int(current_day), state_for_log or "", rate_key,
                                "" if not count else total / count, count,
                                st["online_apr"], "" if best_rate is None else best_rate,
                                "" if best_q is None else best_q,
                                "" if acceptance_for_log is None else acceptance_for_log,
                            ])
                    st["online_last_state"] = state_for_log
                    st["online_last_rate"] = round(st["online_apr"], 6)
                    st["online_last_util_ctx"] = _util_ctx(self, current_day)
                    st["online_last_perf_pct"] = _continuous_performance_pct(self, current_day)
                    st["online_last_tenor_ctx"] = _tenor_context(self, current_day) / 100.0
                    st["online_last_decision_day"] = int(current_day)
                self.base_apr = sim.clamp(st["online_apr"], self.min_offer_apr, self.max_offer_apr)
                if self.history:
                    self.history[-1]["new_apr"] = self.base_apr
                    self.history[-1]["apr_strategy"] = self.apr_strategy
                return perf
            if randrate_rates is not None:
                win = int(current_day) // randrate_window
                if st["rand_win"] != win:
                    st["rand_win"] = win
                    if st["rand_rng"] is None:
                        st["rand_rng"] = random.Random(int(os.environ.get("RANDWIN_SEED", "0")))
                    st["rand_apr"] = st["rand_rng"].choice(randrate_rates)
                    log_dir = os.environ.get("WINDOW_LOG_DIR", ".")
                    os.makedirs(log_dir, exist_ok=True)
                    log_path = os.path.join(log_dir, f"rand_rate_log_seed{os.environ.get('RANDWIN_SEED', '0')}.csv")
                    new_file = not os.path.exists(log_path)
                    with open(log_path, "a") as f:
                        if new_file:
                            f.write("window_start_day,rate\n")
                        f.write(f"{int(current_day)},{st['rand_apr']:g}\n")
                    if os.environ.get("MODEL_PICK_LOG_FEATURES"):
                        print(f"RANDRATE day {int(current_day)}: new {randrate_window}-day window -> rate "
                              f"{st['rand_apr']:g}%", flush=True)
                self.base_apr = sim.clamp(st["rand_apr"], self.min_offer_apr, self.max_offer_apr)
                if self.history:
                    self.history[-1]["new_apr"] = self.base_apr
                    self.history[-1]["apr_strategy"] = self.apr_strategy
                return perf
            if current_day < warmup and ladder:
                n_loans_now = len(self.loans)
                if st["ladder_loans"] < 0:
                    st["ladder_loans"] = n_loans_now          # first tick ever: just record the baseline
                elif n_loans_now != st["ladder_loans"]:
                    st["ladder_bids"], st["ladder_loans"] = 0, n_loans_now     # won since last tick: hold this rate
                else:
                    st["ladder_bids"] += 1
                    if st["ladder_bids"] >= ladder_min_bids:
                        if os.environ.get("MODEL_PICK_LOG_FEATURES") and st["ladder_apr"] > ladder_floor:
                            print(f"MODELPICK LADDER day {current_day:g}: {ladder_min_bids} bids, no new loan -> "
                                  f"step {st['ladder_apr']:.2f}% -> {max(ladder_floor, st['ladder_apr'] - ladder_step):.2f}%", flush=True)
                        st["ladder_apr"] = max(ladder_floor, st["ladder_apr"] - ladder_step)
                        st["ladder_bids"] = 0
                self.base_apr = sim.clamp(st["ladder_apr"], self.min_offer_apr, self.max_offer_apr)
                if self.history:
                    self.history[-1]["new_apr"] = self.base_apr
                    self.history[-1]["apr_strategy"] = self.apr_strategy
                return perf
            if current_day < warmup:
                lo, hi = ae.RULE_LINEAR_TUNED       # flat warm-up: behave like SimpleUtil
            elif force_line is not None:
                lo, hi = force_line                 # fixed line, never re-decided, model not consulted
            else:
                win = int(current_day - warmup) // refresh
                if st["win"] != win:
                    st["win"] = win
                    feat_now = _features(self, current_day, window)
                    st["line"] = _choose_line(model, feat_now, lines, feats)
                    if os.environ.get("MODEL_PICK_LOG_FEATURES"):
                        shown = {k: round(feat_now[k], 3) for k in feats}
                        print(f"MODELPICK day {int(current_day)}: features {shown} -> picked line "
                              f"{st['line'][0]:g},{st['line'][1]:g}", flush=True)
                lo, hi = st["line"]
            rate = float(lo) + (float(hi) - float(lo)) * sim.clamp(self.utilization, 0.0, 1.0)
            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
                self.history[-1]["apr_strategy"] = self.apr_strategy
        return perf

    sim.Financier.update_apr = update_apr
    mode = f"ladder from {ladder_start:g}% (step {ladder_step:g}pt after {ladder_min_bids} no-win bids, floor {ladder_floor:g}%)" if ladder else "flat (SimpleUtil-like)"
    if randrate_rates is not None:
        print(f"Model-pick lender installed in RANDRATE exploration mode: a flat rate drawn from "
              f"{randrate_rates} every {randrate_window}d, logged to WINDOW_LOG_DIR/rand_rate_log_seed*.csv "
              f"(warm-up/ladder/model/force-line all bypassed)", flush=True)
    elif online_rule:
        if online_policy == "linucb":
            policy_desc = (f"LinUCB (52-state ridge bandit, alpha={linucb_alpha:g}, "
                           f"ridge={linucb_ridge:g})")
        elif online_policy in _BANDIT_POLICIES:
            policy_desc = (f"{online_policy} (bandit_extras.py: 52 net-profit states, context "
                           f"[util_avg, net_profit_pct], arms = the APR menu)")
        else:
            policy_desc = "cumulative-Q jump"
        print(f"Model-pick lender installed in ONLINE RULE mode (STATE-based Q): starts at "
              f"{online_start:g}%, range [{online_floor:g}%,{online_ceil:g}%]. "
              f"COLD START: {online_cold_block_bids}-bid blocks; any win moves up one menu step and "
              f"a block with no win moves down. After the first mature loan, decisions run every "
              f"{online_post_cold_decision_days}d using the {policy_desc} policy over the same 36 "
              f"states (warm-up/ladder/model/force-line/randrate bypassed)", flush=True)
    elif sgd_online:
        print(f"Model-pick lender installed in ONLINE SGD mode: decisions every {sgd_decision_days}d, "
              f"features look back {sgd_window}d, maturity gate {sgd_maturity_days}d, "
              f"APR grid {sgd_rates}, training-only until day {sgd_training_days}, "
              f"minimum completed cohorts before prediction {sgd_min_samples}", flush=True)
    elif force_line is not None:
        print(f"Model-pick lender installed: warm-up {warmup}d [{mode}], then FIXED line "
              f"{force_line[0]:g},{force_line[1]:g} for the rest of the run (model not used)", flush=True)
    else:
        print(f"Model-pick lender installed: {model_path}, warm-up {warmup}d [{mode}], re-decides every {refresh}d "
              f"over a trailing {window}-day window, {len(lines)} lines to choose from, features {feats}", flush=True)

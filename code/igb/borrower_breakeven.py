"""Breakeven screener (Stage 2, user, 2026-12-10): a new screening method, policy name "borrower_breakeven".

The UTS breakeven (rl_move/breakeven_floor.py) applied to ONE BORROWER's closed loans instead of one lender's.
Loans used (SCR_BE_WINDOW):
    "tenor" (default, user 2026-12-10): only the borrower's loans closed in the last average-tenor period, i.e. closed after
            day - h, each with equal weight; h = mean tenor of the borrower's loans closed in the last 30 days (all its loans if none)
    "decay": every closed loan, weighted 0.5 ** (age / h), exactly as the UTS lender breakeven
    profitability of a loan = (interest + penalty - unpaid principal) / principal
    p    = weighted share of losing loans (profitability <= 0)
    loss = weighted mean loss of the losing loans
    k    = weighted mean (profitability / APR) of the winning loans
    BE   = p / (1 - p) * loss / k              (0 if no loan lost; needs SCR_BE_MIN closed loans)
Premium quoted to the borrower = BE - lender's base rate (user 2026-12-10: no offset), clipped to the premium range (0..10 points);
i.e. whenever the base rate is below the borrower's own breakeven, the quote is raised to that breakeven; else no premium.
Start (user 2026-12-10): every borrower is quoted the START premium (5 points) until it has SCR_BE_START_LOANS (30) closed
loans in the pool; only then does the premium change to the breakeven rule.  After that:
A borrower whose window loans all lost (no winning loan) gets the maximum premium.
A window with fewer than SCR_BE_MIN loans keeps the borrower's last breakeven (the start premium if there is none yet).

Environment variables:
    SCR_BE_OFFSET  points above the borrower's breakeven, default 0 (user 2026-12-10; was 1)
    SCR_BE_START   premium before the borrower has SCR_BE_START_LOANS closed loans, default 5 (user 2026-12-10)
    SCR_BE_START_LOANS  closed loans (all of the borrower's, pooled) before the breakeven rule is used, default 30
    SCR_BE_WINDOW  "tenor" (default) or "decay", see above
    SCR_BE_MIN     minimum loans used by one estimate; default 1 for "tenor" (the window; the 30-loan start gate does the rest),
                   30 for "decay" (as UTS)
    SCR_BE_POOL    "all" = the borrower's closed loans with every lender (default); "own" = with this lender only
    SCR_BE_NONE    what a borrower with no usable record is charged (added 2026-12-16, user):
                   "start" (default) = as above, the start premium / the borrower's last breakeven;
                   "system" = the breakeven of the whole system (every borrower's loans in the same window) minus the base rate,
                   used when the borrower has fewer than SCR_BE_START_LOANS closed loans or none in the window; the start
                   premium only while the system itself has no closed loan.  "System" = the borrowers quoted so far in the run.
"""
from __future__ import annotations

import os


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def profitability(loan) -> float:
    principal = float(loan.principal)
    unpaid = max(0.0, principal - float(loan.total_principal_paid))
    return (float(loan.total_interest_paid) + float(loan.total_penalty_paid) - unpaid) / principal


def closed_loans(loans, day):
    return [loan for loan in loans if loan.closed and loan.closed_day is not None
            and loan.closed_day <= day and loan.principal > 0 and float(loan.apr) > 0]


def estimate(loans, day, minimum=None, window=None) -> dict:
    """Breakeven APR from a list of loans.  window "decay" = same formula and weights as rl_move/breakeven_floor.estimate;
    window "tenor" = only loans closed in the last average-tenor period, equal weights.

    Returns dict(n_closed, n_used, window_days, breakeven, all_lost): breakeven None when fewer than `minimum` loans are used
    or no loan won."""
    window = (os.environ.get("SCR_BE_WINDOW", "tenor") if window is None else window).strip().lower()
    if minimum is None:
        minimum = int(_env_float("SCR_BE_MIN", 1 if window in ("tenor", "all") else 30))
    minimum = int(minimum)
    loans = closed_loans(loans, day)
    out = dict(n_closed=len(loans), n_used=0, window_days=None, breakeven=None, all_lost=False)
    if not loans:
        return out
    recent = [loan for loan in loans if float(loan.closed_day) > float(day) - 30]
    base = recent or loans
    h = sum(float(loan.tenor_days) for loan in base) / len(base)
    if h <= 0:
        return out
    out["window_days"] = h
    if window == "decay":      # ADDED 2026-12-20 (user): half-life = this many average tenors (unset = 1)
        h *= _env_float("SCREEN_HALFLIFE_TENORS", 1.0) or 1.0
    if window == "tenor":
        loans = [loan for loan in loans if float(loan.closed_day) > float(day) - h]
        weights = [1.0] * len(loans)
    elif window == "all":      # ADDED 2026-12-12 (user): total profitability of the borrower = every closed loan, equal weight
        weights = [1.0] * len(loans)
    else:
        weights = [0.5 ** (max(0.0, float(day) - float(loan.closed_day)) / h) for loan in loans]
    out["n_used"] = len(loans)
    if len(loans) < minimum or not loans:
        return out
    ratios = [profitability(loan) for loan in loans]
    lost = [i for i, r in enumerate(ratios) if r <= 0]
    won = [i for i, r in enumerate(ratios) if r > 0]
    if not lost:
        out["breakeven"] = 0.0
        return out
    if not won:
        out["all_lost"] = True
        return out
    total = sum(weights)
    wl = sum(weights[i] for i in lost)
    ww = sum(weights[i] for i in won)
    if total <= 0 or wl <= 0 or ww <= 0:
        return out
    p = wl / total
    loss = -sum(ratios[i] * weights[i] for i in lost) / wl
    k = sum(weights[i] * ratios[i] / float(loans[i].apr) for i in won) / ww
    if k > 0 and p < 1:
        out["breakeven"] = max(0.0, p / (1 - p) * loss / k)
    return out


def borrower_estimate(borrower, day, lender=None) -> dict:
    """Breakeven of one borrower on `day`; pooled over all lenders unless SCR_BE_POOL=own (then only `lender`'s loans).

    Cached on the borrower per (day, pool, lender) and number of loans, so the many quotes of one day cost one estimate."""
    pool = os.environ.get("SCR_BE_POOL", "all").strip().lower()
    loans = borrower.loans
    key_lender = None
    if pool == "own" and lender is not None:
        loans = [loan for loan in loans if getattr(loan, "financier", None) is lender]
        key_lender = id(lender)
    key = (day, pool, key_lender, os.environ.get("SCR_BE_WINDOW", "tenor"), os.environ.get("SCR_BE_MIN", ""),
           len(borrower.loans), sum(1 for loan in borrower.loans if loan.closed))
    cache = borrower.__dict__.setdefault("_be_cache", {})
    if key not in cache:
        if len(cache) > 64:
            cache.clear()
        cache[key] = estimate(loans, day)
    return cache[key]


_SYSTEM: dict = {}                      # every borrower quoted so far in this run (one run per process)
_SYSTEM_CACHE: dict = {}


def system_estimate(day) -> dict:
    """Breakeven of all borrowers' closed loans together on `day` (same window and formula as one borrower's)."""
    if day not in _SYSTEM_CACHE:
        _SYSTEM_CACHE.clear()
        _SYSTEM_CACHE[day] = estimate([loan for b in _SYSTEM.values() for loan in b.loans], day, minimum=1)
    return _SYSTEM_CACHE[day]


def premium(borrower, day, base_apr, lender=None, p_min=0.0, p_max=10.0) -> tuple[float, dict]:
    """Premium (APR points): the start premium until the borrower has SCR_BE_START_LOANS closed loans, then so that
    base + premium >= the borrower's breakeven (+ SCR_BE_OFFSET, default 0).  est gets "stage": start | breakeven | held."""
    def clip(v):
        return max(float(p_min), min(float(p_max), float(v)))

    _SYSTEM[borrower.name] = borrower
    est = dict(borrower_estimate(borrower, day, lender))
    start = _env_float("SCR_BE_START", 5.0)
    few = est["n_closed"] < int(_env_float("SCR_BE_START_LOANS", 30))
    if os.environ.get("SCR_BE_NONE", "start").strip().lower() == "system" and (few or est["n_used"] == 0):
        whole = system_estimate(day)
        if whole["all_lost"]:
            est["stage"] = "system"
            return float(p_max), est
        if whole["breakeven"] is not None:
            est["stage"] = "system"
            return clip(whole["breakeven"] + _env_float("SCR_BE_OFFSET", 0.0) - float(base_apr)), est
    if few:
        est["stage"] = "start"
        return clip(start), est
    pool = os.environ.get("SCR_BE_POOL", "all").strip().lower()
    key = (pool, id(lender) if pool == "own" and lender is not None else None)
    last = borrower.__dict__.setdefault("_be_last", {})
    if est["all_lost"]:
        last[key] = float("inf")
        est["stage"] = "breakeven"
    elif est["breakeven"] is not None:
        last[key] = est["breakeven"]
        est["stage"] = "breakeven"
    else:
        est["stage"] = "held"          # too few loans in the window: keep the last breakeven
    be = last.get(key)
    if be is None:
        est["stage"] = "start"
        return clip(start), est
    if be == float("inf"):
        return float(p_max), est
    return clip(be + _env_float("SCR_BE_OFFSET", 0.0) - float(base_apr)), est

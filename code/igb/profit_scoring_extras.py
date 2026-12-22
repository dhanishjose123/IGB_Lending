"""Profit-based outcomes for Bayesian, online-scorecard and GBM screens.

Reviewer comment 3: ETS scores a borrower by lender PROFIT, whereas Bayes / Scorecard / GBM score by DEFAULT.
This module makes the three default-based screens learn from lender profit. All three use the same payoff-
severity weight. Bayesian applies it to posterior evidence; scorecard applies it to the logistic-gradient
loss; GBM passes it as the training sample weight:

  rho_i             = financier profit / principal
  z_i               = 1 when rho_i > 0, otherwise 0
  w_i               = min(abs(rho_i), P) / M   (PAYOFF_WEIGHT_MODE = "running": M, P = running median and 95th percentile
                      of abs(rho) over all closed loans; "fixed": min(abs(rho_i) / reference return, maximum weight))
  bayes             s = (profitable prior + sum(w_i z_i)) / (prior strength + sum(w_i))
  scorecard_online  weighted logistic label = loss-making loan
  gbm               weighted boosted-tree label = loss-making loan

The RL screeners (rl, rl_smooth) already learn from lender profit (reward = loan profit / principal), so they
are unchanged. ETS and ProfitEMA are profit-based by construction.
Call install() AFTER extra_scoring.install(). Safe to call once per process.
"""
from __future__ import annotations

import numpy as np

import design_config as cfg
import egt_apr_simulation as sim
import extra_scoring as es

_LOSS = [None]        # label of the loan being closed right now (set by the outer wrapper)
_WEIGHT = [None]      # common payoff-severity weight for scorecard and GBM
_UNCAPPED = [None]    # ADDED 2026-11-04: the same weight WITHOUT the percentile cap (profit-margin weight, read by Bayes only)
_DONE = [False]


def _loan_lost_money(loan) -> bool:
    flag = getattr(loan, "_lost_money", None)
    if flag is None:
        flag = loan.summary()["fin_profit"] < 0.0
        loan._lost_money = flag
    return flag


def _closed_loss_counts(borrower) -> tuple[int, int]:
    closed = 0
    lost = 0
    for loan in borrower.loans:
        if loan.closed:
            closed += 1
            if _loan_lost_money(loan):
                lost += 1
    return closed, lost


def payoff_severity_weight(profit_ratio: float) -> float:
    """Convert absolute profit/loss relative to principal into capped evidence."""
    reference = cfg.BAYES_PAYOFF_REFERENCE_RETURN
    maximum = cfg.BAYES_PAYOFF_MAX_WEIGHT
    if reference <= 0.0:
        raise ValueError("BAYES_PAYOFF_REFERENCE_RETURN must be positive")
    if maximum <= 0.0:
        raise ValueError("BAYES_PAYOFF_MAX_WEIGHT must be positive")
    return min(abs(float(profit_ratio)) / reference, maximum)


def running_payoff_weight(borrower, profit_ratio: float) -> float:
    """Weight of a loan that is closing now (design_config.PAYOFF_WEIGHT_MODE).

    "running": min(|rho|, P) / M, with M = median and P = the PAYOFF_WEIGHT_CAP_PERCENTILE-th percentile of |rho| over all
    loans closed so far (all lenders). The scale is refreshed every PAYOFF_WEIGHT_REFRESH closes and does not include the
    loan itself; w = 1 until PAYOFF_WEIGHT_MIN_LOANS loans have closed. "fixed": the old reference return and cap.
    """
    _UNCAPPED[0] = None
    if getattr(cfg, "PAYOFF_WEIGHT_MODE", "fixed") != "running":
        return payoff_severity_weight(profit_ratio)
    book = borrower.__dict__.get("_rho_book") if borrower is not None else None
    if book is None:
        return payoff_severity_weight(profit_ratio)
    a = abs(float(profit_ratio))
    vals = book["vals"]
    weight = 1.0
    _UNCAPPED[0] = 1.0
    if len(vals) >= int(cfg.PAYOFF_WEIGHT_MIN_LOANS):
        if book["median"] is None or len(vals) - book["n_at"] >= int(cfg.PAYOFF_WEIGHT_REFRESH):
            arr = np.asarray(vals, dtype=float)
            book["median"] = float(np.median(arr))
            book["cap"] = float(np.percentile(arr, float(cfg.PAYOFF_WEIGHT_CAP_PERCENTILE)))
            book["n_at"] = len(vals)
        if book["median"] > 1e-9:
            weight = min(a, book["cap"]) / book["median"]
            _UNCAPPED[0] = a / book["median"]        # full profit margin relative to the typical |rho|, no cap
        else:
            weight = payoff_severity_weight(profit_ratio)
            _UNCAPPED[0] = weight
    vals.append(a)
    return weight


def _weighted_payoff_evidence(borrower, financier=None) -> tuple[float, float]:
    """Return total and profitable weighted evidence from shared closed loans."""
    total_weight = 0.0
    profitable_weight = 0.0
    closed = [loan for loan in borrower.loans if loan.closed]
    if financier is not None and financier.wholesaler_policy == "bayes_local":
        closed = [loan for loan in closed if loan.financier is financier]
    window = int(getattr(cfg, "SCREENING_HISTORY_WINDOW", 0))      # ADDED 2026-11-04: only the last N closed loans (by closing day)
    if window > 0 and len(closed) > window:
        closed = sorted(closed, key=lambda l: l.closed_day if l.closed_day is not None else l.due_day())[-window:]
    for loan in closed:
        principal = max(1.0, float(loan.principal))
        profit_ratio = float(loan.summary()["fin_profit"]) / principal
        weight = getattr(loan, "_bayes_weight", None)     # ADDED 2026-11-04: uncapped profit-margin weight (BAYES_MARGIN_WEIGHT)
        if weight is None:
            weight = getattr(loan, "_payoff_weight", None)     # fixed when the loan closed (running mode)
        if weight is None:
            weight = payoff_severity_weight(profit_ratio)
        total_weight += weight
        if profit_ratio > 0.0:
            profitable_weight += weight
    return total_weight, profitable_weight


def score_weighted_bayes_payoff(financier, borrower) -> float:
    """Weighted posterior mean of profitable lending, with a Beta(1,1) prior."""
    total_weight, profitable_weight = _weighted_payoff_evidence(borrower, financier)
    prior_profit, prior_loss = sim.PRETRAINED_PRIORS.get("bayes", (1.0, 1.0))      # Beta(1, 1), or the pre-trained prior
    return (prior_profit + profitable_weight) / (
        prior_loss + prior_profit + total_weight
    )


def install() -> None:
    if _DONE[0]:
        return
    _DONE[0] = True
    # Keep the count helper for diagnostics, but replace the scorer stored in
    # _SCORERS; replacing es.score_bayes alone would leave the old function
    # object in that dispatch table.
    es._closed_counts = _closed_loss_counts
    es.score_bayes = score_weighted_bayes_payoff
    es._SCORERS["bayes"] = score_weighted_bayes_payoff
    es._SCORERS["bayes_shared"] = score_weighted_bayes_payoff
    es._SCORERS["bayes_local"] = score_weighted_bayes_payoff

    orig_logit = es.OnlineLogit.update
    orig_gbm = es.OnlineGBM.update

    def logit_update(self, features, defaulted, sample_weight=1.0):
        label = _LOSS[0] if _LOSS[0] is not None else defaulted
        weight = _WEIGHT[0] if _WEIGHT[0] is not None else sample_weight
        return orig_logit(self, features, label, weight)

    def gbm_update(self, features, defaulted, sample_weight=1.0):
        label = _LOSS[0] if _LOSS[0] is not None else defaulted
        weight = _WEIGHT[0] if _WEIGHT[0] is not None else sample_weight
        return orig_gbm(self, features, label, weight)

    es.OnlineLogit.update = logit_update
    es.OnlineGBM.update = gbm_update

    orig_learn = sim.Financier.update_borrower_learning

    def update_borrower_learning(self, loan, summary, *args, **kwargs):
        _LOSS[0] = bool(summary["fin_profit"] < 0.0)
        _WEIGHT[0] = running_payoff_weight(loan.borrower, summary["fin_profit_pct"])
        loan.__dict__["_payoff_weight"] = _WEIGHT[0]       # capped weight (scorecard, GBM); a loan keeps the weight it had at close
        if getattr(cfg, "BAYES_MARGIN_WEIGHT", False) and _UNCAPPED[0] is not None:
            loan.__dict__["_bayes_weight"] = _UNCAPPED[0]     # Bayes weights by the full profit margin
        try:
            return orig_learn(self, loan, summary, *args, **kwargs)
        finally:
            _LOSS[0] = None
            _WEIGHT[0] = None

    sim.Financier.update_borrower_learning = update_borrower_learning

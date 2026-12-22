"""Frozen Random-Forest APR selector for the Stage 1 competition.

The model is trained before the market run.  This module only builds features
from information available before the current day and refreshes the predicted
APR at fixed intervals; it does not retrain during the simulation.
"""
from __future__ import annotations

import os

import joblib
import numpy as np

import adaptive_extras as ae
import egt_apr_simulation as sim

_INSTALLED = False


def _profit(loan) -> float:
    loss = max(0.0, loan.principal - loan.total_principal_paid)
    return float(loan.total_interest_paid + loan.total_penalty_paid - loss)


def _features(fin, day: int, window: int) -> dict[str, float]:
    start = day - window
    closed = [
        loan for loan in fin.loans
        if loan.closed_day is not None and start <= loan.closed_day < day
    ]
    issued = [loan for loan in fin.loans if start <= loan.start_day < day]
    open_loans = [loan for loan in fin.loans if loan.start_day < day and not loan.closed]
    history = [row for row in fin.history if start <= row["day"] < day]
    profits = [_profit(loan) for loan in closed]
    profitable = [p for p in profits if p > 0]
    defaulted = [loan for loan in closed if loan.is_default]
    default_losses = [max(0.0, loan.principal - loan.total_principal_paid) for loan in defaulted]
    return {
        "capital_M": float(fin.initial_capital) / 1e6,
        "util_now": float(fin.utilization),
        "util_avg": float(np.mean([row["utilization"] for row in history])) if history else float(fin.utilization),
        "avg_issued_rate": float(np.mean([loan.apr for loan in issued])) if issued else float(fin.base_apr),
        "avg_profit_loans": float(np.mean(profitable)) if profitable else 0.0,
        "avg_default_loss": float(np.mean(default_losses)) if default_losses else 0.0,
        "avg_profit_ratio": float(np.mean([p / loan.principal for loan, p in zip(closed, profits) if p > 0])) if any(p > 0 for p in profits) else 0.0,
        "avg_default_loss_ratio": float(np.mean([loss / loan.principal for loan, loss in zip(defaulted, default_losses) if loss > 0])) if any(loss > 0 for loss in default_losses) else 0.0,
        "avg_issued_loan": float(np.mean([loan.principal for loan in issued])) if issued else 0.0,
        "n_closed": float(len(closed)),
        "n_issued": float(len(issued)),
        "n_open": float(len(open_loans)),
        "open_principal_share": float(sum(loan.outstanding_principal for loan in open_loans)) / max(1.0, float(fin.initial_capital)),
        "avg_open_age": float(np.mean([day - loan.start_day for loan in open_loans])) if open_loans else 0.0,
    }


def install(model_path: str | None = None) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    model_path = model_path or os.environ["RF_RATE_MODEL_PATH"]
    warmup = int(os.environ.get("RF_RATE_WARMUP", "50"))
    refresh = int(os.environ.get("RF_RATE_REFRESH", "10"))
    window = int(os.environ.get("RF_RATE_WINDOW", "30"))
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = list(bundle["features"])
    candidates = tuple(float(rate) for rate in bundle.get("candidate_rates", model.classes_))
    original = sim.Financier.update_apr

    def update_apr(self, current_day, *args, **kwargs):
        result = original(self, current_day, *args, **kwargs)
        if self.apr_strategy.startswith("rf_ratepick_"):
            state = self.__dict__.setdefault("_rf_rate_state", {"bucket": -1, "rate": None})
            if current_day < warmup:
                rate = float(ae.RULE_LINEAR_TUNED[0]) + (float(ae.RULE_LINEAR_TUNED[1]) - float(ae.RULE_LINEAR_TUNED[0])) * sim.clamp(self.utilization, 0.0, 1.0)
            else:
                bucket = (int(current_day) - warmup) // max(1, refresh)
                if state["bucket"] != bucket:
                    state["bucket"] = bucket
                    row = _features(self, int(current_day), window)
                    vector = np.asarray([[row[name] for name in features]], dtype=float)
                    predicted = float(model.predict(vector)[0])
                    state["rate"] = min(candidates, key=lambda candidate: abs(candidate - predicted))
                rate = float(state["rate"])
            self.base_apr = sim.clamp(rate, self.min_offer_apr, self.max_offer_apr)
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
                self.history[-1]["apr_strategy"] = self.apr_strategy
                self.history[-1]["rf_model_refresh"] = int(current_day >= warmup and state["bucket"] >= 0)
        return result

    sim.Financier.update_apr = update_apr
    print(
        f"Random-Forest rate lender installed: {model_path}; warm-up {warmup}d, "
        f"refresh {refresh}d, trailing window {window}d, candidates {candidates}",
        flush=True,
    )

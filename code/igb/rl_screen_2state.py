"""RL screen with two states (ADDED 2026-10-31).

Used by Fin_RL_RLscreen (policy rl_smooth_shared). The state is the borrower's shared profit history:
  state 0 = profit  (portfolio profit ratio >= 0, also a borrower with no closed loans yet)
  state 1 = loss    (profit ratio < 0)
Each state has its own premium curves (design_config.BORROWER_SMOOTH_PROFIT_CURVES / _LOSS_CURVES).
Q is kept per (state, curve) under the integer key state*K + curve, K = max number of curves in a state, so the
existing update/export code works unchanged. Inside a state the borrower's profit ratio is normalised over that
state's own range: profit 0..high of BORROWER_SMOOTH_PROFIT_RANGE, loss low..0, and
premium = curve_high - (curve_high - curve_low) * normalised  (more profitable -> lower premium).
"""
from __future__ import annotations

import random

import design_config as cfg
import egt_apr_simulation as sim


def _curves():
    return (tuple(cfg.BORROWER_SMOOTH_PROFIT_CURVES), tuple(cfg.BORROWER_SMOOTH_LOSS_CURVES))


def _k():
    return max(len(c) for c in _curves())


def borrower_state(borrower) -> int:
    if not any(loan.closed for loan in borrower.loans):
        return 0
    return 1 if borrower.compute_portfolio_performance()["profit_pct"] < 0.0 else 0


def _keys_for(state: int):
    k = _k()
    return [state * k + c for c in range(len(_curves()[state]))]


def install() -> None:
    if getattr(sim.Financier, "_rl_screen_2state_installed", False):
        return
    original_choose = sim.Financier.choose_borrower_smooth_curve
    original_premium = sim.Financier.premium_from_smooth_curve

    def active(fin) -> bool:
        return bool(cfg.BORROWER_SMOOTH_2STATE) and getattr(fin, "_shared_history", False) \
            and fin.wholesaler_policy == "rl_smooth"

    def choose(self, borrower):
        if not active(self):
            return original_choose(self, borrower)
        if not self.borrower_smooth_q:
            self.borrower_smooth_q = {key: 0.0 for s in (0, 1) for key in _keys_for(s)}
        keys = _keys_for(borrower_state(borrower))
        if random.random() < self.effective_borrower_epsilon(borrower):
            return random.choice(keys)
        best = max(self.borrower_smooth_q.get(key, 0.0) for key in keys)
        best_keys = [key for key in keys if self.borrower_smooth_q.get(key, 0.0) == best]
        return self._apr_action_nearest_middle(best_keys)

    def premium(self, curve_idx, borrower):
        if not active(self):
            return original_premium(self, curve_idx, borrower)
        k = _k()
        state, c = divmod(int(curve_idx), k)
        low, high = _curves()[state][c]
        if not any(loan.closed for loan in borrower.loans):
            ratio = 0.0
        else:
            ratio = borrower.compute_portfolio_performance()["profit_pct"]
        lo_bound, hi_bound = cfg.BORROWER_SMOOTH_PROFIT_RANGE
        if state == 0:
            normalised = sim.clamp(ratio / max(1e-9, hi_bound), 0.0, 1.0)
        else:
            normalised = sim.clamp((ratio - lo_bound) / max(1e-9, -lo_bound), 0.0, 1.0)
        value = high - (high - low) * normalised
        return sim.clamp(value, self.borrower_min_risk_premium, self.borrower_max_risk_premium)

    sim.Financier.choose_borrower_smooth_curve = choose
    sim.Financier.premium_from_smooth_curve = premium
    sim.Financier._rl_screen_2state_installed = True

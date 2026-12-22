"""Contextual-bandit base-rate lender "Fin_LinUCB" (off unless install() is called; add it with --linucb).

It quotes the same APR curves as the Smooth RL lender (same arms), but picks the curve with LinUCB:
  context x = [1, utilisation, recent default rate, recent profit]
    recent default rate = share of defaults among the last RECENT_N closed loans of THIS lender
    recent profit       = mean realised reward of those loans, scaled and clipped to [-1, 1]
  per arm: ridge estimate theta = A^-1 b of the loan's realised reward given x,
  pick the arm with the highest  theta.x + ALPHA * sqrt(x' A^-1 x)   (optimism under uncertainty).
It learns ONLY from this lender's own loans, ONE update per loan, when the loan closes (realised reward, same
reward as Smooth RL: interest + penalty - default loss multiplier x default, normalised). No planning over time.
Everything else (wholesalers, defaults, other lenders) is unchanged. Without install() nothing changes.
"""
from __future__ import annotations
import inspect
import os
import random

import numpy as np

import egt_apr_simulation as sim

ALPHA = 0.25          # exploration strength
RIDGE = 1.0           # prior strength (A starts as RIDGE * identity)
RECENT_N = 20         # closed loans used for the "recent" features
REWARD_SCALE = 40.0   # realised rewards are small (about -0.07 .. +0.01); scaled and clipped to [-1, 1]
PROFIT_SCALE = 10.0
CAP_CTX = os.environ.get("LINUCB_CTX", "") == "cap"   # context = [1, utilisation, capital state] only
CAP_SCALE = 0.04      # capital state = (capital - initial) / initial / 0.04, clipped to [-1, 1]  (-1 = down 4% or more)
D = 3 if CAP_CTX else 4
COUNTS: dict[str, dict[int, int]] = {}
_ORIG = {}


def _is_lin(fin) -> bool:
    return (
        getattr(fin, "apr_strategy", "") == "linucb_contextual"
        or str(getattr(fin, "name", "")).startswith("Fin_LinUCB")
    )


def _recent(fin):
    seen, d, p = 0, 0.0, 0.0
    scanned = 0
    for loan in reversed(fin.loans):
        scanned += 1
        if loan.closed:
            d += 1.0 if loan.is_default else 0.0
            p += float(getattr(loan, "realized_apr_rl_reward", 0.0) or 0.0)
            seen += 1
            if seen >= RECENT_N:
                break
        if scanned > 400:
            break
    if seen == 0:
        return 0.0, 0.0
    return d / seen, max(-1.0, min(1.0, PROFIT_SCALE * (p / seen)))


def _state(fin, n_arms):
    s = fin.__dict__.setdefault("_lin", None)
    if s is None or s["n"] != n_arms:
        s = {"n": n_arms, "A": [RIDGE * np.eye(D) for _ in range(n_arms)], "b": [np.zeros(D) for _ in range(n_arms)]}
        fin.__dict__["_lin"] = s
    return s


def install() -> None:
    if _ORIG:
        return
    _ORIG["choose"] = sim.Financier.choose_pure_rl_smooth_curve
    _ORIG["update"] = sim.Financier.update_pure_rl_smooth_q_value
    _ORIG["issue"] = sim.Financier.issue_loan

    def choose(self, current_day: int) -> int:
        if not _is_lin(self):
            return _ORIG["choose"](self, current_day)
        n = len(self.pure_rl_smooth_curves)
        st = _state(self, n)
        dr, pr = _recent(self)
        u = float(getattr(self, "utilization", 0.0))
        if CAP_CTX:
            rel = (float(self.capital) - float(self.initial_capital)) / max(1.0, float(self.initial_capital))
            x = np.array([1.0, u, max(-1.0, min(1.0, rel / CAP_SCALE))])
        else:
            x = np.array([1.0, u, dr, pr])
        best, best_val = 0, -1e18
        for a in range(n):
            Ainv = np.linalg.inv(st["A"][a])
            theta = Ainv @ st["b"][a]
            val = float(theta @ x + ALPHA * np.sqrt(max(0.0, x @ Ainv @ x))) + random.random() * 1e-9
            if val > best_val:
                best, best_val = a, val
        self.__dict__["_lin_last"] = (x, best)
        COUNTS.setdefault(self.name, {})
        COUNTS[self.name][best] = COUNTS[self.name].get(best, 0) + 1
        return best

    def issue_loan(self, *args, **kwargs):
        loan = _ORIG["issue"](self, *args, **kwargs)
        if _is_lin(self) and loan is not None:
            loan._lin = self.__dict__.get("_lin_last")
        return loan

    def update(self, curve_idx, reward, **kwargs):
        if not _is_lin(self):
            return _ORIG["update"](self, curve_idx, reward, **kwargs)
        phase = kwargs.get("reward_phase")
        if phase != "close" or curve_idx is None:
            return None                      # the bandit learns only from realised outcomes
        day = kwargs.get("current_day")
        if day is not None and self.apr_training_end_day is not None and day > self.apr_training_end_day:
            return None
        loan = inspect.currentframe().f_back.f_locals.get("loan")
        ctx = getattr(loan, "_lin", None)
        if ctx is None:
            return None
        x, arm = ctx
        st = _state(self, len(self.pure_rl_smooth_curves))
        r = max(-1.0, min(1.0, REWARD_SCALE * reward))
        st["A"][arm] += np.outer(x, x)
        st["b"][arm] += r * x
        self.latest_apr_rl_reward = reward
        n = self.pure_rl_smooth_visit_counts.get(arm, 0) + 1
        self.pure_rl_smooth_visit_counts[arm] = n
        old = self.pure_rl_smooth_q.get(arm, 0.0)
        self.pure_rl_smooth_q[arm] = old + (reward - old) / n      # running mean, for the reports only
        self.apr_q_update_count += 1
        return None

    sim.Financier.choose_pure_rl_smooth_curve = choose
    sim.Financier.update_pure_rl_smooth_q_value = update
    sim.Financier.issue_loan = issue_loan

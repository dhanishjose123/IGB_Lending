"""Premium bandit (user, 2026-12-09): LinUCB that adds a per-borrower premium to the lender's base rate (UTS-2).

Own-lender data only.  Learns only from loans the borrower actually took (declined requests are never used).
Context (computed from the lender's own closed loans with that borrower, before the quote):
    1 (intercept), profitability (profit / principal), log(1 + closed loans), default probability estimate (shrunk to the
    market default rate with k pseudo-loans), no-history flag.
Reward at loan close: annualised profit per unit principal = fin_profit_pct * 365 / tenor_days, clipped to [-1, 1].
Policy name in the simulator: "linucb_premium" (egt_apr_simulation.py: screen_borrower and update_borrower_learning).

Environment variables (read when a bandit is created):
    PREM_ACTIONS  comma list of premiums, default 0..10 in 1-point steps
    PREM_ALPHA    exploration weight, default 0.5
    PREM_LAMBDA   ridge strength, default 1.0
    PREM_K        shrinkage pseudo-loans for the default estimate, default 5
    PREM_WEIGHTS  path of a JSON file: weights are loaded from it at start (if it exists) and saved to it every 25
                  updates and at exit (used by run_premium_train.ps1 to carry weights from one 1000-day epoch to the next)
"""
from __future__ import annotations

import atexit
import json
import math
import os
import random

import numpy as np

FEATURE_NAMES = ("intercept", "profitability", "log_loans", "default_prob", "no_history")
D = len(FEATURE_NAMES)
REWARD_CLIP = 1.0


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def default_actions() -> tuple[float, ...]:
    raw = os.environ.get("PREM_ACTIONS", "0,1,2,3,4,5,6,7,8,9,10")
    return tuple(float(x) for x in raw.split(",") if x.strip())


def market_default_rate(borrower_stats: dict) -> float:
    closed = sum(s.get("closed", 0.0) for s in borrower_stats.values())
    defaults = sum(s.get("defaults", 0.0) for s in borrower_stats.values())
    return defaults / closed if closed > 0 else 0.0


def build_features(stats: dict | None, market_rate: float, k: float | None = None) -> np.ndarray:
    """Context vector from the lender's own closed loans with this borrower (taken loans only)."""
    k = _env_float("PREM_K", 5.0) if k is None else k
    closed = float(stats.get("closed", 0.0)) if stats else 0.0
    if closed <= 0:
        return np.array([1.0, 0.0, 0.0, market_rate * 10.0, 1.0])
    principal = max(1e-9, float(stats.get("principal", 0.0)))
    profitability = max(-1.0, min(1.0, float(stats.get("profit", 0.0)) / principal))
    defaults = float(stats.get("defaults", 0.0))
    pd_hat = (defaults + k * market_rate) / (closed + k)
    return np.array([
        1.0,
        profitability,
        math.log1p(closed) / math.log(51.0),   # about 1 at 50 loans
        pd_hat * 10.0,                          # 0.1 -> 1.0
        0.0,
    ])


def annualised_reward(fin_profit_pct: float, tenor_days: int) -> float:
    r = float(fin_profit_pct) * 365.0 / max(1, int(tenor_days))
    return max(-REWARD_CLIP, min(REWARD_CLIP, r))


_LIVE = []


def _save_all():
    for b in _LIVE:
        try:
            b.save()
        except OSError:
            pass


def _register_exit(bandit):
    if not _LIVE:
        atexit.register(_save_all)
    _LIVE.append(bandit)


class PremiumLinUCB:
    """Disjoint LinUCB: one ridge regression per premium action."""

    def __init__(self, actions=None, alpha=None, lam=None, d=D, path=None):
        self.actions = tuple(actions) if actions is not None else default_actions()
        self.alpha = _env_float("PREM_ALPHA", 0.5) if alpha is None else alpha
        lam = _env_float("PREM_LAMBDA", 1.0) if lam is None else lam
        self.d = d
        self.A = {a: lam * np.eye(d) for a in self.actions}
        self.b = {a: np.zeros(d) for a in self.actions}
        self.n = {a: 0 for a in self.actions}
        self.updates = 0
        self.path = path if path is not None else (os.environ.get("PREM_WEIGHTS") or None)
        if self.path:
            self.load(self.path)
            _register_exit(self)

    def save(self, path=None):
        path = path or self.path
        if not path:
            return
        data = {
            "actions": list(self.actions),
            "updates": self.updates,
            "A": {str(a): self.A[a].tolist() for a in self.actions},
            "b": {str(a): self.b[a].tolist() for a in self.actions},
            "n": {str(a): self.n[a] for a in self.actions},
        }
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)

    def load(self, path) -> bool:
        if not os.path.exists(path):
            return False
        with open(path) as fh:
            data = json.load(fh)
        for a in self.actions:
            key = str(a)
            if key in data["A"]:
                self.A[a] = np.array(data["A"][key])
                self.b[a] = np.array(data["b"][key])
                self.n[a] = int(data["n"][key])
        self.updates = int(data.get("updates", 0))
        return True

    def scores(self, x: np.ndarray) -> dict[float, float]:
        out = {}
        for a in self.actions:
            Ainv = np.linalg.inv(self.A[a])
            theta = Ainv @ self.b[a]
            out[a] = float(theta @ x + self.alpha * math.sqrt(max(0.0, float(x @ Ainv @ x))))
        return out

    def choose(self, x: np.ndarray) -> float:
        s = self.scores(x)
        best = max(s.values())
        return random.choice([a for a in self.actions if s[a] >= best - 1e-12])

    def update(self, x: np.ndarray, action: float, reward: float) -> None:
        reward = max(-REWARD_CLIP, min(REWARD_CLIP, float(reward)))
        self.A[action] = self.A[action] + np.outer(x, x)
        self.b[action] = self.b[action] + reward * x
        self.n[action] += 1
        self.updates += 1
        if self.path and self.updates % 25 == 0:
            self.save()

    def theta(self, action: float) -> np.ndarray:
        return np.linalg.inv(self.A[action]) @ self.b[action]

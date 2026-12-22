"""Utilisation- and loss-aware contextual Thompson APR lender.

Off unless ``install()`` is called. The lender uses the same APR curves as
Smooth RL, but maintains an independent Gaussian reward posterior for each of
nine contexts (3 utilisation states x 3 capital-performance states) and each
curve. It learns once from a realised loan reward at closure. A lost quotation
or borrower decline contributes the configured no-loan reward, normally zero.

This is a contextual bandit baseline, not full reinforcement learning: it does
not bootstrap from a next-state value.
"""
from __future__ import annotations

import hashlib
import math
import random

import design_config as cfg
import egt_apr_simulation as sim

UTILIZATION_CUTS = tuple(cfg.THOMPSON_UTILIZATION_CUTS)
HEAVY_LOSS_FRACTION = float(cfg.THOMPSON_HEAVY_LOSS_FRACTION)
PRIOR_MEAN = float(cfg.THOMPSON_PRIOR_MEAN)
PRIOR_WEIGHT = float(cfg.THOMPSON_PRIOR_WEIGHT)
REWARD_STD = float(cfg.THOMPSON_REWARD_STD)
NO_LOAN_REWARD = float(cfg.THOMPSON_NO_LOAN_REWARD)

_ORIG: dict[str, object] = {}
COUNTS: dict[tuple[str, int, int], int] = {}


def _is_thompson(fin) -> bool:
    return (
        getattr(fin, "apr_strategy", "") == "thompson_contextual"
        or str(getattr(fin, "name", "")).startswith("Fin_RL_Thompson")
    )


def utilization_state(utilization: float) -> int:
    u = max(0.0, min(1.0, float(utilization)))
    return sum(1 for cut in UTILIZATION_CUTS if u >= cut)


def loss_state(fin) -> int:
    initial = max(1.0, float(fin.initial_capital))
    relative_profit = (float(fin.capital) - initial) / initial
    if relative_profit >= 0.0:
        return 0
    if relative_profit >= -HEAVY_LOSS_FRACTION:
        return 1
    return 2


def context_state(fin) -> int:
    """0..8: utilisation state x 3 plus capital-performance state."""
    return utilization_state(getattr(fin, "utilization", 0.0)) * 3 + loss_state(fin)


def _posterior_store(fin, n_arms: int):
    store = fin.__dict__.setdefault("_thompson", {})
    for state in range(9):
        store.setdefault(state, {
            "count": [0] * n_arms,
            "sum": [0.0] * n_arms,
        })
    return store


def posterior_parameters(fin, state: int, arm: int, n_arms: int):
    data = _posterior_store(fin, n_arms)[state]
    n = data["count"][arm]
    total = data["sum"][arm]
    weight = PRIOR_WEIGHT + n
    mean = (PRIOR_WEIGHT * PRIOR_MEAN + total) / weight
    sd = REWARD_STD / math.sqrt(weight)
    return mean, sd


def _record(fin, state: int, arm: int, reward: float, n_arms: int) -> None:
    reward = max(-1.0, min(1.0, float(reward)))
    data = _posterior_store(fin, n_arms)[state]
    data["count"][arm] += 1
    data["sum"][arm] += reward
    key = state * n_arms + arm
    n = data["count"][arm]
    fin.pure_rl_smooth_visit_counts[key] = n
    fin.pure_rl_smooth_q[key] = (PRIOR_WEIGHT * PRIOR_MEAN + data["sum"][arm]) / (PRIOR_WEIGHT + n)
    fin.latest_apr_rl_reward = reward
    fin.apr_q_update_count += 1
    COUNTS[(fin.name, state, arm)] = COUNTS.get((fin.name, state, arm), 0) + 1


def _rng(fin) -> random.Random:
    """Return a private reproducible sampler without changing market randomness."""
    rng = fin.__dict__.get("_thompson_rng")
    if rng is None:
        material = f"{getattr(fin, '_simulation_seed', 0)}|{fin.name}|thompson-v1"
        seed = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        fin.__dict__["_thompson_rng"] = rng
    return rng


def install() -> None:
    if _ORIG:
        return
    _ORIG["choose"] = sim.Financier.choose_pure_rl_smooth_curve
    _ORIG["apr"] = sim.Financier.apr_from_smooth_curve
    _ORIG["update"] = sim.Financier.update_pure_rl_smooth_q_value
    _ORIG["issue"] = sim.Financier.issue_loan

    def choose(self, current_day: int) -> int:
        if not _is_thompson(self):
            return _ORIG["choose"](self, current_day)
        n_arms = len(self.pure_rl_smooth_curves)
        state = context_state(self)
        rng = _rng(self)
        samples = []
        for arm in range(n_arms):
            mean, sd = posterior_parameters(self, state, arm, n_arms)
            samples.append(rng.gauss(mean, sd))
        arm = max(range(n_arms), key=lambda candidate: samples[candidate])
        key = state * n_arms + arm
        self.__dict__["_thompson_last"] = (state, arm, key)
        return key

    def apr_from_curve(self, curve_idx: int, utilization: float) -> float:
        if not _is_thompson(self):
            return _ORIG["apr"](self, curve_idx, utilization)
        n_arms = len(self.pure_rl_smooth_curves)
        arm = int(curve_idx) % n_arms
        low, high = self.pure_rl_smooth_curves[arm]
        u = max(0.0, min(1.0, float(utilization)))
        return min(self.max_apr, max(self.min_apr, low + (high - low) * u))

    def issue_loan(self, *args, **kwargs):
        loan = _ORIG["issue"](self, *args, **kwargs)
        if _is_thompson(self) and loan is not None:
            loan._thompson_context = self.__dict__.get("_thompson_last")
            loan.projected_apr_rl_reward = 0.0
        return loan

    def update(self, curve_idx, reward, **kwargs):
        if not _is_thompson(self):
            return _ORIG["update"](self, curve_idx, reward, **kwargs)
        if curve_idx is None:
            return None
        phase = kwargs.get("reward_phase")
        day = kwargs.get("current_day")
        if day is not None and self.apr_training_end_day is not None and day > self.apr_training_end_day:
            return None
        n_arms = len(self.pure_rl_smooth_curves)
        if phase == "issue":
            return None
        if phase == "close":
            loan = kwargs.get("loan_context")
            saved = getattr(loan, "_thompson_context", None)
            if saved is None:
                return None
            state, arm, _ = saved
            _record(self, state, arm, reward, n_arms)
            return None
        # Core simulation calls this path for a lost bid or borrower decline.
        state, arm, _ = self.__dict__.get(
            "_thompson_last",
            (context_state(self), int(curve_idx) % n_arms, int(curve_idx)),
        )
        _record(self, state, arm, NO_LOAN_REWARD, n_arms)
        return None

    sim.Financier.choose_pure_rl_smooth_curve = choose
    sim.Financier.apr_from_smooth_curve = apr_from_curve
    sim.Financier.update_pure_rl_smooth_q_value = update
    sim.Financier.issue_loan = issue_loan


def uninstall() -> None:
    if not _ORIG:
        return
    sim.Financier.choose_pure_rl_smooth_curve = _ORIG["choose"]
    sim.Financier.apr_from_smooth_curve = _ORIG["apr"]
    sim.Financier.update_pure_rl_smooth_q_value = _ORIG["update"]
    sim.Financier.issue_loan = _ORIG["issue"]
    _ORIG.clear()

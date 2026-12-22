"""Ablation of the RL base-rate learner's reward (off unless install() is called).

The RL base-APR learner updates the Q-value of the (state, action) used for a loan twice:
    at issue  - with a PROJECTED reward: contractual interest, assuming full repayment
    at close  - with the REALISED reward: interest + penalty paid - unrecovered principal
Variants:
    "A"  both updates (the simulator's design; install("A") changes nothing)
    "B"  realised reward at close only (the issue-time update is skipped)
    "C"  projected reward at issue only (the close-time update is skipped)
    "D"  realised reward at close only, applied twice. This matches the two
         update-count increments of A while withholding projected information.
    "E"  A with a bias-corrected projected reward: projected interest is multiplied by
         PROJECTION_FACTOR before normalising. The projected interest assumes the full principal
         is outstanding for the whole tenor, but instalments repay principal from day 1, so a loan
         repaid on schedule collects only about 42% of it (38-45% for APR 6-12%, tenor 200-300 d,
         margin 0.20, repayment horizon 0.90-1.02 x tenor). E tests whether that optimism matters.
    "F"  projected and realised rewards are both applied at closure. This
         preserves A's reward content and update count while removing early feedback.
The patch covers both base-rate learners used in this project: the discrete
``pure_rl`` table and the selected ``pure_rl_smooth`` curve learner. Only the
Q-value update is skipped (B, C), count-matched (D), rescaled (E), or delayed (F).
Everything else is unchanged:
the quoted APR, the learner's state/curve choice, its exploration, and the
recorded latest reward.
    "G"  E's reward content (scaled projected at issue + realised at close), but the closure
         update REPLACES that loan's own issue-time contribution in place instead of restoring
         the Q-value saved before issue. Because the update Q <- (1-a)Q + a*x is linear, the
         contribution of the issue-time reward p to the current Q is a*(1-a)^k*p, where k is the
         number of Q updates on that curve after the loan's issue update. Closure adds
         a*(1-a)^k*(r - p). Updates made by other loans while this one was open are kept
         exactly, so the result does not depend on closure order (see test_reward_overlap.py).
         G is implemented for the ``pure_rl_smooth`` learner and, since 2026-10-29, for the discrete
         ``pure_rl`` learner (Q keyed by (state, action)).
Without install() nothing changes.
"""
from __future__ import annotations

import os

import design_config as cfg
import egt_apr_simulation as sim

# The originals are captured when install() is called, not at import, so that other run-time
# patches (e.g. extra_scoring.install(), which also wraps issue_loan) are kept. Call install()
# AFTER extra_scoring.install().
_ORIG_UPDATE = None
_ORIG_SMOOTH_UPDATE = None
_ORIG_ISSUE = None
VARIANTS = {"A": "projected at issue + realised at close",
            "B": "realised at close only",
            "C": "projected at issue only",
            "D": "realised at close only, applied twice (update-count control)",
            "E": "bias-corrected projected at issue + realised at close"}
VARIANTS["F"] = "projected + realised, both applied at close (timing control)"
VARIANTS["J"] = "H plus a SMALL projected reward at issue: the projected reward is scaled by PROJ_SCALE (env, default 0.1) so it is small next to the realised reward at close; nothing for lost bids"
ISSUE_REWARD = float(os.environ.get("WIN_BONUS", str(getattr(cfg, "APR_ISSUE_REWARD", 0.0001))))
VARIANTS["I"] = f"fixed issue-time reward {ISSUE_REWARD:g} when a loan is won; realised reward at close; nothing for lost bids"
VARIANTS["H"] = "realised reward at close only; plain update of the current Q (no issue-time reward, no zero reward for lost bids or declines)"
VARIANTS["G"] = "scaled projected at issue + realised at close, closure replaces the loan's own issue-time contribution in place (keeps other loans' updates)"
PROJECTION_FACTOR = getattr(cfg, "PROJECTION_FACTOR", 0.49)   # mean collected / projected interest for loans repaid on schedule


def _rescale(reward: float, factor: float) -> float:
    """Undo z/(1+|z|), scale z, re-apply (rewards here are in [-1, 1])."""
    r = max(-0.999999, min(0.999999, reward))
    z = r / (1.0 - abs(r))
    z *= factor
    return max(-1.0, min(1.0, z / (1.0 + abs(z))))
def closure_correction(q_now: float, alpha: float, k: int, projected: float, realised: float) -> float:
    """Replace one loan's issue-time reward by its realised reward, in place.

    The issue update contributed alpha*projected to Q. After k further updates (each multiplying
    older contributions by 1-alpha) that contribution is alpha*(1-alpha)**k*projected. Swapping the
    observation for ``realised`` changes the current Q by alpha*(1-alpha)**k*(realised-projected);
    every other loan's contribution is untouched.
    """
    return q_now + alpha * (1.0 - alpha) ** k * (realised - projected)


COUNTS = {
    "issue_applied": 0,
    "issue_skipped": 0,
    "close_applied": 0,
    "close_skipped": 0,
    "neutral_applied": 0,
}


def install(variant: str) -> None:
    variant = variant.upper()
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
    global _ORIG_UPDATE, _ORIG_SMOOTH_UPDATE, _ORIG_ISSUE
    if _ORIG_ISSUE is not None:
        uninstall()
    _ORIG_UPDATE = sim.Financier.update_pure_rl_q_value
    _ORIG_SMOOTH_UPDATE = sim.Financier.update_pure_rl_smooth_q_value
    _ORIG_ISSUE = sim.Financier.issue_loan
    sim.Financier._reward_variant = variant

    def issue_loan(self, *args, **kwargs):
        self._in_issue = True
        self._g_pending = None
        try:
            loan = _ORIG_ISSUE(self, *args, **kwargs)
            if variant == "G":
                loan._g_issue = self._g_pending      # (curve, decay count after issue update, reward used) or None
            if variant == "I" and (
                self.apr_strategy in sim.PURE_RL_STRATEGIES
                or self.apr_strategy == "pure_rl_smooth"
            ):
                loan.projected_apr_rl_reward = ISSUE_REWARD
            return loan
        finally:
            self._in_issue = False
            self._g_pending = None

    def update_pure_rl_q_value(self, state, action, reward, **kwargs):
        phase = kwargs.pop("reward_phase", None)
        if phase is None:
            phase = "issue" if getattr(self, "_in_issue", False) else "neutral"
        skip = (variant in ("B", "D", "F") and phase == "issue") or (variant == "C" and phase == "close")
        if state is None or action is None:
            return _ORIG_UPDATE(self, state, action, reward, **kwargs)
        if variant == "J":
            if phase == "close":
                COUNTS["close_applied"] += 1
                return _ORIG_UPDATE(self, state, action, reward, **{**kwargs, "baseline_override": None})
            if phase == "issue":
                COUNTS["issue_applied"] += 1
                return _ORIG_UPDATE(self, state, action, _rescale(reward, float(os.environ.get("PROJ_SCALE", "0.1"))),
                                    **{**kwargs, "baseline_override": None})
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] = COUNTS.get(f"{phase}_skipped", 0) + 1
            return None
        if variant == "I":
            if phase == "close":
                COUNTS["close_applied"] += 1
                return _ORIG_UPDATE(self, state, action, reward, **{**kwargs, "baseline_override": None})
            if phase == "issue":
                COUNTS["issue_applied"] += 1
                return _ORIG_UPDATE(self, state, action, ISSUE_REWARD,
                                    **{**kwargs, "baseline_override": None})
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] = COUNTS.get(f"{phase}_skipped", 0) + 1
            return None
        if variant == "H":
            if phase == "close":
                COUNTS["close_applied"] += 1
                return _ORIG_UPDATE(self, state, action, reward, **{**kwargs, "baseline_override": None})
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] = COUNTS.get(f"{phase}_skipped", 0) + 1
            return None
        if variant == "G":
            return _g_discrete_update(self, state, action, reward, phase, kwargs)
        if skip:
            self.latest_apr_rl_reward = reward      # keep the side effect, skip the Q update
            COUNTS[f"{phase}_skipped"] += 1
            return None
        if variant == "E" and phase == "issue":
            reward = _rescale(reward, PROJECTION_FACTOR)
        if variant in ("D", "F") and phase == "close":
            first_reward = reward
            if variant == "F":
                import inspect
                loan = inspect.currentframe().f_back.f_locals.get("loan")
                first_reward = getattr(loan, "projected_apr_rl_reward", None)
                if first_reward is None:
                    raise RuntimeError("variant F: closure call did not expose the loan's projected reward")
            COUNTS["close_applied"] += 2
            _ORIG_UPDATE(self, state, action, first_reward, **kwargs)
            return _ORIG_UPDATE(self, state, action, reward, **kwargs)
        COUNTS[f"{phase}_applied"] += 1
        return _ORIG_UPDATE(self, state, action, reward, **kwargs)

    def update_pure_rl_smooth_q_value(self, curve_idx, reward, **kwargs):
        phase = kwargs.pop("reward_phase", None)
        if phase is None:
            phase = "issue" if getattr(self, "_in_issue", False) else "neutral"
        skip = (variant in ("B", "D", "F") and phase == "issue") or (variant == "C" and phase == "close")
        if curve_idx is None:
            return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **kwargs)
        if variant == "J":
            if phase == "close":
                COUNTS["close_applied"] += 1
                return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **{**kwargs, "baseline_override": None})
            if phase == "issue":
                COUNTS["issue_applied"] += 1
                return _ORIG_SMOOTH_UPDATE(self, curve_idx, _rescale(reward, float(os.environ.get("PROJ_SCALE", "0.1"))),
                                           **{**kwargs, "baseline_override": None})
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] = COUNTS.get(f"{phase}_skipped", 0) + 1
            return None
        if variant == "I":
            if phase == "close":
                COUNTS["close_applied"] += 1
                return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **{**kwargs, "baseline_override": None})
            if phase == "issue":
                COUNTS["issue_applied"] += 1
                return _ORIG_SMOOTH_UPDATE(self, curve_idx, ISSUE_REWARD,
                                           **{**kwargs, "baseline_override": None})
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] = COUNTS.get(f"{phase}_skipped", 0) + 1
            return None
        if variant == "H":
            if phase == "close":
                COUNTS["close_applied"] += 1
                return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **{**kwargs, "baseline_override": None})
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] = COUNTS.get(f"{phase}_skipped", 0) + 1
            return None
        if variant == "G":
            return _g_smooth_update(self, curve_idx, reward, phase, kwargs)
        if skip:
            self.latest_apr_rl_reward = reward
            COUNTS[f"{phase}_skipped"] += 1
            return None
        if variant == "E" and phase == "issue":
            reward = _rescale(reward, PROJECTION_FACTOR)
        if variant in ("D", "F") and phase == "close":
            first_reward = reward
            if variant == "F":
                import inspect
                loan = inspect.currentframe().f_back.f_locals.get("loan")
                first_reward = getattr(loan, "projected_apr_rl_reward", None)
                if first_reward is None:
                    raise RuntimeError("variant F: closure call did not expose the loan's projected reward")
            COUNTS["close_applied"] += 2
            _ORIG_SMOOTH_UPDATE(self, curve_idx, first_reward, **kwargs)
            return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **kwargs)
        COUNTS[f"{phase}_applied"] += 1
        return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **kwargs)

    def _g_smooth_update(self, curve_idx, reward, phase, kwargs):
        decay = self.__dict__.setdefault("_g_decay", {})   # per-curve count of updates that shrank older contributions
        if phase != "close":
            used = _rescale(reward, PROJECTION_FACTOR) if phase == "issue" else reward
            kwargs = {**kwargs, "baseline_override": None}
            before = self.pure_rl_smooth_visit_counts.get(curve_idx, 0)
            _ORIG_SMOOTH_UPDATE(self, curve_idx, used, **kwargs)
            applied = self.pure_rl_smooth_visit_counts.get(curve_idx, 0) > before
            if applied:
                decay[curve_idx] = decay.get(curve_idx, 0) + 1
            if phase == "issue":
                self._g_pending = (curve_idx, decay.get(curve_idx, 0), used) if applied else None
            COUNTS[f"{phase}_applied"] += 1
            return None
        import inspect
        loan = inspect.currentframe().f_back.f_back.f_locals.get("loan")
        pend = getattr(loan, "_g_issue", None)
        kwargs = {**kwargs, "baseline_override": None}
        if pend is None or pend[0] != curve_idx:
            COUNTS["close_applied"] += 1
            return _ORIG_SMOOTH_UPDATE(self, curve_idx, reward, **kwargs)   # no issue update to replace
        day = kwargs.get("current_day")
        if day is not None and self.apr_training_end_day is not None and day > self.apr_training_end_day:
            return None
        if self.apr_freeze_after_updates is not None and self.apr_q_update_count >= self.apr_freeze_after_updates:
            return None
        _, n_issue, used = pend
        k = decay.get(curve_idx, 0) - n_issue
        self.latest_apr_rl_reward = reward
        self.pure_rl_smooth_q[curve_idx] = closure_correction(
            self.pure_rl_smooth_q[curve_idx], self.apr_alpha, k, used, reward)
        self.pure_rl_smooth_visit_counts[curve_idx] = self.pure_rl_smooth_visit_counts.get(curve_idx, 0) + 1
        self.apr_q_update_count += 1            # closure still counts as a valid update for the exploration schedule
        if (self.apr_freeze_after_updates is not None
                and self.apr_q_update_count >= self.apr_freeze_after_updates
                and self.apr_training_complete_day is None and day is not None):
            self.apr_training_complete_day = int(day)
        COUNTS["close_applied"] += 1
        return None

    def _g_discrete_update(self, state, action, reward, phase, kwargs):
        """Variant G for the discrete pure_rl learner (Q keyed by (state, action)); same logic as _g_smooth_update."""
        key = (state, action)
        decay = self.__dict__.setdefault("_g_decay_discrete", {})
        if phase != "close":
            used = _rescale(reward, PROJECTION_FACTOR) if phase == "issue" else reward
            kwargs = {**kwargs, "baseline_override": None}
            before = self.apr_q_update_count
            _ORIG_UPDATE(self, state, action, used, **kwargs)
            applied = self.apr_q_update_count > before
            if applied:
                decay[key] = decay.get(key, 0) + 1
            if phase == "issue":
                self._g_pending = (key, decay.get(key, 0), used) if applied else None
            COUNTS[f"{phase}_applied"] += 1
            return None
        import inspect
        loan = inspect.currentframe().f_back.f_back.f_locals.get("loan")
        pend = getattr(loan, "_g_issue", None)
        kwargs = {**kwargs, "baseline_override": None}
        if pend is None or pend[0] != key:
            COUNTS["close_applied"] += 1
            return _ORIG_UPDATE(self, state, action, reward, **kwargs)     # no issue update to replace
        day = kwargs.get("current_day")
        if day is not None and self.apr_training_end_day is not None and day > self.apr_training_end_day:
            return None
        if self.apr_freeze_after_updates is not None and self.apr_q_update_count >= self.apr_freeze_after_updates:
            return None
        _, n_issue, used = pend
        k = decay.get(key, 0) - n_issue
        self.latest_apr_rl_reward = reward
        actions = self.pure_rl_q.setdefault(state, self.pure_rl_actions(state))
        actions[action] = closure_correction(actions.get(action, 0.0), self.apr_alpha, k, used, reward)
        counts = self.pure_rl_visit_counts.setdefault(
            state, {candidate: 0 for candidate in self.actions_for_state(state)})
        counts[action] = counts.get(action, 0) + 1
        self.apr_q_update_count += 1
        if (self.apr_freeze_after_updates is not None
                and self.apr_q_update_count >= self.apr_freeze_after_updates
                and self.apr_training_complete_day is None and day is not None):
            self.apr_training_complete_day = int(day)
        COUNTS["close_applied"] += 1
        return None

    sim.Financier.issue_loan = issue_loan
    sim.Financier.update_pure_rl_q_value = update_pure_rl_q_value
    sim.Financier.update_pure_rl_smooth_q_value = update_pure_rl_smooth_q_value


def uninstall() -> None:
    global _ORIG_UPDATE, _ORIG_SMOOTH_UPDATE, _ORIG_ISSUE
    if _ORIG_ISSUE is None:
        return
    sim.Financier.issue_loan = _ORIG_ISSUE
    sim.Financier.update_pure_rl_q_value = _ORIG_UPDATE
    sim.Financier.update_pure_rl_smooth_q_value = _ORIG_SMOOTH_UPDATE
    _ORIG_UPDATE = _ORIG_SMOOTH_UPDATE = _ORIG_ISSUE = None

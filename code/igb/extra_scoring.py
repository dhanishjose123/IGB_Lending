"""Extra borrower-scoring policies for the finance_EGT simulation.

This module adds two policies WITHOUT editing egt_apr_simulation.py. Call install()
once, before run_simulation(); the new names then become valid wholesaler policies (the
third item of each tuple in BASE_FINANCIERS).

The scoring comparison uses five methods:
    egt              EGT-inspired score             (already in the simulator)
    rl               RL borrower screening          (already in the simulator)
    scorecard_online logistic regression that learns online   (added here)
    bayes            Bayesian default-rate estimate           (added here)
    gbm              gradient boosting, refitted as loans close (added here)
    rl_shared        RL borrower screening that reads the SAME shared history as the
                     EGT score (added here; the built-in `rl` reads only its own loans)
Reference points (not counted as methods):
    none             no screening, the lower bound (already in the simulator)
    scorecard        the logistic scorecard PRE-TRAINED on separate simulations and
                     frozen (already in the simulator, from train_scorecard.py)

Every method produces a score s between 0 and 1 (higher = safer borrower). The simulator
turns s into a premium with the same map for all of them,
    premium = clip((0.5 - s) * 32, -2, 16),
so the methods differ only in how the score is made.

scorecard_online
    Starts with all weights at zero, so every borrower scores s = 0.5 (the same neutral
    start as EGT). Whenever one of the lender's OWN loans closes, the lender takes one
    stochastic-gradient step on a logistic model:
        inputs : three ledger features, measured when the loan was issued and
                 standardised with a running mean and spread:
                 default_rate, profit_pct, log_closed_loans.
                 The average delay ratio is left out: it is almost always zero in the
                 simulator (mean 0.000, max 0.018) and adds nothing to accuracy;
        label  : 1 if the loan defaulted, 0 if it was repaid.
    The score is s = 1 - predicted default probability. Learning is slow at first
    because a loan only gives its label when it closes (tenors are 200-300 days).

gbm
    Gradient-boosted trees (scikit-learn GradientBoostingClassifier) on the same three
    inputs and the same label. The lender keeps the features and outcomes of its OWN
    closed loans (the most recent GBM_BUFFER_MAX of them). Once it has GBM_MIN_LOANS, it
    refits the trees every GBM_REFIT_EVERY newly closed loans. Until the first fit the
    score is s = 0.5. Trees cannot be nudged one loan at a time, so periodic refitting is
    the usual way to make them learn as they go. Needs scikit-learn.

bayes
    s = 1 - (d + a) / (n + a + b), where n is the number of closed loans of the borrower
    in the shared ledger and d is how many of them defaulted. The default prior is
    Beta(1,1), so a new borrower scores 0.5. After pre-training, the prior is
    Beta(2p, 2(1-p)) with p the default share seen in the training loans.

rl_shared
    The same tabular Q-learning screener as `rl` (same actions, learning rate, discount
    and exploration), with one change: its state is built from the borrower's closed
    loans across ALL financiers, the portfolio payoff (interest and penalty income less
    unrecovered principal, divided by closed principal) that the EGT score also reads.
    The exploration rate decays with the screener's own valid Q updates. The reward it
    learns from is still the outcome of its own loan, because
    an RL agent can only be rewarded for the choices it made. So at decision time the
    two methods see identical information, and the comparison isolates the learning rule.

rl_smooth_shared
    ADDED 2026-10-27: the same continuous-curve screener as `rl_smooth`
    (egt_apr_simulation.py), with the same one change as rl_shared above: the
    borrower profit ratio it evaluates its chosen curve against comes from
    the borrower's closed loans across ALL financiers (the same portfolio
    payoff the EGT score and rl_shared read), not just this lender's own
    private history. Which curve to use is still learned from, and the
    reward is still the outcome of, only this lender's own loans -- same
    "can only be rewarded for the choices it made" logic as rl_shared.

Warm start (pre-training)
    pretrain_all.py runs training markets on separate seeds and saves, next to the RL
    Q-tables of each capital level, a small sidecar file (<q-table file>.extra.json) with
    the online-scorecard weights, the gradient-boosting training buffer and the Bayesian prior. A run that is given a Q-table
    file loads the sidecar too, so every learner starts from the same kind of head start.
    Only population-level knowledge is carried over (Q-tables, weights, prior). Scores
    and counts of individual borrowers are never carried over.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import design_config as cfg
import egt_apr_simulation as sim

EXTRA_POLICIES = ("scorecard_online", "bayes", "bayes_shared", "bayes_local", "gbm", "gbm_shared", "gbm_local", "rl_shared", "rl_smooth_shared")

# ---- Editable settings (choose on the tuning seeds, never on the held-out seeds) ----
ONLINE_LEARNING_RATE = cfg.SCORECARD_LEARNING_RATE
ONLINE_L2 = cfg.SCORECARD_L2
# Positions in sim.SCORECARD_FEATURES = (default_rate, avg_delay_ratio, profit_pct, log_closed_loans).
# Index 1 (avg_delay_ratio) is dropped.
ONLINE_FEATURE_INDEX = (0, 2, 3)
ONLINE_Z_CLIP = 5.0          # standardised inputs are limited to [-5, 5]
ONLINE_MIN_STD = 1e-3        # floor for the running spread of an input
BAYES_PRIOR_STRENGTH = 2.0   # a + b after pre-training (Beta(1,1) has strength 2)
GBM_N_TREES = cfg.GBM_N_TREES
GBM_MAX_DEPTH = cfg.GBM_MAX_DEPTH
GBM_LEARNING_RATE = 0.1
GBM_MIN_LOANS = cfg.GBM_MIN_LOANS          # closed loans needed before the first fit
GBM_REFIT_EVERY = cfg.GBM_REFIT_EVERY        # refit after this many newly closed loans
GBM_BUFFER_MAX = 5000        # keep only the most recent closed loans (bounds run time)
GBM_SAVE_ROWS = 5000         # rows saved in the warm-start sidecar
# --------------------------------------------------------------------------------------

_STATE: dict[str, Any] = {"financiers": [], "bayes_prior": (1.0, 1.0)}


def _sigmoid(value: float) -> float:
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


class OnlineLogit:
    """Logistic regression trained one loan at a time (stochastic gradient descent)."""

    def __init__(self, n_features: int, learning_rate: float, l2: float) -> None:
        self.learning_rate = learning_rate
        self.l2 = l2
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.count = 0
        self.mean = [0.0] * n_features
        self.m2 = [0.0] * n_features

    def _std(self, index: int) -> float:
        if self.count < 2:
            return 1.0
        return max(ONLINE_MIN_STD, math.sqrt(self.m2[index] / (self.count - 1)))

    def _standardise(self, features) -> list[float]:
        return [
            max(-ONLINE_Z_CLIP, min(ONLINE_Z_CLIP, (float(x) - self.mean[i]) / self._std(i)))
            for i, x in enumerate(features)
        ]

    def default_probability(self, features) -> float:
        z = self._standardise(features)
        return _sigmoid(self.bias + sum(w * v for w, v in zip(self.weights, z)))

    def update(self, features, defaulted: bool, sample_weight: float = 1.0) -> None:
        # Running mean and spread of the inputs (Welford), then one gradient step.
        sample_weight = max(0.0, float(sample_weight))
        self.count += 1
        for i, x in enumerate(features):
            delta = float(x) - self.mean[i]
            self.mean[i] += delta / self.count
            self.m2[i] += delta * (float(x) - self.mean[i])
        z = self._standardise(features)
        error = _sigmoid(self.bias + sum(w * v for w, v in zip(self.weights, z))) - (1.0 if defaulted else 0.0)
        for i, v in enumerate(z):
            self.weights[i] -= self.learning_rate * (
                sample_weight * error * v + self.l2 * self.weights[i]
            )
        self.bias -= self.learning_rate * sample_weight * error

    def export_state(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "count": self.count,
            "mean": list(self.mean),
            "m2": list(self.m2),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.weights = [float(v) for v in state["weights"]]
        self.bias = float(state["bias"])
        self.count = int(state["count"])
        self.mean = [float(v) for v in state["mean"]]
        self.m2 = [float(v) for v in state["m2"]]


class OnlineGBM:
    """Gradient-boosted trees that are refitted as the lender's own loans close."""

    def __init__(self) -> None:
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.sample_weights: list[float] = []
        self.since_fit = 0
        self.trees: list[dict[str, list]] | None = None
        self.init_raw = 0.0
        self._checked = False

    def update(self, features, defaulted: bool, sample_weight: float = 1.0) -> None:
        self.X.append([float(v) for v in features])
        self.y.append(1 if defaulted else 0)
        self.sample_weights.append(max(0.0, float(sample_weight)))
        if len(self.X) > GBM_BUFFER_MAX + 500:
            self.X = self.X[-GBM_BUFFER_MAX:]
            self.y = self.y[-GBM_BUFFER_MAX:]
            self.sample_weights = self.sample_weights[-GBM_BUFFER_MAX:]
        self.since_fit += 1
        if len(self.X) >= GBM_MIN_LOANS and (self.trees is None or self.since_fit >= GBM_REFIT_EVERY):
            self._fit()

    def _fit(self) -> None:
        positives = sum(self.y)
        if positives == 0 or positives == len(self.y):
            return                                  # only one outcome seen so far
        from sklearn.ensemble import GradientBoostingClassifier

        model = GradientBoostingClassifier(
            n_estimators=GBM_N_TREES,
            max_depth=GBM_MAX_DEPTH,
            learning_rate=GBM_LEARNING_RATE,
            random_state=0,
        )
        model.fit(self.X, self.y, sample_weight=self.sample_weights)
        total_weight = sum(self.sample_weights)
        if total_weight <= 0.0:
            return
        prior = sum(w * y for w, y in zip(self.sample_weights, self.y)) / total_weight
        prior = min(max(prior, 1e-12), 1.0 - 1e-12)
        self.init_raw = math.log(prior / (1.0 - prior))
        self.trees = []
        for stage in model.estimators_:
            tree = stage[0].tree_
            self.trees.append(
                {
                    "left": [int(v) for v in tree.children_left],
                    "right": [int(v) for v in tree.children_right],
                    "feature": [int(v) for v in tree.feature],
                    "threshold": [float(v) for v in tree.threshold],
                    "value": [float(v[0][0]) for v in tree.value],
                }
            )
        self.since_fit = 0
        if not self._checked:                       # one-off check against scikit-learn
            self._checked = True
            expected = model.predict_proba(self.X[:20])[:, 1]
            for row, want in zip(self.X[:20], expected):
                got = self.default_probability(row)
                if abs(got - float(want)) > 1e-6:
                    raise RuntimeError(f"Exported GBM trees differ from scikit-learn ({got} vs {want})")

    def default_probability(self, features) -> float:
        if self.trees is None:
            return 0.5
        raw = self.init_raw
        for tree in self.trees:
            left, right = tree["left"], tree["right"]
            feature, threshold, value = tree["feature"], tree["threshold"], tree["value"]
            node = 0
            while left[node] != -1:
                node = left[node] if features[feature[node]] <= threshold[node] else right[node]
            raw += GBM_LEARNING_RATE * value[node]
        return _sigmoid(raw)

    def export_state(self) -> dict[str, Any]:
        return {
            "X": self.X[-GBM_SAVE_ROWS:],
            "y": self.y[-GBM_SAVE_ROWS:],
            "sample_weights": self.sample_weights[-GBM_SAVE_ROWS:],
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.X = [[float(v) for v in row] for row in state["X"]]
        self.y = [int(v) for v in state["y"]]
        saved_weights = state.get("sample_weights")
        self.sample_weights = (
            [float(v) for v in saved_weights]
            if saved_weights is not None
            else [1.0] * len(self.y)
        )
        if len(self.sample_weights) != len(self.y):
            raise ValueError("GBM sidecar sample_weights must match y")
        self.trees = None
        if len(self.X) >= GBM_MIN_LOANS:
            self._fit()


# --------------------------------------------------------------------------------------
# ADDED 2026-11-04: pre-trained Scorecard and GBM (design_config.SCORING_PRETRAINED_LOAD_JSON / _SAVE_JSON)
# --------------------------------------------------------------------------------------
def _save_pretrained() -> None:
    """Write the shared Scorecard and GBM of the run that just ended (called at the start of the next run and at exit)."""
    path = str(getattr(cfg, "SCORING_PRETRAINED_SAVE_JSON", "") or "")
    if not path:
        return
    logit, gbm = _STATE.get("shared_logit"), _STATE.get("shared_gbm")
    payload: dict[str, Any] = {}
    if logit is not None and logit.count > 0:
        payload["scorecard"] = logit.export_state()
    if gbm is not None and len(gbm.X) > 0:
        payload["gbm"] = gbm.export_state()
    borrowers = [b for b in (_STATE.get("borrowers") or {}).values() if getattr(b, "n", 0) > 0]
    if borrowers:
        payload["ets"] = sum(float(b.score) for b in borrowers) / len(borrowers)
        ema = []
        for b in borrowers:
            state = b.__dict__.get("_profit_ema_state")
            if state is not None:
                ema.append(sim.profit_scale(state[1], b))
        if ema:
            payload["profit_ema"] = sum(ema) / len(ema)
        try:
            import profit_scoring_extras as pse
            total = profitable = 0.0
            for b in borrowers:
                t, p = pse._weighted_payoff_evidence(b)
                total += t
                profitable += p
            if total > 0:
                share = profitable / total
                strength = float(getattr(cfg, "BAYES_PRETRAINED_STRENGTH", 2.0))
                payload["bayes"] = [strength * share, strength * (1.0 - share)]      # (profitable, loss-making) pseudo-counts
        except Exception:      # profit scoring not installed in this process
            pass
        store = borrowers[0].__dict__.get("_run_store") or {}
        pool = store.get("rate_pool")
        if pool is not None and any(len(rows) for rows in pool.bin_rows.values()):
            payload["rate_q"] = {str(edge): list(rows) for edge, rows in pool.bin_rows.items() if len(rows)}
    if not payload:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload), encoding="utf-8")


def _load_pretrained(financiers) -> None:
    """Start the Scorecard and GBM lenders of this run from the saved models (population knowledge only)."""
    path = str(getattr(cfg, "SCORING_PRETRAINED_LOAD_JSON", "") or "")
    if not path or not Path(path).exists():
        return
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    use = set(getattr(cfg, "SCORING_PRIOR_SCREENERS", ("scorecard", "gbm", "bayes", "ets", "profit_ema", "rate_q")))
    for financier in financiers:
        if financier.wholesaler_policy == "scorecard_online" and "scorecard" in data and "scorecard" in use:
            _model_for(financier).import_state(data["scorecard"])
        if financier.wholesaler_policy in ("gbm", "gbm_shared") and "gbm" in data and "gbm" in use:
            _gbm_for(financier).import_state(data["gbm"])
    if "bayes" in data and "bayes" in use:
        sim.PRETRAINED_PRIORS["bayes"] = (float(data["bayes"][0]), float(data["bayes"][1]))
    for key in ("ets", "profit_ema"):
        if key in data and key in use:
            sim.PRETRAINED_PRIORS[key] = float(data[key])
    if "rate_q" in data and "rate_q" in use:
        sim.PRETRAINED_PRIORS["rate_q"] = {float(edge): [float(r) for r in rows] for edge, rows in data["rate_q"].items()}


def _shared_learning() -> bool:
    """design_config.SCREENING_SHARED_LEARNING: Scorecard and GBM learn from EVERY lender's closed loans (one shared
    model each), as ETS and Bayes already read the shared ledger. False = each lender learns only from its own loans."""
    return bool(getattr(cfg, "SCREENING_SHARED_LEARNING", False))


def _gbm_for(financier) -> OnlineGBM:
    if financier.wholesaler_policy == "gbm_shared" or (financier.wholesaler_policy == "gbm" and _shared_learning()):
        model = _shared_gbm_model()
        financier._online_gbm = model          # keeps the warm-start save/load working
        return model
    model = getattr(financier, "_online_gbm", None)
    if model is None:
        model = OnlineGBM()
        financier._online_gbm = model
    return model


def _shared_gbm_model() -> OnlineGBM:
    model = _STATE.get("shared_gbm")
    if model is None:
        model = OnlineGBM()
        _STATE["shared_gbm"] = model
    return model


def _online_inputs(borrower_features) -> tuple[float, ...]:
    return tuple(float(borrower_features[i]) for i in ONLINE_FEATURE_INDEX)


def _model_for(financier) -> OnlineLogit:
    if _shared_learning():
        model = _STATE.get("shared_logit")
        if model is None:
            model = OnlineLogit(len(ONLINE_FEATURE_INDEX), ONLINE_LEARNING_RATE, ONLINE_L2)
            _STATE["shared_logit"] = model
        financier._online_logit = model
        return model
    model = getattr(financier, "_online_logit", None)
    if model is None:
        model = OnlineLogit(len(ONLINE_FEATURE_INDEX), ONLINE_LEARNING_RATE, ONLINE_L2)
        financier._online_logit = model
    return model


def _closed_counts(borrower) -> tuple[int, int]:
    """Return (closed loans, defaulted loans) from the borrower's shared ledger history."""
    closed = 0
    defaulted = 0
    for loan in borrower.loans:
        if loan.closed:
            closed += 1
            if loan.is_default:
                defaulted += 1
    return closed, defaulted


def _shared_payoff_state(borrower) -> tuple[int, ...]:
    """RL state from the borrower's shared ledger history (same cuts as the built-in `rl`)."""
    if getattr(cfg, "BORROWER_RL_SCREEN_ONE_STATE", False):
        return (0,)          # one state: the premium action is learned without looking at the borrower's history
    if not any(loan.closed for loan in borrower.loans):
        return (2,)
    payoff = borrower.compute_portfolio_performance()["profit_pct"]
    return (sim.bucket(payoff, (-0.20, -0.05, 0.0, 0.05, 0.15)),)


def score_bayes(financier, borrower) -> float:
    if financier.wholesaler_policy == "bayes_local":
        loans = [loan for loan in borrower.loans if loan.closed and loan.financier is financier]
        closed = len(loans)
        defaulted = sum(bool(loan.is_default) for loan in loans)
    else:
        closed, defaulted = _closed_counts(borrower)
    a, b = _STATE["bayes_prior"]
    return 1.0 - (defaulted + a) / (closed + a + b)


def _scoring_features(financier, borrower) -> tuple:
    """ADDED 2026-12-14 (Stage 2b, no shared ledger): with env SCREENING_OWN_HISTORY=1 a lender SCORES a wholesaler from the loans it made itself
    only.  Training is not changed.  Default (unset): the wholesaler's loans from every lender, as before."""
    if os.environ.get("SCREENING_OWN_HISTORY") != "1":
        return borrower.scorecard_features()
    every = borrower.loans
    borrower.loans = [loan for loan in every if loan.financier is financier]
    try:
        return borrower.scorecard_features()
    finally:
        borrower.loans = every


def score_online_scorecard(financier, borrower) -> float:
    model = _model_for(financier)
    return 1.0 - model.default_probability(_online_inputs(_scoring_features(financier, borrower)))


def score_gbm(financier, borrower) -> float:
    model = _gbm_for(financier)
    features = _local_gbm_features(financier, borrower) if financier.wholesaler_policy == "gbm_local" else _online_inputs(_scoring_features(financier, borrower))
    return 1.0 - model.default_probability(features)


def _local_gbm_features(financier, borrower) -> tuple[float, ...]:
    stats = financier.borrower_stats.get(borrower.name, {})
    principal = float(stats.get("principal", 0.0))
    closed = float(stats.get("closed", 0.0))
    values = (
        float(stats.get("default_amount", 0.0)) / principal if principal else 0.0,
        float(stats.get("avg_delay_ratio", 0.0)),
        float(stats.get("profit", 0.0)) / principal if principal else 0.0,
        math.log1p(closed),
    )
    return _online_inputs(values)


_SCORERS = {
    "gbm": score_gbm,
    "gbm_shared": score_gbm,
    "gbm_local": score_gbm,
    "bayes": score_bayes,
    "bayes_shared": score_bayes,
    "bayes_local": score_bayes,
    "scorecard_online": score_online_scorecard,
}


# --------------------------------------------------------------------------------------
# Warm start: sidecar file saved next to the RL Q-table file
# --------------------------------------------------------------------------------------
def sidecar_path(q_table_path: Path | str) -> Path:
    return Path(str(q_table_path) + ".extra.json")


def _read_sidecar(q_table_path: Path | str) -> dict[str, Any]:
    path = sidecar_path(q_table_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_sidecar(q_table_path: Path | str, frames: dict[str, Any]) -> None:
    """Save online-scorecard weights and the Bayesian prior after a training run.

    Call it right after run_simulation() returned `frames` for a run that was given
    `q_table_path`. The default counts are added to the totals already in the file.
    """
    previous = _read_sidecar(q_table_path)
    online = dict(previous.get("online", {}))
    gbm = dict(previous.get("gbm", {}))
    for financier in _STATE["financiers"]:
        model = getattr(financier, "_online_logit", None)
        if financier.wholesaler_policy == "scorecard_online" and model is not None:
            online[financier.name] = model.export_state()
        gbm_model = getattr(financier, "_online_gbm", None)
        if financier.wholesaler_policy == "gbm" and gbm_model is not None:
            gbm[financier.name] = gbm_model.export_state()

    loans = frames.get("Loans")
    closed_total = int(previous.get("loans_total", 0))
    defaulted_total = int(previous.get("loans_defaulted", 0))
    if loans is not None and len(loans):
        closed = loans[loans["decision"].isin(["DEFAULT", "WHOLESALER_REPAID"])]
        closed_total += int(len(closed))
        defaulted_total += int(closed["is_default"].astype(bool).sum())
    p = defaulted_total / closed_total if closed_total else 0.5
    p = min(max(p, 0.01), 0.99)
    payload = {
        "online": online,
        "gbm": gbm,
        "loans_total": closed_total,
        "loans_defaulted": defaulted_total,
        "bayes_prior": [BAYES_PRIOR_STRENGTH * p, BAYES_PRIOR_STRENGTH * (1.0 - p)],
    }
    sidecar_path(q_table_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def install() -> None:
    """Register the extra policies. Safe to call more than once."""
    sim.VALID_WHOLESALER_POLICIES.update(EXTRA_POLICIES)

    if getattr(sim.Financier, "_extra_scoring_installed", False):
        return

    original_strategy_score = sim.Financier.borrower_strategy_score
    original_estimate = sim.Financier.estimate_borrower_score
    original_issue_loan = sim.Financier.issue_loan
    original_update_learning = sim.Financier.update_borrower_learning
    original_load_q_tables = sim.load_q_tables
    original_init = sim.Financier.__init__
    original_rl_state = sim.Financier.borrower_rl_state
    original_premium_from_smooth_curve = sim.Financier.premium_from_smooth_curve

    def financier_init(self, *args, **kwargs):
        # `rl_shared` / `rl_smooth_shared` are the built-in `rl` / `rl_smooth`
        # screeners with a shared (cross-financier) borrower-history state
        # instead of each lender's own private history.
        policy = kwargs.get("wholesaler_policy")
        shared = policy in ("rl_shared", "rl_smooth_shared")
        if policy == "rl_shared":
            kwargs["wholesaler_policy"] = "rl"
        elif policy == "rl_smooth_shared":
            kwargs["wholesaler_policy"] = "rl_smooth"
        original_init(self, *args, **kwargs)
        self._shared_history = shared

    def borrower_rl_state(self, borrower):
        if getattr(self, "_shared_history", False):
            return _shared_payoff_state(borrower)
        return original_rl_state(self, borrower)

    def premium_from_smooth_curve(self, curve_idx, borrower):
        if getattr(self, "_shared_history", False) and self.wholesaler_policy == "rl_smooth":
            if not any(loan.closed for loan in borrower.loans):
                profit_ratio = 0.0
            else:
                profit_ratio = borrower.compute_portfolio_performance()["profit_pct"]
            low_bound, high_bound = cfg.BORROWER_SMOOTH_PROFIT_RANGE
            normalized = sim.clamp(
                (profit_ratio - low_bound) / max(1e-9, (high_bound - low_bound)), 0.0, 1.0
            )
            low, high = self.borrower_smooth_curves[curve_idx]
            premium = high - (high - low) * normalized
            return sim.clamp(premium, self.borrower_min_risk_premium, self.borrower_max_risk_premium)
        return original_premium_from_smooth_curve(self, curve_idx, borrower)

    def borrower_strategy_score(self, borrower) -> float:
        scorer = _SCORERS.get(self.wholesaler_policy)
        if scorer is not None:
            return scorer(self, borrower)
        return original_strategy_score(self, borrower)

    def estimate_borrower_score(self, borrower):
        if self.wholesaler_policy in _SCORERS:
            return self.borrower_strategy_score(borrower), f"{self.wholesaler_policy} borrower score"
        return original_estimate(self, borrower)

    def issue_loan(self, borrower, request, start_day):
        # Keep the borrower's ledger features at issue time; the label arrives at close.
        # SCREENING_OWN_TRAIN_FEATURES=1: Scorecard and GBM also TRAIN on inputs from this lender's loans only (unset: every lender's, as before)
        own_only = os.environ.get("SCREENING_OWN_TRAIN_FEATURES") == "1"
        shared_features = (_online_inputs(_scoring_features(self, borrower) if own_only else borrower.scorecard_features())
                           if _STATE.get("shared_kinds") else None)
        features = (
            _local_gbm_features(self, borrower) if self.wholesaler_policy == "gbm_local"
            else shared_features if self.wholesaler_policy in ("gbm", "gbm_shared", "scorecard_online")
            else None
        )
        log_features = _online_inputs(borrower.scorecard_features()) if os.environ.get("LOAN_LOG_FILE") else None   # ADDED 2026-12-15: loan log for the federation replay
        own_log_features = None
        if log_features is not None:                        # ADDED 2026-12-16: the same inputs from THIS lender's loans only
            every = borrower.loans
            borrower.loans = [x for x in every if x.financier is self]
            try:
                own_log_features = _online_inputs(borrower.scorecard_features())
            finally:
                borrower.loans = every
        loan = original_issue_loan(self, borrower, request, start_day)
        if log_features is not None:
            loan._log_features = log_features
            loan._log_own_features = own_log_features
        if features is not None:
            loan._online_features = features
        if shared_features is not None:
            loan._shared_online_features = shared_features
        return loan

    def update_borrower_learning(self, loan, summary, *args, **kwargs):
        _log_path = os.environ.get("LOAN_LOG_FILE")
        if _log_path and getattr(loan, "_log_features", None) is not None:
            # ADDED 2026-12-15: one row per closed loan (inputs at issue, outcome at close) for the offline replay of the federation study.
            # Nothing in the run reads this file; with LOAN_LOG_FILE unset nothing changes.
            _new = not Path(_log_path).exists()
            with open(_log_path, "a", encoding="utf-8", newline="") as _fh:
                if _new:
                    _fh.write("lender,borrower,start_day,close_day,tenor_days,principal,apr,default_rate,profit_pct,log_closed_loans,is_default,own_default_rate,own_profit_pct,own_log_closed_loans,loan_lost,loan_earned\n")
                _f = loan._log_features
                _o = loan._log_own_features
                # ADDED 2026-12-16: this loan's own money lost and money earned, so a record can weight each loan by its age (record_experiment.py)
                _lost = max(0.0, loan.principal - loan.total_principal_paid) if summary["is_default"] else 0.0
                _earned = loan.total_interest_paid + loan.total_penalty_paid
                _fh.write(f"{self.name},{loan.borrower.name},{loan.start_day},{kwargs.get('current_day', '')},{loan.tenor_days},"
                          f"{loan.principal:.2f},{loan.apr:.6f},{_f[0]:.8f},{_f[1]:.8f},{_f[2]:.8f},{int(bool(summary['is_default']))},{_o[0]:.8f},{_o[1]:.8f},{_o[2]:.8f},{_lost:.2f},{_earned:.2f}\n")
        _STATE.setdefault("borrowers", {})[loan.borrower.name] = loan.borrower      # for the pre-trained priors saved at the end of the run
        if _shared_learning() or "gbm_shared" in (_STATE.get("shared_kinds") or set()):
            # One update per closed loan of ANY lender, into the shared model(s) that some lender in this run uses.
            features = getattr(loan, "_shared_online_features", None)
            kinds = _STATE.get("shared_kinds") or set()
            if features is not None:
                defaulted = bool(summary["is_default"])
                if "scorecard_online" in kinds and _shared_learning():
                    _model_for(self).update(features, defaulted)
                if "gbm_shared" in kinds or ("gbm" in kinds and _shared_learning()):
                    _shared_gbm_model().update(features, defaulted)
        if self.wholesaler_policy == "gbm_local" or (not _shared_learning() and self.wholesaler_policy in ("scorecard_online", "gbm")):
            features = getattr(loan, "_online_features", None)
            if features is not None:
                defaulted = bool(summary["is_default"])
                if self.wholesaler_policy == "scorecard_online":
                    _model_for(self).update(features, defaulted)
                else:
                    _gbm_for(self).update(features, defaulted)
        return original_update_learning(self, loan, summary, *args, **kwargs)

    def load_q_tables(financiers, q_table_path):
        # Called once at the start of every run_simulation(). Besides loading the RL
        # Q-tables, remember the financiers and load the warm-start sidecar, if any.
        _save_pretrained()                     # the models of the run that has just ended, before they are reset below
        _STATE["borrowers"] = {}
        sim.PRETRAINED_PRIORS.clear()
        original_load_q_tables(financiers, q_table_path)
        _STATE["financiers"] = financiers
        _STATE["bayes_prior"] = (1.0, 1.0)
        _STATE["shared_logit"] = None          # fresh shared models for every run
        _STATE["shared_gbm"] = None
        _STATE["shared_kinds"] = {f.wholesaler_policy for f in financiers} & {"scorecard_online", "gbm", "gbm_shared"}
        _load_pretrained(financiers)
        if q_table_path is None:
            return
        extra = _read_sidecar(q_table_path)
        if not extra:
            return
        for financier in financiers:
            state = extra.get("online", {}).get(financier.name)
            if state is not None and financier.wholesaler_policy == "scorecard_online":
                _model_for(financier).import_state(state)
            gbm_state = extra.get("gbm", {}).get(financier.name)
            if gbm_state is not None and financier.wholesaler_policy == "gbm":
                _gbm_for(financier).import_state(gbm_state)
        if "bayes_prior" in extra:
            _STATE["bayes_prior"] = (float(extra["bayes_prior"][0]), float(extra["bayes_prior"][1]))

    import atexit
    atexit.register(_save_pretrained)          # the last run of a training process
    sim.Financier.__init__ = financier_init
    sim.Financier.borrower_rl_state = borrower_rl_state
    sim.Financier.premium_from_smooth_curve = premium_from_smooth_curve
    sim.Financier.borrower_strategy_score = borrower_strategy_score
    sim.Financier.estimate_borrower_score = estimate_borrower_score
    sim.Financier.issue_loan = issue_loan
    sim.Financier.update_borrower_learning = update_borrower_learning
    sim.load_q_tables = load_q_tables
    sim.Financier._extra_scoring_installed = True

    import rl_screen_2state
    rl_screen_2state.install()   # 2-state RL screen (profit / loss), see rl_screen_2state.py

"""Per-method premium mappings, a simple profit-based screen, and premium diagnostics.

Reviewer point: the Stage 2 methods all use the same premium formula
    premium = clip((0.5 - s) * 32, -2, 10)   [the ORIGINAL formula, before the 0..10 equal-footing change],
but their scores mean different things (ETS: smoothed lender profit; Bayesian, scorecard, GBM:
repayment probability), so one formula treats them unequally. This module (off unless install()
is called) lets each method have its own mapping and records how each mapping behaves.

Mapping: two numbers (lo, hi) per method.  premium = BORROWER_PREMIUM_MAX (10) when s <= lo, BORROWER_PREMIUM_MIN (0)
when s >= hi, linear in between.  Default for every method: (lo, hi) = design_config.SCREENING_SCORE_MAPPING = (0, 1), so
every score method (ETS, Bayes, Scorecard, GBM, ProfitEMA) uses the same 0..1 score and the same mapping.  A tuning run may
override it per lender NAME or per policy in a JSON file {"Fin_RL_Bayes": [0.80, 0.97], "bayes": [...], ...}.

Policy "profit_ema": the simple rule. The score is the exponentially smoothed closed-portfolio profit ratio of the
borrower's shared history (alpha = PROFIT_EMA_ALPHA), rescaled to 0..1 over the observed wholesaler profit range (design_config.SCREENING_PROFIT_RANGE,
no history = 0.5), then mapped with the same (0, 1) mapping.

Diagnostics: for every simulation run and lender, the number of screened requests, how many
premiums sit at the lower limit (BORROWER_PREMIUM_MIN, 0), the upper limit (BORROWER_PREMIUM_MAX, 10) or in between, the mean premium and
score, and a 12-bin premium histogram.  Rows are appended to stage_results/screening_diag_<tag>.csv.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import design_config as cfg
import egt_apr_simulation as sim
import os

import extra_scoring

ORIGINAL = tuple(cfg.SCREENING_SCORE_MAPPING)   # (0, 1) from design_config.py
PROFIT_EMA_ALPHA = getattr(cfg, "PROFIT_EMA_ALPHA", getattr(cfg, "BORROWER_EGT_ALPHA", 0.30))   # design_config.PROFIT_EMA_ALPHA
PROFIT_EMA_DEFAULT = ORIGINAL   # same 0..1 mapping as every other score method (design_config.SCREENING_SCORE_MAPPING)
MAPPED_POLICIES = ("egt", "bayes", "scorecard_online", "gbm", "gbm_shared", "gbm_local", "profit_ema", "profit_ema_local", "ets_hi", "hist_default", "oracle", "random_screen")
PMIN, PMAX = float(cfg.BORROWER_PREMIUM_MIN), float(cfg.BORROWER_PREMIUM_MAX)

_STATE = {"orig_screen": None, "orig_run": None, "mapping": {}, "diag": {},
          "diag_by_wholesaler": {}, "tag": None, "orig_update_egt": None}


def lender_breakeven_premium(financier, pmin: float, pmax: float) -> float:
    """ADDED 2026-12-17 (user): what a wholesaler with NO closed loan is charged when SCREENING_NO_HISTORY=lender_be:
    this lender's own breakeven (all its closed loans, equal weight, same formula as the wholesaler's) minus its base rate,
    within the premium range.  0 until the lender has SCREENING_LENDER_BE_MIN (30) closed loans."""
    import borrower_breakeven as bb
    day = financier.__dict__.get("_quote_day") or 0
    cache = financier.__dict__.get("_nohist_be")
    if cache is None or cache[0] != day:
        need = int(os.environ.get("SCREENING_LENDER_BE_MIN", "30"))
        cache = financier.__dict__["_nohist_be"] = (day, bb.estimate(financier.loans, day, minimum=need, window="all"), need)
    est, need = cache[1], cache[2]
    if est["n_closed"] < need:
        return pmin
    if est["all_lost"]:
        return pmax
    if est["breakeven"] is None:
        return pmin
    return min(pmax, max(pmin, est["breakeven"] - float(financier.base_apr)))


def premium_from_score(score: float, lo: float, hi: float, pmin: float = PMIN, pmax: float = PMAX) -> float:
    if hi <= lo:
        raise ValueError("mapping needs lo < hi")
    t = min(1.0, max(0.0, (score - lo) / (hi - lo)))
    return pmax - (pmax - pmin) * t


def score_ets_hi(financier, borrower) -> float:
    """ETS with a steep update (design_config.ETS_HI_ETA); the score is kept on the borrower and updated in update_egt."""
    return borrower.__dict__.get("_ets_hi", 0.5)


def score_profit_ema(financier, borrower) -> float:
    """Exponentially smoothed closed-portfolio profit ratio from the shared ledger history."""
    closed = sum(1 for loan in borrower.loans if loan.closed)
    if closed == 0:
        return float(sim.PRETRAINED_PRIORS.get("profit_ema", 0.5))      # no history = neutral score (0.5), or the pre-trained prior
    st = borrower.__dict__.setdefault("_profit_ema_state", [0, 0.0])
    current = sim.wholesaler_profit_ratio(borrower)    # all closed loans, or the last PROFIT_RATIO_WINDOW of them
    while st[0] < closed:
        st[1] = (1.0 - PROFIT_EMA_ALPHA) * st[1] + PROFIT_EMA_ALPHA * current
        st[0] += 1
    return sim.profit_scale(st[1], borrower)   # 0..1 over the running min-max of wholesaler profit (design_config.SCREENING_PROFIT_SCALE)


def score_profit_ema_local(financier, borrower) -> float:
    closed = [loan for loan in borrower.loans if loan.closed and loan.financier is financier]
    if not closed:
        return 0.5
    state = financier.__dict__.setdefault("_local_profit_ema", {}).setdefault(borrower.name, [0, 0.0])
    principal = sum(loan.principal for loan in closed)
    profit = sum(loan.total_interest_paid + loan.total_penalty_paid
                 - max(0.0, loan.principal - loan.total_principal_paid) for loan in closed)
    current = profit / principal if principal else 0.0
    while state[0] < len(closed):
        state[1] = (1.0 - PROFIT_EMA_ALPHA) * state[1] + PROFIT_EMA_ALPHA * current
        state[0] += 1
    return sim.profit_scale(state[1], borrower)


def score_hist_default(financier, borrower) -> float:
    """ADDED 2026-12-18 (reviewer, Priority 1): the wholesaler's historical default rate as a screener, with no model.
    Score = 1 - default rate over the wholesaler's last SCREENING_HISTORY_WINDOW (100) closed loans at all lenders (the first
    input of Scorecard and GBM; own loans only with SCREENING_OWN_HISTORY=1).  No closed loan: rate 0, score 1.  The premium
    then follows the same linear mapping as every other score: 10 x (1 - score) over (lo, hi) = (0, 1), or the pair set by the
    environment variables HD_MAP_LO / HD_MAP_HI (premium is 10 points at a rate of 1 - HD_MAP_LO)."""
    return 1.0 - float(extra_scoring._scoring_features(financier, borrower)[0])


def score_oracle(financier, borrower) -> float:
    """ADDED 2026-12-18: ceiling.  Score = 1 - the wholesaler's TRUE default probability now (shock_probability, which follows
    the drift if one is set).  A lender cannot observe it; it works from the first loan, with no history."""
    return 1.0 - float(borrower.shock_probability)


def score_random_screen(financier, borrower) -> float:
    """ADDED 2026-12-18: floor.  Score = 1 - the true default probability of ANOTHER wholesaler drawn at random from this run's
    wholesalers, fixed for each wholesaler for the whole run.  The premiums have the same spread as the oracle's but carry no
    information.  The draw depends only on the run's probabilities and the wholesaler's name, so every arm sees the same one."""
    import hashlib
    import random
    import type_default_extras as tde
    cached = borrower.__dict__.get("_random_screen_score")
    if cached is None:
        grid = tde._S.get("p_grid") or [float(borrower.shock_probability)]
        key = hashlib.md5((repr(tuple(round(p, 9) for p in grid)) + borrower.name).encode()).hexdigest()
        cached = borrower.__dict__["_random_screen_score"] = 1.0 - float(random.Random(key).choice(grid))
    return cached


_BASELINES = ("hist_default", "oracle", "random_screen")


def expected_loss_premium(financier, p_hat: float) -> float | None:
    """ADDED 2026-12-18 (EL pricing, env EL_PRICING=1): the premium that covers the expected principal loss, with no scale to choose.
    premium (APR points) = 100 x p_hat x L x 365 / T, where p_hat is the screener's predicted probability (1 - score), L the mean
    share of principal this lender lost on its own closed loans that defaulted, and T the mean tenor in days of its closed loans.
    None until the lender has SCREENING_LENDER_BE_MIN (30) closed loans.  Not limited to the 0-10 premium range; the quoted APR
    still stays within the quote cap."""
    day = financier.__dict__.get("_quote_day") or 0
    cache = financier.__dict__.get("_el_params")
    if cache is None or cache[0] != day:
        need = int(os.environ.get("SCREENING_LENDER_BE_MIN", "30"))
        closed = [ln for ln in financier.loans if ln.closed]
        params = None
        if len(closed) >= need:
            bad = [ln for ln in closed if ln.is_default]
            principal = sum(float(ln.principal) for ln in bad)
            loss = sum(max(0.0, float(ln.principal) - float(ln.total_principal_paid)) for ln in bad)
            params = (loss / principal if principal > 0 else 0.0, sum(float(ln.tenor_days) for ln in closed) / len(closed))
        cache = financier.__dict__["_el_params"] = (day, params)
    if cache[1] is None:
        return None
    share, tenor = cache[1]
    return 100.0 * p_hat * share * 365.0 / max(1.0, tenor)


def _lookup(name: str, policy: str):
    if policy != "none" and os.environ.get("SCREEN_MAP_LO") is not None:     # ADDED 2026-12-18: premium scale for any screener, set per run
        return float(os.environ["SCREEN_MAP_LO"]), float(os.environ.get("SCREEN_MAP_HI", "1"))
    if policy in _BASELINES and os.environ.get("HD_MAP_LO") is not None:
        return float(os.environ["HD_MAP_LO"]), float(os.environ.get("HD_MAP_HI", "1"))
    m = _STATE["mapping"]
    if name in m:
        return tuple(m[name])
    if policy in m:
        return tuple(m[policy])
    return PROFIT_EMA_DEFAULT if policy in ("profit_ema", "profit_ema_local") else ORIGINAL


def _record(name: str, premium: float, score: float, pmin: float, pmax: float) -> None:
    d = _STATE["diag"].setdefault(name, {"n": 0, "at_min": 0, "at_max": 0, "sum_p": 0.0, "sum_s": 0.0, "hist": [0] * 12})
    d["n"] += 1
    d["sum_p"] += premium
    d["sum_s"] += score
    if premium <= pmin + 1e-9:
        d["at_min"] += 1
    elif premium >= pmax - 1e-9:
        d["at_max"] += 1
    d["hist"][min(11, max(0, int(premium - PMIN)))] += 1


def _record_by_wholesaler(name: str, borrower_name: str, premium: float, score: float) -> None:
    key = (name, borrower_name)
    d = _STATE["diag_by_wholesaler"].setdefault(
        key, {"n": 0, "sum_p": 0.0, "sum_s": 0.0, "min_p": float("inf"),
              "max_p": float("-inf"), "min_s": float("inf"), "max_s": float("-inf")}
    )
    d["n"] += 1
    d["sum_p"] += float(premium)
    d["sum_s"] += float(score)
    d["min_p"] = min(d["min_p"], float(premium))
    d["max_p"] = max(d["max_p"], float(premium))
    d["min_s"] = min(d["min_s"], float(score))
    d["max_s"] = max(d["max_s"], float(score))


def install(mapping_json: str | None = None, tag: str = "screen") -> None:
    if _STATE["orig_screen"] is not None:
        uninstall()
    _STATE["mapping"] = json.loads(Path(mapping_json).read_text()) if mapping_json else {}
    # Optional premium range: {"_premium_range": [0, 10]} limits every screening premium to 0..10 points
    # (default design_config.BORROWER_PREMIUM_MIN..MAX = 0..10) by changing each financier's borrower_min/max_risk_premium.
    prange = _STATE["mapping"].get("_premium_range")
    if prange:
        p_lo, p_hi = float(prange[0]), float(prange[1])
        orig_fin_init = sim.Financier.__init__
        _STATE["orig_fin_init"] = orig_fin_init

        def fin_init(self, *a, **kw):
            orig_fin_init(self, *a, **kw)
            self.borrower_min_risk_premium = p_lo
            self.borrower_max_risk_premium = p_hi

        sim.Financier.__init__ = fin_init
        print(f"Screening premium range {p_lo:g} to {p_hi:g} points", flush=True)
    _STATE["tag"] = tag
    _STATE["diag"] = {}
    _STATE["diag_by_wholesaler"] = {}
    sim.VALID_WHOLESALER_POLICIES.update(("profit_ema", "profit_ema_local", "ets_hi", "hist_default", "oracle", "random_screen"))
    extra_scoring._SCORERS["hist_default"] = score_hist_default
    extra_scoring._SCORERS["oracle"] = score_oracle
    extra_scoring._SCORERS["random_screen"] = score_random_screen
    extra_scoring._SCORERS["profit_ema"] = score_profit_ema
    extra_scoring._SCORERS["profit_ema_local"] = score_profit_ema_local
    extra_scoring._SCORERS["ets_hi"] = score_ets_hi
    orig_screen = sim.Financier.screen_borrower
    _STATE["orig_screen"] = orig_screen

    def screen_borrower(self, borrower, requested_amount):
        out = orig_screen(self, borrower, requested_amount)
        policy = self.wholesaler_policy
        if policy in MAPPED_POLICIES:
            lo, hi = _lookup(self.name, policy)
            premium = premium_from_score(out["score"], lo, hi, self.borrower_min_risk_premium,
                                         self.borrower_max_risk_premium)
            out["risk_premium"] = premium
        if policy != "none" and os.environ.get("EL_PRICING") == "1":      # expected-loss pricing: no premium range, no scale
            el = expected_loss_premium(self, max(0.0, min(1.0, 1.0 - float(out["score"]))))
            out["risk_premium"] = 0.0 if el is None else sim.round_premium_half_up(el)
        if (policy != "none" and os.environ.get("SCREENING_NO_HISTORY") == "lender_be"
                and not any(loan.closed for loan in borrower.loans)):
            top = self.borrower_max_risk_premium
            if policy == "wholesaler_breakeven_cb":
                import wholesaler_breakeven_cb as wb
                top = wb.max_premium(top)
            out["risk_premium"] = lender_breakeven_premium(self, self.borrower_min_risk_premium, top)
        _record(self.name, out["risk_premium"], out["score"], self.borrower_min_risk_premium,
                self.borrower_max_risk_premium)
        _record_by_wholesaler(self.name, borrower.name, out["risk_premium"], out["score"])
        return out

    sim.Financier.screen_borrower = screen_borrower

    # Optional ETS steepness: the mapping JSON may carry "_ets_eta": value. The ETS score is
    # logit(s) += eta * (payoff - smoothed payoff); eta = 200 makes it nearly a two-valued switch, so eta
    # is tuned like the mapping (stage2_tune_screening_mapping.py --ets-eta-sweep).
    eta_override = _STATE["mapping"].get("_ets_eta")
    if eta_override is not None:
        orig_update_egt = sim.Borrower.update_egt
        _STATE["orig_update_egt"] = orig_update_egt
        eta_override = float(eta_override)

        def update_egt(self, payoff, current_day, alpha=0.3, eta=200.0, model="egt"):
            return orig_update_egt(self, payoff, current_day, alpha=alpha, eta=eta_override, model=model)

        sim.Borrower.update_egt = update_egt
        print(f"ETS steepness eta overridden to {eta_override:g}", flush=True)

    # Second ETS score with eta = ETS_HI_ETA, updated on the same ledger event as the standard one
    # (same payoff, same smoothed payoff, same alpha); only the steepness differs.
    _STATE["orig_update_egt_hi"] = sim.Borrower.update_egt
    prev_update_egt = sim.Borrower.update_egt

    def update_egt_hi(self, payoff, current_day, alpha=0.3, eta=200.0, model="egt"):
        out = prev_update_egt(self, payoff, current_day, alpha=alpha, eta=eta, model=model)
        gap = self.history[-1]["payoff_gap"]
        self.__dict__["_ets_hi"] = sim.egt_score_update(
            "egt", self.__dict__.get("_ets_hi", 0.5), gap, alpha, float(cfg.ETS_HI_ETA), payoff)
        return out

    sim.Borrower.update_egt = update_egt_hi

    import run_exp
    orig_run = run_exp.run_simulation
    _STATE["orig_run"] = orig_run
    path = Path(f"stage_results/screening_diag_{tag}.csv")
    by_wholesaler_path = Path(f"stage_results/screening_diag_by_wholesaler_{tag}.csv")

    def run_simulation(**kw):
        _STATE["diag"] = {}
        _STATE["diag_by_wholesaler"] = {}
        frames = orig_run(**kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["seed", "capital", "shock_counts", "lender", "screens", "at_min", "at_max", "interior",
                            "mean_premium", "mean_score"] + [f"bin{int(PMIN) + i}" for i in range(12)])
            for name, d in _STATE["diag"].items():
                n = max(1, d["n"])
                w.writerow([kw.get("seed"), kw.get("initial_capital"), str(kw.get("shock_profile_counts")), name,
                            d["n"], d["at_min"], d["at_max"], d["n"] - d["at_min"] - d["at_max"],
                            round(d["sum_p"] / n, 4), round(d["sum_s"] / n, 4)] + d["hist"])
        by_wholesaler_path.parent.mkdir(parents=True, exist_ok=True)
        new_by_wholesaler = not by_wholesaler_path.exists()
        with by_wholesaler_path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new_by_wholesaler:
                w.writerow(["seed", "capital", "shock_counts", "lender", "wholesaler", "screens",
                            "mean_premium", "min_premium", "max_premium", "mean_score", "min_score", "max_score"])
            for (name, borrower_name), d in sorted(_STATE["diag_by_wholesaler"].items()):
                n = max(1, d["n"])
                w.writerow([kw.get("seed"), kw.get("initial_capital"), str(kw.get("shock_profile_counts")),
                            name, borrower_name, d["n"], round(d["sum_p"] / n, 4), round(d["min_p"], 4),
                            round(d["max_p"], 4), round(d["sum_s"] / n, 4), round(d["min_s"], 4),
                            round(d["max_s"], 4)])
        return frames

    run_exp.run_simulation = run_simulation


def uninstall() -> None:
    if _STATE["orig_screen"] is None:
        return
    import run_exp
    sim.Financier.screen_borrower = _STATE["orig_screen"]
    if _STATE.get("orig_update_egt_hi") is not None:
        sim.Borrower.update_egt = _STATE["orig_update_egt_hi"]
        _STATE["orig_update_egt_hi"] = None
    if _STATE.get("orig_update_egt") is not None:
        sim.Borrower.update_egt = _STATE["orig_update_egt"]
        _STATE["orig_update_egt"] = None
    run_exp.run_simulation = _STATE["orig_run"]
    if _STATE.get("orig_fin_init") is not None:
        sim.Financier.__init__ = _STATE["orig_fin_init"]
        _STATE["orig_fin_init"] = None
    _STATE["orig_screen"] = _STATE["orig_run"] = None

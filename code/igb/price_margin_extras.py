"""Wholesaler margin = base margin + e_i x real price move, up AND down (off unless install() is called).

 * Every wholesaler faces the same real cardamom price path (price moves from the auction data; the run starts at a random
   point of the history and walks forward day by day, so wholesalers gain / lose together).
 * Each wholesaler has its OWN exposure e_i. The 50 values are all different and graded from E_MIN to E_MAX (log- or
   evenly spaced), the SAME in every scenario. The scenarios differ in market volatility: the price moves are multiplied
   by vol_low / vol_med / vol_high (default 0.5 / 1.0 / 1.5; the data-based values are 0.71 / 0.82 / 1.37).
 * realised margin of a loan  =  expected margin + e_i * ( vol * (move - mean move) + basis )
   - tenor_moves=True: `move` is the price change over the loan's own tenor (15..45 days), not always 30 days; the mean,
     the drift and the risk premium are then also per tenor, and the acceptance test uses the tenor's expected margin.
   - basis_risk=True: `basis` is a wholesaler-specific price difference, drawn per loan, N(0, sqrt(2) x s), where s is the
     std of the auctioneer average price around the day's average price in the data (about 2.2%, 21 auctioneers).
 * expected margin (used in the acceptance test) = base + [drift] + risk premium
   - expected_drift (--expected-drift): drift = e_i x mean move;  drift_all (--expected-drift-all): drift = mean move for all.
   - risk_premium (--risk-premium LAMBDA): + LAMBDA x e_i x std(moves)  -> riskier wholesalers accept higher interest.
A loan defaults through the existing mechanics when its realised margin cannot cover principal + interest.
With this model every loan "is shocked" (shock_hit is True), so shock_hit counts mean nothing.
"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd

import egt_apr_simulation as sim

DATA_PATH = "cardamom_price_data_updated.xlsx"
TENORS = tuple(range(15, 46))
_S = {"installed": False, "vol": 1.0, "start": 0, "e_grid": None, "perm": None, "idx": 0, "rng": None,
      "e_min": 0.05, "e_max": 1.5, "vols": (0.5, 1.0, 1.5), "R": {}, "MU": {}, "SIG": {},
      "DATES": {}, "EXP_POS": {}, "EXP_NEG": {}, "wrap": True, "e_by_name": {},
      "h_grid": None, "h_perm": None, "h_by_name": {}}


def load_price(path: str = DATA_PATH) -> tuple[pd.Series, float]:
    """(quantity-weighted average price per auction date, std of auctioneer average price around the day's average)."""
    d = pd.read_excel(path, sheet_name="Original Data")
    d["date"] = pd.to_datetime(d["Date of Auction"])
    d = d.dropna(subset=["Avg.Price (Rs./Kg)", "Qty Sold (Kgs)"])
    d = d[d["Qty Sold (Kgs)"] > 0].copy()
    d["pq"] = d["Avg.Price (Rs./Kg)"] * d["Qty Sold (Kgs)"]
    g = d.groupby("date").agg(pq=("pq", "sum"), q=("Qty Sold (Kgs)", "sum"), n=("Auctioneer", "nunique"))
    g["avg"] = g.pq / g.q
    d = d.join(g[["avg", "n"]], on="date")
    m = d[d.n >= 2]
    s_day = float((m["Avg.Price (Rs./Kg)"] / m["avg"] - 1.0).std()) if len(m) else 0.0
    return g["avg"].sort_index(), s_day


def move_series_from_price(price: pd.Series, hold_days: int = 30) -> pd.Series:
    """Dated price moves over hold_days calendar days; raw drift included."""
    daily = price.resample("D").last().ffill()
    return (daily.shift(-hold_days) / daily - 1.0).dropna()


def moves_from_price(price: pd.Series, hold_days: int = 30) -> np.ndarray:
    """Compatibility array form of move_series_from_price()."""
    return move_series_from_price(price, hold_days).values


def e_grid(n: int, e_min: float, e_max: float, spacing: str = "log") -> np.ndarray:
    if n == 1:
        return np.array([e_min])
    _cv = os.environ.get("PM_E_CURVE", "")          # ADDED 2026-11-19: the design_config default-probability curve: e_i = E_MIN + (E_MAX - E_MIN) x expm1(c (i+1)/n) / expm1(c), i = 0..n-1, c = 12.1062 (TYPE_PROBABILITY_CURVATURE); a smaller c (for example 4) flattens the start
    if _cv:
        _c = float(_cv)
        _arr = np.array([e_min + (e_max - e_min) * float(np.expm1(_c * (i + 1) / n) / np.expm1(_c)) for i in range(n)])   # exactly the design_config formula (type_default_extras.probability_grid); last = E_MAX
        _from = int(float(os.environ.get("PM_E_FROM", "0") or 0))      # ADDED 2026-11-19 (user): exposure applies only from wholesaler number PM_E_FROM (1-based) upward; wholesalers 1..PM_E_FROM-1 have exposure 0 (never default)
        if _from > 1:
            _arr[:_from - 1] = 0.0
        return _arr
    _pw = os.environ.get("PM_E_POWER", "")          # ADDED 2026-11-19: power curve, e_i = E_MIN + (E_MAX - E_MIN) x (i/(n-1))^p. p > 1: most wholesalers absorb a fall, a few are very exposed; p < 1: most are exposed.
    if _pw:
        return e_min + (e_max - e_min) * (np.arange(n) / (n - 1)) ** float(_pw)
    if spacing == "linear":
        return np.linspace(e_min, e_max, n)
    return e_min * (e_max / e_min) ** (np.arange(n) / (n - 1))


def scenario_vol(m: float, vols) -> float:
    return vols[0] if m < 0.035 else (vols[1] if m < 0.075 else vols[2])


def hedge_grid(n: int, h_min: float, h_max: float, curvature: float) -> np.ndarray:
    """Descending hedge-coverage curve; curvature 1 is linear."""
    if not (0.0 <= h_min <= h_max <= 1.0) or curvature <= 0.0:
        raise ValueError("Hedge coverage needs 0 <= min <= max <= 1 and positive curvature")
    if n == 1:
        return np.array([h_max])
    rank = np.arange(n, dtype=float) / (n - 1)
    return h_min + (h_max - h_min) * (1.0 - rank) ** curvature


def install(e_min: float = 0.05, e_max: float = 1.5, vols=(0.5, 1.0, 1.5), keep_drift: bool = False,
            data_path: str = DATA_PATH, hold_days: int = 30, expected_drift: bool = False,
            drift_all: bool = False, risk_premium: float = 0.0, spacing: str = "log",
            tenor_moves: bool = False, basis_risk: bool = False) -> None:
    if _S["installed"]:
        return
    _S["installed"] = True
    if drift_all:
        expected_drift = True
    if expected_drift:
        keep_drift = True
    data_path = os.environ.get("PM_PRICE_DATA", data_path)
    hold_days = int(os.environ.get("PM_HOLD_DAYS", hold_days))
    if hold_days <= 0:
        raise ValueError("PM_HOLD_DAYS must be positive")
    price, s_day = load_price(data_path)
    tenors = TENORS if tenor_moves else (hold_days,)
    for t in set(tenors) | {hold_days}:
        rs = move_series_from_price(price, t)
        r = rs.values
        _S["R"][t], _S["DATES"][t] = r, rs.index
        _S["MU"][t], _S["SIG"][t] = float(r.mean()), float(r.std())
    basis_sd = float(np.sqrt(2.0) * s_day) if basis_risk else 0.0
    hedge_mode = os.environ.get("PM_HEDGE_MODE", "0") == "1"
    h_min = float(os.environ.get("PM_HEDGE_MIN", "0.05"))
    h_max = float(os.environ.get("PM_HEDGE_MAX", "0.90"))
    h_curve = float(os.environ.get("PM_HEDGE_CURVE", "1.5"))
    h_effectiveness = float(os.environ.get("PM_HEDGE_EFFECTIVENESS", "1.0"))
    h_cost_linear = float(os.environ.get("PM_HEDGE_COST_LINEAR", "0.003"))
    h_cost_quadratic = float(os.environ.get("PM_HEDGE_COST_QUADRATIC", "0.0"))
    if not 0.0 <= h_effectiveness <= 1.0:
        raise ValueError("PM_HEDGE_EFFECTIVENESS must be between 0 and 1")
    _S.update(e_min=e_min, e_max=e_max, vols=tuple(vols), drift=("all" if drift_all else ("e" if expected_drift else "none")),
              centre_zero=bool(keep_drift and not expected_drift), lam=float(risk_premium), spacing=spacing,
              tenor_moves=bool(tenor_moves), hold=hold_days, basis_sd=basis_sd, hedge_mode=hedge_mode,
              h_min=h_min, h_max=h_max, h_curve=h_curve, h_effectiveness=h_effectiveness,
              h_cost_linear=h_cost_linear, h_cost_quadratic=h_cost_quadratic)
    mu30 = _S["MU"][hold_days]
    print(f"Price-margin model: {len(_S['R'][hold_days])} daily price windows; mean {hold_days}-day move {mu30*100:+.2f}%, std "
          f"{_S['SIG'][hold_days]*100:.1f}%; e from {e_min:g} to {e_max:g} ({spacing}-spaced); volatility multiplier low/med/high = {tuple(vols)}"
          + (f"; moves over each loan's own tenor 15-45 days (30-day mean {mu30*100:+.2f}%, 15-day {_S['MU'][15]*100:+.2f}%, "
             f"45-day {_S['MU'][45]*100:+.2f}%)" if tenor_moves else "")
          + (f"; wholesaler-specific price difference N(0, {basis_sd*100:.2f}%) x e per loan" if basis_risk else "")
          + (f"; EXPECTED margin includes drift {'for every wholesaler' if drift_all else 'x e'}" if expected_drift else "")
          + (f"; risk premium lambda={risk_premium:g}" if risk_premium else ""), flush=True)
    if hedge_mode:
        print(f"Price-induced-default hedge mode: coverage {h_min:.0%}-{h_max:.0%}, curve {h_curve:g}, "
              f"effectiveness {h_effectiveness:.0%}, cost={h_cost_linear:.3%}*h + {h_cost_quadratic:.3%}*h^2; "
              "no exogenous borrower-default probability", flush=True)

    def tkey(tenor: int) -> int:
        return int(min(max(tenor, 15), 45)) if _S["tenor_moves"] else _S["hold"]

    def exp_margin(b, t: int) -> float:
        if _S["hedge_mode"]:
            h = float(getattr(b, "_pm_h", 0.0))
            residual = max(0.0, 1.0 - _S["h_effectiveness"] * h)
            # Hedging exchanges historical upside for protection. A fully
            # hedged wholesaler keeps the base margin; an unhedged wholesaler
            # receives the pre-run historical expected upward margin.
            unhedged_expected = float(os.environ.get(
                "PM_HEDGE_UNHEDGED_EXPECTED_MARGIN", str(_S["EXP_POS"][t])
            ))
            return b._pm_base + residual * (unhedged_expected - b._pm_base)
        m = b._pm_base
        if _S["drift"] == "all":
            m += _S["MU"][t]
        elif _S["drift"] == "e":
            m += b._pm_e * _S["MU"][t]
        if _S["lam"]:
            m += _S["lam"] * b._pm_e * _S["SIG"][t]
        if os.environ.get("PM_EXPECT_UP", "0") == "1":      # ADDED 2026-11-19: the wholesaler expects 2% + the average price RISE (mean of the positive 30-day moves, all days; same for everyone); no expectation of falls
            if t not in _S.setdefault("UPM", {}):
                _S["UPM"][t] = float(np.maximum(_S["R"][t], 0.0).mean())
            m += _S["UPM"][t]
        return m

    import run_exp
    orig_run = run_exp.run_simulation

    def run_simulation(**kw):
        counts = kw.get("shock_profile_counts") or {}
        n = max(1, sum(counts.values()))
        m = (counts.get("medium", 0) * kw.get("medium_shock_probability", 1.0)
             + counts.get("high", 0) * kw.get("high_shock_probability", 1.0)) / n
        _S["vol"] = scenario_vol(m, _S["vols"])
        rng = random.Random(int(kw.get("seed", 0)) * 7919 + 13)
        L = len(_S["R"][_S["hold"]])
        fixed_start = os.environ.get("PM_PRICE_START_DATE", "").strip()
        if fixed_start:
            target = pd.Timestamp(fixed_start)
            dates = _S["DATES"][_S["hold"]]
            start = int(dates.searchsorted(target, side="left"))
            if start >= L:
                raise ValueError(f"PM_PRICE_START_DATE {fixed_start} is after the usable price history")
            needed = int(kw.get("days", 0)) + max(TENORS) + 1
            if start + needed >= L:
                last_start = dates[max(0, L - needed - 1)].date()
                raise ValueError(f"Price period starting {fixed_start} is too late for this run; use {last_start} or earlier")
            _S["start"], _S["wrap"] = start, False
            print(f"Fixed historical price path starts {dates[start].date()}; wraparound disabled", flush=True)
        else:
            _S["start"] = rng.randrange(0, max(1, L - 400))
            _S["wrap"] = True
            target = _S["DATES"][_S["hold"]][_S["start"]]
        # Estimate expected margins only from price windows fully observed
        # before the simulated historical path begins.
        for t in set(tenors) | {hold_days}:
            dates_t = _S["DATES"][t]
            complete_before_start = dates_t + pd.to_timedelta(t, unit="D") < target
            historical = _S["R"][t][complete_before_start]
            if len(historical) < 30:
                raise ValueError(
                    f"Only {len(historical)} completed historical {t}-day price windows precede "
                    f"{pd.Timestamp(target).date()}; choose a later price start date"
                )
            _S["EXP_POS"][t] = float(np.maximum(historical, 0.0).mean())
            _S["EXP_NEG"][t] = float(np.maximum(-historical, 0.0).mean())
        print(
            f"Expected-margin history ends before {pd.Timestamp(target).date()}: "
            f"E[R+]={_S['EXP_POS'][hold_days]*100:.3f}%, "
            f"E[R-]={_S['EXP_NEG'][hold_days]*100:.3f}%",
            flush=True,
        )
        _S["e_grid"] = e_grid(n, _S["e_min"], _S["e_max"], _S["spacing"])
        _S["perm"] = list(range(n))
        rng.shuffle(_S["perm"])
        _S["h_grid"] = hedge_grid(n, _S["h_min"], _S["h_max"], _S["h_curve"])
        _S["h_perm"] = list(range(n))
        random.Random(int(kw.get("seed", 0)) * 15485863 + 43).shuffle(_S["h_perm"])
        _S["idx"] = 0
        _S["e_by_name"] = {}
        _S["h_by_name"] = {}
        _S["rng"] = random.Random(int(kw.get("seed", 0)) * 104729 + 7)      # private stream for the basis draws
        return orig_run(**kw)

    run_exp.run_simulation = run_simulation

    orig_init = sim.Borrower.__init__

    def borrower_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        grid, perm = _S["e_grid"], _S["perm"]
        i = _S["idx"]
        _S["idx"] += 1
        self._pm_e = float(grid[perm[i % len(perm)]]) if grid is not None else 1.0
        h_grid_, h_perm = _S["h_grid"], _S["h_perm"]
        self._pm_h = float(h_grid_[h_perm[i % len(h_perm)]]) if h_grid_ is not None else 0.0
        _S["e_by_name"][self.name] = self._pm_e
        _S["h_by_name"][self.name] = self._pm_h
        self._pm_base = float(self.margin)
        self._pm_day = 0
        self._pm_t = _S["hold"]
        self.margin = exp_margin(self, _S["hold"])        # expected margin at the reference tenor (used outside acceptance)

    sim.Borrower.__init__ = borrower_init

    orig_accept = sim.Borrower.decide_accept_loan

    def decide_accept_loan(self, tenor, lot_amount, offered_apr, score=None, threshold=None):
        keep = self.margin
        t = tkey(tenor)
        self.margin = exp_margin(self, t)
        try:
            if (_S["hedge_mode"]
                    and os.environ.get("PM_HEDGE_ADJUST_ACCEPTANCE", "0") == "1"):
                base_threshold = (float(threshold) if threshold is not None
                                  else float(os.environ.get("FIXED_ACCEPTANCE_THRESHOLD", "0.01")))
                profit_share = float(os.environ.get("PM_HEDGE_EXPECTED_PROFIT_SHARE", "0.5"))
                threshold = max(base_threshold, profit_share * max(0.0, float(self.margin)))
            return orig_accept(self, tenor, lot_amount, offered_apr, score=score, threshold=threshold)
        finally:
            self.margin = keep

    sim.Borrower.decide_accept_loan = decide_accept_loan

    orig_rp = sim.repayment_process

    def repayment_process(env, loan, *args, **kwargs):
        loan.borrower._pm_day = int(env.now)
        loan.borrower._pm_t = tkey(getattr(loan, "tenor_days", _S["hold"]))
        return orig_rp(env, loan, *args, **kwargs)

    sim.repayment_process = repayment_process

    sim.Borrower.shock_probability = property(lambda b: 1.0)

    def _range(b):
        t = b._pm_t
        R = _S["R"][t]
        move_index = _S["start"] + b._pm_day
        if _S["wrap"]:
            move_index %= len(R)
        elif move_index >= len(R):
            raise RuntimeError("Fixed historical price path exhausted; shorten the run or choose an earlier start date")
        move = float(R[move_index])
        centre = 0.0 if _S["centre_zero"] else _S["MU"][t]
        basis = _S["rng"].gauss(0.0, _S["basis_sd"]) if _S["basis_sd"] > 0 and _S["rng"] is not None else 0.0
        x_ = _S["vol"] * (move - centre) + basis
        if _S["hedge_mode"]:
            h = float(getattr(b, "_pm_h", 0.0))
            residual = max(0.0, 1.0 - _S["h_effectiveness"] * h)
            # Expected upside is fixed before the run. Realised negative price
            # moves reduce only the residual unhedged share; positive moves are
            # not added again.
            downside_scale = (1.0 if os.environ.get("PM_HEDGE_COVERAGE_ONLY_DOWNSIDE", "0") == "1"
                              else b._pm_e)
            m = exp_margin(b, t) + residual * downside_scale * min(x_, 0.0)
        elif os.environ.get("PM_UP_COMMON", "0") == "1":      # ADDED 2026-11-19: a price RISE lifts every wholesaler's margin by the same amount; only a FALL is scaled by the wholesaler's exposure e_i
            m = exp_margin(b, t) + max(x_, 0.0) + b._pm_e * min(x_, 0.0)
        else:
            m = exp_margin(b, t) + b._pm_e * x_
        m = max(-1.0, m)
        return (m, m)

    sim.Borrower.shock_multiplier_range = property(_range)

    import wholesaler_profit_extras as wpe
    wpe.install(lambda: dict(_S.get("e_by_name", {})), lambda: dict(_S.get("h_by_name", {})))

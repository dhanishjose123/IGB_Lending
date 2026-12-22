"""Design B: wholesaler TYPES with a default probability (off unless install() is called). No price model.

 * Margin: fixed. Every loan that does not default earns the base margin (the simulator's 2%, or --type-model base margin).
 * TYPE_SHOCK_FREE wholesalers have p_i = 0. The rest follow an exponential grid in configured bands;
   which wholesaler gets which p_i is a seeded shuffle. The grid is the same in each scenario by default.
 * When TYPE_SCALE_TO_TARGET is enabled, the grid is rescaled to the scenario's target mean.
 * A loan defaults with probability p_i,s (independent draw per loan). A defaulting wholesaler's sale proceeds are
   (1 - LGD) x principal plus the interest due, so the lender's unrecovered principal is about LGD x principal.
   A wholesaler that does not default repays in full.
 * Acceptance: the wholesaler does not know his own default draw; he accepts if base margin x lot > interest (existing rule).

Spec string (command line --type-model):  "p_min,p_max,LGD,target_low,target_med,target_high[,base_margin[,q_lo,q_hi,v_low,v_med,v_high]]"
  fixed loss:        "0.005,0.15,0.05,0.02,0.05,0.10"
  data-anchored shock (like the first design): add ",0.02,25,55,0.71,0.82,1.37": when a loan defaults, its realised margin is
    -(v x drop), drop ~ Uniform(percentile q_lo, percentile q_hi) of the historical 30-day price FALLS (cardamom_price_data_updated.xlsx),
    v = volatility multiplier of the scenario. LGD is then ignored.
The scenario is read from shock_profile_counts: 2 stressed wholesalers = low, 3 = medium, 5 = high (design_config grid).
"""
from __future__ import annotations

import math
import os
import random

import egt_apr_simulation as sim
import design_config as dcfg

_S = {"installed": False}


def parse(spec: str) -> dict:
    v = [float(x) for x in spec.split(",") if x.strip()]
    if len(v) not in (6, 7, 12):
        raise SystemExit('--type-model needs "p_min,p_max,LGD,target_low,target_med,target_high[,base_margin[,q_lo,q_hi,v_low,v_med,v_high]]"')
    out = dict(p_min=v[0], p_max=v[1], lgd=v[2], targets=tuple(v[3:6]), base=(v[6] if len(v) >= 7 else None), q=None)
    if len(v) == 12:
        out["q"] = (v[7], v[8])
        out["vols"] = tuple(v[9:12])
    return out


def scenario_index(counts: dict) -> int:
    stressed = sum(v for k, v in (counts or {}).items() if k != "none")
    return 0 if stressed <= 2 else (1 if stressed <= 3 else 2)


def probability_grid(n: int, free: int, p_min: float, p_max: float, curvature: float,
                     band_uppers: tuple[float, ...] = (1.0,)) -> list[float]:
    if (not 0 <= free <= n or not 0 <= p_min <= p_max <= 1 or curvature <= 0
            or not band_uppers or band_uppers[-1] != 1.0
            or any(not 0 < upper <= 1 or upper <= lower
                   for lower, upper in zip((0.0, *band_uppers[:-1]), band_uppers))):
        raise ValueError("Invalid wholesaler probability-grid settings")
    active = n - free
    sizes = [active // len(band_uppers) + (band < active % len(band_uppers))
             for band in range(len(band_uppers))]
    grid = [0.0] * free
    lower = p_min
    for fraction, size in zip(band_uppers, sizes):
        upper = p_min + (p_max - p_min) * fraction
        grid.extend(lower + (upper - lower) * math.expm1(curvature * (i + 1) / size)
                    / math.expm1(curvature) for i in range(size))
        lower = upper
    return grid


def install(spec: str) -> None:
    if _S["installed"]:
        return
    _S["installed"] = True
    cfg = parse(spec)
    _S.update(cfg)
    if cfg["q"]:
        import numpy as np
        import price_margin_extras as pme
        price, _ = pme.load_price()
        moves = pme.moves_from_price(price, 30)
        falls = -moves[moves < 0]
        cfg["drop_lo"], cfg["drop_hi"] = (float(np.percentile(falls, q)) for q in cfg["q"])
        print(f"Data-anchored shock: drop ~ U({cfg['drop_lo']:.2%}, {cfg['drop_hi']:.2%}) = percentiles {cfg['q'][0]:g}-{cfg['q'][1]:g} of "
              f"{len(falls)} historical 30-day price falls, times volatility multiplier {cfg['vols']}", flush=True)
    if getattr(dcfg, "TYPE_SHOCK_FREE", 0):
        print(f"Type model: {dcfg.TYPE_SHOCK_FREE} wholesalers shock-free, the other {50 - dcfg.TYPE_SHOCK_FREE} spread from "
              f"{cfg['p_min']:.2%} to {cfg['p_max']:.2%} in bands {dcfg.TYPE_PROBABILITY_BAND_UPPER_FRACTIONS} "
              f"with exponential curvature {dcfg.TYPE_PROBABILITY_CURVATURE:g}; "
              f"rescaled to scenario targets: {dcfg.TYPE_SCALE_TO_TARGET}", flush=True)
    print(f"Type model (Design B): per-loan shock probability up to {cfg['p_max']:.1%}; loss given default "
          f"{cfg['lgd']:.0%}" + (f", base margin {cfg['base']:.2%}" if cfg["base"] is not None else ""), flush=True)

    import run_exp
    orig_run = run_exp.run_simulation

    def run_simulation(**kw):
        counts = kw.get("shock_profile_counts") or {}
        n = max(1, sum(counts.values()))
        free = int(getattr(dcfg, "TYPE_SHOCK_FREE", 0))
        base = probability_grid(n, free, cfg["p_min"], cfg["p_max"], dcfg.TYPE_PROBABILITY_CURVATURE,
                                dcfg.TYPE_PROBABILITY_BAND_UPPER_FRACTIONS)
        mean = sum(base) / n
        s = scenario_index(counts)
        # CHANGED 2026-10-31: with TYPE_SHOCK_FREE > 0 and TYPE_SCALE_TO_TARGET False the probabilities are NOT rescaled
        # to the scenario target, so every scenario has the same wholesalers (scenarios differ in loss size only).
        k = cfg["targets"][s] / mean if getattr(dcfg, "TYPE_SCALE_TO_TARGET", True) else float(getattr(dcfg, "TYPE_PROBABILITY_SCALE", 1.0))   # ADDED 2026-11-05: TYPE_PROBABILITY_SCALE (default 1.0 = unchanged) multiplies the grid for the robustness stage
        rng = random.Random(int(kw.get("seed", 0)) * 7919 + 29)
        perm = list(range(n))
        rng.shuffle(perm)
        _S.update(p_grid=[min(1.0, k * base[j]) for j in perm], idx=0, p_by_name={}, scenario=s, k=k)
        # ADDED 2026-12-16: borrowers who change over the year (TYPE_DRIFT=gradual|sudden; unset = fixed risk, as before).
        # The end-of-year risks are the SAME grid dealt to the wholesalers again, so some improve, some get worse and the
        # population's mean risk does not change. Uses its own random stream, so nothing else in the run moves.
        drift = os.environ.get("TYPE_DRIFT", "")
        if drift not in ("", "gradual", "sudden", "quarterly"):
            raise SystemExit("TYPE_DRIFT must be gradual, sudden or quarterly")
        # ADDED 2026-12-16: quarterly = a new state every 91 days. TYPE_QUARTER_REDEAL=1: the same risks are dealt to the wholesalers
        # again (who is risky changes). TYPE_QUARTER_SCALE="a,b,c,d": every probability is multiplied by that quarter's factor
        # (the whole market changes). Own random streams, so nothing else in the run moves.
        scales = [float(x) for x in os.environ.get("TYPE_QUARTER_SCALE", "1,1,1,1").split(",")]
        redeal = os.environ.get("TYPE_QUARTER_REDEAL", "0") == "1"
        quarter_perms = [list(range(n))]
        for q in range(1, 4):
            pq = list(range(n))
            if redeal:
                random.Random(int(kw.get("seed", 0)) * 6007 + 101 + q).shuffle(pq)
            quarter_perms.append(pq)
        # TYPE_PERIOD_DAYS = length of a state (default 91); TYPE_PERIODS = how many states, the last one lasts to the end
        _S.update(period=float(os.environ.get("TYPE_PERIOD_DAYS", "91")), periods=min(4, int(os.environ.get("TYPE_PERIODS", "4"))))
        _S.update(q_grids=[[min(1.0, scales[q] * k * base[perm[quarter_perms[q][i]]]) for i in range(n)] for q in range(4)])
        perm_end = list(range(n))
        random.Random(int(kw.get("seed", 0)) * 6007 + 101).shuffle(perm_end)
        _S.update(drift=drift, p_grid_end=[min(1.0, k * base[j]) for j in perm_end])
        if cfg["q"]:
            _S["v"] = cfg["vols"][s]
        return orig_run(**kw)

    run_exp.run_simulation = run_simulation

    orig_init = sim.Borrower.__init__

    def borrower_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        grid = _S.get("p_grid") or [cfg["targets"][1]]
        self._td_p = float(grid[_S.get("idx", 0) % len(grid)])
        end = _S.get("p_grid_end") or grid
        self._td_p_end = float(end[_S.get("idx", 0) % len(end)])
        self._td_day = 0.0
        qg = _S.get("q_grids") or [grid] * 4
        self._td_q = [float(g[_S.get("idx", 0) % len(g)]) for g in qg]
        _S["idx"] = _S.get("idx", 0) + 1
        _S.setdefault("p_by_name", {})[self.name] = self._td_p
        self._td_int = 0.0
        if cfg["base"] is not None:
            self.margin = float(cfg["base"])

    sim.Borrower.__init__ = borrower_init

    orig_rp = sim.repayment_process

    def repayment_process(env, loan, *args, **kwargs):
        loan.borrower._td_day = float(env.now)                  # the default is drawn when the loan is issued
        loan.borrower._td_int = (loan.apr / 100.0) * (getattr(loan, "tenor_days", 30) / 365.0)
        return orig_rp(env, loan, *args, **kwargs)

    sim.repayment_process = repayment_process

    def _probability(b):
        p0 = getattr(b, "_td_p", 0.0)
        drift = _S.get("drift", "")
        if not drift:
            return p0
        p1 = getattr(b, "_td_p_end", p0)
        day = getattr(b, "_td_day", 0.0)
        horizon = float(os.environ.get("TYPE_DRIFT_DAYS", "365"))
        if drift == "quarterly":
            return b._td_q[min(_S["periods"] - 1, int(day // _S["period"]))]
        if drift == "sudden":
            return p1 if day > horizon / 2 else p0
        return p0 + (p1 - p0) * min(1.0, max(0.0, day / horizon))

    sim.Borrower.shock_probability = property(_probability)

    def _range(b):
        if cfg["q"]:
            v = _S.get("v", 1.0)
            return (-v * cfg["drop_hi"], -v * cfg["drop_lo"])        # realised margin on a default draw
        m = -cfg["lgd"] + getattr(b, "_td_int", 0.0)      # proceeds = (1 - LGD + interest) x principal
        return (m, m)

    sim.Borrower.shock_multiplier_range = property(_range)
    sim.Borrower.up_shock_probability = 0.0

    import wholesaler_profit_extras as wpe
    wpe.install(lambda: dict(_S.get("p_by_name", {})))

"""Wider APR range (off unless install() is called). Example: --apr-max 36 gives APRs from 3% to 36%.

What it stretches from the design range [3, 15] to [3, apr_max]:
  * the offered-APR ceiling (cfg.APR_MAX, every lender's max_apr / max_offer_apr),
  * the five Smooth RL curves (each rate x is mapped linearly: 3 + (x - 3) * (apr_max - 3) / 12),
  * the SimpleUtil line (low 3% at zero utilisation, apr_max at full utilisation) unless --tuned-linear was given.
Not changed: fixed-rate lenders (set with --fixed-rates), the screening premium range (-2 .. +10 points; the final
APR is clamped to [3, apr_max]), the wholesaler acceptance rule (which still rejects loans whose interest leaves
the wholesaler less than 1% of the lot).
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

import design_config as cfg
import egt_apr_simulation as sim

_DONE = [False]
OLD_MAX = 15.0
_UCB1_STATE = {"path": None, "financier": None, "registered": False}
# UCB1 state is (utilisation bin, net-profit bin) = 2 integers; saved tables with any other state
# length are skipped on load.
_UCB1_STATE_LEN = 2


def _env_true(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes")


_UCB1_SCHEMA = "ucb1_profit_pct_netprofit_v6_step0p1_loss_and_tail_bins"
if _env_true("NET_LOSS_STATE"):
    _UCB1_SCHEMA += "_netloss"
if _env_true("TENOR_STATE"):
    _UCB1_SCHEMA += "_tenor"


def _load_ucb1_state(path: Path) -> dict[tuple[int, ...], dict[float, tuple[float, int]]]:
    """Load either the compact carried state or an existing full Q-table export."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if "states" in payload:
        schema = payload.get("schema")
        if schema and schema != _UCB1_SCHEMA:
            raise ValueError(
                f"Incompatible UCB1 state schema in {path}: {schema!r}; "
                f"expected {_UCB1_SCHEMA!r}. Start with a fresh state file."
            )
        source = payload["states"]
        return {
            sim.parse_state_key(state): {
                float(rate): (float(item["q"]), int(item["n"]))
                for rate, item in rates.items()
                if int(item.get("n", 0)) > 0
            }
            for state, rates in source.items()
            if len(sim.parse_state_key(state)) == _UCB1_STATE_LEN
        }

    tables = payload.get("Fin_UCB1", {})
    q_by_state = tables.get("pure_ucb1_q", {})
    n_by_state = tables.get("pure_ucb1_visit_counts", {})
    out: dict[tuple[int, ...], dict[float, tuple[float, int]]] = {}
    for state_key, q_values in q_by_state.items():
        state = sim.parse_state_key(state_key)
        if len(state) != _UCB1_STATE_LEN:
            continue
        counts = n_by_state.get(state_key, {})
        observed = {
            float(rate): (float(q), int(counts.get(rate, 0)))
            for rate, q in q_values.items()
            if q is not None and int(counts.get(rate, 0)) > 0
        }
        if observed:
            out[state] = observed
    return out


def _save_ucb1_state() -> None:
    path = _UCB1_STATE["path"]
    financier = _UCB1_STATE["financier"]
    if path is None or financier is None:
        return
    states = {}
    for state, q_values in financier.pure_ucb1_q.items():
        counts = financier.pure_ucb1_visit_counts.get(state, {})
        observed = {
            f"{rate:g}": {"q": float(q), "n": int(counts.get(rate, 0))}
            for rate, q in q_values.items()
            if int(counts.get(rate, 0)) > 0
        }
        if observed:
            states[sim.state_key(state)] = observed
    payload = {
        "schema": _UCB1_SCHEMA,
        "reward": "mean_realized_profit_percentage_per_closed_loan",
        "states": states,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def stretch(x: float, apr_min: float, apr_max: float, old_max: float = OLD_MAX) -> float:
    return apr_min + (x - apr_min) * (apr_max - apr_min) / (old_max - apr_min)


def install(apr_max: float) -> None:
    if _DONE[0]:
        return
    _DONE[0] = True
    lo = float(cfg.APR_MIN)
    _lo_env = os.environ.get("APR_MIN_OVERRIDE", "").strip()      # ADDED 2026-11-19: price-exposure design uses APR 6%..apr_max (launcher -AprMin / -AprMax)
    if _lo_env:
        lo = float(_lo_env)
        cfg.APR_MIN = lo
    old_curves = tuple(cfg.APR_SMOOTH_CURVES)
    curves = tuple((stretch(a, lo, apr_max), stretch(b, lo, apr_max)) for a, b in old_curves)
    cfg.APR_MAX = float(apr_max)
    cfg.APR_SMOOTH_CURVES = curves
    # discrete RL (--discrete-rl): the same linear stretch for the per-state APR points
    old_sets = dict(cfg.APR_STATE_ACTION_SETS or {})
    new_sets = {k: tuple(round(stretch(x, lo, apr_max), 2) for x in v) for k, v in old_sets.items()}
    new_actions = tuple(round(stretch(x, lo, apr_max), 2) for x in cfg.APR_ACTIONS)
    if abs(apr_max - 36.0) < 1e-9:      # chosen round points for the 3-36% range
        # 4 utilisation states (cuts 25/50/75%), 5 APR points per state
        new_sets = {0: (3.0, 5.0, 6.0, 7.0, 9.0), 1: (10.0, 12.0, 14.0, 16.0, 18.0), 2: (19.0, 21.0, 23.0, 25.0, 27.0), 3: (28.0, 30.0, 32.0, 34.0, 36.0)}
        cfg.APR_UTILIZATION_BUCKET_CUTS = (0.25, 0.50, 0.75)
        new_actions = tuple(sorted(x for v in new_sets.values() for x in v))
    if abs(apr_max - 15.0) < 1e-9:      # 3-15% range: 3 utilisation states, 4 APR points each
        new_sets = {0: (3.0, 4.0, 5.0, 6.0), 1: (7.0, 8.0, 9.0, 10.0), 2: (12.0, 13.0, 14.0, 15.0)}
        new_actions = tuple(sorted(x for v in new_sets.values() for x in v))
    if abs(apr_max - 30.0) < 1e-9:      # Full grid shared by every discrete state.
        # UCB1 experiments request the integer 3-30 grid. Other learners
        # retain the established 3,5,...,29 grid when using --apr-max 30.
        ucb1_grid_3_30 = os.environ.get("UCB1_APR_GRID_3_30") == "1"
        # new_sets stays {} (falsy), so
        # actions_for_state() in egt_apr_simulation.py falls through to the full
        # action grid for every state, with no per-state restriction.
        if ucb1_grid_3_30:
            new_actions = tuple(float(a) for a in range(3, 31))
        else:
            new_actions = tuple(float(a) for a in range(3, 31, 2))
        new_sets = {}
    if abs(apr_max - 15.0) < 1e-9 and os.environ.get("APR_DISCRETE_STATES") == "4":
        # 3-15% range, 4 utilisation states (cuts 25/50/75%), 4 APR points per state
        new_sets = {0: (3.0, 4.0, 5.0, 6.0), 1: (6.0, 7.0, 8.0, 9.0), 2: (9.0, 10.0, 11.0, 12.0), 3: (12.0, 13.0, 14.0, 15.0)}
        cfg.APR_UTILIZATION_BUCKET_CUTS = (0.25, 0.50, 0.75)
        new_actions = tuple(sorted(x for v in new_sets.values() for x in v))
    cfg.APR_STATE_ACTION_SETS = new_sets
    cfg.APR_ACTIONS = new_actions
    import adaptive_extras
    if _lo_env:
        adaptive_extras.RULE_LINEAR_TUNED = (lo, float(min(apr_max, 100.0)))      # SimpleUtil line never above 100% even when the cap is removed
    elif tuple(adaptive_extras.RULE_LINEAR_TUNED) == (lo, OLD_MAX):
        adaptive_extras.RULE_LINEAR_TUNED = (lo, float(apr_max))
    adaptive_extras.RULE_RATES = (lo, (lo + apr_max) / 2.0, float(apr_max))
    adaptive_extras.RULE_RATES_TUNED = adaptive_extras.RULE_RATES

    orig_init = sim.Financier.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.max_apr = float(apr_max)
        self.max_offer_apr = float(apr_max)
        if _lo_env:
            self.min_apr = lo
            self.min_offer_apr = lo
        self.pure_rl_smooth_curves = curves
        self.pure_rl_apr_actions = new_actions
        if self.apr_strategy == "pure_ucb1":
            if os.environ.get("UCB1_APR_GRID_3_30") == "1":
                self.min_apr = 3.0
                self.min_offer_apr = 3.0
            state_path = os.environ.get("UCB1_STATE_PATH")
            if state_path:
                prior = _load_ucb1_state(Path(state_path))
                self.pure_ucb1_q = {}
                self.pure_ucb1_visit_counts = {}
                for state, entries in prior.items():
                    self.pure_ucb1_q[state] = {rate: 0.0 for rate in new_actions}
                    self.pure_ucb1_visit_counts[state] = {rate: 0 for rate in new_actions}
                    for rate, (q, count) in entries.items():
                        if rate in self.pure_ucb1_q[state]:
                            self.pure_ucb1_q[state][rate] = q
                            self.pure_ucb1_visit_counts[state][rate] = count
                _UCB1_STATE["path"] = Path(state_path)
                _UCB1_STATE["financier"] = self
                if not _UCB1_STATE["registered"]:
                    atexit.register(_save_ucb1_state)
                    _UCB1_STATE["registered"] = True
                pairs = sum(len(entries) for entries in prior.values())
                print(f"UCB1 state warm-start: {len(prior)} states, {pairs} observed pairs loaded from {state_path}", flush=True)

    sim.Financier.__init__ = init
    print(f"APR range {lo:g}% to {apr_max:g}%; Smooth RL curves: "
          + ", ".join(f"({a:.1f}->{b:.1f})" for a, b in curves)
          + f"; discrete RL points per utilisation state: {new_sets}", flush=True)

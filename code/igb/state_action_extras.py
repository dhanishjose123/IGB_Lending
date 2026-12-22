"""State-aware Smooth RL base-rate learner (off unless install() is called).

Stage context: Stage 1a-style experiment on the structure of the RL learner's state-action pairs.

In the standard design the Smooth RL lender keeps ONE Q-value per APR curve (a multi-armed bandit
over the curves); utilisation only enters inside the chosen straight-line curve. This module gives
the learner a small STATE, so that it keeps one Q-value per (state, curve) pair:

    state "util"     3 states: utilisation below UTIL_EDGES[0], between the edges, above UTIL_EDGES[1]
    state "default"  2 states: no default among the last RECENT_N closed loans / at least one
    state "both"     6 states: utilisation bucket x default experience
    state "menu"     3 utilisation states (edges MENU_EDGES = 0.33, 0.67), each with its OWN two curves
                     (MENU_CURVES). A curve (low, high) is the APR range ACROSS THAT STATE'S utilisation
                     interval: APR = low + (high - low) * t, t = position of utilisation inside the state.
                     Default menu: state 0 (<0.33): 3->7, 11->15; state 1: 7->11, 11->15; state 2 (>0.67): 11->15 only.
    state "profit"   2 states (cumulative net profit since day 0 below 0 = "in loss", else "in profit"), each with
                     the ORIGINAL 5 curves (3->8, 5->10, 7->12, 9->13, 11->15): baseline plus a loss state.
    state "profitmenu"  2 profit states with DIFFERENT curves: in profit the original 5 curves; in loss only
                     LOSS_CURVES (7->11, 11->15), drawn over the full 0-100% utilisation range like the
                     original curves. Tests whether a lender in loss should quote higher rates.
    state "profit3"  3 states by cumulative net profit / initial capital: profit (>= 0), loss (between 0 and -HEAVY_LOSS),
                     heavy loss (below -HEAVY_LOSS, default 2% of initial capital, env SAE_HEAVY_LOSS). Profit state: the original 5 curves;
                     loss state: LOSS_CURVES (7->11, 11->15); heavy-loss state: HEAVY_CURVES (11->15, 13->15), all over 0-100% utilisation.
    state "menuprofit"  "menu" plus a profit state: 3 utilisation states x 2 profit states = 6 states.
                     Profit state = 1 if the lender's CUMULATIVE net profit since day 0 (capital minus initial capital =
                     all interest and penalty earned minus all default losses) is below 0, else 0. The curve menu depends on the
                     utilisation bucket only; the two profit states keep separate Q-values over the same curves.
    state "none"     original single-state learner (install("none") changes nothing)

Implementation: the Q-table key is state * K + curve, where K is the number of curves. All the
existing code (issue-time update, closure update, lost-bid update, reward variants A-G, Q export)
already works with an integer key, so only two methods are replaced:
    choose_pure_rl_smooth_curve  - epsilon-greedy over the curves of the CURRENT state only
    apr_from_smooth_curve        - decodes the curve from the key (key % K)
The state is read when the quote is made (Financier.utilization is set by update_apr just before)
and is stored with the loan through the key, so the closure reward updates the same (state, curve)
pair that made the quote. Exploration (epsilon schedule), learning rate and rewards are unchanged.

"Recent default experience" uses the most recently issued RECENT_N loans that have closed.
Without install() nothing changes.
"""
from __future__ import annotations

import os
import random

import design_config as cfg
import egt_apr_simulation as sim

MODES = ("none", "util", "default", "both", "menu", "menuprofit", "profit", "profitmenu", "profit3", "util6")
LOSS_CURVES = ((7.0, 11.0), (11.0, 15.0))
HEAVY_CURVES = ((11.0, 15.0), (13.0, 15.0))
HEAVY_LOSS = cfg.RL_HEAVY_LOSS          # heavy loss = cumulative net profit below -2% of initial capital
def _env_curves(name, default):
    v = os.environ.get(name)
    if not v:
        return default
    return tuple(tuple(float(x) for x in pair.split(":")) for pair in v.split(","))


LOSS_CURVES = _env_curves("SAE_LOSS_CURVES", tuple(tuple(float(x) for x in p.split(":")) for p in cfg.RL_LOSS_CURVES.split(",")))      # e.g. "12:18,18:24"
HEAVY_CURVES = _env_curves("SAE_HEAVY_CURVES", tuple(tuple(float(x) for x in p.split(":")) for p in cfg.RL_HEAVY_CURVES.split(",")))   # e.g. "18:24,21:24"
# --- mode "util6": 6 states = utilisation (low < 1/3, mid 1/3-2/3, high >= 2/3) x (profit | loss). Each state has its own FIXED APR options.
U6_EDGES = (1.0 / 3.0, 2.0 / 3.0)
U6_DEFAULT = ("3,4,5,6,7,8,9;6,7,8,9,10,11,12;9,10,11,12,13,14,15;"      # profit: low, mid, high utilisation
              "15,18,21,24,27,30;15,18,21,24,27,30;15,18,21,24,27,30")  # loss:   low, mid, high utilisation
U6_ACTIONS = tuple(tuple(float(x) for x in g.split(",")) for g in os.environ.get("SAE_U6_ACTIONS", cfg.RL_UTIL6_ACTIONS).split(";"))
U6_K = max(len(a) for a in U6_ACTIONS)
U6_HEAVY = float(os.environ.get("SAE_HEAVY_LIMIT", str(cfg.RL_UTIL6_HEAVY_LIMIT)))   # >0 adds a heavy-loss level (rel < -HEAVY): 9 states
U6_LOSS_LIMIT = float(os.environ.get("SAE_LOSS_LIMIT", str(cfg.RL_UTIL6_LOSS_LIMIT)))      # loss state when cumulative profit / initial capital < -LIMIT
def _tie_first() -> bool:
    v = os.environ.get("SAE_TIE_FIRST")
    return (v == "1") if v is not None else bool(cfg.RL_TIE_FIRST)


MENU_EDGES = (0.33, 0.67)
MENU_CURVES = (((3.0, 7.0), (11.0, 15.0)),     # state 0, utilisation < 0.33
               ((7.0, 11.0), (11.0, 15.0)),    # state 1, 0.33 - 0.67
               ((11.0, 15.0),))                # state 2, > 0.67 (one curve: nothing to learn)
UTIL_EDGES = (0.4, 0.7)
RECENT_N = 20

_ORIG_CHOOSE = None
_ORIG_APR = None
_ORIG_PERF = None
_STATE = {"mode": "none"}
COUNTS: dict[tuple[str, int], int] = {}      # (lender, state) -> number of quotes, for reporting


def n_states(mode: str) -> int:
    return {"none": 1, "util": len(UTIL_EDGES) + 1, "default": 2, "both": 6, "menu": 3, "menuprofit": 6, "profit": 2, "profitmenu": 2, "profit3": 3, "util6": 9 if U6_HEAVY > 0 else 6}[mode]


def _util_bucket(u: float) -> int:
    return sum(1 for e in UTIL_EDGES if u >= e)


def _default_flag(fin) -> int:
    seen = 0
    for loan in reversed(fin.loans):
        if loan.closed:
            if loan.is_default:
                return 1
            seen += 1
            if seen >= RECENT_N:
                break
    return 0


def state_of(fin) -> int:
    mode = _STATE["mode"]
    if mode == "none":
        return 0
    u = float(getattr(fin, "utilization", 0.0))
    if mode == "menu":
        return 0 if u < MENU_EDGES[0] else (1 if u < MENU_EDGES[1] else 2)
    if mode == "util6":
        rel = float(getattr(fin, "_sa_net_profit", 0.0)) / max(1.0, float(getattr(fin, "initial_capital", 1.0)))
        b = 0 if u < U6_EDGES[0] else (1 if u < U6_EDGES[1] else 2)
        lv = 2 if (U6_HEAVY > 0 and rel < -U6_HEAVY) else (1 if rel < -U6_LOSS_LIMIT else 0)
        return b + 3 * lv
    if mode == "profit3":
        rel = float(getattr(fin, "_sa_net_profit", 0.0)) / max(1.0, float(getattr(fin, "initial_capital", 1.0)))
        return 0 if rel >= 0.0 else (1 if rel >= -HEAVY_LOSS else 2)
    if mode in ("profit", "profitmenu"):
        return 1 if float(getattr(fin, "_sa_net_profit", 0.0)) < 0.0 else 0
    if mode == "menuprofit":
        b = 0 if u < MENU_EDGES[0] else (1 if u < MENU_EDGES[1] else 2)
        return b * 2 + (1 if float(getattr(fin, "_sa_net_profit", 0.0)) < 0.0 else 0)
    if mode == "util":
        return _util_bucket(u)
    if mode == "default":
        return _default_flag(fin)
    return _util_bucket(u) * 2 + _default_flag(fin)


def install(mode: str, util_edges=None, recent_n=None) -> None:
    global _ORIG_CHOOSE, _ORIG_APR, UTIL_EDGES, RECENT_N
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    _STATE["mode"] = mode
    import os
    global HEAVY_LOSS
    if os.environ.get("SAE_HEAVY_LOSS"):
        HEAVY_LOSS = float(os.environ["SAE_HEAVY_LOSS"])
    if os.environ.get("SAE_UTIL_EDGES"):          # e.g. 0.25,0.5,0.75 -> 4 utilisation states
        util_edges = [float(v) for v in os.environ["SAE_UTIL_EDGES"].split(",")]
    if util_edges:
        UTIL_EDGES = tuple(util_edges)
    if recent_n:
        RECENT_N = int(recent_n)
    if mode == "none":
        return
    _ORIG_CHOOSE = sim.Financier.choose_pure_rl_smooth_curve
    _ORIG_APR = sim.Financier.apr_from_smooth_curve
    menu = mode in ("menu", "menuprofit")
    K0 = max(len(m) for m in MENU_CURVES) if menu else len(cfg.APR_SMOOTH_CURVES)
    global _ORIG_PERF
    _ORIG_PERF = None
    if mode in ("menuprofit", "profit", "profitmenu", "profit3", "util6"):
        _ORIG_PERF = sim.Financier.compute_portfolio_performance

        def perf_wrap(self, *a, **kw):
            perf = _ORIG_PERF(self, *a, **kw)
            self._sa_net_profit = self.capital - self.initial_capital   # cumulative: all interest/penalty earned minus all default losses
            return perf

        sim.Financier.compute_portfolio_performance = perf_wrap

    def choose(self, current_day: int) -> int:
        s = state_of(self)
        if mode == "util6":
            keys = [s * U6_K + c for c in range(len(U6_ACTIONS[s]))]
            for key in keys:
                self.pure_rl_smooth_q.setdefault(key, 0.0)
            COUNTS[(self.name, s)] = COUNTS.get((self.name, s), 0) + 1
            if random.random() < self.effective_apr_epsilon(current_day):
                return random.choice(keys)
            best = max(self.pure_rl_smooth_q[k] for k in keys)
            ties = [k for k in keys if self.pure_rl_smooth_q[k] == best]
            return min(ties) if _tie_first() else ties[len(ties) // 2]
        K = K0 if menu or mode in ("profitmenu", "profit3") else len(self.pure_rl_smooth_curves)
        if mode == "profit3":
            n_curves = K if s == 0 else len((LOSS_CURVES, HEAVY_CURVES)[s - 1])
        elif mode == "profitmenu":
            n_curves = K if s == 0 else len(LOSS_CURVES)
        else:
            n_curves = len(MENU_CURVES[s // 2 if mode == "menuprofit" else s]) if menu else K
        keys = [s * K + c for c in range(n_curves)]
        for key in keys:
            self.pure_rl_smooth_q.setdefault(key, 0.0)
        COUNTS[(self.name, s)] = COUNTS.get((self.name, s), 0) + 1
        if random.random() < self.effective_apr_epsilon(current_day):
            return random.choice(keys)
        best = max(self.pure_rl_smooth_q[k] for k in keys)
        ties = [k - s * K for k in keys if self.pure_rl_smooth_q[k] == best]
        if _tie_first():      # start with the first (lowest) curve: ties go to curve 0 (3->30)
            return s * K + int(min(ties))
        return s * K + int(self._apr_action_nearest_middle(ties))

    def apr_from_curve(self, curve_idx: int, utilization: float) -> float:
        if mode == "util6":
            s, c = divmod(curve_idx, U6_K)
            return min(self.max_apr, max(self.min_apr, U6_ACTIONS[s][c]))
        K = K0 if menu or mode in ("profitmenu", "profit3") else len(self.pure_rl_smooth_curves)
        if mode == "profit3":
            s, c = divmod(curve_idx, K)
            if s == 0:
                return _ORIG_APR(self, c, utilization)
            low, high = (LOSS_CURVES, HEAVY_CURVES)[s - 1][c]
            u = min(1.0, max(0.0, utilization))
            return min(self.max_apr, max(self.min_apr, low + (high - low) * u))
        if mode == "profitmenu":
            s, c = divmod(curve_idx, K)
            if s == 0:
                return _ORIG_APR(self, c, utilization)
            low, high = LOSS_CURVES[c]
            u = min(1.0, max(0.0, utilization))
            return min(self.max_apr, max(self.min_apr, low + (high - low) * u))
        if menu:
            s, c = divmod(curve_idx, K)
            if mode == "menuprofit":
                s //= 2
            low, high = MENU_CURVES[s][c]
            edges = (0.0,) + tuple(MENU_EDGES) + (1.0,)
            t = (utilization - edges[s]) / (edges[s + 1] - edges[s])
            t = min(1.0, max(0.0, t))
            return min(self.max_apr, max(self.min_apr, low + (high - low) * t))
        return _ORIG_APR(self, curve_idx % K, utilization)

    sim.Financier.choose_pure_rl_smooth_curve = choose
    sim.Financier.apr_from_smooth_curve = apr_from_curve


def uninstall() -> None:
    if _ORIG_CHOOSE is not None:
        sim.Financier.choose_pure_rl_smooth_curve = _ORIG_CHOOSE
        if _ORIG_PERF is not None:
            sim.Financier.compute_portfolio_performance = _ORIG_PERF
        sim.Financier.apr_from_smooth_curve = _ORIG_APR
    _STATE["mode"] = "none"


# ---------------------------------------------------------------------------------------------------------
# Separate 2-state lender (profit / loss), ADDED 2026-10-31. Applies ONLY to the lender called `name`; every
# other Smooth-RL lender keeps whatever was installed before (install() above). Curves come from design_config.
LENDER_2STATE = "Fin_RL_2State"


def _pairs(text: str):
    return tuple(tuple(float(x) for x in p.split(":")) for p in text.split(","))


def two_state_state(fin) -> int:
    """0 = profit (cumulative net profit >= 0), 1 = loss (< 0)."""
    return 1 if (float(fin.capital) - float(fin.initial_capital)) < 0.0 else 0


def _triples(text: str):
    """'LOW:HIGH[:POWER[:UFULL]],...' -> ((low, high, power, ufull), ...).
    APR = LOW + (HIGH-LOW) x min(1, utilisation/UFULL)^POWER. POWER 1 = straight line; UFULL = utilisation at which the
    curve already reaches HIGH (1 = only at full use; 0.6 = reaches HIGH at 60% use, i.e. rises faster)."""
    out = []
    for p in text.split(","):
        v = [float(x) for x in p.split(":")]
        out.append((v[0], v[1], v[2] if len(v) > 2 else 1.0, v[3] if len(v) > 3 else 1.0))
    return tuple(out)


def avg_utilisation(fin, current_day: int, window: int) -> float:
    """Average of the lender's daily utilisation over the last `window` days (one sample per day)."""
    h = getattr(fin, "_u_hist", None)
    if h is None:
        h = fin._u_hist = []
        fin._u_last_day = None
    if fin._u_last_day != current_day:
        h.append(float(fin.utilization))
        fin._u_last_day = current_day
        if len(h) > window:
            del h[0]
    return sum(h) / len(h)


def install_two_state(name: str = LENDER_2STATE, match: str = "name", util: bool = False) -> None:
    """match="name": only lenders whose name starts with `name`; match="all": every Smooth-RL lender (Stage 2 base rate).
    With util=True (Fin_RL_6State) the state is profit/loss x average-utilisation band (6 states), else profit/loss (2)."""
    matches = (lambda n: True) if match == "all" else (lambda n: n.startswith(name))
    use_util = bool(util)
    if use_util:
        edges = tuple(cfg.RL_6STATE_EDGES)
        window = int(cfg.RL_6STATE_WINDOW)
        groups = [_triples(g) for g in cfg.RL_6STATE_CURVES.split(";")]
        nb = len(edges) + 1
        assert len(groups) == 2 * nb, "RL_2STATE_UTIL_CURVES needs profit bands then loss bands"
        table = tuple(groups)
    else:
        table = (_triples(cfg.RL_2STATE_PROFIT_CURVES), _triples(cfg.RL_2STATE_LOSS_CURVES))
        nb = 1
    K = max(len(t) for t in table)
    prev_choose = sim.Financier.choose_pure_rl_smooth_curve
    prev_apr = sim.Financier.apr_from_smooth_curve

    def state_index(fin, current_day: int) -> int:
        s = two_state_state(fin) * nb
        if use_util:
            u = avg_utilisation(fin, current_day, window)
            s += sum(1 for e in edges if u >= e)
        return s

    def choose(self, current_day: int) -> int:
        if not matches(self.name):
            return prev_choose(self, current_day)
        s = state_index(self, current_day)
        keys = [s * K + c for c in range(len(table[s]))]
        for key in keys:
            self.pure_rl_smooth_q.setdefault(key, 0.0)
        COUNTS[(self.name, s)] = COUNTS.get((self.name, s), 0) + 1
        if random.random() < self.effective_apr_epsilon(current_day):
            return random.choice(keys)
        best = max(self.pure_rl_smooth_q[k] for k in keys)
        ties = [k for k in keys if self.pure_rl_smooth_q[k] == best]
        return min(ties) if _tie_first() else ties[len(ties) // 2]

    def apr_from_curve(self, curve_idx: int, utilization: float) -> float:
        if not matches(self.name):
            return prev_apr(self, curve_idx, utilization)
        s, c = divmod(curve_idx, K)
        low, high, power, ufull = table[s][c]
        u = min(1.0, max(0.0, utilization) / max(1e-9, ufull))
        return min(self.max_apr, max(self.min_apr, low + (high - low) * (u ** power)))

    sim.Financier.choose_pure_rl_smooth_curve = choose
    sim.Financier.apr_from_smooth_curve = apr_from_curve
    print(f"Separate lender {name}: {'profit/loss x utilisation bands ' + str(edges) + ', ' + str(window) + '-day average' if use_util else 'profit/loss'}; curves {table}", flush=True)

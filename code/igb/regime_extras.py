"""Stage 1c: a market whose capital level and default scenario change at random times (off unless install() is called).

Two independent random processes decide the path of ONE long run:
  * capital level K(t) in REGIME_CAPITALS (e.g. 50M, 100M, 200M): every lender is given the same contributed capital,
    and at a switch day cash is infused (K goes up) or withdrawn (K goes down) in the same amount for every lender;
  * default scenario in REGIME_SCENARIOS (none, low, medium, high): at a switch day the wholesalers' shock profiles
    are re-drawn at random to match the new scenario's counts, probabilities and ranges.
A regime lasts REGIME_MIN_DAYS plus an exponential extra (mean REGIME_MEAN_DAYS in total). When it ends, the next
value is drawn uniformly from the OTHER values. The path depends only on the seed (its own random generator, so the
market's random stream is not touched) and is identical for every lender. Lenders are not told the regime.

Withdrawal takes free cash only (money out on loan cannot be withdrawn): the part that cannot be paid at once is
kept as `pending` and swept from the wallet every day until it is paid (a later infusion cancels pending first).
Profit stays with the lender: a withdrawal lowers contributed capital only.

Loans already issued keep the default outcome decided when they were issued (egt_apr_simulation.repayment_process
draws the shock at issue), so a scenario switch affects NEW loans only.

Outputs per seed, in stage_results/regime/:  <tag>_seed<seed>_daily.csv  and  <tag>_seed<seed>_schedule.csv.
`equity` = contributed capital + interest and penalties received - unrecovered principal of closed defaulted loans
(the simulator's own capital identity), so returns are computed time-weighted from `equity` and `flow`.
Without install() nothing changes.
"""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path

import design_config as cfg
import egt_apr_simulation as sim

OUT_TAG = "stage1c_regime"
OUT_DIR = Path("stage_results") / "regime"

NONE_SCENARIO = {
    "name": "none_default",
    "shock_profile_counts": {"none": 50},
    "medium_shock_probability": 0.0,
    "high_shock_probability": 0.0,
    "medium_shock_range": (0.0, 0.0),
    "high_shock_range": (0.0, 0.0),
}


def scenario_table() -> dict[str, dict]:
    """name -> scenario dict; none_default is built here, the others come from design_config.DEFAULT_SCENARIOS_TO_RUN."""
    table = {NONE_SCENARIO["name"]: dict(NONE_SCENARIO)}
    for scenario in cfg.DEFAULT_SCENARIOS_TO_RUN:
        table[scenario["name"]] = scenario
    base = cfg.DEFAULT_SCENARIOS_TO_RUN[0]  # FIX 2026-11-17
    for extra in ('low_default', 'medium_default', 'high_default'):
        table.setdefault(extra, dict(base, name=extra))
    return table


def _path(rng: random.Random, days: int, values, min_days: float, mean_days: float):
    """[(day, value)] starting at day 0; every later value differs from the one before it."""
    values = list(values)
    if len(values) < 2:
        return [(0, values[0])]
    current = rng.choice(values)
    events = [(0, current)]
    day = 0
    spread = max(1e-9, float(mean_days) - float(min_days))
    while True:
        day += int(round(float(min_days) + rng.expovariate(1.0 / spread)))
        if day >= days:
            return events
        current = rng.choice([v for v in values if v != current])
        events.append((day, current))


def build_schedule(seed: int, days: int, capitals=None, scenarios=None, min_days=None, mean_days=None) -> dict:
    """The random path of capital and scenario for one seed. Pure function of its arguments."""
    reg_caps = cfg.REGIME_CAPITALS
    if os.environ.get("REGIME_CAPITAL"):
        reg_caps = (float(os.environ["REGIME_CAPITAL"]),)
    capitals = tuple(capitals if capitals is not None else reg_caps)
    scenarios = tuple(scenarios if scenarios is not None else cfg.REGIME_SCENARIOS)
    min_days = cfg.REGIME_MIN_DAYS if min_days is None else min_days
    mean_days = cfg.REGIME_MEAN_DAYS if mean_days is None else mean_days
    if mean_days < min_days:
        raise ValueError("REGIME_MEAN_DAYS must be at least REGIME_MIN_DAYS")
    rng = random.Random(int(seed) * 7919 + int(cfg.REGIME_SEED_OFFSET))
    capital_path = _path(rng, days, capitals, min_days, mean_days)
    if os.environ.get("REGIME_CAPITAL_PATH"):      # ADDED 2026-11-21 CAPPATH_V1: fixed capital path, e.g. "0:50,100:100" = day:capital in MILLION (50M, then 100M from day 100); replaces the random capital path
        capital_path = [(int(_p.split(":")[0]), float(_p.split(":")[1]) * 1e6) for _p in os.environ["REGIME_CAPITAL_PATH"].split(",") if ":" in _p]
    if os.environ.get("REGIME_SCENARIO_PATH"):
        scenario_path = []
        name_map = {"low": "low_default", "medium": "medium_default", "high": "high_default", "none": NONE_SCENARIO["name"]}
        for part in os.environ["REGIME_SCENARIO_PATH"].split(","):
            part = part.strip()
            if ":" in part:
                d_str, s_name = part.split(":", 1)
                s_name = s_name.strip()
                scenario_path.append((int(d_str.strip()), name_map.get(s_name, s_name)))
    elif os.environ.get("REGIME_SCENARIO_CHANGES"):
        n_changes = int(os.environ["REGIME_SCENARIO_CHANGES"])
        order_str = os.environ.get("REGIME_CYCLE_ORDER", "low,medium,high,low")
        order = [x.strip() for x in order_str.split(",") if x.strip()]
        name_map = {"low": "low_default", "medium": "medium_default", "high": "high_default", "none": NONE_SCENARIO["name"]}
        interval = int(round(days / (n_changes + 1)))
        scenario_path = [(0, name_map.get(order[0], order[0]))]
        for i in range(1, n_changes + 1):
            s_name = order[i % len(order)]
            scenario_path.append((i * interval, name_map.get(s_name, s_name)))
    else:
        _mode = os.environ.get("REGIME_PATH_MODE") or getattr(cfg, "REGIME_PATH_MODE", "random")
        if _mode == "cycle":
            scenario_path = _cycle_path(rng, days)       # ADDED 2026-11-17: low -> medium -> high -> low ..., each at least REGIME_CYCLE_MIN_DAYS
        elif _mode == "price_volatility":
            scenario_path = _price_path(rng, days)
        else:
            scenario_path = _path(rng, days, scenarios, min_days, mean_days)
    return {
        "capital": capital_path,
        "scenario": scenario_path,
        "assign_seed": rng.randrange(1 << 30),     # drives which wholesalers are stressed at each scenario switch
    }


def _cycle_path(rng: random.Random, days: int):
    """[(day, scenario)]: the scenarios follow each other in a fixed cycle (default low -> medium -> high -> low ...).

    Env: REGIME_CYCLE_ORDER (default "low,medium,high"; may include "none"), REGIME_CYCLE_MIN_DAYS (default 50: every stay lasts at least
    this long) and REGIME_CYCLE_EXTRA_DAYS (default 20: a random 0..this many extra days are added to each stay; 0 = exactly the minimum).
    """
    order = [x.strip() for x in os.environ.get("REGIME_CYCLE_ORDER", "low,medium,high").split(",") if x.strip()]
    name = {"low": "low_default", "medium": "medium_default", "high": "high_default", "none": NONE_SCENARIO["name"]}
    min_days = int(os.environ.get("REGIME_CYCLE_MIN_DAYS", "50"))
    extra = int(os.environ.get("REGIME_CYCLE_EXTRA_DAYS", "20"))
    events = []
    day = 0
    i = 0
    while day < days:
        events.append((day, name[order[i % len(order)]]))
        day += min_days + (rng.randint(0, extra) if extra > 0 else 0)
        i += 1
    return events


def _price_path(rng: random.Random, days: int):
    """[(day, scenario)] following the real price-volatility regimes (design_config.REGIME_PRICE_*).

    Order: low <-> medium <-> high; medium goes to high with probability REGIME_PRICE_P_MEDIUM_TO_HIGH, else to low.
    Optional no-shock state: from low with probability REGIME_PRICE_P_LOW_TO_NONE, and none always returns to low.
    Each stay is a length drawn at random from the real spells of that state (at least REGIME_PRICE_MIN_SPELL days).
    """
    spells = cfg.REGIME_PRICE_SPELLS
    use_none = bool(getattr(cfg, "REGIME_PRICE_USE_NONE", True))
    floor = int(getattr(cfg, "REGIME_PRICE_MIN_SPELL", 7))
    states = ["low", "medium", "high"] + (["none"] if use_none else [])
    name = {"low": "low_default", "medium": "medium_default", "high": "high_default", "none": NONE_SCENARIO["name"]}
    length_of = lambda s: max(floor, int(rng.choice(spells["low" if s == "none" else s])))
    current = rng.choice(states)
    events = [(0, name[current])]
    day = length_of(current)
    while day < days:
        if current == "medium":
            current = "high" if rng.random() < float(cfg.REGIME_PRICE_P_MEDIUM_TO_HIGH) else "low"
        elif current == "none":
            current = "low"
        elif current == "low":
            current = "none" if use_none and rng.random() < float(cfg.REGIME_PRICE_P_LOW_TO_NONE) else "medium"
        else:
            current = "medium"
        events.append((day, name[current]))
        day += length_of(current)
    return events


def apply_scenario(borrowers, name: str, rng: random.Random) -> None:
    """Switch the market to scenario `name`.

    Type model (the active design, type_default_extras.py): every wholesaler keeps its own default probability p_i; the
    scenarios differ only in the loss size (volatility multiplier), and none_default sets every p_i to 0.
    Shock-profile model: the stressed wholesalers are re-drawn at random to match the scenario's counts.
    """
    if os.environ.get("REGIME_NO_SCENARIO", "0") == "1":      # ADDED 2026-11-19: price-exposure market (price_margin_extras): the price path itself gives the volatility, no default scenario is applied; only capital changes
        return
    if name not in scenario_table():
        raise ValueError(f"unknown scenario {name}")
    if hasattr(borrowers[0], "_td_p"):
        import type_default_extras as tde
        for b in borrowers:
            if not hasattr(b, "_regime_p0"):
                b._regime_p0 = float(b._td_p)          # the wholesaler's own p_i, kept for restoring
            b._td_p = 0.0 if name == NONE_SCENARIO["name"] else b._regime_p0
        if name != NONE_SCENARIO["name"]:
            if getattr(cfg, "TYPE_SCALE_TO_TARGET", False):
                raise ValueError("Stage 1c needs TYPE_SCALE_TO_TARGET = False (scenarios differ in loss size only)")
            vols = tde._S.get("vols")
            if vols:
                tde._S["v"] = vols[("low_default", "medium_default", "high_default").index(name)]
        return
    scenario = scenario_table()[name]
    profiles = sim.expand_shock_profiles(scenario["shock_profile_counts"])
    if len(profiles) != len(borrowers):
        raise ValueError(f"scenario {name} has {len(profiles)} profiles for {len(borrowers)} wholesalers")
    rng.shuffle(profiles)
    for borrower, profile in zip(borrowers, profiles):
        borrower.shock_profile = profile
        borrower.medium_shock_probability = scenario["medium_shock_probability"]
        borrower.high_shock_probability = scenario["high_shock_probability"]
        borrower.medium_shock_range = scenario["medium_shock_range"]
        borrower.high_shock_range = scenario["high_shock_range"]
        borrower.up_shock_probability = cfg.UP_SHOCK_PROBABILITY if profile == "none" else 0.0


def equity(financier) -> float:
    """Contributed capital + realised earnings - realised default losses (the simulator's own identity)."""
    earned = 0.0
    lost = 0.0
    for loan in financier.loans:
        earned += loan.total_interest_paid + loan.total_penalty_paid
        if loan.closed and loan.is_default:
            lost += max(0.0, loan.principal - loan.total_principal_paid)
    return financier.initial_capital + earned - lost


def _shift_capital(financier, amount: float) -> None:
    """Move `amount` (+ in, - out) of contributed capital and cash together, keeping capital - wallet = deployed."""
    financier.wallet += amount
    financier.initial_capital += amount
    financier.capital += amount
    for attribute in ("prev_capital", "prev_capital_for_reward"):
        if hasattr(financier, attribute):
            setattr(financier, attribute, getattr(financier, attribute) + amount)


def change_target(financier, state: dict, new_target: float) -> float:
    """The capital target moves to new_target. Returns the cash moved right now (+ infused, - withdrawn)."""
    delta = new_target - state["target"]
    state["target"] = new_target
    moved = 0.0
    if delta > 0:
        cancel = min(state["pending"], delta)        # a withdrawal not yet paid is cancelled first
        state["pending"] -= cancel
        delta -= cancel
        if delta > 0:
            _shift_capital(financier, delta)
            moved += delta
    elif delta < 0:
        state["pending"] += -delta
    return moved + sweep_pending(financier, state)


def sweep_pending(financier, state: dict) -> float:
    """Pay as much of the pending withdrawal as free cash allows. Returns the (negative) cash moved."""
    take = min(state["pending"], max(0.0, financier.wallet))
    if take > 0:
        _shift_capital(financier, -take)
        state["pending"] -= take
    return -take


def _random_entry_exit(rng: random.Random, days: int, names: list) -> tuple:
    """ADDED 2026-11-27 (user): lenders enter and leave at RANDOM times; which lender and how much capital are random; a lender that left may come back.
    Env (REGIME_ENTRY_RANDOM=1): REGIME_ENTRY_RANDOM_CAPS (million, default 25,100,150,250,350,500), REGIME_ENTRY_RANDOM_MAX_EXTRA (million, default 750:
    the planned capital of all entrants present together never exceeds this), REGIME_ENTRY_RANDOM_GAP (days between entry attempts, default 20,90),
    REGIME_ENTRY_RANDOM_STAY (days a lender stays, default 40,150), REGIME_ENTRY_FROM (first possible day, 40)."""
    caps = [float(x) for x in os.environ.get("REGIME_ENTRY_RANDOM_CAPS", "25,100,150,250,350,500").split(",") if x.strip()]
    room_max = float(os.environ.get("REGIME_ENTRY_RANDOM_MAX_EXTRA", "750"))
    gap_lo, gap_hi = (int(x) for x in os.environ.get("REGIME_ENTRY_RANDOM_GAP", "20,90").split(","))
    stay_lo, stay_hi = (int(x) for x in os.environ.get("REGIME_ENTRY_RANDOM_STAY", "40,150").split(","))
    first = int(os.environ.get("REGIME_ENTRY_FROM", "40"))
    events: dict = {}
    rows: list = []
    present: dict = {}      # name -> (day out, capital in million)
    day = first + rng.randint(0, gap_lo)
    while day < days - stay_lo:
        present = {n: v for n, v in present.items() if v[0] > day}
        free = [n for n in names if n not in present]
        room = room_max - sum(v[1] for v in present.values())
        fits = [c for c in caps if c <= room + 1e-9]
        if free and fits:
            name = rng.choice(free)
            cap = rng.choice(fits)
            out = day + rng.randint(stay_lo, stay_hi)
            events.setdefault(day, []).append((name, cap * 1e6))
            rows.append((day, f"{name} enters with {cap * 1e6:.0f}"))
            if out < days:
                events.setdefault(out, []).append((name, 1.0))
                rows.append((out, f"{name} exits"))
            present[name] = (out, cap)
        day += rng.randint(gap_lo, gap_hi)
    return events, sorted(rows)


def _periodic_entry_exit(rng: random.Random, days: int, names: list, every: int, cap: float) -> tuple:
    """ADDED 2026-12-21 (user): every `every` days (REGIME_ENTRY_EVERY) lenders alternately enter and leave: REGIME_ENTRY_GROUP (2)
    lenders, drawn at random, enter together with capital `cap` each, leave `every` days later, and `every` days after that a new
    draw enters."""
    size = min(int(os.environ.get("REGIME_ENTRY_GROUP", "2")), len(names))
    events: dict = {}
    rows: list = []
    present: list = []
    for day in range(every, days, every):
        if present:
            events[day] = [(n, 1.0) for n in present]
            rows += [(day, f"{n} exits") for n in present]
            present = []
        else:
            present = rng.sample(names, size)
            events[day] = [(n, cap) for n in present]
            rows += [(day, f"{n} enters with {cap:.0f}") for n in present]
    return events, rows


def _entry_shock_path(seed: int, days: int) -> list:
    """ADDED 2026-11-27 (user): [(day, shock multiplier)] for an entry / exit run. Levels (REGIME_ENTRY_SHOCKS) are drawn at random, each new one
    differs from the one before, and EVERY period lasts at least REGIME_ENTRY_SHOCK_MIN days (200), the last one too; each length gets 0 to
    REGIME_ENTRY_SHOCK_EXTRA (150) random extra days. Own random generator."""
    levels = [float(x) for x in os.environ["REGIME_ENTRY_SHOCKS"].split(",") if x.strip()]
    shortest = int(os.environ.get("REGIME_ENTRY_SHOCK_MIN", "200"))
    extra = int(os.environ.get("REGIME_ENTRY_SHOCK_EXTRA", "150"))
    rng = random.Random(int(seed) * 7919 + 9191)
    current = rng.choice(levels)
    path = [(0, current)]
    day = 0
    while len(levels) > 1:
        day += shortest + rng.randint(0, extra)
        if days - day < shortest:      # the rest is too short for a period of its own: the current one runs to the end
            break
        current = rng.choice([v for v in levels if v != current])
        path.append((day, current))
    return path


def _apply_entry_shock(borrowers, level: float) -> None:
    """Switch the shock multiplier of the type model during a run: level 0 = no defaults; otherwise every wholesaler has its own default
    probability and the price drop is scaled by this level."""
    if not hasattr(borrowers[0], "_td_p"):
        raise ValueError("REGIME_ENTRY_SHOCKS needs the type model (--type-model)")
    import type_default_extras as tde
    for b in borrowers:
        if not hasattr(b, "_regime_p0"):
            b._regime_p0 = float(b._td_p)
        b._td_p = 0.0 if level <= 0.0 else b._regime_p0
    tde._S["v"] = float(level)


def _entry_events(seed: int, days: int, names: list) -> tuple:
    """ADDED 2026-11-19 (user): scenario with fixed-rate lenders that ENTER at random times with a large capital and may EXIT later.
    Env: REGIME_ENTRY_CAPITALS (comma list in currency units, default 100M,200M), REGIME_ENTRY_FROM (earliest entry day, 40),
    REGIME_ENTRY_LAST_BEFORE_END (latest entry = days minus this, 120), REGIME_ENTRY_EXIT_PROB (0.5), REGIME_ENTRY_STAY_MIN (60),
    REGIME_ENTRY_STAY_MEAN (120). Own random generator (the market stream is not touched). Returns (events day -> [(name, target)], rows [(day, text)])."""
    caps = [float(x) for x in os.environ.get("REGIME_ENTRY_CAPITALS", "100000000,200000000").split(",") if x.strip()]
    first = int(os.environ.get("REGIME_ENTRY_FROM", "40"))
    gap = int(os.environ.get("REGIME_ENTRY_LAST_BEFORE_END", "120"))
    p_exit = float(os.environ.get("REGIME_ENTRY_EXIT_PROB", "0.5"))
    stay_min = float(os.environ.get("REGIME_ENTRY_STAY_MIN", "60"))
    stay_mean = float(os.environ.get("REGIME_ENTRY_STAY_MEAN", "120"))
    rng = random.Random(int(seed) * 7919 + 4242)
    if os.environ.get("REGIME_ENTRY_PATH"):      # ADDED 2026-11-25 (user): FIXED entry/exit schedule instead of random times. "Fin_6pct:100:200,Fin_11pct:250:350" = name:day_in[:day_out]; capital = first value of REGIME_ENTRY_CAPITALS
        events = {}
        rows = []
        for part in os.environ["REGIME_ENTRY_PATH"].split(","):
            bits = [b.strip() for b in part.split(":")]
            if len(bits) < 2 or not bits[0]:
                continue
            if bits[0] not in names:
                raise ValueError(f"REGIME_ENTRY_PATH lender {bits[0]} is not in REGIME_ENTRANTS {names}")
            d_in = int(bits[1])
            cap_in = float(bits[3]) * 1e6 if len(bits) > 3 and bits[3] else caps[0]      # ADDED 2026-11-27 (user): optional 4th field = this entry's capital in million
            events.setdefault(d_in, []).append((bits[0], cap_in))
            rows.append((d_in, f"{bits[0]} enters with {cap_in:.0f}"))
            if len(bits) > 2 and bits[2]:
                d_out = int(bits[2])
                events.setdefault(d_out, []).append((bits[0], 1.0))
                rows.append((d_out, f"{bits[0]} exits"))
        return events, rows
    if os.environ.get("REGIME_ENTRY_EVERY"):      # ADDED 2026-12-21 (user); unset = the schedules above and below, unchanged
        return _periodic_entry_exit(rng, days, names, int(os.environ["REGIME_ENTRY_EVERY"]), caps[0])
    if os.environ.get("REGIME_ENTRY_RANDOM", "0") == "1":
        return _random_entry_exit(rng, days, names)
    events: dict = {}
    rows: list = []
    for name in names:
        d_in = rng.randint(first, max(first, days - gap))
        cap = rng.choice(caps)
        events.setdefault(d_in, []).append((name, cap))
        rows.append((d_in, f"{name} enters with {cap:.0f}"))
        if rng.random() < p_exit:
            d_out = d_in + int(stay_min + rng.expovariate(1.0 / max(1.0, stay_mean - stay_min)))
            if d_out < days - 5:
                events.setdefault(d_out, []).append((name, 1.0))
                rows.append((d_out, f"{name} exits"))
    return events, rows


def make_hook(tag: str | None = None):
    """The function stored in egt_apr_simulation.REGIME_HOOK; run_simulation calls it once per run."""
    def hook(env, financiers, borrowers, days, seed):
        schedule = build_schedule(seed, days)
        rng = random.Random(schedule["assign_seed"])
        capital_events = dict(schedule["capital"])
        scenario_events = dict(schedule["scenario"])
        state = {}
        # Day 0 is set up now, before any borrower process runs.
        apply_scenario(borrowers, scenario_events[0], rng)
        entry_events = None
        if os.environ.get("REGIME_ENTRY", "0") == "1":      # ADDED 2026-11-19: only the listed fixed-rate lenders enter / exit; every other lender keeps its starting capital all run
            ents = [n.strip() for n in os.environ.get("REGIME_ENTRANTS", "").split(",") if n.strip()]
            present = [f.name for f in financiers]
            missing = [n for n in ents if n not in present]
            if missing:
                raise ValueError(f"REGIME_ENTRANTS not in the market: {missing}; lenders are {present}")
            entry_events, entry_rows = _entry_events(int(seed), days, ents)
            schedule["entry"] = entry_rows
            capital_events = {0: float(next(f.initial_capital for f in financiers if f.name not in ents))}
            for f in financiers:
                state[f.name] = {"target": float(f.initial_capital), "pending": 0.0}
                if f.name in ents:
                    change_target(f, state[f.name], 1.0)       # not yet in the market: cash 1, never quotes (wallet < any lot)
        else:
            for f in financiers:
                state[f.name] = {"target": float(f.initial_capital), "pending": 0.0}
                change_target(f, state[f.name], float(capital_events[0]))
        if entry_events is not None and os.environ.get("REGIME_ENTRY_SHOCKS"):      # ADDED 2026-11-27: shock changes in an entry / exit run
            schedule["shock"] = _entry_shock_path(int(seed), days)
            _apply_entry_shock(borrowers, schedule["shock"][0][1])
        return _daily_process(env, financiers, borrowers, days, int(seed), schedule, rng, state, capital_events,
                              scenario_events, tag or OUT_TAG, entry_events)
    return hook


def _accdown_diag(f) -> dict:
    """ADDED 2026-11-10 (user): AccDown diagnostics on each day: bids and acceptance of the held APR over the last ACC_DAYS days, Q and closed loans of the held and the next lower APR,
    and the Q / closed-loan counts of every APR (q_all, n_all) so it can be seen why the lender stays at an APR."""
    if not getattr(f, "acc_down", False):
        return {}
    import json
    cur = float(f.cohort10_current_action)
    now = float(getattr(f, "cohort10_now", 0.0))
    days = float(getattr(cfg, "COHORT5_ACCDOWN_ACC_DAYS", 5.0))
    lg = [b for b in f.__dict__.get("_bid_log", []) if abs(b[1] - cur) < 1e-9 and b[0] >= now - days]
    lower = [x for x in sorted(f._cohort_actions()) if x < cur - 1e-9]
    lo = lower[-1] if lower else float("nan")
    q = f.cohort10_q
    n = f.cohort10_closed_loan_counts
    return {
        "be_rate": (lambda b: float("nan") if b is None else b)(f.acc_breakeven()), "be_floor": (lambda b: float("nan") if b is None else b)(f.acc_be_floor()), "chg_fires": int(f.__dict__.get("_chg_fires", 0)), "q_epoch": float(f.__dict__.get("_q_epoch", -1.0)), "bids_5d": len(lg), "acc_5d": (sum(b[2] for b in lg) / len(lg)) if lg else float("nan"),
        "q_held": q.get(cur, 0.0), "n_held": n.get(cur, 0), "lower_apr": lo,
        "q_lower": q.get(lo, 0.0) if lower else float("nan"), "n_lower": n.get(lo, 0) if lower else float("nan"),
        "q_all": json.dumps({str(a): round(v, 1) for a, v in q.items() if n.get(a, 0) > 0}),
        "n_all": json.dumps({str(a): int(v) for a, v in n.items() if v > 0}),
    }


def _be_track(f) -> dict:
    """ADDED 2026-11-27 (user): REGIME_BE_TRACK=1 adds the learner's breakeven estimates to its daily row.  Reads the closed loans only
    (no random numbers, no change to any decision).  be_current = the existing estimate (half-life UTIL_PROFIT_HALF_LIFE_DAYS)."""
    if os.environ.get("REGIME_BE_TRACK", "0") != "1" or f.name != "Fin_UtilProfitEstimator":
        return {}
    import adaptive_extras as ax
    now = int(f.__dict__.get("_be_track_day", 0))
    out = {"be_current": ax._breakeven_apr(f, now)}
    out.update(ax._breakeven_pair(f, now))
    out.update(ax._breakeven_tenor30(f, now))
    out["be_floor_used"] = ax._floor_breakeven(f, now)
    out["be_mode"] = ax.UTIL_PROFIT_LOCK_GJS_BE_MODE or "current"
    return out


def _daily_process(env, financiers, borrowers, days, seed, schedule, rng, state, capital_events, scenario_events, tag, entry_events=None):
    rows: list[dict] = []
    scenario = scenario_events[0]
    capital = capital_events[0]
    shock_events = dict(schedule.get("shock", []))
    shock_now = shock_events.get(0)
    last_equity = {f.name: equity(f) for f in financiers}
    flows_today = {f.name: 0.0 for f in financiers}
    for day in range(days):
        if day > 0:
            yield env.timeout(1)
            flows_today = {f.name: 0.0 for f in financiers}
            if day in scenario_events:
                scenario = scenario_events[day]
                apply_scenario(borrowers, scenario, rng)
            if shock_events and day in shock_events:
                shock_now = shock_events[day]
                _apply_entry_shock(borrowers, shock_now)
            if entry_events and day in entry_events:      # ADDED 2026-11-19: lenders entering with capital / exiting
                by_name = {f.name: f for f in financiers}
                for _n, _target in entry_events[day]:
                    flows_today[_n] += change_target(by_name[_n], state[_n], float(_target))
            if day in capital_events:
                capital = capital_events[day]
                for f in financiers:
                    flows_today[f.name] += change_target(f, state[f.name], float(capital))
            else:
                for f in financiers:
                    flows_today[f.name] += sweep_pending(f, state[f.name])
        for f in financiers:
            current = equity(f)
            f._be_track_day = day
            rows.append({
                "seed": seed, "day": day, "financier": f.name, "scenario": ("shock_%g" % shock_now) if shock_now is not None else ("constant_shock" if os.environ.get("REGIME_ENTRY", "0") == "1" else ("price_path" if os.environ.get("REGIME_NO_SCENARIO", "0") == "1" else scenario)), "capital_target": capital,
                "contributed": f.initial_capital, "pending_withdrawal": state[f.name]["pending"],
                "wallet": f.wallet, "equity": current, "flow": flows_today[f.name],
                "prev_equity": last_equity[f.name], "apr": getattr(f, "base_apr", float("nan")),
                "cohort_apr": getattr(f, "cohort10_current_action", float("nan")),
                **_accdown_diag(f),
                **_be_track(f),
            })
            last_equity[f.name] = current
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / f"{tag}_seed{seed}_daily.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    with (OUT_DIR / f"{tag}_seed{seed}_schedule.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "day", "value"])
        for kind in ("capital", "scenario"):
            for day, value in schedule[kind]:
                writer.writerow([kind, day, value])
        for day, value in schedule.get("entry", []):
            writer.writerow(["entry", day, value])
        for day, value in schedule.get("shock", []):
            writer.writerow(["shock", day, value])


def install(tag: str | None = None) -> None:
    """Switch the regime path on for every later run_simulation() call in this process."""
    global OUT_TAG
    if tag:
        OUT_TAG = tag
    sim.REGIME_HOOK = make_hook(OUT_TAG)

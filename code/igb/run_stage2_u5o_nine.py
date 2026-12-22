#!/usr/bin/env python
"""Stage 2 on the u5o base rate (user, 2026-12-10): screening comparison with ALL screeners in ONE market.

Lenders (6; RateQ dropped from this test, user 2026-12-10), each with its OWN copy of the u5o base-rate rule (cb11 search via cb12 defaults; one search per lender, its own
breakeven floor from its own loans) and its own screener:
    Fin_U5_None       none                no screening (reference)
    Fin_U5_ETS        egt                 ETS
    Fin_U5_Scorecard  scorecard_online    online logistic scorecard
    Fin_U5_GBM        gbm                 gradient boosting
    Fin_U5_ProfitEMA  profit_ema          profitability rule
    Fin_U5_Breakeven  borrower_breakeven  breakeven screener (borrower_breakeven.py: 5 points until 30 closed loans, then BE - base)
u5o version: strict 50 % rule, floor falls below 5 % utilisation, 15 % opening with a 20-day wait, BE+1, golden section, retry on.
Screener files installed as in the old Stage 2 (extra_scoring, rl_rate_screen_extras before screening_mapping_extras,
profit_scoring_extras); same 0..1 score -> 0..10 point premium mapping for ETS, Scorecard, GBM, ProfitEMA.
Market: the u5o stage market (run_stage1_base_rate via the train_rl_move settings: type model with the shock multiplier,
fixed acceptance, APR 3-30 %), no fixed lenders and no LUR (as the old Stage 2) unless --with-fixed.
Cells as Stage 1a: capital 25/50/100M x shock 0/0.71/0.82/1.37.  FRESH seeds 57001-57030 (checked unused 2026-12-10) = 360 runs.
Smoke seed 57999.

Results: rl_move/results/<name>/  lender_summary.csv (all lenders), result.csv (one row per lender: profit, loans, defaults,
mean rate, mean utilisation), <lender>/daily.csv, decisions.csv, breakeven.csv, search.json, rate_scores.csv.
    python -B run_stage2_u5o.py --dry-run
    python -B run_stage2_u5o.py --smoke                    (one cell, seed 57999, 60 days)
    python -B run_stage2_u5o.py --workers 30               (360 runs; finished runs are skipped)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RESULTS = RL / "results"
PREFIX = os.environ.get("S2U_PREFIX", "s2u")          # CHANGED 2026-12-12: S2U_PREFIX gives each single-screener batch its own run names (default unchanged)

LINEUP = (
    ("Fin_U5_None", "none"),
    ("Fin_U5_ETS", "egt"),
    ("Fin_U5_Scorecard", "scorecard_online"),
    ("Fin_U5_GBM", "gbm"),
    # ("Fin_U5_RateQ", "rl_rate"),   # dropped from this test (user, 2026-12-10)
    ("Fin_U5_ProfitEMA", "profit_ema"),
    ("Fin_U5_Breakeven", "borrower_breakeven"),
)
if os.environ.get("S2U_WITH_BANDIT") == "1":       # ADDED 2026-12-12 (dev only): breakeven premium bandit (wholesaler_breakeven_cb.py) as a 7th lender
    LINEUP = LINEUP + (("Fin_U5_BEBandit", "wholesaler_breakeven_cb"),)
if os.environ.get("S2U_ONLY_BANDIT") == "1":       # ADDED 2026-12-12 (dev only, user): our lender only (no other screeners); use with --with-fixed
    LINEUP = (("Fin_U5_BEBandit", "wholesaler_breakeven_cb"),)
if os.environ.get("S2U_ONLY"):                      # ADDED 2026-12-12 (user): ONE screener per simulation, e.g. S2U_ONLY=egt; use with --with-fixed
    _all = (("Fin_U5_None", "none"), ("Fin_U5_ETS", "egt"), ("Fin_U5_Scorecard", "scorecard_online"), ("Fin_U5_GBM", "gbm"),
            ("Fin_U5_ProfitEMA", "profit_ema"), ("Fin_U5_Breakeven", "borrower_breakeven"),
            ("Fin_U5_BEBandit", "wholesaler_breakeven_cb"), ("Fin_U5_HistDefault", "hist_default"),
            ("Fin_U5_Oracle", "oracle"), ("Fin_U5_RandomScreen", "random_screen"))
    LINEUP = tuple(x for x in _all if x[1] == os.environ["S2U_ONLY"])
    if not LINEUP:
        raise SystemExit(f"S2U_ONLY={os.environ['S2U_ONLY']!r} is not one of {[p for _, p in _all]}")
if os.environ.get("S2U_LINEUP"):                    # ADDED 2026-12-16 (user): several SRS lenders, a screener each, repeats allowed
    _label = {"none": "None", "egt": "ETS", "scorecard_online": "Scorecard", "gbm": "GBM", "profit_ema": "ProfitEMA",
              "borrower_breakeven": "Breakeven", "wholesaler_breakeven_cb": "BEBandit"}
    # ADDED 2026-12-20 (supply-chain experiment): S2U_LINEUP="-" means no SRS lender (fixed-rate lenders and LUR only)
    LINEUP = () if os.environ["S2U_LINEUP"] == "-" else tuple(
        (f"Fin_U5_{_label[p]}_{i}", p) for i, p in enumerate(os.environ["S2U_LINEUP"].split(","), 1))
# u5o = run_u5o_remaining.VERSION + run_uts2_final.BASE_ENV (BE+1)
U5O_ENV = dict(CB11_NAME="UTS_2", CB11_FILE="cb12.py", CB11_OPEN="score", CB11_SEARCH="golden", CB11_MIN_UTIL="0.5",
               CB11_STRICT_UTIL="1", RL_BE_NOLOAN_FALL="0.5", RL_BE_FALL_UTIL="0.05", CB11_OPEN_RATE="15",
               CB11_OPEN_ZERO_WAIT="20", RL_BE_OFFSET="1")
CAPS = (25, 50, 100)
SHOCKS = ("0", "0.71", "0.82", "1.37")
SEEDS = tuple(range(57001, 57031))
SMOKE_SEED = 57999
FIXED_RATES = ("3", "6", "9", "12", "15", "18", "21")


def grid_rows() -> list:
    return list(csv.DictReader(open(ROOT / "utilbandit" / "uts_ceilgrid_common_points.csv", encoding="utf-8-sig", newline="")))


def grid_points() -> list:
    return [(p["cell"], p["level"], p["loss"]) for p in grid_rows()]


def tok(x) -> str:
    return str(x).replace(".", "p")


def run_name(cap, shock, seed, days=365) -> str:
    return f"{PREFIX}_c{cap}_sh{tok(shock)}_s{seed}" + ("" if days == 365 else f"_d{days}")


class _As:
    """The lender seen under the name cb11's process looks for (train_rl_move.LENDER); every read and write goes to the lender."""

    def __init__(self, fin, name):
        object.__setattr__(self, "_fin", fin)
        object.__setattr__(self, "name", name)

    def __getattr__(self, key):
        return getattr(object.__getattribute__(self, "_fin"), key)

    def __setattr__(self, key, value):
        setattr(object.__getattribute__(self, "_fin"), key, value)


def write_rows(path: Path, rows: list) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def one_run(o) -> None:
    """Child process: one simulation with the 7 u5o lenders."""
    for k in [k for k in os.environ if k.startswith(("UTIL_PROFIT_", "REGIME_", "PM_", "GJC_", "RL_PREMIUM_", "PREM_"))]:
        del os.environ[k]                                   # leftovers in the shell must not change this market
    IGB_BASE = os.environ.get("S2U_BASE") == "igb"          # ADDED 2026-12-18 (user): every lender runs the saved IGB_v1 base rate instead of SRS (u5m/u5o)
    if IGB_BASE:                                            # igb_v1 sets its own settings (5-day decisions, BE+1, floor fall, frozen table)
        for k in [k for k in os.environ if k.startswith(("CB11_", "CB14_", "RL_BE_", "RL_NO_"))]:
            del os.environ[k]
    else:
        os.environ.update(U5O_ENV)
    os.environ["EGT_RESUME_FROM_CHECKPOINT"] = "0"
    os.environ["APR_MIN_OVERRIDE"] = "3"
    for item in o.env or []:                                # explicit overrides (e.g. SCR_BE_START=3)
        k, _, v = item.partition("=")
        os.environ[k] = v
    point, rates = None, FIXED_RATES
    if getattr(o, "point", None):                           # ADDED 2026-12-12 (Stage 4): one setting of the robustness grid, as run_cb3_ceilgrid_common.jobs_for
        cell, level, loss = o.point.split(",")
        point = next(p for p in grid_rows() if (p["cell"], p["level"], p["loss"]) == (cell, level, loss))
        mf, pf = f"{float(point['margin']) / 100:.2f}", f"{float(point['prob']) / 100:.2f}"
        o.capital, o.shock = float(point["capital"]), float(point["shock"])
        rates = tuple(r.strip() for r in point["rates"].split(","))
        os.environ.update(BORROWER_MARGIN_OVERRIDE=mf, TYPE_SCALE_TO_TARGET="1", FIXED_ACCEPTANCE_THRESHOLD="0.01",
                          BORROWER_TENOR_RANGE=point["tenor"], WHOLESALER_COUNT_OVERRIDE=point["wholesalers"],
                          BORROWER_REQUEST_RANGE=point["interval"])
    sys.path.insert(0, str(RL))
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    if IGB_BASE:
        import igb_v1                                       # noqa: F401  sets the IGB_v1 settings, imports cb11 and cb14
        import cb14
        sys.modules["cb11"].Search = cb14.Search            # every CB11Holder (one per lender) builds its own IGB search
    else:
        import cb12                                         # noqa: F401  sets the UTS_2 defaults, imports cb11
    cb11 = sys.modules["cb11"]
    base = cb11.base
    import egt_apr_simulation as sim
    import run_exp

    folder = (RESULTS / o.name).resolve()
    if folder.parent != RESULTS.resolve():
        raise SystemExit("use a direct results folder name")
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"output exists: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(stage="2 (u5o base, all screeners in one market)", lineup=LINEUP, u5o_env=U5O_ENV,
                  overrides=o.env or [], capital_m=o.capital, shock=o.shock, days=o.days, seed=o.seed, with_fixed=o.with_fixed)
    (folder / "run_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    lenders = []
    for i, (name, policy) in enumerate(LINEUP, 1):
        sub = folder / name
        sub.mkdir()
        args = argparse.Namespace(folder=sub, child="train", episode=i, seed=o.seed, capital=o.capital, shock=o.shock,
                                  days=o.days, start=cb11.APR_MIN, block=cb11.BLOCK, warmup=4, learning=True,
                                  apr_min=cb11.APR_MIN, apr_max=cb11.APR_MAX, alpha=.1, gamma=0., eps_start=0., eps_end=0.,
                                  eps_episodes=1, market="constant", use_rate=False, util_reward_weight=0.)
        holder = cb11.CB11Holder(dict(learner_id=cb11.NAME, lender=name, screener=policy))
        decisions, daily = [], []
        # episode i gives each lender its own retry random stream (cb11: Random(f'cb11|{seed}|{episode}'))
        lenders.append(dict(name=name, policy=policy, folder=sub, decisions=decisions, daily=daily,
                            process=cb11.make_process(holder, args, "train", i, 0., decisions, daily)))

    def hook(env, financiers, borrowers, days, seed):
        captured["financiers"] = financiers                 # kept for the per-wholesaler premium table written at the end
        captured["borrowers"] = borrowers
        if os.environ.get("LIVE_LOG"):                      # ADDED 2026-12-16: live record screener reads the simulation clock
            import live_record_screen
            live_record_screen.ENV = env
        for L in lenders:
            fin = next(f for f in financiers if f.name == L["name"])
            env.process(L["process"](env, [_As(fin, base.LENDER)], borrowers, days, seed))
        return
        yield                                               # makes this a generator, as the simulator expects

    captured = {}
    original_main = run_exp.main

    def main_stage2():
        import design_config as cfg
        import extra_scoring
        import rl_rate_screen_extras as rrs
        import screening_mapping_extras as sme
        import profit_scoring_extras as pse
        extra_scoring.install()
        rrs.install()                                       # before screening_mapping_extras (as the old Stage 2)
        sme.install(None, f"stage2_u5o_{o.name}")
        if cfg.STAGE2_PROFIT_SCORING:
            pse.install()
        if os.environ.get("LIVE_LOG"):                      # ADDED 2026-12-16 (user, Part A): record screener, retraining, federation
            import live_record_screen
            live_record_screen.install()
        if os.environ.get("VALIDATE_LOG"):                  # ADDED 2026-12-17 (reviewer comment 4): shadow GBM/scorecard scores, read only
            import screen_validation_log
            screen_validation_log.install(folder)
        run_exp.BORROWER_RL_EPSILON = cfg.BORROWER_EPSILON_INITIAL
        run_exp.BORROWER_PREMIUM_ACTIONS = cfg.BORROWER_PREMIUM_ACTIONS
        sim.VALID_APR_STRATEGIES.add(base.STRATEGY)        # no branch in update_apr: only the u5o process moves the rate
        keep = [i for i, s in enumerate(run_exp.APR_STRATEGIES) if str(s).startswith("fixed_") or ((point is not None or os.environ.get("S2U_WITH_LUR") == "1") and str(s) == "rule_linear_tuned")] if o.with_fixed else []
        fixed = [(run_exp.BASE_FINANCIERS[i], run_exp.BASE_APRS[i]) for i in keep]
        if os.environ.get("S2U_NINE_FIXED"):                # COPY 2026-12-21 (user): nine fixed lenders, all at the best rate of the cell
            _r = float(os.environ["S2U_NINE_FIXED"])
            fixed = [((f"Fin_Fix{i}", f"fixed_{_r:g}", "none"), _r) for i in range(1, 10)]
        _best = os.environ.get("S2U_BEST_RATE")             # ADDED 2026-12-20: one more fixed lender, at the best rate of the cell
        if _best:
            fixed.append((("Fin_Best", f"fixed_{float(_best):g}", "none"), float(_best)))
        run_exp.BASE_FINANCIERS = [(n, base.STRATEGY, p) for n, p in LINEUP] + [f for f, _ in fixed]
        run_exp.FINANCIER_NAMES = [f[0] for f in run_exp.BASE_FINANCIERS]
        run_exp.APR_STRATEGIES = [f[1] for f in run_exp.BASE_FINANCIERS]
        if os.environ.get("S2U_ALL_POLICY"):                # ADDED 2026-12-12 (Stage 3): the same screener on EVERY lender, the fixed lenders too
            run_exp.BASE_FINANCIERS = [(n, s, os.environ["S2U_ALL_POLICY"]) for n, s, _ in run_exp.BASE_FINANCIERS]
        run_exp.WHOLESALER_POLICIES = [f[2] for f in run_exp.BASE_FINANCIERS]
        run_exp.BASE_APRS = [cb11.APR_MIN] * len(LINEUP) + [a for _, a in fixed]
        run_exp.PURE_RL_FINANCIERS = set()
        run_exp.REPORT_OUTPUT_PATH = folder / "last_report.txt"
        run_exp.SUMMARY_OUTPUT_PATH = folder / "last_summary.xlsx"
        run_exp.FALLBACK_OUTPUT_DIR = folder / "checkpoint_fallback"
        run_exp.DETAILED_EXCEL_PREFIX = str(folder / "simulation_results")
        if sim.REGIME_HOOK is not None:
            raise SystemExit("REGIME_HOOK is already in use")
        sim.REGIME_HOOK = hook
        original_run = run_exp.run_simulation

        def run_and_keep(**kwargs):
            frames = original_run(**kwargs)
            captured["summary"] = frames["Financier_Summary"]
            return frames

        run_exp.run_simulation = run_and_keep
        print("Stage 2 u5o lineup: " + ", ".join(f"{n} ({p})" for n, _, p in run_exp.BASE_FINANCIERS), flush=True)
        original_main()

    run_exp.main = main_stage2
    type_model = f"0,0.50,0,0.02,0.05,0.10,0.02,25,55,{o.shock},{o.shock},{o.shock}"     # as train_rl_move (constant market)
    if point is not None:
        type_model = f"0,0.50,0,{pf},{pf},{pf},{mf},25,55,{point['shock']},{point['shock']},{point['shock']}"
    sys.argv = ["run_stage1_base_rate.py", "--no-adaptive", "--fixed-rates", *rates, "--fixed-acceptance",
                "--type-model", type_model, "--probability-only", "--apr-max", "30", "--capitals", f"{o.capital:g}",
                "--days", str(o.days), "--seed-list", str(o.seed), "--no-report", "--out-tag", "rl_move"]
    try:
        runpy.run_path(str(ROOT / "run_stage1_base_rate.py"), run_name="__main__")
        if "summary" not in captured:
            raise SystemExit("the simulation finished without a lender summary")
    except BaseException as exc:
        (folder / "status.json").write_text(json.dumps(dict(status="failed", reason=repr(exc))), encoding="utf-8")
        raise
    summary = captured["summary"]
    rows = []
    for L in lenders:
        write_rows(L["folder"] / "daily.csv", L["daily"])
        write_rows(L["folder"] / "decisions.csv", L["decisions"])
    for _, r in summary.iterrows():
        name = str(r["financier"])
        L = next((x for x in lenders if x["name"] == name), None)
        d = L["daily"] if L else []
        rows.append(dict(seed=o.seed, capital_m=o.capital, shock=o.shock, days=o.days, lender=name,
                         screener=L["policy"] if L else "none (fixed)",
                         profit=float(r["final_capital"]) - float(r["initial_capital"]),
                         loans=r.get("loans_issued", ""), defaults=r.get("defaults", ""),
                         mean_rate=sum(x["rate"] for x in d) / len(d) if d else "",
                         mean_util=sum(x["utilisation"] for x in d) / len(d) if d else ""))
    write_rows(folder / "result.csv", rows)
    if os.environ.get("VALIDATE_LOG"):
        import screen_validation_log
        screen_validation_log.write(captured.get("borrowers"))
    prem_rows = []                                          # ADDED 2026-12-12 (user): premium each lender charged each wholesaler
    for fin in captured.get("financiers", []):
        by = {}
        for ln in fin.loans:
            by.setdefault(ln.borrower.name, []).append(ln)
        for wname, ls in by.items():
            pr = [float(ln.risk_premium_at_issue) for ln in ls]
            n_def = sum(1 for ln in ls if getattr(ln, "is_default", False))
            prem_rows.append(dict(lender=fin.name, wholesaler=wname, loans=len(ls),
                                  mean_premium=round(sum(pr) / len(pr), 3), min_premium=round(min(pr), 3),
                                  max_premium=round(max(pr), 3),
                                  mean_base=round(sum(float(ln.base_apr_at_issue) for ln in ls) / len(ls), 3),
                                  mean_apr=round(sum(float(ln.apr) for ln in ls) / len(ls), 3),
                                  defaults=n_def, default_share=round(n_def / len(ls), 4),
                                  first_premium=round(pr[0], 3), last_premium=round(pr[-1], 3)))
    prem_rows.sort(key=lambda r: (r["lender"], r["wholesaler"]))
    write_rows(folder / "wholesaler_premiums.csv", prem_rows)
    # ADDED 2026-12-12 (user: "check the change in profits for each wholesaler"): profit per unit principal of each lender's loans to
    # each wholesaler, in consecutive periods of one average tenor (the wholesaler's mean tenor), and the change from the period before
    import wholesaler_breakeven_cb as _wbm
    per_rows = []
    for fin in captured.get("financiers", []):
        by = {}
        for ln in fin.loans:
            by.setdefault(ln.borrower.name, []).append(ln)
        for wname, ls in by.items():
            done = [ln for ln in ls if ln.closed and ln.closed_day is not None]
            if not done:
                continue
            h = sum(float(ln.tenor_days) for ln in done) / len(done)
            last_day = max(float(ln.closed_day) for ln in done)
            prev = None
            k = 0
            while k * h < last_day + h:
                lo, hi = k * h, (k + 1) * h
                pp = _wbm.period_profit(ls, lo, hi)
                n = sum(1 for ln in done if lo < float(ln.closed_day) <= hi)
                per_rows.append(dict(lender=fin.name, wholesaler=wname, period=k + 1, from_day=round(lo, 1), to_day=round(hi, 1),
                                     avg_tenor=round(h, 1), loans_closed=n,
                                     profit_pct=None if pp is None else round(pp, 3),
                                     change_vs_previous=None if (pp is None or prev is None) else round(pp - prev, 3),
                                     context=_wbm.CTX_NAMES[_wbm.change_band(None if (pp is None or prev is None) else pp - prev)]))
                prev = pp
                k += 1
    write_rows(folder / "wholesaler_period_profit.csv", per_rows)
    for fin in captured.get("financiers", []):
        _b = fin.__dict__.get("_wbcb")
        if _b is not None:
            write_rows(folder / "bandit_decisions.csv", _b.decision_rows())
            write_rows(folder / "bandit_table.csv", _b.table_rows())
    if os.environ.get("S2U_CHAIN"):                         # ADDED 2026-12-20: money totals per lender and wholesaler (supply chain)
        chain = []
        for fin in captured.get("financiers", []):
            by = {}
            for ln in fin.loans:
                by.setdefault(ln.borrower.name, []).append(ln)
            for wname, ls in by.items():
                chain.append(dict(lender=fin.name, wholesaler=wname, risk=ls[0].borrower.shock_probability, loans=len(ls),
                                  principal=sum(ln.principal for ln in ls), apr_x_principal=sum(ln.apr * ln.principal for ln in ls),
                                  apr_sum=sum(ln.apr for ln in ls),
                                  interest=sum(ln.total_interest_paid for ln in ls), penalty=sum(ln.total_penalty_paid for ln in ls),
                                  unpaid=sum(max(0.0, ln.principal - ln.total_principal_paid) for ln in ls),
                                  margin=sum(ln.realized_margin * ln.principal for ln in ls),
                                  loss_loans=sum(1 for ln in ls if ln.realized_margin * ln.principal - ln.total_interest_paid
                                                 - ln.total_penalty_paid + max(0.0, ln.principal - ln.total_principal_paid) < 0),
                                  open_loans=sum(1 for ln in ls if not ln.closed)))
        write_rows(folder / "chain_loans.csv", chain)
        write_rows(folder / "chain_requests.csv", [dict(wholesaler=b.name, risk=b.shock_probability, requests=b.__dict__.get("_n_requests", 0))
                                                   for b in captured.get("borrowers", [])])
    summary.to_csv(folder / "lender_summary.csv", index=False)    # written last: marks the run finished
    (folder / "status.json").write_text(json.dumps(dict(status="finished")), encoding="utf-8")
    for row in sorted(rows, key=lambda x: -x["profit"]):
        print(f"  {row['lender']:<18} {row['screener']:<20} profit {row['profit'] / 1e6:8.3f}M  loans {row['loans']}", flush=True)


def batch(a) -> int:
    seeds = a.seeds or ([SMOKE_SEED] if a.smoke else list(SEEDS))
    days = 60 if a.smoke else a.days
    cells = [(CAPS[0], "0.82")] if a.smoke else [(c, s) for c in CAPS for s in SHOCKS]
    if os.environ.get("S2U_CELLS") and not a.smoke:         # ADDED 2026-12-18: a subset of the 12 cells, "25:0.71,100:1.37" (capital in M : shock factor)
        cells = [(int(x.split(":")[0]), x.split(":")[1]) for x in os.environ["S2U_CELLS"].split(",")]
        assert all(c in CAPS and s in SHOCKS for c, s in cells), "S2U_CELLS: unknown cell"
    jobs = [(run_name(c, s, seed, days), c, s, seed, None) for seed in seeds for c, s in cells]
    if a.grid:                                              # ADDED 2026-12-12 (Stage 4): the Stage 1 robustness grid, 60 settings (utilbandit/uts_ceilgrid_common_points.csv)
        jobs = [(f"{PREFIX}_{pt[0]}{pt[1]}L{pt[2]}_s{seed}", None, None, seed, ",".join(pt)) for seed in seeds for pt in grid_points()]
    todo = [j for j in jobs if not (RESULTS / j[0] / "lender_summary.csv").is_file()]
    print(f"Stage 2 u5o runs still to do: {len(todo)} of {len(jobs)}")
    if a.dry_run or not todo:
        for n, c, s, seed, pt in todo[:: max(1, len(todo) // 5)][:5]:
            print(f"  {n}: " + (f"grid point {pt}" if pt else f"capital {c}M, shock {s}") + f", seed {seed}, {days} days")
        return 0
    for n, *_ in todo:                                      # a stopped run leaves a folder without results: remove it
        f = (RESULTS / n).resolve()
        if f.exists() and f.parent == RESULTS.resolve() and n.startswith(PREFIX + "_") and not (f / "lender_summary.csv").is_file():
            shutil.rmtree(f)
    logs = RESULTS / "s2u_logs"
    logs.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "RL_PREMIUM_", "PREM_", "SCR_", "GJC_"))}

    def go(job):
        n, c, s, seed, pt = job
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--one"] + (["--point", pt] if pt else ["--capital", str(c), "--shock", s]) + [
               "--seed", str(seed), "--days", str(days), "--name", n] + (["--with-fixed"] if a.with_fixed else [])
        for item in a.env:
            cmd += ["--env", item]
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=clean)
        (logs / f"{n}.log.txt").write_text(d.stdout[-4000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
        return d.returncode, n, d.stderr[-300:]

    bad = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (code, n, err) in enumerate(pool.map(go, todo), 1):
            if code:
                bad += 1
                print(f"FAILED {n}: {err}", flush=True)
            elif i % 20 == 0 or a.smoke:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}; run the same command again to retry")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--capital", type=float, default=25.)
    ap.add_argument("--shock", default="0")
    ap.add_argument("--seed", type=int, default=SMOKE_SEED)
    ap.add_argument("--name", default=None)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds instead of 57001-57030")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="one cell (25M, shock 0.82), seed 57999, 60 days")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--point", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--grid", action="store_true", help="Stage 4: the 60-setting Stage 1 robustness grid instead of the 12 cells (with --with-fixed: fixed lenders + LUR)")
    ap.add_argument("--with-fixed", action="store_true", help="keep the fixed-rate lenders 3-21 %% in the market")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="extra setting for every run (repeatable)")
    a = ap.parse_args()
    if a.one:
        a.name = a.name or run_name(int(a.capital), a.shock, a.seed, a.days)
        a.shock = float(a.shock)
        one_run(a)
        return 0
    return batch(a)


if __name__ == "__main__":
    sys.exit(main())

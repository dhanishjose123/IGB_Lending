#!/usr/bin/env python
"""Stage 1 with every lender's capital changing during the run (user, 2026-12-21).

Stage 1 lenders (IGB, LUR, fixed 3-21 %), shock factors 0, 0.71, 0.82 and 1.37, IGB floor BE+1 and plain score.  Capital of EVERY
lender: 25M from day 0, 50M from day 150, 100M from day 300, 50M from day 450, 25M from day 600; the run lasts 750 days.
One new seed (74001) by default = 4 runs cappath_igb_sh<shock>_s<seed>.  No SRS (user).

    python -B run_stage1_capital_path.py [--seeds 74001] [--workers 30] [--report]
Output: stage_results/stage1_capital_path/summary.txt and runs.csv
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_uts2_final as f

ROOT = f.ROOT
RES = ROOT / "rl_move" / "results"
OUT = ROOT / "stage_results" / "stage1_capital_path"
SHOCKS = ("0",)          # user 2026-12-21: no shock here
FIXED = ("3", "6", "9", "12", "15", "18", "21")
PHASES = [(0, 25), (150, 50), (300, 100), (450, 50), (600, 25)]     # first day, capital of each lender in million
DAYS = 750
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_", "IGB", "RL_PREMIUM_", "PREM_", "SCR_", "REGIME_")


def name_of(shock, seed):
    return f"cappath_igb_sh{shock.replace('.', 'p')}_s{seed}"


def run(job):
    shock, seed = job
    name = name_of(shock, seed)
    folder = RES / name
    if (folder / "lender_summary.csv").is_file():
        return True
    if folder.exists():
        shutil.rmtree(folder)
    cmd = [os.sys.executable, "-B", str(ROOT / "rl_move" / "igb_v5.py"), "--capital", "25", "--shock", shock, "--days", str(DAYS),
           "--seed", str(seed), "--name", name, "--market", "1e", "--fixed-rates", *FIXED,
           "--env", "REGIME_ENTRY=0", "--env", "REGIME_NO_SCENARIO=1",
           "--env", "REGIME_CAPITAL_PATH=" + ",".join(f"{d}:{c}" for d, c in PHASES)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    env.update(IGB2_BE="1", IGB2_SCORE="plain")
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    ok = (folder / "lender_summary.csv").is_file()
    if not ok:
        print(f"FAILED {name}: {d.stderr[-1200:]}", flush=True)
    return ok


def report(seeds) -> None:
    rows = []
    for shock in SHOCKS:
        for seed in seeds:
            folder = RES / name_of(shock, seed)
            if not (folder / "lender_summary.csv").is_file():
                continue
            m = pd.read_csv(next((folder / "regime").glob("*_daily.csv")))
            m["earned"] = (m.equity - m.prev_equity - m.flow) / 1e6
            m["period"] = np.searchsorted([d for d, _ in PHASES], m.day, side="right")
            seen = [round(v / 1e6) for v in m[m.financier == "Fin_RLMove"].groupby("period").contributed.last()]
            if seen != [c for _, c in PHASES]:
                print(f"CHECK {name_of(shock, seed)}: capital at the end of each period is {seen}")
            s = pd.read_csv(folder / "lender_summary.csv").set_index("financier")
            for (lender, period), v in m.groupby(["financier", "period"]).earned.sum().items():
                rows.append(dict(shock=float(shock), seed=seed, lender=lender, period=period, profit=v,
                                 unpaid=float(s.default_amount[lender]) / 1e6))
    if not rows:
        print("no finished runs")
        return
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "runs.csv", index=False)
    lender_total = d.groupby(["lender", "shock", "seed"]).profit.sum().groupby(["lender", "shock"]).mean().unstack("shock")
    lender_total["all shocks"] = lender_total.sum(axis=1)
    period = d[d.lender == "Fin_RLMove"].groupby(["shock", "period"]).profit.mean().unstack("period")
    period.columns = [f"{PHASES[i - 1][1]}M from day {PHASES[i - 1][0]}" for i in period.columns]
    lines = [f"seeds {sorted(d.seed.unique().tolist())}; profit in Rs M", "", "profit of each lender by shock factor",
             lender_total.sort_values("all shocks", ascending=False).round(2).to_string(), "", "IGB profit by capital period",
             period.round(2).to_string(), "", "unpaid principal of IGB by shock factor",
             d[d.lender == "Fin_RLMove"].groupby("shock").unpaid.mean().round(3).to_string()]
    # user 2026-12-21: the best rate of each market is already known (best_fixed_30): set IGB's quote beside it, period by period
    import run_supply_chain as sc
    best = sc.best_rates()
    quotes = []
    for shock in SHOCKS:
        for seed in seeds:
            folder = RES / name_of(shock, seed)
            if (folder / "lender_summary.csv").is_file():
                q = pd.read_csv(folder / "daily.csv")
                q["period"] = np.searchsorted([a for a, _ in PHASES], q.day, side="right")
                for i, x in q.groupby("period"):
                    quotes.append(dict(shock=shock, seed=seed, period=i, all_days=x.rate.mean(),
                                       last50=x[x.day >= x.day.min() + 100].rate.mean(), util=100 * x.utilisation.mean()))
    t = pd.DataFrame(quotes).groupby(["shock", "period"])[["all_days", "last50", "util"]].mean().reset_index()
    t["capital M"] = [PHASES[i - 1][1] for i in t.period]
    t["best rate"] = [best[(c, s)] for c, s in zip(t["capital M"], t.shock)]
    t["gap (last 50 days)"] = t.last50 - t["best rate"]
    lines += ["", "IGB quote (%) against the known best rate of the same capital and shock factor (at 1.37 with 50M or 100M no rate "
                  "earns a profit: the least harmful one is shown)",
              t[["shock", "period", "capital M", "best rate", "all_days", "last50", "gap (last 50 days)", "util"]].round(2).to_string(index=False)]
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[74001])
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        jobs = [(sh, s) for s in a.seeds for sh in SHOCKS]
        with ThreadPoolExecutor(max_workers=min(30, max(1, a.workers))) as pool:
            bad = sum(not ok for ok in pool.map(run, jobs))
        print(f"finished; failed {bad} of {len(jobs)}", flush=True)
        if bad:
            return 1
    report(a.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

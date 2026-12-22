#!/usr/bin/env python
"""run_entry_exit_100d.py with the Stage 1 lenders (user, 2026-12-21: "I want the lenders to be as in stage 1").

Permanent: the adaptive lender (SRS or IGB), LUR and fixed 3, 6, 9, 12, 15, 18, 21 %, each Rs 50M.  Added on top: two of the entrants
quoting 5, 7, 8, 10 or 11 % (none of these is a Stage 1 rate) with Rs 100M each, in on days 100, 300, 500, 700, out 100 days later.
NEW seeds 73001-73030, SRS and IGB paired = 60 runs ee100s1_<method>_s<seed>.

    python -B run_entry_exit_100d_stage1.py --smoke | --workers 30 | --report
Output: stage_results/entry_exit_100d_stage1/summary.txt, runs.csv and returns.csv
"""
from __future__ import annotations

import sys

import pandas as pd

import run_entry_exit_100d as e

PERMANENT = ["3", "6", "9", "12", "15", "18", "21"]
ENTERING = ["5", "7", "8", "10", "11"]
e.METHODS = {"igb": "IGB"}          # user 2026-12-21: IGB only, no SRS
e.ENTRANTS = [f"Fin_{r}pct" for r in ENTERING]
e.SEEDS = range(73001, 73031)
e.OUT = e.ROOT / "stage_results" / "entry_exit_100d_stage1"
e.name_of = lambda method, seed: f"ee100s1_{method}_s{seed}"
e.SCHEDULE = e.SCHEDULE + ["--env", "REGIME_ENTRANTS=" + ",".join(e.ENTRANTS), "--fixed-rates", *sorted(PERMANENT + ENTERING, key=int)]


def returns() -> None:
    rows = []
    for method, label in e.METHODS.items():
        for seed in e.SEEDS:
            if not e.finished((method, seed)):
                continue
            s = pd.read_csv(e.RES / e.name_of(method, seed) / "lender_summary.csv")
            for r in s[~s.financier.isin(e.ENTRANTS)].itertuples():
                rows.append(dict(run=label, lender=r.financier, seed=seed, profit=(r.final_capital - r.initial_capital) / 1e6,
                                 ret=(r.final_capital / r.initial_capital - 1) * 100))
    if not rows:
        return
    g = pd.DataFrame(rows).groupby(["run", "lender"]).agg(profit=("profit", "mean"), return_2y=("ret", "mean"), lowest=("ret", "min"),
                                                          highest=("ret", "max"), loss_runs=("ret", lambda x: int((x < 0).sum())))
    g.to_csv(e.OUT / "returns.csv")
    print("permanent lenders, mean over seeds (profit Rs M, return % over 730 days)")
    print(g.round(2).to_string())


if __name__ == "__main__":
    code = e.main()
    if not code and not {"--smoke", "--dry-run"} & set(sys.argv):
        returns()
    raise SystemExit(code)

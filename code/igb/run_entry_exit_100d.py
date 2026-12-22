#!/usr/bin/env python
"""Entry and exit market with 100-day cycles (user, 2026-12-21).

The market of stage 1c (50M, no shock, 730 days, --market 1e), except the entry schedule: two of the five entrants enter with
Rs 100M each on day 100, leave on day 200, two enter again on day 300, and so on (REGIME_ENTRY_EVERY=100).
SRS (u5m settings) and IGB_v5 (floor BE+1, plain score) on the same NEW seeds 72001-72030, paired = 60 runs
ee100_srs_s<seed>, ee100_igb_s<seed>.

    python -B run_entry_exit_100d.py --dry-run
    python -B run_entry_exit_100d.py --smoke        (seed 71999, both methods; checks the entries and exits happen)
    python -B run_entry_exit_100d.py --workers 30   (finished runs are skipped, then the report)
    python -B run_entry_exit_100d.py --report
Output: stage_results/entry_exit_100d/summary.txt and runs.csv
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_u5m as u
import run_uts2_final as f

ROOT = f.ROOT
RES = ROOT / "rl_move" / "results"
OUT = ROOT / "stage_results" / "entry_exit_100d"
SEEDS = range(72001, 72031)
ENTRANTS = ["Fin_5pct", "Fin_6pct", "Fin_7pct", "Fin_10pct", "Fin_11pct"]
SCHEDULE = ["--env", "REGIME_ENTRY_EVERY=100", "--env", "REGIME_ENTRY_CAPITALS=100000000"]
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB4_", "CB5_", "CB6_", "CB7_", "CB8_", "CB9_", "CB10_", "CB11_", "CB14_", "IGB", "RL_PREMIUM_",
        "PREM_", "SCR_", "REGIME_")
METHODS = {"srs": "SRS", "igb": "IGB"}


def name_of(method, seed):
    return f"ee100_{method}_s{seed}"


def command(method, seed):
    name = name_of(method, seed)
    cmd = f.uts_cmd(f.m.base_cmd("x", name, 50, 0, 730, seed) + ["--market", "1e"], name, 50, 0, 730, seed) + SCHEDULE
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    if method == "srs":
        env.update({**f.BASE_ENV, **u.VERSION, "RL_BE_OFFSET": "1"})
    else:
        cmd[2] = str(ROOT / "rl_move" / "igb_v5.py")
        env.update(IGB2_BE="1", IGB2_SCORE="plain")
    return cmd, env


def finished(job):
    return (RES / name_of(*job) / "lender_summary.csv").is_file()


def run(job):
    if finished(job):
        return True
    folder = RES / name_of(*job)
    if folder.exists():
        shutil.rmtree(folder)
    cmd, env = command(*job)
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    if not finished(job):
        print(f"FAILED {name_of(*job)}: {d.stderr[-1200:]}", flush=True)
    return finished(job)


def present(job) -> dict:
    """Number of entrants in the market on days 50, 150, 250, 350 ... 650 (expected 0, 2, 0, 2, 0, 2, 0)."""
    daily = pd.read_csv(next((RES / name_of(*job) / "regime").glob("*_daily.csv")))
    x = daily[daily.financier.isin(ENTRANTS)]
    return {d: int((x[x.day == d].contributed > 50e6).sum()) for d in range(50, 700, 100)}   # an exit is paid out as loans return: a small rest can stay


def report(seeds) -> None:
    rows = []
    for seed in seeds:
        for method, label in METHODS.items():
            if not finished((method, seed)):
                continue
            r = pd.read_csv(RES / name_of(method, seed) / "lender_summary.csv").set_index("financier")
            p = (r.final_capital - r.initial_capital) / 1e6
            d = pd.read_csv(RES / name_of(method, seed) / "daily.csv")
            rows.append(dict(seed=seed, method=label, profit=p["Fin_RLMove"], lur=p.get("Fin_SimpleUtil", np.nan),
                             rate=d.rate.mean(), utilisation=d.utilisation.mean() * 100))
    if not rows:
        print("no finished runs")
        return
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "runs.csv", index=False)
    wide = d.pivot(index="seed", columns="method", values="profit").dropna()
    lines = [f"seeds with both methods: {len(wide)}", "", "mean per run (profit Rs M)",
             d.groupby("method")[["profit", "lur", "rate", "utilisation"]].mean().round(3).to_string()]
    if len(wide) and {"SRS", "IGB"} <= set(wide):
        x = (wide.IGB - wide.SRS).to_numpy()
        bs = np.random.default_rng(0).choice(x, (10000, len(x))).mean(axis=1)
        lines += ["", f"IGB - SRS profit: {x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}], "
                      f"IGB higher in {(x > 0).sum()}/{len(x)} seeds"]
    lines += ["", "runs with a loss: " + str((d[d.profit < 0].groupby("method").size()).to_dict())]
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    for flag in ("--dry-run", "--smoke", "--report"):
        ap.add_argument(flag, action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        for method in METHODS:
            cmd, env = command(method, SEEDS[0])
            print(" ".join(cmd[2:]))
        print(f"{sum(not finished((m, s)) for m in METHODS for s in SEEDS)} of {len(METHODS) * len(SEEDS)} runs to do")
        return 0
    if a.report:
        report(SEEDS)
        return 0
    seeds = [71999] if a.smoke else list(SEEDS)
    jobs = [(m, s) for s in seeds for m in METHODS]
    with ThreadPoolExecutor(max_workers=min(30, max(1, a.workers))) as pool:
        bad = sum(not ok for ok in pool.map(run, jobs))
    print(f"finished; failed {bad} of {len(jobs)}", flush=True)
    if bad:
        return 1
    if a.smoke:
        ok = True
        for job in jobs:
            seen = present(job)
            print(name_of(*job), "entrants in the market by day:", seen)
            ok &= list(seen.values()) == [0, 2, 0, 2, 0, 2, 0]
        print("schedule check:", "ok" if ok else "WRONG")
        return 0 if ok else 1
    report(SEEDS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

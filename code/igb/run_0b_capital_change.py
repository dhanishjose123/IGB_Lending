#!/usr/bin/env python
"""Stage 0b sub-part: how fast do the searches follow a change in market capital?  (user 2026-12-20)

Every lender's capital is 25M for days 0-179, 100M for days 180-359 (funds enter) and 25M again for days 360-539 (funds exit).
No new lender joins: the same lenders add and later withdraw capital; a withdrawal is paid as loans return the cash.
No shock.  One adaptive lender (SRS, FH-UCB, GP-UCB or CB-4) with LUR and fixed 3-21 %, run exactly as in
run_bandit_benchmark.py (work folder C:\\egt_bench, 3 % opening, 2-day decisions, breakeven + 1 floor).
FH-UCB and GP-UCB fade old readings with half-life = average tenor (user 2026-12-20).
10 new seeds 65001-65010, paired over the four methods = 40 runs cap0n_<method>_s<seed>.  Exploratory; CB-4's table and the
UCB settings are not retrained or tuned for this market.

    python -B run_0b_capital_change.py --dry-run
    python -B run_0b_capital_change.py --smoke       (seed 65999, all four methods, checks the capital really changes)
    python -B run_0b_capital_change.py --workers 30  (finished runs are skipped, then the report)
    python -B run_0b_capital_change.py --report
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_bandit_benchmark as b

SEEDS = range(65001, 65011)
METHODS = {"srs": "SRS", "fhs": "FH-UCB", "gps": "GP-UCB", "cb4s": "CB-4"}
DAYS = 540
PHASES = [(0, 180, 25), (180, 360, 100), (360, 540, 25)]        # first day, end day, capital in million
FIXED = ("3", "6", "9", "12", "15", "18", "21")
MARKET = {"REGIME_ENTRY": "0", "REGIME_NO_SCENARIO": "1",
          "REGIME_CAPITAL_PATH": ",".join(f"{a}:{c}" for a, _, c in PHASES)}
RES = b.WORK / "rl_move" / "results"
OUT = b.ROOT / "stage_results" / "stage0b_capital_change"


def sync():
    """Copy the benchmark scripts to the work folder once, before any run (only those that changed)."""
    for script in ("bench_fade.py", "bench_ucb.py", "bench_profit.py", "bench_together.py"):
        src, dst = b.ROOT / "rl_move" / script, b.WORK / "rl_move" / script
        if src.is_file() and dst.parent.is_dir() and not (dst.is_file() and filecmp.cmp(src, dst, shallow=False)):
            shutil.copy2(src, dst)


sync()


def fade(method, cmd, env):
    """Fading memory (half-life = average tenor) for FH-UCB, GP-UCB, UCB1 and LinUCB.  SRS and frozen CB-4 are unchanged."""
    env["BENCH_FADE"] = "1"
    env["RL_BE_FLOOR"] = "none"              # user 2026-12-20: no breakeven floor for any method, SRS included
    if method == "fhs":
        cmd[2] = str(b.WORK / "rl_move" / "bench_fade.py")


def name_of(method, seed):
    return f"cap0n_{method}_s{seed}"


def command(method, seed):
    cmd, env = b.command(method, 25, "0", seed, name_of(method, seed), b.WORK)
    fade(method, cmd, env)
    cmd[cmd.index("--days") + 1] = str(DAYS)
    cmd += ["--market", "1e", "--fixed-rates", *FIXED]          # 1e = the entry point for capital changes; --env replaces its schedule
    for key, value in MARKET.items():
        cmd += ["--env", f"{key}={value}"]
    return cmd, env


def finished(method, seed):
    return (RES / name_of(method, seed) / "lender_summary.csv").is_file()


def run(job):
    method, seed = job
    name = name_of(method, seed)
    if (RES / name).exists():
        shutil.rmtree(RES / name)                               # a stopped run of this script
    cmd, env = command(method, seed)
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=b.WORK, env=env)
    (b.WORK / "stage_results" / f"{name}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    return finished(method, seed), name, d.stderr[-700:]


def run_all(jobs, workers):
    todo = [j for j in jobs if not finished(*j)]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)
    bad = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, (ok, name, err) in enumerate(pool.map(run, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name}: {err}", flush=True)
            elif i % 10 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}", flush=True)
    return bad


def read(method, seed):
    """(daily rows of the adaptive lender, daily rows of every lender) with the phase number of each day."""
    folder = RES / name_of(method, seed)
    own = pd.read_csv(folder / "daily.csv")
    market = pd.read_csv(next((folder / "regime").glob("*_daily.csv")))
    market["earned"] = market.equity - market.prev_equity - market.flow
    for d in (own, market):
        d["phase"] = np.searchsorted([a for a, _, _ in PHASES], d.day, side="right") - 1
    return own, market


def report(seeds):
    rows, paths = [], []
    for method, label in METHODS.items():
        for seed in seeds:
            if not finished(method, seed):
                continue
            own, market = read(method, seed)
            earned = market.groupby(["phase", "financier"]).earned.sum() / 1e6
            for i, (start, end, cap) in enumerate(PHASES):
                p = earned.loc[i]
                fixed = p[p.index.str.endswith("pct")]
                best_rate = float(fixed.idxmax().replace("Fin_", "").replace("pct", ""))
                x = own[own.phase == i]
                near = x[(x.rate - best_rate).abs() <= 1]
                rows.append(dict(method=label, seed=seed, phase=i + 1, capital=cap, rate=x.rate.mean(),
                                 utilisation=x.utilisation.mean() * 100, profit=p["Fin_RLMove"], best_fixed=fixed.max(),
                                 best_fixed_rate=best_rate, days_to_near=(near.day.iloc[0] - start) if len(near) else np.nan,
                                 share_near=len(near) / max(1, len(x)) * 100,
                                 contributed=market[(market.phase == i) & (market.financier == "Fin_RLMove")].contributed.iloc[-1] / 1e6))
            paths.append(own[["day", "rate", "utilisation"]].assign(method=label, seed=seed))
    if not rows:
        print("no finished runs")
        return
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_seed_phase.csv", index=False)
    print("\nCapital of the adaptive lender at the end of each phase, Rs M (expected 25, 100, 25):",
          d.groupby("phase").contributed.mean().round(1).tolist())
    table = d.groupby(["phase", "capital", "method"])[["rate", "utilisation", "profit", "best_fixed", "best_fixed_rate",
                                                       "days_to_near", "share_near"]].mean().round(2)
    print(table.to_string())
    table.to_csv(OUT / "phase_means.csv")
    total = d.groupby(["method", "seed"]).profit.sum().unstack(0)
    print("\nTotal profit per seed, Rs M:")
    print(total.mean().round(3).sort_values(ascending=False).to_string())
    for other in total.columns.drop("SRS", errors="ignore"):
        if "SRS" in total:
            x = (total.SRS - total[other]).dropna()
            print(f"SRS - {other}: {x.mean():+.3f} Rs M, SRS higher in {(x > 0).sum()}/{len(x)} seeds")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean = pd.concat(paths).groupby(["method", "day"])[["rate", "utilisation"]].mean()
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for label in METHODS.values():
        if label in mean.index.get_level_values(0):
            ax[0].plot(mean.loc[label].rate, label=label, lw=1.4)
            ax[1].plot(mean.loc[label].utilisation * 100, label=label, lw=1.0)
    for a in ax:
        for start, _, _ in PHASES[1:]:
            a.axvline(start, color="grey", ls="--", lw=0.8)
    for start, end, cap in PHASES:
        ax[0].text((start + end) / 2, 1.02, f"capital Rs {cap}M", ha="center", transform=ax[0].get_xaxis_transform())
    ax[0].set_ylabel("base rate (% APR)")
    ax[1].set_ylabel("utilisation (%)")
    ax[1].set_xlabel("day")
    ax[0].legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rate_after_capital_change.pdf")
    fig.savefig(OUT / "rate_after_capital_change.png", dpi=200)
    print(f"\nfigure and tables in {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    for flag in ("--dry-run", "--smoke", "--report"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    a = ap.parse_args()
    for key in [k for k in METHODS if k not in a.methods]:
        del METHODS[key]
    if not (b.WORK / "copy_complete.txt").is_file():
        raise SystemExit("work folder missing: run  python -B run_bandit_benchmark.py --setup  first")
    if a.dry_run:
        for method in METHODS:
            cmd, _ = command(method, SEEDS[0])
            print(" ".join(cmd[2:]))
        print(f"{sum(not finished(m, s) for m in METHODS for s in SEEDS)} of {len(METHODS) * len(SEEDS)} runs to do")
        return
    if a.smoke:
        if not run_all([(m, 65999) for m in METHODS], len(METHODS)):
            report([65999])
        return
    if not a.report and run_all([(m, s) for m in METHODS for s in SEEDS], a.workers):
        raise SystemExit(1)
    report(SEEDS)


if __name__ == "__main__":
    main()

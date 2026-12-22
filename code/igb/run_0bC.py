#!/usr/bin/env python
"""Stage 0b, step 0bC: the searches at constant capital, then under a change in capital  (user 2026-12-20).

Methods: SRS, FH-UCB, GP-UCB, CB-4 (learn from the score); UCB1, LinUCB, LinUCB + util (learn from loan profit).
One adaptive lender with LUR and fixed rates 3-21 %, no shock.  Exploratory: no gate, nothing tuned.
Fading memory (user 2026-12-20): FH-UCB, GP-UCB, UCB1 and both LinUCB weight a reading of age a days by 0.5 ** (a / H), H = average
tenor of the lender's recently closed loans.  SRS and CB-4 (frozen table) are unchanged.
NO breakeven floor for any method, SRS included (user 2026-12-20), in all three steps.
  step 1: constant capital 25M, 50M, 100M, 365 days, seeds 65101-65110 = 7 x 3 x 10 = 210 runs cap0n1_<method>_c<cap>_s<seed>
  step 2: capital 25M -> 100M -> 25M (days 0/180/360 of 540), seeds 65001-65010 = 70 runs cap0n_<method>_s<seed>

  step 3: after steps 1 and 2, all seven COMPETE in one market (no LUR, no fixed rates), capital of EACH 25M -> 100M -> 25M,
          seeds 65201-65210 = 10 runs togn7_s<seed>

    python -B run_0bC.py --dry-run
    python -B run_0bC.py --workers 30            (steps 1, 2, 3 in order; finished runs are skipped)
    python -B run_0bC.py --step 1 --workers 30
    python -B run_0bC.py --report
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import run_0b_capital_change as c
import run_0b_profit as p
import run_0b_together as t

LABELS = {**c.METHODS, **{key: label for key, (_, label) in p.MODELS.items()}}


CAPS = (25, 50, 100)
SEEDS1 = range(65101, 65111)
OUT1 = c.b.ROOT / "stage_results" / "stage0bC_constant"
SEEDS3 = range(65201, 65211)


def step3(workers, dry, report_only):
    """All seven searches as competing lenders in one capital-change market (run_0b_together.py)."""
    t.PREFIX, t.TOGETHER = "togn7", "fhs,gps,cb4s,ucb1p,linp,linup"
    t.OUT = c.b.ROOT / "stage_results" / "stage0bC_together"
    t.LENDERS = {"Fin_RLMove": "SRS", "Fin_FHUCB": "FH-UCB", "Fin_GPUCB": "GP-UCB", "Fin_CB4": "CB-4",
                 "Fin_UCB1": "UCB1 (profit)", "Fin_LinUCB": "LinUCB (profit)", "Fin_LinUCBu": "LinUCB (profit + util)"}
    jobs = [s for s in SEEDS3 if not t.done(s)]
    print(f"0bC step 3 (all seven compete): {len(jobs)} of {len(SEEDS3)} runs to do", flush=True)
    if dry:
        return 0
    if not report_only:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(t.run, jobs))
    t.report(list(SEEDS3))
    return 0 if report_only else sum(not t.done(s) for s in SEEDS3)


def name1(method, cap, seed):
    return f"cap0n1_{method}_c{cap}_s{seed}"


def done1(job):
    return (c.RES / name1(*job) / "lender_summary.csv").is_file()


def one1(job):
    method, cap, seed = job
    name = name1(*job)
    if (c.RES / name).exists():
        shutil.rmtree(c.RES / name)
    if method in p.MODELS:
        cmd, env = c.b.command("srs", cap, "0", seed, name, c.b.WORK)
        cmd[2] = str(c.b.WORK / "rl_move" / "bench_profit.py")
        env["PROFIT_MODEL"] = p.MODELS[method][0]
    else:
        cmd, env = c.b.command(method, cap, "0", seed, name, c.b.WORK)
    c.fade(method, cmd, env)
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=c.b.WORK, env=env)
    (c.b.WORK / "stage_results" / f"{name}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    ok = done1(job)
    print(f"{'done  ' if ok else 'FAILED'} {name}" + ("" if ok else ": " + d.stderr[-1200:]), flush=True)
    return ok


def report1():
    rows = []
    for method, label in LABELS.items():
        for cap in CAPS:
            for seed in SEEDS1:
                if not done1((method, cap, seed)):
                    continue
                folder = c.RES / name1(method, cap, seed)
                profit = c.b.profits(folder / "lender_summary.csv")
                daily = pd.read_csv(folder / "daily.csv")
                rows.append(dict(method=label, capital=cap, seed=seed, profit=profit["Fin_RLMove"] / 1e6,
                                 best_fixed=max(v for k, v in profit.items() if k.endswith("pct")) / 1e6,
                                 rate=daily.rate.mean(), utilisation=daily.utilisation.mean() * 100))
    if not rows:
        print("step 1: no finished runs")
        return
    d = pd.DataFrame(rows)
    OUT1.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT1 / "per_run.csv", index=False)
    means = d.groupby(["capital", "method"])[["profit", "best_fixed", "rate", "utilisation"]].mean().round(3)
    means["seeds"] = d.groupby(["capital", "method"]).size()
    means.to_csv(OUT1 / "means.csv")
    print("\nStep 1, constant capital, no shock (mean per seed; profit in Rs M; best_fixed is chosen with hindsight in that run):")
    print(means.to_string())
    total = d.pivot_table(index=["method", "seed"], columns="capital", values="profit").dropna().sum(axis=1).unstack(0)
    if len(total):
        print(f"\nTotal over 25/50/100M per seed, Rs M ({len(total)} seeds complete):")
        print(total.mean().round(3).sort_values(ascending=False).to_string())
        if "SRS" in total:
            for other in total.columns.drop("SRS"):
                x = total.SRS - total[other]
                print(f"SRS - {other}: {x.mean():+.3f}, SRS higher in {(x > 0).sum()}/{len(x)} seeds")
    print(f"tables in {OUT1}")


def todo(seeds):
    return [(m, s) for s in seeds for m in LABELS if not c.finished(m, s)]


def one(job):
    method, seed = job
    if method in p.MODELS:
        return p.run((method, seed, c.DAYS, c.name_of(method, seed)))
    ok, name, err = c.run(job)
    print(f"{'done  ' if ok else 'FAILED'} {name}" + ("" if ok else ": " + err), flush=True)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(c.SEEDS))
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--step", choices=("1", "2", "3", "all"), default="all")
    a = ap.parse_args(argv)
    if not (c.b.WORK / "copy_complete.txt").is_file():
        raise SystemExit("work folder missing: run  python -B run_bandit_benchmark.py --setup  first")
    failed = 0
    if a.step in ("1", "all"):
        jobs = [(m, cap, s) for s in SEEDS1 for cap in CAPS for m in LABELS if not done1((m, cap, s))]
        print(f"0bC step 1 (constant capital): {len(jobs)} of {len(LABELS) * len(CAPS) * len(SEEDS1)} runs to do", flush=True)
        if not a.dry_run:
            if not a.report:
                with ThreadPoolExecutor(a.workers) as pool:
                    failed += sum(not ok for ok in pool.map(one1, jobs))
            report1()
    if a.step in ("2", "all"):
        jobs = todo(a.seeds)
        print(f"0bC step 2 (capital change): {len(jobs)} of {len(LABELS) * len(a.seeds)} runs to do", flush=True)
        if not a.dry_run:
            if not a.report:
                with ThreadPoolExecutor(a.workers) as pool:
                    failed += sum(not ok for ok in pool.map(one, jobs))
            c.METHODS.update(LABELS)
            c.report(a.seeds)
    if a.step in ("3", "all"):
        failed += step3(a.workers, a.dry_run, a.report)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

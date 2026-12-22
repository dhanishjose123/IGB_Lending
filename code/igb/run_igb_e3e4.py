#!/usr/bin/env python
"""E3 and E4 for IGB (user, 2026-12-21): the method-selection tests of run_0bC.py (steps 1 and 2) with IGB_v5.

Same market, work folder, seeds and rules as the stored runs of the other methods, so the comparison is paired (the seeds are
reused on purpose): no breakeven floor for any method.  IGB_v5 with plain score, 2-day decisions, opening at 3 %.
  E3: constant capital 25M, 50M, 100M, 365 days, seeds 65101-65110   = 30 runs cap0n1_igb5_c<cap>_s<seed>
  E4: capital 25M -> 100M -> 25M over 540 days, seeds 65001-65010    = 10 runs cap0n_igb5_s<seed>

    python -B run_igb_e3e4.py --smoke        (one run of each, seed 65999; prints IGB's first decisions)
    python -B run_igb_e3e4.py --workers 30   (finished runs are skipped, then the report)
    python -B run_igb_e3e4.py --report
Output: stage_results/igb_e3e4/summary.txt and CSV files.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_0bC as r

c, b = r.c, r.c.b
OUT = b.ROOT / "stage_results" / "igb_e3e4"
ME = "igb5"
E3_SEEDS, E4_SEEDS, CAPS = list(r.SEEDS1), list(c.SEEDS), r.CAPS


def name(exp, seed, cap=None):
    return r.name1(ME, cap, seed) if exp == "E3" else c.name_of(ME, seed)


def done(job):
    return (c.RES / name(*job) / "lender_summary.csv").is_file()


def command(job):
    exp, seed, cap = job
    cmd, env = b.command("igbs", cap or 25, "0", seed, name(*job), b.WORK)
    cmd = [x.replace("igb_v1.py", "igb_v5.py") for x in cmd]
    env = {k: v for k, v in env.items() if not k.startswith(("IGB", "CB14_"))}
    env.update(IGB2_BE="1", IGB2_SCORE="plain", RL_BE_FLOOR="none")
    if exp == "E4":
        cmd[cmd.index("--days") + 1] = str(c.DAYS)
        cmd += ["--market", "1e", "--fixed-rates", *c.FIXED]
        for key, value in c.MARKET.items():
            cmd += ["--env", f"{key}={value}"]
    return cmd, env


def run(job):
    if done(job):
        return True
    folder = c.RES / name(*job)
    if folder.exists():
        shutil.rmtree(folder)
    cmd, env = command(job)
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=b.WORK, env=env)
    (b.WORK / "stage_results" / f"{name(*job)}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    if not done(job):
        print(f"FAILED {name(*job)}: {d.stderr[-1200:]}", flush=True)
    return done(job)


def compare(total: pd.DataFrame, lines: list) -> None:
    """total: one row per seed, one column per method."""
    lines.append(total.mean().round(3).sort_values(ascending=False).to_string())
    rng = np.random.default_rng(0)
    for other in total.columns.drop("IGB"):
        x = (total.IGB - total[other]).dropna().to_numpy()
        bs = rng.choice(x, (10000, len(x))).mean(axis=1)
        lines.append(f"  IGB - {other}: {x.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}], "
                     f"IGB higher in {(x > 0).sum()}/{len(x)} seeds")


def report() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {**r.LABELS, ME: "IGB"}
    rows = []
    for method, label in labels.items():
        for cap in CAPS:
            for seed in E3_SEEDS:
                folder = c.RES / r.name1(method, cap, seed)
                if not (folder / "lender_summary.csv").is_file():
                    continue
                daily = pd.read_csv(folder / "daily.csv")
                rows.append(dict(method=label, capital=cap, seed=seed,
                                 profit=b.profits(folder / "lender_summary.csv")["Fin_RLMove"] / 1e6,
                                 rate=daily.rate.mean(), utilisation=daily.utilisation.mean() * 100))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "e3_per_run.csv", index=False)
    lines = ["E3 constant capital, no shock, no floor; Rs M", "", "mean profit per run by capital",
             d.pivot_table(index="method", columns="capital", values="profit").round(3).to_string(),
             "", "mean rate % and utilisation %", d.groupby("method")[["rate", "utilisation"]].mean().round(1).to_string(),
             "", "total over 25/50/100M per seed"]
    compare(d.pivot_table(index=["seed", "method"], columns="capital", values="profit").dropna().sum(axis=1).unstack("method").dropna(), lines)

    c.METHODS.clear()
    c.METHODS.update(labels)
    c.OUT = OUT                                   # keeps the stored figure of the other methods untouched
    c.report(E4_SEEDS)
    e4 = pd.read_csv(OUT / "per_seed_phase.csv")
    lines += ["", "E4 capital 25M -> 100M -> 25M, no floor; Rs M", "", "mean profit by phase",
              e4.pivot_table(index="method", columns="phase", values="profit").round(3).to_string(),
              "", "mean rate % by phase", e4.pivot_table(index="method", columns="phase", values="rate").round(1).to_string(),
              "", "mean utilisation % by phase", e4.pivot_table(index="method", columns="phase", values="utilisation").round(0).to_string(),
              "", "total per seed"]
    compare(e4.groupby(["seed", "method"]).profit.sum().unstack("method").dropna(), lines)
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return 0
    if a.smoke:
        jobs = [("E3", 65999, 50), ("E4", 65999, None)]
    else:
        jobs = [("E3", s, cap) for s in E3_SEEDS for cap in CAPS] + [("E4", s, None) for s in E4_SEEDS]
    with ThreadPoolExecutor(max_workers=min(30, max(1, a.workers))) as pool:
        bad = sum(not ok for ok in pool.map(run, jobs))
    print(f"finished; failed {bad} of {len(jobs)}", flush=True)
    if bad:
        return 1
    if a.smoke:
        for job in jobs:
            folder = c.RES / name(*job)
            d = pd.read_csv(folder / "daily.csv")
            print(name(*job), "days", len(d), "breakeven/floor columns:", [x for x in d.columns if "break" in x or "floor" in x],
                  "mean rate", round(d.rate.mean(), 2), "mean util", round(d.utilisation.mean(), 3))
            print(pd.read_csv(folder / "decisions.csv")[["decision_day", "chosen_by", "rate_before", "rate_after"]].head(10).to_string(index=False))
        _, market = c.read(ME, 65999)
        print("E4 capital added by day, IGB lender:", market[market.financier == "Fin_RLMove"].groupby("phase").contributed.last().tolist())
        return 0
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

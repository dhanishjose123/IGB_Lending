#!/usr/bin/env python
"""E11 extra market (user, 2026-12-20): M5 = nine IGB_v5 lenders, no screening.

Same cells, seeds, requests and outcomes as run_supply_chain.py, so M5 is paired with M1 (present market) and M3 (nine SRS
lenders, no screening).  IGB_v5 with the floor setting of its test (plain score, breakeven + 1), 2-day decisions.

    python -B run_supply_chain_igb.py --seeds 30 --workers 30     (360 runs; finished runs are skipped)
    python -B run_supply_chain_igb.py --smoke                     (one cell, 60 days, seed 57999)
    python -B run_supply_chain_igb.py --report --seeds 30
Output: rl_move/results/sc_M5_*; stage_results/supply_chain_igb/summary.txt and runs.csv
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_supply_chain as sc

OUT = sc.ROOT / "stage_results" / "supply_chain_igb"


def run(job) -> tuple:
    cap, sh, seed, days = job
    name = sc.name_of("M5", cap, sh, seed, days)
    folder = sc.RES / name
    if (folder / "lender_summary.csv").is_file():
        return True, name, ""
    if folder.exists():
        shutil.rmtree(folder)                       # a stopped run of this script
    env = sc.environment("M3", 0)                   # nine lenders, no screening
    env = {k: v for k, v in env.items() if not k.startswith(("CB14_", "IGB"))}
    env.update(S2U_BASE="igb", IGB2_BE="1", IGB2_SCORE="plain")
    cmd = [sys.executable, "-B", str(sc.ROOT / "run_stage2_u5o_igb5.py"), "--one", "--capital", str(cap), "--shock", sh,
           "--seed", str(seed), "--days", str(days), "--name", name]
    d = subprocess.run(cmd, cwd=sc.ROOT, env=env, capture_output=True, text=True)
    return (folder / "lender_summary.csv").is_file(), name, d.stderr[-800:]


def report(seeds) -> None:
    rows = []
    for m in ("M1", "M3", "M5"):
        for cap in sc.CAPS:
            for sh in sc.SHOCKS:
                for seed in seeds:
                    f = sc.RES / sc.name_of(m, cap, sh, seed)
                    if (f / "lender_summary.csv").is_file():
                        rows.append(dict(market=m, cap=cap, shock=float(sh), seed=seed, **sc.outcomes(f)))
    if not rows:
        print("no finished runs")
        return
    d = pd.DataFrame(rows).fillna(0)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "runs.csv", index=False)
    full = d.groupby(["seed", "market"]).size().unstack().reindex(columns=["M1", "M3", "M5"])
    good = full[(full == 12).all(axis=1)].index
    lines = [f"{len(d)} of {36 * len(seeds)} runs (M1, M3, M5); complete seeds {len(good)}"]
    if len(good):
        mean = d[d.seed.isin(good)].drop(columns=["cap", "shock"]).groupby(["seed", "market"]).mean()
        lines += ["", "mean per run over the 12 cells", mean.groupby("market").mean().T.round(3).to_string()]
        rng = np.random.default_rng(0)
        for a, b in (("M5", "M1"), ("M5", "M3")):
            diff = mean.xs(a, level="market") - mean.xs(b, level="market")
            lines += ["", f"{a} minus {b}, paired by seed: difference [95 % bootstrap interval], seeds higher"]
            for col in diff.columns:
                v = diff[col].to_numpy()
                bs = rng.choice(v, (10000, len(v))).mean(axis=1)
                lines.append(f"  {col:<36} {v.mean():+10.3f} [{np.percentile(bs, 2.5):+9.3f}, {np.percentile(bs, 97.5):+9.3f}]  {(v > 0).sum()}/{len(v)}")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=30, help="number of seeds, from 70001")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    seeds = list(range(70001, 70001 + a.seeds))
    if a.report:
        report(seeds)
        return 0
    jobs = [(25, "0.82", 57999, 60)] if a.smoke else [(c, s, seed, 365) for seed in seeds for c in sc.CAPS for s in sc.SHOCKS]
    todo = [j for j in jobs if not (sc.RES / sc.name_of("M5", *j) / "lender_summary.csv").is_file()]
    print(f"runs still to do: {len(todo)} of {len(jobs)}", flush=True)
    if a.dry_run:
        return 0
    bad = 0
    with ThreadPoolExecutor(max_workers=min(sc.MAX_WORKERS, max(1, a.workers))) as pool:
        for i, (ok, name, err) in enumerate(pool.map(run, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name}: {err}", flush=True)
            elif i % 20 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}" + ("; run the same command again to retry" if bad else ""), flush=True)
    if a.smoke and not bad:
        f = sc.RES / sc.name_of("M5", *jobs[0])
        first = sorted(p for p in f.iterdir() if p.is_dir() and p.name.startswith("Fin_U5_"))[0]
        print({k: round(float(v), 3) for k, v in sc.outcomes(f).items()})
        print(pd.read_csv(first / "decisions.csv").head(20).to_string())
    elif not bad:
        report(seeds)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

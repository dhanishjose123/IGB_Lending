#!/usr/bin/env python
"""E11 check (user, 2026-12-21): is the comparison with the present market fair?  The fixed lenders at 15-21 % hardly lend.

M6 = nine fixed lenders, ALL at the best rate of the cell (stage_results/best_fixed_30/test_cells.csv), every one screening with BE.
Compared with M4 (nine SRS lenders, every one screening with BE) of run_supply_chain.py, on the same seed and requests.
Default: 10 seeds from 70001, 12 cells = 120 runs (finished runs are skipped); M4 of those seeds is already in rl_move/results.

    python -B run_supply_chain_bestrate.py --workers 30        run, then report
    python -B run_supply_chain_bestrate.py --report
Output: rl_move/results/sc_M6_*; stage_results/supply_chain_bestrate/summary.txt
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_supply_chain as sc

OUT = sc.ROOT / "stage_results" / "supply_chain_bestrate"


def run(job) -> tuple:
    cap, sh, seed, rate = job
    name = sc.name_of("M6", cap, sh, seed)
    folder = sc.RES / name
    if (folder / "lender_summary.csv").is_file():
        return True, name, ""
    if folder.exists():
        shutil.rmtree(folder)
    env = sc.environment("M3", rate)
    env = {k: v for k, v in env.items() if not k.startswith("S2U_LINEUP")}
    env.update(S2U_LINEUP="-", S2U_ALL_POLICY=sc.BE, S2U_NINE_FIXED=f"{rate:g}")
    cmd = [sys.executable, "-B", str(sc.ROOT / "run_stage2_u5o_nine.py"), "--one", "--with-fixed", "--capital", str(cap), "--shock", sh,
           "--seed", str(seed), "--days", "365", "--name", name, "--env", "CB11_HELD_SMOOTH=10", "--env", "CB11_HELD_TOL=0.05"]
    d = subprocess.run(cmd, cwd=sc.ROOT, env=env, capture_output=True, text=True)
    return (folder / "lender_summary.csv").is_file(), name, d.stderr[-800:]


def report(seeds) -> None:
    rows = []
    for m in ("M1", "M2", "M4", "M6"):
        for cap in sc.CAPS:
            for sh in sc.SHOCKS:
                for seed in seeds:
                    f = sc.RES / sc.name_of(m, cap, sh, seed)
                    if (f / "lender_summary.csv").is_file():
                        rows.append(dict(market=m, cap=cap, shock=float(sh), seed=seed, **sc.outcomes(f)))
    d = pd.DataFrame(rows).fillna(0)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "runs.csv", index=False)
    cols = ["requests funded %", "APR % (by loans)", "lender profit, all Rs M", "lenders with a loss", "wholesalers keep Rs M",
            "chain total S Rs M", "loss-making lots %", "low-risk wholesalers: requests funded %", "high-risk wholesalers: requests funded %",
            "low-risk wholesalers: APR %", "high-risk wholesalers: APR %"]
    full = d.groupby(["seed", "market"]).size().unstack().reindex(columns=["M1", "M2", "M4", "M6"])
    d = d[d.seed.isin(full[(full == 12).all(axis=1)].index)]
    per = d.drop(columns=["cap", "shock"]).groupby(["seed", "market"]).mean()
    mean = per.groupby("market").mean()[cols].T
    cell = d.pivot_table(index=["cap", "shock"], columns="market", values="lender profit, all Rs M")
    n = d.groupby("market").size().to_dict()
    cell = d.pivot_table(index=["cap", "shock"], columns="market", values="lender profit, all Rs M")
    lines = [f"complete seeds {d.seed.nunique()}; runs per market {d.groupby(chr(109)+chr(97)+chr(114)+chr(107)+chr(101)+chr(116)).size().to_dict()}",
             "", "mean per run over the cells", mean.round(2).to_string()]
    rng = np.random.default_rng(0)
    for a, b in (("M6", "M4"), ("M6", "M1")):
        diff = per.xs(a, level="market") - per.xs(b, level="market")
        lines += ["", f"{a} minus {b}, paired by seed: difference [95 % bootstrap interval], seeds higher"]
        for c in cols:
            v = diff[c].to_numpy()
            bs = rng.choice(v, (10000, len(v))).mean(axis=1)
            lines.append(f"  {c:<42} {v.mean():+9.3f} [{np.percentile(bs, 2.5):+9.3f}, {np.percentile(bs, 97.5):+9.3f}]  {(v > 0).sum()}/{len(v)}")
    lines += ["", "lender profit, all lenders, by cell (Rs M, mean over seeds)", cell.round(2).to_string()]
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds, from 70001")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    seeds = list(range(70001, 70001 + a.seeds))
    if not a.report:
        rates = sc.best_rates()
        jobs = [(c, s, seed, rates[(c, s)]) for seed in seeds for c in sc.CAPS for s in sc.SHOCKS]
        bad = 0
        with ThreadPoolExecutor(max_workers=min(sc.MAX_WORKERS, max(1, a.workers))) as pool:
            for ok, name, err in pool.map(run, jobs):
                if not ok:
                    bad += 1
                    print(f"FAILED {name}: {err}", flush=True)
        print(f"finished; failed {bad}", flush=True)
        if bad:
            return 1
    report(seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())

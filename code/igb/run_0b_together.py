#!/usr/bin/env python
"""Stage 0b sub-part: SRS, FH-UCB and GP-UCB competing in one market while capital changes (user 2026-12-20).

No fixed-rate lenders and no LUR.  Each of the three lenders has 25M (days 0-179), 100M (180-359), 25M (360-539).  No shock.
    python -B run_0b_together.py --seeds 65999          (check seed)
    python -B run_0b_together.py --workers 10           (seeds 65001-65010)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import run_0b_capital_change as c
import run_bandit_benchmark as b

LENDERS = {"Fin_RLMove": "SRS", "Fin_FHUCB": "FH-UCB", "Fin_GPUCB": "GP-UCB"}
OUT = b.ROOT / "stage_results" / "stage0b_together"
PREFIX, TOGETHER = "togn", "fhs,gps"                  # run_0bC step 3 replaces these (all seven lenders)


def done(seed):
    return all((c.RES / f"{PREFIX}_s{seed}" / f"{n}_daily.csv").is_file() for n in LENDERS)


def run(seed):
    name = f"{PREFIX}_s{seed}"
    if (c.RES / name).exists():
        shutil.rmtree(c.RES / name)
    cmd, env = c.command("srs", seed)
    cmd[2] = str(b.WORK / "rl_move" / "bench_together.py")
    cmd[cmd.index("--name") + 1] = name
    env["BENCH_SETTINGS_DIR"] = str(b.SETTINGS)
    env["TOGETHER"] = TOGETHER
    if "cb4s" in TOGETHER:
        env["BENCH_CB4_TABLE"] = str(b.table())
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=b.WORK, env=env)
    (b.WORK / "stage_results" / f"{name}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    if not done(seed):
        print(f"FAILED {name}: {d.stderr[-1500:]}", flush=True)


def report(seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, paths = [], []
    for seed in [s for s in seeds if done(s)]:
        folder = c.RES / f"{PREFIX}_s{seed}"
        market = pd.read_csv(next((folder / "regime").glob("*_daily.csv")))
        print(f"seed {seed} lenders in the market: {sorted(market.financier.unique())}")
        market["earned"] = market.equity - market.prev_equity - market.flow
        for i, (start, end, cap) in enumerate(c.PHASES):
            m = market[(market.day >= start) & (market.day < end)]
            for lender, label in LENDERS.items():
                d = pd.read_csv(folder / f"{lender}_daily.csv")
                x = d[(d.day >= start) & (d.day < end)]
                rows.append(dict(seed=seed, phase=i + 1, capital=cap, method=label, rate=x.rate.mean(),
                                 utilisation=x.utilisation.mean() * 100, profit=m[m.financier == lender].earned.sum() / 1e6))
                if i == 0:
                    paths.append(d.assign(method=label))
    if not rows:
        print("no finished runs")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_seed_phase.csv", index=False)
    print(d.groupby(["phase", "capital", "method"])[["rate", "utilisation", "profit"]].mean().round(2).to_string())
    print("\nTotal profit per seed, Rs M:")
    print(d.groupby(["method", "seed"]).profit.sum().groupby("method").mean().round(3).sort_values(ascending=False).to_string())
    mean = pd.concat(paths).groupby(["method", "day"])[["rate", "utilisation"]].mean()
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for label in LENDERS.values():
        ax[0].plot(mean.loc[label].rate, label=label, lw=1.3)
        ax[1].plot(mean.loc[label].utilisation * 100, label=label, lw=1.0)
    for a in ax:
        for start, _, _ in c.PHASES[1:]:
            a.axvline(start, color="grey", ls="--", lw=0.8)
    for start, end, cap in c.PHASES:
        ax[0].text((start + end) / 2, 1.02, f"each lender Rs {cap}M", ha="center", transform=ax[0].get_xaxis_transform())
    ax[0].set_ylabel("base rate (% APR)")
    ax[1].set_ylabel("utilisation (%)")
    ax[1].set_xlabel("day")
    ax[0].legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "together.png", dpi=200)
    fig.savefig(OUT / "together.pdf")
    print(f"\nfigure and table in {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(c.SEEDS))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(run, [s for s in a.seeds if not done(s)]))
    report(a.seeds)


if __name__ == "__main__":
    main()

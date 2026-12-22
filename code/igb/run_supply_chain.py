#!/usr/bin/env python
"""E11, supply-chain outcomes (user, 2026-12-20; manuscript Section 4.10).

Four markets of nine lenders with equal capital, 12 cells, seeds 70001 onwards, same requests in all four:
    M1  seven fixed rates 3-21 %, LUR and one lender at the cell's best fixed rate; no screening   (present market)
    M2  the same lenders, every one screening with BE
    M3  nine SRS lenders, no screening
    M4  nine SRS lenders, every one screening with BE                                              (proposed market)
BE: record of all lenders, half-life 3 x average tenor, 5 points with no history, 10 without consent (all consent here).
Best rate of each cell: stage_results/best_fixed_30/test_cells.csv (found in E2, without screening).

    python -B run_supply_chain.py --workers 30                (480 runs)
    python -B run_supply_chain.py --report                    (summary of finished runs)
    python -B run_supply_chain.py --smoke                     (M1-M4, one cell, 60 days, seed 57999)
Output: rl_move/results/sc_*; stage_results/supply_chain/summary.txt and runs.csv
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "rl_move" / "results"
OUT = ROOT / "stage_results" / "supply_chain"
CAPS = (25, 50, 100)
SHOCKS = ("0", "0.71", "0.82", "1.37")
BE = "wholesaler_breakeven_cb"
MARKETS = ("M1", "M2", "M3", "M4")
MAX_WORKERS = 30


def best_rates() -> dict:
    t = pd.read_csv(ROOT / "stage_results" / "best_fixed_30" / "test_cells.csv", dtype={"shock": str})
    return {(int(r.cap), f"{float(r.shock):g}"): float(r.rate) for r in t.itertuples()}


def name_of(m, cap, sh, seed, days=365) -> str:
    return f"sc_{m}_c{cap}_sh{sh.replace('.', 'p')}_s{seed}" + ("" if days == 365 else f"_d{days}")


def environment(m, rate) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("S2U_", "RL_", "CB_", "CB10_", "CB11_", "CB14_", "PREM_",
                                                                     "SCR_", "SCREEN", "WBCB_", "GJC_", "SCORING_"))}
    env.update(S2U_CHAIN="1", SCREEN_HALFLIFE_TENORS="3", WBCB_START="5", WBCB_WINDOW="decay", WBCB_POOL="all", SCR_BE_MIN="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if m in ("M1", "M2"):
        env.update(S2U_LINEUP="-", S2U_WITH_LUR="1", S2U_BEST_RATE=f"{rate:g}")
        if m == "M2":
            env["S2U_ALL_POLICY"] = BE
    else:
        env["S2U_LINEUP"] = ",".join([BE if m == "M4" else "none"] * 9)
    return env


def run(job) -> tuple:
    m, cap, sh, seed, days, rate = job
    name = name_of(m, cap, sh, seed, days)
    folder = RES / name
    if (folder / "lender_summary.csv").is_file():
        return True, name, ""
    if folder.exists():
        shutil.rmtree(folder)                       # a stopped run of this script
    cmd = [sys.executable, "-B", str(ROOT / "run_stage2_u5o.py"), "--one", "--capital", str(cap), "--shock", sh,
           "--seed", str(seed), "--days", str(days), "--name", name,
           "--env", "CB11_HELD_SMOOTH=10", "--env", "CB11_HELD_TOL=0.05"] + (["--with-fixed"] if m in ("M1", "M2") else [])
    d = subprocess.run(cmd, cwd=ROOT, env=environment(m, rate), capture_output=True, text=True)
    return (folder / "lender_summary.csv").is_file(), name, d.stderr[-800:]


def outcomes(folder) -> dict:
    c = pd.read_csv(folder / "chain_loans.csv")
    ls = pd.read_csv(folder / "lender_summary.csv")
    t = c[["loans", "principal", "apr_x_principal", "apr_sum", "interest", "penalty", "unpaid", "margin", "loss_loans", "open_loans"]].sum()
    q = pd.read_csv(folder / "chain_requests.csv")
    requests = q.requests.sum()
    lender = (ls.final_capital - ls.initial_capital)
    cost = t.interest + t.penalty - t.unpaid
    out = {
        "requests": requests, "lots funded": t.loans, "lots unfunded": requests - t.loans, "requests funded %": 100 * t.loans / requests, "principal financed Rs M": t.principal / 1e6,
        "APR % (by loans)": t.apr_sum / t.loans, "APR % (by principal)": t.apr_x_principal / t.principal,
        "lender profit, all Rs M": lender.sum() / 1e6, "lenders with a loss": int((lender < 0).sum()), "unpaid principal Rs M": t.unpaid / 1e6,
        "interest and penalty paid Rs M": (t.interest + t.penalty) / 1e6, "wholesalers keep Rs M": (t.margin - cost) / 1e6,
        "wholesaler margin after finance %": 100 * (t.margin - cost) / t.principal, "loss-making lots %": 100 * t.loss_loans / t.loans,
        "chain total S Rs M": t.margin / 1e6, "open loans at end": t.open_loans,
    }
    group = lambda p: "low" if p < 0.0002 else ("medium" if p < 0.01 else "high")   # shock probability of the wholesaler
    for g_name in ("low", "medium", "high"):
        s = c[c.risk.map(group) == g_name][["loans", "principal", "apr_sum", "interest", "penalty", "unpaid", "margin"]].sum()
        tag = f"{g_name}-risk wholesalers: "
        out[tag + "requests funded %"] = 100 * s.loans / q[q.risk.map(group) == g_name].requests.sum()
        out[tag + "APR %"] = s.apr_sum / s.loans
        out[tag + "margin after finance %"] = 100 * (s.margin - s.interest - s.penalty + s.unpaid) / s.principal
    return out


def report(seeds) -> None:
    rows = []
    for m in MARKETS:
        for cap in CAPS:
            for sh in SHOCKS:
                for seed in seeds:
                    f = RES / name_of(m, cap, sh, seed)
                    if (f / "lender_summary.csv").is_file():
                        rows.append(dict(market=m, cap=cap, shock=float(sh), seed=seed, **outcomes(f)))
    if not rows:
        print("no finished runs")
        return
    d = pd.DataFrame(rows).fillna(0)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "runs.csv", index=False)
    full = d.groupby(["seed", "market"]).size().unstack().reindex(columns=MARKETS)
    good = full[(full == 12).all(axis=1)].index
    lines = [f"{len(d)} of {48 * len(seeds)} runs; complete seeds {len(good)}"]
    if len(good):
        mean = d[d.seed.isin(good)].drop(columns=["cap", "shock"]).groupby(["seed", "market"]).mean()   # mean over the 12 cells
        lines += ["", "mean per run over the 12 cells", mean.groupby("market").mean().T.round(3).to_string()]
        rng = np.random.default_rng(0)
        for a, b in (("M4", "M1"), ("M3", "M1"), ("M2", "M1"), ("M4", "M3")):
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
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds, from 70001")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    seeds = list(range(70001, 70001 + a.seeds))
    rates = best_rates()
    if a.report:
        report(seeds)
        return 0
    if a.smoke:
        jobs = [(m, 25, "0.82", 57999, 60, rates[(25, "0.82")]) for m in MARKETS]
    else:
        jobs = [(m, c, s, seed, 365, rates[(c, s)]) for seed in seeds for c in CAPS for s in SHOCKS for m in MARKETS]
    todo = [j for j in jobs if not (RES / name_of(*j[:5]) / "lender_summary.csv").is_file()]
    print(f"runs still to do: {len(todo)} of {len(jobs)}", flush=True)
    if a.dry_run:
        for j in todo[:4]:
            print(" ", name_of(*j[:5]), "best rate", j[5])
        return 0
    bad = 0
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, max(1, a.workers))) as pool:
        for i, (ok, name, err) in enumerate(pool.map(run, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name}: {err}", flush=True)
            elif a.smoke or i % 20 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}" + ("; run the same command again to retry" if bad else ""), flush=True)
    if a.smoke:
        for j in jobs:
            f = RES / name_of(*j[:5])
            if (f / "lender_summary.csv").is_file():
                print(j[0], {k: round(float(v), 3) for k, v in outcomes(f).items()})
                print("   lenders:", list(pd.read_csv(f / "lender_summary.csv")[["financier", "wholesaler_policy", "loans_issued"]].itertuples(index=False, name=None)))
    elif not bad:
        report(seeds)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

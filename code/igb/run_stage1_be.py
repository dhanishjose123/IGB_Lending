#!/usr/bin/env python
"""Adoption stage (S3 of the screener paper) with BE (breakeven) screening on every lender, in the paper's own S3 design.

Same market, lenders (SRS + LUR + fixed 3-21 %), 12 cells and seeds 59101-59130 as Stage 1a (u5m1a_*, the no-screening
baseline) and as the GBM version run_stage1_gbm.py (s1gbm_*).  Screening rule as in the paper: premium 0..10, quoted APR 3..30 %,
every lender runs BE on the record of all lenders (WBCB_POOL=all), no pre-training.  Runs s1be_*.

    python -B run_stage1_be.py --workers 30        360 runs (finished runs are skipped), then the report
    python -B run_stage1_be.py --report            report only
    python -B run_stage1_be.py --report --arm s1gbm   the same report for the stored GBM runs (reproduces Table 14 of the paper)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from run_sequential_screener_u5m import RES, ROOT, VERSION

PREFIX = "s1be"
POLICY = "wholesaler_breakeven_cb"
OUT = ROOT / "stage_results" / "s3_s4_be"
RNG = np.random.default_rng(20261219)


def environment() -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("WBCB_", "S2U_", "SCORING_", "SCREENING_", "LIVE_", "SCR_", "MAX_QUOTE"))}
    env.update(S2U_ONLY=POLICY, S2U_ALL_POLICY=POLICY, S2U_WITH_LUR="1", S2U_PREFIX=PREFIX, WBCB_POOL="all",
               SCORING_PRETRAINED_SAVE_JSON="", SCORING_PRETRAINED_LOAD_JSON="")
    return env


def lender(name: str) -> str:
    return "SRS" if name in ("Fin_RLMove",) or name.startswith("Fin_U5_") else name.replace("Fin_", "")


def read(prefix: str) -> pd.DataFrame:
    rows = []
    for d in RES.glob(prefix + "_c*_s*"):
        f = d / "lender_summary.csv"
        if not f.is_file():
            continue
        suffix = d.name[len(prefix):]
        import re
        m = re.match(r"_c(\d+)_sh([\dp]+)_s(\d+)$", suffix)
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(run=suffix, seed=int(m[3]), cap=int(m[1]), shock=m[2].replace("p", "."), lender=lender(str(r["financier"])),
                             profit=(r["final_capital"] - r["initial_capital"]) / 1e6 if "final_capital" in r else r["capital_change"] / 1e6,
                             loans=r["loans_issued"], closed=r["closed_loans"], defaults=r["defaults"]))
    return pd.DataFrame(rows)


def paired(a: pd.DataFrame, b: pd.DataFrame, col: str):
    m = a.set_index("run")[[col, "seed"]].join(b.set_index("run")[[col]], rsuffix="_b", how="inner")
    d = (m[col] - m[col + "_b"]).groupby(m["seed"]).mean().to_numpy()
    boot = RNG.choice(d, (10000, len(d))).mean(axis=1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), int((d > 0).sum()), len(d)


def report(arm: str = PREFIX) -> str:
    s, n = read(arm), read("u5m1a")
    runs = sorted(set(s["run"]) & set(n["run"]))
    if not runs:
        return "no finished runs"
    s, n = s[s["run"].isin(runs)], n[n["run"].isin(runs)]
    L = [f"S3 ({arm}) against u5m1a, {len(runs)} paired runs, seeds 59101-59130 (95 % bootstrap interval over seeds, cells averaged within a seed)"]
    a, b = s[s.lender == "SRS"], n[n.lender == "SRS"]
    for col, lab in (("profit", "SRS profit (Rs M per run)"), ("loans", "SRS lots funded")):
        d, lo, hi, w, k = paired(a, b, col)
        L.append(f"  {lab:<28} none {b[col].mean():9.3f}  {arm} {a[col].mean():9.3f}  difference {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  higher in {w}/{k} seeds")
    L.append(f"  SRS default rate (%): none {100 * b.defaults.sum() / b.closed.sum():.2f}, {arm} {100 * a.defaults.sum() / a.closed.sum():.2f}; "
             f"runs losing money (%): none {100 * (b.profit < 0).mean():.1f}, {arm} {100 * (a.profit < 0).mean():.1f}")
    ma = s.groupby(["run", "seed"], as_index=False).agg(profit=("profit", "sum"), loans=("loans", "sum"))
    mb = n.groupby(["run", "seed"], as_index=False).agg(profit=("profit", "sum"), loans=("loans", "sum"))
    for col, lab in (("profit", "All lenders profit (Rs M)"), ("loans", "All lenders lots funded")):
        d, lo, hi, w, k = paired(ma, mb, col)
        L.append(f"  {lab:<28} none {mb[col].mean():9.3f}  {arm} {ma[col].mean():9.3f}  difference {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  higher in {w}/{k} seeds")
    L.append("\n  Table 14 layout: lender | profit none | profit screened | gain | loans screened | default % none | default % screened")
    order = ["SRS", "3pct", "6pct", "9pct", "12pct", "15pct", "18pct", "21pct", "SimpleUtil"]
    for ln in order:
        p, q = s[s.lender == ln], n[n.lender == ln]
        dn = f"{100 * q.defaults.sum() / q.closed.sum():.2f}" if q.closed.sum() else "--"
        ds = f"{100 * p.defaults.sum() / p.closed.sum():.2f}" if p.closed.sum() else "--"
        L.append(f"    {('LUR' if ln == 'SimpleUtil' else ln):<12}{q.profit.mean():8.2f}{p.profit.mean():8.2f}{p.profit.mean() - q.profit.mean():8.2f}{p.loans.mean():9.0f}{dn:>8}{ds:>8}")
    L.append(f"    {'All lenders':<12}{mb.profit.mean():8.2f}{ma.profit.mean():8.2f}{ma.profit.mean() - mb.profit.mean():8.2f}{ma.loans.mean():9.0f}")
    L.append("\n  Profit of each lender in each cell, screened (Rs M per run): cell | " + " | ".join(order))
    for (cap, sh), g in s.groupby(["cap", "shock"]):
        L.append(f"    Rs {cap}M shock {sh}: " + "  ".join(f"{g[g.lender == ln].profit.mean():6.2f}" for ln in order))
    L.append("\n  SRS by cell (profit none -> screened)")
    for (cap, sh), g in a.groupby(["cap", "shock"]):
        h = b[(b.cap == cap) & (b["shock"] == sh)]
        L.append(f"    Rs {cap}M shock {sh}: {h.profit.mean():6.2f} -> {g.profit.mean():6.2f}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arm", default=PREFIX)
    a = ap.parse_args()
    if not a.report:
        cmd = [sys.executable, "-B", "run_stage2_u5o.py", "--with-fixed", "--workers", str(a.workers),
               "--seeds", *map(str, range(59101, 59131))] + VERSION
        if subprocess.run(cmd, cwd=ROOT, env=environment()).returncode:
            print("a batch had failures; run the same command again to retry")
            return 1
    txt = report(a.arm)
    print(txt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"report_s3_{a.arm}.txt").write_text(txt, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

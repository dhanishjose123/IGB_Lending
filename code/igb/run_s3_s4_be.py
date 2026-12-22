#!/usr/bin/env python
"""S3 and S4 with the breakeven (BE) screener on every lender (user, 2026-12-18: BE is the paper's only screener).

Prepared, NOT started.  The reference arms without screening already exist (m3_none 360 runs, m4_none 1,800 runs, the same u5m SRS rule,
same seeds), so only the BE arms are run:

  S3  every lender screens with BE, 12 cells (capital 25/50/100M x shock 0/0.71/0.82/1.37), seeds 57201-57230   360 runs   m3_ours_all_*
  S4  every lender screens with BE, the 60-setting robustness grid, seeds 57301-57330                         1,800 runs   m4_ours_all_*

Screener setting as in the paper's S1 to S4: premium 0-10 points, quoted APR 3-30 %, breakeven from all of the wholesaler's closed loans at
all lenders (WBCB_POOL=all, the wholesaler's own record), no pre-training.  The decisions file of run_sequential_screener_u5m.py is not touched.
Expected time: about 1.5 h (S3) and 7 h (S4) at 30 workers, 5 to 8 minutes per run (an estimate from earlier runs).

    python -B run_s3_s4_be.py --check            one cell, 2 runs, about 8 minutes: reproduce the stored reference and smoke-test BE (do this first)
    python -B run_s3_s4_be.py --dry-run          counts only, nothing is started
    python -B run_s3_s4_be.py --workers 30       preflight, S3, report, S4, report (finished runs are skipped, so it resumes)
    python -B run_s3_s4_be.py --only 3           S3 only (or --only 4)
    python -B run_s3_s4_be.py --report           the reports from the finished runs
Reports: stage_results\\s3_s4_be\\report_s3.txt, report_s4.txt and runs_s3_s4_be.csv.
"""
from __future__ import annotations

import argparse
import re
import sys

import numpy as np
import pandas as pd

import run_sequential_screener_u5m as seq

POLICY = "wholesaler_breakeven_cb"
RES, ROOT = seq.RES, seq.ROOT
OUT = ROOT / "stage_results" / "s3_s4_be"
STEP = {"3": dict(be="m3_ours_all", none="m3_none", n=360, grid=False), "4": dict(be="m4_ours_all", none="m4_none", n=1800, grid=True)}
RNG = np.random.default_rng(0)


def finished(prefix: str) -> int:
    return sum(1 for d in RES.glob(prefix + "_*") if (d / "lender_summary.csv").is_file())


def preflight() -> bool:
    ok = True
    for st, c in STEP.items():
        have = finished(c["none"])
        print(f"S{st}: reference arm {c['none']}: {have} of {c['n']} finished; BE arm {c['be']}: {finished(c['be'])} of {c['n']} finished")
        if have < c["n"]:
            print(f"  the reference arm of S{st} is incomplete: the paired comparison needs it")
            ok = False
    return ok


def read(prefix: str, arm: str, st: str) -> pd.DataFrame:
    rows = []
    for d in RES.glob(prefix + "_*"):
        f = d / "lender_summary.csv"
        if not f.is_file():
            continue
        suffix = d.name[len(prefix):]
        s = pd.read_csv(f)
        seed = int(re.search(r"_s(\d+)$", d.name).group(1))
        m = re.match(r"_c(\d+)_sh([\dp]+)_", suffix)
        g = re.match(r"_(n\d+t\d+)(low|med|high)L(\d)_", suffix)
        for _, r in s.iterrows():
            rows.append(dict(stage=st, arm=arm, run=suffix, seed=seed, lender=str(r["financier"]), profit=r["capital_change"] / 1e6,
                             loans=r["loans_issued"], closed=r["closed_loans"], defaults=r["defaults"],
                             cap=int(m[1]) if m else None, shock=m[2].replace("p", ".") if m else None,
                             level=g[2] if g else None, loss=int(g[3]) if g else None))
    return pd.DataFrame(rows)


def srs_rows(x: pd.DataFrame) -> pd.DataFrame:
    return x[x["lender"].str.startswith("Fin_U5_")]


def paired(a: pd.DataFrame, b: pd.DataFrame, col: str):
    m = a.set_index("run")[[col, "seed"]].join(b.set_index("run")[col], rsuffix="_b", how="inner")
    d = (m[col] - m[col + "_b"]).groupby(m["seed"]).mean().to_numpy()      # cells averaged within a seed
    boot = RNG.choice(d, (10000, len(d))).mean(axis=1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), int((d > 0).sum()), len(d), len(m)


def market(x: pd.DataFrame) -> pd.DataFrame:
    return x.groupby(["run", "seed"], as_index=False).agg(profit=("profit", "sum"), loans=("loans", "sum"))


def report(st: str) -> str:
    c = STEP[st]
    be, no = read(c["be"], "be", st), read(c["none"], "none", st)
    if be.empty or no.empty:
        return f"S{st}: no finished BE runs yet"
    runs = sorted(set(be["run"]) & set(no["run"]))
    be, no = be[be["run"].isin(runs)], no[no["run"].isin(runs)]
    lines = [f"S{st}: BE on every lender against no screening, {len(runs)} paired runs (95 % bootstrap interval over seeds, cells averaged within a seed)"]
    a, b = srs_rows(be), srs_rows(no)
    for col, lab in (("profit", "SRS lender profit (Rs M per run)"), ("loans", "SRS lender lots funded")):
        d, lo, hi, w, n, r = paired(a, b, col)
        lines.append(f"  {lab:<36} none {b[col].mean():8.3f}  BE {a[col].mean():8.3f}  difference {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  higher in {w}/{n} seeds")
    lines.append(f"  SRS default rate (%): none {100 * b.defaults.sum() / b.closed.sum():.2f}, BE {100 * a.defaults.sum() / a.closed.sum():.2f}; "
                 f"runs losing money (%): none {100 * (b.profit < 0).mean():.1f}, BE {100 * (a.profit < 0).mean():.1f}")
    ma, mb = market(be), market(no)
    for col, lab in (("profit", "All lenders profit (Rs M per run)"), ("loans", "All lenders lots funded")):
        d, lo, hi, w, n, r = paired(ma.assign(run=ma["run"]), mb, col)
        lines.append(f"  {lab:<36} none {mb[col].mean():8.3f}  BE {ma[col].mean():8.3f}  difference {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  higher in {w}/{n} seeds")
    if st == "3":
        lines.append("\n  Table of the paper (tab:screen-adopt), means per run: lender | profit none | profit BE | gain | loans BE | default % none | default % BE")
        for lender in sorted(set(be["lender"]), key=lambda s: (not s.startswith("Fin_U5_"), s)):
            p, q = be[be["lender"] == lender], no[no["lender"] == lender]
            dn = f"{100 * q.defaults.sum() / q.closed.sum():.2f}" if q.closed.sum() else "--"
            db = f"{100 * p.defaults.sum() / p.closed.sum():.2f}" if p.closed.sum() else "--"
            lines.append(f"    {lender:<22}{q.profit.mean():8.2f}{p.profit.mean():8.2f}{p.profit.mean() - q.profit.mean():8.2f}{p.loans.mean():9.0f}{dn:>8}{db:>8}")
        lines.append(f"    {'All lenders':<22}{mb.profit.mean():8.2f}{ma.profit.mean():8.2f}{ma.profit.mean() - mb.profit.mean():8.2f}{ma.loans.mean():9.0f}")
        lines.append("\n  SRS lender by cell (profit none -> BE)")
        for (cap, shock), g in a.groupby(["cap", "shock"]):
            h = b[(b.cap == cap) & (b["shock"] == shock)]
            lines.append(f"    Rs {cap}M, shock {shock}: {h.profit.mean():6.2f} -> {g.profit.mean():6.2f}")
    else:
        for key in ("loss", "level"):
            lines.append(f"\n  SRS lender by {key} (profit none -> BE, lots funded none -> BE)")
            for k, g in a.groupby(key):
                h = b[b[key] == k]
                lines.append(f"    {key} {k}: {h.profit.mean():6.3f} -> {g.profit.mean():6.3f}   {h.loans.mean():7.0f} -> {g.loans.mean():7.0f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([be, no]).to_csv(OUT / f"runs_s{st}.csv", index=False)
    txt = "\n".join(lines)
    (OUT / f"report_s{st}.txt").write_text(txt + "\n", encoding="utf-8")
    return txt


def run_step(st: str, workers: int, dry: bool) -> int:
    c = STEP[st]
    return seq.batch(c["be"], POLICY, st, workers, dry, seq.ledger_env(POLICY, True), all_policy=POLICY, grid=c["grid"])


def check() -> int:
    """One S3 cell (Rs 100M, shock 0.71, seed 57201), two runs in parallel: the no-screening arm again (must equal the stored m3_none run,
    so that the BE arm is paired with a reference made by the same code) and the BE arm (a smoke test of BE on every lender)."""
    import os
    import subprocess
    procs = []
    for name, policy, extra in (("s3chk_none", "none", {}), ("s3chk_be", POLICY, {**seq.ledger_env(POLICY, True), "S2U_ALL_POLICY": POLICY})):
        env = dict(os.environ)
        env.update(S2U_ONLY=policy, S2U_PREFIX="s3chk", SCORING_PRETRAINED_SAVE_JSON="", SCORING_PRETRAINED_LOAD_JSON="")
        env.update(extra)
        cmd = [sys.executable, "-B", "run_stage2_u5o.py", "--with-fixed", "--one", "--seed", "57201", "--capital", "100", "--shock", "0.71",
               "--name", name] + seq.VERSION
        procs.append((name, subprocess.Popen(cmd, cwd=ROOT, env=env)))
    if [n for n, p in procs if p.wait()]:
        print("a check run FAILED")
        return 1
    mine = seq.profits("s3chk_none")
    old = seq.profits("m3_none")
    key = "_c100_sh0p71_s57201"
    new = seq.profits("s3chk_be")
    a, b = float(mine[key]), float(old[key])
    ok = abs(a - b) <= 1e-4 * abs(b)
    print(f"no-screening rerun {a / 1e6:.4f}M, stored m3_none {b / 1e6:.4f}M -> {'reproduced' if ok else 'NOT reproduced: the stored reference arms were made by different code; rerun them too'}")
    print(f"BE on every lender, same cell: SRS lender profit {float(new[key]) / 1e6:.4f}M")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="one cell: reproduce the stored no-screening run and smoke-test BE (about 8 minutes)")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["3", "4"])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    steps = [a.only] if a.only else ["3", "4"]
    if a.check:
        return check()
    if a.report:
        for st in steps:
            print(report(st), "\n")
        return 0
    if not preflight():
        return 1
    for st in steps:
        if run_step(st, a.workers, a.dry_run):
            print(f"S{st} had failures; run the same command again to retry")
            return 1
        if not a.dry_run:
            print(report(st), "\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

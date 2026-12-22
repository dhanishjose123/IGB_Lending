#!/usr/bin/env python
"""IGB through the screener stages with the breakeven (BE) screener (user, 2026-12-18).

Every lender in these markets runs the saved IGB_v1 base rate (rl_move/igb_v1.py: 5-day decisions, BE+1 floor with SRS's floor fall, frozen trained
table) in place of SRS: run_stage2_u5o.py with S2U_BASE=igb (one IGB search per lender).  The screener is fixed to the BE screener
(`wholesaler_breakeven_cb`, tag "ours", shared ledger as in the SRS stages: WBCB_POOL=all); there is no Gate 2 choice and no stage 2b.
Stage 1a is `run_igb_1a.py` (no screening, 30 seeds).

  2   IGB lender with the BE screener alone (+ fixed lenders), 12 cells x seeds 57001-57030 (30)        runs g2_be_*   vs   g2_none_* (IGB, no screening)
  3   BE screener on ALL lenders (IGB lender + fixed lenders) vs no screening on all lenders, 12 cells x 57201-57230 (30)   runs g3_be_all_*, g3_none_*
  4   robustness grid (60 settings, LUR + fixed lenders), BE on all lenders vs none, seeds 57301-57330 (30) = 1,800 runs per arm   runs g4_be_all_*, g4_none_*
Seeds are the SRS screener stage seeds (a declared paired reuse), so every IGB run pairs with the SRS u5m run
of the same cell and seed (m2sep_ours_*, m3_ours_all_*, m4_ours_all_*).  The summary prints IGB BE - IGB none and IGB BE - SRS BE, paired by run.
Finished runs are skipped, so the same command resumes after a stop.  Decisions go to sequential_igb_decisions.json.
  python -B run_sequential_igb.py --dry-run
  python -B run_sequential_igb.py --workers 30 [--from-step 3]
  python -B run_sequential_igb.py --summary
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "rl_move" / "results"
DEC = ROOT / "sequential_igb_decisions.json"
POLICY = "wholesaler_breakeven_cb"
SEEDS = {"2": (57001, 57030), "3": (57201, 57230), "4": (57301, 57330)}      # 30 seeds in every stage (user 2026-12-18)
EXPECT = {"2": 360, "3": 360, "4": 1800}
RNG = np.random.default_rng(0)


def batch(prefix, policy, step, workers, dry, all_policy=None, grid=False) -> int:
    lo, hi = SEEDS[step]
    env = dict(os.environ)
    env.update(S2U_BASE="igb", S2U_ONLY=policy, S2U_PREFIX=prefix, SCORING_PRETRAINED_SAVE_JSON="", SCORING_PRETRAINED_LOAD_JSON="")
    if policy == POLICY:
        env["WBCB_POOL"] = "all"                                   # shared ledger, as the SRS stages
    if all_policy:
        env["S2U_ALL_POLICY"] = all_policy
    cmd = [sys.executable, "-B", "run_stage2_u5o.py", "--with-fixed", "--workers", str(workers), "--seeds", *map(str, range(lo, hi + 1))] + \
          (["--grid"] if grid else []) + (["--dry-run"] if dry else [])
    print(f"=== {prefix} ({policy}, IGB base)", flush=True)
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


def profits(prefix, lender_prefix="Fin_U5_") -> pd.Series:
    out = {}
    for d in RES.glob(prefix + "_*"):
        f = d / "result.csv"
        if not f.is_file():
            continue
        r = pd.read_csv(f)
        r = r[r["lender"].astype(str).str.startswith(lender_prefix)]
        if len(r):
            out[d.name[len(prefix):]] = float(r["profit"].iloc[0])
    return pd.Series(out, dtype=float)


def paired(a: pd.Series, b: pd.Series):
    idx = a.index.intersection(b.index)
    d = (a[idx] - b[idx]).to_numpy()
    if len(d) < 2:
        return len(d), float("nan"), float("nan"), float("nan"), 0
    boot = RNG.choice(d, (4000, len(d))).mean(axis=1)
    return len(d), d.mean(), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), int((d > 0).sum())


def line(label, a, b):
    n, d, lo, hi, up = paired(a, b)
    return f"{label}: {d / 1e6:+.3f}M [{lo / 1e6:+.3f}, {hi / 1e6:+.3f}] over {n} runs, first higher in {up}"


def save(key, val):
    cur = json.loads(DEC.read_text()) if DEC.exists() else {}
    cur[key] = val
    DEC.write_text(json.dumps(cur, indent=1), encoding="utf-8")


def summary():
    rows = [("2", "g2_be", "g2_none", "m2sep_ours", "m2sep_none"), ("3", "g3_be_all", "g3_none", "m3_ours_all", "m3_none"),
            ("4", "g4_be_all", "g4_none", "m4_ours_all", "m4_none")]
    out = []
    for step, be, none, sbe, snone in rows:
        A, B = profits(be), profits(none)
        out.append(f"Stage {step}: IGB+BE {len(A)} runs, IGB none {len(B)} runs (expected {EXPECT[step]} each); mean per run IGB+BE {A.mean() / 1e6:.3f}M, none {B.mean() / 1e6:.3f}M"
                   if len(A) and len(B) else f"Stage {step}: not finished (IGB+BE {len(A)}, none {len(B)})")
        if len(A) and len(B):
            out.append("  " + line("IGB BE - IGB none", A, B))
            out.append(f"  runs losing money: IGB+BE {int((A < 0).sum())} of {len(A)}, none {int((B < 0).sum())} of {len(B)}")
            S = profits(sbe)
            if len(S):
                out.append("  " + line("IGB BE - SRS BE (same cell and seed)", A, S))
    print("\n".join(out))
    save("summary", "\n".join(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-step", default="2", choices=["2", "3", "4"])
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    go = ["2", "3", "4"].index(a.from_step)
    if go <= 0 and (batch("g2_be", POLICY, "2", a.workers, a.dry_run) or batch("g2_none", "none", "2", a.workers, a.dry_run)):
        return 1
    if go <= 1 and (batch("g3_be_all", POLICY, "3", a.workers, a.dry_run, all_policy=POLICY) or batch("g3_none", "none", "3", a.workers, a.dry_run)):
        return 1
    if go <= 2 and (batch("g4_be_all", POLICY, "4", a.workers, a.dry_run, all_policy=POLICY, grid=True)
                    or batch("g4_none", "none", "4", a.workers, a.dry_run, grid=True)):
        return 1
    if not a.dry_run:
        summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())

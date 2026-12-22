#!/usr/bin/env python
"""Run the three pending experiments of the paper one after another, 10 seeds each (user 2026-12-20).

  E3  method selection, constant capital   run_0bC.py --step 1     7 methods x 3 capitals x 10 seeds = 210 runs, seeds 65101-65110
  E4  method selection, changing capital   run_0bC.py --step 2     7 methods x 10 seeds            =  70 runs, seeds 65001-65010
  E5  score and floor offset               run_0b_offset.py        6 settings x 9 cells x 10 seeds = 540 runs, seeds 67001-67010

Finished runs are skipped, so the same command resumes after a stop.  The next experiment starts only if the one before had no failed run.
    python -B run_e3_e4_e5.py --dry-run
    python -B run_e3_e4_e5.py --workers 30
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [("E3 method selection, constant capital", ["run_0bC.py", "--step", "1"], r"stage_results\stage0bC_constant"),
         ("E4 method selection, changing capital", ["run_0bC.py", "--step", "2"], r"stage_results\stage0b_capital_change"),
         ("E5 score and floor offset", ["run_0b_offset.py", "--seeds", "10"], r"stage_results\stage0b_offset")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.workers = min(a.workers, 30)                       # user 2026-12-20: never more than 30 workers at a time
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per run, else GP-UCB stalls
        os.environ[var] = "1"
    for label, args, out in STEPS:
        print(f"\n===== {label}  ({datetime.datetime.now():%H:%M}) =====", flush=True)
        cmd = [sys.executable, "-B", str(ROOT / args[0]), *args[1:], "--workers", str(a.workers)] + (["--dry-run"] if a.dry_run else [])
        if subprocess.run(cmd, cwd=ROOT).returncode:
            print(f"{label}: a run failed. Stopped here; run the same command again after fixing it.")
            return 1
        if not a.dry_run:
            print(f"{label}: done, results in {out}")
    print("\nDRY RUN: nothing started" if a.dry_run else f"\nall three done ({datetime.datetime.now():%H:%M})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

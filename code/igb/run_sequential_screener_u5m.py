#!/usr/bin/env python
"""u5m RERUN (user, 2026-12-14): full SRS rule (10-day held smoothing, 5 % tolerance); screeners = our breakeven (BE-all), Scorecard, GBM, plus none as
the reference; GBM and Scorecard are re-trained first (train_screeners_u5m.py).  Runs m2sep_*, m2b_*, m3_*, m4_*; the u5o results are kept.

Gated sequential runner for the SCREENER stages (user, 2026-12-12: "prepare a sequential run" for stages 2, 2b, 3, 4).

Order and gates (each step skips finished runs, so the same command resumes after a stop; decisions go to sequential_screener_decisions.json):
  2   each screener tested SEPARATELY (the screener is the only SRS u5o lender + the fixed lenders), 12 cells x seeds 57001-57030, GBM and
      Scorecard with their TRAINED models (loaded, not saved)       -> run_stage2_separate.py, runs m2sep_<tag>_*
  GATE 2   the BEST screener = highest mean profit of its lender per run (cells x seeds paired by run).  Reports every screener against the best
           with a paired 95 % interval; the best is selected (a tie within the interval is reported, the highest mean is still taken).
  2b  best screener, SHARED ledger vs OWN ledger, 12 cells x NEW seeds 57101-57130          runs m2b_<tag>_<shared|own>_*
           our breakeven screener: WBCB_POOL=all | own ; Scorecard / GBM: SCREENING_SHARED_LEARNING=1 | 0 (ETS, ProfitEMA, none, existing breakeven
           have no ledger switch: the step stops with a message)
  GATE 2b  shared is kept unless OWN is better with the paired 95 % interval above zero.
  3   Stage 1 again with the selected screener on ALL lenders (the SRS lender and the fixed lenders 3-21 %), the chosen ledger setting, 12 cells x
      NEW seeds 57201-57230, paired with the same market without screening (m3_none_*)   runs m3_<tag>_all_*, m3_none_*
      (LUR is not in this market; add it when the Stage 1 lender set is fixed)
  4   robustness with the screener on the Stage 1 robustness grid (the 60 settings of utilbandit/uts_ceilgrid_common_points.csv, as Stage 1d: SRS lender +
      LUR + fixed 3-29 %), the screener on ALL lenders, NEW seeds 57301-57330 = 1,800 runs, paired with the same grid without screening (m4_none_*)
      runs m4_<tag>_all_*, m4_none_*.  Prints the paired difference, per loss level, and the runs that lose money.
Usage:  python -B run_sequential_screener.py --dry-run
        python -B run_sequential_screener.py --workers 38 [--from-step 2b] [--continue-on-stop]
Seeds (30 in every stage): 57001-57030 (stage 2), 57101-57130 (2b), 57201-57230 (3), 57301-57330 (4); training seeds 81001-81012 / 81101-81112 are different.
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
DEC = ROOT / "sequential_screener_decisions_u5m.json"
VERSION = ["--env", "CB11_HELD_SMOOTH=10", "--env", "CB11_HELD_TOL=0.05"]      # u5m
TAGS = {"none": "none", "wholesaler_breakeven_cb": "ours", "scorecard_online": "scorecard", "gbm": "gbm"}
# hist_default (historical default rate, reviewer Priority 1, 2026-12-18) is run apart: run_hist_default.py (not a Gate 2 arm)
MODELS = {"gbm": ROOT / "stage_results" / "gbm_pretrained_u5m.json",
          "scorecard_online": ROOT / "stage_results" / "scorecard_pretrained_u5m.json"}
SEEDS = {"2": (57001, 57030), "2b": (57101, 57130), "3": (57201, 57230), "4": (57301, 57330)}      # 30 seeds in every stage
RNG = np.random.default_rng(0)


def seeds(step) -> list:
    lo, hi = SEEDS[step]
    return list(range(lo, hi + 1))


def batch(prefix, policy, step, workers, dry, extra_env=None, all_policy=None, grid=False) -> int:
    env = dict(os.environ)
    env.update(S2U_ONLY=policy, S2U_PREFIX=prefix, SCORING_PRETRAINED_SAVE_JSON="",
               SCORING_PRETRAINED_LOAD_JSON=str(MODELS[policy]) if policy in MODELS else "")
    if all_policy:
        env["S2U_ALL_POLICY"] = all_policy
    env.update(extra_env or {})
    cmd = [sys.executable, "-B", "run_stage2_u5o.py", "--with-fixed", "--workers", str(workers),
           "--seeds", *map(str, seeds(step))] + VERSION + (["--grid"] if grid else []) + (["--dry-run"] if dry else [])
    print(f"=== {prefix} ({policy})", flush=True)
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


def profits(prefix, lender_prefix="Fin_U5_") -> pd.Series:
    """profit of the screened SRS lender per run, indexed by the run suffix (cell + seed)."""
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
        return len(d), float("nan"), float("nan"), float("nan")
    boot = RNG.choice(d, (4000, len(d))).mean(axis=1)
    return len(d), d.mean(), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def save(key, val):
    cur = json.loads(DEC.read_text()) if DEC.exists() else {}
    cur[key] = val
    DEC.write_text(json.dumps(cur, indent=1), encoding="utf-8")


def load(key):
    return (json.loads(DEC.read_text()) if DEC.exists() else {}).get(key)


def gate_2() -> str:
    P = {p: profits(f"m2sep_{t}") for p, t in TAGS.items()}
    miss = [p for p, s in P.items() if len(s) < 360]
    if miss:
        print(f"GATE 2: incomplete runs for {miss} (360 expected each)")
        return ""
    mean = {p: s.mean() for p, s in P.items()}
    best = max(mean, key=mean.get)
    lines = [f"{p:<26} mean profit {mean[p] / 1e6:8.3f}M" for p in sorted(mean, key=mean.get, reverse=True)]
    for p in P:
        if p != best:
            n, d, lo, hi = paired(P[best], P[p])
            lines.append(f"  {best} - {p}: {d / 1e6:+.3f}M [{lo / 1e6:+.3f}, {hi / 1e6:+.3f}] over {n} runs")
    print("GATE 2\n" + "\n".join(lines))
    save("gate_2", dict(best=best, text="\n".join(lines)))
    return best


def ledger_env(policy, shared: bool) -> dict:
    if policy == "wholesaler_breakeven_cb":
        return {"WBCB_POOL": "all" if shared else "own"}
    if policy in ("scorecard_online", "gbm"):
        return {"SCREENING_SHARED_LEARNING": "1" if shared else "0"}
    raise SystemExit(f"{policy} has no shared / own ledger switch: define one before Stage 2b")


def gate_2b(best) -> bool:
    t = TAGS[best]
    s, o = profits(f"m2b_{t}_shared"), profits(f"m2b_{t}_own")
    if len(s) < 360 or len(o) < 360:
        print("GATE 2b: incomplete runs")
        return None
    n, d, lo, hi = paired(s, o)
    keep_shared = not (hi < 0)        # own wins only if shared - own is below zero with the whole 95 % interval
    txt = f"{best}: shared - own = {d / 1e6:+.3f}M [{lo / 1e6:+.3f}, {hi / 1e6:+.3f}] over {n} runs -> {'shared' if keep_shared else 'own'} ledger"
    print("GATE 2b\n" + txt)
    save("gate_2b", dict(shared=keep_shared, text=txt))
    return keep_shared


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=38)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-step", default="2", choices=["2", "2b", "3", "4"])
    ap.add_argument("--continue-on-stop", action="store_true")
    ap.add_argument("--screener", default=None, choices=sorted(TAGS), help="override the Gate 2 choice (user decision, recorded in the decisions file)")
    a = ap.parse_args()
    order = ["2", "2b", "3", "4"]
    go = order.index(a.from_step)
    best = (load("gate_2") or {}).get("best")
    if a.screener:
        best = a.screener
        save("selected_by_user", dict(screener=best, note="user chose this screener after Gate 2 (egt best by mean, gbm tied within the interval; egt has no ledger switch), 2026-12-12"))
    if go <= 0:
        for screener in ("gbm", "scorecard_online"):                  # re-train with the u5m rule (finished runs are skipped)
            cmd = [sys.executable, "-B", "train_screeners_u5m.py", "--screener", screener]
            if a.dry_run:
                print("would run:", " ".join(cmd[2:]))
            elif subprocess.run(cmd, cwd=ROOT).returncode:
                return 1
        for p, t in TAGS.items():
            if batch(f"m2sep_{t}", p, "2", a.workers, a.dry_run):
                print("a stage 2 batch had failures; run again to retry")
                if not a.continue_on_stop:
                    return 1
        if a.dry_run:
            return 0
        best = gate_2() or best
    if not best:
        print("no selected screener yet (GATE 2 needs all 4 arms complete)")
        return 1
    print(f"selected screener: {best}")
    t = TAGS[best]
    if go <= 1:
        for shared in (True, False):
            if batch(f"m2b_{t}_{'shared' if shared else 'own'}", best, "2b", a.workers, a.dry_run, ledger_env(best, shared)):
                return 1
        if a.dry_run:
            pass
        else:
            if gate_2b(best) is None:
                return 1
    shared = (load("gate_2b") or {}).get("shared", True)
    if go <= 2:
        env = ledger_env(best, shared)
        if batch(f"m3_{t}_all", best, "3", a.workers, a.dry_run, env, all_policy=best) or batch("m3_none", "none", "3", a.workers, a.dry_run):
            return 1
        if not a.dry_run:
            n, d, lo, hi = paired(profits(f"m3_{t}_all"), profits("m3_none"))
            txt = f"Stage 3: screener on all lenders - none on all lenders (SRS lender): {d / 1e6:+.3f}M [{lo / 1e6:+.3f}, {hi / 1e6:+.3f}] over {n} runs"
            print(txt)
            save("stage_3", dict(text=txt))
    if go <= 3:
        env = ledger_env(best, shared)
        if batch(f"m4_{t}_all", best, "4", a.workers, a.dry_run, env, all_policy=best, grid=True) or batch("m4_none", "none", "4", a.workers, a.dry_run, grid=True):
            return 1
        if not a.dry_run:
            A, B = profits(f"m4_{t}_all"), profits("m4_none")
            n, d, lo, hi = paired(A, B)
            lines = [f"Stage 4 (robustness grid): screener on all lenders - none: {d / 1e6:+.3f}M [{lo / 1e6:+.3f}, {hi / 1e6:+.3f}] over {n} runs",
                     f"  runs losing money: screener {int((A < 0).sum())} of {len(A)}, none {int((B < 0).sum())} of {len(B)}"]
            for L in ("0", "1", "2", "3", "4"):
                ia = [i for i in A.index.intersection(B.index) if f"L{L}_s" in i]
                if ia:
                    lines.append(f"  loss level L{L}: {(A[ia] - B[ia]).mean() / 1e6:+.3f}M over {len(ia)} runs")
            print("\n".join(lines))
            save("stage_4", dict(text="\n".join(lines)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

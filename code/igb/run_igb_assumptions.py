#!/usr/bin/env python
"""One-factor tests of borrower assumptions for the IGB paper: risk distribution and loan-to-value (user, 2026-12-21).

Main market (9 lenders: IGB, LUR, fixed 3-21 %), 12 cells, seeds 59101-59130, paired with the existing runs igb5s1a_* (the
base setting: exponential risk curve, loan-to-value 100 %).  IGB_v5, plain score, BE+1.  One setting changed at a time:
  flat, steep   risk distribution (ROBUST_CONDITIONS shape_flat / shape_steep: same mean default probability, other spread)
  ltv80, ltv60  loan-to-value 80 % / 60 % (rl_move/igb_ltv.py)
4 settings x 12 cells x 30 seeds = 1440 runs.  Recovery rate is not tested: in this market it only scales the loss, like the shock factor.

    python -B run_igb_assumptions.py --dry-run
    python -B run_igb_assumptions.py --smoke        (checks the wrapper reproduces a stored run, then one run of each setting)
    python -B run_igb_assumptions.py --workers 30   (finished runs are skipped, then the report)
    python -B run_igb_assumptions.py --report
Output: stage_results/igb_assumptions/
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
OUT = ROOT / "stage_results" / "igb_assumptions"
CAPS, SHOCKS, SEEDS = (25, 50, 100), ("0", "0.71", "0.82", "1.37"), range(59101, 59131)
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_", "IGB2_", "IGB5_", "MARKET_", "TYPE_", "REGIME_")
# setting: (label, highest default probability, curvature of the risk curve or None, loan-to-value)
SETTINGS = {"flat": ("flat risk curve", 0.093, 0.12, 1.0), "steep": ("steep risk curve", 0.80, 21.09, 1.0),
            "ltv80": ("loan-to-value 80 %", 0.50, None, 0.8), "ltv60": ("loan-to-value 60 %", 0.50, None, 0.6)}
SAME = ("same", 0.50, None, 1.0)     # base setting through the wrapper, for the smoke check only


def name(key, cap, shock, seed):
    return f"igbassm_{key}_c{cap}_sh{shock}_s{seed}"


def base_name(cap, shock, seed):
    return f"igb5s1a_c{cap}_sh{shock}_s{seed}"


def done(folder):
    return (RES / folder / "lender_summary.csv").is_file()


def run(job):
    key, cap, shock, seed = job
    folder = name(*job)
    if done(folder):
        return True
    if (RES / folder).exists():
        shutil.rmtree(RES / folder)                      # a stopped run of this script
    _, p_max, curvature, ltv = SETTINGS.get(key, SAME)
    v = float(shock)
    spec = f"0,{p_max:g},0,0.02,0.05,0.10,{0.02 / ltv:.10g},25,55,{v},{v},{v}"
    env = {k: val for k, val in os.environ.items() if not k.startswith(DROP)}
    env.update(IGB2_BE="1", IGB2_SCORE="plain", MARKET_LTV=str(ltv))
    if curvature is not None:
        env["TYPE_PROBABILITY_CURVATURE_OVERRIDE"] = str(curvature)
    cmd = [sys.executable, "-B", str(ROOT / "rl_move" / "igb_ltv.py"), "--capital", str(cap), "--shock", shock, "--days", "365",
           "--seed", str(seed), "--name", folder, "--type-model", spec]
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "logs" / f"{folder}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    if not done(folder):
        print(f"FAILED {folder}: {d.stderr[-1500:]}", flush=True)
    return done(folder)


def profits(folder):
    s = pd.read_csv(RES / folder / "lender_summary.csv").set_index("financier")
    return (s.final_capital - s.initial_capital) / 1e6, s


def smoke():
    jobs = [("same", 50, "0.82", 59101)] + [(k, 50, "0.82", 65999) for k in SETTINGS]
    for job in jobs:
        if (RES / name(*job)).exists():
            shutil.rmtree(RES / name(*job))
    with ThreadPoolExecutor(3) as pool:
        ok = list(pool.map(run, jobs))
    if not all(ok):
        return 1
    new, _ = profits(name(*jobs[0]))
    old, _ = profits(base_name(50, "0.82", 59101))
    gap = float((new - old).abs().max())
    print(f"reproduces the stored base run: {'YES' if gap < 1e-6 else 'NO'} (largest profit difference {gap:.6f} Rs M)")
    for job in jobs:
        p, s = profits(name(*job))
        igb = s.loc["Fin_RLMove"]
        print(f"{job[0]:6s} seed {job[3]}: IGB {p['Fin_RLMove']:.3f}, LUR {p['Fin_SimpleUtil']:.3f} Rs M; loans {int(igb.loans_issued)}, "
              f"mean loan Rs {igb.total_issued_principal / max(1, igb.loans_issued) / 1e5:.2f} lakh, defaults {int(igb.defaults)}, "
              f"default amount Rs {igb.default_amount / 1e6:.3f} M")
    return 0 if gap < 1e-6 else 1


def report():
    rows = []
    for key in ["base", *SETTINGS]:
        for cap in CAPS:
            for shock in SHOCKS:
                for seed in SEEDS:
                    folder = base_name(cap, shock, seed) if key == "base" else name(key, cap, shock, seed)
                    if done(folder):
                        p, _ = profits(folder)
                        rows += [dict(setting=key, cap=cap, shock=shock, seed=seed, lender=lender, profit=value) for lender, value in p.items()]
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_run.csv", index=False)
    lines = ["IGB under changed borrower assumptions; profit per seed summed over the cells, Rs M",
             "best fixed = in each cell the fixed lender of the same market (3-21 %) with the highest mean profit, chosen with hindsight"]
    rng = np.random.default_rng(0)
    for key in ["base", *SETTINGS]:
        x = d[d.setting == key]
        if x.empty:
            continue
        w = x.pivot_table(index=["seed", "cap", "shock"], columns="lender", values="profit")
        full = w.groupby("seed").size()
        w = w[w.index.get_level_values("seed").isin(full[full == len(CAPS) * len(SHOCKS)].index)]
        if w.empty:
            lines.append(f"\n== {key}: no seed with all 12 cells yet")
            continue
        fixed = w.filter(like="pct")
        means = fixed.groupby(level=["cap", "shock"]).mean()
        best = pd.Series(np.concatenate([fixed.xs(cell, level=("cap", "shock"))[means.loc[cell].idxmax()].to_numpy() for cell in means.index]),
                         index=pd.concat([fixed.xs(cell, level=("cap", "shock"), drop_level=False) for cell in means.index]).index)
        t = pd.DataFrame(dict(IGB=w.Fin_RLMove, LUR=w.Fin_SimpleUtil, best_fixed=best.reindex(w.index))).groupby(level="seed").sum()
        lines += ["", f"== {SETTINGS[key][0] if key != 'base' else 'base setting'}: {len(t)} seeds",
                  "  " + ", ".join(f"{c} {t[c].mean():.3f}" for c in t.columns) + f"; IGB = {100 * t.IGB.mean() / t.best_fixed.mean():.1f} % of best fixed"]
        for other in ("LUR", "best_fixed"):
            diff = (t.IGB - t[other]).to_numpy()
            boot = rng.choice(diff, (10000, len(diff))).mean(axis=1)
            lines.append(f"  IGB - {other}: {diff.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}], "
                         f"IGB higher in {(diff > 0).sum()}/{len(diff)} seeds")
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(SETTINGS), default=list(SETTINGS), help="run only these settings")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if a.report:
        report()
        return 0
    jobs = [(k, c, s, seed) for seed in SEEDS for c in CAPS for s in SHOCKS for k in a.only]
    todo = [j for j in jobs if not done(name(*j))]
    base = sum(done(base_name(c, s, seed)) for seed in SEEDS for c in CAPS for s in SHOCKS)
    print(f"{len(todo)} of {len(jobs)} runs to do; base runs found: {base} of 360", flush=True)
    if a.dry_run:
        return 0
    with ThreadPoolExecutor(max_workers=min(30, max(1, a.workers))) as pool:
        bad = sum(not ok for ok in pool.map(run, todo))
    print(f"finished; failed {bad}", flush=True)
    report()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

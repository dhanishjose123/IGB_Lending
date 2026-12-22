#!/usr/bin/env python
"""IGB_v1 on Stage 1a, the base-rate comparison (user 2026-12-18: "IGB stage 1 30 seeds").

Same market as SRS u5m1a: capital 25/50/100M x shock 0/0.71/0.82/1.37, 365 days, seeds 59101-59130 (the SRS 1a seeds, a declared paired
reuse so every IGB run pairs with u5m1a_<cell>_s<seed>), LUR and the fixed lenders in the market.  Only the learner is IGB: the saved
IGB_v1 (rl_move/igb_v1.py, 5-day decisions, BE+1 floor with SRS's floor fall, frozen trained rate table).
= 12 cells x 30 seeds = 360 runs, names igb1a_c<cap>_sh<shock>_s<seed>.  Finished runs are skipped.
  python -B run_igb_1a.py --dry-run
  python -B run_igb_1a.py --workers 30
  python -B run_igb_1a.py --summary      (IGB vs LUR, best fixed lender of each run, and SRS u5m1a paired by cell and seed)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RES = RL / "results"
IGB = str(RL / "igb_v1.py")
PREFIX = "igb1a"
SEEDS = list(range(59101, 59131))
CAPS, SHOCKS = (25, 50, 100), ("0", "0.71", "0.82", "1.37")
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_")      # igb_v1.py sets its own settings


def jobs():
    out = []
    for seed in SEEDS:
        for cap in CAPS:
            for sh in SHOCKS:
                name = f"{PREFIX}_c{cap}_sh{sh}_s{seed}"
                out.append((name, [sys.executable, "-B", IGB, "--capital", str(cap), "--shock", sh, "--days", "365",
                                   "--seed", str(seed), "--name", name]))
    return out


def lenders(folder):
    r = pd.read_csv(folder / "lender_summary.csv").set_index("financier")
    p = (r.final_capital - r.initial_capital) / 1e6
    fixed = p[[k for k in p.index if k.endswith("pct")]]
    lur = p[[k for k in p.index if "Util" in k]]
    return float(p["Fin_RLMove"]), float(lur.iloc[0]) if len(lur) else np.nan, float(fixed.max()) if len(fixed) else np.nan


def summary():
    rows = []
    for f in sorted(RES.glob(f"{PREFIX}_*")):
        s = f / "lender_summary.csv"
        if not s.is_file():
            continue
        key = f.name[len(PREFIX) + 1:]
        me, lur, best = lenders(f)
        g = RES / f"u5m1a_{key.replace(".", "p")}" / "lender_summary.csv"
        srs = lenders(g.parent)[0] if g.is_file() else np.nan
        rows.append(dict(key=key, seed=int(key.rsplit("_s", 1)[1]), igb=me, lur=lur, best_fixed=best, srs=srs))
    d = pd.DataFrame(rows)
    if d.empty:
        print("no finished IGB 1a runs")
        return 1
    per = d.groupby("seed")[["igb", "lur", "best_fixed", "srs"]].sum()
    print(f"{len(d)} runs, {len(per)} seeds; Rs M per seed (12 cells): " + ", ".join(f"{c} {per[c].mean():.2f}" for c in per.columns))
    print(f"IGB above LUR in {(d.igb > d.lur).sum()}/{len(d)} runs, above the best fixed lender of the run in {(d.igb > d.best_fixed).sum()}/{len(d)}, "
          f"runs losing money {(d.igb < 0).sum()}")
    rng = np.random.default_rng(0)
    for other in ("srs", "lur", "best_fixed"):
        x = (per.igb - per[other]).dropna().to_numpy()
        if len(x) < 2:
            continue
        b = rng.choice(x, (10000, len(x))).mean(axis=1)
        print(f"IGB - {other}: {x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}], IGB higher in {(x > 0).sum()}/{len(x)} seeds")
    out = RES / f"{PREFIX}_summary.csv"
    d.to_csv(out, index=False)
    print(f"per run: {out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    js = jobs()
    assert len({j[0] for j in js}) == len(js) == 360
    todo = [j for j in js if not (RES / j[0] / "lender_summary.csv").is_file()]
    print(f"IGB 1a runs still to do: {len(todo)} of {len(js)}")
    if a.dry_run:
        for name, cmd in todo[:: max(1, len(todo) // 4)][:4]:
            print(f"  {name}: {' '.join(cmd[2:])}")
        return 0
    for name, _ in todo:                                     # a stopped run leaves a folder without results
        if (RES / name).exists():
            shutil.rmtree(RES / name)
    import os
    clean = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    logs = RL / "igb1a_logs"
    logs.mkdir(exist_ok=True)

    def go(job):
        name, cmd = job
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=clean)
        if d.returncode:
            (logs / f"{name}.err.txt").write_text(d.stderr[-3000:], encoding="utf-8")
        return d.returncode, name
    bad = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for i, (code, name) in enumerate(pool.map(go, todo), 1):
            if code:
                bad += 1
                print(f"FAILED {name} (log in {logs})", flush=True)
            elif i % 30 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}; run the same command again to retry, then --summary")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""IGB_v2 on Stage 1c, lender entry and exit (user 2026-12-19: "queue 1c").

The market of SRS's 1c (run_uts2_final.py stage 1c: 50M, no shock, 730 days, --market 1e) with rl_move/igb_v2.py as the learner, on SRS's
seeds 59201-59230 (declared paired reuse) = 30 runs igb2c_s<seed>.  Compare: u5m1c_s<seed>.
  python -B run_igb2_1c.py --dry-run | --workers 30 | --summary
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_uts2_final as f

ROOT = f.ROOT if hasattr(f, "ROOT") else __import__("pathlib").Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RES = RL / "results"
SEEDS = range(59201, 59231)
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_")


def command(seed):
    name = f"igb2c_s{seed}"
    cmd = f.uts_cmd(f.m.base_cmd("x", name, 50, 0, 730, seed) + ["--market", "1e"], name, 50, 0, 730, seed)
    cmd[2] = str(RL / "igb_v2.py")
    return name, cmd


def profits(name):
    p = RES / name / "lender_summary.csv"
    if not p.is_file():
        return None
    r = pd.read_csv(p).set_index("financier")
    return (r.final_capital - r.initial_capital) / 1e6


def summary():
    rows = []
    for seed in SEEDS:
        a, b = profits(f"igb2c_s{seed}"), profits(f"u5m1c_s{seed}")
        if a is None or b is None:
            continue
        rows.append(dict(seed=seed, igb=a["Fin_RLMove"], srs=b["Fin_RLMove"], lur_igb=a.get("Fin_SimpleUtil"),
                         best3_igb=max(a.get(f"Fin_{k}pct", -np.inf) for k in (4, 8, 12))))
    d = pd.DataFrame(rows)
    if d.empty:
        print("no finished runs")
        return
    print(f"{len(d)} of 30 runs; mean profit per seed (Rs M): " + ", ".join(f"{c} {d[c].mean():.3f}" for c in d.columns[1:]))
    print(f"IGB_v2 runs losing money: {(d.igb < 0).sum()}")
    rng = np.random.default_rng(0)
    for other in ("srs", "best3_igb", "lur_igb"):
        x = (d.igb - d[other]).to_numpy()
        b = rng.choice(x, (10000, len(x))).mean(axis=1)
        print(f"IGB_v2 - {other}: {x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}], higher in {(x > 0).sum()}/{len(x)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    todo = [command(s) for s in SEEDS if not (RES / f"igb2c_s{s}" / "lender_summary.csv").is_file()]
    print(f"IGB_v2 1c runs still to do: {len(todo)} of {len(SEEDS)}", flush=True)
    if a.dry_run:
        print(" ".join(todo[0][1][2:]))
        return
    clean = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}

    def go(job):
        name, cmd = job
        if (RES / name).exists():
            shutil.rmtree(RES / name)                          # a stopped run of this script
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=clean)
        return (RES / name / "lender_summary.csv").is_file(), name, d.stderr[-600:]

    bad = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for ok, name, err in pool.map(go, todo):
            if not ok:
                bad += 1
                print(f"FAILED {name}: {err}", flush=True)
    print(f"finished; failed {bad}", flush=True)
    summary()


if __name__ == "__main__":
    main()

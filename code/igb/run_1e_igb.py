#!/usr/bin/env python
"""Stage 1e-IGB: sensitivity of IGB (IGB_v2), separate from the SRS 1e (user 2026-12-19: "only 2 need: util try 5,20 and days try
3,10,2. Total 10 seeds").

One setting changed at a time on the 12 cells (25/50/100M x shock 0/0.71/0.82/1.37), 365 days, FRESH seeds 63201-63210.
  s00 base: utilisation fall 10 points, decisions every 5 days
  s01 / s02: fall 5 / 20 points          (CB14_FALL_POINTS)
  s03 / s04 / s05: every 3 / 10 / 2 days (CB11_BLOCK)
= 6 conditions x 12 cells x 10 seeds = 720 runs, names igb1e<code>_c<cap>_sh<shock>_s<seed>.  Finished runs are skipped.
  python -B run_1e_igb.py --dry-run | --workers 30 | --summary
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
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RES = RL / "results"
SEEDS = list(range(63201, 63211))
CAPS, SHOCKS = (25, 50, 100), ("0", "0.71", "0.82", "1.37")
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_")
CONDITIONS = {"s00": ("base (10 points, 5 days)", {}),
              "s01": ("utilisation fall 5 points", {"CB14_FALL_POINTS": "5"}),
              "s02": ("utilisation fall 20 points", {"CB14_FALL_POINTS": "20"}),
              "s03": ("decisions every 3 days", {"CB11_BLOCK": "3"}),
              "s04": ("decisions every 10 days", {"CB11_BLOCK": "10"}),
              "s05": ("decisions every 2 days", {"CB11_BLOCK": "2"})}


def jobs():
    out = []
    for seed in SEEDS:
        for code, (_, env) in CONDITIONS.items():
            for cap in CAPS:
                for sh in SHOCKS:
                    name = f"igb1e{code}_c{cap}_sh{sh}_s{seed}"
                    out.append((name, env, [sys.executable, "-B", str(RL / "igb_v2.py"), "--capital", str(cap), "--shock", sh,
                                            "--days", "365", "--seed", str(seed), "--name", name]))
    return out


def summary():
    rows = []
    for name, _, _ in jobs():
        f = RES / name / "lender_summary.csv"
        if f.is_file():
            r = pd.read_csv(f).set_index("financier")
            p = (r.final_capital - r.initial_capital) / 1e6
            code, key = name[5:8], name[9:]
            rows.append(dict(code=code, key=key, seed=int(key.rsplit("_s", 1)[1]), igb=float(p["Fin_RLMove"])))
    d = pd.DataFrame(rows)
    if d.empty:
        print("no finished runs")
        return 1
    g = d.groupby(["code", "seed"]).igb.agg(["sum", "count"])
    full = g[g["count"] == 12]["sum"].unstack(0)             # only seeds with all 12 cells count
    print(f"{len(d)} of 720 runs; total profit per seed over the 12 cells (Rs M), difference from base paired by seed")
    rng = np.random.default_rng(0)
    out = []
    for code, (label, _) in CONDITIONS.items():
        if code not in full or "s00" not in full:
            continue
        pair = full[[code, "s00"]].dropna() if code != "s00" else full[["s00"]].dropna()
        x = (pair[code] - pair["s00"]).to_numpy()
        row = dict(code=code, condition=label, seeds=len(pair), mean=pair[code].mean(), diff=x.mean(), lo=np.nan, hi=np.nan,
                   higher=int((x > 0).sum()), p=np.nan, loss_runs=int((d[d.code == code].igb < 0).sum()))
        if code != "s00" and len(x) >= 2:
            b = rng.choice(x, (10000, len(x))).mean(axis=1)
            row.update(lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), p=wilcoxon(x).pvalue if np.any(x) else 1.0)
        out.append(row)
    t = pd.DataFrame(out)
    if t.empty:
        print("no seed has all 12 cells yet")
        return 1
    order = t.p.dropna().sort_values().index                 # Holm correction over the changes
    t["p_holm"] = np.nan
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, t.p[idx] * (len(order) - i)))
        t.loc[idx, "p_holm"] = running
    print(t.round(3).to_string(index=False))
    t.to_csv(RES / "igb1e_summary.csv", index=False)
    print(f"saved: {RES / 'igb1e_summary.csv'}")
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
    assert len({j[0] for j in js}) == len(js) == 720
    todo = [j for j in js if not (RES / j[0] / "lender_summary.csv").is_file()]
    print(f"IGB 1e runs still to do: {len(todo)} of {len(js)}", flush=True)
    if a.dry_run:
        for name, env, cmd in todo[:: max(1, len(todo) // 6)][:6]:
            print(f"  {name}: {env}")
        return 0
    for name, _, _ in todo:                                  # a stopped run leaves a folder without results
        if (RES / name).exists():
            shutil.rmtree(RES / name)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    logs = RL / "igb1e_logs"
    logs.mkdir(exist_ok=True)

    def go(job):
        name, env, cmd = job
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=dict(clean, **env))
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
    print(f"finished; failed {bad}; run the same command again to retry, then --summary", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

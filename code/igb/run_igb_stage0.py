#!/usr/bin/env python
"""Stage 0 with IGB_v2 (user 2026-12-19: "queue stage 0 floor offset etc with igb and then 0b method selection 10 seed, same seeds as SRS").

  floor   (0c, was 0bB) score plain|margin x floor BE+0|1|2, shock cells 30/60/100M x shock 0.5/1/1.5, SRS's seeds 59001-59010
          = 540 runs igb0c_<score>_be<n>_c<cap>_sh<sh>_s<seed>   (compare: u5m0bB_*)
  select  (0b) IGB_v2 on the benchmark: 12 cells, SRS's benchmark seeds 59901-59910, in C:\\egt_bench with the settings of the IGB_v1
          benchmark runs = 120 runs bench3_igb2s_*   (compare: bench3_srs_*, bench3_gps_*, bench3_fhs_*, bench3_igbs_*)
  python -B run_igb_stage0.py --dry-run | --workers 30 [--step floor|select] | --summary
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

import run_bandit_benchmark as B

ROOT = Path(__file__).resolve().parent
RES = ROOT / "rl_move" / "results"
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_")


def floor_jobs():
    import os
    clean = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    out = []
    for seed in range(59001, 59011):
        for cap in (30, 60, 100):
            for sh in ("0.5", "1", "1.5"):
                for score in ("plain", "margin"):
                    for be in (0, 1, 2):
                        name = f"igb0c_{score}_be{be}_c{cap}_sh{sh}_s{seed}"
                        env = dict(clean, RL_BE_OFFSET=str(be), CB11_SCORE=score)
                        cmd = [sys.executable, "-B", str(ROOT / "rl_move" / "igb_v2.py"), "--capital", str(cap), "--shock", sh,
                               "--days", "365", "--seed", str(seed), "--name", name]
                        out.append((RES / name, cmd, env, ROOT))
    return out


def select_jobs():
    out = []
    for seed in B.SEEDS:
        for cap in B.CAPS:
            for sh in B.SHOCKS:
                name = B.name_of("igb2s", cap, sh, seed)
                cmd, env = B.command("igbs", cap, sh, seed, name, B.WORK)
                cmd = [c.replace("igb_v1.py", "igb_v2.py") for c in cmd]
                out.append((B.WORK / "rl_move" / "results" / name, cmd, env, B.WORK))
    return out


def run_step(label, jobs, workers, dry) -> int:
    todo = [j for j in jobs if not (j[0] / "lender_summary.csv").is_file()]
    print(f"[{label}] runs still to do: {len(todo)} of {len(jobs)}", flush=True)
    if dry:
        for folder, cmd, env, _ in todo[:: max(1, len(todo) // 4)][:4]:
            print(f"  {folder.name}: {Path(cmd[2]).name} RL_BE_OFFSET={env.get('RL_BE_OFFSET')} CB11_SCORE={env.get('CB11_SCORE')}")
        return 0
    logs = ROOT / "rl_move" / "igb0_logs"
    logs.mkdir(exist_ok=True)

    def go(job):
        folder, cmd, env, cwd = job
        if folder.exists():
            shutil.rmtree(folder)                               # a stopped run of this script
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, env=env)
        ok = (folder / "lender_summary.csv").is_file()
        if not ok:
            (logs / f"{folder.name}.err.txt").write_text(d.stderr[-3000:], encoding="utf-8")
        return ok, folder.name

    bad = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, (ok, name) in enumerate(pool.map(go, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name} (log in {logs})", flush=True)
            elif i % 30 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"[{label}] finished; failed {bad}", flush=True)
    return bad


def total(folder: Path, name: str = "Fin_RLMove"):
    f = folder / "lender_summary.csv"
    if not f.is_file():
        return None
    r = pd.read_csv(f).set_index("financier")
    return float(r.final_capital[name] - r.initial_capital[name]) / 1e6


def summary() -> int:
    rows = []
    for folder, *_ in floor_jobs():
        for who, path in (("IGB_v2", folder), ("SRS", RES / folder.name.replace("igb0c_", "u5m0bB_"))):
            p = total(path)
            if p is not None:
                _, score, be, *_rest = folder.name.split("_")
                rows.append(dict(who=who, arm=f"{score} {be}", seed=folder.name.rsplit("_s", 1)[1], profit=p))
    if rows:
        d = pd.DataFrame(rows)
        g = d.groupby(["who", "arm", "seed"]).profit.agg(["sum", "count"])
        print("floor/score: total profit per seed over the 9 shock cells (Rs M), complete seeds only")
        print(g[g["count"] == 9]["sum"].groupby(["arm", "who"]).mean().unstack().round(3).to_string())
    rows = []
    for folder, *_ in select_jobs():
        for who, m in (("IGB_v2", "igb2s"), ("IGB_v1", "igbs"), ("SRS", "srs"), ("GP-UCB", "gps"), ("FH-UCB", "fhs")):
            p = total(folder.parent / folder.name.replace("_igb2s_", f"_{m}_"))
            if p is not None:
                key = folder.name.split("_igb2s_")[1]
                rows.append(dict(who=who, key=key, seed=key.rsplit("_s", 1)[1], profit=p))
    if rows:
        d = pd.DataFrame(rows)
        g = d.groupby(["who", "seed"]).profit.agg(["sum", "count"])
        t = g[g["count"] == 12]["sum"].unstack(0)
        print("\nmethod selection: total profit per seed over the 12 cells (Rs M), complete seeds only")
        print(t.mean().round(3).to_string())
        rng = np.random.default_rng(0)
        for other in ("SRS", "IGB_v1", "GP-UCB", "FH-UCB"):
            if "IGB_v2" in t and other in t:
                x = (t["IGB_v2"] - t[other]).dropna().to_numpy()
                if len(x) > 1:
                    b = rng.choice(x, (10000, len(x))).mean(axis=1)
                    print(f"IGB_v2 - {other}: {x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}], higher in {(x > 0).sum()}/{len(x)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--step", choices=("floor", "select"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    bad = 0
    for label, jobs in (("floor", floor_jobs), ("select", select_jobs)):     # the user's order: floor offset first, then 0b
        if a.step in (None, label):
            bad += run_step(label, jobs(), a.workers, a.dry_run)
    print("all finished", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

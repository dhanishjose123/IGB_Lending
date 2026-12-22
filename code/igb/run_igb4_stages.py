#!/usr/bin/env python
"""All stages with IGB_v4 (2-day decisions, its default) on the SAME seeds as before (user 2026-12-19; 1b skipped by the user).

Order: 0c, pick, 0b, 1a, 1c, 1d, 1e.  Finished runs are skipped, so the same command restarts it.
  0c  score plain|margin x floor BE+0|1|2, 9 shock cells, seeds 59001-59010     540 runs igb4x0c_*     (SRS u5m0bB_*, v2 igb0c_*)
  pick the version with the highest total profit; the later stages use it
  0b  method selection, 12 cells, seeds 59901-59910, C:\\egt_bench                120 runs bench3_igb4x_* (bench3_srs_* ...)
  1a  12 cells, seeds 59101-59130                                               360 runs igb4x1a_*     (SRS u5m1a_*, v2 igb2s_*)
  1c  entry and exit, seeds 59201-59230                                          30 runs igb4x1c_*     (u5m1c_*, igb2c_*)
  1d  60-setting grid, seeds 59301-59310                                        600 runs igb4x1d_*     (u5m1d_*, igb2g1d_*)
  1e  IGB sensitivity, 12 cells, seeds 63201-63210                              720 runs igb4x1e<code>_*
      base: fall 10 points, every 2 days; fall 5/20; every 3/5/10 days
  python -B run_igb4_stages.py --dry-run | --workers 30 | --summary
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

import run_bandit_benchmark as B
import run_igb2_1a_srs as a1
import run_igb2_1c as c1
import run_igb2_1d as d1

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RES = RL / "results"
IGB = str(RL / "igb_v4.py")
LOGS = ROOT / "stage_results" / "igb4_logs"
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_", "IGB2_")
SHOCK_CAPS, SHOCK_SH = (30, 60, 100), ("0.5", "1", "1.5")
CONDITIONS = {"s00": ("base (10 points, 2 days)", {}),
              "s01": ("utilisation fall 5 points", {"CB14_FALL_POINTS": "5"}),
              "s02": ("utilisation fall 20 points", {"CB14_FALL_POINTS": "20"}),
              "s03": ("decisions every 3 days", {"CB11_BLOCK": "3"}),
              "s04": ("decisions every 5 days", {"CB11_BLOCK": "5"}),
              "s05": ("decisions every 10 days", {"CB11_BLOCK": "10"})}
STAGES = ("0c", "0b", "1a", "1c", "1d", "1e")


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    env.update(extra or {})
    return env


def cmd(name, cap, sh, seed):
    return [sys.executable, "-B", IGB, "--capital", str(cap), "--shock", sh, "--days", "365", "--seed", str(seed), "--name", name]


def jobs(stage, pick):
    """(result folder, command, environment, working folder)"""
    out = []
    if stage == "0c":
        for seed in range(59001, 59011):
            for cap in SHOCK_CAPS:
                for sh in SHOCK_SH:
                    for score in ("plain", "margin"):
                        for be in (0, 1, 2):
                            n = f"igb4x0c_{score}_be{be}_c{cap}_sh{sh}_s{seed}"
                            out.append((RES / n, cmd(n, cap, sh, seed), clean_env({"RL_BE_OFFSET": str(be), "CB11_SCORE": score}), ROOT))
    elif stage == "0b":
        for seed in B.SEEDS:
            for cap in B.CAPS:
                for sh in B.SHOCKS:
                    n = B.name_of("igb4x", cap, sh, seed)
                    c, env = B.command("igbs", cap, sh, seed, n, B.WORK)
                    env = {k: v for k, v in env.items() if not k.startswith("IGB2_")}
                    out.append((B.WORK / "rl_move" / "results" / n, [x.replace("igb_v1.py", "igb_v4.py") for x in c], {**env, **pick}, B.WORK))
    elif stage == "1a":
        for seed in a1.SEEDS:
            for cap in a1.CAPS:
                for sh in a1.SHOCKS:
                    n = f"igb4x1a_c{cap}_sh{sh}_s{seed}"
                    out.append((RES / n, cmd(n, cap, sh, seed), clean_env(pick), ROOT))
    elif stage == "1c":
        for seed in c1.SEEDS:
            old, c = c1.command(seed)
            n = f"igb4x1c_s{seed}"
            c = [n if x == old else x for x in c]
            c[2] = IGB
            out.append((RES / n, c, clean_env(pick), ROOT))
    elif stage == "1d":
        for old, _, c in d1.jobs():
            n = old.replace(d1.PREFIX, "igb4x1d", 1)
            c = [n if x == old else x for x in c]
            c[2] = IGB
            out.append((RES / n, c, clean_env(pick), ROOT))
    else:
        for seed in range(63201, 63211):
            for code, (_, env) in CONDITIONS.items():
                for cap in a1.CAPS:
                    for sh in a1.SHOCKS:
                        n = f"igb4x1e{code}_c{cap}_sh{sh}_s{seed}"
                        out.append((RES / n, cmd(n, cap, sh, seed), clean_env({**pick, **env}), ROOT))
    return out


def profits(folder):
    f = folder / "lender_summary.csv"
    if not f.is_file():
        return None
    r = pd.read_csv(f).set_index("financier")
    return (r.final_capital - r.initial_capital) / 1e6


def me(folder):
    p = profits(folder)
    return None if p is None else float(p["Fin_RLMove"])


def diff_line(label, x, unit="seed"):
    x = np.asarray(x, float)
    if len(x) < 2:
        return f"  {label}: not enough paired {unit}s yet"
    b = np.random.default_rng(0).choice(x, (10000, len(x))).mean(axis=1)
    return f"  {label}: {x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}], higher in {(x > 0).sum()}/{len(x)} {unit}s"


def floor_pick(require=True):
    rows = []
    for folder, *_ in jobs("0c", {}):
        p = me(folder)
        if p is None:
            if require:
                sys.exit(f"0c not complete: {folder.name} has no result")
            continue
        _, score, be, *_r = folder.name.split("_")
        rows.append(dict(score=score, be=int(be[2:]), seed=folder.name.rsplit("_s", 1)[1], profit=p))
    if not rows:
        return None
    g = pd.DataFrame(rows).groupby(["score", "be", "seed"]).profit.agg(["sum", "count"])
    full = g[g["count"] == 9]["sum"]
    if full.empty:
        return None
    mean = full.groupby(["score", "be"]).mean().sort_values(ascending=False)
    print("0c floor test, total profit per seed over the 9 shock cells (Rs M):")
    print(mean.round(3).to_string())
    return mean.index[0]


def table(pairs):
    """pairs: {label: {key: (seed, profit)}}; totals per seed on the keys every column has; first column minus the others."""
    keys = set.intersection(*(set(v) for v in pairs.values() if v)) if pairs[next(iter(pairs))] else set()
    if not keys:
        print("  no paired runs yet")
        return
    t = pd.DataFrame({lab: {s: sum(v[k][1] for k in keys if v[k][0] == s) for s in {v[k][0] for k in keys}} for lab, v in pairs.items() if v})
    print(f"  {len(keys)} paired runs, {len(t)} seeds; Rs M per seed: " + ", ".join(f"{c} {t[c].mean():.3f}" for c in t.columns))
    first = t.columns[0]
    for other in t.columns[1:]:
        print(diff_line(f"{first} - {other}", t[first] - t[other]))


def collect(folders_keys):
    out = {}
    for key, folder in folders_keys:
        p = me(folder)
        if p is not None:
            out[key] = (key.rsplit("_s", 1)[1], p)
    return out


def summary():
    pick = floor_pick(require=False)
    if pick:
        print(f"  best so far: {pick[0]} BE+{pick[1]}")
    bench = B.WORK / "rl_move" / "results"
    keys = [f.name.split("_igb4x_")[1] for f, *_ in jobs("0b", {})]
    print("\n0b method selection (12 cells)")
    table({lab: collect((k, bench / f"bench3_{m}_{k}") for k in keys)
           for lab, m in (("IGB_v4", "igb4x"), ("SRS", "srs"), ("IGB_v2", "igb2s"), ("GP-UCB", "gps"), ("FH-UCB", "fhs"))})
    keys = [f.name[len("igb4x1a_"):] for f, *_ in jobs("1a", {})]
    print("\n1a base rate (12 cells)")
    table({"IGB_v4": collect((k, RES / f"igb4x1a_{k}") for k in keys),
           "SRS": collect((k, RES / f"u5m1a_{k.replace('.', 'p')}") for k in keys),
           "IGB_v2": collect((k, RES / f"igb2s_{k}") for k in keys)})
    keys = [f"s{s}" for s in c1.SEEDS]
    print("\n1c entry and exit")
    table({lab: {k: (k[1:], me(RES / f"{p}_{k}")) for k in keys if me(RES / f"{p}_{k}") is not None}
           for lab, p in (("IGB_v4", "igb4x1c"), ("SRS", "u5m1c"), ("IGB_v2", "igb2c"))})
    keys = [f.name[len("igb4x1d_"):] for f, *_ in jobs("1d", {})]
    print("\n1d robustness (60 settings)")
    table({lab: collect((k, RES / f"{p}_{k}") for k in keys) for lab, p in (("IGB_v4", "igb4x1d"), ("SRS", "u5m1d"), ("IGB_v2", "igb2g1d"))})
    print("\n1e IGB_v4 sensitivity (12 cells), difference from base paired by seed")
    rows = []
    for folder, *_ in jobs("1e", {}):
        p = me(folder)
        if p is not None:
            code, key = folder.name.split("_", 1)
            rows.append(dict(code=code[len("igb4x1e"):], seed=key.rsplit("_s", 1)[1], p=p))
    if not rows:
        print("  no finished runs")
        return
    g = pd.DataFrame(rows).groupby(["code", "seed"]).p.agg(["sum", "count"])
    full = g[g["count"] == 12]["sum"].unstack(0)
    if "s00" not in full:
        print("  base not complete yet")
        return
    pv = {}
    for code in full.columns.drop("s00"):
        x = (full[code] - full["s00"]).dropna()
        if len(x) > 1 and x.abs().sum():
            pv[code] = wilcoxon(x).pvalue
    holm, running = {}, 0.0
    for i, code in enumerate(sorted(pv, key=pv.get)):
        running = max(running, min(1.0, pv[code] * (len(pv) - i)))
        holm[code] = running
    print(f"  {CONDITIONS['s00'][0]}: {full['s00'].mean():.3f}")
    for code in full.columns.drop("s00"):
        x = (full[code] - full["s00"]).dropna()
        print(diff_line(CONDITIONS[code][0], x) + (f", Holm p {holm[code]:.3f}" if code in holm else ""))


def run(stage, js, workers):
    todo = [j for j in js if not (j[0] / "lender_summary.csv").is_file()]
    print(f"[{stage}] runs still to do: {len(todo)} of {len(js)}", flush=True)

    def go(job):
        folder, c, env, cwd = job
        if folder.exists():
            shutil.rmtree(folder)                               # a stopped run of this script
        d = subprocess.run(c, capture_output=True, text=True, cwd=cwd, env=env)
        ok = (folder / "lender_summary.csv").is_file()
        if not ok:
            (LOGS / f"{folder.name}.err.txt").write_text(d.stderr[-3000:], encoding="utf-8")
        return ok, folder.name

    bad = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, (ok, name) in enumerate(pool.map(go, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name} (log in {LOGS})", flush=True)
            elif i % 30 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"[{stage}] finished; failed {bad}", flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    if a.dry_run:
        total = 0
        for st in STAGES:
            js = jobs(st, {"IGB2_BE": "1", "IGB2_SCORE": "plain"})
            assert len({j[0] for j in js}) == len(js)
            todo = [j for j in js if not (j[0] / "lender_summary.csv").is_file()]
            total += len(todo)
            print(f"{st}: {len(todo)} of {len(js)} to do; e.g. {todo[0][0].name}: {' '.join(todo[0][1][2:])[:170]}" if todo else f"{st}: done")
        print(f"total to do: {total}")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    bad = run("0c", jobs("0c", {}), a.workers)
    if bad:
        sys.exit("stopped: 0c has failed runs")
    score, be = floor_pick()
    pick = {"IGB2_BE": str(be), "IGB2_SCORE": score}
    (LOGS / "floor_choice.txt").write_text(f"{score} BE+{be}\n", encoding="utf-8")
    print(f"picked: {score} BE+{be}", flush=True)
    for st in STAGES[1:]:
        bad += run(st, jobs(st, pick), a.workers)
    print(f"all finished; failed {bad}", flush=True)


if __name__ == "__main__":
    main()

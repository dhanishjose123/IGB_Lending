#!/usr/bin/env python
"""E10 of the IGB paper on 20 more seeds (user, 2026-12-21: "start for another 20").

Same command and settings as the stored runs igb5s1d_* (run_igb5_stages.py, stage 1d: IGB_v5, floor BE+1, plain score, 60 settings);
only the seeds differ: NEW seeds 75001-75020 = 1,200 runs, same run-name pattern.  The report pools them with 59301-59310 (30 seeds)
and also shows the new seeds alone.

    python -B run_igb_e10_more.py --dry-run | --workers 30 | --report
Output: stage_results/igb_e10_30seeds/summary.txt and runs.csv
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import run_igb5_stages as s

OLD, NEW = list(range(59301, 59311)), list(range(75001, 75021))
OUT = s.ROOT / "stage_results" / "igb_e10_30seeds"


def jobs(seeds):
    s.d1.SEEDS = seeds
    return s.jobs("1d", {"IGB2_BE": "1", "IGB2_SCORE": "plain"})


def done(job):
    return (job[0] / "lender_summary.csv").is_file()


def run(job):
    folder, cmd, env, cwd = job
    if done(job):
        return True
    if folder.exists():
        shutil.rmtree(folder)
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, env=env)
    if not done(job):
        print(f"FAILED {folder.name}: {d.stderr[-900:]}", flush=True)
    return done(job)


def e9(rng) -> list:
    """E9 comes from the same runs: in each setting, the fixed lender (3, 5, 7, 10, 14, 20, 29 %) with the highest mean profit."""
    rows = []
    for job in jobs(OLD + NEW):
        if done(job):
            setting, seed = job[0].name[len("igb5s1d_"):].rsplit("_s", 1)
            r = pd.read_csv(job[0] / "lender_summary.csv").set_index("financier").capital_change / 1e6
            rows.append(dict(setting=setting, seed=int(seed), IGB=r["Fin_RLMove"], **{k[4:-3]: v for k, v in r.items() if k.endswith("pct")}))
    x = pd.DataFrame(rows)
    rates = [c for c in x.columns if c not in ("setting", "seed", "IGB")]
    lines, choice = ["E9: best of the seven fixed rates in each setting (no rate = not lending, when all lose)"], {}
    for title, seeds in (("all 30 seeds", OLD + NEW), ("new seeds", NEW), ("earlier seeds", OLD)):
        y = x[x.seed.isin(seeds)]
        full = y.groupby("seed").size()
        y = y[y.seed.isin(full[full == 60].index)]
        if y.empty:
            continue
        m = y.groupby("setting")[rates].mean()
        win = m.idxmax(axis=1).where(m.max(axis=1) > 0, "none")
        choice[title] = win
        best = 0.0
        per_seed = y.groupby("seed").IGB.sum()
        fixed = pd.Series(0.0, index=per_seed.index)
        for setting, rate in win.items():
            if rate != "none":
                fixed += y[y.setting == setting].set_index("seed")[rate]
        best = m.max(axis=1).clip(lower=0).sum()
        v = (per_seed - fixed).to_numpy()
        b = rng.choice(v, (10000, len(v))).mean(axis=1)
        lines.append(f"  {title}: best per setting {best:.2f} Rs M per seed; IGB earns {100 * per_seed.mean() / best:.1f} % of it; "
                     f"IGB - best {v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}], IGB higher in {(v > 0).sum()}/{len(v)} seeds")
    if {"new seeds", "earlier seeds"} <= set(choice):
        a, b = choice["earlier seeds"], choice["new seeds"]
        lines.append(f"  best rate the same on the earlier and the new seeds in {(a == b).sum()} of {len(a)} settings")
    if "all 30 seeds" in choice:
        pd.DataFrame({"best rate": choice["all 30 seeds"]}).to_csv(OUT / "e9_best_rates.csv")
    return lines


def report() -> None:
    rows = []
    for job in jobs(OLD + NEW):
        if not done(job):
            continue
        folder = job[0]
        setting, seed = folder.name[len("igb5s1d_"):].rsplit("_s", 1)
        r = pd.read_csv(folder / "lender_summary.csv").set_index("financier").capital_change / 1e6
        rows.append(dict(setting=setting, seed=int(seed), IGB=r["Fin_RLMove"], LUR=r.get("Fin_SimpleUtil", np.nan),
                         fixed5=r.get("Fin_5pct", np.nan), best_of_run=r[r.index.str.endswith("pct")].max()))
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "runs.csv", index=False)
    lines = []
    rng = np.random.default_rng(0)
    for title, seeds in (("all 30 seeds", OLD + NEW), ("new seeds 75001-75020 alone", NEW), ("earlier seeds 59301-59310 alone", OLD)):
        x = d[d.seed.isin(seeds)]
        full = x.groupby("seed").size()
        x = x[x.seed.isin(full[full == 60].index)]
        if x.empty:
            continue
        p = x.groupby("seed")[["IGB", "LUR", "fixed5", "best_of_run"]].sum()
        lines += [f"== {title}: {len(p)} complete seeds, {len(x)} runs", "profit summed over the 60 settings, mean per seed (Rs M)",
                  p.mean().round(2).to_string(), f"IGB as a share of the best fixed rate of each run: {100 * p.IGB.sum() / p.best_of_run.sum():.1f} %"]
        for other in ("LUR", "fixed5"):
            v = (p.IGB - p[other]).to_numpy()
            b = rng.choice(v, (10000, len(v))).mean(axis=1)
            lines.append(f"IGB - {other}: {v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}], "
                         f"{100 * (p.IGB.mean() / p[other].mean() - 1):.0f} % more, IGB higher in {(v > 0).sum()}/{len(v)} seeds")
        lines += [f"runs with a loss: {(x.IGB < 0).sum()} of {len(x)}; settings with a loss on average: "
                  f"{(x.groupby('setting').IGB.mean() < 0).sum()} of 60", ""]
    lines += e9(rng)
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return 0
    todo = [j for j in jobs(NEW) if not done(j)]
    print(f"{len(todo)} of {60 * len(NEW)} runs to do", flush=True)
    if a.dry_run:
        print("new:    ", " ".join(todo[0][1][2:]))
        print("stored pattern:", " ".join(jobs(OLD)[0][1][2:]))
        return 0
    bad = 0
    with ThreadPoolExecutor(max_workers=min(30, max(1, a.workers))) as pool:
        for i, ok in enumerate(pool.map(run, todo), 1):
            bad += not ok
            if i % 100 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}", flush=True)
    report()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""CB-3 on the COMMON-LINEUP ceiling-grid robustness (prepared 2026-12-07, user: "run cb3 on the same common lineup robustness").
Same 60 settings as the UTS common-lineup test (utilbandit\\uts_ceilgrid_common_points.csv: 5 cells x 3 utilisation levels x 4 loss levels), same market
(fixed lenders 3, 5, 7, 10, 14, 20, 29% + SimpleUtil 3-30, APR range 3-30, acceptance threshold 1%, same margin, tenor, wholesalers, request interval, capital
per lender and loss levels).  The lender under test is CB-3 (5-day blocks, trained table cb3cov20_r100_c70_sh0_s789_eps50_block5, epsilon 0, no forced
exploration, breakeven floor BE+2, as the other CB-3 BE+2 runs), in place of UTS: the market has the same 9 lenders as the UTS runs, so the loads are the same.
CB-3 runs in the rl_move simulator (not the utilbandit launcher); results are comparable by setting, not paired run by run.
Seeds: default 37102-37107, the six seeds of the UTS common-lineup result (new for CB-3: it has never run on them).  Results per run:
rl_move/results/cbcg_<cell><level>L<loss>_s<seed>/lender_summary.csv (Fin_RLMove = CB-3, capital_change = profit); one table: rl_move/results/cbcg_common_results.csv.
  python run_cb3_ceilgrid_common.py --dry-run
  python run_cb3_ceilgrid_common.py --test                      (one run: first cell, medium level, loss 2, first seed)
  python run_cb3_ceilgrid_common.py --workers 30
  python run_cb3_ceilgrid_common.py --seeds 37102 --workers 30  (one seed = 60 runs)
Finished runs are skipped; folders of runs stopped half-way are deleted and redone; run the same command again to retry.
"""
from __future__ import annotations
import argparse, csv, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_cb3_all_stages as m

ROOT, RL, TABLE = m.ROOT, m.RL, m.TABLE
POINTS = ROOT / "utilbandit" / "uts_ceilgrid_common_points.csv"
RESULTS = RL / "cbcg_common_results.csv"
SEEDS = [37102, 37103, 37104, 37105, 37106, 37107]


def jobs_for(seeds, table):
    pts = list(csv.DictReader(open(POINTS, encoding="utf-8-sig", newline="")))
    out = []
    for p in pts:
        mf, pf = f"{float(p['margin']) / 100:.2f}", f"{float(p['prob']) / 100:.2f}"
        spec = f"0,0.50,0,{pf},{pf},{pf},{mf},25,55,{p['shock']},{p['shock']},{p['shock']}"      # as the UTS runner
        rates = [r.strip() for r in p["rates"].split(",")]
        for seed in seeds:
            name = f"cbcg_{p['cell']}{p['level']}L{p['loss']}_s{seed}"
            cmd = m.base_cmd(table, name, p["capital"], p["shock"], 365, seed) + ["--type-model", spec, "--fixed-rates", *rates,
                  "--env", f"BORROWER_MARGIN_OVERRIDE={mf}", "--env", "TYPE_SCALE_TO_TARGET=1", "--env", "FIXED_ACCEPTANCE_THRESHOLD=0.01",
                  "--env", f"BORROWER_TENOR_RANGE={p['tenor']}", "--env", f"WHOLESALER_COUNT_OVERRIDE={p['wholesalers']}",
                  "--env", f"BORROWER_REQUEST_RANGE={p['interval']}"]
            out.append((name, cmd, p))
    return out


def number(x):
    return float(x) if x not in ("", None) else float("nan")


def write_table(jobs):
    import pandas as pd
    rows = []
    for name, _, p in jobs:
        f = RL / name / "lender_summary.csv"
        if not f.is_file():
            continue
        s = pd.read_csv(f)
        prof = dict(zip(s["financier"], s["capital_change"]))
        apr = dict(zip(s["financier"], s["final_apr"]))
        fixed = {k: v for k, v in prof.items() if str(k).endswith("pct")}
        bf = max(fixed, key=fixed.get)
        dly = RL / name / "daily.csv"
        mrate = mutil = float("nan")
        if dly.is_file():
            d = pd.read_csv(dly)
            mrate, mutil = d["rate"].mean(), d["utilisation"].mean() * 100
        rows.append(dict(cell=p["cell"], net=p["net"], margin=p["margin"], tenor=p["tenor"], ceiling=p["ceiling"], level=p["level"], load=p["load"],
                         capital=p["capital"], loss=p["loss"], shock=p["shock"], prob=p["prob"], seed=int(name.rsplit("_s", 1)[1]),
                         learner=prof["Fin_RLMove"], simpleutil=prof.get("Fin_SimpleUtil", float("nan")), best_fixed=fixed[bf], best_fixed_name=bf,
                         best_fixed_apr=float(str(bf).replace("Fin_", "").replace("pct", "")), learner_apr=mrate, learner_util=mutil))
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS, index=False)
        t = pd.DataFrame(rows)
        print(f"{len(t)} runs. Total profit (M): CB-3 {t.learner.sum() / 1e6:.2f} | SimpleUtil {t.simpleutil.sum() / 1e6:.2f} | best fixed per run {t.best_fixed.sum() / 1e6:.2f}")
        print(f"Runs where CB-3 beat SimpleUtil: {(t.learner > t.simpleutil).sum()} | beat best fixed: {(t.learner > t.best_fixed).sum()} | CB-3 losses: {(t.learner < 0).sum()}")
        print(f"Results table: {RESULTS}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true", help="one run only")
    a = ap.parse_args()
    table = RL / TABLE / "q_table.json"
    if not table.is_file():
        raise SystemExit(f"trained CB-3 table not found: {table}")
    jobs = jobs_for(a.seeds, str(table))
    if a.test:
        jobs = [j for j in jobs if j[2]["cell"] == jobs[0][2]["cell"] and j[2]["level"] == "med" and j[2]["loss"] == "2"][:1]
    assert len({j[0] for j in jobs}) == len(jobs), "run names are not unique"
    todo = [j for j in jobs if not (RL / j[0] / "lender_summary.csv").is_file()]
    print(f"CB-3 common-lineup runs still to do: {len(todo)} of {len(jobs)} | seeds {a.seeds[0]}..{a.seeds[-1]} ({len(a.seeds)}) | workers {a.workers}")
    if a.dry_run:
        for n, c, p in todo[:2]:
            print(f"  [{n}] ceiling {p['ceiling']} capital {p['capital']}M wholesalers {p['wholesalers']} interval {p['interval']} tenor {p['tenor']}:", " ".join(c[1:]))
        return 0
    for n, _, _ in todo:
        f = (RL / n).resolve()
        if f.exists() and f.parent == RL.resolve() and n.startswith("cbcg_") and not (f / "lender_summary.csv").is_file():
            shutil.rmtree(f)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_BE_")}
    env["RL_BE_OFFSET"] = "2"
    env["RL_NO_FORCED_EXPLORE"] = "1"

    def go(job):
        n, cmd, _ = job
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
        return d.returncode, n, d.stderr[-300:]
    bad = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (code, n, err) in enumerate(pool.map(go, todo), 1):
            if code:
                bad += 1
                print(f"FAILED {n}: {err}")
            elif i % 20 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    write_table(jobs)
    print(f"finished; failed {bad}; run the same command again to retry")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

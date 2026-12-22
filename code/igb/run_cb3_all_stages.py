#!/usr/bin/env python
"""Re-run ALL manuscript stages with CB-3 (5-day blocks) as the main lender (prepared 2026-12-04, for manuscript_CB).
CB-3 runs in the rl_move simulator; LUR and the fixed lenders are in the same market, so each run gives CB-3, LUR and every fixed rate together.
Seeds are NEW (none is a development seed, 789, 15001-15030 or 16001-16030), different for each stage family.

Floor stages (365 days; the floor is the breakeven floor of rl_move, switch RL_BE_FLOOR=none / RL_BE_OFFSET=1|2 read in rl_move/rl2.py):
  0    constant market, floor breakeven +0, seeds 17001-17030, capital 30/60/100M x shock 0/0.5/1/1.5 = 360 runs
  0c   same cells and seeds, floor OFF (360)        0d  floors +1 and +2 (0d1, 0d2) on the first 10 Stage 0 seeds (2 x 120)
  1    base-rate comparison, floor +0, seeds 18001-18030, capital 25/50/100M x shock 0/0.71/0.82/1.37 = 360 runs
  1c   same, floor OFF (360)                        1d  floors +1 and +2 (1d1, 1d2) on the first 10 Stage 1 seeds (2 x 120)
Other stages:
  entry   lender entry and exit: 730 days, 50M, random entries / exits / shocks per seed (rl_move market '1e': fixed 4/5/6/7/8/10/11/12% + LUR), seeds 19001-19030 = 30 runs
  robust  feasible-market cells (read from stage_results/market_grid/market_grid_cells.csv; capitals 10/25/50/100M), risk curve het and eq, seeds 20001-20005
  tenor   tenor 7-21 / 30-90 days x default 2 / 8% x margin 3 / 6 / 10% x acceptance threshold 0.5 / 1 / 2% x shock 0.71 / 0.82 / 1.37, 50M,
          seeds 21001-21005 = 540 runs (the feasible-cell stage stays at threshold 1%, the value for which its cells were marked feasible)
  (robust and tenor: fixed lenders 3,6,...,30%; borrower type model, margin and tenor set as in the UTS robustness scripts)
Options added 2026-12-04 to rl_move/rl4.py and rl_move/train_rl_move.py (--market, --type-model, --fixed-rates, --env; defaults = unchanged behaviour;
backups *.before_cb_stages_20261204.bak).  Same call as run_heldout_bandits.py: trained table from seed 789, epsilon 0, coverage 0.
Results: rl_move/results/cbs<...>/lender_summary.csv (Fin_RLMove = CB-3; capital_change = profit).  Finished runs are skipped; folders of runs that
were stopped half-way (no lender_summary.csv) are deleted at the start of a real run.
  python run_cb3_all_stages.py --dry-run
  python run_cb3_all_stages.py --workers 30                      (every stage)
  python run_cb3_all_stages.py --stages 0 0c 0d --workers 30     (one family)
  python run_cb3_all_stages.py --stages entry --n-seeds 2        (small check)
A run that failed is listed at the end; run the same command again to retry.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move" / "results"
TABLE = "cb3cov20_r100_c70_sh0_s789_eps50_block5"
S0, S1 = list(range(17001, 17031)), list(range(18001, 18031))
C0 = dict(caps=[30, 60, 100], shocks=["0", "0.5", "1", "1.5"])
C1 = dict(caps=[25, 50, 100], shocks=["0", "0.71", "0.82", "1.37"])
FLOOR_STAGES = {   # stage -> (cells, seeds, floor): floor "" = breakeven +0, "none" = off, "1" / "2" = offset in points
    "0": (C0, S0, ""), "0c": (C0, S0, "none"), "0d1": (C0, S0[:10], "1"), "0d2": (C0, S0[:10], "2"),
    "1": (C1, S1, ""), "1c": (C1, S1, "none"), "1d1": (C1, S1[:10], "1"), "1d2": (C1, S1[:10], "2"),
}
ALIASES = {"0d": ["0d1", "0d2"], "1d": ["1d1", "1d2"]}
ENTRY_SEEDS, ROBUST_SEEDS, TENOR_SEEDS = list(range(19001, 19031)), list(range(20001, 20006)), list(range(21001, 21006))
FIXED_ROBUST = [str(r) for r in range(3, 31, 3)]
ALL = list(FLOOR_STAGES) + list(ALIASES) + ["entry", "robust", "tenor"]
DEFAULT_STAGES = ["0", "0c", "0d", "1", "1c", "1d", "entry", "robust", "tenor"]


def tok(x): return str(x).replace(".", "p")


def fmt(x):
    return f"{float(x):.2f}".rstrip("0").rstrip(".")


def base_cmd(table, name, cap, shock, days, seed):
    return [sys.executable, str(ROOT / "rl_move" / "cb3.py"), "--capital", str(cap), "--shock", str(shock), "--days", str(days),
            "--seed", str(seed), "--epsilon", "0", "--coverage-min", "0", "--source", table, "--name", name, "--block", "5"]


def build_jobs(stages, n_seeds, table):
    jobs = []   # (name, command, floor)
    cut = lambda s: s[:n_seeds] if n_seeds else s
    for st in [x for s in stages for x in ALIASES.get(s, [s])]:
        if st in FLOOR_STAGES:
            cells, seeds, floor = FLOOR_STAGES[st]
            for seed in cut(seeds):
                for cap in cells["caps"]:
                    for shock in cells["shocks"]:
                        name = f"cbs{st}_c{cap}_sh{tok(shock)}_s{seed}"
                        jobs.append((name, base_cmd(table, name, cap, shock, 365, seed), floor))
        elif st == "entry":
            for seed in cut(ENTRY_SEEDS):
                name = f"cbse_s{seed}"
                jobs.append((name, base_cmd(table, name, 50, 0, 730, seed) + ["--market", "1e"], ""))
        elif st == "robust":
            cells_file = ROOT / "stage_results" / "market_grid" / "market_grid_cells.csv"
            with open(cells_file, encoding="utf-8-sig", newline="") as h:
                cells = [r for r in csv.DictReader(h) if r["feasible"] == "True" and int(float(r["capital"])) in (10, 25, 50, 100)]
            for seed in cut(ROBUST_SEEDS):
                for c in cells:
                    cap, shock, m, p = int(float(c["capital"])), fmt(c["shock"]), int(float(c["margin_pct"])), int(float(c["default_share_pct"]))
                    mf, pf = f"0.0{m}", f"0.0{p}"
                    for dist in ("het", "eq"):
                        spec = (f"0,0.50,0,{pf},{pf},{pf},{mf},25,55,{shock},{shock},{shock}" if dist == "het"
                                else f"{pf},{pf},0,{pf},{pf},{pf},{mf},25,55,{shock},{shock},{shock}")
                        name = f"cbsr_c{cap}_sh{tok(shock)}_m{m}p{p}{dist[0]}_s{seed}"
                        jobs.append((name, base_cmd(table, name, cap, shock, 365, seed) + ["--type-model", spec, "--fixed-rates", *FIXED_ROBUST,
                                     "--env", f"BORROWER_MARGIN_OVERRIDE={mf}", "--env", "TYPE_SCALE_TO_TARGET=1"], ""))
        elif st == "tenor":
            for seed in cut(TENOR_SEEDS):
                for tcode, tenor in (("s", "7,21"), ("l", "30,90")):
                    for pr in (2, 8):
                        for mg in (3, 6, 10):
                            pf, mf = f"{pr / 100:g}", f"{mg / 100:g}"
                            for thr in ("0.5", "1", "2"):
                                for shock in ("0.71", "0.82", "1.37"):
                                    spec = f"0,0.50,0,{pf},{pf},{pf},{mf},25,55,{shock},{shock},{shock}"
                                    name = f"cbst_x{tcode}{pr}m{mg}_t{tok(thr)}_sh{tok(shock)}_s{seed}"
                                    env = ["--env", f"BORROWER_MARGIN_OVERRIDE={mf}", "--env", f"BORROWER_TENOR_RANGE={tenor}", "--env", "TYPE_SCALE_TO_TARGET=1",
                                           "--env", f"FIXED_ACCEPTANCE_THRESHOLD={float(thr) / 100:g}"]
                                    jobs.append((name, base_cmd(table, name, 50, shock, 365, seed) + ["--type-model", spec, "--fixed-rates", *FIXED_ROBUST, *env], ""))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=DEFAULT_STAGES, choices=ALL)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-seeds", type=int, default=0, help="use only the first N seeds of each stage (0 = all)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    hits = sorted(glob.glob(str(RL / TABLE / "q_table.json")))
    if not hits:
        raise SystemExit(f"trained CB-3 table not found: rl_move/results/{TABLE}/q_table.json")
    every = build_jobs(a.stages, a.n_seeds, hits[-1])
    if len({j[0] for j in every}) != len(every):
        raise SystemExit("run names are not unique")
    jobs = [j for j in every if not (RL / j[0] / "lender_summary.csv").is_file()]
    stale = [j[0] for j in jobs if (RL / j[0]).exists()]
    print(f"CB-3 runs still to do: {len(jobs)} of {len(every)}; stopped half-way (will be deleted and redone): {len(stale)}")
    if a.dry_run or not jobs:
        for name, cmd, floor in jobs[:2]:
            print(f"  [{name}] floor={floor or '+0'}:", " ".join(cmd[1:]))
        return 0
    for name in stale:
        folder = (RL / name).resolve()
        if folder.parent == RL.resolve() and name.startswith("cbs") and not (folder / "lender_summary.csv").is_file():
            shutil.rmtree(folder)

    def go(job):
        name, cmd, floor = job
        env = {k: v for k, v in os.environ.items() if not k.startswith("RL_BE_")}
        if floor == "none":
            env["RL_BE_FLOOR"] = "none"
        elif floor:
            env["RL_BE_OFFSET"] = floor
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
        return done.returncode, name, done.stderr[-300:]
    bad = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for n, (code, name, err) in enumerate(pool.map(go, jobs), 1):
            if code:
                bad += 1
                print(f"FAILED {name}: {err}")
            elif n % 20 == 0:
                print(f"{n}/{len(jobs)} done", flush=True)
    print(f"finished; failed {bad}; run the same command again to retry")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

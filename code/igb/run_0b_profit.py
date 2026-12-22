#!/usr/bin/env python
"""Stage 0b sub-part: bandits that learn from loan profit (UCB1, LinUCB, LinUCB with util in the context) in the capital-change test (user 2026-12-20).

Same market, seeds and capital path as run_0b_capital_change.py (25M, 100M, 25M); rule in rl_move/bench_profit.py.
The report puts them beside whatever SRS / FH-UCB / GP-UCB runs of the same seeds exist.
    python -B run_0b_profit.py --check                (one 60-day run of each, only to see that the code works)
    python -B run_0b_profit.py --seeds 65999          (check seed, full length)
    python -B run_0b_profit.py --workers 30           (seeds 65001-65010)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import run_0b_capital_change as c
import run_bandit_benchmark as b

MODELS = {"ucb1p": ("ucb1", "UCB1 (profit)"), "linp": ("linucb", "LinUCB (profit)"),
          "linup": ("linucbu", "LinUCB (profit + util)")}


def run(job):
    method, seed, days, name = job
    if (c.RES / name).exists():
        shutil.rmtree(c.RES / name)
    cmd, env = c.command("srs", seed)
    cmd[2] = str(b.WORK / "rl_move" / "bench_profit.py")
    cmd[cmd.index("--name") + 1] = name
    cmd[cmd.index("--days") + 1] = str(days)
    env["PROFIT_MODEL"] = MODELS[method][0]
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=b.WORK, env=env)
    (b.WORK / "stage_results" / f"{name}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    ok = (c.RES / name / "lender_summary.csv").is_file()
    print(f"{'done  ' if ok else 'FAILED'} {name}" + ("" if ok else ": " + d.stderr[-1500:]), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(c.SEEDS))
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.check:
        with ThreadPoolExecutor(len(MODELS)) as pool:
            ok = list(pool.map(run, [(m, 65999, 60, f"chk_{m}") for m in MODELS]))
        raise SystemExit(0 if all(ok) else 1)
    if not a.report:
        jobs = [(m, s, c.DAYS, c.name_of(m, s)) for m in MODELS for s in a.seeds if not c.finished(m, s)]
        print(f"{len(jobs)} runs to do", flush=True)
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(run, jobs))
    c.METHODS.update({key: label for key, (_, label) in MODELS.items()})
    c.report(a.seeds)


if __name__ == "__main__":
    main()

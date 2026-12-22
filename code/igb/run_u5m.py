#!/usr/bin/env python
"""Sequential rerun of the tests with the u5m version of SRS (user 2026-12-10: "repeat all the tests with this new SRS").

u5m version = u5o (cb12.py: golden section, strict 50% rule, 15% opening with a 20-day wait, floor fall below 5% utilisation,
              10% retry, BE+1 floor) + the held rate judged on the 10-day mean utilisation (CB11_HELD_SMOOTH=10) with a 5% tolerance
              (CB11_HELD_TOL=0.05).  Both added 2026-12-10 after the robustness grid showed a downward ratchet at small capital.

Stage 0b, in this order (each step skips finished runs, so the same command resumes after a stop):
  1. 0bA  method selection: NO SHOCK only, no floor, plain score, capital 30/60/100M, seeds 50001-50030 (the SAME seeds as the
          Anchored-UCB and FH-UCB runs, which do not change, so the comparison stays paired; the one planned seed reuse) = 90 runs
          u5m0bA_c<cap>_sh0_s<seed>
  2. 0bB  score and floor offset: SHOCK cells only (capital 30/60/100M x loss multiplier 0.5/1/1.5; without shock the floor does not
          act and all settings are identical), plain score (cb12.py) and margin score (cb13.py) x floor BE+0/+1/+2,
          NEW seeds 59001-59010 = 540 runs   u5m0bB_<plain|margin>_be<k>_c<cap>_sh<sh>_s<seed>
Then stages 1a-1e with the BE+1 floor (all NEW seeds; check 0bB first: if another offset is clearly better, stop and change it):
  3. 1a  interest-rate comparison, 12 cells (25/50/100M x 0/0.71/0.82/1.37), seeds 59101-59130 = 360 runs   u5m1a_*
  4. 1b  policy replacement (swap, common random numbers, C:\\egt_uts2_polrep), seeds 59401-59410 = 240 runs   u5m1b
  5. 1c  entry and exit, 730 days, seeds 59201-59230 = 30 runs   u5m1c_*
  6. 1d  robustness (ceiling grid, 60 cells), seeds 59301-59310 = 600 runs   u5m1d_*
  7. 1e  sensitivity, 13 conditions (run_uts2_final.SENS_U5M: the u5o conditions + no smoothing, no tolerance, 20-day
          smoothing) x 12 cells x seeds 59501-59505 = 780 runs   u5m1es<k>_*
Total 2,640 runs.
Extra step (2026-12-11, not in the default sequence): 0bAs = the shock cells of method selection, SRS without floor, capital
30/60/100M x loss multiplier 0.5/1/1.5, seeds 50001-50010 = 90 runs   u5m0bA_c<cap>_sh<sh>_s<seed>; the Anchored-UCB and FH-UCB
runs of the same cells come from utilbandit\\run_heldout_util4_plain.ps1 (-Shocks "0.5 1 1.5" -Seeds 50001..50010), summary
python -B summarise_0b_full.py
Usage (from this folder):
  python -B run_u5m.py --dry-run
  python -B run_u5m.py --workers 30
  python -B summarise_u5o_0bA.py u5m ; python -B summarise_u5o_0bB.py u5m
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RES = RL / "results"
PREFIX = "u5m"
VERSION = dict(CB11_SEARCH="golden", CB11_MIN_UTIL="0.5", CB11_STRICT_UTIL="1", RL_BE_NOLOAN_FALL="0.5",
               RL_BE_FALL_UTIL="0.05", CB11_OPEN_RATE="15", CB11_OPEN_ZERO_WAIT="20",
               CB11_HELD_SMOOTH="10", CB11_HELD_TOL="0.05")
SEEDS_A, SEEDS_B = range(50001, 50031), range(59001, 59011)
SHOCKS_B = (0.5, 1, 1.5)
SEEDS_AS = range(50001, 50011)      # 0bAs: the shock cells of method selection, the first 10 of the 0bA seeds
STEPS = ["0bA", "0bB", "1a", "1b", "1c", "1d", "1e"]
SEEDS_FO = range(33001, 33011)     # fo: the seeds of the UCB full-objective runs (C:\egt_h6m_be2_r1), reused to pair with them
STEPS_ALL = STEPS + ["0bAs", "fo"]      # 0bAs is not in the default sequence (its runs are extra to the 2,640 of the main sequence)
SEEDS_1 = {"1a": range(59101, 59131), "1b": range(59401, 59411), "1c": range(59201, 59231), "1d": range(59301, 59311),
           "1e": range(59501, 59506)}
VERSION_ARGS = [f"{k}={v}" for k, v in VERSION.items() if k not in ("CB11_SEARCH", "CB11_MIN_UTIL")]   # the rest is in BASE_ENV


def stage0b_jobs(step):
    jobs = []   # (name, script, capital, shock, seed, env)
    if step == "0bA":
        for seed in SEEDS_A:
            for cap in (30, 60, 100):
                jobs.append((f"{PREFIX}0bA_c{cap}_sh0_s{seed}", "cb12.py", cap, 0, seed,
                             {**VERSION, "RL_BE_OFFSET": "0", "RL_BE_FLOOR": "none"}))
    elif step == "fo":       # ADDED 2026-12-11 (review: full-objective test still uses the earlier UTR; repeat it for SRS)
        for seed in SEEDS_FO:
            for cap in (30, 60, 100):
                for sh in (0, 0.5, 1, 1.5):
                    for be in (2, 1):
                        jobs.append((f"{PREFIX}0bF_be{be}_c{cap}_sh{sh}_s{seed}", "cb12.py", cap, sh, seed,
                                     {**VERSION, "RL_BE_OFFSET": str(be)}))
    elif step == "0bAs":     # ADDED 2026-12-11 (user: "full cells remaining in stage 0b method selection", "only for 10 seeds")
        for seed in SEEDS_AS:
            for cap in (30, 60, 100):
                for sh in SHOCKS_B:
                    jobs.append((f"{PREFIX}0bA_c{cap}_sh{sh}_s{seed}", "cb12.py", cap, sh, seed,
                                 {**VERSION, "RL_BE_OFFSET": "0", "RL_BE_FLOOR": "none"}))
    else:
        for seed in SEEDS_B:
            for cap in (30, 60, 100):
                for sh in SHOCKS_B:
                    for score, script in (("plain", "cb12.py"), ("margin", "cb13.py")):
                        for be in (0, 1, 2):
                            jobs.append((f"{PREFIX}0bB_{score}_be{be}_c{cap}_sh{sh}_s{seed}", script, cap, sh, seed,
                                         {**VERSION, "RL_BE_OFFSET": str(be)}))
    return jobs


def run_stage0b(step, workers, dry):
    jobs = stage0b_jobs(step)
    todo = [j for j in jobs if not (RES / j[0] / "lender_summary.csv").is_file()]
    print(f"[{step}] runs still to do: {len(todo)} of {len(jobs)}", flush=True)
    if dry:
        for j in todo[:: max(1, len(todo) // 4)][:4]:
            print(f"  {j[0]}  {j[1]}  {j[5]}")
        return 0
    for j in todo:                                  # a stopped run leaves a folder without results: remove it
        f = RES / j[0]
        if f.exists() and j[0].startswith((f"{PREFIX}0b",)):
            shutil.rmtree(f)
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("RL_BE_", "RL_NO_", "CB_", "CB4_", "CB5_", "CB6_", "CB7_", "CB8_", "CB9_", "CB10_", "CB11_", "EGT_"))}

    def go(j):
        name, script, cap, sh, seed, env = j
        cmd = [sys.executable, "-B", str(RL / script), "--capital", str(cap), "--shock", str(sh), "--days", "365",
               "--seed", str(seed), "--name", name]
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**clean, **env})
        return (RES / name / "lender_summary.csv").is_file(), name, (d.stderr or d.stdout)[-400:]
    bad = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (ok, name, err) in enumerate(pool.map(go, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name}: {err}", flush=True)
            elif i % 30 == 0:
                print(f"  [{step}] {i}/{len(todo)} done", flush=True)
    print(f"[{step}] finished; failed {bad}", flush=True)
    return bad


def call(args):
    print(">", " ".join(args[2:]), flush=True)
    return subprocess.run(args, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS_ALL)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--be-offset", default=None, help="floor offset for stages 1a-1e (default: the runner's BE+1); set by run_sequential.py from the 0bB gate")
    ap.add_argument("--skip-checks", action="store_true", help="do not run the pre-flight checks (preflight_checks.py)")
    ap.add_argument("--skip-tests", action="store_true", help="pre-flight checks without the 13-second Algorithm 1 trace test")
    ap.add_argument("--force", action="store_true", help="go on even if a pre-flight check fails")
    a = ap.parse_args()
    dry = ["--dry-run"] if a.dry_run else []
    py = [sys.executable, "-B"]
    global VERSION_ARGS
    if a.be_offset is not None:
        VERSION_ARGS = VERSION_ARGS + [f"RL_BE_OFFSET={a.be_offset}"]
        print(f"floor offset for stages 1a-1e: BE+{a.be_offset}", flush=True)
    if not a.skip_checks:                      # ADDED 2026-12-11 (user): checks from the reviews and the seed plan before any run
        import preflight_checks as P
        counts = {s: len(stage0b_jobs(s)) for s in ("0bA", "0bAs", "0bB") if s in a.steps}
        counts.update({"1a": 360, "1b": 240, "1c": 30, "1d": 600, "1e": 780})        # the counts of stages 1x are checked by their own dry runs
        nfail = P.run_all(a.steps, {**SEEDS_1, "0bA": SEEDS_A, "0bAs": SEEDS_AS, "0bB": SEEDS_B}, counts, VERSION, a.skip_tests)
        if nfail and not a.force:
            print(f"{nfail} check(s) failed: nothing started (use --force to go on)"); return 1
    for step in a.steps:
        print(f"\n===== step {step} =====", flush=True)
        if step in ("0bA", "0bAs", "0bB", "fo"):
            run_stage0b(step, a.workers, a.dry_run)
        elif step == "1b":
            seeds = list(map(str, SEEDS_1["1b"]))
            call(py + ["run_uts2_swap.py", "run", "--prefix", f"{PREFIX}1b", "--env", *VERSION_ARGS, "--seeds", *seeds,
                       "--workers", str(a.workers)] + dry)
            if not a.dry_run:
                call(py + ["run_uts2_swap.py", "results", "--prefix", f"{PREFIX}1b", "--env", *VERSION_ARGS, "--seeds", *seeds])
        else:
            call(py + ["run_uts2_final.py", "--stages", step, "--seeds", *map(str, SEEDS_1[step]), "--strict", "--prefix", PREFIX,
                       "--env", *VERSION_ARGS, "--workers", str(a.workers)] + (["--sens", "u5m"] if step == "1e" else []) + dry)
    print("\nall steps done" if not a.dry_run else "\nDRY RUN: nothing started")


if __name__ == "__main__":
    main()

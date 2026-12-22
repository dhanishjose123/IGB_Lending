#!/usr/bin/env python
"""u5m COPY (2026-12-14): the same as train_gbm_u5o.py with the 10-day held smoothing and 5 % tolerance; models *_pretrained_u5m.json, runs m*.

Pre-train a score screener (GBM or Scorecard) on the u5o market (user, 2026-12-12: "i need to train gbm", then Scorecard).

Chains single-screener runs (one SRS lender with the screener + the fixed lenders, run_stage2_u5o.py --one --with-fixed,
S2U_ONLY=<policy>) on FRESH seeds.  Every run loads the model saved by the run before and saves its own at exit
(design_config.SCORING_PRETRAINED_LOAD_JSON / SCORING_PRETRAINED_SAVE_JSON, the same file), so the training buffer / weights
accumulate over the runs.  Training cells cycle through the shock multipliers 0, 0.71, 0.82, 1.37 at 50M capital.

    gbm               seeds 81001-81012, model stage_results/gbm_pretrained_u5m.json
    scorecard_online  seeds 81101-81112, model stage_results/scorecard_pretrained_u5m.json
(checked unused 2026-12-12; a test seed is never a training seed; the older stage_results/scoring_pretrained.json is not touched)

    python -B train_gbm_u5o.py                              (GBM: 12 sequential training runs, about 2 minutes each)
    python -B train_gbm_u5o.py --screener scorecard_online  (Scorecard)
    python -B train_gbm_u5o.py --test                       (one test run with the trained GBM: seed 789, shock 1.37, 50M, no saving)
    python -B train_gbm_u5o.py --screener scorecard_online --test
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCREENERS = {"gbm": ("gbm", 81001), "scorecard_online": ("scorecard", 81101)}      # policy -> (tag, first training seed)
SHOCKS = ("0", "0.71", "0.82", "1.37")
CAPITAL = "50"
N_RUNS = 12


def run(policy: str, model: Path, name: str, seed: int, shock: str, load: bool, save: bool) -> int:
    env = dict(os.environ)
    env["S2U_ONLY"] = policy
    env["SCORING_PRETRAINED_LOAD_JSON"] = str(model) if load else ""
    env["SCORING_PRETRAINED_SAVE_JSON"] = str(model) if save else ""
    cmd = [sys.executable, "-B", "run_stage2_u5o.py", "--one", "--with-fixed", "--capital", CAPITAL, "--shock", shock,
           "--seed", str(seed), "--days", "365", "--name", name,
           "--env", "CB11_HELD_SMOOTH=10", "--env", "CB11_HELD_TOL=0.05"]
    d = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if d.returncode:
        print(f"FAILED {name}: {d.stderr[-400:]}", flush=True)
    return d.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screener", choices=list(SCREENERS), default="gbm")
    ap.add_argument("--test", action="store_true", help="one run on seed 789 / shock 1.37 with the trained model (no saving)")
    ap.add_argument("--suffix", default="", help="added to the model file name, e.g. _hl3")
    a = ap.parse_args()
    tag, first = SCREENERS[a.screener]
    model = ROOT / "stage_results" / (f"{tag}_pretrained_u5m{a.suffix}.json")
    model.parent.mkdir(parents=True, exist_ok=True)
    if a.test:
        return run(a.screener, model, f"m1cmp_{tag}_pre_sh137_s789", 789, "1.37", load=True, save=False)
    for i in range(N_RUNS):
        seed, shock = first + i, SHOCKS[i % len(SHOCKS)]
        name = f"m{tag}train_s{seed}_sh{shock.replace('.', 'p')}{a.suffix}"
        if (ROOT / "rl_move" / "results" / name / "lender_summary.csv").is_file():
            print(f"{name}: already done, skipped", flush=True)
            continue
        code = run(a.screener, model, name, seed, shock, load=model.exists(), save=True)   # first run starts blank, the rest load the file
        size = model.stat().st_size if model.exists() else 0
        print(f"{i + 1}/{N_RUNS} {name}: exit {code}, model file {size} bytes", flush=True)
        if code:
            return code
    print("training finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

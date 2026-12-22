#!/usr/bin/env python
"""Paired benchmark: SRS, CB-4, GP-UCB, FH-UCB in the current simulator (reviewer comment 3, 2026-12-17; user: 10 seeds).

Each method is the ONE adaptive lender of the Stage 1a market (with LUR and fixed 3-21 %), 12 cells, seeds 59901-59910,
floor breakeven + 1 and decisions every 2 days for all four.  Paired: every method runs on the same seeds and cells.
CB-4, GP-UCB and FH-UCB run inside SRS's own program (rl_move/bench_cb4.py, bench_ucb.py): same 3 % opening, floor and floor
fall as SRS; only the choice of the next rate is theirs.  UCB settings are launcher defaults (not tuned).  CB-4 is trained inside the same
program on seed 789 (train_cb4_2day.ps1) and used frozen with epsilon 0.

All runs use a work folder (C:\\egt_bench) holding a copy of the current code, with adaptive_extras.py replaced by the UCB rule
file.  The project's own code is not changed.
    python -B run_bandit_benchmark.py --setup
    python -B run_bandit_benchmark.py --smoke      (one cell per method + SRS in the project folder, to check the market is the same)
    python -B run_bandit_benchmark.py              (finished runs are skipped, then the report)
    python -B run_bandit_benchmark.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_u5m as u

ROOT = Path(__file__).resolve().parent
WORK = Path(r"C:\egt_bench")
SETTINGS = ROOT / "bench_settings"
RULE = ROOT / "archive_root_clutter_20261212" / "backups_and_variants" / "adaptive_extras.py.anchor_climb_be_20261206"
TRAIN_LOG = ROOT / "rl_move" / "results" / "cb4srs3_log.txt"
OUT = ROOT / "stage_results" / "bandit_benchmark"
SEEDS = range(59901, 59911)
CAPS, SHOCKS = (25, 50, 100), ("0", "0.71", "0.82", "1.37")
METHODS = {"srs": "SRS", "cb4s": "CB-4", "gps": "GP-UCB", "fhs": "FH-UCB", "igbs": "IGB"}   # igbs added 2026-12-18 (saved IGB_v1, 5-day decisions)
UCB = {"gps": "gpucb", "fhs": "fullmem"}
EVERY = 2
OPEN = {"CB11_OPEN_RATE": "3"}   # user 2026-12-17: every method opens at 3 % (SRS elsewhere opens at 15 %)
FLOOR = {"UTIL_PROFIT_LOCK_GJS_BE_ON": "1", "UTIL_PROFIT_LOCK_GJS_BE_PLUS": "1", "UTIL_PROFIT_LOCK_GJS_BE_TRIG": "1"}
DROP = ("RL_BE_", "RL_NO_", "CB_", "CB3_", "CB4_", "CB5_", "CB6_", "CB7_", "CB8_", "CB9_", "CB10_", "CB11_", "CB14_",
        "RL_PREMIUM_", "PREM_", "SCR_", "REGIME_", "UTIL_PROFIT_", "H2H_", "EGT_", "S2U_", "SCORING_", "SCREENING_",
        "VALIDATE_", "LIVE_", "ANCHOR_")


def table(log: Path | None = None) -> Path:
    """The CB-4 table trained inside SRS with 2-day decisions (train_cb4_2day.ps1): the last "final table" line of its log."""
    log = log or TRAIN_LOG
    text = log.read_text(encoding="utf-8-sig", errors="replace") if log.is_file() else ""
    found = re.findall(r"(?:ALL DONE|MAX RUNS REACHED) final table: (.*?q_table\.json)", text)
    if not found:
        raise SystemExit("CB-4 is not trained for 2-day decisions yet: run train_cb4_2day.ps1 and let it finish")
    return Path(found[-1])


def setup() -> None:
    SETTINGS.mkdir(exist_ok=True)
    if not (SETTINGS / RULE.name).is_file():
        shutil.copy2(RULE, SETTINGS / RULE.name)
    for sub in ("rl_move/results", "utilbandit", "stage_results"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    for folder, suffixes in ((".", (".py", ".json")), ("rl_move", (".py", ".json")), ("utilbandit", (".py", ".ps1", ".csv"))):
        for p in (ROOT / folder).iterdir():
            if p.is_file() and p.suffix in suffixes:
                shutil.copy2(p, WORK / folder / p.name)
    shutil.copy2(ROOT / "cardamom_price_data_updated.xlsx", WORK)
    shutil.copy2(SETTINGS / RULE.name, WORK / "adaptive_extras.py")
    for model in UCB.values():
        dump_settings(model, "1.0")
    (WORK / "copy_complete.txt").write_text("setup done\n", encoding="utf-8")
    print(f"setup done: {WORK}")


def dump_settings(model: str, step: str, every: int = EVERY) -> None:
    """Write the UCB launcher's UTIL_PROFIT_* settings for a model to bench_settings (as run_h2h_noshock.py; no simulation)."""
    la = WORK / "utilbandit" / "run_compare_design_cap50m_noshock_300d.ps1"
    t = la.read_text(encoding="utf-8-sig")
    for old, new in () if "H2H_DUMP" in t else (
            ('$env:UTIL_PROFIT_LOCK_NEGUTIL = "0.05"', '$env:UTIL_PROFIT_LOCK_NEGUTIL = $(if ($env:ANCHOR_NO_RESCUE -eq "1") { "0" } else { "0.05" })'),
            ("    if ($Entry -eq 1) {\n        # ENTRY scenario",
             "    if ($env:H2H_DUMP) { $d = [ordered]@{}; Get-ChildItem Env: | Where-Object { $_.Name -like 'UTIL_PROFIT_*' } | Sort-Object Name | "
             "ForEach-Object { $d[$_.Name] = $_.Value }; $d | ConvertTo-Json | Set-Content -LiteralPath $env:H2H_DUMP -Encoding UTF8; exit 0 }\n"
             "    if ($Entry -eq 1) {\n        # ENTRY scenario")):
        if t.count(old) != 1:
            raise SystemExit(f"launcher text to patch found {t.count(old)} times: {old[:60]}")
        t = t.replace(old, new)
    la.write_text(t, encoding="utf-8-sig")
    SETTINGS.mkdir(exist_ok=True)
    out = SETTINGS / f"{model}_every{every}.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UTIL_PROFIT_", "REGIME_", "ANCHOR_"))}
    env.update(UTIL_PROFIT_LOCK_CLIMB="1", UTIL_PROFIT_LOCK_CLIMB_STEP="5", UTIL_PROFIT_LOCK_CLIMB_FALL="0.10", ANCHOR_NO_RESCUE="1",
               H2H_DUMP=str(out))
    d = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", f".\\{la.name}", "-Seed", "1", "-Days", "730",
                        "-Capital", "50", "-Shock", "0", "-AprMin", "3", "-AprMax", "30", "-FixedRates", "5,6,7,10,11", "-Entry", "1",
                        "-Settle", "0", "-StartStable", "1", "-Detect", "0", "-SkipPatch", "1", "-TagSuffix", "bench", "-Model", model,
                        "-Start", "3", "-Every", str(every), "-Step", step, "-Beta", "0.5", "-Slope", "1", "-SlopeN", "5", "-Risk", "0"],
                       cwd=la.parent, env=env, capture_output=True, text=True)
    if d.returncode or not out.is_file():
        raise SystemExit(f"settings dump for {model} failed:\n{d.stdout[-1500:]}\n{d.stderr[-1500:]}")


def command(method, cap, shock, seed, name, base: Path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    common = ["--capital", str(cap), "--shock", shock, "--days", "365", "--seed", str(seed), "--name", name]
    if method == "srs":
        env.update({**u.VERSION, **OPEN, "RL_BE_OFFSET": "1"})
        return [sys.executable, "-B", str(base / "rl_move" / "cb12.py")] + common, env
    if method == "igbs":    # saved IGB_v1 with ITS OWN settings (5-day decisions, BE+1, floor fall, frozen table); 3 % opening is its own start
        env.update({"CB11_OPEN_RATE": "3"})
        return [sys.executable, "-B", str(base / "rl_move" / "igb_v1.py")] + common, env
    if method == "cb3s":
        env.update({**u.VERSION, **OPEN, "RL_BE_OFFSET": "1",
                    "BENCH_CB3_TABLE": str(table(ROOT / "rl_move" / "results" / "cb3srs3_log.txt"))})
        return [sys.executable, "-B", str(base / "rl_move" / "bench_cb3.py")] + common, env
    if method == "cb4s":
        env.update({**u.VERSION, **OPEN, "RL_BE_OFFSET": "1", "BENCH_CB4_TABLE": str(table())})
        return [sys.executable, "-B", str(base / "rl_move" / "bench_cb4.py")] + common, env
    env.update({**u.VERSION, **OPEN, "RL_BE_OFFSET": "1", "BENCH_UCB": UCB[method],
                "BENCH_SETTINGS": str(SETTINGS / f"{UCB[method]}_every{EVERY}.json")})
    return [sys.executable, "-B", str(base / "rl_move" / "bench_ucb.py")] + common, env


def run(job):
    method, cap, shock, seed, name, base = job
    res = base / "rl_move" / "results" / name
    if (res / "lender_summary.csv").is_file():
        return True, name, ""
    if res.exists() and name.startswith("bench"):
        shutil.rmtree(res)
    cmd, env = command(method, cap, shock, seed, name, base)
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=base, env=env)
    (base / "stage_results" / f"{name}.log").write_text(d.stdout[-6000:] + "\n--- stderr ---\n" + d.stderr[-4000:], encoding="utf-8")
    return (res / "lender_summary.csv").is_file(), name, d.stderr[-700:]


def run_all(jobs, workers) -> int:
    bad = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (ok, name, err) in enumerate(pool.map(run, jobs), 1):
            if not ok:
                bad += 1
                print(f"FAILED {name}: {err}", flush=True)
            elif i % 40 == 0:
                print(f"{i}/{len(jobs)} done", flush=True)
    print(f"finished; failed {bad}")
    return bad


def name_of(method, cap, shock, seed, prefix="bench3") -> str:
    return f"{prefix}_{method}_c{cap}_sh{shock.replace('.', 'p')}_s{seed}"


def profits(path: Path) -> dict:
    import pandas as pd
    r = pd.read_csv(path).set_index("financier")
    return (r.final_capital - r.initial_capital).to_dict()


def smoke() -> int:
    import pandas as pd
    jobs = [(m, 50, "1.37", 59999, name_of(m, 50, "1.37", 59999, "bench3smoke"), WORK) for m in METHODS]
    jobs.append(("srs", 50, "1.37", 59999, "bench3smoke_project", ROOT))
    (ROOT / "stage_results").mkdir(exist_ok=True)
    if run_all(jobs, len(jobs)):
        return 1
    for method, *_, name, base in jobs:
        print(f"\n== {name}")
        print({k: round(v / 1e6, 3) for k, v in profits(base / "rl_move" / "results" / name / "lender_summary.csv").items()})
    a = pd.read_csv(ROOT / "rl_move" / "results" / "bench3smoke_project" / "lender_summary.csv")
    b = pd.read_csv(WORK / "rl_move" / "results" / name_of("srs", 50, "1.37", 59999, "bench3smoke") / "lender_summary.csv")
    print("\nSRS in work folder identical to SRS in project folder:", a.equals(b))
    lineups = {tuple(pd.read_csv(base / "rl_move" / "results" / name / "lender_summary.csv").financier) for *_, name, base in jobs}
    print("same lenders in every run:", len(lineups) == 1)
    return 0


def report() -> int:
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    rows = []
    for method, label in METHODS.items():
        for seed in SEEDS:
            for cap in CAPS:
                for shock in SHOCKS:
                    f = WORK / "rl_move" / "results" / name_of(method, cap, shock, seed) / "lender_summary.csv"
                    if not f.is_file():
                        continue
                    p = profits(f)
                    rows.append(dict(method=label, seed=seed, cap=cap, shock=shock, profit=p["Fin_RLMove"] / 1e6))
                    if method == "srs":
                        fixed = [v for k, v in p.items() if k.endswith("pct")]
                        lur = [v for k, v in p.items() if "Util" in k]
                        rows.append(dict(method="Best fixed per cell (hindsight)", seed=seed, cap=cap, shock=shock, profit=max(fixed) / 1e6))
                        if lur:
                            rows.append(dict(method="LUR", seed=seed, cap=cap, shock=shock, profit=lur[0] / 1e6))
    d = pd.DataFrame(rows)
    if d.empty:
        print("no finished runs")
        return 1
    count = d.groupby(["method", "seed"]).size().unstack(0)
    full = count.index[(count == len(CAPS) * len(SHOCKS)).all(axis=1)]
    d = d[d.seed.isin(full)]
    print(f"complete seeds: {len(full)} of {len(SEEDS)}")
    if not len(full):
        return 1
    total = d.groupby(["method", "seed"]).profit.sum().unstack(0)
    table = pd.DataFrame(dict(mean_Rs_M=total.mean(), sd=total.std(), loss_runs=d[d.profit < 0].groupby("method").size())).fillna(0)
    rng = np.random.default_rng(0)
    tests = []
    for other in total.columns.drop("SRS"):
        diff = (total["SRS"] - total[other]).to_numpy()
        boot = rng.choice(diff, (10000, len(diff))).mean(axis=1)
        p = wilcoxon(diff).pvalue if np.any(diff) else 1.0
        tests.append(dict(comparison=f"SRS - {other}", mean=diff.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                          srs_higher=f"{int((diff > 0).sum())} of {len(diff)}", p=p))
    tests = pd.DataFrame(tests).sort_values("p")
    tests["p_holm"] = np.maximum.accumulate(np.minimum(1, tests.p * np.arange(len(tests), 0, -1)))
    cells = d.groupby(["method", "cap", "shock"]).profit.mean().unstack(0)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in (("totals", table.sort_values("mean_Rs_M", ascending=False)), ("paired", tests), ("cells", cells)):
        t.to_csv(OUT / f"{name}.csv", index=name != "paired")
        print(f"\n== {name}\n{t.to_string(float_format=lambda v: f'{v:.3f}')}")
    print(f"\nsaved in {OUT}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), help="run and report only these (default: all)")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="run only the first N seeds")
    ap.add_argument("--workers", type=int, default=38)
    ap.add_argument("--capital", type=float)
    ap.add_argument("--shock")
    ap.add_argument("--days", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--name")
    a = ap.parse_args()
    for k in list(METHODS):
        if a.methods and k not in a.methods:
            del METHODS[k]
    if a.setup:
        setup()
        return 0
    if a.report:
        return report()
    if not (WORK / "copy_complete.txt").is_file():
        raise SystemExit("run  python -B run_bandit_benchmark.py --setup  first")
    if a.smoke:
        return smoke()
    jobs = [(m, c, s, seed, name_of(m, c, s, seed), WORK) for seed in list(SEEDS)[:a.seeds] for c in CAPS for s in SHOCKS for m in METHODS]
    if run_all(jobs, a.workers):
        print("run the same command again to retry")
        return 1
    return report()


if __name__ == "__main__":
    sys.exit(main())

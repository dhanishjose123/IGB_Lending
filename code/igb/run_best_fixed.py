"""Best fixed rate per Stage 1 cell, to 0.5 points, by iteration (user 2026-12-17: "per cell, run it").

A fixed-rate lender takes SRS's place in the Stage 1a market (rl_move/bench_fixed.py).  12 cells (25/50/100M x shock 0/0.71/0.82/1.37).
Start (user 2026-12-17: "step 0.5 from my best rates"): each cell's best fixed lender in the saved Stage 1 runs.  Search on
development seeds 59951-59970: start and start +-0.5, then further 0.5 steps in the better direction while mean profit rises.
Test: the chosen rate of each cell on Stage 1's seeds 59101-59130, paired with the saved SRS runs u5m1a_*.  It finds the nearest
peak only.  The start rates come from the test seeds themselves; the 0.5 steps are chosen on the development seeds.
    python -B run_best_fixed.py --check      (same market as the saved SRS run, and the rate stays fixed)
    python -B run_best_fixed.py --workers 36 (finished runs are skipped)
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

import run_u5m as u

ROOT = Path(__file__).resolve().parent
RES = ROOT / "rl_move" / "results"
OUT = ROOT / "stage_results" / "best_fixed"
CAPS, SHOCKS = (25, 50, 100), ("0", "0.71", "0.82", "1.37")
CELLS = [(c, s) for c in CAPS for s in SHOCKS]
DEV, TEST = range(59951, 59971), range(59101, 59131)
STEP = 0.5
DROP = ("RL_", "CB", "UTIL_PROFIT_", "BENCH_", "EGT_", "S2U_")
STAGE, SAVED = "1a", "u5m1a"      # --stage 0bA switches to the method-selection market


def test_seeds(cap, shock):
    """Seeds of the saved SRS runs of a cell (method selection has 30 with no shock and 10 in the shock cells)."""
    return range(50001, 50011) if STAGE == "0bA" and shock != "0" else TEST


def use_stage(stage):
    """Method selection (user 2026-12-17: "similarly"): 30/60/100M x shock 0/0.5/1/1.5, saved runs u5m0bA_*, same lenders."""
    global STAGE, SAVED, CAPS, SHOCKS, CELLS, TEST, OUT
    if stage == "0bA":
        STAGE, SAVED = "0bA", "u5m0bA"
        CAPS, SHOCKS = (30, 60, 100), ("0", "0.5", "1", "1.5")
        CELLS = [(c, s) for c in CAPS for s in SHOCKS]
        TEST = range(50001, 50031)
        OUT = ROOT / "stage_results" / "best_fixed_0bA"


def base_env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROP)}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def tag(x) -> str:
    return f"{x:g}".replace(".", "p")


def name_of(rate, cap, shock, seed) -> str:
    return f"bfx_r{tag(rate)}_c{cap}_sh{shock.replace('.', 'p')}_s{seed}"


def run(job) -> tuple[bool, str, str]:
    rate, cap, shock, seed = job
    name = name_of(rate, cap, shock, seed)
    folder = RES / name
    if (folder / "lender_summary.csv").is_file():
        return True, name, ""
    if folder.exists():
        shutil.rmtree(folder)                      # a stopped run of this script
    d = subprocess.run([sys.executable, "-B", str(ROOT / "rl_move" / "bench_fixed.py"), "--capital", str(cap), "--shock", shock,
                        "--days", "365", "--seed", str(seed), "--name", name],
                       capture_output=True, text=True, cwd=ROOT, env={**base_env(), **u.VERSION, "BENCH_RATE": str(rate)})
    return (folder / "lender_summary.csv").is_file(), name, d.stderr[-800:]


def run_all(jobs, workers, label) -> None:
    print(f"[{label}] {len(jobs)} runs", flush=True)
    bad = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (ok, name, err) in enumerate(pool.map(run, jobs), 1):
            if not ok:
                bad.append(name)
                print(f"FAILED {name}: {err}", flush=True)
            if i % 100 == 0:
                print(f"[{label}] {i}/{len(jobs)}", flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} runs failed; run the same command again")


def profit(folder: Path) -> float:
    r = pd.read_csv(folder / "lender_summary.csv").set_index("financier")
    return float(r.final_capital["Fin_RLMove"] - r.initial_capital["Fin_RLMove"]) / 1e6


def mean_dev(rate, cap, shock) -> float:
    return float(np.mean([profit(RES / name_of(rate, cap, shock, s)) for s in DEV]))


def saved_name(cap, shock, seed) -> str:
    sh = shock if STAGE == "0bA" else shock.replace(".", "p")
    return f"{SAVED}_c{cap}_sh{sh}_s{seed}"


def stage1_best() -> dict:
    """The best fixed lender of each cell in the saved Stage 1 runs (mean profit over seeds 59101-59130)."""
    start = {}
    for cap, shock in CELLS:
        total = {}
        for seed in test_seeds(cap, shock):
            r = pd.read_csv(RES / saved_name(cap, shock, seed) / "lender_summary.csv")
            for x in r[r.financier.str.match(r"Fin_\d+pct$")].itertuples():
                total[x.financier] = total.get(x.financier, 0.0) + x.final_capital - x.initial_capital
        start[cap, shock] = float(max(total, key=total.get)[4:-3])
    return start


def spread_dev(rate, cap, shock) -> dict:
    v = [profit(RES / name_of(rate, cap, shock, s)) for s in DEV]
    return dict(seeds=len(v), sd_dev_Rs_M=float(np.std(v, ddof=1)), min_dev_Rs_M=min(v), max_dev_Rs_M=max(v))


def search(workers) -> pd.DataFrame:
    """From each cell's Stage 1 best rate, step 0.5 up and down while the mean profit on the development seeds rises."""
    start = stage1_best()
    print("start rates:", {f"{c}M sh{s}": r for (c, s), r in start.items()}, flush=True)
    first = {cell: [r for r in (x - STEP, x, x + STEP) if 3 <= r <= 30] for cell, x in start.items()}
    run_all([(r, *cell, seed) for cell in CELLS for r in first[cell] for seed in DEV], workers, "start +-0.5")
    tried, best, move = {}, {}, {}
    for cell in CELLS:
        tried[cell] = set(first[cell])
        top = max(first[cell], key=lambda r: (mean_dev(r, *cell), -abs(r - start[cell])))    # a tie keeps the start rate
        best[cell] = top
        if top != start[cell]:
            move[cell] = STEP if top > start[cell] else -STEP
    n = 0
    while move:
        n += 1
        new = {cell: best[cell] + d for cell, d in move.items() if 3 <= best[cell] + d <= 30}
        run_all([(r, *cell, seed) for cell, r in new.items() for seed in DEV], workers, f"further step {n}")
        for cell in list(move):
            r = new.get(cell)
            if r is not None:
                tried[cell].add(r)
            if r is not None and mean_dev(r, *cell) > mean_dev(best[cell], *cell) + 1e-9:
                best[cell] = r
            else:
                del move[cell]
    rows = [dict(cap=c, shock=s, rate=r, start_rate=start[c, s], mean_dev_Rs_M=mean_dev(r, c, s), **spread_dev(r, c, s), chosen=int(r == best[c, s]))
            for c, s in CELLS for r in sorted(tried[c, s])]
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "search_dev.csv", index=False)
    return table[table.chosen == 1]


def test(chosen: pd.DataFrame, workers) -> None:
    from scipy.stats import wilcoxon
    jobs = [(row.rate, int(row.cap), row.shock, seed) for row in chosen.itertuples() for seed in test_seeds(int(row.cap), row.shock)]
    run_all(jobs, workers, "test")
    rows = []
    for row in chosen.itertuples():
        for seed in test_seeds(int(row.cap), row.shock):
            rows.append(dict(cap=int(row.cap), shock=row.shock, seed=seed, rate=row.rate,
                             fixed=profit(RES / name_of(row.rate, int(row.cap), row.shock, seed)),
                             srs=profit(RES / saved_name(int(row.cap), row.shock, seed))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "test_runs.csv", index=False)
    cells = d.groupby(["cap", "shock", "rate"])[["srs", "fixed"]].mean()
    cells["srs_minus_fixed"] = cells.srs - cells.fixed
    cells["seeds_srs_higher"] = d.assign(w=d.srs > d.fixed).groupby(["cap", "shock", "rate"]).w.sum()
    by = d.assign(diff=d.srs - d.fixed).groupby(["cap", "shock", "rate"])
    for col in ("srs", "fixed", "diff"):
        cells[f"{col}_sd"] = by[col].std()
    cells.to_csv(OUT / "test_cells.csv")
    groups = [("all cells", d)] if STAGE == "1a" else [("no shock (3 cells)", d[d.shock == "0"]), ("shock cells (9)", d[d.shock != "0"])]
    lines = []
    for label, g in groups:
        total = g.groupby("seed")[["srs", "fixed"]].sum()
        diff = (total.srs - total.fixed).to_numpy()
        boot = np.random.default_rng(0).choice(diff, (10000, len(diff))).mean(axis=1)
        lines += [f"{label}: test seeds {total.index.min()}-{total.index.max()}, total per seed, Rs M",
                  f"SRS {total.srs.mean():.3f}   best fixed rate per cell (chosen on dev seeds) {total.fixed.mean():.3f}",
                  f"SRS - fixed {diff.mean():.3f} [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}], "
                  f"SRS higher in {int((diff > 0).sum())} of {len(diff)} seeds, Wilcoxon p {wilcoxon(diff).pvalue:.3g}",
                  f"SRS as a share of it: {total.srs.mean() / total.fixed.mean():.1%}" if total.fixed.mean() > 0 else "share: not defined"]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n" + cells.to_string(float_format=lambda v: f"{v:.3f}"))


def check() -> int:
    """Same lenders as the saved SRS run, SRS itself reproduces that run, and the probe's rate never changes."""
    seed, cap, shock = 59101, 50, "0.71"
    offset = "1"
    if STAGE == "0bA":
        seed, cap, shock, offset = 50001, 60, "0.5", "0"
    saved = pd.read_csv(RES / saved_name(cap, shock, seed) / "lender_summary.csv")
    name = "bfxcheck_srs"
    if (RES / name).exists():
        shutil.rmtree(RES / name)
    subprocess.run([sys.executable, "-B", str(ROOT / "rl_move" / "cb12.py"), "--capital", str(cap), "--shock", shock, "--days", "365",
                    "--seed", str(seed), "--name", name], capture_output=True, text=True, cwd=ROOT,
                   env={**base_env(), **u.VERSION, "RL_BE_OFFSET": offset, **({"RL_BE_FLOOR": "none"} if STAGE == "0bA" else {})})
    again = pd.read_csv(RES / name / "lender_summary.csv")
    same = bool(np.allclose(saved.final_capital, again.final_capital) and list(saved.financier) == list(again.financier))
    print("SRS today reproduces the saved Stage 1 run:", same)
    ok, probe, err = run((10.5, cap, shock, seed))
    if not ok:
        print(err)
        return 1
    b = pd.read_csv(RES / probe / "breakeven.csv")
    p = pd.read_csv(RES / probe / "lender_summary.csv")
    constant = bool((b.rate_in_force == 10.5).all())
    lineup = list(p.financier) == list(saved.financier)
    print("probe rate stays 10.5 % all year:", constant, "| same lenders:", lineup, f"| probe profit {profit(RES / probe):.3f}")
    return 0 if same and constant and lineup else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stage", choices=("1a", "0bA"), default="1a")
    ap.add_argument("--workers", type=int, default=36)
    a = ap.parse_args()
    use_stage(a.stage)
    if a.check:
        return check()
    chosen = search(a.workers)
    print("\nchosen rates (dev seeds):\n" + chosen[["cap", "shock", "rate", "mean_dev_Rs_M"]].to_string(index=False), flush=True)
    test(chosen, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())

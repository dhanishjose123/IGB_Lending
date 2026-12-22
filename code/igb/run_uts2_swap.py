#!/usr/bin/env python
"""UTS_2 (BE+1) STAGE 1b: POLICY REPLACEMENT (SWAP TEST), with common random numbers (user, 2026-12-09: "there is swap test in manuscript_uts").
Same design as run_uts2_swap.py and the UTS swap test, with UTS_2 (rl_move/cb12.py, BE+1, 50 % rule, golden section) in place of UTS_2:
  slot  = per Stage 1 cell, the best fixed lender of the market without a learner (reused from the UTS swap find runs,
          plan_swap.csv, seeds 32007-32011): 12% at 25M (15% at 1.37), 9% at 50M (12% at 1.37), 100M 6,6,9,9.
  BASE  = the slot run as that fixed rate (LUR + fixed 3,6,...,21)                    -> slot lender Fin_<r>pct
  UTS2  = the same market with the slot lender REPLACED by UTS_2, the rest unchanged  -> slot lender Fin_RLMove
  Isolated CRN-patched copy of the code: C:\\egt_uts2_polrep (utilbandit/patch_crn.py); EGT_CRN=1 gives both the same requests and shocks.
NEW seeds (checked free 2026-12-09): swap 51711-51720 (12 cells x 10 seeds x 2 = 240 runs); check 51700.
Criterion: total slot profit over the 12 cells per seed, UTS_2 minus fixed; bootstrap interval and Wilcoxon over seeds.
  python run_uts2_swap.py setup | check --workers 4 | run --workers 30 | results      (add --dry-run to see what would happen)
The check step compares a CRN-off UTS_2 run with the project's Stage 1a run u2f1a_c50_sh0p82_s51201 (run run_uts2_final.py --stages 1a first, or skip check 3).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import run_cb3_all_stages as m
from run_uts2_final import BASE_ENV

ROOT = Path(__file__).resolve().parent
WORK = Path(r"C:\egt_uts2_polrep")
RES = WORK / "rl_move" / "results"
PLAN_SRC = next((p for p in (Path(r"C:\egt_polrep\plan_swap.csv"), Path(r"C:\egt_cb9_polrep\plan_swap.csv")) if p.is_file()), Path(r"C:\egt_polrep\plan_swap.csv"))
SEEDS = list(range(51711, 51721))
# ADDED 2026-12-10 (user: "do the swap test with be+2" / "be+2 should work on same seeds of be+1"): --be 2 runs the same
# test with the floor at BE+2 on the SAME seeds 51711-51720, paired with BE+1. The BASE runs (no UTS_2 lender) are the
# BE+1 test's u2f1b_BASE_* runs, reused; only the 120 UTS_2 runs are new (u2f1bbe2_UTS2_*); results files *_be2.*.
BE = 1
PFX = "u2f1b"
SUFFIX = ""
EXTRA = {}   # ADDED 2026-12-10: extra environment for the UTS_2 runs (--env), e.g. the u5o version
CHECK_SEED, CHECK_CELL = 51700, ("50", "0.82")
OFF_SEED = 51201                                   # a Stage 1a seed: the CRN-off UTS_2 run must reproduce that run
MARK = "COMMON RANDOM NUMBERS"
LAUNCHER = Path("utilbandit") / "run_compare_design_cap50m_noshock_300d.ps1"   # patch_crn.py patches it too

BASE_PY = '''"""BASE run of the UTS_2 swap test (written by run_uts2_swap.py setup; exists only in the isolated copy).
The market of rl_move/train_rl_move.py (same sys.argv) with NO learner: LUR + the fixed lenders given.
Writes <folder>/lender_summary.csv (the Financier_Summary of the run), like the CB runs."""
import argparse, os, runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True)
ap.add_argument("--capital", type=float, required=True)
ap.add_argument("--shock", type=float, required=True)
ap.add_argument("--days", type=int, default=365)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--fixed-rates", nargs="+", required=True)
a = ap.parse_args()
for name in [n for n in os.environ if n.startswith(("UTIL_PROFIT_", "REGIME_", "PM_", "GJC_"))]:
    del os.environ[name]                                  # as train_rl_move.run_episode
os.environ["EGT_RESUME_FROM_CHECKPOINT"] = "0"
os.environ["APR_MIN_OVERRIDE"] = "3"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "rl_move"))
sys.path.insert(0, str(ROOT))
folder = Path(a.folder)
folder.mkdir(parents=True, exist_ok=True)
import run_exp
captured = {}
original_main = run_exp.main
def main_kept():
    # FIXED 2026-12-08: take run_simulation HERE (after run_stage1_base_rate.py installed the type model's wrapper), as
    # train_rl_move.main_with_learner does. Taken at import, it skipped the wrapper, and every wholesaler got the flat
    # fallback probability (about 5%) instead of its own type probability; check 2b caught it.
    original_run = run_exp.run_simulation
    def run_and_keep(**kwargs):
        frames = original_run(**kwargs)
        captured["summary"] = frames["Financier_Summary"]
        return frames
    run_exp.REPORT_OUTPUT_PATH = folder / "last_report.txt"
    run_exp.SUMMARY_OUTPUT_PATH = folder / "last_summary.xlsx"
    run_exp.run_simulation = run_and_keep
    original_main()
run_exp.main = main_kept
type_model = f"0,0.50,0,0.02,0.05,0.10,0.02,25,55,{a.shock},{a.shock},{a.shock}"
sys.argv = ["run_stage1_base_rate.py", "--no-adaptive", "--fixed-rates", *a.fixed_rates, "--fixed-acceptance",
            "--type-model", type_model, "--probability-only", "--apr-max", "30", "--capitals", f"{a.capital:g}",
            "--days", str(a.days), "--seed-list", str(a.seed), "--no-report", "--out-tag", "rl_move"]
runpy.run_path(str(ROOT / "run_stage1_base_rate.py"), run_name="__main__")
if "summary" not in captured:
    raise SystemExit("the simulation finished without a lender summary")
captured["summary"].to_csv(folder / "lender_summary.csv", index=False)
'''


# ---------------------------------------------------------------- plan and jobs
def read_plan() -> list[dict]:
    src = WORK / "plan_swap.csv" if (WORK / "plan_swap.csv").is_file() else PLAN_SRC
    p = pd.read_csv(src, dtype=str)
    cells = []
    for (cap, sh), g in p.groupby(["capital", "shock"], sort=False):
        b, u = g[g.focal == "BASE"], g[g.focal == "UTS"]
        if len(b) != 1 or len(u) != 1:
            raise SystemExit(f"{src}: cell {cap}M x {sh} needs one BASE and one UTS row")
        full, rest = b.competitors.iloc[0].split(","), u.competitors.iloc[0].split(",")
        slot = [r for r in full if r not in rest]
        if len(slot) != 1 or b.lender.iloc[0] != f"Fin_{slot[0]}pct":
            raise SystemExit(f"{src}: cell {cap}M x {sh}: slot is not one fixed rate ({full} vs {rest})")
        cells.append(dict(capital=cap, shock=sh, slot=slot[0], full=full, rest=rest))
    if len(cells) != 12:
        raise SystemExit(f"{src}: expected 12 cells, found {len(cells)}")
    return cells


def cmd_base(name, cap, sh, seed, rates):
    return [sys.executable, "-B", str(WORK / "swap_base.py"), "--folder", str(RES / name), "--capital", cap,
            "--shock", sh, "--days", "365", "--seed", str(seed), "--fixed-rates", *rates]


def cmd_cb9(name, cap, sh, seed, rates):
    return [sys.executable, "-B", str(WORK / "rl_move" / "cb12.py"), "--capital", str(cap), "--shock", str(sh), "--days", "365",
            "--seed", str(seed), "--name", name, "--fixed-rates", *rates]


def swap_jobs():
    jobs = []   # (policy, name, cmd, crn, cell, seed, slot lender)
    for seed in SEEDS:
        for c in read_plan():
            cell = f"c{c['capital']}_sh{m.tok(c['shock'])}_s{seed}"
            n = f"u2f1b_BASE_{cell}"          # BASE has no UTS_2 lender: the same run for every BE offset
            jobs.append(("BASE", n, cmd_base(n, c["capital"], c["shock"], seed, c["full"]), "1", c, seed, f"Fin_{c['slot']}pct"))
            n = f"{PFX}_UTS2_{cell}"
            jobs.append(("UTS2", n, cmd_cb9(n, c["capital"], c["shock"], seed, c["rest"]), "1", c, seed, "Fin_RLMove"))
    return jobs


def check_jobs():
    c = next(x for x in read_plan() if (x["capital"], x["shock"]) == CHECK_CELL)
    cell = f"c{c['capital']}_sh{m.tok(c['shock'])}"
    s = CHECK_SEED
    # BASE check names carry "chk2" since 2026-12-08: the first BASE check runs (u2f1bchk_BASE*) used the faulty swap_base.py
    jobs = [("BASE", f"u2f1bchk2_BASE_{cell}_s{s}", cmd_base(f"u2f1bchk2_BASE_{cell}_s{s}", *CHECK_CELL, s, c["full"]), "1", c, s, ""),
            ("BASE2", f"u2f1bchk2_BASE2_{cell}_s{s}", cmd_base(f"u2f1bchk2_BASE2_{cell}_s{s}", *CHECK_CELL, s, c["full"]), "1", c, s, ""),
            ("UTS2", f"u2f1bchk_UTS2_{cell}_s{s}", cmd_cb9(f"u2f1bchk_UTS2_{cell}_s{s}", *CHECK_CELL, s, c["rest"]), "1", c, s, "")]
    # CRN OFF, the full Stage 1a lineup (UTS_2 + LUR + fixed 3-21), a Stage 1a seed: must equal the project's run
    n = f"u2f1bchk_UTS2off_{cell}_s{OFF_SEED}"
    jobs.append(("UTS2off", n, cmd_cb9(n, *CHECK_CELL, OFF_SEED, c["full"]), "0", c, OFF_SEED, ""))
    return jobs


# ---------------------------------------------------------------- running
def done(name):
    return (RES / name / "lender_summary.csv").is_file()


def run_jobs(jobs, workers, dry):
    todo = [j for j in jobs if not done(j[1])]
    print(f"runs still to do: {len(todo)} of {len(jobs)}   folder {WORK}   workers {workers}")
    if dry:
        for j in todo[:: max(1, len(todo) // 6)][:6]:
            print(f"  [{j[0]}] {j[1]}  EGT_CRN={j[3]}:", " ".join(str(x) for x in j[2][1:]))
        print("DRY RUN: nothing started.")
        return 0
    if not todo:
        return 0
    if not (WORK / "egt_apr_simulation.py").is_file() or MARK not in (WORK / "egt_apr_simulation.py").read_text(encoding="utf-8"):
        raise SystemExit(f"{WORK} is not set up and CRN-patched: run  python run_uts2_swap.py setup  first")
    (WORK / "crn_logs").mkdir(exist_ok=True)
    for _, n, *_ in todo:                                   # a half-written run folder blocks a rerun: remove it
        f = (RES / n).resolve()
        if f.exists() and f.parent == RES.resolve() and n.startswith(("u2f1b", PFX)):
            shutil.rmtree(f)
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("RL_BE_", "RL_NO_", "CB_", "CB4_", "CB5_", "CB6_", "CB7_", "CB8_", "CB9_", "CB10_", "CB11_", "EGT_"))}

    def go(job):
        _, n, cmd, crn, *_ = job
        env = {**clean, **BASE_ENV, "RL_BE_OFFSET": str(BE), **EXTRA, "EGT_CRN": crn, "EGT_CRN_LOG": str(WORK / "crn_logs" / f"{n}.csv")}
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK, env=env)
        ok = d.returncode == 0 and done(n)
        return ok, n, (d.stderr or d.stdout)[-400:]
    bad = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (ok, n, err) in enumerate(pool.map(go, todo), 1):
            if not ok:
                bad += 1
                print(f"FAILED {n}: {err}")
            elif i % 20 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}" + ("; run the same command again to retry" if bad else ""))
    return 1 if bad else 0


def setup(dry):
    files = [p for p in ROOT.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".xlsx", ".xls", ".joblib")]
    rl = [p for p in (ROOT / "rl_move").iterdir() if p.is_file() and p.suffix == ".py"]
    print(f"copy to {WORK}: {len(files)} root files (.py .json .xlsx .xls .joblib), {len(rl)} rl_move/*.py, rl_move/learners, "
          f"{LAUNCHER}, plan {PLAN_SRC}; write swap_base.py; then python -B utilbandit/patch_crn.py {WORK}")
    if dry:
        print("DRY RUN: nothing copied.")
        return 0
    sim = WORK / "egt_apr_simulation.py"
    if sim.is_file() and MARK in sim.read_text(encoding="utf-8"):
        print(f"{WORK} is already set up and patched: nothing copied (delete the folder yourself to set it up again)")
    else:
        (WORK / "rl_move").mkdir(parents=True, exist_ok=True)
        (WORK / "utilbandit").mkdir(exist_ok=True)
        for p in files:
            shutil.copy2(p, WORK / p.name)
        for p in rl:
            shutil.copy2(p, WORK / "rl_move" / p.name)
        shutil.copytree(ROOT / "rl_move" / "learners", WORK / "rl_move" / "learners", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / LAUNCHER, WORK / LAUNCHER)
        d = subprocess.run([sys.executable, "-B", str(ROOT / "utilbandit" / "patch_crn.py"), str(WORK)])
        if d.returncode != 0 or MARK not in sim.read_text(encoding="utf-8"):
            raise SystemExit("patch_crn.py failed: the copy is not usable")
    (WORK / "swap_base.py").write_text(BASE_PY, encoding="utf-8")
    if not (WORK / "plan_swap.csv").is_file():
        shutil.copy2(PLAN_SRC, WORK / "plan_swap.csv")
    RES.mkdir(parents=True, exist_ok=True)
    cells = read_plan()
    print("set up. Slots: " + ", ".join(f"{c['capital']}M x {c['shock']}: {c['slot']}%" for c in cells))
    return 0


# ---------------------------------------------------------------- checks and results
def summary(name):
    s = pd.read_csv(RES / name / "lender_summary.csv")
    s["profit"] = s.final_capital - s.initial_capital
    return s.set_index("financier")


def check(workers, dry):
    jobs = check_jobs()
    code = run_jobs(jobs, workers, dry)
    if dry or code:
        return code
    name = {j[0]: j[1] for j in jobs}
    ok = True
    a, b = summary(name["BASE"]), summary(name["BASE2"])
    same = a.profit.equals(b.profit)
    print(f"1. BASE run twice on seed {CHECK_SEED}: {'IDENTICAL' if same else 'DIFFERENT'} profit for all {len(a)} lenders")
    ok &= same
    logs = {k: pd.read_csv(WORK / "crn_logs" / f"{name[k]}.csv") for k in ("BASE", "BASE2", "UTS2")}
    req = {k: d[d.kind == "request"][["borrower", "request", "day_or_lender", "lot_or_hit", "tenor_or_margin"]]
           .sort_values(["borrower", "request"]).reset_index(drop=True) for k, d in logs.items()}
    for k in ("BASE2", "UTS2"):
        eq = req[k].equals(req["BASE"])
        print(f"2a. requests of {k} vs BASE: {len(req[k])} requests, {'IDENTICAL' if eq else 'DIFFERENT'}")
        ok &= eq
    sh = {k: d[d.kind == "shock"].set_index(["borrower", "request"])[["lot_or_hit", "tenor_or_margin"]] for k, d in logs.items()}
    for k in ("BASE2", "UTS2"):
        common = sh[k].index.intersection(sh["BASE"].index)
        eq = sh[k].loc[common].equals(sh["BASE"].loc[common])
        print(f"2b. shocks of {k} vs BASE: {len(sh[k])} funded loans, {len(common)} funded in both, "
              f"{'IDENTICAL' if eq else 'DIFFERENT'} draws")
        ok &= eq
    cb = summary(name["UTS2"])
    c = jobs[0][4]
    want = sorted(["Fin_RLMove", "Fin_SimpleUtil"] + [f"Fin_{r}pct" for r in c["rest"]])
    lineup = sorted(cb.index) == want
    print(f"2c. UTS_2 market: {sorted(cb.index)} {'OK' if lineup else 'NOT ' + str(want)}; slot {c['slot']}% left out")
    ok &= lineup
    proj = ROOT / "rl_move" / "results" / f"u2f1a_c{CHECK_CELL[0]}_sh{m.tok(CHECK_CELL[1])}_s{OFF_SEED}" / "lender_summary.csv"
    if proj.is_file():
        new, old = summary(name["UTS2off"]), pd.read_csv(proj)
        old = old.assign(profit=old.final_capital - old.initial_capital).set_index("financier")
        diff = [f for f in old.index if f not in new.index or old.profit[f] != new.profit[f]]
        print(f"3. CRN off, seed {OFF_SEED}, the copy vs the project's Stage 1a run: "
              + (f"IDENTICAL profit for all {len(old)} lenders" if not diff else f"DIFFERENT for {diff}"))
        ok &= not diff
    else:
        print(f"3. skipped: {proj} not found (run Stage 1a first to have this check)")
    print("ALL CHECKS PASSED" if ok else "A CHECK FAILED: do not start the swap runs until it is explained")
    return 0 if ok else 1


def results():
    sys.path.insert(0, str(ROOT / "utilbandit"))
    from analyze_policy_replacement import boot_ci, wilcoxon_p
    rows = []
    for pol, n, _, _, c, seed, lender in swap_jobs():
        if not done(n):
            continue
        s = summary(n)
        fixed = sorted(f for f in s.index if re.fullmatch(r"Fin_\d+(\.\d+)?pct", f))
        want = c["full"] if pol == "BASE" else c["rest"]
        if fixed != sorted(f"Fin_{r}pct" for r in want) or "Fin_SimpleUtil" not in s.index or lender not in s.index:
            raise SystemExit(f"{n}: unexpected market {list(s.index)}")
        r = s.loc[lender]
        rows.append(dict(capital=float(c["capital"]), shock=float(c["shock"]), slot=c["slot"], policy=pol, seed=seed,
                         profit=r.profit, loans=r.loans_issued, lent=r.total_issued_principal, defaults=r.default_amount,
                         final_apr=r.final_apr, lur_profit=s.profit["Fin_SimpleUtil"],
                         others_profit=s.profit.drop(lender).sum()))
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("no finished swap runs")
    d = d.sort_values(["capital", "shock", "policy", "seed"])
    d.to_csv(WORK / f"results_uts2_swap{SUFFIX}.csv", index=False)
    key = ["capital", "shock", "seed"]
    wide = d.pivot_table(index=key, columns="policy", values="profit").dropna()
    oth = d.pivot_table(index=key, columns="policy", values="others_profit").dropna()
    lines = [f"UTS_2 (BE+{BE}) swap (Stage 1b): the slot (best fixed lender of the market without a learner) run as that fixed rate "
             f"(BASE) or as UTS_2; seeds {sorted(d.seed.unique())}. Slot profit, Rs M per run (mean over seeds).",
             f"\n{'cell':>14} {'slot':>5} {'fixed':>8} {'UTS_2':>8} {'UTS2-fix':>8} {'UTS_2 wins':>10} {'rest of mkt chg':>16}"]
    for (cap, sh), g in wide.groupby(level=[0, 1]):
        x = (g.UTS2 - g.BASE).to_numpy() / 1e6
        o = oth.loc[(cap, sh)]
        slot = d[(d.capital == cap) & (d.shock == sh)].slot.iloc[0]
        lines.append(f"{f'{cap:g}M x {sh:g}':>14} {slot + '%':>5} {g.BASE.mean() / 1e6:8.3f} {g.UTS2.mean() / 1e6:8.3f}"
                     f" {x.mean():+8.3f} {f'{(x > 0).sum()}/{len(x)}':>10} {(o.UTS2 - o.BASE).mean() / 1e6:+16.3f}")
    ncell = wide.index.droplevel("seed").nunique()
    complete = wide.groupby(level="seed").size() == ncell
    tot = (wide.groupby(level="seed").sum() / 1e6)[complete]
    if len(tot):
        x = (tot.UTS2 - tot.BASE).to_numpy()
        lo, hi = boot_ci(x)
        lines.append(f"\nTOTAL slot profit over all {ncell} cells, per seed (Rs M): fixed {tot.BASE.mean():.3f}, UTS_2 {tot.UTS2.mean():.3f}; "
                     f"UTS_2 - fixed {x.mean():+.3f} [95% {lo:+.3f}, {hi:+.3f}], UTS_2 higher in {(x > 0).sum()}/{len(x)} seeds, "
                     f"Wilcoxon p={wilcoxon_p(x):.3f}")
    g = d.groupby("policy").agg(profit_M=("profit", lambda s: s.mean() / 1e6), worst_M=("profit", lambda s: s.min() / 1e6),
                                loss_runs=("profit", lambda s: int((s < 0).sum())), lent_M=("lent", lambda s: s.mean() / 1e6),
                                default_M=("defaults", lambda s: s.mean() / 1e6), loans=("loans", "mean"),
                                final_apr=("final_apr", "mean"), lur_M=("lur_profit", lambda s: s.mean() / 1e6),
                                rest_of_market_M=("others_profit", lambda s: s.mean() / 1e6))
    lines.append("\nSlot lender over all cells and seeds, mean per run (Rs M unless stated):\n" + g.round(3).to_string())
    lines.append(f"\nFinished runs: {len(d)} of {2 * 12 * len(SEEDS)}. The slot was chosen on the find seeds (32007-32011), "
                 f"not on these seeds; common random numbers (EGT_CRN=1).")
    text = "\n".join(lines)
    print(text)
    (WORK / f"summary_uts2_swap{SUFFIX}.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["setup", "check", "run", "results"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--be", type=int, default=1, choices=[1, 2], help="breakeven floor offset of UTS_2 (2: same seeds, reuses the BE+1 BASE runs)")
    ap.add_argument("--prefix", default=None,
                    help="ADDED 2026-12-10: name prefix of the UTS_2 runs in place of u2f1b (e.g. u5o1b); results files get _<prefix>")
    ap.add_argument("--env", nargs="+", default=[], metavar="KEY=VALUE", help="ADDED 2026-12-10: extra environment for the runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="ADDED 2026-12-10: swap seeds in place of 51711-51720")
    a = ap.parse_args()
    global BE, PFX, SUFFIX, SEEDS, EXTRA
    if a.be == 2:
        BE, PFX, SUFFIX = 2, "u2f1bbe2", "_be2"
    if a.env or a.prefix:
        if not a.prefix or a.prefix.startswith("u2f1b"):
            ap.error("--env needs a new --prefix (not u2f1b...), so variant runs never mix with the finished ones")
        PFX, SUFFIX, EXTRA = a.prefix, "_" + a.prefix, dict(kv.split("=", 1) for kv in a.env)
    if a.seeds:
        SEEDS = list(a.seeds)
    if a.step == "setup":
        return setup(a.dry_run)
    if a.step == "check":
        return check(a.workers, a.dry_run)
    if a.step == "run":
        jobs = swap_jobs()
        assert len({j[1] for j in jobs}) == len(jobs) == 240
        return run_jobs(jobs, a.workers, a.dry_run)
    return results()


if __name__ == "__main__":
    sys.exit(main())

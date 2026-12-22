#!/usr/bin/env python
"""UTS_2 with the BE+1 floor on the stages of the UTS paper (user, 2026-12-09: "uts_2 be+1, then run the next simulations in the stages").

Method: UTS_2 = rl_move/cb12.py on cb11.py (best-scoring held rate, golden section, 50 % utilisation rule), plain score,
floor BE+1 (RL_BE_OFFSET=1; the Stage 0b sub-part, 10 seeds, favoured BE+1: 18.73 vs 18.08 for BE+0 and 18.14 for BE+2 Rs M per seed).
Same lineup as the CB-9 paper: UTS_2 + LUR + fixed lenders.  Same cells and runner structure as run_cb9_final.py.
FRESH seeds (checked unused 2026-12-09), one block per stage:
  1a  base-rate comparison: capital 25/50/100M x shock 0/0.71/0.82/1.37, 30 seeds 51201-51230          360 runs  u2f1a_...
  1c  lender entry and exit: 730 days, 50M, random entries / exits / shocks, 30 seeds 51301-51330        30 runs  u2f1c_...
  1d  robustness, common lineup (60 settings of utilbandit/uts_ceilgrid_common_points.csv), 6 seeds 51501-51506   360 runs  u2f1d_...
  1e  sensitivity of UTS_2's settings on the Stage 1 grid, 5 seeds 51601-51605, 6 conditions x 60 = 360 runs  u2f1e<k>_...
        k00 base (BE+1, golden, 50 % rule, 2-day blocks) | k01 floor BE+0 | k02 floor BE+2 | k03 no 50 % rule
        k04 bisection instead of golden | k05 decision every day (CB11_BLOCK=1)
  (1b, the policy-replacement swap test, needs common random numbers and the patched copy C:\\egt_cb9_polrep: not in this runner)
Results: rl_move/results/<name>/lender_summary.csv (Fin_RLMove = UTS_2). Finished runs are skipped.
  python run_uts2_final.py --dry-run
  python run_uts2_final.py --test                       (one run of each stage)
  python run_uts2_final.py --workers 30                 (all stages, 1,110 runs)
  python run_uts2_final.py --stages 1a 1c --workers 30
"""
from __future__ import annotations
import argparse, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import run_cb3_all_stages as m
import run_cb3_ceilgrid_common as cg

RL, ROOT = m.RL, m.ROOT
UTS2 = str(ROOT / "rl_move" / "cb12.py")
SEEDS = {"1a": list(range(51201, 51231)), "1c": list(range(51301, 51331)), "1d": list(range(51501, 51507)), "1e": list(range(51601, 51606))}
BASE_ENV = dict(RL_BE_OFFSET="1", CB11_SEARCH="golden", CB11_MIN_UTIL="0.5")
SENS = {"k00": {}, "k01": {"RL_BE_OFFSET": "0"}, "k02": {"RL_BE_OFFSET": "2"}, "k03": {"CB11_MIN_UTIL": "0"},
        "k04": {"CB11_SEARCH": "bisect"}, "k05": {"CB11_BLOCK": "1"}}
# ADDED 2026-12-10 (--sens new): sensitivity of the u5o version (strict 50% rule, min-util-5% floor fall, 15% opening with 20-day wait);
# one setting changed at a time. The floor offset is not here: the Stage 0b floor-offset rerun covers BE+0/1/2.
SENS_NEW = {"s00": {}, "s01": {"CB11_STRICT_UTIL": "0"}, "s02": {"CB11_STRICT_UTIL": "0", "CB11_MIN_UTIL": "0"},
            "s03": {"CB11_OPEN_RATE": "3"}, "s04": {"CB11_OPEN_ZERO_WAIT": "0"}, "s05": {"RL_BE_NOLOAN_FALL": "0"},
            "s06": {"RL_BE_FALL_UTIL": "0.10"}, "s07": {"CB10_RETRY": "0"}, "s08": {"CB11_BLOCK": "1"},
            "s09": {"CB11_SEARCH": "bisect"}}
SENS_LABEL = {"s00": "base", "s01": "50% rule not strict", "s02": "no 50% rule", "s03": "opening 3%", "s04": "no 20-day wait",
              "s05": "no floor fall", "s06": "floor fall below 10% util", "s07": "no 10% retry", "s08": "1-day blocks",
              "s09": "bisection search"}
# ADDED 2026-12-10 (--sens u5m): sensitivity of the u5m version (u5o + held rate judged on the 10-day mean utilisation, 5% tolerance):
# the u5o conditions plus the two new settings switched off one at a time and a longer smoothing window.
SENS_U5M = {**SENS_NEW, "s10": {"CB11_HELD_SMOOTH": "0"}, "s11": {"CB11_HELD_TOL": "0"}, "s12": {"CB11_HELD_SMOOTH": "20"}}
SENS_LABEL.update({"s10": "no smoothing (held rate on the 2-day reading)", "s11": "no tolerance (5% off)",
                   "s12": "20-day smoothing"})
STAGES = ["1a", "1c", "1d", "1e"]


def uts_cmd(cmd, name, cap, shock, days, seed):
    """cb12.py command: the basic arguments, then any extra arguments of the CB runner (everything after '--block 5')."""
    extra = cmd[cmd.index("--block") + 2:]
    return [sys.executable, "-B", UTS2, "--capital", str(cap), "--shock", str(shock), "--days", str(days), "--seed", str(seed), "--name", name] + extra


def grid(prefix, cells, seeds):
    out = []
    for seed in seeds:
        for cap in cells["caps"]:
            for shock in cells["shocks"]:
                name = f"{prefix}_c{cap}_sh{m.tok(shock)}_s{seed}"
                out.append((name, uts_cmd(m.base_cmd("x", name, cap, shock, 365, seed), name, cap, shock, 365, seed)))
    return out


def build(stages):
    jobs = []   # (stage, name, cmd, extra env)
    for st in stages:
        if st == "1a":
            jobs += [(st, n, c, {}) for n, c in grid("u2f1a", m.C1, SEEDS[st])]
        elif st == "1c":
            for seed in SEEDS[st]:
                n = f"u2f1c_s{seed}"
                jobs.append((st, n, uts_cmd(m.base_cmd("x", n, 50, 0, 730, seed) + ["--market", "1e"], n, 50, 0, 730, seed), {}))
        elif st == "1d":
            for n, c, p in cg.jobs_for(SEEDS[st], "x"):
                nn = n.replace("cbcg_", "u2f1d_", 1)
                cap, shock = c[c.index("--capital") + 1], c[c.index("--shock") + 1]
                seed = c[c.index("--seed") + 1]
                jobs.append((st, nn, uts_cmd(c, nn, cap, shock, 365, seed), {}))
        elif st == "1e":
            for k, extra in SENS.items():
                jobs += [(st, n, c, extra) for n, c in grid(f"u2f1e{k}", m.C1, SEEDS[st])]
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true", help="one run of each stage only")
    ap.add_argument("--strict", action="store_true",
                    help="ADDED 2026-12-10: strict 50%% rule (CB11_STRICT_UTIL=1); run names start u2s instead of u2f")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="ADDED 2026-12-10: use these seeds instead of the stage's own (e.g. --stages 1d --seeds 51501)")
    ap.add_argument("--prefix", default=None,
                    help="ADDED 2026-12-10: 3-letter run-name prefix in place of u2f (e.g. u2m), for a variant run with --env")
    ap.add_argument("--env", nargs="+", default=[], metavar="KEY=VALUE",
                    help="ADDED 2026-12-10: extra environment settings for every run (they override BASE_ENV)")
    ap.add_argument("--sens", choices=["old", "new", "u5m"], default="old",
                    help="ADDED 2026-12-10: stage 1e conditions; new = SENS_NEW (u5o version settings, condition codes s00-s09)")
    ap.add_argument("--only", nargs="+", default=None, metavar="TEXT",
                    help="ADDED 2026-12-10: keep only runs whose name contains one of these texts (e.g. --only n10t125highL0)")
    a = ap.parse_args()
    if a.sens == "new":
        SENS.clear(); SENS.update(SENS_NEW)
    elif a.sens == "u5m":
        SENS.clear(); SENS.update(SENS_U5M)
    if a.seeds:
        for st in a.stages:
            SEEDS[st] = list(a.seeds)
    jobs = build(a.stages)
    if a.strict:
        jobs = [(st, "u2s" + n[3:], [("u2s" + x[3:] if x == n else x) for x in cmd], {"CB11_STRICT_UTIL": "1", **e})
                for st, n, cmd, e in jobs]
    if a.env or a.prefix:
        if not a.prefix or len(a.prefix) != 3 or a.prefix in ("u2f", "u2s"):
            ap.error("--env needs a new 3-letter --prefix (not u2f or u2s), so variant runs never mix with the finished ones")
        extra = dict(kv.split("=", 1) for kv in a.env)
        # the stage-1e condition (in e) wins over --env, so a sensitivity condition can change a setting of the version
        jobs = [(st, a.prefix + n[3:], [(a.prefix + x[3:] if x == n else x) for x in cmd], {**extra, **e})
                for st, n, cmd, e in jobs]
    assert len({j[1] for j in jobs}) == len(jobs), "run names are not unique"
    if a.only:
        jobs = [j for j in jobs if any(t in j[1] for t in a.only)]
    if a.test:
        seen, keep = set(), []
        for j in jobs:
            if j[0] not in seen:
                seen.add(j[0]); keep.append(j)
        jobs = keep
    todo = [j for j in jobs if not (RL / j[1] / "lender_summary.csv").is_file()]
    by = {s: sum(1 for j in todo if j[0] == s) for s in a.stages}
    print(f"UTS_2 (BE+1) runs still to do: {len(todo)} of {len(jobs)}  " + "  ".join(f"{s}:{n}" for s, n in by.items()))
    if a.dry_run or not todo:
        for st, n, c, e in todo[:: max(1, len(todo) // 6)][:6]:
            print(f"  [{st}] {n} env {e or '-'}:", " ".join(c[3:]))
        return 0
    for _, n, _, _ in todo:                       # a stopped run leaves a folder without results: remove it so it can be rerun
        f = (RL / n).resolve()
        if f.exists() and f.parent == RL.resolve() and n.startswith(("u2f", "u2s", a.prefix or "u2f")) and not (f / "lender_summary.csv").is_file():
            shutil.rmtree(f)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("RL_BE_", "RL_NO_", "CB_", "CB4_", "CB5_", "CB6_", "CB7_", "CB8_", "CB9_", "CB10_", "CB11_",
                                                                      "RL_PREMIUM_", "PREM_", "SCR_"))}   # ADDED 2026-12-10: screener settings only via --env
    logs = RL / "u2f_logs"; logs.mkdir(parents=True, exist_ok=True)

    def go(job):
        _, n, cmd, extra = job
        env = {**clean, **BASE_ENV, **extra}
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
        if d.returncode:
            (logs / f"{n}.err.txt").write_text(d.stderr[-3000:], encoding="utf-8")
        return d.returncode, n, d.stderr[-300:]
    bad = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (code, n, err) in enumerate(pool.map(go, todo), 1):
            if code:
                bad += 1
                print(f"FAILED {n}: {err}")
            elif i % 20 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}; run the same command again to retry")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

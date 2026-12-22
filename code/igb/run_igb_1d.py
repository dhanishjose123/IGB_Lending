#!/usr/bin/env python
"""IGB (rl_move/cb14.py) on the Stage 1d robustness grid (user 2026-12-11: "run this IGB using BE+1 on the robustness grid for 10 seeds").

Same 60 cells, market settings and lineup (LUR + fixed lenders 3, 5, 7, 10, 14, 20, 29 %) as SRS's 1d (run_uts2_final.py --stages 1d,
cells from run_cb3_ceilgrid_common.jobs_for); only the learner is IGB:
  rate choice  trained table rl_move/results/igb_t1_table.json, frozen (CB14_LEARN=0, CB14_EPSILON=0): the bounds work as trained
  floor        BE+1 (RL_BE_OFFSET=1, CB14_FLOOR=fixed).  While the floor is above IGB's lower bound IGB lends at the floor and the
               bounds are kept (readings there are not judged); when it falls below the lower bound IGB goes back to its bounds.
Seeds 59301-59310 = the SRS (u5m) 1d seeds (user: "use seeds of SRS"; planned reuse, so each IGB run pairs with u5m1d_<cell>_s<seed>)
= 600 runs, names igb1d_<cell>_s<seed>.  Finished runs are skipped.
  python -B run_igb_1d.py --dry-run
  python -B run_igb_1d.py --workers 30
  python -B run_igb_1d.py --summary          (IGB vs LUR and the best fixed lender of each run; SRS u5m1d paired by cell and seed)
Default variant 'fall' (user 2026-12-11: "use SRS floor fall rule"): RL_BE_NOLOAN_FALL=0.5, RL_BE_FALL_UTIL=0.05 as in SRS u5m, runs
igbf1d_*; --variant nofall = the first run (igb1d_*, floor never fell: in heavy-loss cells the breakeven froze and IGB sat at the floor).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_cb3_ceilgrid_common as cg

ROOT = Path(__file__).resolve().parent
RL = ROOT / "rl_move"
RES = RL / "results"
IGB = str(RL / "cb14.py")
SEEDS = range(59301, 59311)     # user 2026-12-11: "use seeds of SRS" = SRS u5m 1d seeds; a planned reuse so every run pairs with u5m1d
ENV = dict(CB14_SOURCE=str(RES / "igb_t1_table.json"), CB14_LEARN="0", CB14_EPSILON="0", CB14_FLOOR="fixed", RL_BE_OFFSET="1")
# variants (user 2026-12-11): 'nofall' = first run (prefix igb1d); 'fall' = SRS's floor-fall rule (u5m VERSION: the floor's breakeven
# falls 0.5 per 2 days while utilisation is below 5 %), prefix igbf1d
VARIANTS = {"nofall": ("igb1d", {}), "fall": ("igbf1d", dict(RL_BE_NOLOAN_FALL="0.5", RL_BE_FALL_UTIL="0.05")),
            # user 2026-12-11: "let breakeven fall by 0.2, let decisions be every 2 days"
            "fall02b2": ("igbg1d", dict(RL_BE_NOLOAN_FALL="0.2", RL_BE_FALL_UTIL="0.05", CB11_BLOCK="2"))}
PREFIX = "igbf1d"


def jobs():
    out = []
    for n, c, p in cg.jobs_for(list(SEEDS), "x"):
        name = n.replace("cbcg_", f"{PREFIX}_", 1)
        cap, shock, seed = (c[c.index(k) + 1] for k in ("--capital", "--shock", "--seed"))
        extra = c[c.index("--block") + 2:]
        out.append((name, p["cell"] + p["level"] + "L" + p["loss"], [sys.executable, "-B", IGB, "--capital", cap, "--shock", shock,
                                                                    "--days", "365", "--seed", seed, "--name", name] + extra))
    return out


def lenders(folder):
    rows = {r["financier"]: float(r["capital_change"]) / 1e6 for r in csv.DictReader(open(folder / "lender_summary.csv", encoding="utf-8"))}
    fixed = {k: v for k, v in rows.items() if k.endswith("pct")}
    return rows["Fin_RLMove"], rows.get("Fin_SimpleUtil"), max(fixed.values()) if fixed else None


def summary():
    def collect(prefix):
        out = []
        for f in RES.glob(f"{prefix}_*"):
            if (f / "lender_summary.csv").is_file() and int(f.name.rsplit("_s", 1)[1]) in SEEDS:
                me, lur, best = lenders(f)
                out.append(dict(run=f.name, seed=f.name.rsplit("_s", 1)[1], me=me, lur=lur, best=best))
        return out
    for label, prefix in ((f"IGB (BE+1, {PREFIX})", PREFIX), ("SRS u5m", "u5m1d")):
        rows = collect(prefix)
        if not rows:
            print(f"{label}: no finished runs"); continue
        seeds = defaultdict(lambda: [0., 0., 0.])
        for r in rows:
            s = seeds[r["seed"]]
            s[0] += r["me"]; s[1] += r["lur"] or 0; s[2] += r["best"] or 0
        n = len(seeds)
        me, lur, best = (sum(v[i] for v in seeds.values()) / n for i in range(3))
        beat_lur = sum(1 for r in rows if r["lur"] is not None and r["me"] > r["lur"])
        beat_best = sum(1 for r in rows if r["best"] is not None and r["me"] > r["best"])
        loss = sum(1 for r in rows if r["me"] < 0)
        print(f"{label}: {len(rows)} runs, {n} seeds")
        print(f"  per seed (60 cells): learner {me:.2f}M, LUR {lur:.2f}M, best fixed per run {best:.2f}M")
        print(f"  runs above LUR {beat_lur}/{len(rows)}, above the best fixed lender {beat_best}/{len(rows)}, runs losing money {loss}")
    # paired: same cell and seed (run name after the prefix)
    igb = {r["run"].split("_", 1)[1]: r for r in collect(PREFIX)}
    srs = {r["run"].split("_", 1)[1]: r for r in collect("u5m1d") if int(r["seed"]) in SEEDS}
    common = sorted(set(igb) & set(srs))
    if common:
        d = [igb[k]["me"] - srs[k]["me"] for k in common]
        per_seed = defaultdict(float)
        for k, v in zip(common, d):
            per_seed[k.rsplit("_s", 1)[1]] += v
        ps = list(per_seed.values())
        m = sum(ps) / len(ps)
        sd = (sum((x - m) ** 2 for x in ps) / (len(ps) - 1)) ** .5 if len(ps) > 1 else 0.
        print(f"PAIRED IGB - SRS: {len(common)} runs, {len(ps)} seeds; per seed {m:+.2f}M (sd {sd:.2f}), IGB higher in "
              f"{sum(1 for x in ps if x > 0)}/{len(ps)} seeds and {sum(1 for x in d if x > 0)}/{len(d)} runs")
    out = RES / f"{PREFIX}_summary.csv"
    rows = collect(PREFIX)
    for r in rows:
        k = r["run"].split("_", 1)[1]
        r["srs"] = srs[k]["me"] if k in srs else ""
    if rows:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"per run: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--variant", choices=list(VARIANTS), default="fall",
                    help="fall (default) = SRS's floor-fall rule, runs igbf1d_*; nofall = the first run, igb1d_*")
    a = ap.parse_args()
    global PREFIX
    PREFIX = VARIANTS[a.variant][0]
    ENV.update(VARIANTS[a.variant][1])
    if a.summary:
        return summary()
    if not Path(ENV["CB14_SOURCE"]).is_file():
        sys.exit(f"trained table missing: {ENV['CB14_SOURCE']}")
    js = jobs()
    assert len({j[0] for j in js}) == len(js) == 600, len(js)
    todo = [j for j in js if not (RES / j[0] / "lender_summary.csv").is_file()]
    print(f"IGB 1d runs still to do: {len(todo)} of {len(js)}")
    if a.dry_run:
        for name, cell, cmd in todo[:: max(1, len(todo) // 4)][:4]:
            print(f"  {name}: {' '.join(cmd[2:])}")
        return
    for name, _, _ in todo:                         # a stopped run leaves a folder without results
        f = RES / name
        if f.exists():
            shutil.rmtree(f)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("RL_BE_", "RL_NO_", "CB_", "CB10_", "CB11_", "CB14_"))}
    logs = RL / "igb1d_logs"
    logs.mkdir(exist_ok=True)

    def go(job):
        name, _, cmd = job
        d = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**clean, **ENV})
        if d.returncode:
            (logs / f"{name}.err.txt").write_text(d.stderr[-3000:], encoding="utf-8")
        return d.returncode, name
    bad = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for i, (code, name) in enumerate(pool.map(go, todo), 1):
            if code:
                bad += 1
                print(f"FAILED {name} (log in {logs})", flush=True)
            elif i % 30 == 0:
                print(f"{i}/{len(todo)} done", flush=True)
    print(f"finished; failed {bad}; run the same command again to retry, then --summary")


if __name__ == "__main__":
    main()

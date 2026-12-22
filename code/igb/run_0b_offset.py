#!/usr/bin/env python
"""Score and breakeven-floor offset on the MAIN cells (user 2026-12-20: "I will redo the test on 25, 50, 100").

SRS with the plain score r*u (cb12.py) or the margin score (r - B)*u (cb13.py), floor BE+0, +1 or +2, in the nine cells with losses:
capital 25, 50, 100M x shock factor 0.71, 0.82, 1.37.  New seeds 67001 onwards.  Settings of SRS as in run_u5m.py.
10 seeds = 540 runs (default); 30 seeds = 1,620 runs.  Run names u5m0bO_<plain|margin>_be<k>_c<cap>_sh<shock>_s<seed>.

    python -B run_0b_offset.py --dry-run
    python -B run_0b_offset.py --workers 30                (--seeds 30 for 30 seeds; finished runs are skipped)
    python -B run_0b_offset.py --report
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import run_u5m as u

CAPS, SHOCKS, FIRST = (25, 50, 100), (0.71, 0.82, 1.37), 67001
SCORES = (("plain", "cb12.py"), ("margin", "cb13.py"))
OUT = u.ROOT / "stage_results" / "stage0b_offset"


def jobs(n):
    return [(f"u5m0bO_{score}_be{be}_c{cap}_sh{sh}_s{seed}", script, cap, sh, seed, {**u.VERSION, "RL_BE_OFFSET": str(be)})
            for seed in range(FIRST, FIRST + n) for cap in CAPS for sh in SHOCKS for score, script in SCORES for be in (0, 1, 2)]


def report(n):
    rows, missing = [], 0
    for name, _, cap, sh, seed, env in jobs(n):
        f = u.RES / name / "lender_summary.csv"
        if not f.is_file():
            missing += 1
            continue
        s = pd.read_csv(f).set_index("financier")
        profit = (s.final_capital - s.initial_capital) / 1e6
        rows.append(dict(score=name.split("_")[1], be=int(env["RL_BE_OFFSET"]), capital=cap, shock=sh, seed=seed,
                         profit=profit["Fin_RLMove"]))
    if not rows:
        print("no finished runs")
        return
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_run.csv", index=False)
    per = d.pivot_table(index="seed", columns=["score", "be"], values="profit", aggfunc="sum")
    count = d.groupby("seed").size()
    per = per[count.reindex(per.index) == len(CAPS) * len(SHOCKS) * 6]       # complete seeds only
    lines = [f"{len(rows)} runs ({missing} missing); complete seeds {len(per)}", "",
             "total profit per seed over the nine cells, Rs M (mean, sd); loss runs"]
    for score, _ in SCORES:
        for be in (0, 1, 2):
            x = d[(d.score == score) & (d.be == be)]
            by = x.groupby("shock").profit.sum() / x.seed.nunique()
            lines.append(f"  {score:6} BE+{be}: {per[(score, be)].mean():7.2f} ({per[(score, be)].std():.2f}); loss runs {(x.profit < 0).sum()}/{len(x)}; "
                         + ", ".join(f"shock {k} {v:.2f}" for k, v in by.items()))
    if len(per) > 1:
        rng = np.random.default_rng(1)

        def line(label, x, base):
            boot = x.to_numpy()[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = wilcoxon(x).pvalue if (x != 0).any() else 1.0
            return f"  {label}: {x.mean():+.3f} ({100 * x.mean() / base:+.1f} %), 95 % interval {lo:+.3f} to {hi:+.3f}, higher in {(x > 0).sum()}/{len(x)}, p {p:.3f}"

        lines += ["", "paired differences by seed"]
        for be in (0, 1, 2):
            lines.append(line(f"plain minus margin, BE+{be}", per[("plain", be)] - per[("margin", be)], per[("margin", be)].mean()))
        for be in (0, 2):
            lines.append(line(f"plain BE+1 minus BE+{be}", per[("plain", 1)] - per[("plain", be)], per[("plain", be)].mean()))
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    failed = 0
    if not a.report:
        u.stage0b_jobs = lambda step: jobs(a.seeds)          # same runner as the earlier offset test
        failed = u.run_stage0b("0bO", a.workers, a.dry_run)
    if not a.dry_run:
        report(a.seeds)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())

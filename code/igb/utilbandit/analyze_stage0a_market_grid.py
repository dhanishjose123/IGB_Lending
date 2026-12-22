"""Analysis of the Stage 0a market grid (run_stage0a_market_grid.ps1: SimpleUtil + 10 fixed lenders 3-30%, no step rule), written 2026-12-03.  Read-only.
Reads <folder>\\results.csv (default C:\\egt_market_grid).  For every cell (capital, shock, margin, default share, threshold), mean over seeds:
  u(r)  = utilisation of the fixed lender at rate r,   B(r) = default amount / initial capital / u(r)  (loss per unit of lent capital, % a year),
  max APR = the highest tested rate whose utilisation is still >= 5%   (rates where utilisation is ~0 are not used),
  breakeven at the max APR = B(max APR),  headroom = max APR - B,  feasible = headroom > 0,
  margin ceiling = (margin - threshold) x 365 / 30   (average tenor 30 days),  system utilisation = mean 'Overall average utilization'.
Figure market_grid_ribbon.png (one per threshold): rows = margin, columns = capital (system utilisation in the title); x = default share; coloured lines = breakeven at the max APR for each shock level;
black line = max APR (mean over shocks); dashed = margin ceiling; red crosses = infeasible cells (breakeven >= max APR).
Outputs in stage_results\\market_grid\\: market_grid_cells.csv, market_grid_by_factor.csv, market_grid_ribbon_t<threshold>.png.
Usage: python utilbandit\\analyze_stage0a_market_grid.py [folder]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\egt_market_grid") / "results.csv"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "stage_results" / "market_grid"; OUT.mkdir(parents=True, exist_ok=True)
D = 30.0
RATES = list(range(3, 31, 3))
r = pd.read_csv(SRC)
cell = ["capital", "shock", "margin_pct", "default_share_pct", "threshold_pct"]
rows = []
for k, t in r.groupby(cell):
    cap = k[0] * 1e6
    util = {x: t[f"{x}pct_util_pct"].mean() for x in RATES}
    lam = {x: t[f"{x}pct_default_amount"].mean() / cap for x in RATES}
    live = [x for x in RATES if util[x] >= 5]
    if not live:
        continue
    top = max(live); B = lam[top] / (util[top] / 100) * 100
    rows.append(dict(zip(cell, k), max_apr=top, util_at_max=round(util[top], 1), breakeven_at_max=round(B, 2), headroom=round(top - B, 2), feasible=bool(top > B),
                     margin_ceiling=round((k[2] - k[4]) * 365 / D, 1), system_util=round(t.system_util_pct.mean(), 1), seeds=t.seed.nunique()))
res = pd.DataFrame(rows); res.to_csv(OUT / "market_grid_cells.csv", index=False)
fac = []
for f in ["capital", "shock", "margin_pct", "default_share_pct", "threshold_pct"]:
    for v, t in res.groupby(f):
        fac.append(dict(factor=f, value=v, cells=len(t), infeasible=int((~t.feasible).sum()), mean_headroom=round(t.headroom.mean(), 2), mean_system_util=round(t.system_util.mean(), 1), mean_max_apr=round(t.max_apr.mean(), 1)))
pd.DataFrame(fac).to_csv(OUT / "market_grid_by_factor.csv", index=False)
print(f"{len(res)} cells, {int((~res.feasible).sum())} infeasible"); print(pd.DataFrame(fac).to_string(index=False))

# ---- utilisation against APR: which rates are possible at each utilisation level, by capital and margin (shock and default share barely move utilisation, so they are averaged) ----
def rate_at(curve, level):
    """highest APR (linear interpolation on the 3-point grid) at which the utilisation is still >= level; 0 if even 3% is below it"""
    xs = np.array(RATES, float); ys = np.array([curve[x] for x in RATES])
    if ys[0] < level: return 0.0
    for a in range(len(xs) - 1):
        if ys[a] >= level > ys[a + 1]:
            return float(xs[a] + (ys[a] - level) / (ys[a] - ys[a + 1]) * (xs[a + 1] - xs[a]))
    return float(xs[-1])
curves, lvl = {}, []
for k, t in r.groupby(["capital", "margin_pct", "threshold_pct"]):
    c = {x: t[f"{x}pct_util_pct"].mean() for x in RATES}; curves[k] = c
    lvl.append(dict(capital=k[0], margin_pct=k[1], threshold_pct=k[2], system_util=round(t.system_util_pct.mean(), 1), apr_util90=round(rate_at(c, 90), 1), apr_util50=round(rate_at(c, 50), 1),
                    apr_util5=round(rate_at(c, 5), 1), margin_ceiling=round((k[1] - k[2]) * 365 / D, 1)))
pd.DataFrame(lvl).to_csv(OUT / "util_levels_by_capital_margin.csv", index=False)
print(pd.DataFrame(lvl).to_string(index=False))
mcols = dict(zip(sorted(r.margin_pct.unique()), ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
for th in sorted(r.threshold_pct.unique()):
    caps = sorted(r.capital.unique())
    fig, axes = plt.subplots(1, len(caps), figsize=(2.7 * len(caps) + 1, 3.6), sharey=True, squeeze=False)
    for j, c in enumerate(caps):
        ax = axes[0, j]
        for m in sorted(r.margin_pct.unique()):
            cv = curves.get((c, m, th))
            if cv is None: continue
            ax.plot(RATES, [cv[x] for x in RATES], "-o", ms=3, lw=1.6, color=mcols[m], label=f"margin {m:g}%")
            z = rate_at(cv, 5); ax.plot([z], [5], "v", color=mcols[m], ms=8, mec="k")
            ax.axvline((m - th) * 365 / D, color=mcols[m], ls=":", lw=1)
        su = r[(r.capital == c) & (r.threshold_pct == th)].system_util_pct.mean()
        ax.set_title(f"Rs. {c}M (system util {su:.0f}%)", fontsize=8); ax.set_xlabel("APR (%)", fontsize=8); ax.set_xlim(0, 31); ax.tick_params(labelsize=7); ax.grid(alpha=0.2)
        if j == 0: ax.set_ylabel("utilisation of a fixed-rate lender (%)", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.suptitle(f"Utilisation against APR: triangles mark where utilisation falls to 5% (about zero), dotted lines the margin ceiling (m - t) x 365/30.  Threshold {th:g}%", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92)); p = OUT / f"util_vs_apr_t{str(th).replace('.', 'p')}.png"; fig.savefig(p, dpi=150); plt.close(fig); print(p)

cols = dict(zip(sorted(res["shock"].unique()), ["#2ca02c", "#17becf", "#bcbd22", "#ff7f0e", "#d62728", "#7b1fa2", "#8c564b"]))
for th, tt in res.groupby("threshold_pct"):
    caps = sorted(tt.capital.unique()); mgs = sorted(tt.margin_pct.unique())
    fig, axes = plt.subplots(len(mgs), len(caps), figsize=(2.6 * len(caps) + 1, 2.6 * len(mgs) + 1), sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(mgs):
        for j, c in enumerate(caps):
            ax = axes[i, j]; t = tt[(tt.capital == c) & (tt.margin_pct == m)]
            if t.empty:
                continue
            top = t.groupby("default_share_pct").max_apr.mean()
            ax.fill_between(top.index, 0, top.values, color="#d9efd9", alpha=0.6, lw=0)
            ax.plot(top.index, top.values, "k-", lw=2)
            ax.axhline((m - th) * 365 / D, color="grey", ls="--", lw=1)
            for s, ts in t.groupby("shock"):
                ts = ts.sort_values("default_share_pct"); ax.plot(ts.default_share_pct, ts.breakeven_at_max, "-o", ms=3, lw=1.2, color=cols[s], label=f"shock {s:g}")
                bad = ts[~ts.feasible]; ax.plot(bad.default_share_pct, bad.breakeven_at_max, "x", color="red", ms=8, mew=2)
            ax.set_title(f"Rs. {c}M  (system util {t.system_util.mean():.0f}%)" if i == 0 else "", fontsize=8)
            if j == 0: ax.set_ylabel(f"margin {m}%\nAPR (% a year)", fontsize=8)
            if i == len(mgs) - 1: ax.set_xlabel("default share (%)", fontsize=8)
            ax.tick_params(labelsize=7); ax.grid(alpha=0.2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.suptitle(f"Breakeven (coloured, by shock) against the highest APR that still wins loans (black; green = feasible zone); dashed = margin ceiling; red x = infeasible.  Threshold {th:g}%", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); p = OUT / f"market_grid_ribbon_t{str(th).replace('.', 'p')}.png"; fig.savefig(p, dpi=150); plt.close(fig); print(p)

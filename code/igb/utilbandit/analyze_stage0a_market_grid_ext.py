"""Stage 0a: how the market parameters change system utilisation, breakeven and the best APR levels, written 2026-12-06 (user: examine system utilisation, breakeven, best APR etc.; ONE seed).  Read-only.
python utilbandit\\analyze_stage0a_market_grid_ext.py [folder]      (default C:\\egt_market_response, from run_stage0a_market_grid_ext.ps1: one factor changed at a time around the base case, seed 789)
For every run (SimpleUtil + 10 fixed lenders 3..30%, no step rule):
  system_util   = 'Overall average utilization' of the market,
  max_apr       = highest tested fixed rate whose utilisation is still >= 5%   (above it nobody borrows),
  breakeven(r)  = default amount / initial capital / utilisation(r)  (loss per unit of lent capital, % a year);  breakeven_at_max = breakeven(max_apr),  headroom = max_apr - breakeven_at_max,
  best_apr      = the tested fixed rate with the highest net profit,  best_profit (Rs M),  util_at_best, breakeven_at_best, margin over breakeven = best_apr - breakeven_at_best.
For each factor only the runs in which every OTHER factor (capital and shock excepted) is at its base value are used, so the line shows that factor alone.
Outputs in stage_results\\market_grid\\: ext_by_factor.csv (per factor value: all capitals and by capital), ext_cells.csv (one row per run), ext_by_factor.png (rows: system utilisation, breakeven at the best APR, best APR; one panel per factor, one line per capital)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\egt_market_response") / "results.csv"
OUT = Path(__file__).resolve().parent.parent / "stage_results" / "market_grid"; OUT.mkdir(parents=True, exist_ok=True)
RATES = list(range(3, 31, 3))
r = pd.read_csv(SRC)
for c_ in ("tenor", "lot", "interval", "risk", "curve"):
    r[c_] = r[c_].astype(str)
FACT = ["tenor", "lot", "threshold_pct", "margin_pct", "default_share_pct", "wholesalers", "interval", "risk", "curve"]
BASE = {"tenor": "15-45", "lot": "250000-750000", "threshold_pct": 1, "margin_pct": 3, "default_share_pct": 3, "wholesalers": 50, "interval": "1-2", "risk": "het", "curve": "12.1062"}
NAMES = {"tenor": "tenor (days)", "lot": "loan size (Rs)", "threshold_pct": "acceptance threshold (%)", "margin_pct": "wholesaler margin (%)",
         "default_share_pct": "mean default share (%)", "wholesalers": "number of wholesalers", "interval": "request interval (days)", "risk": "risk distribution", "curve": "risk-curve curvature"}


def measures(row):
    cap = row["capital"] * 1e6
    util = {x: row[f"{x}pct_util_pct"] for x in RATES}
    live = [x for x in RATES if util[x] >= 5]
    be = lambda x: row[f"{x}pct_default_amount"] / cap / (util[x] / 100) * 100 if util[x] > 0 else float("nan")
    prof = {x: row[f"{x}pct_profit"] for x in RATES}
    best = max(RATES, key=lambda x: prof[x])
    top = max(live) if live else float("nan")
    return pd.Series(dict(system_util=row["system_util_pct"], max_apr=top, breakeven_at_max=be(top) if live else float("nan"),
                          headroom=top - be(top) if live else float("nan"), best_apr=best, best_profit_M=prof[best] / 1e6, util_at_best=util[best],
                          breakeven_at_best=be(best), margin_over_breakeven=best - be(best)))


m = r.apply(measures, axis=1)
r = pd.concat([r[["capital", "shock", "seed"] + FACT], m], axis=1)
r.to_csv(OUT / "ext_cells.csv", index=False)
VAL = ["system_util", "max_apr", "breakeven_at_max", "headroom", "best_apr", "best_profit_M", "util_at_best", "breakeven_at_best", "margin_over_breakeven"]


def others_at_base(f):
    return pd.Series([all(row[o] == BASE[o] for o in FACT if o != f) for _, row in r.iterrows()], index=r.index)


def key(x):
    return [float(p) for p in str(x).replace("-", ",").split(",")]


rows = []
for f in FACT:
    for v, t in r[others_at_base(f)].groupby(f):
        rows.append({"factor": f, "value": v, "runs": len(t), "capital": "all", **t[VAL].mean().round(2).to_dict()})
        for c, tc in t.groupby("capital"):
            rows.append({"factor": f, "value": v, "runs": len(tc), "capital": f"{int(c)}M", **tc[VAL].mean().round(2).to_dict()})
tab = pd.DataFrame(rows); tab.to_csv(OUT / "ext_by_factor.csv", index=False)
print(tab[tab.capital == "all"].drop(columns="capital").to_string(index=False))

PANELS = [("system_util", "system utilisation (%)"), ("breakeven_at_best", "breakeven at the best APR (%)"), ("best_apr", "best fixed APR (%)")]
fig, axes = plt.subplots(len(PANELS), len(FACT), figsize=(3.0 * len(FACT), 2.8 * len(PANELS)), squeeze=False)
for j, f in enumerate(FACT):
    sub = r[others_at_base(f)]
    order = sorted(sub[f].unique(), key=key)
    for i, (col, lab) in enumerate(PANELS):
        ax = axes[i, j]
        for c, tc in sub.groupby("capital"):
            ax.plot(range(len(order)), tc.groupby(f)[col].mean().reindex(order).values, "-o", ms=4, label=f"{int(c)}M")
        ax.set_xticks(range(len(order))); ax.set_xticklabels([str(x) for x in order], fontsize=7, rotation=20); ax.tick_params(labelsize=7); ax.grid(alpha=0.2)
        if i == 0: ax.set_title(NAMES[f], fontsize=8)
        if j == 0: ax.set_ylabel(lab, fontsize=8)
axes[0, 0].legend(title="capital", fontsize=7, title_fontsize=7)
fig.tight_layout(); p = OUT / "ext_by_factor.png"; fig.savefig(p, dpi=150); plt.close(fig); print(p)


# ---- step 2: how system utilisation moves best APR and breakeven (all runs; the parameters act on these through utilisation) ----
import numpy as np
cols = [("best_apr", "best fixed APR (%)"), ("breakeven_at_best", "breakeven at the best APR (%)"), ("max_apr", "max APR (%)"), ("headroom", "headroom (%)")]
res = []
for col, lab in cols:
    d = r[["system_util", col]].dropna()
    if len(d) > 2:
        slope, icpt = np.polyfit(d.system_util, d[col], 1)
        res.append({"outcome": col, "runs": len(d), "slope_per_util_point": round(slope, 3), "intercept": round(icpt, 2), "spearman": round(d.system_util.rank().corr(d[col].rank()), 3)})
pd.DataFrame(res).to_csv(OUT / "ext_util_effect.csv", index=False); print(pd.DataFrame(res).to_string(index=False))
rows = []
for f in FACT:
    sub = r[others_at_base(f)]; g = sub.groupby(f)[["system_util", "best_apr", "breakeven_at_best"]].mean()
    b = g.loc[BASE[f]] if BASE[f] in g.index else None
    if b is None: continue
    for v, x in g.iterrows():
        du = x.system_util - b.system_util
        rows.append({"factor": f, "value": v, "util": round(x.system_util, 1), "d_util": round(du, 1), "d_best_apr": round(x.best_apr - b.best_apr, 2), "d_breakeven": round(x.breakeven_at_best - b.breakeven_at_best, 2),
                     "d_best_apr_per_util_point": round((x.best_apr - b.best_apr) / du, 3) if abs(du) > 0.5 else None, "d_breakeven_per_util_point": round((x.breakeven_at_best - b.breakeven_at_best) / du, 3) if abs(du) > 0.5 else None})
pd.DataFrame(rows).to_csv(OUT / "ext_param_to_util.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (col, lab) in zip(axes, [("best_apr", "best fixed APR (%)"), ("breakeven_at_best", "breakeven at the best APR (%)"), ("headroom", "headroom (%)")]):
    for f in FACT:
        s = r[~others_at_base(f) | (r[f] == BASE[f])] if False else r[others_at_base(f) & (r[f] != BASE[f])]
        ax.scatter(s.system_util, s[col], s=12, label=NAMES[f])
    ax.scatter(r[[all(row[o] == BASE[o] for o in FACT) for _, row in r.iterrows()]].system_util, r[[all(row[o] == BASE[o] for o in FACT) for _, row in r.iterrows()]][col], s=22, c="k", marker="x", label="base case")
    ax.set_xlabel("system utilisation (%)", fontsize=8); ax.set_ylabel(lab, fontsize=8); ax.grid(alpha=0.2); ax.tick_params(labelsize=7)
axes[0].legend(fontsize=6, ncol=2)
fig.tight_layout(); p = OUT / "ext_util_effect.png"; fig.savefig(p, dpi=150); plt.close(fig); print(p)
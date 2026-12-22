"""Stage 0a demand-dial check, analysis (read-only), 2026-12-07.  python utilbandit\\analyze_stage0a_demand.py [folder = C:\\egt_demand]
One setting changes at a time from the base market (margin 10 %, tenor 15-45, capital 25M, 50 wholesalers, loans 250-750k, interval 1-2): interval, wholesalers, loan size, capital, tenor.
Per cell (mean over seeds): demand load = wholesalers x mean loan x mean tenor / mean interval / (capital x lenders able to lend), able = fixed rates <= ceiling (margin - threshold) x 365 / tenor, plus the
SimpleUtil lender; system utilisation; best fixed APR; best fixed profit.  If all five settings act only through the load, utilisation plotted against load falls on one curve."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\egt_demand") / "results.csv"
pts = pd.read_csv(ROOT / "utilbandit" / "stage0a_demand_points.csv")
r = pd.read_csv(SRC)
RATES = sorted(int(m.group(1)) for c in r.columns if (m := re.fullmatch(r"(\d+)pct_util_pct", c)))
mean_of = lambda s: sum(float(x) for x in str(s).replace("-", ",").split(",")[:2]) / 2
r["tenor_mean"] = r.tenor.map(mean_of); r["lot_k"] = r.lot.map(mean_of) / 1000; r["interval_mean"] = r.interval.map(mean_of)
r["ceiling"] = (r.margin_pct - r.threshold_pct) * 365 / r.tenor_mean
r["able"] = [sum(1 for x in RATES if x <= c) + 1 for c in r.ceiling]
r["demand_M"] = r.wholesalers * r.lot_k / 1000 * r.tenor_mean / r.interval_mean
r["load"] = r.demand_M / (r.capital * r.able)
r["best_apr"] = [max(RATES, key=lambda x: (row[f"{x}pct_profit"], -x)) for _, row in r.iterrows()]
r["best_profit_M"] = [max(row[f"{x}pct_profit"] for x in RATES) / 1e6 for _, row in r.iterrows()]
key = ["capital", "tenor", "wholesalers", "lot", "interval", "shock"]
pk = pts.rename(columns={"count": "wholesalers"}).astype({"capital": float, "shock": float}); r2 = r.astype({"capital": float, "shock": float})
r2 = r2.merge(pk[key + ["arm"]].drop_duplicates(), on=key, how="left")
g = r2.groupby(["arm"] + key).agg(runs=("seed", "count"), demand_M=("demand_M", "mean"), ceiling=("ceiling", "mean"), able=("able", "mean"), load=("load", "mean"),
                                  util=("system_util_pct", "mean"), util_sd=("system_util_pct", "std"), best_apr=("best_apr", "mean"), best_profit_M=("best_profit_M", "mean")).round(2)
print(g.sort_values(["arm", "load"]).to_string())
g.to_csv(SRC.parent / "demand_summary.csv")
print(f"Spearman(load, utilisation) over all cells: {r2.load.rank().corr(r2.system_util_pct.rank()):.2f} ({len(r2)} runs)")
ex = r2[r2.arm != "tenor"]
print(f"... without the tenor arm (same ceiling in every cell): {ex.load.rank().corr(ex.system_util_pct.rank()):.2f}")
cb = r2[r2.arm == "combination"]
if len(cb) > 2:
    print(f"combination cells only (four settings change together, same lenders): Spearman(load, utilisation) = {cb.load.rank().corr(cb.system_util_pct.rank()):.2f} ({len(cb)} runs); "
          f"utilisation range {cb.system_util_pct.min():.1f} to {cb.system_util_pct.max():.1f} % over loads {cb.load.min():.2f} to {cb.load.max():.2f}")
# ---- best APR against utilisation (user 2026-12-07) ----
sw = r2[r2.arm.isin(["sweep", "capital", "base"])]
for sh, d in sw.groupby("shock"):
    c = d.groupby("capital").agg(util=("system_util_pct", "mean"), best_apr=("best_apr", "mean"), best_profit_M=("best_profit_M", "mean"))
    print(f"capital sweep, shock {sh}: Spearman(utilisation, best APR) = {c.util.rank().corr(c.best_apr.rank()):.2f}"); print(c.round(1).to_string())
fig2, ax2 = plt.subplots(figsize=(6, 4))
for sh, d in sw.groupby("shock"):
    c = d.groupby("capital").agg(util=("system_util_pct", "mean"), best_apr=("best_apr", "mean")).sort_values("util"); ax2.plot(c.util, c.best_apr, "o-", label=f"shock {sh}")
ax2.set_xlabel("system utilisation (%)"); ax2.set_ylabel("best fixed APR (%)"); ax2.legend(fontsize=8); ax2.grid(alpha=0.2); fig2.tight_layout(); fig2.savefig(SRC.parent / "best_apr_vs_util.png", dpi=150)
pool = r2[r2.tenor == "15-45"]       # same ceiling in every cell: demand is the only thing that moves utilisation
for sh, d in pool.groupby("shock"):
    c = d.groupby(["capital", "wholesalers", "lot", "interval"]).agg(util=("system_util_pct", "mean"), best_apr=("best_apr", "mean"))
    print(f"all demand cells at tenor 15-45, shock {sh}: Spearman(utilisation, best APR) = {c.util.rank().corr(c.best_apr.rank()):.2f} ({len(c)} cells)")
fig3, ax3 = plt.subplots(figsize=(6, 4))
for arm, d in pool.groupby("arm"):
    c = d.groupby(["capital", "wholesalers", "lot", "interval", "shock"]).agg(util=("system_util_pct", "mean"), best_apr=("best_apr", "mean")).reset_index(); ax3.scatter(c.util, c.best_apr, label=arm, s=26)
ax3.set_xlabel("system utilisation (%)"); ax3.set_ylabel("best fixed APR (%)"); ax3.legend(fontsize=7); ax3.grid(alpha=0.2); fig3.tight_layout(); fig3.savefig(SRC.parent / "best_apr_vs_util_all_cells.png", dpi=150)
fig, ax = plt.subplots(figsize=(6, 4))
for arm, d in r2.groupby("arm"):
    d = d.groupby(["capital", "tenor", "wholesalers", "lot", "interval"]).agg(load=("load", "mean"), util=("system_util_pct", "mean")).reset_index()
    ax.scatter(d.load, d.util, label=arm, s=28)
ax.set_xscale("log"); ax.set_xlabel("demand load"); ax.set_ylabel("system utilisation (%)"); ax.legend(fontsize=7); ax.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(SRC.parent / "demand_vs_load.png", dpi=150)
print("written", SRC.parent / "demand_summary.csv", SRC.parent / "demand_vs_load.png")

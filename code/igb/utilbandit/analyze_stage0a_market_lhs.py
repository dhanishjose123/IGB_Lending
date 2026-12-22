"""Stage 0a Latin hypercube analysis (500 points, one seed), written 2026-12-06, revised the same day (usable-run rule, tie-break, rank model).  Read-only.
python utilbandit\\analyze_stage0a_market_lhs.py [folder]   (default C:\\egt_market_lhs_v5)
Per run (3 SimpleUtil lenders + the fixed-rate lenders found in the results, no step rule): system utilisation; breakeven(r) = default amount / capital / utilisation(r) (% a year);
  best APR   = the fixed rate with the highest net profit, ties broken by the LOWEST rate. If no fixed lender earns a profit (highest profit = 0) the best is not to lend: best APR = the lowest rate that made 0 profit\n               (flagged no_fixed_profit / best_is_not_to_lend; user, 2026-12-06); breakeven at the best APR is then undefined (no loans);
  max APR    = highest fixed rate whose utilisation is >= 5%  (NaN when none is);  headroom = max APR - breakeven at the max APR;
  breakeven_at_best = breakeven(best APR).
Each outcome uses every run in which it is defined (the count is printed).  Single step: all parameters vary together.
  ols = standardised OLS coefficient; spearman = rank correlation; rank_ols = standardised OLS on ranks (robust to nonlinearity, outliers); R2 / R2_rank = fit of each.
Outputs in stage_results\\market_grid\\: lhs_cells.csv, lhs_effects.csv, lhs_effects.png, lhs_vs_util.png, lhs_vs_params.png, lhs_util_effect.csv (how utilisation moves each outcome, alone and given the parameters)."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\egt_market_lhs_v5") / "results.csv"
OUT = Path(__file__).resolve().parent.parent / "stage_results" / "market_grid" / SRC.parent.name; OUT.mkdir(parents=True, exist_ok=True)   # one output folder per run folder, e.g. market_grid\egt_market_lhs_v5
r = pd.read_csv(SRC)
RATES = sorted(int(m.group(1)) for c in r.columns if (m := re.fullmatch(r"(\d+)pct_util_pct", c)))   # read from the results; nothing is fixed to 3-30% here
SU = sorted(int(m.group(1)) for c in r.columns if (m := re.fullmatch(r"SimpleUtil_(\d+)_profit", c)))      # SimpleUtil lines found (30/100/200 in the older runs; one line 3-<top fixed rate> in the margin-split runs)
print("fixed rates found in the results:", RATES, "| SimpleUtil lines:", SU)


def mean_of(s):
    lo, hi = (float(x) for x in str(s).replace("-", ",").split(",")[:2]); return (lo + hi) / 2


def measures(row):
    cap = row["capital"] * 1e6
    util = {x: row[f"{x}pct_util_pct"] for x in RATES}
    live = [x for x in RATES if util[x] >= 5]
    be = lambda x: row[f"{x}pct_default_amount"] / cap / (util[x] / 100) * 100 if util[x] > 0 else float("nan")
    prof = {x: row[f"{x}pct_profit"] for x in RATES}
    best = max(RATES, key=lambda x: (prof[x], -x))
    has = prof[best] > 0                  # a fixed lender earns a profit by lending
    defined = prof[best] >= 0             # best APR = lowest rate with the highest profit; if the highest profit is 0 (no lender earns anything by lending) it is the lowest rate that made 0 profit = the best is not to lend
    top = max(live) if live else float("nan")
    su = {k: row[f"SimpleUtil_{k}_profit"] / 1e6 for k in SU}
    return pd.Series(dict(**{f"simpleutil_{k}_profit_M": v for k, v in su.items()}, system_util=row["system_util_pct"], max_apr=top,
                          best_apr=best if defined else float("nan"), breakeven_at_best=be(best) if has else float("nan"),
                          breakeven_at_max=be(top) if live else float("nan"), headroom=top - be(top) if live else float("nan"),
                          best_profit_M=prof[best] / 1e6, util_at_best=util[best] if has else float("nan"), no_fixed_profit=int(not has), best_is_not_to_lend=int(defined and not has)))


out = r.apply(measures, axis=1)
P = pd.DataFrame({"capital": r.capital, "shock": r.shock, "margin": r.margin_pct, "threshold": r.threshold_pct, "default_share": r.default_share_pct, "curvature": r.curve,
                  "tenor_mean": r.tenor.map(mean_of), "loan_size_mean": r.lot.map(mean_of) / 1000, "wholesalers": r.wholesalers, "interval_mean": r.interval.map(mean_of)})
d = pd.concat([P, out], axis=1); d.to_csv(OUT / "lhs_cells.csv", index=False)
# ---- capital of the lenders that can lend (user, 2026-12-06) ----
# A lender can lend only if its rate is below what borrowers accept: ceiling = (margin - threshold) x 365 / mean tenor (% a year; acceptance rule: margin - interest/lot > threshold).
# able lenders = fixed lenders with rate <= ceiling + the 3 SimpleUtil lenders (their lowest rate, 3%, is below the ceiling unless the ceiling is under 3%).  This is decided by the market settings only, not by the outcome.
# lending_capital = capital per lender x able lenders (M).  lending_actual = capital x lenders that did lend (utilisation > 0): a check, it depends on the outcome.
tm = r.tenor.map(mean_of)
ceiling = (r.margin_pct - r.threshold_pct) / 100 * 365 / tm * 100
n_sim = len(SU)
n_fixed_able = pd.Series([sum(1 for x in RATES if x <= c) for c in ceiling], index=r.index)
P["ceiling_apr"] = ceiling; P["able_lenders"] = n_fixed_able + np.where(ceiling >= 3, n_sim, 0)
P["lending_capital"] = r.capital * P.able_lenders
P["lending_actual"] = r.capital * (r[[f"{x}pct_util_pct" for x in RATES] + [f"SimpleUtil_{k}_util_pct" for k in SU]] > 0).sum(axis=1)
CAPMODE = sys.argv[2] if len(sys.argv) > 2 else "lending"      # python analyze_stage0a_market_lhs.py <folder> nominal  -> the nominal capital per lender as before
d = pd.concat([P, out], axis=1); d.to_csv(OUT / "lhs_cells.csv", index=False)
PC = [("lending_capital" if (c == "capital" and CAPMODE == "lending") else c) for c in ["capital", "shock", "margin", "threshold", "default_share", "curvature", "tenor_mean", "loan_size_mean", "wholesalers", "interval_mean"]]
print(f"capital used: {'capital of the lenders that can lend (lending_capital)' if CAPMODE == 'lending' else 'nominal capital per lender'}; able lenders per run: min {int(P.able_lenders.min())}, mean {P.able_lenders.mean():.1f}, max {int(P.able_lenders.max())}")
PC = [c for c in PC if d[c].std() > 0]      # a parameter that does not vary (e.g. the threshold, always 1% at margin 2) is left out of the fits
OUTC = ["system_util", "max_apr", "best_apr", "breakeven_at_best", "headroom", "best_profit_M"]
print(f"{len(d)} runs; runs with no fixed lender earning a profit: {int(d.no_fixed_profit.sum())}; usable per outcome: " + ", ".join(f"{o} {int(d[o].notna().sum())}" for o in OUTC))


def fit(X, y):
    A = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b, 1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def zs(df):
    return ((df - df.mean()) / df.std(ddof=0)).values


rows = []
for o in OUTC:
    s = d.dropna(subset=[o]); y = s[o].values
    b, r2 = fit(zs(s[PC]), y)
    br, r2r = fit(zs(s[PC].rank()), zs(pd.DataFrame({"y": y}))[:, 0])
    for k, c in enumerate(PC):
        rows.append(dict(outcome=o, parameter=c, ols=round(b[k + 1], 3), rank_ols=round(br[k + 1], 3), spearman=round(s[c].rank().corr(s[o].rank()), 3), R2=round(r2, 3), R2_rank=round(r2r, 3), runs=len(s)))
eff = pd.DataFrame(rows); eff.to_csv(OUT / "lhs_effects.csv", index=False)
print("Spearman:"); print(eff.pivot(index="parameter", columns="outcome", values="spearman")[OUTC].to_string())
print("rank-OLS coefficient (all parameters together):"); print(eff.pivot(index="parameter", columns="outcome", values="rank_ols")[OUTC].to_string())
print("R2 (linear):", eff.groupby("outcome").R2.first().to_dict()); print("R2 (rank):", eff.groupby("outcome").R2_rank.first().to_dict())

fig, axes = plt.subplots(1, len(OUTC), figsize=(3.0 * len(OUTC), 3.8), sharey=True)
for ax, o in zip(axes, OUTC):
    e = eff[eff.outcome == o].set_index("parameter").reindex(PC)
    ax.barh(range(len(e)), e.rank_ols.values, color="#4477aa"); ax.set_yticks(range(len(e))); ax.set_yticklabels(e.index, fontsize=7)
    ax.set_title(f"{o}\nR2(rank) {e.R2_rank.iloc[0]:.2f}, n={int(e.runs.iloc[0])}", fontsize=8); ax.axvline(0, c="k", lw=0.6); ax.tick_params(labelsize=7); ax.grid(alpha=0.2)
fig.suptitle("Rank-based standardised effect of each parameter", fontsize=9); fig.tight_layout(); fig.savefig(OUT / "lhs_effects.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, o in zip(axes, ["best_apr", "breakeven_at_best", "max_apr", "headroom"]):
    s = d.dropna(subset=[o]); ax.scatter(s.system_util, s[o], s=8, alpha=0.6); ax.set_xlabel("system utilisation (%)", fontsize=8); ax.set_ylabel(o, fontsize=8); ax.grid(alpha=0.2); ax.tick_params(labelsize=7)
    if len(s) > 2:
        sl, c = np.polyfit(s.system_util, s[o], 1); xs = np.array([s.system_util.min(), s.system_util.max()]); ax.plot(xs, sl * xs + c, "r-", lw=1)
fig.tight_layout(); fig.savefig(OUT / "lhs_vs_util.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(3, len(PC), figsize=(2.2 * len(PC), 6.2))
for j, c in enumerate(PC):
    for i, o in enumerate(["system_util", "best_apr", "breakeven_at_best"]):
        s = d.dropna(subset=[o]); ax = axes[i, j]; ax.scatter(s[c], s[o], s=5, alpha=0.5); ax.tick_params(labelsize=6); ax.grid(alpha=0.2)
        if i == 0: ax.set_title(c, fontsize=7)
        if j == 0: ax.set_ylabel(o, fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "lhs_vs_params.png", dpi=130); plt.close(fig)

# ---- how system utilisation moves the outcomes: alone, and after controlling for the parameters ----
rows = []
for o in ["best_apr", "breakeven_at_best", "max_apr", "headroom", "best_profit_M"]:
    s = d.dropna(subset=[o]); y = s[o].values; u = s.system_util.values; Z = zs(s[PC])
    sl, _ = np.polyfit(u, y, 1)
    b0, r0 = fit(Z, y); b1, r1 = fit(np.column_stack([Z, (u - u.mean()) / u.std()]), y)
    rows.append(dict(outcome=o, runs=len(s), slope_per_util_point=round(sl, 3), spearman=round(s.system_util.rank().corr(s[o].rank()), 3), R2_util_alone=round(np.corrcoef(u, y)[0, 1] ** 2, 3),
                     R2_parameters_only=round(r0, 3), R2_parameters_plus_util=round(r1, 3), util_coef_given_parameters_per_SD=round(b1[-1], 3)))
ue = pd.DataFrame(rows); ue.to_csv(OUT / "lhs_util_effect.csv", index=False); print(ue.to_string(index=False))
print("figures written to", OUT)

"""Stage 0a CEILING GRID, analysis (read-only), 2026-12-07.  Only these analyses are done here (user: remove the rest):
  0  CEILING: how it is calculated, (margin - threshold) x 365 / tenor mean, from each run's own settings, the able lenders it gives, and the lenders that actually lent.
  A  DEMAND: how the demand load is calculated for every cell and level, and that the measured utilisation follows it (requested demand, lent volume, lent / requested, utilisation recomputed from the lender columns).
  B  UTILISATION LEVELS: achieved utilisation against the 30 / 55 / 80 % targets, and how far the loss level moves it.
  C  SHOCK LEVELS: how the shock level is measured (default amount / capital / utilisation = breakeven, % a year), the excess over the no-shock run, and whether it is proportional to the loss index probability x shock^0.5
     (a constant k per cell) or to the plain product probability x shock; plus best APR (as % of the ceiling) and breakeven at the best APR.
python utilbandit\\analyze_stage0a_ceilgrid.py calib   -> calibration pass (C:\\egt_cgcal_<cell>, shock 0, 5 loads): table load -> utilisation per cell and writes utilbandit\\stage0a_ceilgrid_loads.csv (the load that gives 30 / 55 / 80 %)
python utilbandit\\analyze_stage0a_ceilgrid.py         -> the grid (C:\\egt_cg_<cell>): A, B, C; writes utilbandit\\ceilgrid_demand.csv, ceilgrid_shock.csv, ceilgrid_best.csv"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CAL = "calib" in sys.argv[1:]
COMMON = "common" in sys.argv[1:]      # ADDED 2026-12-07: the common-lineup runs (make_stage0a_ceilgrid.py [calib] common): folders C:\egt_cgc[al]_<cell>, files ..._common_...; the loads file is stage0a_ceilgrid_common_loads.csv
PRE = ("cgcal" if CAL else "cg") + ("c" if COMMON else ""); SUF = ("_cal" if CAL else "") + ("_common" if COMMON else "")
LOADS_FILE = "stage0a_ceilgrid_common_loads.csv" if COMMON else "stage0a_ceilgrid_loads.csv"
U = Path(__file__).resolve().parent
cells = pd.read_csv(U / ("stage0a_ceilgrid_common_cells.csv" if COMMON else "stage0a_ceilgrid_cells.csv"))
TARGETS = {"low": 30, "med": 55, "high": 80}
if "common" in sys.argv[1:]:
    TARGETS = {"low": 30, "med": 55, "high": 75}      # user 2026-12-07: with the common lineup 80 % is not reached in three cells (max 75-77 %), so the high level is 75 % everywhere
mean_of = lambda s: sum(float(x) for x in str(s).replace("-", ",").split(",")[:2]) / 2

rows = []
for c in cells.itertuples():
    f = Path(rf"C:\egt_{PRE}_{c.cell}") / "results.csv"
    if not f.exists():
        print("missing", f); continue
    r = pd.read_csv(f); pts = pd.read_csv(U / f"stage0a_ceilgrid{SUF}_{c.cell}_points.csv")
    R = sorted(int(m.group(1)) for col in r.columns if (m := re.fullmatch(r"(\d+)pct_util_pct", col)))
    su = [col for col in r.columns if col.startswith("SimpleUtil_") and col.endswith("_util_pct")][0].replace("_util_pct", "")
    r = r.astype({"capital": float, "shock": float}); r["prob"] = r.default_share_pct.astype(float)     # the results table calls the shock probability default_share_pct
    r = r.merge(pts.astype({"capital": float, "shock": float, "prob": float})[["capital", "shock", "prob", "arm"]].drop_duplicates(), on=["capital", "shock", "prob"], how="left")
    ceiling = c.ceiling; able = sum(1 for k in R if k <= ceiling + 1e-9) + 1;      # lenders able to lend = fixed rates at or below the ceiling + SimpleUtil (rates above the ceiling never lend)
    im = mean_of(c.interval)
    for _, x in r.iterrows():
        a = x.arm.split("|"); cap_rs = x.capital * 1e6
        util_cols = [x[f"{k}pct_util_pct"] for k in R] + [x[f"{su}_util_pct"]]
        dflt = sum(x[f"{k}pct_default_amount"] for k in R) + x[f"{su}_default_amount"]
        demand = c.wholesalers * c.mean_loan_M * c.tenor_mean / im
        prof = {k: x[f"{k}pct_profit"] for k in R}; b = max(R, key=lambda k: (prof[k], -k)); ub = x[f"{b}pct_util_pct"]
        ceil_run = (x.margin_pct - x.threshold_pct) * 365 / mean_of(x.tenor)          # from the settings the run itself recorded
        rows.append(dict(ceil_run=ceil_run, margin_run=x.margin_pct, thr_run=x.threshold_pct, able_calc=sum(1 for k in R if k <= ceil_run) + 1, lenders_lent=sum(1 for k in R if x[f"{k}pct_util_pct"] > 0.5) + int(x[f"{su}_util_pct"] > 0.5),
                         rates=",".join(map(str, R)), cell=c.cell, net=c.net_margin, tenor=c.tenor, ceiling=ceiling, able=able, level=a[1], load_nom=float(a[2]), loss=int(a[3].replace("loss", "")), shock=x.shock, prob=x.prob, seed=x.seed,
                         wholesalers=c.wholesalers, mean_loan_M=c.mean_loan_M, tenor_mean=c.tenor_mean, interval_mean=im, capital=x.capital, demand_M=demand, load_calc=demand / (x.capital * able),
                         util=x.system_util_pct, util_able=sum(util_cols) / able, util_recalc=float(np.mean(util_cols)), lent_M=x.capital * sum(util_cols) / 100, lent_over_req=x.capital * sum(util_cols) / 100 / demand,      # lent volume from the lender columns (the simulator's overall utilisation is its own figure, see util_check)
                         breakeven_sys=dflt / (cap_rs * able) / (x.system_util_pct / 100) * 100 if x.system_util_pct > 0 else np.nan,
                         best_apr=b if prof[b] >= 0 else np.nan, best_pct_ceiling=b / ceiling * 100 if prof[b] >= 0 else np.nan, best_profit_M=prof[b] / 1e6,
                         breakeven_best=x[f"{b}pct_default_amount"] / cap_rs / (ub / 100) * 100 if prof[b] > 0 and ub > 0 else np.nan))
D = pd.DataFrame(rows)
if COMMON:      # ADDED 2026-12-07: with one lineup in every cell, lenders priced above the ceiling hold capital but never lend, so the simulator's overall utilisation (all lenders) cannot reach the targets.  Utilisation is measured over the ABLE lenders (fixed rates <= ceiling + SimpleUtil) = lent volume / (capital x able lenders), the quantity the load is built on.
    D["util_system"] = D["util"]; D["util"] = D["util_able"]
if D.empty:
    sys.exit("no results found")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

def ceiling_table():
    t = D.groupby("cell").agg(net_margin=("net", "first"), margin=("margin_run", "first"), threshold=("thr_run", "first"), tenor=("tenor", "first"), tenor_mean=("tenor_mean", "first"), ceiling_run=("ceil_run", "first"),
                              ceiling_design=("ceiling", "first"), fixed_rates=("rates", "first"), able_calc=("able_calc", "first"), able_design=("able", "first"), lenders_lent=("lenders_lent", "mean")).round(2)
    print("0. CEILING = (margin - threshold) x 365 / tenor mean (APR % a year; margin and threshold read from each run's own settings); able lenders = fixed rates <= ceiling + SimpleUtil; lenders_lent = lenders with utilisation above 0.5 % (mean of runs)")
    print(t.to_string()); t.to_csv(U / f"ceilgrid{SUF}_ceiling.csv")
    print(f"max |ceiling from run settings - design ceiling|: {(D.ceil_run - D.ceiling).abs().max():.3f}; cells where able_calc != able_design: {int((t.able_calc != t.able_design).sum())}\n")


def util_vs_best(key):
    """D: how utilisation changes the best APR (shock 0 runs; one row per cell and demand step)."""
    d0 = D[D.loss == 0].groupby(["cell", key]).agg(ceiling=("ceiling", "first"), util=("util", "mean"), best_apr=("best_apr", "mean"), best_pct_ceiling=("best_pct_ceiling", "mean"), best_profit_M=("best_profit_M", "mean")).round(2).reset_index()
    print("D. UTILISATION -> BEST APR (no shock; best APR = fixed rate with the highest profit, lowest on ties; % of ceiling = best APR / ceiling)")
    print(d0.to_string(index=False)); d0.to_csv(U / f"ceilgrid{SUF}_util_vs_best_apr.csv", index=False)
    rho = {c: g.util.rank().corr(g.best_apr.rank()) for c, g in d0.groupby("cell") if len(g) > 2}
    print("Spearman(utilisation, best APR) per cell:", {c: round(v, 2) for c, v in rho.items()})
    print(f"pooled over all cells: Spearman(utilisation, best APR) = {d0.util.rank().corr(d0.best_apr.rank()):.2f}, Spearman(utilisation, best APR as % of ceiling) = {d0.util.rank().corr(d0.best_pct_ceiling.rank()):.2f}\n")


ceiling_table()
if CAL:
    util_vs_best("load_nom")
if CAL:
    print("A. DEMAND LOAD = wholesalers x mean loan (Rs M) x tenor mean / interval mean / (capital x able lenders); lent volume = capital x able x utilisation; shock 0.")
    g = D.groupby(["cell", "load_nom"]).agg(ceiling=("ceiling", "first"), able=("able", "first"), capital=("capital", "first"), demand_M=("demand_M", "first"), load_calc=("load_calc", "mean"), runs=("seed", "count"),
                                            util=("util", "mean"), lent_over_req=("lent_over_req", "mean"), util_check=("util_recalc", "mean")).round(2)
    print(g.to_string()); g.to_csv(U / "ceilgrid_calib_demand.csv")
    out = []
    print("\nLOAD FOR EACH UTILISATION TARGET (interpolated on the measured load -> utilisation curve; seed mean):")
    for cell, d in D.groupby("cell"):
        cu = d.groupby("load_nom").util.mean().sort_index(); u = np.maximum.accumulate(cu.values); lo = cu.index.values
        for lev, t in TARGETS.items():
            ok = t <= u.max(); L = float(np.interp(t, u, lo)) if ok else float(lo[int(np.argmax(u))])
            out.append(dict(cell=cell, level=lev, target=t, load=round(L, 2), reachable=int(ok), max_util=round(float(u.max()), 1)))
    O = pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv(U / LOADS_FILE, index=False)
    print("written", U / LOADS_FILE, "(rerun make_stage0a_ceilgrid.py to build the grid with these loads; a level with reachable = 0 is capped at the load of the highest utilisation seen)")
    sys.exit()

# ---- A: demand ----
A = D.groupby(["cell", "level", "load_nom"]).agg(net=("net", "first"), tenor=("tenor", "first"), ceiling=("ceiling", "first"), able=("able", "first"), wholesalers=("wholesalers", "first"), mean_loan_M=("mean_loan_M", "first"),
                                                 tenor_mean=("tenor_mean", "first"), interval_mean=("interval_mean", "first"), capital=("capital", "first"), demand_M=("demand_M", "first"), load_calc=("load_calc", "first"),
                                                 runs=("seed", "count"), util=("util", "mean"), util_check=("util_recalc", "mean"), lent_M=("lent_M", "mean"), lent_over_req=("lent_over_req", "mean")).round(2)
print("A. DEMAND: demand (Rs M requested at once) = wholesalers x mean loan x tenor mean / interval mean; load = demand / (capital x able lenders); lent = capital x able x utilisation; util_check = mean of the lender columns")
print(A.to_string()); A.to_csv(U / "ceilgrid_demand.csv")
print(f"\nmax |util - util_check| over all runs: {(D.util - D.util_recalc).abs().max():.3f} points")
# ---- B: utilisation levels ----
B = D.groupby(["cell", "level"]).agg(load=("load_nom", "first"), util_mean=("util", "mean"), util_min=("util", "min"), util_max=("util", "max")).round(1)
B["target"] = [TARGETS[l] for l in B.index.get_level_values(1)]; B["off_target"] = (B.util_mean - B.target).round(1); B["spread_over_loss_levels"] = (B.util_max - B.util_min).round(1)
print("\nB. UTILISATION LEVELS: achieved against target; spread = how far the four loss levels move utilisation inside one level"); print(B.to_string())
# ---- C: shock levels ----
base = D[D.loss == 0].groupby(["cell", "level"]).breakeven_sys.mean().rename("be0")
S = D.groupby(["cell", "level", "loss"]).agg(prob=("prob", "first"), shock=("shock", "first"), runs=("seed", "count"), util=("util", "mean"), breakeven=("breakeven_sys", "mean"), best_apr=("best_apr", "mean"),
                                             best_pct_ceiling=("best_pct_ceiling", "mean"), breakeven_best=("breakeven_best", "mean"), best_profit_M=("best_profit_M", "mean")).reset_index().merge(base.reset_index(), on=["cell", "level"])
S["index"] = S.prob * np.sqrt(S["shock"]); S["product"] = S.prob * S["shock"]; S["excess"] = S.breakeven - S.be0
S["k_index"] = np.where(S.loss > 0, S.excess / S["index"], np.nan); S["k_product"] = np.where(S.loss > 0, S.excess / S["product"], np.nan)
print("\nC. SHOCK LEVELS (loss 0 = no shock; breakeven = total default amount / capital / utilisation, % a year; excess = breakeven - breakeven at loss 0; index = probability % x shock^0.5; product = probability % x shock)")
print(S.round(2).to_string(index=False)); S.to_csv(U / "ceilgrid_shock.csv", index=False)
K = S[S.loss > 0].groupby(["cell", "level"]).agg(k_index_min=("k_index", "min"), k_index_max=("k_index", "max"), k_product_min=("k_product", "min"), k_product_max=("k_product", "max"))
K["index_spread"] = (K.k_index_max / K.k_index_min).round(2); K["product_spread"] = (K.k_product_max / K.k_product_min).round(2)
print("\nCONSTANT k? spread = largest / smallest k over the three loss levels inside a cell and level (1.00 = exactly proportional); the better formula has the smaller spread")
print(K.round(2).to_string()); print(f"median spread: index {K.index_spread.median():.2f}, product {K.product_spread.median():.2f}")
S.to_csv(U / "ceilgrid_best.csv", index=False)
util_vs_best("level")
# ---- E: shock level -> breakeven and best APR ----
E = S.copy()
E["d_best_apr"] = E.best_apr - E.groupby(["cell", "level"]).best_apr.transform("first"); E["d_breakeven_best"] = E.breakeven_best - E.groupby(["cell", "level"]).breakeven_best.transform("first")
E["index"] = E["index"].round(2)
print("E. SHOCK LEVEL -> BREAKEVEN AND BEST APR (loss 0 = no shock; d_ = change from loss 0 inside the same cell and utilisation level; breakeven_best = default amount of the best lender / capital / its utilisation, % a year)")
print(E[["cell", "level", "loss", "index", "util", "breakeven", "breakeven_best", "d_breakeven_best", "best_apr", "d_best_apr", "best_pct_ceiling"]].round(2).to_string(index=False))
Z = E[E.loss > 0]
print("\nSpearman over all shocked runs (cell x level x loss): index vs breakeven_best = %.2f, index vs best APR = %.2f" % (Z["index"].rank().corr(Z.breakeven_best.rank()), Z["index"].rank().corr(Z.best_apr.rank())))
print("share of shocked settings where the best APR moved from its no-shock value: %.0f %%" % (100 * (Z.d_best_apr.abs() > 0).mean()))
E.to_csv(U / "ceilgrid_shock_effect.csv", index=False)
# ---- F: the loss index as a design device: does it order breakeven and best APR? (it need not be linear) ----
E["g"] = E.cell + E.level; E["idx"] = E.prob * np.sqrt(E["shock"])
print("\nF. LOSS INDEX p x sqrt(s) (design device that sets the four loss levels; not claimed to be linear): correlation with each outcome inside a cell and level")
print(f"{'outcome':34s} {'rises in':>14s} {'Spearman within':>16s} {'Pearson within':>15s} {'pooled Spearman':>16s}")
for lab, c in {"breakeven (system, % a year)": "breakeven", "breakeven at best APR": "breakeven_best", "best APR (% of ceiling)": "best_pct_ceiling", "best APR (% a year)": "best_apr", "utilisation": "util"}.items():
    d = E.dropna(subset=[c]).copy(); d["x"] = d.idx - d.groupby("g").idx.transform("mean"); d["y"] = d[c] - d.groupby("g")[c].transform("mean")
    sp = np.mean([g.idx.rank().corr(g[c].rank()) for _, g in d.groupby("g") if g[c].nunique() > 1 and len(g) > 2])
    up = sum(g.sort_values("idx")[c].iloc[-1] > g.sort_values("idx")[c].iloc[0] for _, g in d.groupby("g"))
    print(f"{lab:34s} {up:>9d} of {d.g.nunique():<2d} {sp:16.2f} {np.corrcoef(d.x, d.y)[0, 1]:15.2f} {d.idx.rank().corr(d[c].rank()):16.2f}")
M = E.groupby("loss").agg(index=("idx", "first"), breakeven=("breakeven", "mean"), breakeven_best=("breakeven_best", "mean"), best_pct_ceiling=("best_pct_ceiling", "mean"), best_apr=("best_apr", "mean"), util=("util", "mean")).round(2)
print("mean outcome by index level:"); print(M.to_string()); M.to_csv(U / "ceilgrid_index_effect.csv")
z0 = E[E.loss == 0].dropna(subset=["best_apr"]); b0 = (z0.util * z0.best_pct_ceiling).sum() / (z0.util ** 2).sum()
print(f"\nG. best APR (% of ceiling) against utilisation, no shock, 27 cell-levels: Pearson {z0.util.corr(z0.best_pct_ceiling):.3f}, through origin best APR / ceiling = {b0:.2f} x utilisation (%)")
print("written ceilgrid_demand.csv, ceilgrid_shock.csv, ceilgrid_best.csv in", U)

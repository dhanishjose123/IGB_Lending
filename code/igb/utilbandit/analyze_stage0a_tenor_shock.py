"""Stage 0a tenor and shock checks for the margin-10 lineup, analysis (read-only), 2026-12-07.
python utilbandit\\analyze_stage0a_tenor_shock.py tenor [folder = C:\\egt_tenor]      python utilbandit\\analyze_stage0a_tenor_shock.py shock [folder = C:\\egt_shock]
tenor: per tenor band and arm (natural = 50 wholesalers at capital 10 / 25 / 100M; fixeddemand = wholesalers scaled so demand stays 1,500): acceptance ceiling, able lenders, system utilisation, best fixed APR, best profit.
shock: per demand level (capital), shock probability and shock size: system utilisation, best APR (highest-profit fixed rate, lowest on ties; 0 = no fixed lender earns a profit, the best is not to lend),
breakeven at the best APR = default amount / capital / utilisation (% a year), best profit."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

which = sys.argv[1]
SRC = Path(sys.argv[2] if len(sys.argv) > 2 else rf"C:\egt_{which}") / "results.csv"
ROOT = Path(__file__).resolve().parent.parent
pts = pd.read_csv(ROOT / "utilbandit" / f"stage0a_{which}_points.csv").rename(columns={"count": "wholesalers"})
r = pd.read_csv(SRC)
R = sorted(int(m.group(1)) for c in r.columns if (m := re.fullmatch(r"(\d+)pct_util_pct", c)))
key = ["capital", "wholesalers", "tenor", "shock"] + (["prob"] if which == "shock" else ["lot", "interval"])
if which == "shock":
    r["prob"] = r.default_share_pct.astype(float)      # the results table calls the mean per-loan shock probability default_share_pct
r = r.astype({"capital": float, "shock": float}).merge(pts.astype({"capital": float, "shock": float, **({"prob": float} if which == "shock" else {})})[key + ["arm"]].drop_duplicates(), on=key, how="left")
mean_of = lambda s: sum(float(x) for x in str(s).replace("-", ",").split(",")[:2]) / 2
r["tenor_mean"] = r.tenor.map(mean_of)
r["ceiling"] = (r.margin_pct - r.threshold_pct) * 365 / r.tenor_mean
r["able"] = [sum(1 for x in R if x <= c) + 1 for c in r.ceiling]
cap = r.capital * 1e6
best, bp, be = [], [], []
for i, row in r.iterrows():
    prof = {x: row[f"{x}pct_profit"] for x in R}
    b = max(R, key=lambda x: (prof[x], -x)); has = prof[b] > 0
    best.append(b if prof[b] >= 0 else np.nan)
    bp.append(prof[b] / 1e6)
    u = row[f"{b}pct_util_pct"]
    be.append(row[f"{b}pct_default_amount"] / cap[i] / (u / 100) * 100 if has and u > 0 else np.nan)
r["best_apr"] = best; r["best_profit_M"] = bp; r["breakeven_at_best"] = be
r["not_to_lend"] = (r.best_profit_M <= 0).astype(int)
if which == "tenor":
    r["tenor_"] = r.arm.str.split("|").str[1]; r["load"] = r.arm.str.split("|").str[2].map({"L065": 0.65, "L145": 1.45, "L400": 4.0}); r["mix"] = r.arm.str.split("|").str[3]
    g = r.groupby(["load", "tenor_", "mix"]).agg(capital=("capital", "first"), wholesalers=("wholesalers", "first"), interval=("interval", "first"), runs=("seed", "count"), ceiling=("ceiling", "mean"), able=("able", "mean"),
                                                 util=("system_util_pct", "mean"), util_sd=("system_util_pct", "std"), best_apr=("best_apr", "mean"), best_profit_M=("best_profit_M", "mean")).round(2)
    s = g.groupby(["load", "tenor_"]).agg(ceiling=("ceiling", "mean"), mixes=("util", "count"), util=("util", "mean"), util_min=("util", "min"), util_max=("util", "max"), best_apr=("best_apr", "mean")).round(1)
    s["tm"] = [mean_of(x) for x in s.index.get_level_values(1)]; s = s.sort_index(level=0).reset_index().sort_values(["load", "tm"]).drop(columns="tm")
    print(g.to_string()); print("\nBY TENOR at each fixed load (mean over the mixes; util_min / util_max = spread between mixes):"); print(s.to_string(index=False)); s.to_csv(SRC.parent / "tenor_by_load.csv", index=False)
else:
    g = r.groupby(["tenor", "capital", "prob", "shock"]).agg(runs=("seed", "count"), util=("system_util_pct", "mean"), best_apr=("best_apr", "mean"), breakeven=("breakeven_at_best", "mean"),
                                                    best_profit_M=("best_profit_M", "mean"), not_to_lend=("not_to_lend", "mean")).round(2)
print(g.to_string())
g.to_csv(SRC.parent / f"{which}_summary.csv")
print("written", SRC.parent / f"{which}_summary.csv")

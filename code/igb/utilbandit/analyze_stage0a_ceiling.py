"""Stage 0a ceiling check, analysis (read-only), 2026-12-07.  python utilbandit\\analyze_stage0a_ceiling.py [folder = C:\\egt_ceiling]
Arm A: threshold 1-9 % at fixed demand (tenor 15-45, 50 wholesalers).  Arm B: tenor 5-10 / 15-45 / 60-120 with wholesalers 200 / 50 / 17 (demand about 1,500 Rs M at once).
Per cell and shock (mean over seeds): ceiling APR, able lenders, system utilisation, best fixed APR (highest profit, lowest rate on ties), max APR (highest fixed rate with utilisation >= 5 %),
best profit.  If only the ceiling moves, utilisation changes with the ceiling at fixed demand: the ceiling acts by itself, not only through demand."""
import re
import sys
from pathlib import Path

import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\egt_ceiling") / "results.csv"
r = pd.read_csv(SRC)
RATES = sorted(int(m.group(1)) for c in r.columns if (m := re.fullmatch(r"(\d+)pct_util_pct", c)))
mean_of = lambda s: sum(float(x) for x in str(s).replace("-", ",").split(",")[:2]) / 2
r["tenor_mean"] = r.tenor.map(mean_of)
r["ceiling"] = (r.margin_pct - r.threshold_pct) * 365 / r.tenor_mean
r["able"] = [sum(1 for x in RATES if x <= c) for c in r.ceiling]
r["best_apr"] = [max(RATES, key=lambda x: (row[f"{x}pct_profit"], -x)) for _, row in r.iterrows()]
r["max_apr"] = [max([x for x in RATES if row[f"{x}pct_util_pct"] >= 5] or [float("nan")]) for _, row in r.iterrows()]
r["best_profit_M"] = [max(row[f"{x}pct_profit"] for x in RATES) / 1e6 for _, row in r.iterrows()]
r["demand_M"] = r.wholesalers * 0.5 * r.tenor_mean / r.interval.map(mean_of)
r["arm"] = ["B" if (t != "15-45" or w != 50) else "A" for t, w in zip(r.tenor, r.wholesalers)]
r.loc[(r.tenor == "15-45") & (r.wholesalers == 50) & (r.threshold_pct == 1), "arm"] = "A+B"
cols = ["arm", "tenor", "threshold_pct", "wholesalers", "shock"]
t = r.groupby(cols).agg(runs=("seed", "count"), demand_M=("demand_M", "mean"), ceiling=("ceiling", "mean"), able=("able", "mean"), util=("system_util_pct", "mean"),
                         util_sd=("system_util_pct", "std"), best_apr=("best_apr", "mean"), max_apr=("max_apr", "mean"), best_profit_M=("best_profit_M", "mean")).round(2)
print(t.to_string())
t.to_csv(SRC.parent / "ceiling_summary.csv")
for arm, lab in (("A", "threshold sweep (ceiling only)"), ("B", "tenor sweep at fixed demand")):
    s = r[r.arm.str.contains(arm)]
    for sh, g in s.groupby("shock"):
        print(f"{lab}, shock {sh}: Spearman(ceiling, utilisation) = {g.ceiling.rank().corr(g.system_util_pct.rank()):.2f} ({len(g)} runs)")
print("written", SRC.parent / "ceiling_summary.csv")

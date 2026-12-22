"""Stage 0a iso-load check, analysis (read-only), 2026-12-07.  python utilbandit\\analyze_stage0a_isoload.py [folder = C:\\egt_isoload]
Four target loads, each built four ways (mixes A-D of capital, wholesalers, loan size, interval at the same load).  If load fixes utilisation, the four mixes reach the same utilisation at each target.
Prints utilisation per target and mix (mean of 3 seeds), the spread across mixes (max - min), the seed SD, and the predicted utilisation from the demand-dial run for the same load."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\egt_isoload") / "results.csv"
pts = pd.read_csv(ROOT / "utilbandit" / "stage0a_isoload_points.csv").rename(columns={"count": "wholesalers"})
r = pd.read_csv(SRC)
key = ["capital", "wholesalers", "lot", "interval"]
r = r.astype({"capital": float}).merge(pts.astype({"capital": float})[key + ["arm"]], on=key, how="left")
r["target"] = r.arm.str[:3]; r["mix"] = r.arm.str[3:]
RATES = sorted(int(c.split("pct")[0]) for c in r.columns if c.endswith("pct_util_pct") and c.split("pct")[0].isdigit())
r["best_apr"] = [max(RATES, key=lambda x: (row[f"{x}pct_profit"], -x)) for _, row in r.iterrows()]
r["best_profit_M"] = [max(row[f"{x}pct_profit"] for x in RATES) / 1e6 for _, row in r.iterrows()]
t = r.groupby(["target", "mix"]).agg(capital=("capital", "first"), wholesalers=("wholesalers", "first"), interval=("interval", "first"), runs=("seed", "count"),
                                     util=("system_util_pct", "mean"), util_sd=("system_util_pct", "std"), best_apr=("best_apr", "mean"), best_profit_M=("best_profit_M", "mean")).round(2)
print(t.to_string())
s = t.groupby("target").util.agg(["mean", "min", "max"]); s["spread"] = s["max"] - s["min"]
print("\nutilisation by target load (mean over the four mixes) and spread between mixes:"); print(s.round(1).to_string())
t.to_csv(SRC.parent / "isoload_summary.csv")
print("written", SRC.parent / "isoload_summary.csv")

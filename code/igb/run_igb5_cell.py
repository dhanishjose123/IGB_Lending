"""IGB_v5 on one 1d setting and seed (a diagnostic).  python -B run_igb5_cell.py [setting] [seed]"""
import os
import subprocess
import sys

import pandas as pd

import run_igb2_1d as d1
import run_igb4_stages as s

SETTING = sys.argv[1] if len(sys.argv) > 1 else "n3t75lowL0"
SEED = sys.argv[2] if len(sys.argv) > 2 else "59301"
key = f"{SETTING}_s{SEED}"
new = f"igb5x1d_{key}"
old, cmd = next((n, c) for n, _, c in d1.jobs() if n == f"{d1.PREFIX}_{key}")
cmd = [new if x == old else x for x in cmd]
cmd[2] = str(s.RL / "igb_v5.py")
if not (s.RES / new / "lender_summary.csv").is_file():
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=s.ROOT, env=s.clean_env({"IGB2_BE": "0", "IGB2_SCORE": "plain"}))
    if not (s.RES / new / "lender_summary.csv").is_file():
        raise SystemExit(d.stderr[-1500:])
for label, p in (("IGB_v5", "igb5x1d"), ("IGB_v4", "igb4x1d"), ("IGB_v2", "igb2g1d"), ("SRS", "u5m1d")):
    f = s.RES / f"{p}_{key}"
    pr, d = s.profits(f), pd.read_csv(f / "daily.csv").set_index("day")
    fixed = pr[[k for k in pr.index if k.endswith("pct")]]
    days = " ".join(f"d{k}:{d.rate.loc[k]:.1f}%/{d.utilisation.loc[k]:.0%}" for k in (8, 24, 44, 60, 100, 200, 300, int(d.index.max())))
    print(f"{label}: profit {pr['Fin_RLMove']:.3f} best fixed {fixed.max():.3f} ({fixed.idxmax()}) LUR {pr['Fin_SimpleUtil']:.3f} "
          f"rate {d.rate.mean():.2f} util {d.utilisation.mean():.0%}\n   {days}")
x = pd.read_csv(s.RES / new / "decisions.csv")
for i, r in x.iterrows():
    if r.decision_day <= 50 or i % 12 == 0:
        print(int(r.decision_day), f"{r.rate_before:.2f} u{r.util_before:.0%} -> {r.rate_after:.2f} u{r.util_after:.0%}", r.chosen_by, "|", str(r.next_state)[:110])

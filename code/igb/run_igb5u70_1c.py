"""IGB_v5 with the limit at 70 % on Stage 1c, one seed.  python -B run_igb5u70_1c.py [seed]"""
import re
import subprocess
import sys

import pandas as pd

import run_igb2_1c as c
import run_igb4_stages as s

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 59201
old, cmd = c.command(SEED)
new = f"igb5u70x1c_s{SEED}"
cmd = [new if x == old else x for x in cmd]
cmd[2] = str(c.RL / "igb_v5.py")
if not (c.RES / new / "lender_summary.csv").is_file():
    d = subprocess.run(cmd, capture_output=True, text=True, cwd=c.ROOT, env=s.clean_env({"IGB2_BE": "0", "IGB2_SCORE": "plain", "IGB5_MIN_UTIL": "0.7"}))
    if not (c.RES / new / "lender_summary.csv").is_file():
        raise SystemExit(d.stderr[-1500:])
for label, p in (("v5_70", "igb5u70x1c"), ("v5_50", "igb5x1c"), ("IGB_v4", "igb4x1c"), ("IGB_v2", "igb2c"), ("SRS", "u5m1c")):
    pr = c.profits(f"{p}_s{SEED}")
    d = pd.read_csv(c.RES / f"{p}_s{SEED}" / "daily.csv")
    fixed = pr[[k for k in pr.index if k.endswith("pct")]]
    g = d.groupby(pd.cut(d.day, [0, 180, 260, 340, 470, 560, 730]), observed=True)[["rate", "utilisation"]].mean()
    print(f"{label}: profit {pr['Fin_RLMove']:.3f} best fixed {fixed.max():.3f} ({fixed.idxmax()}) LUR {pr['Fin_SimpleUtil']:.3f} "
          f"rate {d.rate.mean():.2f} util {d.utilisation.mean():.0%} days below 50% {(d.utilisation < .5).sum()} below 70% {(d.utilisation < .7).sum()}")
    print("   " + " | ".join(f"{i.left}-{i.right}: {r.rate:.1f}%/{r.utilisation:.0%}" for i, r in g.iterrows()))

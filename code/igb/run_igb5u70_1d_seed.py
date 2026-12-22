"""IGB_v5 with the limit at 70 % (IGB5_MIN_UTIL=0.7) on the 60 settings of one 1d seed.  python -B run_igb5u70_1d_seed.py [seed]"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import run_igb2_1d as d1
import run_igb4_stages as s

SEED = sys.argv[1] if len(sys.argv) > 1 else "59301"
jobs = []
for old, _, c in d1.jobs():
    if old.endswith("_s" + SEED):
        new = old.replace(d1.PREFIX, "igb5u70x1d", 1)
        c = [new if x == old else x for x in c]
        c[2] = str(s.RL / "igb_v5.py")
        jobs.append((new, c))
assert len(jobs) == 60


def go(job):
    name, c = job
    if not (s.RES / name / "lender_summary.csv").is_file():
        d = subprocess.run(c, capture_output=True, text=True, cwd=s.ROOT, env=s.clean_env({"IGB2_BE": "0", "IGB2_SCORE": "plain", "IGB5_MIN_UTIL": "0.7"}))
        if not (s.RES / name / "lender_summary.csv").is_file():
            print("FAILED", name, d.stderr[-500:], flush=True)


with ThreadPoolExecutor(30) as pool:
    list(pool.map(go, jobs))
M = {"v5_70": "igb5u70x1d", "v5_50": "igb5x1d", "IGB_v4": "igb4x1d", "IGB_v2": "igb2g1d", "SRS": "u5m1d"}
rows = []
for name, _ in jobs:
    k = name[len("igb5u70x1d_"):]
    m = re.match(r"(.*?)(low|med|high)L(\d)_s", k)
    row = dict(setting=k.rsplit("_s", 1)[0], dem=m[2], L="L" + m[3])
    for lab, p in M.items():
        pr = s.profits(s.RES / f"{p}_{k}")
        row[lab] = pr["Fin_RLMove"]
        if lab == "v5_70":
            row["LUR"] = pr["Fin_SimpleUtil"]
            row["best_fixed"] = pr[[i for i in pr.index if i.endswith("pct")]].max()
    rows.append(row)
t = pd.DataFrame(rows)
cols = list(M) + ["LUR", "best_fixed"]
print("total over 60 settings (Rs M):", t[cols].sum().round(2).to_dict())
print("loss runs:", {c: int((t[c] < 0).sum()) for c in M})
for o in ("SRS", "IGB_v2", "v5_50"):
    print(f"v5_70 higher than {o} in {(t.v5_70 > t[o]).sum()}/60")
for g in ("dem", "L"):
    print(t.groupby(g)[cols].sum().round(2).to_string())
t["gap"] = t.v5_70 - t.SRS
print("worst against SRS:")
print(t.sort_values("gap").head(5)[["setting", "v5_70", "v5_50", "SRS", "IGB_v2"]].round(3).to_string(index=False))

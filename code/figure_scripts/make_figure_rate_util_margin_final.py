"""Figure fig:rate-util-margin from the FINAL-rule base-rate comparison (C:/egt_s1_cal, seeds 38001-38030).
Fixed lenders 3-21%: mean utilisation (top) and return on initial capital (bottom) by loss multiplier (columns) and
capital (lines); stars mark the highest-return rate per line. Reads saved reports only.
  python manuscript\\UTS\\make_figure_rate_util_margin_final.py
"""
import glob, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RATES = [3, 6, 9, 12, 15, 18, 21]
util = defaultdict(list); ret = defaultdict(list)
for p in glob.glob(r"C:\egt_s1_cal\stage_results\*_report.txt"):
    m = re.search(r"_(\d+)m_design_shock([0-9p]+)_.*_s(\d+)_", p)
    cap, sh = int(m[1]), m[2].replace("p", ".")
    cur = None; blk = {}
    for line in open(p, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("Financier: "):
            cur = line.split()[1]; blk[cur] = {}
        elif cur and ": " in line:
            k, v = line.split(": ", 1); blk[cur].setdefault(k, v.rstrip("%").replace(",", ""))
    for r in RATES:
        b = blk[f"Fin_{r}pct"]
        util[(cap, sh, r)].append(float(b["Average utilization"]))
        ret[(cap, sh, r)].append(100 * float(b["Net profit"]) / (cap * 1e6))

shocks = ["0", "0.71", "0.82", "1.37"]; caps = [25, 50, 100]
colors = {25: "#1f77b4", 50: "#ff7f0e", 100: "#2ca02c"}
fig, ax = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True, sharey="row")
for j, sh in enumerate(shocks):
    for cap in caps:
        u = [np.mean(util[(cap, sh, r)]) for r in RATES]
        rr = [np.mean(ret[(cap, sh, r)]) for r in RATES]
        k = int(np.argmax(rr))
        ax[0, j].plot(RATES, u, "-o", ms=3, color=colors[cap], label=f"Rs. {cap}M")
        ax[1, j].plot(RATES, rr, "-o", ms=3, color=colors[cap])
        ax[0, j].plot(RATES[k], u[k], "*", ms=12, color=colors[cap])
        ax[1, j].plot(RATES[k], rr[k], "*", ms=12, color=colors[cap])
    ax[0, j].set_title(f"Shock factor {sh}")
    ax[1, j].axhline(0, color="grey", lw=0.6)
    ax[1, j].set_xlabel("Fixed APR (%)")
    ax[1, j].set_xticks(RATES)
ax[0, 0].set_ylabel("Utilisation (%)"); ax[1, 0].set_ylabel("Return on capital (%)")
ax[0, 0].legend(fontsize=8, frameon=False)
fig.tight_layout()
out = Path(__file__).with_name("figure_rate_util_margin_2row.pdf")
fig.savefig(out); print("wrote", out)

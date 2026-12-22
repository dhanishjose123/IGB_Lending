"""Read-only: SRS quoted rate against the best fixed rate, per cell (seeds 59101-59130)."""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2] / "rl_move" / "results"
for cap in (25, 50, 100):
    for sh in ("0", "0p71", "0p82", "1p37"):
        prof, rates = [], []
        for seed in range(59101, 59131):
            d = R / f"u5m1a_c{cap}_sh{sh}_s{seed}"
            s = pd.read_csv(d / "lender_summary.csv").set_index("financier")
            prof.append((s.final_capital - s.initial_capital) / 1e6)
            x = pd.read_csv(d / "daily.csv")
            rates.append(x[(x.day <= 365)][["day", "rate", "utilisation"]].assign(seed=seed))
        p = pd.DataFrame(prof).mean()
        fixed = p[[i for i in p.index if i.endswith("pct")]]
        best = fixed.idxmax().replace("Fin_", "").replace("pct", "")
        a = pd.concat(rates)
        late = a[a.day > 60]
        q = np.percentile(late.rate, [25, 50, 75])
        print(f"{cap:>3}M sh {sh:<5} best fixed {best:>2}% ({fixed.max():6.3f}) | SRS rate all-year {a.rate.mean():5.2f} "
              f"after day 60: mean {late.rate.mean():5.2f} median {q[1]:5.2f} IQR {q[0]:5.2f}-{q[2]:5.2f} | SRS/best {100*p['Fin_RLMove']/fixed.max() if fixed.max()>0.05 else float('nan'):5.0f}%")


"""Read-only: entry-and-exit runs split at every market change; SRS's return after settling against the best other lender present."""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2] / "rl_move" / "results"
data = []
for seed in range(59201, 59231):
    g = R / f"u5m1c_s{seed}" / "regime"
    d = pd.read_csv(g / f"rl_move_seed{seed}_daily.csv")
    d = d[d.day <= 730]
    s = pd.read_csv(g / f"rl_move_seed{seed}_schedule.csv")
    cuts = sorted(set(s[s.kind.isin(["entry", "shock"])].day.astype(int)) | {0, 730})
    cuts = [c for c in cuts if c <= 730]
    eq = d.pivot_table(index="day", columns="financier", values="equity")
    cap = d.pivot_table(index="day", columns="financier", values="contributed")
    data.append((seed, cuts, eq, cap))

for skip, minlen in ((0, 20), (20, 20), (30, 20), (45, 20)):
    rows = []
    for seed, cuts, eq, cap in data:
        for a, b in zip(cuts[:-1], cuts[1:]):
            s0, s1 = a + skip, b - 1
            if s1 - s0 < minlen:
                continue
            w, c = eq.loc[s0:s1], cap.loc[s0:s1]
            live = [f for f in eq.columns if c[f].min() > 1e6 and c[f].max() - c[f].min() < 1]
            ret = {f: 100 * 365 / (s1 - s0) * (w[f].iloc[-1] - w[f].iloc[0]) / c[f].iloc[0] for f in live}
            me = ret.pop("Fin_RLMove")
            fx = {f: v for f, v in ret.items() if f.endswith("pct")}
            best = max(fx, key=fx.get)
            rows.append(dict(seed=seed, days=s1 - s0, me=me, best=fx[best], who=best))
    x = pd.DataFrame(rows)
    W = x.days
    me, best = np.average(x.me, weights=W), np.average(x.best, weights=W)
    print(f"skip first {skip:>2} d: {len(x):4d} windows | annual return SRS {me:5.2f}% best fixed present {best:5.2f}% ratio {100*me/best:5.1f}% | "
          f"SRS >= best {100*(x.me >= x.best).mean():4.1f}% | within 1 point or above {100*(x.me >= x.best - 1).mean():4.1f}% | "
          f"within 90% or above {100*(x.me >= 0.9*x.best).mean():4.1f}% | median gap {np.median(x.me - x.best):+.2f}")


"""Figure fig:entry-exit for manuscript_UTS.tex (SRS version, user 2026-12-10: "all over the manuscript it should be the new UTS").
The APR path of SRS (floor BE+1) in one lender entry-and-exit run, with the changes of the market marked.
Stage 1c with SRS: rl_move\\results\\u5o1c_s<seed> (final SRS, run_uts2_final.py --prefix u5o), seeds 55201-55230, 730 days, market 1e.
Reads only saved files: <run>\\regime\\rl_move_seed<s>_daily.csv (daily APR, wallet, equity, contributed capital per lender),
<run>\\regime\\rl_move_seed<s>_schedule.csv (entries, exits, loss-multiplier switches) and <run>\\lender_summary.csv (profit).
Seed: by default the run whose SRS minus best of fixed 4/8/12 % is closest to the median over the 30 seeds, among seeds where
the loss multiplier changes; --seed to choose another.  Writes figure_entry_exit.pdf next to this script.
Also prints the market facts used in the text (capital peaks, number of loss-multiplier levels).
  python manuscript\\SRS\\make_figure_entry_exit.py            (or --seed 51307)
The earlier-rule version is kept as make_figure_entry_exit_olduts.py.bak.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[2] / "rl_move" / "results"
SEEDS = range(55201, 55231)
OUT = Path(__file__).resolve().parent / "figure_entry_exit.pdf"
ME = "Fin_RLMove"
DAYS = 730


PREFIX = "u5o"     # --prefix u5m (2026-12-11): the u5m version, seeds 59201-59230


def run(seed):
    return RES / f"{PREFIX}1c_s{seed}"


def profits(seed):
    s = pd.read_csv(run(seed) / "lender_summary.csv").set_index("financier")
    return ((s.final_capital - s.initial_capital) / 1e6).to_dict()


def files(seed):
    r = run(seed) / "regime"
    return r / f"rl_move_seed{seed}_daily.csv", r / f"rl_move_seed{seed}_schedule.csv"


def market_facts():
    peaks, nlev = [], []
    for seed in SEEDS:
        d, s = (pd.read_csv(f) for f in files(seed))
        d = d[d.day <= DAYS]
        peaks.append(d.groupby("day").contributed.sum().max() / 1e6)
        nlev.append(int((s.kind == "shock").sum()))
    peaks = np.array(peaks)
    print(f"market capital peak: {peaks.min():.0f} to {peaks.max():.0f} Rs M, median {np.median(peaks):.0f}; "
          f"loss-multiplier levels per seed: " + ", ".join(f"{k} in {nlev.count(k)}" for k in sorted(set(nlev))))


def choose_seed():
    gap = {}
    for seed in SEEDS:
        p = profits(seed)
        gap[seed] = p[ME] - max(p["Fin_4pct"], p["Fin_8pct"], p["Fin_12pct"])
    med = float(np.median(list(gap.values())))
    cand = [s for s in gap if (pd.read_csv(files(s)[1]).kind == "shock").sum() >= 2]
    seed = min(cand, key=lambda s: abs(gap[s] - med))
    print(f"median SRS - best of fixed 4/8/12 over {len(gap)} seeds: {med:+.2f} Rs M; chosen seed {seed} ({gap[seed]:+.2f})")
    return seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--prefix", default="u5o", help="SRS version: u5o (seeds 55201-55230) or u5m (59201-59230)")
    a = ap.parse_args()
    global PREFIX, SEEDS
    PREFIX = a.prefix
    SEEDS = {"u5o": range(55201, 55231), "u5m": range(59201, 59231)}[PREFIX]
    market_facts()
    seed = a.seed or choose_seed()
    daily, sched = files(seed)
    d = pd.read_csv(daily)
    d = d[d.day <= DAYS]
    s = pd.read_csv(sched)
    uts = d[d.financier == ME].set_index("day").sort_index()
    util = 100 * (1 - uts.wallet / uts.equity.where(uts.equity > 0))
    total_cap = d.groupby("day").contributed.sum() / 1e6

    shocks = s[s.kind == "shock"].sort_values("day")
    bounds = list(shocks.day) + [DAYS]
    levels = [float(v) for v in shocks.value]
    shade = {0.0: "#ffffff", 0.71: "#eef3fa", 0.82: "#dbe6f4", 1.37: "#c2d4ec"}
    ent = s[s.kind == "entry"].copy()
    ent = ent[ent.day <= DAYS]
    ent["enters"] = ent.value.str.contains("enters")

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    fig, ax = plt.subplots(3, 1, figsize=(7.0, 4.9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]})
    for k in range(len(levels)):
        for x in ax:
            x.axvspan(bounds[k], bounds[k + 1], color=shade.get(levels[k], "#e5e5e5"), lw=0, zorder=0)
        ax[0].text((bounds[k] + bounds[k + 1]) / 2, 0.97, f"shock factor {levels[k]:g}", transform=ax[0].get_xaxis_transform(),
                   ha="center", va="top", fontsize=7, color="#33475b")

    ax[0].plot(uts.index, uts.apr, color="#c0392b", lw=1.2, label="SRS", zorder=3)
    for r in (4, 8, 12):
        ax[0].axhline(r, color="#2c3e50", lw=0.6, ls=":", zorder=1)
        ax[0].text(DAYS + 4, r, f"{r}%", va="center", fontsize=7, color="#2c3e50")
    ax[0].set_ylabel("APR (%)")
    ax[0].set_ylim(0, max(16, float(uts.apr.max()) + 2))
    ax[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), frameon=False)
    for r in ent.itertuples():
        for x in ax:
            x.axvline(r.day, color="#27ae60" if r.enters else "#8e44ad", lw=0.5, alpha=0.35, zorder=1)

    ax[1].plot(util.index, util, color="#c0392b", lw=0.9, zorder=3)
    ax[1].axhline(50, color="#c0392b", lw=0.5, ls=":", zorder=1)
    ax[1].text(DAYS + 4, 50, "50%", va="center", fontsize=7, color="#c0392b")
    ax[1].set_ylabel("SRS util. (%)")
    ax[1].set_ylim(0, 105)

    ax[2].step(total_cap.index, total_cap, where="post", color="#2c3e50", lw=1.0, zorder=3)
    for r in ent.itertuples():
        y = total_cap.get(r.day, np.nan)
        ax[2].plot(r.day, y, marker="^" if r.enters else "v", color="#27ae60" if r.enters else "#8e44ad", ms=4, zorder=4, ls="none")
    ax[2].plot([], [], marker="^", color="#27ae60", ls="none", ms=4, label="a lender enters")
    ax[2].plot([], [], marker="v", color="#8e44ad", ls="none", ms=4, label="a lender exits")
    ax[2].legend(loc="upper left", frameon=False, ncol=2)
    ax[2].set_ylabel("Market capital\n(Rs. M)")
    ax[2].set_ylim(0, float(total_cap.max()) * 1.25)
    ax[2].set_xlabel("Day")
    ax[2].set_xlim(0, DAYS)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.align_ylabels(ax)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
    p = profits(seed)
    print(f"seed {seed}: SRS {p[ME]:.2f}, LUR {p['Fin_SimpleUtil']:.2f}, fixed 4/8/12 "
          f"{p['Fin_4pct']:.2f}/{p['Fin_8pct']:.2f}/{p['Fin_12pct']:.2f} Rs M; SRS mean APR {uts.apr.mean():.2f}% "
          f"(min {uts.apr.min():.2f}, max {uts.apr.max():.2f}), mean util {util.mean():.1f}%; "
          f"capital {total_cap.min():.0f}-{total_cap.max():.0f} Rs M; entries {int(ent.enters.sum())}, exits {int((~ent.enters).sum())}; "
          f"loss multipliers {levels} from days {list(shocks.day)}")
    for a0, a1 in ((0, 120), (120, 300), (300, 500), (500, 730)):
        w = uts.loc[a0:a1]
        print(f"  days {a0}-{a1}: APR {w.apr.min():.1f}-{w.apr.max():.1f}%, mean util {util.loc[a0:a1].mean():.0f}%, "
              f"capital {total_cap.loc[a0:a1].min():.0f}-{total_cap.loc[a0:a1].max():.0f} Rs M")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""LaTeX tables and the text figures of the screener paper's S3 and S4 for one screened arm against its no-screening arm.

    python -B make_be_tables.py --stage 3 --arm s1be          (S3: s1be_* against u5m1a_*, seeds 59101-59130, LUR in the market)
    python -B make_be_tables.py --stage 3 --arm s1gbm         (the stored GBM runs: must reproduce the paper's Table 14)
    python -B make_be_tables.py --stage 4 --arm m4_ours_all   (S4: against m4_none_*, 60 settings)
    python -B make_be_tables.py --stage 4 --arm m4_gbm_all    (the stored GBM runs: must reproduce the paper's Table 'screen-grid')
Writes stage_results\\s3_s4_be\\tables_<arm>.tex and prints the figures used in the text.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from run_sequential_screener_u5m import RES, ROOT

OUT = ROOT / "stage_results" / "s3_s4_be"
RNG = np.random.default_rng(20261219)


def lender(n: str) -> str:
    if n == "Fin_RLMove" or n.startswith("Fin_U5_"):
        return "SRS"
    n = n.replace("Fin_", "")
    return "LUR" if n == "SimpleUtil" else n.replace("pct", "")


def read(prefix: str, stage: int) -> pd.DataFrame:
    rows = []
    for d in RES.glob(prefix + "_*"):
        f = d / "lender_summary.csv"
        if not f.is_file():
            continue
        sfx = d.name[len(prefix):]
        if stage == 3:
            m = re.match(r"_c(\d+)_sh([\dp]+)_s(\d+)$", sfx)
            if not m:
                continue
            cell, seed = (int(m[1]), m[2].replace("p", ".")), int(m[3])
        else:
            m = re.match(r"_n(\d+)t(\d+)(low|med|high)L(\d)_s(\d+)$", sfx)
            if not m:
                continue
            cell, seed = (int(m[1]), int(m[2]), m[3], int(m[4])), int(m[5])
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(run=sfx, seed=seed, cell=cell, lender=lender(str(r["financier"])),
                             profit=(r["final_capital"] - r["initial_capital"]) / 1e6 if "final_capital" in r else r["capital_change"] / 1e6,
                             loans=r["loans_issued"], closed=r["closed_loans"], defaults=r["defaults"]))
    return pd.DataFrame(rows)


def boot(d):
    b = RNG.choice(d, (10000, len(d))).mean(axis=1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def pair(a, b, col):
    m = a.set_index("run")[[col, "seed"]].join(b.set_index("run")[[col]], rsuffix="_b", how="inner")
    d = (m[col] - m[col + "_b"]).groupby(m["seed"]).mean().to_numpy()
    return (*boot(d), int((d > 0).sum()), len(d))


def f2(x):
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def num(x, d=0):
    s = f"{x:,.{d}f}"
    return s.replace(",", "{,}") if "," in s and d == 0 else s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--label", default=None, help="column heading in the tables (default BE)")
    a = ap.parse_args()
    st = a.stage
    base = "u5m1a" if st == 3 else "m4_none"
    s, n = read(a.arm, st), read(base, st)
    runs = sorted(set(s["run"]) & set(n["run"]))
    s, n = s[s["run"].isin(runs)], n[n["run"].isin(runs)]
    P = [f"stage {st}: {a.arm} against {base}: {len(runs)} paired runs"]
    A, B = s[s.lender == "SRS"], n[n.lender == "SRS"]
    for col, lab in (("profit", "SRS profit"), ("loans", "SRS lots funded")):
        d, lo, hi, w, k = pair(A, B, col)
        P.append(f"  {lab}: none {B[col].mean():.3f}, screened {A[col].mean():.3f}, diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}], higher in {w}/{k} seeds, relative {100 * d / B[col].mean():+.1f} %")
    P.append(f"  SRS default rate: none {100 * B.defaults.sum() / B.closed.sum():.2f}, screened {100 * A.defaults.sum() / A.closed.sum():.2f}; loss-making runs: none {100 * (B.profit < 0).mean():.1f} %, screened {100 * (A.profit < 0).mean():.1f} %")
    ma = s.groupby(["run", "seed", "cell"], as_index=False).agg(profit=("profit", "sum"), loans=("loans", "sum"))
    mb = n.groupby(["run", "seed", "cell"], as_index=False).agg(profit=("profit", "sum"), loans=("loans", "sum"))
    for col, lab in (("profit", "all-lender profit"), ("loans", "all-lender lots")):
        d, lo, hi, w, k = pair(ma, mb, col)
        P.append(f"  {lab}: none {mb[col].mean():.3f}, screened {ma[col].mean():.3f}, diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}], relative {100 * d / mb[col].mean():+.1f} %")
    # lender that earned most in each cell
    cm_s, cm_n = s.groupby(["cell", "lender"]).profit.mean().unstack(), n.groupby(["cell", "lender"]).profit.mean().unstack()
    led_s, led_n = int((cm_s.idxmax(axis=1) == "SRS").sum()), int((cm_n.idxmax(axis=1) == "SRS").sum())
    more = int((cm_s["SRS"] > cm_n["SRS"] + 1e-9).sum())
    lend = int((cm_s.drop(columns=[]).abs().sum(axis=1) > 0).sum())
    lost = int((cm_s["SRS"] < -1e-9).sum())
    P.append(f"  cells/settings: {len(cm_s)}; SRS led (screened) {led_s}, led (none) {led_n}; SRS earned more than none in {more}; settings with any profit/loss {lend}; SRS mean-negative cells {lost}")
    lenders = [x for x in ["SRS", "3", "5", "6", "7", "9", "10", "12", "14", "15", "18", "20", "21", "29", "LUR"] if x in set(s.lender)]
    tex = []
    head = a.label or "BE"
    tex.append(f"% per-lender table, {a.arm} against {base}")
    for ln in lenders:
        p, q = s[s.lender == ln], n[n.lender == ln]
        dn = f"{100 * q.defaults.sum() / q.closed.sum():.2f}" if q.closed.sum() else "--"
        ds = f"{100 * p.defaults.sum() / p.closed.sum():.2f}" if p.closed.sum() else "--"
        name = ln if ln in ("SRS", "LUR") else ln + "\\%"
        tex.append(f"{name} & {f2(q.profit.mean())} & {f2(p.profit.mean())} & {f2(p.profit.mean() - q.profit.mean())} & {num(p.loans.mean())} & {dn} & {ds} \\\\")
    tex.append("\\midrule")
    tex.append(f"All lenders & {f2(mb.profit.mean())} & {f2(ma.profit.mean())} & {f2(ma.profit.mean() - mb.profit.mean())} & {num(ma.loans.mean())} & -- & -- \\\\")
    for ln in lenders:
        p, q = s[s.lender == ln], n[n.lender == ln]
        P.append(f"  {ln:>4}: none {q.profit.mean():6.2f} -> {p.profit.mean():6.2f}  loans {p.loans.mean():7.0f}")
    # cell table
    cols = [c for c in lenders]
    tex.append(f"% cell table: {' | '.join(cols)} | All")
    allc = s.groupby(["cell", "run", "seed"]).profit.sum().groupby("cell").mean()
    for cell, row in cm_s.iterrows():
        if st == 3:
            lab = f"Rs.\\ {cell[0]}M, {cell[1]}"
        else:
            lab = f"{cell[0]}\\%, {cell[1]}, {cell[2]}, L{cell[3]}"
        vals = [float(row.get(c, 0) or 0) for c in cols]
        best = max(vals)
        cells = [("\\textbf{" + f2(v) + "}" if (v == best and abs(v) > 1e-9) else f2(v)) for v in vals]
        tex.append(f"{lab} & " + " & ".join(cells) + f" & {f2(float(allc[cell]))} \\\\")
    # by-loss and by-demand for S4 and zero-lending settings
    if st == 4:
        for key, idx in (("loss", 3), ("demand", 2)):
            P.append(f"  SRS gain by {key} (screened - none, Rs M):")
            for v in sorted(set(c[idx] for c in cm_s.index)):
                sel = [c for c in cm_s.index if c[idx] == v]
                P.append(f"    {v}: {cm_s.loc[sel, 'SRS'].mean() - cm_n.loc[sel, 'SRS'].mean():+.3f}  (none {cm_n.loc[sel, 'SRS'].mean():.3f}, screened {cm_s.loc[sel, 'SRS'].mean():.3f})")
        ll = s.groupby("cell").loans.sum()
        dead = [c for c in ll.index if ll[c] == 0]
        P.append(f"  settings where no lender made any loan with screening: {len(dead)}  {sorted(set((c[0], c[1]) for c in dead))}")
        live = [c for c in cm_s.index if c not in dead]
        d, lo, hi, w, k = pair(A[A.cell.isin(live)], B[B.cell.isin(live)], "profit")
        P.append(f"  SRS profit gain on settings with lending ({len(live)}): {d:+.3f} [{lo:+.3f}, {hi:+.3f}]; relative {100 * d / B[B.cell.isin(live)].profit.mean():+.1f} %")
        dl = pair(A[A.cell.isin(live)], B[B.cell.isin(live)], "loans")
        P.append(f"  SRS lots gain on those: {dl[0]:+.2f}")
        mlive_s = s[s.cell.isin(live)].groupby("run").loans.sum().mean()
        mlive_n = n[n.cell.isin(live)].groupby("run").loans.sum().mean()
        P.append(f"  market lots on those settings: none {mlive_n:.1f}, screened {mlive_s:.1f} ({100 * (mlive_s / mlive_n - 1):+.1f} %)")
        lost_cells = int((cm_s.loc[live, "SRS"] < -1e-9).sum())
        P.append(f"  SRS led in {int((cm_s.loc[live].idxmax(axis=1) == 'SRS').sum())} of {len(live)} settings with lending; mean loss cells {lost_cells}; more than none in {int((cm_s.loc[live, 'SRS'] > cm_n.loc[live, 'SRS'] + 1e-9).sum())}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tables_{a.arm}.tex").write_text("\n".join(tex), encoding="utf-8")
    (OUT / f"figures_{a.arm}.txt").write_text("\n".join(P), encoding="utf-8")
    print("\n".join(P))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

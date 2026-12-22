"""Logs the WHOLESALERS' profit per run (off unless install() is called; installed automatically by --price-margin).

wholesaler profit of a loan = realised margin x principal - (interest + penalty paid to the lender), as a % of principal
(the 'profit_wholesaler' column of the Loans sheet).
Writes two files in stage_results/:
  wholesaler_profit_<tag>.csv        one row per run and lender (and "ALL"): loans, mean wholesaler profit %, mean realised
                                     margin %, share of loans where the wholesaler lost money, 5th / 50th / 95th percentile
  wholesaler_profit_by_e_<tag>.csv   one row per run and wholesaler: its exposure e (if --price-margin), loans, mean profit %,
                                     share of loans with a loss
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import run_exp

_DONE = [False]


def install(e_lookup=None, h_lookup=None) -> None:
    """Optional callables return wholesaler exposure and hedge coverage."""
    if _DONE[0]:
        return
    _DONE[0] = True
    orig = run_exp.run_simulation

    def run_simulation(**kw):
        frames = orig(**kw)
        tag = Path(str(run_exp.SUMMARY_OUTPUT_PATH)).stem.replace("_summary", "")
        loans = frames["Loans"]
        if "profit_wholesaler" not in loans.columns:
            return frames
        # Resolve beside the run's summary output.  The ModelPick grid runs
        # each simulation in its own directory, so a process-relative path
        # can point outside the isolated run.
        out = Path(run_exp.SUMMARY_OUTPUT_PATH).resolve().parent
        out.mkdir(parents=True, exist_ok=True)
        scen = str(kw.get("shock_profile_counts"))
        # Dedicated hedge runs need separate files because cells may execute in
        # parallel in the common stage_results directory.
        if __import__("os").environ.get("PRICE_HEDGE_EXPERIMENT", "0") == "1":
            short_tag = __import__("os").environ.get("UTIL_PROFIT_SHORT_LOG_TAG", tag)
            p1 = out / f"wholesaler_profit_{short_tag}.csv"
            p2 = out / f"wholesaler_by_e_{short_tag}.csv"
        else:
            p1, p2 = out / "wholesaler_profit.csv", out / "wholesaler_by_e.csv"
        with p1.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if p1.stat().st_size == 0:
                w.writerow(["seed", "capital", "shock_counts", "lender", "loans", "mean_wholesaler_profit_pct",
                            "mean_realised_margin_pct", "share_loss", "p5_pct", "p50_pct", "p95_pct"])
            for name, g in [("ALL", loans)] + list(loans.groupby("financier")):
                x = g["profit_wholesaler"].astype(float).values * 100
                m = g["realized_margin"].astype(float).values * 100
                w.writerow([kw.get("seed"), kw.get("initial_capital"), scen, name, len(g), f"{x.mean():.3f}",
                            f"{m.mean():.3f}", f"{(x < 0).mean():.4f}", *[f"{np.percentile(x, q):.2f}" for q in (5, 50, 95)]])
        elog = e_lookup() if e_lookup else {}
        hlog = h_lookup() if h_lookup else {}
        try:
            p2.parent.mkdir(parents=True, exist_ok=True)
            with p2.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if p2.stat().st_size == 0:
                    w.writerow(["seed", "capital", "shock_counts", "wholesaler", "e", "hedge_coverage", "loans", "mean_profit_pct", "share_loss"])
                for b, g in loans.groupby("borrower"):
                    x = g["profit_wholesaler"].astype(float).values * 100
                    w.writerow([kw.get("seed"), kw.get("initial_capital"), scen, b, elog.get(b, ""), hlog.get(b, ""), len(g),
                                f"{x.mean():.3f}", f"{(x < 0).mean():.4f}"])
        except OSError as exc:
            # This is an auxiliary diagnostic.  Never discard a completed
            # simulation because a cloud-backed CSV cannot be opened.
            print(f"[wholesaler-profit warning] could not write {p2}: {exc}", flush=True)
        return frames

    run_exp.run_simulation = run_simulation

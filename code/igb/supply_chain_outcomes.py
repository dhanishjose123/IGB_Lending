#!/usr/bin/env python
"""Supply-chain outcomes of the policy-replacement test (1b), no screening.  Reads finished runs only.

Each pair = same capital, shock, seed: fixed-lender market (u2f1b_BASE_*) vs the same market with SRS in the best
fixed lender's place (u5m1b_UTS2_*).  Differences are SRS minus fixed; intervals are bootstrap over the 10 seeds
(each seed value = mean over the 12 cells).
Requests = the most bid opportunities of any lender (an idle lender is offered every request).
Wholesaler margin after lender = price margin minus (interest paid less principal left unpaid), % of principal, per loan.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = Path(r"C:\egt_uts2_polrep")
RES = WORK / "rl_move" / "results"
OUT = ROOT / "stage_results"
SRS = "Fin_RLMove"


def run_outcomes(folder: Path, focal: str) -> dict:
    ls = pd.read_csv(folder / "lender_summary.csv").set_index("financier")
    w = pd.read_csv(folder / "wholesaler_profit.csv").set_index("lender").loc["ALL"]
    loans = ls["loans_issued"].sum()
    assert loans == w["loans"], folder.name
    requests = ls["competitive_bid_opportunities"].max()
    issued = ls["total_issued_principal"].sum()
    interest = (ls["capital_change"] + ls["default_amount"]).sum()
    unpaid = ls["default_amount"].sum()
    return {
        "requests": requests,
        "lots_funded": loans,
        "lots_unfunded": requests - loans,
        "funded_share_pct": 100 * loans / requests,
        "principal_financed_Rs_M": issued / 1e6,
        "interest_paid_Rs_M": interest / 1e6,
        "interest_pct_of_principal": 100 * interest / issued,
        "unpaid_principal_pct": 100 * unpaid / issued,
        "wholesaler_margin_after_lender_pct": w["mean_wholesaler_profit_pct"],
        "wholesaler_loss_loans_pct": 100 * w["share_loss"],
        "wholesaler_p5_margin_pct": w["p5_pct"],
        "slot_lender_profit_Rs_M": ls.loc[focal, "capital_change"] / 1e6,
        "slot_lender_loans": ls.loc[focal, "loans_issued"],
        "slot_lender_market_share_pct": 100 * ls.loc[focal, "loans_issued"] / loans,
        "all_lenders_profit_Rs_M": ls["capital_change"].sum() / 1e6,
        "defaults": ls["defaults"].sum(),
    }


def main() -> None:
    ref = pd.read_csv(WORK / "results_uts2_swap_u5m1b.csv")
    rows = []
    for r in ref[ref.policy == "BASE"].itertuples():
        sh = "0" if r.shock == 0 else str(r.shock).replace(".", "p")
        cell = f"c{int(r.capital)}_sh{sh}_s{r.seed}"
        base = run_outcomes(RES / f"u2f1b_BASE_{cell}", f"Fin_{int(r.slot)}pct")
        srs = run_outcomes(RES / f"u5m1b_UTS2_{cell}", SRS)
        assert abs(base["slot_lender_profit_Rs_M"] - r.profit / 1e6) < 0.01, cell    # same run as the paper's table
        assert base["requests"] == srs["requests"], (cell, base["requests"], srs["requests"])
        for arm, o in (("fixed", base), ("srs", srs)):
            rows.append(dict(arm=arm, capital=r.capital, shock=r.shock, seed=r.seed, slot_rate=r.slot, **o))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "supply_chain_outcomes_1b_runs.csv", index=False)

    metrics = [c for c in d.columns if c not in ("arm", "capital", "shock", "seed", "slot_rate")]
    seed = d.groupby(["arm", "seed"])[metrics].mean()
    diff = seed.loc["srs"] - seed.loc["fixed"]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(diff), (10000, len(diff)))
    table = []
    for m in metrics:
        v = diff[m].to_numpy()
        lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
        table.append(dict(outcome=m, fixed=seed.loc["fixed"][m].mean(), srs=seed.loc["srs"][m].mean(),
                          diff=v.mean(), lo=lo, hi=hi, seeds_higher=int((v > 0).sum())))
    t = pd.DataFrame(table)
    head = f"1b policy replacement, {len(d) // 2} paired runs (12 cells x {len(diff)} seeds), mean per run\n"
    txt = head + t.round(3).to_string(index=False)
    by = d.groupby(["capital", "arm"])[["lots_funded", "interest_pct_of_principal",
                                        "wholesaler_margin_after_lender_pct", "slot_lender_profit_Rs_M"]].mean()
    txt += "\n\nBy capital (Rs M):\n" + by.round(3).to_string()
    (OUT / "summary_supply_chain_1b.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

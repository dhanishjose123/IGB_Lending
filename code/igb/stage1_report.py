#!/usr/bin/env python
"""End-of-run report for Stage 1 (and any run whose summary has the standard columns).

Writes three files next to the merged summary:
    <name>_report.md      readable report: run details, system utilisation and default rate per scenario,
                          winner per scenario, returns of every lender (RL highlighted), why the winner won,
                          and the Q-table progression of the learners
    <name>_report.xlsx    the same tables in full (one sheet each) plus the whole Q-progression
    <name>_qprogress.png  Q-values of each learner over time, one panel per scenario x capital

Called automatically at the end of run_stage1_base_rate.py / run_stage1_base_rate_parallel.py when
design_config.STAGE1_REPORT is True. By hand:
    python stage1_report.py --summary stage_results/<name>_summary.xlsx [--qprogress file_or_glob ...] [--days 500]
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import design_config as cfg

LEARNER_STRATEGIES = {
    "pure_rl_smooth", "pure_rl", "pure_rl_payoff", "pure_ucb1", "rl_50day_capital", "rl_5day_capital",
    "linucb_contextual", "thompson_contextual", "rl_cohort_5day", "rl_cohort_mean_loan_return", "rl_cohort_mean_util3", "rl_cohort_mean_curve",
    "rl_cohort_recency_loan_return",
}
SCENARIO_ORDER = ["none_default", "low_default", "medium_default", "high_default"]


# ----------------------------------------------------------------------------------------------- helpers
def _md(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    """Small markdown table writer (no tabulate dependency)."""
    if df is None or df.empty:
        return "_(no data)_\n"
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (floatfmt.get(c, "{:.2f}")).format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def _scen_sort(s: pd.Series) -> pd.Series:
    order = {n: i for i, n in enumerate(SCENARIO_ORDER)}
    return s.map(lambda x: order.get(x, 99))


def _cap_label(c: float) -> str:
    return f"{c / 1e6:g}M"


def _read_progress(spec) -> pd.DataFrame:
    paths: list[str] = []
    for s in ([spec] if isinstance(spec, (str, Path)) else list(spec or [])):
        paths += sorted(glob.glob(str(s))) or ([str(s)] if Path(str(s)).exists() else [])
    frames = [pd.read_csv(p) for p in paths if Path(p).stat().st_size > 0]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _pct(x):
    return 100.0 * x


# ----------------------------------------------------------------------------------------------- tables
def run_details(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    lenders = (df.groupby("Financier").first()[["APR_Strategy"]].reset_index())
    rows = [
        ("Seeds", f"{df['Seed'].nunique()}  ({', '.join(str(s) for s in sorted(df['Seed'].unique())[:8])}{' ...' if df['Seed'].nunique() > 8 else ''})"),
        ("Days per run", meta.get("days", cfg.DAYS)),
        ("Capital per lender", ", ".join(_cap_label(c) for c in sorted(df["Capital_Run"].unique()))),
        ("Default scenarios", ", ".join(sorted(df["Default_Scenario"].unique(), key=lambda x: SCENARIO_ORDER.index(x) if x in SCENARIO_ORDER else 99))),
        ("Runs (seed x capital x scenario)", int(df[["Seed", "Capital_Run", "Default_Scenario"]].drop_duplicates().shape[0])),
        ("Lenders", "; ".join(f"{a} ({b})" for a, b in zip(lenders.Financier, lenders.APR_Strategy))),
        ("Wholesaler types (Design B)", f"{cfg.TYPE_SHOCK_FREE} shock-free; spec {meta.get('type_model') or cfg.DEFAULT_BORROWER_TYPE_MODEL}; scale to target = {cfg.TYPE_SCALE_TO_TARGET}"),
        ("Acceptance", "fixed threshold " + f"{cfg.FIXED_ACCEPTANCE_THRESHOLD}" if meta.get("fixed_acceptance", True) else "score-based"),
        ("RL reward variant / alpha", f"{meta.get('variant', cfg.SELECTED_REWARD_VARIANT)} / {cfg.APR_ALPHA:g}"),
        ("APR range", f"{cfg.APR_MIN:g}% to {meta.get('apr_max') or cfg.STAGE1_APR_MAX:g}%"),
        ("Selected RL (design_config.STAGE1_SELECTED_RL)", cfg.STAGE1_SELECTED_RL),
    ]
    if any(s in ("rl_cohort_5day", "rl_cohort_mean_loan_return", "rl_cohort_mean_util3", "rl_cohort_mean_curve", "rl_cohort_recency_loan_return") for s in lenders.APR_Strategy):
        start = cfg.COHORT5_INITIAL_APR
        if cfg.COHORT5_EXPLORATION == "ladder":
            actions = sorted(cfg.COHORT5_APR_ACTIONS)
            start = cfg.COHORT5_LADDER_START_APR
            if start is None:
                start = actions[(len(actions) - 1) // 2]
        rows.append(("Cohort APR learners", f"actions {list(cfg.COHORT5_APR_ACTIONS)}%, start {start:g}%, decision every "
                     f"{cfg.COHORT5_DECISION_INTERVAL_DAYS} days, epsilon {cfg.COHORT5_EPSILON_INITIAL:g}->"
                     f"{cfg.COHORT5_EPSILON_MIN:g} over {cfg.COHORT5_EPSILON_TARGET_DECISIONS} decisions"))
    if any(s in ("rl_cohort_mean_loan_return", "rl_cohort_mean_util3", "rl_cohort_mean_curve") for s in lenders.APR_Strategy):
        rows.append(("Mean-profit Q", "Average realised rupee profit (interest + penalty - unrecovered principal) "
                     f"over closed loans issued at each APR; no principal normalization or learning-rate parameter; "
                     f"choice rule {cfg.COHORT_MEAN_CHOICE}"))
    if any(s == "rl_cohort_recency_loan_return" for s in lenders.APR_Strategy):
        rows.append(("Recency-profit Q", f"Per-closure EMA of realised rupee profit "
                     f"(interest + penalty - unrecovered principal) at issue-time APR; "
                     f"alpha {cfg.COHORT5_RECENCY_ALPHA:g}; no principal normalization"))
    if any(s == "rl_50day_capital" for s in lenders.APR_Strategy):
        rows.append(("50-day learner", f"actions {list(cfg.RL50_APR_ACTIONS)}%, start {cfg.RL50_INITIAL_APR:g}%, "
                     f"update every {cfg.RL50_UPDATE_INTERVAL_DAYS} days, alpha {cfg.RL50_ALPHA:g}, "
                     f"epsilon {cfg.RL50_EPSILON_INITIAL:g}->{cfg.RL50_EPSILON_MIN:g} over {cfg.RL50_EPSILON_TARGET_UPDATES} updates"))
    for k, v in (meta.get("extra") or {}).items():
        rows.append((k, v))
    return pd.DataFrame(rows, columns=["Setting", "Value"])


def scenario_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per scenario x capital: shock set-up, system utilisation, system default rates (mean over seeds)."""
    run = df.drop_duplicates(["Seed", "Capital_Run", "Default_Scenario"])
    g = run.groupby(["Default_Scenario", "Capital_Run"])
    t = g.agg(
        Seeds=("Seed", "nunique"),
        Shocked=("Shock_Medium_Count", "first"),
        System_Utilisation=("System_Utilization", "mean"),
        Default_Amount_Pct_of_Issued=("System_Default_Amount_To_Issued_Rate", "mean"),
        Default_Amount_Pct_of_Capital=("System_Default_Amount_To_Initial_Capital_Rate", "mean"),
        Issued_Principal_M=("System_Total_Issued_Principal", "mean"),
    ).reset_index()
    # loan-count default rate of the system = loans-weighted mean over lenders
    w = df.assign(_d=df["Defaults"], _n=df["Loans_Issued"]).groupby(["Default_Scenario", "Capital_Run"])[["_d", "_n"]].sum()
    t["Default_Count_Pct"] = [100.0 * w.loc[(s, c), "_d"] / max(1.0, w.loc[(s, c), "_n"]) for s, c in zip(t.Default_Scenario, t.Capital_Run)]
    t["System_Utilisation"] *= 100
    t["Default_Amount_Pct_of_Issued"] *= 100
    t["Default_Amount_Pct_of_Capital"] *= 100
    t["Issued_Principal_M"] /= 1e6
    t["Capital"] = t.Capital_Run.map(_cap_label)
    t = t.sort_values(["Default_Scenario", "Capital_Run"], key=lambda s: _scen_sort(s) if s.name == "Default_Scenario" else s)
    return t[["Default_Scenario", "Capital", "Seeds", "System_Utilisation", "Default_Count_Pct",
              "Default_Amount_Pct_of_Issued", "Default_Amount_Pct_of_Capital", "Issued_Principal_M"]]


def returns_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean return (% of initial capital over the run) per scenario x capital x lender, with win counts."""
    d = df.copy()
    d["Ret"] = _pct(d["Return_On_Initial_Capital"])
    t = d.groupby(["Default_Scenario", "Capital_Run", "Financier"]).agg(
        Return_Pct=("Ret", "mean"), Wins=("Is_Winner", "sum"), Seeds=("Seed", "nunique")).reset_index()
    t["Capital"] = t.Capital_Run.map(_cap_label)
    return t


def winner_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per scenario x capital: who wins most seeds, the winner's return, the RL's return and rank, RL vs best/SimpleUtil."""
    rt = returns_table(df)
    learners = sorted(df.loc[df.APR_Strategy.isin(LEARNER_STRATEGIES), "Financier"].unique())
    rows = []
    for (s, c), g in rt.groupby(["Default_Scenario", "Capital_Run"]):
        g = g.sort_values("Return_Pct", ascending=False).reset_index(drop=True)
        top_wins = g.sort_values(["Wins", "Return_Pct"], ascending=False).iloc[0]
        row = dict(Default_Scenario=s, Capital=_cap_label(c), Seeds=int(g.Seeds.max()),
                   Winner_by_wins=f"{top_wins.Financier} ({int(top_wins.Wins)}/{int(top_wins.Seeds)})",
                   Best_mean_return=f"{g.loc[0, 'Financier']} ({g.loc[0, 'Return_Pct']:.2f}%)")
        for L in learners:
            rr = g[g.Financier == L]
            if rr.empty:
                continue
            rank = int(rr.index[0]) + 1
            row[f"{L} return %"] = float(rr.Return_Pct.iloc[0])
            row[f"{L} rank"] = f"{rank}/{len(g)}"
            row[f"{L} wins"] = int(rr.Wins.iloc[0])
            row[f"{L} minus best %"] = float(rr.Return_Pct.iloc[0] - g.Return_Pct.iloc[0])
            su = g[g.Financier.str.startswith("Fin_SimpleUtil")]
            if not su.empty:
                row[f"{L} minus SimpleUtil %"] = float(rr.Return_Pct.iloc[0] - su.Return_Pct.iloc[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["Default_Scenario", "Capital"], key=lambda s: _scen_sort(s) if s.name == "Default_Scenario" else s.map(lambda x: float(x[:-1]))).reset_index(drop=True)


def by_scenario_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per scenario (capitals pooled) and overall: mean return per lender and number of cells/seeds won."""
    d = df.copy()
    d["Return_Pct"] = _pct(d["Return_On_Initial_Capital"])
    parts = []
    for scen, g in list(d.groupby("Default_Scenario")) + [("ALL", d)]:
        t = g.groupby("Financier").agg(Return_Pct=("Return_Pct", "mean"), Wins=("Is_Winner", "sum"),
                                       Runs=("Is_Winner", "size")).reset_index()
        t["Win_Share_Pct"] = 100 * t.Wins / max(1, t.Wins.sum())
        t.insert(0, "Scenario", scen)
        parts.append(t.sort_values("Return_Pct", ascending=False))
    out = pd.concat(parts, ignore_index=True)
    out["_o"] = _scen_sort(out.Scenario.replace({"ALL": "zzz"}))
    return out.sort_values(["_o"], kind="stable").drop(columns="_o").reset_index(drop=True)


def winner_terms(df: pd.DataFrame) -> pd.DataFrame:
    """Terms of every lender in every cell (what it charged, lent, lost), winners flagged: the 'why it won' table."""
    d = df.copy()
    d["Return_Pct"] = _pct(d["Return_On_Initial_Capital"])
    g = d.groupby(["Default_Scenario", "Capital_Run", "Financier"]).agg(
        Return_Pct=("Return_Pct", "mean"), Wins=("Is_Winner", "sum"),
        Avg_APR=("Average_APR", "mean"), Offered_APR=("Average_Offered_APR", "mean"),
        Avg_Utilisation_Pct=("Average_Utilization", lambda x: 100 * x.mean()),
        Loans=("Loans_Issued", "mean"), Issued_M=("Total_Issued_Principal", lambda x: x.mean() / 1e6),
        Default_Count_Pct=("Default_Count_Rate", lambda x: 100 * x.mean()),
        Default_Amount_Pct_of_Issued=("Default_Amount_To_Issued_Rate", lambda x: 100 * x.mean()),
        Final_APR=("Final_APR", "mean"),
    ).reset_index()
    g["Capital"] = g.Capital_Run.map(_cap_label)
    g["Winner_in_cell"] = ""
    for (s, c), idx in g.groupby(["Default_Scenario", "Capital_Run"]).groups.items():
        sub = g.loc[idx]
        g.loc[sub.sort_values(["Wins", "Return_Pct"], ascending=False).index[0], "Winner_in_cell"] = "WINNER"
    g = g.sort_values(["Default_Scenario", "Capital_Run", "Return_Pct"], ascending=[True, True, False],
                      key=lambda s: _scen_sort(s) if s.name == "Default_Scenario" else s)
    return g[["Default_Scenario", "Capital", "Financier", "Winner_in_cell", "Return_Pct", "Wins", "Avg_APR", "Avg_Utilisation_Pct",
              "Loans", "Issued_M", "Default_Count_Pct", "Default_Amount_Pct_of_Issued", "Final_APR"]].reset_index(drop=True)


def why_sentences(df: pd.DataFrame) -> list[str]:
    """One plain sentence per scenario x capital cell comparing the winner with the best learner."""
    terms = winner_terms(df)
    learners = set(df.loc[df.APR_Strategy.isin(LEARNER_STRATEGIES), "Financier"])
    out = []
    for (s, c), g in terms.groupby(["Default_Scenario", "Capital"], sort=False):
        w = g[g.Winner_in_cell == "WINNER"].iloc[0]
        line = (f"- **{s}, {c}**: **{w.Financier}** won (mean return {w.Return_Pct:.2f}%): average APR {w.Avg_APR:.1f}%, "
                f"{w.Loans:.0f} loans, utilisation {w.Avg_Utilisation_Pct:.0f}%, defaults {w.Default_Count_Pct:.1f}% of loans.")
        rl = g[g.Financier.isin(learners) & (g.Financier != w.Financier)]
        for _, r in rl.iterrows():
            line += (f" {r.Financier}: return {r.Return_Pct:.2f}%, APR {r.Avg_APR:.1f}%, {r.Loans:.0f} loans, "
                     f"utilisation {r.Avg_Utilisation_Pct:.0f}%, defaults {r.Default_Count_Pct:.1f}%.")
        out.append(line)
    return out


def ladder_summary(lad: pd.DataFrame) -> pd.DataFrame:
    """Ladder exploration (start in the middle; rejected bid -> down, accepted bid -> up): one row per learner x cell."""
    if lad is None or lad.empty:
        return pd.DataFrame()
    lad = lad.copy()
    lad["key"] = lad["key"].astype(float)
    lad["day"] = pd.to_numeric(lad["day"], errors="coerce")
    rows = []
    for (lender, scen, cap, seed), g in lad.groupby(["lender", "scenario", "capital_m", "seed"]):
        acc = g[g.chosen == "accepted"].key
        rows.append({"lender": lender, "scenario": scen, "capital_m": cap, "seed": seed, "steps": len(g),
                     "end_day": g.day.max(), "start_apr": g.key.iloc[0],
                     "final_apr": acc.max() if len(acc) else g.key.min(),
                     "path": " > ".join(f"{k:g}{'+' if c == 'accepted' else '-'}" for k, c in zip(g.key, g.chosen))})
    r = pd.DataFrame(rows)
    out = r.groupby(["lender", "scenario", "capital_m"]).agg(
        Seeds=("seed", "nunique"), Mean_steps=("steps", "mean"), Mean_end_day=("end_day", "mean"),
        Mean_final_APR=("final_apr", "mean"), Example_path=("path", "first")).reset_index()
    return out


# ----------------------------------------------------------------------------------------------- Q progression
def q_progress_tables(qp: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Seed-averaged Q per key over time for every learner x scenario x capital (wide: one column per key)."""
    out: dict[str, pd.DataFrame] = {}
    if qp.empty:
        return out
    qp = qp.copy()
    qp["key"] = qp["key"].astype(str)
    for (lender, kind), g in qp.groupby(["lender", "kind"]):
        g = g[g.day.astype(str) != "final"].copy()
        g["day"] = g["day"].astype(float)
        keys = sorted(g.key.unique(), key=lambda k: (float(k) if k.replace(".", "", 1).lstrip("-").isdigit() else 1e9, k))
        wide_q = g.pivot_table(index=["scenario", "capital_m", "day"], columns="key", values="q", aggfunc="mean").reindex(columns=keys)
        wide_n = g.pivot_table(index=["scenario", "capital_m", "day"], columns="key", values="visits", aggfunc="mean").reindex(columns=keys)
        wide_q.columns = [f"Q[{k}]" for k in keys]
        wide_n.columns = [f"visits[{k}]" for k in keys]
        t = pd.concat([wide_q, wide_n], axis=1).reset_index()
        t["Greedy_key"] = wide_q.reset_index(drop=True).idxmax(axis=1).str[2:-1]
        out[lender] = t
    return out


def rl50_blocks(qp: pd.DataFrame) -> pd.DataFrame:
    """For the 50-day learner: APR held in each block (share of seeds) and the block reward, per scenario x capital."""
    g = qp[qp.kind.isin(["rl50", "cohort10"]) & (qp.day.astype(str) != "final") & (qp.chosen.notna()) & (qp.chosen.astype(str) != "")]
    if g.empty:
        return pd.DataFrame()
    g = g[(g.kind == "rl50") | (g.key.astype(str) == g.chosen.astype(str))]    # cohort: the held action's own reward
    g = g.drop_duplicates(["lender", "seed", "capital_m", "scenario", "day"])
    g = g.assign(day=g.day.astype(float), held=g.chosen.astype(float), reward=pd.to_numeric(g.reward, errors="coerce"))
    t = g.groupby(["lender", "scenario", "capital_m", "day"]).agg(
        Mean_APR_held=("held", "mean"), Block_reward_pct=("reward", lambda x: 100 * x.mean()), Seeds=("seed", "nunique")).reset_index()
    return t


def _checkpoints(days: list[float], n: int = 12) -> list[float]:
    days = sorted(set(days))
    if len(days) <= n:
        return days
    idx = sorted({int(round(i)) for i in np.linspace(0, len(days) - 1, n)})
    return [days[i] for i in idx]


def plot_q(qp: pd.DataFrame, path: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    if qp.empty:
        return made
    qp = qp[qp.day.astype(str) != "final"].copy()
    qp["day"] = qp["day"].astype(float)
    qp["key"] = qp["key"].astype(str)
    for lender, g in qp.groupby("lender"):
        scens = sorted(g.scenario.unique(), key=lambda x: SCENARIO_ORDER.index(x) if x in SCENARIO_ORDER else 99)
        caps = sorted(g.capital_m.unique())
        fig, axes = plt.subplots(len(scens), len(caps), figsize=(4.2 * len(caps), 3.0 * len(scens)), squeeze=False, sharex="col")
        keys = sorted(g.key.unique(), key=lambda k: (float(k) if k.replace(".", "", 1).lstrip("-").isdigit() else 1e9, k))
        cmap = plt.get_cmap("viridis", max(2, len(keys)))
        for i, s in enumerate(scens):
            for j, c in enumerate(caps):
                ax = axes[i][j]
                sub = g[(g.scenario == s) & (g.capital_m == c)]
                for k_i, k in enumerate(keys):
                    m = sub[sub.key == k].groupby("day").q.mean() * 100
                    if not m.empty:
                        ax.plot(m.index, m.values, lw=1.6, color=cmap(k_i), label=f"{k}")
                ax.axhline(0, color="grey", lw=0.6)
                ax.set_title(f"{s.replace('_default', '')}, {c:g}M", fontsize=9)
                if j == 0:
                    ax.set_ylabel("Q (% on native scale)")
                if i == len(scens) - 1:
                    ax.set_xlabel("day")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper right", fontsize=7, title="key", ncol=1)
        fig.suptitle(f"Q-table progression: {lender} (mean over seeds)", fontsize=11)
        fig.tight_layout(rect=(0, 0, 0.94, 0.96))
        p = path.with_name(f"{path.stem}_{lender}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


QUICK_ROWS = 12


def _q_markdown(qtabs: dict, blocks: pd.DataFrame, n_rows: int) -> list[str]:
    """Q tables per learner x scenario x capital (n_rows checkpoints), plus the APR held / reward per block."""
    def order(kv):
        return (SCENARIO_ORDER.index(kv[0][0]) if kv[0][0] in SCENARIO_ORDER else 99, kv[0][1])
    out: list[str] = []
    if not qtabs and blocks.empty:
        return ["_No Q-progression file was found (run without design_config.STAGE1_REPORT, or only fixed/rule lenders)._\n"]
    for lender, t in qtabs.items():
        out.append(f"### {lender}\n")
        qcols = [c for c in t.columns if c.startswith("Q[")]
        vcols = [c for c in t.columns if c.startswith("visits[")]
        for (s, c), g in sorted(t.groupby(["scenario", "capital_m"], sort=False), key=order):
            cps = _checkpoints(list(g.day), n_rows)
            sub = g[g.day.isin(cps)].copy()
            show = sub[["day"] + qcols + ["Greedy_key"]].copy()
            for q in qcols:
                show[q] = 100 * show[q]
            out.append(f"**{s}, {c:g}M** (visits at the end: "
                       + ", ".join(f"{v[7:-1]}={np.nan_to_num(g.iloc[-1][v]):.0f}" for v in vcols) + ")\n")
            out.append(_md(show, {q: "{:.3f}" for q in qcols} | {"day": "{:.0f}"}))
    if not blocks.empty:
        for lender, bl in blocks.groupby("lender"):
            out.append(f"### {lender}: APR held and reward in each block (mean over seeds)\n")
            for (s, c), g in sorted(bl.groupby(["scenario", "capital_m"], sort=False), key=order):
                keep = set(_checkpoints(list(g.day), n_rows))
                sub = g[g.day.isin(keep)][["day", "Mean_APR_held", "Block_reward_pct"]].copy()
                out.append(f"**{s}, {c:g}M**\n")
                out.append(_md(sub, {"day": "{:.0f}", "Mean_APR_held": "{:.2f}", "Block_reward_pct": "{:.3f}"}))
    return out


# ----------------------------------------------------------------------------------------------- main entry
def build(summary_path, qprogress=None, days=None, meta: dict | None = None, out_prefix=None, stage: str = "Stage 1") -> Path:
    summary_path = Path(summary_path)
    df = pd.read_excel(summary_path)
    meta = dict(meta or {})
    if days:
        meta["days"] = days
    prefix = Path(out_prefix) if out_prefix else summary_path.with_name(summary_path.name.replace("_summary.xlsx", ""))
    qp = _read_progress(qprogress)
    ladder = qp[qp.kind == "ladder"].copy() if (not qp.empty and "kind" in qp) else pd.DataFrame()
    if not qp.empty and "kind" in qp:
        qp = qp[qp.kind != "ladder"].copy()
    ladder_tab = ladder_summary(ladder)

    details = run_details(df, meta)
    scen = scenario_table(df)
    wins = winner_table(df)
    bysc = by_scenario_table(df)
    terms = winner_terms(df)
    qtabs = q_progress_tables(qp)
    blocks = rl50_blocks(qp) if not qp.empty else pd.DataFrame()
    try:
        pngs = plot_q(qp, Path(str(prefix) + "_qprogress.png")) if not qp.empty else []
    except Exception as exc:   # e.g. matplotlib not installed: the tables are still written
        print(f"[report] charts skipped ({exc!r}); install with: pip install matplotlib", flush=True)
        pngs = []

    # --- markdown
    md = [f"# {stage} report: {prefix.name}\n"]
    md.append("## 1. Run details\n")
    md.append(_md(details))
    md.append("## 2. System utilisation and default rate (mean over seeds)\n")
    md.append("Utilisation = share of all lender capital on loan, averaged over the run. Default count % = defaulted loans / issued loans "
              "(all lenders). Default amount % of issued = unpaid principal / issued principal. % of capital = unpaid principal / total initial capital.\n")
    md.append(_md(scen, {"System_Utilisation": "{:.1f}", "Default_Count_Pct": "{:.2f}", "Default_Amount_Pct_of_Issued": "{:.3f}",
                         "Default_Amount_Pct_of_Capital": "{:.2f}", "Issued_Principal_M": "{:,.0f}"}))
    md.append("## 3. Winner per scenario and capital\n")
    md.append("Winner = lender with the most seed-wins (final capital highest) in that cell. Returns are % of initial capital over the whole run, mean over seeds.\n")
    md.append(_md(wins))
    md.append("## 4. Returns by scenario (capitals pooled) and overall\n")
    md.append(_md(bysc, {"Win_Share_Pct": "{:.1f}", "Wins": "{:.0f}", "Runs": "{:.0f}"}))
    md.append("## 5. Winner terms: what each lender charged, lent and lost\n")
    md.append("\n".join(why_sentences(df)) + "\n")
    md.append("\nFull per-lender terms for every cell are in the xlsx sheet `Terms`.\n")
    md.append("## 6. Q-table progression\n")
    md.append(f"Q values are reported on each learner's native scale, mean over seeds, at {QUICK_ROWS} evenly spaced checkpoints per cell. "
              "Every logged step (every 10 days for smooth RL, every decision for the 50-day and cohort learners) is in "
              f"`{prefix.name}_qtables.md` and in the xlsx sheets `Q_*`.\n")
    md.extend(_q_markdown(qtabs, blocks, QUICK_ROWS))
    if not ladder_tab.empty:
        md.append("\n## 7. Exploration ladder (start in the middle of the APR grid)\n")
        md.append("A period with no loan won moves the search one APR down; a period with a loan won moves it one step up. "
                  "In the path, `+` = loans won and `-` = no loan won. The ladder-only rule fixes the highest accepted APR "
                  "after search and makes no Q updates; learner variants may continue with Q-based selection.\n")
        md.append(_md(ladder_tab, {"Mean_steps": "{:.1f}", "Mean_end_day": "{:.1f}", "Mean_final_APR": "{:.1f}"}))
    if pngs:
        md.append("\nCharts: " + ", ".join(p.name for p in pngs) + "\n")
    md_path = Path(str(prefix) + "_report.md")
    md_path.write_text("\n".join(md), encoding="utf-8")
    if qtabs or not blocks.empty:
        full = [f"# {stage} Q-tables, every logged step: {prefix.name}\n", "Q values use each learner's native scale; the wholesaler screener uses cumulative absolute profit.\n"]
        full.extend(_q_markdown(qtabs, blocks, 10 ** 9))
        Path(str(prefix) + "_qtables.md").write_text("\n".join(full), encoding="utf-8")

    # --- xlsx
    xl = Path(str(prefix) + "_report.xlsx")
    try:
        import xlsxwriter  # noqa: F401
        _engine = "xlsxwriter"
    except ImportError:
        _engine = "openpyxl"
    with pd.ExcelWriter(xl, engine=_engine) as w:
        details.to_excel(w, sheet_name="Run_details", index=False)
        scen.to_excel(w, sheet_name="System_by_scenario", index=False)
        wins.to_excel(w, sheet_name="Winner_by_cell", index=False)
        bysc.to_excel(w, sheet_name="Returns_by_scenario", index=False)
        terms.to_excel(w, sheet_name="Terms", index=False)
        for lender, t in qtabs.items():
            t.to_excel(w, sheet_name=("Q_" + lender.replace("Fin_", ""))[:31], index=False)
        if not blocks.empty:
            blocks.to_excel(w, sheet_name="RL50_blocks", index=False)
        if not ladder_tab.empty:
            ladder_tab.to_excel(w, sheet_name="Ladder", index=False)
        if not qp.empty:
            qp.to_excel(w, sheet_name="Q_all_rows", index=False) if len(qp) < 1_000_000 else None
    print(f"{stage} report -> {md_path}\n                  {xl}" + "".join(f"\n                  {p}" for p in pngs), flush=True)
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--qprogress", nargs="*", default=None, help="Q-progress csv file(s) or glob(s)")
    ap.add_argument("--days", type=int, default=None)
    a = ap.parse_args()
    build(a.summary, a.qprogress, a.days)


if __name__ == "__main__":
    main()

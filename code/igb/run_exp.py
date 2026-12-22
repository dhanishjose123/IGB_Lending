#!/usr/bin/env python
"""Run the configurable APR-side finance-policy comparison."""

from __future__ import annotations

import os
from pathlib import Path
import time

import pandas as pd

import design_config as cfg
from egt_apr_simulation import Financier, run_simulation, save_q_tables, write_excel

CAPITALS_TO_RUN = list(cfg.CAPITALS_TO_RUN)

# --- Borrower-screening settings (editable) -------------------------------
# RL screening values selected by the Stage 3 re-tuning on the 2M/6M/12M grid.
# The earlier Stage 4 run used 0.10 / 0.70 / 0.05.
BORROWER_RL_ALPHA = cfg.BORROWER_ALPHA
BORROWER_RL_GAMMA = cfg.BORROWER_GAMMA
BORROWER_RL_EPSILON = cfg.BORROWER_EPSILON_INITIAL

# Chance that a medium- or high-stress borrower is hit by a shock on each
# financed loan. 1.0 is the original setting (a shock on every loan).
# Lower values give a robustness test with intermittent shocks.
MEDIUM_SHOCK_PROBABILITY = 1.0
HIGH_SHOCK_PROBABILITY = 1.0

# --- Saving and resuming (editable) -----------------------------------------
# Save locally after every seed before attempting the possibly cloud-backed
# output drive. Resume reads the most complete available checkpoint.
# ADDED 2026-11-14: the checkpoint match is by SEED NUMBER ONLY (see
# _load_checkpoint / the done_seeds logic below), and FALLBACK_OUTPUT_DIR is a
# single folder shared by every invocation of this script on this machine --
# not scoped per output tag, per experiment, or per days/capital/scenario. A
# caller that runs many independent cells reusing the same seed (e.g. a grid
# sweep) can have a later cell silently "resume" from -- and just replay --
# an unrelated earlier cell's checkpoint. Set EGT_RESUME_FROM_CHECKPOINT=0 in
# the environment to disable resume for such a caller; default is unchanged.
RESUME_FROM_CHECKPOINT = os.environ.get("EGT_RESUME_FROM_CHECKPOINT", "1") == "1"      # skip seeds already saved in an earlier, interrupted run
FALLBACK_OUTPUT_DIR = Path.home() / "finance_EGT_checkpoints"
SAVE_RETRIES = 6
SAVE_RETRY_WAIT_SECONDS = 20

WRITE_DETAILED_SIMULATION_EXCEL = False
SAVE_Q_TABLES = False
Q_TABLE_OUTPUT_DIR = Path("trained_q_tables")
REPORT_OUTPUT_PATH = Path("multiple_capitals_report.txt")
SUMMARY_OUTPUT_PATH = Path("summary_across_capitals.xlsx")
DETAILED_EXCEL_PREFIX = "simulation_results"

# Random seeds. Tuning used seeds 42, 123, 456 and 777 (Stages 1-3), and
# scorecard training used 9001-9006 and 9101-9103. The 30 seeds below do not
# include any of them, so Stage 4 is a held-out evaluation.
SEEDS_TO_RUN = [
    789, 1011, 1213, 1415, 1617,
    1819, 2021, 2223, 2425, 2627,
    2829, 3031, 3233, 3435, 3637,
    3839, 4041, 4243, 4445, 4647,
    4849, 5051, 5253, 5455, 5657,
    5859, 6061, 6263, 6465, 6667,
]

BORROWER_MARGIN = cfg.BORROWER_MARGIN

# Loan tenor (in days), drawn uniformly per loan. Read from design_config.py
# (the single source of truth as of 2026-10-23) so every script that reads
# this module global stays in sync automatically. A scenario in
# DEFAULT_SCENARIOS_TO_RUN can still override this with its own
# "borrower_tenor_range" key (same pattern as medium/high_shock_probability
# below); scenarios that don't set one keep this default.
BORROWER_TENOR_RANGE: tuple[int, int] = cfg.BORROWER_TENOR_RANGE
BORROWER_REQUEST_TIMEOUT_RANGE: tuple[int, int] = cfg.BORROWER_REQUEST_TIMEOUT_RANGE

# Loan size (Rs), drawn uniformly per loan. Also from design_config.py.
BORROWER_LOT_AMOUNT_RANGE: tuple[float, float] = cfg.BORROWER_LOT_AMOUNT_RANGE

DEFAULT_SCENARIOS_TO_RUN = cfg.DEFAULT_SCENARIOS_TO_RUN

# REMOVED 2026-10-27: this used to be a hardcoded 6-36% / 31-action grid that
# silently overrode design_config.APR_ACTIONS (3-15%, 13 actions) in every
# run_simulation() call below, so the manuscript's stated action space never
# matched what actually ran. The APR action grid now always comes from
# design_config.py (cfg.APR_ACTIONS) -- the pure_rl_apr_action_sets argument
# is no longer passed, so run_simulation()'s own default (cfg.APR_ACTIONS)
# applies everywhere. FINE_ACTIONS is kept as an alias purely so other
# scripts that still reference run_exp.FINE_ACTIONS don't break on import;
# it is no longer used to override anything.
FINE_ACTIONS = cfg.APR_ACTIONS
BORROWER_PREMIUM_ACTIONS = cfg.BORROWER_PREMIUM_ACTIONS

# Default lineup now lives in design_config.py (cfg.BASE_FINANCIERS) -- always
# take it from there rather than redefining it here, same as the APR action
# grid above. list(...) copies it so a script overriding run_exp.BASE_FINANCIERS
# in place doesn't mutate design_config.py's own list.
BASE_FINANCIERS = list(cfg.BASE_FINANCIERS)
FINANCIER_NAMES = [financier_name for financier_name, _, _ in BASE_FINANCIERS]
APR_STRATEGIES = [apr_strategy for _, apr_strategy, _ in BASE_FINANCIERS]
WHOLESALER_POLICIES = [wholesaler_policy for _, _, wholesaler_policy in BASE_FINANCIERS]
# Derived from BASE_FINANCIERS instead of a separately hardcoded name set, so
# it can never drift out of sync with which financiers actually use pure_rl.
PURE_RL_FINANCIERS = {
    financier_name for financier_name, apr_strategy, _ in BASE_FINANCIERS
    if apr_strategy == "pure_rl"
}
BASE_APRS = [6.0] * len(PURE_RL_FINANCIERS) + [6.0, 10.0, 14.0, 20.0]


def money(value: float) -> str:
    return f"{value:,.2f}"


def pct(value: float) -> str:
    return f"{100.0 * value:,.2f}%"


def finite_float(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if pd.isna(result):
        return default
    return result


def decision_counts(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    return (
        results.pivot_table(
            index="financier",
            columns="decision",
            values="borrower",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )


def summarize(frames: dict[str, pd.DataFrame], capital: float, default_scenario: dict[str, object]) -> str:
    summary = frames["Financier_Summary"].copy()
    history = frames["Financier_History"].copy()
    loans = frames["Loans"].copy()
    results = frames["Results"].copy()

    hist_metrics = (
        history.groupby("financier").agg(
            average_utilization=("utilization", "mean"),
            max_utilization=("utilization", "max"),
            average_apr=("new_apr", "mean"),
            apr_volatility=("new_apr", "std"),
            average_payoff=("payoff", "mean"),
        )
        if not history.empty and "financier" in history.columns
        else pd.DataFrame()
    )
    loan_metrics = (
        loans.groupby("financier").agg(
            total_issued_principal=("amount", "sum"),
            principal_paid=("principal_paid", "sum"),
            interest_income=("interest_paid", "sum"),
            penalty_income=("penalty_paid", "sum"),
            average_projected_apr_rl_reward=("projected_apr_rl_reward", "mean"),
            average_realized_apr_rl_reward=("realized_apr_rl_reward", "mean"),
            average_opportunity_loss_at_issue=("opportunity_loss_at_issue", "mean"),
        )
        if not loans.empty and "financier" in loans.columns
        else pd.DataFrame()
    )
    if not loan_metrics.empty:
        loan_metrics["default_amount"] = (
            loan_metrics["total_issued_principal"] - loan_metrics["principal_paid"]
        ).clip(lower=0.0)
        loan_metrics["default_amount_to_issued_rate"] = (
            loan_metrics["default_amount"] / loan_metrics["total_issued_principal"].clip(lower=1.0)
        )
        loan_metrics = loan_metrics.drop(
            columns=[
                column
                for column in (
                    "total_issued_principal",
                    "default_amount",
                    "default_amount_to_issued_rate",
                )
                if column in summary.columns
            ]
        )
    decisions = decision_counts(results)
    merged = summary.set_index("financier").join(hist_metrics, how="left").join(loan_metrics, how="left")
    if not decisions.empty:
        merged = merged.join(decisions.set_index("financier"), how="left")

    total_initial = capital * len(summary)
    total_final = float(summary["final_capital"].sum())
    total_loans = float(summary["loans_issued"].sum())
    total_defaults = float(summary["defaults"].sum())
    total_issued_principal = float(loans["amount"].sum()) if not loans.empty else 0.0
    total_principal_paid = float(loans["principal_paid"].sum()) if not loans.empty else 0.0
    total_default_amount = max(0.0, total_issued_principal - total_principal_paid)
    overall_default_amount_rate = (
        total_default_amount / total_issued_principal if total_issued_principal else 0.0
    )

    reward_variant = getattr(Financier, "_reward_variant", "A")
    reward_description = {
        "A": "projected reward at issue plus realised reward at closure",
        "B": "realised reward at closure only; projected reward retained as a diagnostic",
        "C": "projected reward at issue only",
        "D": "realised reward applied twice at closure",
        "E": "scaled projected reward at issue plus realised reward at closure",
        "F": "projected and realised rewards both applied at closure",
        "G": "scaled projected reward at issue with contribution-preserving realised correction at closure",
    }.get(reward_variant, f"reward variant {reward_variant}")
    cohort_methods = set(summary["apr_strategy"]).intersection(
        {"rl_cohort_10day", "rl_cohort_5day", "rl_cohort_mean_loan_return", "rl_cohort_mean_util3", "rl_cohort_mean_curve", "rl_cohort_recency_loan_return", "rl_cohort_delayed_ucb", "rl_cohort_delayed_ucb_recency"}
    )
    if cohort_methods:
        reward_line = (
            "APR learning reward (cohort learners): closed-loan profit is assigned "
            "to the issue-time APR; cumulative-profit learners sum profit / initial capital, "
            "while loan-return learners use arithmetic or recency-weighted "
            "means of each closed loan's profit / principal; delayed UCB also "
            "tracks outstanding loans for action selection"
        )
    else:
        reward_line = f"APR learning reward (Variant {reward_variant}): {reward_description}"
    lines = [
        f"APR-side comparison with capital = {capital:,.2f}",
        "Wholesaler policies: " + ", ".join(f"{name}={policy}" for name, _, policy in BASE_FINANCIERS),
        f"Defaults enabled: {not bool(default_scenario.get('disable_defaults', False))}",
        f"Default scenario: {default_scenario['name']}",
        "Borrower margin: current simulator setting",
        reward_line,
        f"Days: {cfg.DAYS}",
        f"Seed: {default_scenario.get('seed', 42)}",
        "",
        f"Total initial capital: {money(total_initial)}",
        f"Total final capital: {money(total_final)}",
        f"Total net profit: {money(total_final - total_initial)}",
        f"Total return on initial capital: {pct((total_final - total_initial) / total_initial) if total_initial else '0.00%'}",
        f"Total loans issued: {int(total_loans):,}",
        f"Total defaults: {int(total_defaults):,}",
        f"System default rate: {pct(total_defaults / total_loans if total_loans else 0.0)}",
        f"Total issued principal: {money(total_issued_principal)}",
        f"Total default amount: {money(total_default_amount)}",
        f"Overall default amount / total issued principal: {pct(overall_default_amount_rate)}",
        f"Overall average utilization: {pct(float(history['utilization'].mean())) if not history.empty else '0.00%'}",
        f"Overall average APR: {float(history['new_apr'].mean()) if not history.empty else 0.0:,.2f}%",
        "",
        "Financier metrics:",
    ]

    for financier, row in merged.sort_values("final_capital", ascending=False).iterrows():
        loans_issued = finite_float(row.get("loans_issued", 0.0))
        defaults = finite_float(row.get("defaults", 0.0))
        final_capital = finite_float(row.get("final_capital", capital), capital)
        net_profit = final_capital - capital
        total_issued = finite_float(row.get("total_issued_principal", 0.0))
        default_amount = finite_float(row.get("default_amount", 0.0))
        default_amount_rate = finite_float(row.get("default_amount_to_issued_rate", 0.0))
        lines.extend(
            [
                "-" * 96,
                f"Financier: {financier}",
                f"Strategy: {row.get('apr_strategy', 'N/A')}",
                f"Wholesaler policy: {row.get('wholesaler_policy', 'N/A')}",
                f"Final capital: {money(final_capital)}",
                f"Net profit: {money(net_profit)}",
                f"Return on initial capital: {pct(net_profit / capital) if capital else '0.00%'}",
                f"Loans issued: {int(loans_issued):,}",
                f"Total issued principal: {money(total_issued)}",
                f"Market share by loan count: {pct(loans_issued / total_loans if total_loans else 0.0)}",
                f"Defaults: {int(defaults):,}",
                f"Default rate: {pct(defaults / loans_issued if loans_issued else 0.0)}",
                f"Default amount: {money(default_amount)}",
                f"Default amount / total issued principal: {pct(default_amount_rate)}",
                f"Average utilization: {pct(finite_float(row.get('average_utilization', 0.0)))}",
                f"Max utilization: {pct(finite_float(row.get('max_utilization', 0.0)))}",
                f"Average APR: {finite_float(row.get('average_apr', 0.0)):,.2f}%",
                f"APR volatility: {finite_float(row.get('apr_volatility', 0.0)):,.2f}",
                f"Final APR: {finite_float(row.get('final_apr', 0.0)):,.2f}%",
                f"Average payoff: {finite_float(row.get('average_payoff', 0.0)):,.6f}",
                f"Average projected APR-RL reward: {finite_float(row.get('average_projected_apr_rl_reward', 0.0)):,.6f}",
                f"Average realized APR-RL reward: {finite_float(row.get('average_realized_apr_rl_reward', 0.0)):,.6f}",
                f"Average opportunity loss at issue: {money(finite_float(row.get('average_opportunity_loss_at_issue', 0.0)))}",
                f"Interest income: {money(finite_float(row.get('interest_income', 0.0)))}",
                f"Penalty income: {money(finite_float(row.get('penalty_income', 0.0)))}",
                f"Profit per loan: {money(net_profit / loans_issued if loans_issued else 0.0)}",
                f"Financier rejections: {int(finite_float(row.get('FINANCIER_REJECTED', 0.0))):,}",
                f"Wholesaler rejections: {int(finite_float(row.get('WHOLESALER_REJECTED', 0.0))):,}",
            ]
        )
    return "\n".join(lines) + "\n"


def _save_pair(report_text: str, summary_df: pd.DataFrame, report_path: Path, summary_path: Path) -> None:
    """Stage both files, then replace each destination atomically."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_tmp = report_path.with_suffix(report_path.suffix + ".tmp")
    report_tmp.write_text(report_text, encoding="utf-8")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the Excel extension so pandas can select its writer engine.
    summary_tmp = summary_path.with_name(summary_path.stem + ".tmp" + summary_path.suffix)
    summary_df.to_excel(summary_tmp, index=False)
    summary_tmp.replace(summary_path)
    report_tmp.replace(report_path)


def _write_outputs(
    all_reports: list[str],
    summary_data: list[dict],
    report_path: Path,
    summary_excel_path: Path,
    *,
    checkpoint_label: str | None = None,
) -> tuple[Path, Path]:
    """Write the combined text report and summary Excel to disk.

    Used both as the final write (checkpoint_label=None) and as an
    intermediate checkpoint after each seed finishes. Files are written
    individually atomically. Save locally first, then retry the target
    drive. Stop with an explicit error if neither location can be saved.
    """
    report_text = "\n".join(all_reports)
    summary_df = pd.DataFrame(summary_data)

    saved_to = None
    fallback_report = FALLBACK_OUTPUT_DIR / report_path.name
    fallback_summary = FALLBACK_OUTPUT_DIR / summary_excel_path.name
    try:
        _save_pair(report_text, summary_df, fallback_report, fallback_summary)
        saved_to = (fallback_report, fallback_summary)
    except OSError as exc:
        print(f"[save warning] local checkpoint failed ({exc}); trying the output drive.", flush=True)

    primary_saved = False
    for attempt in range(1, SAVE_RETRIES + 1):
        try:
            _save_pair(report_text, summary_df, report_path, summary_excel_path)
            saved_to = (report_path, summary_excel_path)
            primary_saved = True
            break
        except OSError as exc:
            print(
                f"[save warning] attempt {attempt}/{SAVE_RETRIES} failed ({exc}). "
                f"Waiting {SAVE_RETRY_WAIT_SECONDS} s...",
                flush=True,
            )
            time.sleep(SAVE_RETRY_WAIT_SECONDS)
    if saved_to is None:
        raise OSError("Checkpoint could not be saved to either the local folder or the output drive.")
    if not primary_saved:
        print(
            f"[save warning] could not write to {summary_excel_path}. "
            f"Progress is safe in {FALLBACK_OUTPUT_DIR}; continuing from the local checkpoint.",
            flush=True,
        )

    if checkpoint_label:
        print(
            f"[checkpoint] {checkpoint_label}: progress saved "
            f"({len(summary_data)} financier-rows across "
            f"{len(summary_df[['Seed', 'Capital_Run', 'Default_Scenario']].drop_duplicates())} runs) -> "
            f"{saved_to[1]}",
            flush=True,
        )
    return saved_to


def _load_checkpoint(report_path: Path, summary_path: Path) -> tuple[list[dict], str]:
    """Return rows and report text from the most complete saved checkpoint (main or fallback)."""
    best_rows: list[dict] = []
    best_report = ""
    for folder_report, folder_summary in (
        (report_path, summary_path),
        (FALLBACK_OUTPUT_DIR / report_path.name, FALLBACK_OUTPUT_DIR / summary_path.name),
    ):
        try:
            if not folder_summary.exists():
                continue
            rows = pd.read_excel(folder_summary).to_dict("records")
            if len(rows) > len(best_rows):
                best_rows = rows
                best_report = folder_report.read_text(encoding="utf-8") if folder_report.exists() else ""
        except (OSError, ValueError) as exc:
            print(f"[resume warning] could not read {folder_summary}: {exc}", flush=True)
    return best_rows, best_report


def main() -> None:
    all_reports = []
    summary_data = []
    # Every retained stage reads the learning parameters from design_config.
    # Non-RL strategies ignore these values, so a single aligned vector is
    # clearer and cannot drift when lender names change.
    apr_alphas = [cfg.APR_ALPHA] * len(FINANCIER_NAMES)
    apr_gammas = [cfg.APR_GAMMA] * len(FINANCIER_NAMES)
    apr_epsilons = [cfg.APR_EPSILON_INITIAL] * len(FINANCIER_NAMES)
    total_runs = len(CAPITALS_TO_RUN) * len(DEFAULT_SCENARIOS_TO_RUN) * len(SEEDS_TO_RUN)
    runs_per_seed = len(CAPITALS_TO_RUN) * len(DEFAULT_SCENARIOS_TO_RUN)
    completed_runs = 0
    session_runs = 0
    start_time = time.perf_counter()

    done_seeds: set[int] = set()
    if RESUME_FROM_CHECKPOINT:
        saved_rows, saved_report = _load_checkpoint(REPORT_OUTPUT_PATH, SUMMARY_OUTPUT_PATH)
        if saved_rows:
            rows_per_seed = runs_per_seed * len(FINANCIER_NAMES)
            counts: dict[int, int] = {}
            for row in saved_rows:
                counts[int(row.get("Seed", -1))] = counts.get(int(row.get("Seed", -1)), 0) + 1
            done_seeds = {s for s in SEEDS_TO_RUN if counts.get(s, 0) == rows_per_seed}
            summary_data = [r for r in saved_rows if int(r.get("Seed", -1)) in done_seeds]
            if done_seeds:
                all_reports = [
                    f"[Resumed from a saved checkpoint: seeds {sorted(done_seeds)} were already complete. "
                    "The text report of those seeds is kept as one block and may also contain a partly saved seed.]\n"
                    + saved_report
                ]
                print(f"[resume] seeds already complete: {sorted(done_seeds)}", flush=True)

    for seed in SEEDS_TO_RUN:
        if seed in done_seeds:
            completed_runs += runs_per_seed
            continue
        for capital in CAPITALS_TO_RUN:
            for default_scenario in DEFAULT_SCENARIOS_TO_RUN:
                completed_runs += 1
                session_runs += 1
                elapsed = time.perf_counter() - start_time
                avg_per_run = elapsed / max(1, session_runs - 1)
                remaining = max(0, total_runs - completed_runs + 1)
                eta_seconds = avg_per_run * remaining

                scenario_name = default_scenario["name"]
                default_scenario["seed"] = seed
                print(
                    f"Running APR-side comparison | run {completed_runs}/{total_runs} | "
                    f"ETA {eta_seconds/60:.1f} min | capital={capital:,.0f} | "
                    f"default={scenario_name} | seed={seed}..."
                )
                frames = run_simulation(
                    days=cfg.DAYS,
                    seed=seed,
                    apr_strategies=APR_STRATEGIES,
                    wholesaler_policies=WHOLESALER_POLICIES,
                    financier_names=FINANCIER_NAMES,
                    base_aprs=BASE_APRS,
                    initial_wallet=capital,
                    initial_capital=capital,
                    disable_defaults=bool(default_scenario.get("disable_defaults", False)),
                    # ADDED 2026-10-27: per-scenario "borrower_margin" override, same
                    # pattern as "borrower_tenor_range" below -- a scenario dict with
                    # no "borrower_margin" key keeps the module-level BORROWER_MARGIN.
                    borrower_margin=default_scenario.get("borrower_margin", BORROWER_MARGIN),
                    # ADDED 2026-10-27: per-scenario "borrower_lot_amount_range" override,
                    # same pattern as "borrower_margin" above.
                    borrower_lot_amount_range=default_scenario.get(
                        "borrower_lot_amount_range", BORROWER_LOT_AMOUNT_RANGE
                    ),
                    shock_profile_counts=default_scenario["shock_profile_counts"],
                    # CHANGED 2026-11-13: .get() with the simulator's own defaults -- Design A's
                    # per-scenario medium/high shock ranges are dead once --type-model (Design B,
                    # type_default_extras.py) is active, so design_config.py's scenario dicts no
                    # longer carry these keys; this keeps older/non-type-model runs working unchanged.
                    medium_shock_range=default_scenario.get("medium_shock_range", (-0.02, -0.08)),
                    high_shock_range=default_scenario.get("high_shock_range", (-0.09, -0.20)),
                    apr_alphas=apr_alphas,
                    apr_gammas=apr_gammas,
                    apr_epsilons=apr_epsilons,
                    borrower_alphas=[BORROWER_RL_ALPHA] * len(APR_STRATEGIES),
                    borrower_gammas=[BORROWER_RL_GAMMA] * len(APR_STRATEGIES),
                    borrower_epsilons=[BORROWER_RL_EPSILON] * len(APR_STRATEGIES),
                    medium_shock_probability=default_scenario.get("medium_shock_probability", MEDIUM_SHOCK_PROBABILITY),
                    high_shock_probability=default_scenario.get("high_shock_probability", HIGH_SHOCK_PROBABILITY),
                    borrower_tenor_range=default_scenario.get("borrower_tenor_range", BORROWER_TENOR_RANGE),
                    borrower_request_timeout_range=default_scenario.get(
                        "borrower_request_timeout_range", BORROWER_REQUEST_TIMEOUT_RANGE
                    ),
                    borrower_premium_action_sets=[BORROWER_PREMIUM_ACTIONS] * len(APR_STRATEGIES),
                    # pure_rl_apr_action_sets intentionally omitted: let
                    # run_simulation() fall back to its own default
                    # (cfg.APR_ACTIONS, i.e. design_config.py) rather than
                    # overriding it with a hardcoded grid.
                    borrower_egt_alpha=cfg.BORROWER_EGT_ALPHA,
                    borrower_egt_eta=cfg.BORROWER_EGT_ETA,
                )

                if os.environ.get("WINDOW_LOG_DIR"):
                    # ADDED 2026-11-11 (user): per-loan and per-day lender logs for the best-rate model (see build_window_table.py)
                    _wl = Path(os.environ["WINDOW_LOG_DIR"]); _wl.mkdir(parents=True, exist_ok=True)
                    _sfx = f"seed{seed}_{int(capital / 1e6)}M_{scenario_name.replace('_default', '')}"
                    _ln = frames["Loans"]
                    _ln[["day", "start_day", "financier", "apr", "amount", "tenor", "is_default", "fin_profit_abs", "net_profit",
                         "utilization", "fin_capital", "outstanding_principal"]].to_csv(_wl / f"loans_{_sfx}.csv", index=False)
                    _fh = frames["Financier_History"]
                    _fh[["day", "financier", "utilization", "apr"]].to_csv(_wl / f"daily_{_sfx}.csv", index=False)

                if SAVE_Q_TABLES:
                    Q_TABLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    q_table_output_path = Q_TABLE_OUTPUT_DIR / (
                        f"trained_q_tables_seed_{seed}_{int(capital)}_{scenario_name}.json"
                    )
                    save_q_tables(frames, q_table_output_path)
                    print(f"Q-tables written to: {q_table_output_path.resolve()}", flush=True)

                if WRITE_DETAILED_SIMULATION_EXCEL:
                    excel_path = Path(
                        f"{DETAILED_EXCEL_PREFIX}_seed_{seed}_{cfg.DAYS}_{int(capital)}_{scenario_name}.xlsx"
                    )
                    write_excel(frames, excel_path)
                    print(f"Excel written to: {excel_path.resolve()}", flush=True)

                report = summarize(frames, capital, default_scenario)
                all_reports.append(
                    f"================================================================================\n"
                    f"          SEED: {seed} | CAPITAL: {capital:,.2f} | DEFAULT SCENARIO: {scenario_name}\n"
                    f"================================================================================\n"
                    f"{report}\n"
                )
                
                # Collect summary data for Excel: one row per capital/scenario/financier.
                summary_df_sim = frames["Financier_Summary"]
                history_df_sim = frames["Financier_History"]
                loans_df_sim = frames["Loans"]
                
                winner_row = summary_df_sim.loc[summary_df_sim["final_capital"].idxmax()]
                system_utilization = history_df_sim["utilization"].mean() if not history_df_sim.empty else 0.0
                if history_df_sim.empty:
                    history_metrics = pd.DataFrame()
                else:
                    history_metrics = history_df_sim.groupby("financier").agg(
                        average_utilization=("utilization", "mean"),
                        max_utilization=("utilization", "max"),
                        average_apr=("new_apr", "mean"),
                        average_offered_apr=("offered_apr", "mean"),
                        average_risk_premium=("risk_premium", "mean"),
                        average_borrower_score=("borrower_score", "mean"),
                        min_borrower_score=("borrower_score", "min"),
                        max_borrower_score=("borrower_score", "max"),
                        apr_volatility=("new_apr", "std"),
                        average_payoff=("payoff", "mean"),
                    )
                total_issued_principal = float(loans_df_sim["amount"].sum()) if not loans_df_sim.empty else 0.0
                total_principal_paid = float(loans_df_sim["principal_paid"].sum()) if not loans_df_sim.empty else 0.0
                system_default_amount = max(0.0, total_issued_principal - total_principal_paid)
                total_initial_capital = capital * len(summary_df_sim)
                system_default_amount_rate = (
                    system_default_amount / total_issued_principal if total_issued_principal else 0.0
                )
                system_default_amount_to_initial_capital_rate = (
                    system_default_amount / total_initial_capital if total_initial_capital else 0.0
                )
                if loans_df_sim.empty:
                    loan_default_metrics = pd.DataFrame()
                else:
                    loan_default_metrics = loans_df_sim.groupby("financier").agg(
                        total_issued_principal=("amount", "sum"),
                        principal_paid=("principal_paid", "sum"),
                        average_projected_apr_rl_reward=("projected_apr_rl_reward", "mean"),
                        average_realized_apr_rl_reward=("realized_apr_rl_reward", "mean"),
                        average_opportunity_loss_at_issue=("opportunity_loss_at_issue", "mean"),
                    )
                    loan_default_metrics["default_amount"] = (
                        loan_default_metrics["total_issued_principal"]
                        - loan_default_metrics["principal_paid"]
                    ).clip(lower=0.0)
                    loan_default_metrics["default_amount_to_issued_rate"] = (
                        loan_default_metrics["default_amount"]
                        / loan_default_metrics["total_issued_principal"].clip(lower=1.0)
                    )
                
                run_context = {
                    "Run_Number": completed_runs,
                    "Seed": seed,
                    "Capital_Run": capital,
                    "Default_Scenario": scenario_name,
                    "Defaults_Enabled": not bool(default_scenario.get("disable_defaults", False)),
                    "Shock_None_Count": default_scenario["shock_profile_counts"].get("none", 0),
                    "Shock_Medium_Count": default_scenario["shock_profile_counts"].get("medium", 0),
                    "Shock_High_Count": default_scenario["shock_profile_counts"].get("high", 0),
                    "Medium_Shock_Range": str(default_scenario.get("medium_shock_range", (-0.02, -0.08))),
                    "High_Shock_Range": str(default_scenario.get("high_shock_range", (-0.09, -0.20))),
                    "Winner": winner_row["financier"],
                    "Winner_APR_Strategy": winner_row["apr_strategy"],
                    "Winner_Borrower_Strategy": winner_row["wholesaler_policy"],
                    "Winner_Final_Capital": winner_row["final_capital"],
                    "Winner_Return_On_Initial_Capital": (
                        (winner_row["final_capital"] - capital) / capital if capital else 0.0
                    ),
                    "System_Utilization": system_utilization,
                    "System_Total_Issued_Principal": total_issued_principal,
                    "System_Total_Initial_Capital": total_initial_capital,
                    "System_Default_Amount": system_default_amount,
                    "System_Default_Amount_Rate": system_default_amount_rate,
                    "System_Default_Amount_To_Issued_Rate": system_default_amount_rate,
                    "System_Default_Amount_To_Initial_Capital_Rate": (
                        system_default_amount_to_initial_capital_rate
                    ),
                }
                
                for _, row in summary_df_sim.iterrows():
                    financier = row["financier"]
                    loans_issued = float(row.get("loans_issued", 0.0) or 0.0)
                    defaults = float(row.get("defaults", 0.0) or 0.0)
                    financier_data = {
                        **run_context,
                        "Financier": financier,
                        "APR_Strategy": row["apr_strategy"],
                        "Borrower_Strategy": row["wholesaler_policy"],
                        "Wholesaler_Policy": row["wholesaler_policy"],
                        "Final_Capital": row["final_capital"],
                        "Capital_Change": row.get("capital_change", row["final_capital"] - capital),
                        "Capital_Loss": row.get("capital_loss", max(0.0, capital - row["final_capital"])),
                        "Capital_Loss_Rate": row.get(
                            "capital_loss_rate",
                            max(0.0, capital - row["final_capital"]) / capital if capital else 0.0,
                        ),
                        "Final_APR": row["final_apr"],
                        "Loans_Issued": loans_issued,
                        "Defaults": defaults,
                        "Default_Count_Rate": row.get(
                            "default_count_rate",
                            defaults / loans_issued if loans_issued else 0.0,
                        ),
                        "Default_Amount_To_Initial_Capital_Rate": 0.0,
                        "Return_On_Initial_Capital": (
                            (row["final_capital"] - capital) / capital if capital else 0.0
                        ),
                        "Is_Winner": financier == winner_row["financier"],
                    }
                    if financier in history_metrics.index:
                        history_row = history_metrics.loc[financier]
                        financier_data["Average_Utilization"] = history_row["average_utilization"]
                        financier_data["Max_Utilization"] = history_row["max_utilization"]
                        financier_data["Average_APR"] = history_row["average_apr"]
                        financier_data["Average_Offered_APR"] = history_row["average_offered_apr"]
                        financier_data["Average_Risk_Premium"] = history_row["average_risk_premium"]
                        financier_data["Average_Borrower_Score"] = history_row["average_borrower_score"]
                        financier_data["Min_Borrower_Score"] = history_row["min_borrower_score"]
                        financier_data["Max_Borrower_Score"] = history_row["max_borrower_score"]
                        financier_data["APR_Volatility"] = history_row["apr_volatility"]
                        financier_data["Average_Payoff"] = history_row["average_payoff"]
                    else:
                        financier_data["Average_Utilization"] = 0.0
                        financier_data["Max_Utilization"] = 0.0
                        financier_data["Average_APR"] = 0.0
                        financier_data["Average_Offered_APR"] = 0.0
                        financier_data["Average_Risk_Premium"] = 0.0
                        financier_data["Average_Borrower_Score"] = 0.0
                        financier_data["Min_Borrower_Score"] = 0.0
                        financier_data["Max_Borrower_Score"] = 0.0
                        financier_data["APR_Volatility"] = 0.0
                        financier_data["Average_Payoff"] = 0.0
                    if financier in loan_default_metrics.index:
                        default_row = loan_default_metrics.loc[financier]
                        financier_data["Total_Issued_Principal"] = default_row["total_issued_principal"]
                        financier_data["Default_Amount"] = default_row["default_amount"]
                        financier_data["Default_Amount_To_Issued_Rate"] = default_row[
                            "default_amount_to_issued_rate"
                        ]
                        financier_data["Default_Amount_To_Initial_Capital_Rate"] = (
                            default_row["default_amount"] / capital if capital else 0.0
                        )
                        financier_data["Average_Projected_APR_RL_Reward"] = default_row[
                            "average_projected_apr_rl_reward"
                        ]
                        financier_data["Average_Realized_APR_RL_Reward"] = default_row[
                            "average_realized_apr_rl_reward"
                        ]
                        financier_data["Average_Opportunity_Loss_At_Issue"] = default_row[
                            "average_opportunity_loss_at_issue"
                        ]
                    else:
                        financier_data["Total_Issued_Principal"] = 0.0
                        financier_data["Default_Amount"] = 0.0
                        financier_data["Default_Amount_To_Issued_Rate"] = 0.0
                        financier_data["Default_Amount_To_Initial_Capital_Rate"] = 0.0
                        financier_data["Average_Projected_APR_RL_Reward"] = 0.0
                        financier_data["Average_Realized_APR_RL_Reward"] = 0.0
                        financier_data["Average_Opportunity_Loss_At_Issue"] = 0.0
                    summary_data.append(financier_data)

        # Checkpoint: this seed's full capital x default-scenario grid is
        # done. Persist everything accumulated so far so that a crash or
        # interruption during a later seed loses at most one seed's worth
        # of work, not the entire multi-seed run.
        _write_outputs(
            all_reports,
            summary_data,
            REPORT_OUTPUT_PATH,
            SUMMARY_OUTPUT_PATH,
            checkpoint_label=f"seed {seed} complete",
        )

    report_path = REPORT_OUTPUT_PATH
    summary_excel_path = SUMMARY_OUTPUT_PATH
    report_path, summary_excel_path = _write_outputs(all_reports, summary_data, report_path, summary_excel_path)

    print("\n" + "=" * 80)
    print("ALL SIMULATIONS COMPLETED. FINAL REPORT:")
    print("=" * 80)
    print("\n".join(all_reports))
    print(f"\nCombined text report written to: {report_path.resolve()}", flush=True)
    print(f"Summary Excel written to: {summary_excel_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()

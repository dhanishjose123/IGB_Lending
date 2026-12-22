#!/usr/bin/env python
"""Statistical summary for a completed merged stage workbook.

The unit of inference is the seed. Scenario cells are first averaged within
each seed, giving every simulated scenario equal weight. The module is used by
the Stage 1--4 launchers and can also be called directly for a later stage.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


MIN_SEEDS = 5
METRICS = {
    "return": "Return_On_Initial_Capital",
    "default exposure": "Default_Amount_To_Initial_Capital_Rate",
}


def _holm(values: pd.Series) -> pd.Series:
    adjusted = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.dropna().sort_values()
    running = 0.0
    count = len(valid)
    for rank, (index, value) in enumerate(valid.items()):
        running = max(running, (count - rank) * float(value))
        adjusted.loc[index] = min(1.0, running)
    return adjusted


def _bootstrap_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    draws = rng.choice(diff, size=(10_000, len(diff)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _paired_table(per_seed: pd.DataFrame, reference: str, metric: str) -> pd.DataFrame:
    pivot = per_seed.pivot(index="Seed", columns="Financier", values=metric)
    if reference not in pivot.columns:
        raise ValueError(f"Reference policy {reference!r} is absent. Found: {list(pivot.columns)}")
    rows = []
    rng = np.random.default_rng(20261028)
    for policy in sorted(column for column in pivot.columns if column != reference):
        pair = pivot[[reference, policy]].dropna()
        diff = (pair[reference] - pair[policy]).to_numpy(dtype=float)
        if len(diff) < MIN_SEEDS:
            continue
        if np.allclose(diff, 0.0):
            p_value = 1.0
        else:
            p_value = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        ci_low, ci_high = _bootstrap_ci(diff, rng)
        favourable = diff < 0 if metric == "default exposure" else diff > 0
        unfavourable = diff > 0 if metric == "default exposure" else diff < 0
        rows.append({
            "metric": metric,
            "reference": reference,
            "comparator": policy,
            "seeds": len(diff),
            "reference_mean_pct": float(pair[reference].mean() * 100.0),
            "comparator_mean_pct": float(pair[policy].mean() * 100.0),
            "difference_pct_points": float(diff.mean() * 100.0),
            "ci95_low": ci_low * 100.0,
            "ci95_high": ci_high * 100.0,
            "reference_wins": int(favourable.sum()),
            "reference_losses": int(unfavourable.sum()),
            "ties": int((diff == 0).sum()),
            "wilcoxon_p": p_value,
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["holm_p"] = result.groupby("metric", group_keys=False)["wilcoxon_p"].apply(_holm)
    return result


def analyze_workbook(path: Path, reference: str, stage: str) -> tuple[Path, Path]:
    data = pd.read_excel(path)
    required = {"Seed", "Financier", *METRICS.values()}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    cell_keys = ["Seed", "Financier"] + [
        column for column in ("Capital_Run", "Default_Scenario", "Setting") if column in data.columns
    ]
    duplicates = data.duplicated(cell_keys, keep=False)
    if duplicates.any():
        raise ValueError(
            f"{path} contains {int(duplicates.sum())} duplicate policy/scenario rows for keys {cell_keys}."
        )

    seed_count = int(data["Seed"].nunique())
    if seed_count < MIN_SEEDS:
        raise ValueError(
            f"Statistical analysis requires at least {MIN_SEEDS} complete seeds; {path} has {seed_count}."
        )

    aggregations = {short: (column, "mean") for short, column in METRICS.items()}
    if "Average_Utilization" in data.columns:
        aggregations["utilisation"] = ("Average_Utilization", "mean")
    if "Average_APR" in data.columns:
        aggregations["average APR"] = ("Average_APR", "mean")
    if "Loans_Issued" in data.columns:
        aggregations["loans issued"] = ("Loans_Issued", "mean")
    per_seed = data.groupby(["Seed", "Financier"], as_index=False).agg(**aggregations)

    descriptive = per_seed.groupby("Financier").agg(
        seeds=("Seed", "nunique"),
        mean_return=("return", "mean"),
        return_sd=("return", "std"),
        mean_default_exposure=("default exposure", "mean"),
        default_exposure_sd=("default exposure", "std"),
    ).reset_index()
    for column in ("mean_return", "return_sd", "mean_default_exposure", "default_exposure_sd"):
        descriptive[column] *= 100.0
    for optional in ("utilisation", "average APR", "loans issued"):
        if optional in per_seed.columns:
            values = per_seed.groupby("Financier")[optional].mean()
            descriptive[f"mean_{optional.replace(' ', '_')}"] = descriptive["Financier"].map(values)

    pairwise = pd.concat(
        [_paired_table(per_seed, reference, metric) for metric in METRICS],
        ignore_index=True,
    )

    friedman_lines = []
    for metric in METRICS:
        pivot = per_seed.pivot(index="Seed", columns="Financier", values=metric).dropna()
        if len(pivot) >= MIN_SEEDS and len(pivot.columns) >= 3:
            statistic, p_value = stats.friedmanchisquare(*(pivot[column] for column in pivot.columns))
            friedman_lines.append(
                f"{metric}: Friedman chi-square={statistic:.4f}, p={p_value:.6g}, "
                f"n={len(pivot)}, policies={len(pivot.columns)}"
            )

    csv_path = path.parent / f"{path.stem}_statistics.csv"
    text_path = path.parent / f"{path.stem}_statistics.txt"
    pairwise.to_csv(csv_path, index=False)
    report = [
        f"{stage} statistical analysis",
        f"Source: {path}",
        f"Reference policy: {reference}",
        f"Seeds: {seed_count}",
        "Scenarios are equally weighted within each seed; paired tests use seeds as the unit of inference.",
        "",
        "Descriptive statistics (returns and default exposure are percentage values):",
        descriptive.round(4).to_string(index=False),
        "",
        "Omnibus tests:",
        *(friedman_lines or ["Not available."]),
        "",
        "Paired reference comparisons (difference = reference - comparator):",
        pairwise.round(6).to_string(index=False) if not pairwise.empty else "Not available.",
    ]
    text_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved {csv_path}")
    print(f"Saved {text_path}")
    return csv_path, text_path


def run_if_complete(
    path: Path,
    reference: str,
    stage: str,
    completed_seeds: int,
    requested_seeds: int,
    skip: bool = False,
    qprogress=None,
    days: int | None = None,
    meta: dict | None = None,
) -> None:
    # End-of-run report (utilisation, defaults, winners, RL returns, terms, Q progression): every stage, even for a
    # partial merge or when the statistics are skipped. It never stops the stage if it fails.
    try:
        import design_config as _cfg
        if getattr(_cfg, "STAGE_REPORT", True) and not (meta or {}).get("no_report"):
            import stage1_report
            stage1_report.build(path, qprogress, days=days, meta=meta, stage=stage)
    except Exception as exc:  # pragma: no cover
        print(f"[report] could not be written: {exc!r}", flush=True)
    if skip:
        print("Automatic statistical analysis skipped by --skip-analysis.")
        return
    if completed_seeds != requested_seeds:
        print("Statistical analysis skipped because the merged result is incomplete.")
        return
    if completed_seeds < MIN_SEEDS:
        print(f"Statistical analysis skipped: at least {MIN_SEEDS} paired seeds are required.")
        return
    analyze_workbook(path, reference, stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--stage", default="Stage")
    args = parser.parse_args()
    analyze_workbook(args.file, args.reference, args.stage)


if __name__ == "__main__":
    main()

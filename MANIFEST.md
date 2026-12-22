# IGB reproducibility manifest

Source: the project README and the IGB paper's experiment table (state of 2026-12-21). The mapping below was copied from those notes; the scripts were not rerun when this package was assembled.

## IGB versions (`code/igb/rl_move/`)

| Version | File | Notes |
|---|---|---|
| IGB_v1 | `igb_v1.py`, `IGB_v1_rules.md`, `IGB_v1_rate_table.json` | bounds narrowed by bisection, BE+1 floor, 5-day decisions |
| IGB_v2 | `igb_v2.py` | a floor between the bounds is tested like any rate |
| IGB_v3 | `igb_v3.py` | a passing floor at or above the upper bound becomes the lower bound |
| IGB_v4 | `igb_v4.py` | final gap 0.25, shuttle between the bounds, 2-day decisions |
| IGB_v5 | `igb_v5.py` | utilisation below 50% fails, no judging until the book reaches 50% (or day 20) |
| shared | `cb14.py`, `cb11.py`, `breakeven_floor.py`, `train_cb14.py` | decision loop, floor, trained rate table |

## Experiments of the paper

| No. | Experiment | Seeds | Runner (from `code/igb/`) | Output in `results/` |
|---|---|---|---|---|
| E1 | Effect of market settings (nine markets) | 30101-30103 | `utilbandit/analyze_stage0a_*.py`, `make_stage0a_ceilgrid.py` | not included |
| E2 | Best rate in each cell | 59951-59980 (development), 59101-59130 (test) | `run_best_fixed.py` | `best_fixed_30/` |
| E3 | Method selection, constant capital | 65101-65110 | `run_igb_e3e4.py`, `run_0bC.py`, `run_e3_e4_e5.py` | `igb_e3e4/` |
| E4 | Method selection, changing capital | 65001-65010 | `run_igb_e3e4.py`, `run_0bC.py`, `run_e3_e4_e5.py` | `igb_e3e4/` |
| E5 | Score and floor offset | 59001-59010 | `run_igb_stage0.py` | not included |
| E6 | IGB against other lenders | 59101-59130 | `run_igb5_stages.py`, `run_igb_1a.py` | `igb_1a_runs.csv` |
| E7 | Sensitivity of IGB | 63201-63210 | `run_1e_igb.py`, `run_igb5_stages.py` | not included |
| E8 | Changing market conditions | 74001-74030 | `run_stage1_capital_path.py` | `stage1_capital_path/` |
| E9 | Best rate in each setting | 59301-59310, 75001-75020 | `run_igb_e10_more.py` | `igb_e10_30seeds/` |
| E10 | IGB on the robustness grid | 59301-59310, 75001-75020 | `run_igb_e10_more.py`, `run_igb5_1d_seed.py` | `igb_e10_30seeds/`, `igb_1d_runs.csv` |
| E11 | Market effects of IGB lending | 70001-70030 | `run_supply_chain.py`, `run_supply_chain_igb.py`, `run_supply_chain_bestrate.py`, `supply_chain_outcomes.py` | `supply_chain_igb/`, `supply_chain_bestrate/`, `supply_chain_igb_bestrate/` |

Other IGB runs, not in the paper: entry and exit with 100-day cycles (`run_entry_exit_100d.py`, seeds 72001-72030; `entry_exit_100d/`), IGB assumption runs (`run_igb_assumptions.py`; `igb_assumptions/`).

Figure and table scripts: `code/figure_scripts/` (`make_figure_entry_exit.py`, `make_figure_rate_util_margin_final.py`, `analyse_rate_tracking.py`, `analyse_after_change.py`).

## Known gaps

- Results for E1, E5 and E7 are not included as compact files; their raw runs are in the project's `rl_move/results`.
- `run_stage1_base_rate.py` loads optional roll-rate extras (`rollrate_*_extras.py`) only when their environment variables are set; those modules are not part of this package.
- Several scripts keep the project's absolute paths; edit them before running elsewhere.

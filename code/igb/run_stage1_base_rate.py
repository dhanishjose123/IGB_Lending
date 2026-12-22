#!/usr/bin/env python
"""Stage 1 base-rate learner selection.

The current default experiment compares the RL learner selected by
design_config.STAGE1_SELECTED_RL against SimpleUtil and fixed-rate lenders in
the same market. There is no borrower screening.

Default scenarios: 3 capital levels x 3 stress profiles, same 30 held-out seeds as the rest
of Stage 1. Override capitals with --capitals (e.g. --capitals 1 2 5 for 1M/2M/5M).

--tuned-linear LOW HIGH is an explicit diagnostic override of SimpleUtil's
design-configured 3%-15% line.
--fixed-rates R1 R2 ... sets the fixed lenders' rates (default 3 8 12).

--screening none   (default) no borrower screening -- this is Stage 1's setting
--screening ets    every lender also uses the ETS screen (only for a later-stage check)
--variant B        RL base-rate reward variant (default: realised outcome at closure only)
--fixed-acceptance uses design_config.FIXED_ACCEPTANCE_THRESHOLD (currently 0.01).

Run:
    python run_stage1_base_rate.py --seeds 1 --fixed-acceptance --capitals 5 10 20
    python run_stage1_base_rate.py --seeds 30 --fixed-acceptance --capitals 5 10 20

Outputs: stage_results/stage1_simpleutil_<screening>[_fixedacc]_report.txt and _summary.xlsx
(the summary has the same columns as stage1_heldout_summary.xlsx).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import adaptive_extras
import design_config as cfg
import extra_scoring
import run_exp

HELD_OUT_SEEDS = list(cfg.HELD_OUT_SEEDS)
DEFAULT_FIXED_RATES = cfg.STAGE1_FIXED_RATES
RULE_MODELS = {
    "rule2state": ("Fin_Rule2State", "rule_2state"),
    "rule6state": ("Fin_Rule6State", "rule_6state"),
    "capitalbuffer": ("Fin_CapitalBuffer", "rule_capital_buffer"),
    "exputil": ("Fin_ExpUtil", "rule_exp_util"),
    "hysteresis": ("Fin_Hysteresis", "rule_hysteresis"),
    "rollingperformance": ("Fin_RollingPerformance", "rule_rolling_performance"),
    "dynamicsimple": ("Fin_DynamicSimpleUtil", "rule_dynamic_simple_util"),
}

ISOLATED_ADAPTIVE_CANDIDATES = {
    "cohort5": "rl_cohort5",
    "cohort_mean": "rl_cohort_mean",
    "cohort_mean_util3": "rl_cohort_mean_util3",
    "cohort_mean_curve": "rl_cohort_mean_curve",
    "cohort_recency": "rl_cohort_recency",
    "cohort_recency_accdown": "rl_cohort_recency_accdown",      # ADDED 2026-11-09
    "ledger_q": "rl_ledger_q",      # ADDED 2026-11-11
    "cohort_recency_cautious10_def": "rl_cohort_recency_cautious10_def",      # ADDED 2026-11-08: Q = share of loans defaulted
    "cohort_recency_cautious10": "rl_cohort_recency_cautious10",      # ADDED 2026-11-07: 10% total limit, 2% per APR
    "cohort_recency_cautious20": "rl_cohort_recency_cautious20",      # ADDED 2026-11-07: with the 20% limit
    "cohort_recency_cautious": "rl_cohort_recency_cautious",      # ADDED 2026-11-07: new lender, Recency RL with a cautious cold start
    "delayed_ucb": "delayed_ucb",
    "delayed_ucb_recency": "delayed_ucb_recency",
    "ladder_only": "ladder_only",
    "linucb": "linucb",              # ADDED 2026-11-05: learning benchmarks (review concern 4), each run alone with SimpleUtil and the fixed rates
    "thompson": "thompson",
    "ucb1": "ucb1",
}


_POL = {"ets": "egt", "rl_rate": "rl_rate"}
_SFX = {"ets": "_ETS", "rl_rate": "_RateQ"}

# ADDED 2026-11-23 (user): Stage 2 with the GJC base rate on the Stage 0 market.
# GJC_STAGE2_SCREENERS="none,ets,scorecard,bayes,gbm,profit_ema,rateq" replaces the lineup with one GJC
# lender (strategy rule_util_profit_estimator, GJC settings from the UTIL_PROFIT_LOCK_JS_* variables) per
# screener, plus the fixed-rate lenders without screening. Launch through
# utilbandit\run_compare_design_cap50m_noshock_300d.ps1 -Gold 1 -Stage2 1, or utilbandit\run_stage2_gjc_grid.ps1.
GJC_STAGE2_SCREENER_POLICIES = {
    "none": ("Fin_GJC_None", "none"),
    "ets": ("Fin_GJC_ETS", "egt"),
    "scorecard": ("Fin_GJC_Scorecard", "scorecard_online"),
    "bayes": ("Fin_GJC_Bayes", "bayes"),
    "gbm": ("Fin_GJC_GBM", "gbm"),
    "profit_ema": ("Fin_GJC_ProfitEMA", "profit_ema"),
    "rateq": ("Fin_GJC_RateQ", "rl_rate"),
}


def gjc_stage2_screeners() -> list[str]:
    raw = os.environ.get("GJC_STAGE2_SCREENERS", "").strip()
    if not raw:
        return []
    keys = [k.strip().lower() for k in raw.replace(";", ",").split(",") if k.strip()]
    bad = [k for k in keys if k not in GJC_STAGE2_SCREENER_POLICIES]
    if bad:
        raise SystemExit(f"GJC_STAGE2_SCREENERS: unknown screener(s) {bad}; use {sorted(GJC_STAGE2_SCREENER_POLICIES)}")
    return list(dict.fromkeys(keys))


def gjc_stage2_lineup(fixed_rates=DEFAULT_FIXED_RATES):
    out = [(name, "rule_util_profit_estimator", policy, cfg.APR_MIN)
           for name, policy in (GJC_STAGE2_SCREENER_POLICIES[k] for k in gjc_stage2_screeners())]
    out += [(f"Fin_{r:g}pct", f"fixed_{r:g}", "none", r) for r in fixed_rates]
    return out


def lineup(screening: str, fixed_rates=DEFAULT_FIXED_RATES, rule_util: bool = False, rl_payoff: bool = False,
           ucb1: bool = False, smooth: bool = True, both_rl: bool = False, rule_suite: bool = False,
           rule_models=(), simple_util: bool = True):
    policy = _POL.get(screening, "none")
    sfx = _SFX.get(screening, "")
    oracle_rate = os.environ.get("FIXED_ORACLE_RATE")
    if oracle_rate is not None:
        rate = float(oracle_rate)
        rl = (f"Fin_OracleFixed{sfx}", f"fixed_{rate:g}", policy, rate)
    else:
        rl = ((f"Fin_RL_Smooth{sfx}", "pure_rl_smooth", policy, cfg.APR_MIN)
              if smooth else (f"Fin_RL{sfx}", "pure_rl", policy, cfg.APR_MIN))
    out = [rl]
    if simple_util:
        out.append((f"Fin_SimpleUtil{sfx}", "rule_linear_tuned", policy, cfg.APR_MIN))
    if os.environ.get("UTIL_PROFIT_PROBE") == "1":
        out.append((f"Fin_UtilProfitProbe{sfx}", "rule_util_profit_probe", policy, cfg.APR_MIN))
    if os.environ.get("UTIL_PROFIT_ESTIMATOR") == "1":
        out.append((f"Fin_UtilProfitEstimator{sfx}", "rule_util_profit_estimator", policy, cfg.APR_MIN))
    if os.environ.get("UTIL_RATE_LEARNER") == "1":
        out.append((f"Fin_UtilRate{sfx}", "rule_util_rate_learner", policy, cfg.APR_MIN))
    if both_rl:      # --both-rl: Smooth RL AND the discrete-state RL side by side
        out.append((f"Fin_RL{sfx}", "pure_rl", policy, cfg.APR_MIN))
    if ucb1:
        # "pure_ucb1" (egt_apr_simulation.py, added 2026-10-27): a SEPARATE
        # base-rate learner from Fin_RL's "pure_rl" -- same 1-D utilization
        # state and action grid, but UCB1 action selection (upper confidence
        # bound) and a true running-mean Q-update, instead of pure_rl's
        # epsilon-greedy selection and alpha-replacement update. Does not
        # alter Fin_RL in any way.
        out.append((f"Fin_UCB1{sfx}", "pure_ucb1", policy, 6.0))
    if rl_payoff:
        # "pure_rl_payoff" (egt_apr_simulation.py, added 2026-10-24): a
        # SEPARATE RL base-rate strategy -- same Q-learning machinery as
        # Fin_RL's "pure_rl", but a 2-D state (utilization bucket, payoff
        # bucket) instead of "pure_rl"'s 1-D state (utilization only).
        # Off by default (--rl-payoff to include); does not alter Fin_RL
        # ("pure_rl") in any way -- verified byte-for-byte unchanged.
        out.append((f"Fin_RL_Payoff{sfx}", "pure_rl_payoff", policy, 6.0))
    if rule_util:
        # adaptive_extras.py's "rule_util": same utilization state RL/SimpleUtil
        # see, but a fixed, untuned 3-tier step rule (adaptive_extras.RULE_RATES,
        # default 6/10/14% at utilization <33%/33-67%/>67%) -- no learning, no
        # tuning. A fairer baseline than a flat fixed rate: isolates "does
        # reacting to utilization at all help" from "does learning/tuning help".
        out.append((f"Fin_RuleUtil{sfx}", "rule_util", policy, 10.0))
    if rule_suite:
        out.extend([
            (f"Fin_Rule2State{sfx}", "rule_2state", policy, cfg.APR_MIN),
            (f"Fin_Rule6State{sfx}", "rule_6state", policy, cfg.APR_MIN),
            (f"Fin_CapitalBuffer{sfx}", "rule_capital_buffer", policy, cfg.APR_MIN),
            (f"Fin_ExpUtil{sfx}", "rule_exp_util", policy, cfg.APR_MIN),
            (f"Fin_Hysteresis{sfx}", "rule_hysteresis", policy, cfg.APR_MIN),
            (f"Fin_RollingPerformance{sfx}", "rule_rolling_performance", policy, cfg.APR_MIN),
        ])
    for key in rule_models:
        name, strategy = RULE_MODELS[key]
        initial_apr = cfg.APR_MIN
        out.append((f"{name}{sfx}", strategy, policy, initial_apr))
    for r in fixed_rates:
        out.append((f"Fin_{r:g}pct{sfx}", f"fixed_{r:g}", policy, r))
    if os.environ.get("RANDHOLD"):
        # ADDED 2026-11-11 (user): RANDHOLD="45,3,20" (start day, lowest rate, highest rate) and RANDHOLD_N lenders (default 1) that quote a
        # warm-up rate until the start day, then hold one random rate in [lo, hi] to the end of the run
        for _i in range(int(os.environ.get("RANDHOLD_N", "1"))):
            out.append((f"Fin_Hold{_i + 1}{sfx}", "randhold_" + os.environ["RANDHOLD"].replace(",", "_"), policy, 12.0))
    if os.environ.get("RANDWIN_DAYS"):
        # ADDED 2026-11-11 (user): a data-collection lender that picks a new random rate (3..30) every RANDWIN_DAYS days
        out.append((f"Fin_Rand{sfx}", f"randwin_{os.environ['RANDWIN_DAYS']}", policy, 15.0))
    if os.environ.get("MODEL_PICK_PATH"):
        # ADDED 2026-11-12 (user): a lender that behaves like SimpleUtil for the warm-up then re-picks its utilisation
        # line every MODEL_PICK_REFRESH days (looking back MODEL_PICK_WINDOW days) from a trained model
        # (see model_pick_extras.py / train_stress_model.py); the warmup length is encoded in the strategy string
        _warmup = int(os.environ.get("MODEL_PICK_WARMUP", "50"))
        # CHANGED 2026-11-15 per chat ("rename model pick with linucb"): the lender's display
        # name now reflects which MODEL_PICK_ONLINE_POLICY is actually active, instead of always
        # showing "Fin_ModelPickAcceptanceQ" regardless of policy -- that name gave no way to
        # tell from the report alone whether a run actually used LinUCB or fell back to the
        # default cumulative-Q policy (exactly the ambiguity that caused a mix-up earlier).
        _mp_name = (
            "Fin_LinUCB" if os.environ.get("MODEL_PICK_ONLINE_POLICY") == "linucb"
            else cfg.MODEL_PICK_ONLINE_NAME
        )
        out.append((f"{_mp_name}{sfx}", f"modelpick_{_warmup}", policy, 12.0))
    if os.environ.get("RF_RATE_MODEL_PATH"):
        _warmup = int(os.environ.get("RF_RATE_WARMUP", "50"))
        out.append((f"Fin_RL_RandomForestRate{sfx}", f"rf_ratepick_{_warmup}", policy, cfg.APR_MIN))
    if os.environ.get("ROLLRATE_LIVE_MODEL_PATH"):
        # ADDED 2026-11-13 (user): the LIVE rollrate deployment lender -- predicts a rate from the trained
        # rollrate_model.joblib (train_rollrate_model.py: FEATS -> best_rate, via a KNeighborsRegressor), chosen
        # anywhere in [3, 30] (continuous, not snapped to run_rollrate_25M.ps1's discrete exploration menu --
        # per chat "it can choose rates for 3-30"); falls back to a uniform-random draw in that same [3, 30]
        # range when too few similar training rows exist nearby for the model to be trusted (per chat: "initially
        # if sufficient rows are not available it predict randomly") -- see rollrate_live_extras.py.
        out.append((f"Fin_RollRateLive{sfx}", "rollrate_live", policy, 15.0))
    if os.environ.get("ROLLRATE_DAY50_MODEL_PATH"):
        # ADDED 2026-11-15 (user): day-50-snapshot / end-of-run-winner training-table builder, a
        # SEPARATE design from Fin_RollRateLive above -- see rollrate_day50_extras.py. Holds one random
        # rate [3,30] fixed for the whole run; only used to generate (features, best_rate) training rows.
        out.append((f"Fin_RollRateDay50{sfx}", "rollrate_day50", policy, 15.0))
    if os.environ.get("ROLLRATE_ROLLING_MODEL_PATH"):
        # ADDED 2026-11-15 (user): rolling (continuous, single long run) training-table builder, a
        # SEPARATE design from both Fin_RollRateLive and Fin_RollRateDay50 above -- see
        # rollrate_rolling_extras.py. Holds one random rate [3,30] fixed for the whole run; only used
        # to generate the rolling 30-day trailing feature snapshots (the forward-window label comes
        # from the whole market's loan ledger, built offline by build_rollrate_rolling_table.py).
        out.append((f"Fin_RollRoll{sfx}", "rollrate_rolling", policy, 15.0))
    if os.environ.get("ROLLRATE_MODEL_JOBLIB"):
        # ADDED 2026-11-16 (user): the offline-trained rollrate model as a lender -- see rollrate_model_extras.py
        out.append((f"Fin_RollRateModel{sfx}", "rollrate_model", policy, 15.0))
    return out


def configure(seeds, screening, out_tag=None, fixed_rates=DEFAULT_FIXED_RATES, rule_util: bool = False,
              rl_payoff: bool = False, ucb1: bool = False, smooth: bool = True, both_rl: bool = False,
              linucb: bool = False, thompson: bool = False, two_state: bool = False, plain_rl: bool = True,
              six_state: bool = False, rule_suite: bool = False, rule_models=(), simple_util: bool = True,
              rl_50day: bool = False, rl_cohort5: bool = False,
              rl_cohort_mean: bool = False, rl_cohort_mean_util3: bool = False, rl_cohort_mean_curve: bool = False, rl_cohort_recency: bool = False, rl_cohort_recency_cautious: bool = False, rl_cohort_recency_cautious20: bool = False, rl_cohort_recency_cautious10: bool = False, rl_cohort_recency_cautious10_def: bool = False, rl_cohort_recency_accdown: bool = False, ledger_q: bool = False,
              ladder_only: bool = False, delayed_ucb: bool = False, delayed_ucb_recency: bool = False):
    extra_scoring.install()
    adaptive_extras.install()
    _gjc2 = gjc_stage2_screeners()
    if screening == "rl_rate" or "rateq" in _gjc2:
        import rl_rate_screen_extras as _rrs
        _rrs.install()
    if _gjc2:
        # same screener settings as the Stage 2 runner (run_stage2_screen.configure / run_stage_reward_variant)
        run_exp.BORROWER_RL_EPSILON = cfg.BORROWER_EPSILON_INITIAL
        run_exp.BORROWER_PREMIUM_ACTIONS = cfg.BORROWER_PREMIUM_ACTIONS
        if cfg.STAGE2_PROFIT_SCORING:
            import profit_scoring_extras as _pse
            _pse.install()
        # always installed, as in the Stage 2 runner (STAGE2_DIAG is on there): score -> premium mapping for every
        # screener, the profit_ema scorer, and the premium diagnostics
        import screening_mapping_extras as _sme
        _sme.install(os.environ.get("GJC_STAGE2_MAPPING_JSON") or None, out_tag or "gjc_stage2")
        tag = out_tag or "stage2_gjc"
        lenders = gjc_stage2_lineup(fixed_rates)
        print("GJC Stage 2 lineup: " + ", ".join(f"{n} ({p})" for n, _, p, _ in lenders), flush=True)
        run_exp.SEEDS_TO_RUN = seeds
        run_exp.BASE_FINANCIERS = [(n, s, p) for n, s, p, _ in lenders]
        run_exp.FINANCIER_NAMES = [n for n, _, _, _ in lenders]
        run_exp.APR_STRATEGIES = [s for _, s, _, _ in lenders]
        run_exp.WHOLESALER_POLICIES = [p for _, _, p, _ in lenders]
        run_exp.PURE_RL_FINANCIERS = set()
        run_exp.BASE_APRS = [a for _, _, _, a in lenders]
        run_exp.REPORT_OUTPUT_PATH = Path(f"stage_results/{tag}_report.txt")
        run_exp.SUMMARY_OUTPUT_PATH = Path(f"stage_results/{tag}_summary.xlsx")
        run_exp.DETAILED_EXCEL_PREFIX = tag
        return
    lenders = lineup(
        screening, fixed_rates, rule_util, rl_payoff, ucb1, smooth, both_rl,
        rule_suite, rule_models, simple_util,
    )
    if not plain_rl:     # --no-plain-rl: drop the standard one-state RL lender (keep SimpleUtil, fixed rates and any extra RL lenders)
        lenders = lenders[1:]
    if linucb:       # --linucb: contextual-bandit lender (linucb_extras.py) next to the others
        lenders.insert(1, (f"Fin_LinUCB{_SFX.get(screening, '')}", "linucb_contextual", _POL.get(screening, "none"), cfg.APR_MIN))
    if two_state:    # --rl-2state: separate 2-state (profit / loss) Smooth RL lender with its own curves (design_config.RL_2STATE_*)
        lenders.insert(1, (f"Fin_RL_2State{_SFX.get(screening, '')}", "pure_rl_smooth", _POL.get(screening, "none"), cfg.APR_MIN))
    if six_state:    # --rl-6state: separate lender, profit/loss x 30-day average utilisation band (design_config.RL_6STATE_*)
        lenders.insert(2 if two_state else 1, (f"Fin_RL_6State{_SFX.get(screening, '')}", "pure_rl_smooth", _POL.get(screening, "none"), cfg.APR_MIN))
    if thompson:
        lenders.insert(1, (f"Fin_RL_Thompson{_SFX.get(screening, '')}",
                           "thompson_contextual", _POL.get(screening, "none"), cfg.APR_MIN))
    if rl_cohort5:   # --rl-cohort5: one-state learner updated every 5 days from realised loan cohorts (design_config.COHORT5_*)
        lenders.insert(1, (f"Fin_RL_Cohort5{_SFX.get(screening, '')}",
                           "rl_cohort_5day", _POL.get(screening, "none"), cfg.COHORT5_INITIAL_APR))
    if rl_cohort_mean:
        lenders.insert(1, (f"Fin_RL_CohortMean{_SFX.get(screening, '')}",
                           "rl_cohort_mean_loan_return", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_mean_util3:
        lenders.insert(1, (f"Fin_RL_CohortMeanUtil3{_SFX.get(screening, '')}",
                           "rl_cohort_mean_util3", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_mean_curve:
        lenders.insert(1, (f"Fin_RL_CohortMeanCurve{_SFX.get(screening, '')}",
                           "rl_cohort_mean_curve", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_recency:
        lenders.insert(1, (f"Fin_RL_CohortRecency{_SFX.get(screening, '')}",
                           "rl_cohort_recency_loan_return", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_recency_cautious:      # ADDED 2026-11-07
        lenders.insert(1, (f"Fin_RL_CohortRecencyCautious{_SFX.get(screening, '')}",
                           "rl_cohort_recency_cautious", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_recency_cautious20:      # ADDED 2026-11-07
        lenders.insert(1, (f"Fin_RL_CohortRecencyCautious20{_SFX.get(screening, '')}",
                           "rl_cohort_recency_cautious20", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_recency_cautious10:      # ADDED 2026-11-07
        lenders.insert(1, (f"Fin_RL_CohortRecencyCautious10{_SFX.get(screening, '')}",
                           "rl_cohort_recency_cautious10", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if ledger_q:      # ADDED 2026-11-11 (user)
        lenders.insert(1, (f"Fin_LedgerQ{_SFX.get(screening, '')}",
                           "rl_ledger_q", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_recency_accdown:      # ADDED 2026-11-09
        lenders.insert(1, (f"Fin_RL_CohortRecencyAccDown{_SFX.get(screening, '')}",
                           "rl_cohort_recency_accdown", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_cohort_recency_cautious10_def:      # ADDED 2026-11-08
        lenders.insert(1, (f"Fin_RL_CohortRecencyCautious10Def{_SFX.get(screening, '')}",
                           "rl_cohort_recency_cautious10_def", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if ladder_only:
        lenders.insert(1, (f"Fin_LadderOnly{_SFX.get(screening, '')}",
                           "rule_ladder_only", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if delayed_ucb:
        lenders.insert(1, (f"Fin_RL_DelayedUCB{_SFX.get(screening, '')}",
                           "rl_cohort_delayed_ucb", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if delayed_ucb_recency:
        lenders.insert(1, (f"Fin_RL_DelayedUCBRecency{_SFX.get(screening, '')}",
                           "rl_cohort_delayed_ucb_recency", _POL.get(screening, "none"),
                           cfg.COHORT5_INITIAL_APR))
    if rl_50day:
        lenders.insert(1, (f"Fin_RL_50DayCapital{_SFX.get(screening, '')}",
                           "rl_50day_capital", _POL.get(screening, "none"),
                           cfg.RL50_INITIAL_APR))
    tag = out_tag or f"stage1_simpleutil_{screening}"
    run_exp.SEEDS_TO_RUN = seeds
    run_exp.BASE_FINANCIERS = [(n, s, p) for n, s, p, _ in lenders]
    run_exp.FINANCIER_NAMES = [n for n, _, _, _ in lenders]
    run_exp.APR_STRATEGIES = [s for _, s, _, _ in lenders]
    run_exp.WHOLESALER_POLICIES = [p for _, _, p, _ in lenders]
    # "pure_rl_payoff" and "pure_rl_smooth" need the same RL-financier
    # alpha/epsilon-decay settings as "pure_rl" (run_exp.py uses this set to
    # pick those) -- see that file. "pure_ucb1" is deliberately NOT included
    # here: UCB1 ignores apr_alpha/apr_epsilon entirely (its own methods
    # never read them), so whatever default run_exp.py assigns it is harmless.
    run_exp.PURE_RL_FINANCIERS = {
        n for n, s, _, _ in lenders
        if s in ("pure_rl", "pure_rl_payoff", "pure_rl_smooth", "linucb_contextual", "thompson_contextual")
    }
    run_exp.BASE_APRS = [a for _, _, _, a in lenders]
    if os.environ.get("MODEL_PICK_SHORT_OUTPUT_NAMES") == "1":
        # The ModelPick grid gives every cell its own directory. Keep the
        # report names short so cloud-backed Windows paths remain writable.
        run_exp.REPORT_OUTPUT_PATH = Path("stage_results/modelpick_report.txt")
        run_exp.SUMMARY_OUTPUT_PATH = Path("stage_results/modelpick_summary.xlsx")
    else:
        run_exp.REPORT_OUTPUT_PATH = Path(f"stage_results/{tag}_report.txt")
        run_exp.SUMMARY_OUTPUT_PATH = Path(f"stage_results/{tag}_summary.xlsx")
    run_exp.DETAILED_EXCEL_PREFIX = tag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=len(HELD_OUT_SEEDS),
                        help=f"held-out seeds to run (1-{len(HELD_OUT_SEEDS)}; default all)")
    parser.add_argument("--screening", choices=["none", "ets", "rl_rate"], default="none")
    parser.add_argument("--tuned-linear", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                        help="SimpleUtil's line (otherwise adaptive_extras.RULE_LINEAR_TUNED)")
    parser.add_argument("--fixed-rates", type=float, nargs="*", default=list(DEFAULT_FIXED_RATES),
                        help="fixed lenders' rates, e.g. --fixed-rates 3 8 12 (default 3 8 12). "
                             "Pass --fixed-rates with no values to drop the fixed-rate lenders "
                             "entirely, leaving only RL and SimpleUtil.")
    parser.add_argument("--rule-util", dest="rule_util", action="store_true", default=False,
                        help="add the optional Fin_RuleUtil diagnostic lender")
    parser.add_argument("--rule-suite", action="store_true",
                        help="add six deterministic adaptive rules: 2-state, 6-state, capital-buffer, "
                             "exponential-utilisation, hysteresis and rolling-performance")
    parser.add_argument("--rule-model", action="append", choices=tuple(RULE_MODELS), default=[],
                        help="add one deterministic adaptive rule; repeat to add more than one")
    parser.add_argument("--no-simple-util", action="store_true",
                        help="omit Fin_SimpleUtil (used by one-rule-at-a-time comparisons)")
    parser.add_argument("--rl-payoff", action="store_true",
                        help="add the Fin_RL_Payoff lender: a separate RL strategy "
                             "(egt_apr_simulation.pure_rl_payoff) with a 2-D state "
                             "(utilization, payoff) instead of Fin_RL's 1-D state "
                             "(utilization only). Off by default; does not change Fin_RL.")
    parser.add_argument("--trace-q", action="store_true",
                        help="write stage_results/q_trace_<tag>.csv: every quote and every Q update of the Smooth RL lender (rl_trace_extras.py)")
    parser.add_argument("--linucb", action="store_true",
                        help="add the contextual-bandit lender Fin_LinUCB (LinUCB over the same APR curves as Smooth RL; linucb_extras.py)")
    parser.add_argument("--no-plain-rl", dest="no_plain_rl", action="store_true",
                        help="leave out the standard one-state RL lender (Fin_RL_Smooth) so that only the extra RL lenders, SimpleUtil and the fixed rates run")
    parser.add_argument("--rl-6state", dest="rl_6state", action="store_true",
                        help="add the separate lender Fin_RL_6State: Smooth RL with 6 states (profit / loss x 30-day average utilisation band) "
                             "(design_config.RL_6STATE_*)")
    parser.add_argument("--rl-2state", dest="rl_2state", action="store_true",
                        help="add the separate lender Fin_RL_2State: Smooth RL with 2 states (profit / loss) and its own curves per state "
                             "(design_config.RL_2STATE_PROFIT_CURVES / RL_2STATE_LOSS_CURVES)")
    parser.add_argument("--thompson", action="store_true",
                        help="add Fin_RL_Thompson as a separate utilisation- and loss-aware contextual Thompson method")
    parser.add_argument("--rl-50day", action="store_true",
                        help="add the one-state learner updated from 50-day capital returns")
    parser.add_argument("--rl-cohort5", dest="rl_cohort5", action="store_true",
                        help="add the 5-day realised-loan cohort learner Fin_RL_Cohort5")
    parser.add_argument("--rl-cohort-mean-curve", dest="rl_cohort_mean_curve", action="store_true",
                        help="add Fin_RL_CohortMeanCurve: one-state CohortMean whose actions are APR = a + b x utilisation lines (design_config.COHORT_MEAN_CURVES)")
    parser.add_argument("--rl-cohort-mean-util3", dest="rl_cohort_mean_util3", action="store_true",
                        help="add Fin_RL_CohortMeanUtil3: CohortMean with 3 utilisation states (design_config.COHORT_MEAN_UTIL_EDGES)")
    parser.add_argument("--rl-cohort-mean", dest="rl_cohort_mean", action="store_true",
                        help="add Fin_RL_CohortMean: mean realised rupee profit per closed loan, without principal normalization")
    parser.add_argument("--rl-cohort-recency", dest="rl_cohort_recency", action="store_true",
                        help="add Fin_RL_CohortRecency: EMA of realised rupee profit per closed loan, without principal normalization")
    parser.add_argument("--rl-cohort-recency-cautious", dest="rl_cohort_recency_cautious", action="store_true",
                        help="add Fin_RL_CohortRecencyCautious: Recency RL with a cautious cold start (design_config COHORT5_COLD_START*)")
    parser.add_argument("--rl-cohort-recency-cautious20", dest="rl_cohort_recency_cautious20", action="store_true",
                        help="add Fin_RL_CohortRecencyCautious20: cautious cold start with the 20%% utilisation limit")
    parser.add_argument("--rl-cohort-recency-cautious10", dest="rl_cohort_recency_cautious10", action="store_true",
                        help="add Fin_RL_CohortRecencyCautious10: cautious cold start, 10%% total limit and 2%% of capital per APR")
    parser.add_argument("--rl-cohort-recency-cautious10-def", dest="rl_cohort_recency_cautious10_def", action="store_true",
                        help="add Fin_RL_CohortRecencyCautious10Def: as cautious10 but Q = share of loans defaulted, lowest-default APR quoted")
    parser.add_argument("--ledger-q", dest="ledger_q", action="store_true",
                        help="add Fin_LedgerQ: reads all closed loans from the ledger, Q = 30-day mean profit per APR, quotes the highest positive Q")
    parser.add_argument("--rl-cohort-recency-accdown", dest="rl_cohort_recency_accdown", action="store_true",
                        help="add Fin_RL_CohortRecencyAccDown: Recency with 30-day Q, steps one APR down when its 30-day acceptance < 25%% but Q > 0")
    parser.add_argument("--ladder-only", action="store_true",
                        help="add the ladder-search control Fin_LadderOnly; freeze its APR after search")
    parser.add_argument("--delayed-ucb", action="store_true",
                        help="add pending-aware UCB over the cohort APR grid with closed-loan mean returns")
    parser.add_argument("--delayed-ucb-recency", dest="delayed_ucb_recency", action="store_true",
                        help="add pending-aware UCB whose Q is an EMA of realised rupee profit, Fin_RL_DelayedUCBRecency")
    parser.add_argument("--no-adaptive", dest="no_adaptive", action="store_true",
                        help="ADDED 2026-11-11: no learning lender at all: only SimpleUtil and the fixed-rate lenders (market for the best-rate study)")
    parser.add_argument("--only-adaptive", choices=tuple(ISOLATED_ADAPTIVE_CANDIDATES), default=None,
                        help="run exactly one Stage 1a adaptive candidate with SimpleUtil and the fixed-rate lenders; "
                             "suppresses adaptive candidates selected in design_config.py")
    parser.add_argument("--ucb1", action="store_true",
                        help="add the Fin_UCB1 lender: a separate base-rate strategy "
                             "(egt_apr_simulation.pure_ucb1) using UCB1 action selection "
                             "and a true running-mean Q-update, instead of Fin_RL's "
                             "epsilon-greedy selection and alpha-replacement update. Same "
                             "1-D utilization state and action grid as Fin_RL, for a fair "
                             "comparison. Off by default; does not change Fin_RL.")
    parser.add_argument("--smooth", dest="smooth", action="store_true", default=True,
                        help="use the selected Smooth-RL base-rate learner (default)")
    parser.add_argument("--discrete-rl", dest="smooth", action="store_false",
                        help="diagnostic: replace Smooth RL with the older discrete RL lender")
    parser.add_argument("--mapping-json", default=None,
                        help="per-method screening-premium mapping file (used with --screening ets)")
    parser.add_argument("--both-rl", action="store_true",
                        help="include BOTH Fin_RL_Smooth and the discrete-state Fin_RL in the lineup")
    parser.add_argument("--save-q-tables", action="store_true",
                        help="dump each RL/UCB1 lender's trained Q-table (and visit counts) to "
                             "trained_q_tables/trained_q_tables_seed_<seed>_<capital>_<scenario>.json "
                             "after every run, for convergence/learning-effectiveness analysis. "
                             "Off by default (run_exp.SAVE_Q_TABLES).")
    parser.add_argument("--variant", default=cfg.SELECTED_REWARD_VARIANT,
                        help=f"RL reward variant (default {cfg.SELECTED_REWARD_VARIANT} from design_config.py)")
    parser.add_argument("--fixed-acceptance", action="store_true",
                        help=f"direct threshold from design_config.py ({cfg.FIXED_ACCEPTANCE_THRESHOLD:g})")
    parser.add_argument("--capitals", type=float, nargs="+", default=None,
                        help="capital levels per lender in millions; default comes from design_config.py")
    parser.add_argument("--no-none-default", action="store_true",
                        help="drop the none_default scenario, running only low/medium/high_default "
                             "(e.g. for stress-only comparisons)")
    parser.add_argument("--scenarios", nargs="+", default=None,
                        choices=["none_default", "low_default", "medium_default", "high_default", "probability_only"],
                        help="run only the named default scenarios; useful for a single-cell pilot")
    parser.add_argument("--probability-only", action="store_true", help=argparse.SUPPRESS)
    # used by run_parallel_stage7.py
    parser.add_argument("--seed-list", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-tag", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--days", type=int, default=None,
                        help="override design_config.DAYS (the simulation horizon) for a "
                             "convergence/sensitivity check -- full scenarios and capitals still "
                             "run, unlike --test-days; output is auto-tagged _days<N> so it never "
                             "collides with the default-horizon run")
    parser.add_argument("--test-days", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-report", action="store_true",
                        help="skip the end-of-run report and Q-progression log (design_config.STAGE1_REPORT)")
    parser.add_argument("--snapshot-days", type=int, default=None,
                        help="record each RL/UCB1 lender's Q-table every N simulated days, "
                             "not just at the end (cfg.APR_Q_SNAPSHOT_INTERVAL_DAYS). Written "
                             "into the same --save-q-tables JSON output, under each "
                             "financier's 'q_snapshots' key, keyed by day. Off by default "
                             "(only the final Q-table is saved).")
    parser.add_argument("--rl-state", default=cfg.RL_STATE, choices=["none", "util", "default", "both", "menu", "menuprofit", "profit", "profitmenu", "profit3", "util6"],
                        help="state of the Smooth RL learner (state_action_extras.py): none = one Q-value per "
                             "curve (standard), util = 3 utilisation buckets, default, both")
    parser.add_argument("--util-edges", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                        help="utilisation bucket edges (default 0.4 0.7)")
    parser.add_argument("--curves", default=(cfg.RL_CURVES or None),
                        help="override the Smooth RL candidate curves as LOW:HIGH pairs, e.g. 3:8,7:12,11:15 "
                             "(default design_config.APR_SMOOTH_CURVES, five curves)")
    parser.add_argument("--cohort-apr-step", type=float, default=None,
                        help="step of the cohort RL's APR grid in points, e.g. 1, 2, 3 (grid = initial APR .. --cohort-apr-max); "
                             "default: design_config.COHORT5_APR_ACTIONS")
    parser.add_argument("--cohort-apr-max", type=float, default=30.0, help="top of the cohort RL's APR grid when --cohort-apr-step is used")
    parser.add_argument("--apr-max", type=float, default=(cfg.STAGE1_APR_MAX or None),
                    help="top of the APR range in %% (default from design_config); stretches the Smooth RL curves and the "
                         "SimpleUtil line to 3..APR_MAX (apr_range_extras.py)")
    parser.add_argument("--type-model", default=None, metavar="SPEC",
                        help="Design B: wholesaler types with a default probability, no price model. SPEC = p_min,p_max,LGD,target_low,target_med,target_high[,base_margin], e.g. 0.005,0.15,0.5,0.02,0.05,0.10 (type_default_extras.py)")
    parser.add_argument("--price-margin", action="store_true",
                        help="wholesaler margin = base + e_i x real price move, up and down; graded exposure e_i; "
                             "volatility differs by scenario (price_margin_extras.py)")
    parser.add_argument("--e-range", type=float, nargs=2, default=[0.05, 1.5], metavar=("MIN", "MAX"))
    parser.add_argument("--vol-by-scenario", type=float, nargs=3, default=[0.5, 1.0, 1.5], metavar=("LOW", "MED", "HIGH"))
    parser.add_argument("--tenor-moves", action="store_true",
                    help="--price-margin: use the price move over each loan's own tenor (15..45 days) instead of always 30 days")
    parser.add_argument("--basis-risk", action="store_true",
                    help="--price-margin: add a wholesaler-specific price difference (std from the auctioneer price dispersion in the data)")
    parser.add_argument("--e-spacing", choices=["log", "linear"], default="log",
                    help="--price-margin: spacing of the 50 exposures between the e-range ends (linear = evenly spaced)")
    parser.add_argument("--risk-premium", type=float, default=0.0,
                    help="--price-margin: wholesaler expected margin rises with its exposure: + LAMBDA x e x std(30-day moves); "
                         "riskier wholesalers then accept higher APRs (try 0.3)")
    parser.add_argument("--expected-drift-all", action="store_true",
                    help="--price-margin: expected margin = 2%% + the full historical mean price move for EVERY wholesaler (used in acceptance)")
    parser.add_argument("--expected-drift", action="store_true",
                        help="--price-margin: expected margin = 2%% + e x historical mean price move (used in acceptance); volatility around it")
    parser.add_argument("--keep-drift", action="store_true")
    args = parser.parse_args()
    # ADDED 2026-11-02: market settings come from design_config.py (flags can only switch more on)
    args.fixed_acceptance = args.fixed_acceptance or cfg.STAGE1_FIXED_ACCEPTANCE
    args.no_none_default = args.no_none_default or cfg.STAGE1_DROP_NONE_DEFAULT
    if not args.type_model and not args.price_margin and cfg.STAGE1_TYPE_MODEL:
        args.type_model = cfg.STAGE1_TYPE_MODEL
    if not 1 <= args.seeds <= len(HELD_OUT_SEEDS):
        raise SystemExit(f"--seeds must be between 1 and {len(HELD_OUT_SEEDS)}")
    if args.tuned_linear:
        adaptive_extras.RULE_LINEAR_TUNED = tuple(args.tuned_linear)
    Path("stage_results").mkdir(exist_ok=True)
    seeds = ([int(x) for x in args.seed_list.split(",")] if args.seed_list
             else HELD_OUT_SEEDS[: args.seeds])
    if args.days:
        cfg.DAYS = args.days                 # run_exp reads cfg.DAYS fresh on every call
        print(f"Simulation horizon overridden to {cfg.DAYS} days", flush=True)
    if args.snapshot_days:
        cfg.APR_Q_SNAPSHOT_INTERVAL_DAYS = args.snapshot_days  # run_simulation() reads this fresh on every call
        print(f"Q-table snapshots every {args.snapshot_days} days enabled", flush=True)
    if args.test_days:                       # short runs for testing only
        _orig_sim = run_exp.run_simulation
        run_exp.run_simulation = lambda **kw: _orig_sim(**{**kw, "days": args.test_days})
        run_exp.DEFAULT_SCENARIOS_TO_RUN = run_exp.DEFAULT_SCENARIOS_TO_RUN[-1:]
        run_exp.CAPITALS_TO_RUN = run_exp.CAPITALS_TO_RUN[1:2]
    if args.probability_only:
        run_exp.DEFAULT_SCENARIOS_TO_RUN = [cfg.PROBABILITY_ONLY_SCENARIO]
        print("Selected probability-only type-model profile; no low/medium/high scenario profiles", flush=True)
    if args.capitals:
        run_exp.CAPITALS_TO_RUN = [c * 1_000_000.0 for c in args.capitals]
    if args.no_none_default:
        run_exp.DEFAULT_SCENARIOS_TO_RUN = [
            s for s in run_exp.DEFAULT_SCENARIOS_TO_RUN if s["name"] != "none_default"
        ]
        print(f"Dropped none_default; running {[s['name'] for s in run_exp.DEFAULT_SCENARIOS_TO_RUN]}", flush=True)
    if args.scenarios:
        requested = set(args.scenarios)
        run_exp.DEFAULT_SCENARIOS_TO_RUN = [
            s for s in run_exp.DEFAULT_SCENARIOS_TO_RUN if s["name"] in requested
        ]
        if not run_exp.DEFAULT_SCENARIOS_TO_RUN:
            raise SystemExit(f"No requested scenarios found: {sorted(requested)}")
        print(f"Selected scenarios: {[s['name'] for s in run_exp.DEFAULT_SCENARIOS_TO_RUN]}", flush=True)
    if args.fixed_acceptance:
        import acceptance_extras
        # No argument -> acceptance_extras' own default (design_config.FIXED_ACCEPTANCE_SCORE),
        # which reproduces design_config.FIXED_ACCEPTANCE_THRESHOLD exactly. A hardcoded 0.5
        # here silently overrode that design choice and froze the threshold at 0.01 regardless
        # of what FIXED_ACCEPTANCE_THRESHOLD was set to (found 2026-10-24).
        thr = acceptance_extras.install()
        print(f"Score-independent acceptance: threshold {thr:.3f} for every lender", flush=True)
    scenario_tag = "" if not args.scenarios else "_" + "-".join(s.replace("_default", "") for s in args.scenarios)
    out_tag = args.out_tag or (
        f"stage1_{cfg.STAGE1_SELECTED_RL}_simpleutil_{args.screening}"
        + ("_cohortmean" if args.rl_cohort_mean else "")
        + ("_cohortmeanutil3" if args.rl_cohort_mean_util3 else "")
        + ("_cohortmeancurve" if args.rl_cohort_mean_curve else "")
        + ("_cohortrecency" if args.rl_cohort_recency else "")
        + ("_cohortrecencycautious" if args.rl_cohort_recency_cautious else "")
        + ("_cohortrecencycautious20" if args.rl_cohort_recency_cautious20 else "")
        + ("_cohortrecencycautious10" if args.rl_cohort_recency_cautious10 else "")
        + ("_cohortrecencycautious10def" if args.rl_cohort_recency_cautious10_def else "")
        + ("_cohortrecencyaccdown" if args.rl_cohort_recency_accdown else "")
        + ("_ledgerq" if args.ledger_q else "")
        + ("_ladderonly" if args.ladder_only or "rule_ladder_only" in cfg.STAGE1_BASE_RATE_LENDERS else "")
        + ("_delayeducb" if args.delayed_ucb or "rl_cohort_delayed_ucb" in cfg.STAGE1_BASE_RATE_LENDERS else "")
        + ("_delayeducbrecency" if args.delayed_ucb_recency or "rl_cohort_delayed_ucb_recency" in cfg.STAGE1_BASE_RATE_LENDERS else "")
        + scenario_tag + (f"_days{args.days}" if args.days else "")
    )
    # Lender types chosen in design_config.STAGE1_BASE_RATE_LENDERS (command-line flags can still add more)
    sel = set(cfg.STAGE1_BASE_RATE_LENDERS)
    bad = sel - set(cfg.BASE_RATE_LENDERS)
    if bad:
        raise SystemExit(f"unknown lender type(s) in design_config.STAGE1_BASE_RATE_LENDERS: {sorted(bad)}")
    args.rule_util = args.rule_util or "rule_util" in sel
    args.rule_suite = args.rule_suite or "rule_suite" in sel
    if args.rule_model:
        args.rule_suite = False
    args.rl_payoff = args.rl_payoff or "rl_payoff" in sel
    args.ucb1 = args.ucb1 or "ucb1" in sel
    args.linucb = args.linucb or "linucb" in sel
    args.thompson = args.thompson or "thompson" in sel
    args.rl_50day = args.rl_50day or "rl_50day" in sel
    args.rl_cohort5 = args.rl_cohort5 or "rl_cohort_5day" in sel
    args.rl_cohort_mean = args.rl_cohort_mean or "rl_cohort_mean_loan_return" in sel
    args.rl_cohort_mean_util3 = args.rl_cohort_mean_util3 or "rl_cohort_mean_util3" in sel
    args.rl_cohort_mean_curve = args.rl_cohort_mean_curve or "rl_cohort_mean_curve" in sel
    args.rl_cohort_recency = args.rl_cohort_recency or "rl_cohort_recency_loan_return" in sel
    args.rl_cohort_recency_cautious = args.rl_cohort_recency_cautious or "rl_cohort_recency_cautious" in sel
    args.rl_cohort_recency_cautious20 = args.rl_cohort_recency_cautious20 or "rl_cohort_recency_cautious20" in sel
    args.rl_cohort_recency_cautious10 = args.rl_cohort_recency_cautious10 or "rl_cohort_recency_cautious10" in sel
    args.rl_cohort_recency_accdown = args.rl_cohort_recency_accdown or "rl_cohort_recency_accdown" in sel
    args.ledger_q = args.ledger_q or "rl_ledger_q" in sel
    args.rl_cohort_recency_cautious10_def = args.rl_cohort_recency_cautious10_def or "rl_cohort_recency_cautious10_def" in sel
    args.ladder_only = args.ladder_only or "rule_ladder_only" in sel
    args.delayed_ucb = args.delayed_ucb or "rl_cohort_delayed_ucb" in sel
    args.delayed_ucb_recency = args.delayed_ucb_recency or "rl_cohort_delayed_ucb_recency" in sel
    args.rl_2state = args.rl_2state or "rl_2state" in sel
    args.rl_6state = args.rl_6state or "rl_6state" in sel
    args.both_rl = args.both_rl or ("smooth_rl" in sel and "discrete_rl" in sel)
    args.no_plain_rl = args.no_plain_rl or not ({"smooth_rl", "discrete_rl"} & sel)
    args.no_simple_util = args.no_simple_util or "simple_util" not in sel
    # A fixed-APR oracle explicitly replaces the selected adaptive lender.
    # Do not let design_config reinsert that learner or remove the oracle slot.
    if os.environ.get("FIXED_ORACLE_RATE"):
        for attr in ISOLATED_ADAPTIVE_CANDIDATES.values():
            setattr(args, attr, False)
        args.rl_2state = False
        args.rl_6state = False
        args.both_rl = False
        args.no_plain_rl = False
        args.no_simple_util = False
    # The frozen Random-Forest APR model replaces the selected adaptive
    # lender for this comparison.  Keep SimpleUtil and fixed-rate baselines,
    # but do not re-enable AccDown from design_config.py.
    if os.environ.get("RF_RATE_MODEL_PATH"):
        for attr in ISOLATED_ADAPTIVE_CANDIDATES.values():
            setattr(args, attr, False)
        args.no_plain_rl = True
    if args.only_adaptive:
        for attr in ISOLATED_ADAPTIVE_CANDIDATES.values():
            setattr(args, attr, False)
        setattr(args, ISOLATED_ADAPTIVE_CANDIDATES[args.only_adaptive], True)
        args.no_plain_rl = True
    if args.no_adaptive:      # ADDED 2026-11-11 (user): market of SimpleUtil + fixed rates only
        for attr in ISOLATED_ADAPTIVE_CANDIDATES.values():
            setattr(args, attr, False)
        args.no_plain_rl = True
    if "smooth_rl" not in sel and "discrete_rl" in sel:
        args.smooth = False
    configure(seeds, args.screening, out_tag, fixed_rates=args.fixed_rates, rule_util=args.rule_util,
              rl_payoff=args.rl_payoff, ucb1=args.ucb1, smooth=args.smooth, both_rl=args.both_rl,
              linucb=args.linucb, thompson=args.thompson, two_state=args.rl_2state,
              plain_rl=not args.no_plain_rl, six_state=args.rl_6state, rule_suite=args.rule_suite,
              rule_models=args.rule_model, simple_util=not args.no_simple_util,
              rl_50day=args.rl_50day, rl_cohort5=args.rl_cohort5,
              rl_cohort_mean=args.rl_cohort_mean, rl_cohort_mean_util3=args.rl_cohort_mean_util3, rl_cohort_mean_curve=args.rl_cohort_mean_curve, rl_cohort_recency=args.rl_cohort_recency, rl_cohort_recency_cautious=args.rl_cohort_recency_cautious, rl_cohort_recency_cautious20=args.rl_cohort_recency_cautious20, rl_cohort_recency_cautious10=args.rl_cohort_recency_cautious10, rl_cohort_recency_cautious10_def=args.rl_cohort_recency_cautious10_def, rl_cohort_recency_accdown=args.rl_cohort_recency_accdown, ledger_q=args.ledger_q,
              ladder_only=args.ladder_only, delayed_ucb=args.delayed_ucb,
              delayed_ucb_recency=args.delayed_ucb_recency)
    if args.mapping_json:
        import screening_mapping_extras as sme
        sme.install(args.mapping_json, out_tag)
        print(f"Screening premium mapping from {args.mapping_json}", flush=True)
    if args.save_q_tables:
        run_exp.SAVE_Q_TABLES = True
        if args.rl_cohort_mean or args.rl_cohort_mean_util3 or args.rl_cohort_mean_curve or args.rl_cohort_recency or args.rl_cohort_recency_cautious or args.rl_cohort_recency_cautious20 or args.rl_cohort_recency_cautious10 or args.rl_cohort_recency_cautious10_def or args.rl_cohort_recency_accdown or args.delayed_ucb or args.delayed_ucb_recency:
            run_exp.Q_TABLE_OUTPUT_DIR = Path("trained_q_tables") / out_tag
        print(f"Q-tables will be written to {run_exp.Q_TABLE_OUTPUT_DIR}/ for each run", flush=True)
    if args.variant and args.variant != "A":
        import reward_ablation_extras as rae
        rae.install(args.variant)
        print(f"RL reward variant {args.variant}: {rae.VARIANTS[args.variant]}", flush=True)
    import state_action_extras as sae
    sae.install(args.rl_state, util_edges=args.util_edges)
    if args.rl_2state:
        sae.install_two_state()
    if args.rl_6state:
        sae.install_two_state("Fin_RL_6State", util=True)
    if args.rl_state != "none":
        print(f"Smooth RL state: {args.rl_state} ({sae.n_states(args.rl_state)} states, "
              f"utilisation edges {sae.MENU_EDGES if args.rl_state in ('menu','menuprofit') else sae.UTIL_EDGES})", flush=True)
    if args.apr_max:
        import apr_range_extras
        apr_range_extras.install(args.apr_max)
    if args.cohort_apr_step:
        _start = float(cfg.COHORT5_INITIAL_APR)
        _grid, _x = [], _start
        while _x <= args.cohort_apr_max + 1e-9:
            _grid.append(round(_x, 6)); _x += args.cohort_apr_step
        cfg.COHORT5_APR_ACTIONS = tuple(_grid)
        cfg.COHORT10_APR_ACTIONS = cfg.COHORT5_APR_ACTIONS
        print(f"Cohort RL APR grid (step {args.cohort_apr_step:g}): {list(cfg.COHORT5_APR_ACTIONS)}", flush=True)
    else:
        print(f"Cohort RL APR grid (design_config, step {cfg.COHORT5_APR_STEP:g}): {list(cfg.COHORT5_APR_ACTIONS)}", flush=True)
    if args.curves:
        import egt_apr_simulation as _sim
        _curves = tuple(tuple(float(v) for v in pair.split(":")) for pair in args.curves.split(","))
        _orig_init = _sim.Financier.__init__
        def _init(self, *a, **kw):
            _orig_init(self, *a, **kw)
            self.pure_rl_smooth_curves = _curves
        _sim.Financier.__init__ = _init
        print(f"Smooth RL curves overridden: {_curves}", flush=True)
    if args.linucb:
        import linucb_extras
        linucb_extras.install()
        print(f"Contextual-bandit lender Fin_LinUCB added (alpha {linucb_extras.ALPHA}, context: 1, utilisation, recent default rate, recent profit)", flush=True)
    if args.thompson:
        import thompson_extras
        thompson_extras.install()
        print(
            "Contextual Thompson method Fin_RL_Thompson added "
            f"(utilisation cuts {thompson_extras.UTILIZATION_CUTS}, "
            f"heavy-loss threshold {thompson_extras.HEAVY_LOSS_FRACTION:.1%}, "
            f"reward SD {thompson_extras.REWARD_STD:g})",
            flush=True,
        )
    if args.trace_q:
        import rl_trace_extras
        _tp = f"stage_results/q_trace_{out_tag}.csv"
        rl_trace_extras.install(_tp)
        print(f"Q-table trace -> {_tp}", flush=True)
    if args.type_model:
        if args.price_margin:
            raise SystemExit("use either --type-model or --price-margin, not both")
        import type_default_extras as tde
        tde.install(args.type_model)
    if os.environ.get("MODEL_PICK_PATH"):
        import model_pick_extras
        model_pick_extras.install(os.environ["MODEL_PICK_PATH"])      # warm-up/refresh/window all read from env vars inside install()
    if os.environ.get("RF_RATE_MODEL_PATH"):
        import rf_rate_pick_extras
        rf_rate_pick_extras.install(os.environ["RF_RATE_MODEL_PATH"])
    if os.environ.get("ROLLRATE_LIVE_MODEL_PATH"):
        import rollrate_live_extras
        rollrate_live_extras.install(os.environ["ROLLRATE_LIVE_MODEL_PATH"])      # refresh/window read from env vars inside install()
    if os.environ.get("ROLLRATE_MODEL_JOBLIB"):
        import rollrate_model_extras
        rollrate_model_extras.install(os.environ["ROLLRATE_MODEL_JOBLIB"])
    if os.environ.get("ROLLRATE_DAY50_MODEL_PATH"):
        import rollrate_day50_extras
        rollrate_day50_extras.install(os.environ["ROLLRATE_DAY50_MODEL_PATH"])      # snapshot day/tag/path read from env vars inside install()
    if os.environ.get("ROLLRATE_ROLLING_MODEL_PATH"):
        import rollrate_rolling_extras
        rollrate_rolling_extras.install(os.environ["ROLLRATE_ROLLING_MODEL_PATH"])  # start day/window/paths read from env vars inside install()
    if os.environ.get("ROLLRATE_OFFLINE_MODEL_PATH"):
        # ADDED 2026-11-15 per chat ("i dont need live..."): dump-only hook, no live feature scan
        # and no explorer lender added to the lineup -- see rollrate_offline_extras.py. The table
        # (features + ground-truth best lender/rate every N days) is built AFTER the run by
        # build_rollrate_offline_table.py, from the ledger/history this just dumps at exit.
        import rollrate_offline_extras
        rollrate_offline_extras.install(os.environ["ROLLRATE_OFFLINE_MODEL_PATH"])
    if args.price_margin:
        import price_margin_extras as pme
        pme.install(e_min=args.e_range[0], e_max=args.e_range[1], vols=tuple(args.vol_by_scenario),
                    keep_drift=args.keep_drift,
                    expected_drift=args.expected_drift,
                    drift_all=args.expected_drift_all, risk_premium=args.risk_premium,
                    spacing=args.e_spacing,
                    tenor_moves=args.tenor_moves, basis_risk=args.basis_risk)
    _report = cfg.STAGE1_REPORT and not args.no_report
    if _report:
        import q_progress_extras
        _qdir = Path("stage_results") / "q_progress"
        _qdir.mkdir(parents=True, exist_ok=True)
        # Each isolated experiment has its own run directory; keep this
        # internal filename short so long experiment tags do not exceed the
        # Windows path-length limit.
        _qp = str((_qdir / "q_progress.csv").resolve())
        q_progress_extras.install(_qp, cfg.STAGE1_Q_PROGRESS_DAYS, run_exp)   # installed last, so it wraps the final choosers
        print(f"Q-table progression -> {_qp}", flush=True)
    run_exp.main()
    # one process of a parallel run (--seed-list / parts/...) leaves the report to the merging parent
    if _report and not (args.seed_list or out_tag.startswith("parts/")):
        from stage_statistics import run_if_complete
        run_if_complete(run_exp.SUMMARY_OUTPUT_PATH, "", "Stage 1", 0, 1, True, qprogress=_qp, days=cfg.DAYS,
                        meta={"type_model": args.type_model, "fixed_acceptance": args.fixed_acceptance,
                              "variant": args.variant, "apr_max": args.apr_max})

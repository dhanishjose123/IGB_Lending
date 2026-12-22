"""Reuse the existing Stage 1c/1e market paths with the tabular RL hook."""
from pathlib import Path

import design_config as design


def configure_run(run_exp,market):
    """Use the same initial scenario as run_stage1c_regime.py before the hook."""
    scenario = dict(next((s for s in design.DEFAULT_SCENARIOS_TO_RUN if s["name"]=="low_default"),
                         design.DEFAULT_SCENARIOS_TO_RUN[0]))
    scenario["name"] = "regime_switch"
    run_exp.DEFAULT_SCENARIOS_TO_RUN = [scenario]
    run_exp.CAPITALS_TO_RUN = [design.REGIME_CAPITALS[0] if market=="1c" else 50e6]


def environment(market):
    if market == "constant":
        return {}
    if market == "1c":
        return {}
    if market != "1e":
        raise ValueError(f"Unknown market {market}")
    return dict(REGIME_ENTRY="1",REGIME_NO_SCENARIO="1",REGIME_CAPITAL="50000000",
        REGIME_ENTRANTS="Fin_5pct,Fin_6pct,Fin_7pct,Fin_10pct,Fin_11pct",
        REGIME_ENTRY_CAPITALS="50000000",REGIME_ENTRY_RANDOM="1",
        REGIME_ENTRY_RANDOM_CAPS="25,100,150,250,350,500",REGIME_ENTRY_RANDOM_MAX_EXTRA="750",
        REGIME_ENTRY_RANDOM_GAP="20,90",REGIME_ENTRY_RANDOM_STAY="40,150",REGIME_ENTRY_FROM="40",
        REGIME_ENTRY_SHOCKS="0,"+",".join(design.DEFAULT_BORROWER_TYPE_MODEL.split(",")[-3:]),
        REGIME_ENTRY_SHOCK_MIN="200",REGIME_ENTRY_SHOCK_EXTRA="150")


def compose(rl_hook,folder):
    import regime_extras as regime
    regime.OUT_DIR = Path(folder)/"regime"
    regime_hook = regime.make_hook("rl_move")

    def hook(env,financiers,borrowers,days,seed):
        # Ordinary function: register the regime generator before the simulator
        # registers the returned RL generator. Regime changes precede RL reads.
        env.process(regime_hook(env,financiers,borrowers,days,seed))
        return rl_hook(env,financiers,borrowers,days,seed)
    return hook

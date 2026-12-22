"""Q-table progression log for the Stage 1 report (read-only: nothing about the simulation changes).

install(path, interval_days, run_exp) writes one CSV with one row per (run, day, lender, Q key):
  seed, capital_m, scenario   which run (seed x capital x default scenario)
  day, lender, kind           kind = "rl50" (50-day capital-return learner) or "smooth" (curve learners)
  key                         rl50: the APR option in %;  smooth: the Q key (curve index; state * K + curve for 2-/6-state)
  q, visits                   Q-value and number of updates of that key at that day
  chosen                      rl50: APR held in the block just closed;  smooth: key chosen at that quote
  reward                      rl50: reward of the block just closed (capital change / initial capital)
  epsilon                     exploration rate at that moment

rl50 rows are written at day 0 and after EVERY 50-day update. Smooth-RL rows are written every `interval_days`
days (first quote on or after the day), plus a final row at the end of each run (day = "final").
"""
from __future__ import annotations

import csv
import os

import egt_apr_simulation as sim
import design_config as cfg

COLS = ["seed", "capital_m", "scenario", "day", "lender", "kind", "key", "q", "visits", "chosen", "reward", "epsilon"]
_S = {"w": None, "f": None, "label": ("", "", ""), "next": {}, "orig": {}, "rows": 0, "path": ""}


def _write(**kw) -> None:
    seed, cap, scen = _S["label"]
    kw.update(seed=seed, capital_m=cap, scenario=scen)
    _S["w"].writerow(kw)
    _S["rows"] += 1


def _scenario_name(run_exp, counts) -> str:
    for s in run_exp.DEFAULT_SCENARIOS_TO_RUN:
        if dict(s.get("shock_profile_counts", {})) == dict(counts or {}):
            return s["name"]
    return "unknown"


def install(path: str, interval_days: int, run_exp) -> None:
    if _S["orig"]:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    _S.update(f=f, w=w)
    _S["path"] = path
    interval = max(1, int(interval_days))

    orig_run = run_exp.run_simulation
    orig_choose = sim.Financier.choose_pure_rl_smooth_curve
    orig_rl5 = sim.Financier.update_rl5_capital_policy
    _S["orig"].update(run=orig_run, choose=orig_choose, rl5=orig_rl5)

    def run_simulation(**kw):
        _S["label"] = (kw.get("seed", ""), round(float(kw.get("initial_capital", 0)) / 1e6, 6),
                       _scenario_name(run_exp, kw.get("shock_profile_counts")))
        _S["next"] = {}
        frames = orig_run(**kw)
        try:  # final state of every tabular learner, straight from the run's own Q table
            q = frames["Q_Tables"]
            if not q.empty:
                for (fin, strat, table), g in q.groupby(["financier", "apr_strategy", "table"]):
                    if table in ("pure_rl_smooth_q", "rl5_q"):
                        kind = "smooth" if table == "pure_rl_smooth_q" else "rl50"
                        vis = q[(q.financier == fin) & (q.table == table.replace("_q", "_visit_counts"))]
                        vmap = {str(a): v for a, v in zip(vis.action, vis.q_value)}
                        for a, v in zip(g.action, g.q_value):
                            _write(day="final", lender=fin, kind=kind, key=a, q=v, visits=vmap.get(str(a), ""))
        except Exception:
            pass
        f.flush()
        print(f"[q-progress] {_S['rows']} rows logged so far -> {_S['path']}", flush=True)
        return frames

    def choose(self, current_day):
        out = orig_choose(self, current_day)
        key = (_S["label"], self.name)
        if current_day is not None and current_day >= _S["next"].get(key, 0):
            _S["next"][key] = (int(current_day) // interval + 1) * interval
            try:
                eps = round(float(self.effective_apr_epsilon(current_day)), 4)
            except Exception:
                eps = ""
            for k, v in sorted(self.pure_rl_smooth_q.items()):
                _write(day=int(current_day), lender=self.name, kind="smooth", key=k, q=v,
                       visits=self.pure_rl_smooth_visit_counts.get(k, 0), chosen=out, epsilon=eps)
        return out

    def update_rl5(self, current_day, close_block=False):
        first = self.rl5_block_start_capital is None
        count = self.rl5_update_count
        held = self.rl5_current_action
        out = orig_rl5(self, current_day, close_block)
        if first or self.rl5_update_count > count:
            try:
                eps = round(float(self.effective_rl5_epsilon()), 4)
            except Exception:
                eps = ""
            for a, v in sorted(self.rl5_q.items()):
                _write(day=0 if first else int(current_day), lender=self.name, kind="rl50", key=f"{a:g}", q=v,
                       visits=self.rl5_visit_counts.get(a, 0), chosen="" if first else f"{held:g}",
                       reward="" if first else round(float(self.rl5_last_reward), 6), epsilon=eps)
        return out

    if hasattr(sim.Financier, "update_cohort10_policy"):
        orig_c10 = sim.Financier.update_cohort10_policy
        _S["orig"]["c10"] = orig_c10

        def update_c10(self):
            held = self.cohort10_current_action
            out = orig_c10(self)
            if self.apr_strategy == sim.LADDER_ONLY_STRATEGY:
                return out
            day = int(self.cohort10_decision_count * cfg.COHORT10_DECISION_INTERVAL_DAYS)
            try:
                eps = round(float(self.effective_cohort10_epsilon()), 4)
            except Exception:
                eps = ""
            for a, v in sorted(self.cohort10_q.items()):
                if self.apr_strategy in sim.LOAN_RETURN_COHORT_STRATEGIES and self.cohort10_closed_loan_counts[a] == 0:
                    v = None
                _write(day=day, lender=self.name, kind="cohort10", key=f"{a:g}", q=v,
                       visits=self.cohort10_visit_counts.get(a, 0), chosen=f"{held:g}",
                       reward=self.cohort10_last_rewards.get(a, ""), epsilon=eps)
            return out

        sim.Financier.update_cohort10_policy = update_c10

        if hasattr(sim.Financier, "_cohort10_ladder_step"):
            orig_ladder = sim.Financier._cohort10_ladder_step

            def ladder_step(self, accepted, current_day=None, lot_amount=None, tenor=None):
                tested = self.cohort10_current_action
                orig_ladder(self, accepted, current_day, lot_amount, tenor)
                day = current_day if current_day is not None else int(self.cohort10_decision_count * cfg.COHORT10_DECISION_INTERVAL_DAYS)
                _write(day=day, lender=self.name, kind="ladder", key=f"{tested:g}", chosen="accepted" if accepted else "rejected")

            sim.Financier._cohort10_ladder_step = ladder_step
    run_exp.run_simulation = run_simulation
    sim.Financier.choose_pure_rl_smooth_curve = choose
    sim.Financier.update_rl5_capital_policy = update_rl5

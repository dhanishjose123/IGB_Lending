#!/usr/bin/env python
"""Offline unrestricted Q-learning from rounded teacher rate-change intervals.

No market simulation. Uses paired decisions/daily_record logs, excludes loan
drain, rounds rates to 0.5, and skips deltas outside the existing action set.
Rewards use projected rates with teacher utilisation: approximate demonstrations,
not measured counterfactual student returns. Source Q-table is never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_DOWN
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

import rate_move_learner as learner
from teacher_jump_policy import SIGN_LIMITED_FINAL_Q, load_student_start

HERE = Path(__file__).resolve().parent
TEACHER = "Fin_UtilProfitEstimator"
MOVES = learner.MOVES
UPDATE_COLUMNS = ["run", "day", "end_day", "days", "teacher_action", "state", "next_state", "raw_old_rate", "raw_new_rate",
    "rounded_old_rate", "rounded_new_rate", "move", "util_before", "util_after", "score_before", "score_after",
    "reward", "terminal", "approximate_action", "status", "q_before", "q_after", "visits", "gamma_effective"]

BAND_MAP = {"below50":"50orless", "50orless":"50orless", "50to60":"50to70", "60to70":"50to70",
            "70to80":"70to90", "80to90":"70to90", "above90":"90plus",
            "50to70":"50to70", "70to90":"70to90", "90plus":"90plus"}


def util_band(util):
    if not math.isfinite(util) or not 0 <= util <= 1:
        raise ValueError("Utilisation must be a finite fraction in [0,1]")
    if util >= .90:
        return "90plus"
    if util >= .70:
        return "70to90"
    if util > .50:
        return "50to70"
    return "50orless"


def coarsen_state(state):
    band,rate,score = state.split("|")
    if not band.startswith("util_") or band[5:] not in BAND_MAP:
        raise ValueError(f"Unknown source utilisation band: {state}")
    return "|".join(("util_"+BAND_MAP[band[5:]],rate,score))


def merge_source_states(payload):
    """Visit-weighted merge; preserve each action's total historical visits."""
    counts,weighted,contributors = {},{},{}
    initial = payload["config"].get("initial_q",-.01)
    for state,q in payload["q"].items():
        new = coarsen_state(state)
        if new not in counts:
            counts[new] = [0]*len(MOVES)
            weighted[new] = [0.0]*len(MOVES)
            contributors[new] = []
        contributors[new].append(state)
        for i,n in enumerate(payload["n"][state]):
            counts[new][i] += n
            weighted[new][i] += q[i]*n
    q = {state:[weighted[state][i]/n if n else initial for i,n in enumerate(visits)]
         for state,visits in counts.items()}
    assert sum(sum(n) for n in counts.values()) == sum(sum(n) for n in payload["n"].values())
    return q,counts,contributors


def round_rate(value):
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError("Nonfinite APR")
    return float((value * 2).to_integral_value(rounding=ROUND_HALF_DOWN) / 2)


def state_from(previous, current, direction):
    delta = current["rate"]-previous["rate"]
    if abs(delta) > 1e-6:
        direction = "positive" if delta > 0 else "negative"
    score = "positive" if current["score"]-previous["score"] >= -1e-9 else "negative"
    return f"util_{util_band(current['util'])}|ratechg_{direction}|scorechg_{score}", direction


def block(daily, start, end, rate):
    if end < start or any(day not in daily for day in range(start,end+1)):
        raise ValueError(f"Missing daily observations {start}..{end}")
    values = [float(daily[day]["utilisation"]) for day in range(start,end+1)]
    if any(not math.isfinite(u) or u < -1e-6 or u > 1+1e-6 for u in values):
        raise ValueError("Invalid utilisation observations")
    util = sum(min(1.0,max(0.0,u)) for u in values)/len(values)
    return dict(rate=rate,util=util,score=rate*util)


def build_transitions(decisions, daily_rows, horizon, run, util_weight=.2, apr_min=3, apr_max=30):
    """Non-overlapping holds after each raw teacher rate change, before drain."""
    daily = {}
    for row in daily_rows:
        day = int(row["day"])
        if not 1 <= day < horizon:
            continue
        if day in daily and daily[day] != row:
            raise ValueError(f"Conflicting daily records on day {day}")
        daily[day] = row
    per_day = {}
    excluded_drain, duplicates = 0, 0
    for row in decisions:
        if row.get("financier") != TEACHER:
            continue
        day = int(row["day"])
        if day >= horizon or row.get("action") == "hold_after_experiment_horizon":
            excluded_drain += 1
            continue
        if day < 1:
            continue
        if day in per_day:
            old = per_day[day]
            if (old["old_apr"],old["new_apr"]) != (row["old_apr"],row["new_apr"]):
                raise ValueError(f"Ambiguous multiple decisions on day {day}")
            duplicates += 1
        per_day[day] = row
    changes = [r for _,r in sorted(per_day.items()) if abs(float(r["new_apr"])-float(r["old_apr"])) > 1e-8]
    audit = dict(raw_changes=len(changes),excluded_drain_rows=excluded_drain,duplicate_decisions=duplicates,
                 unobserved_final_changes=0)
    if not changes:
        return [],audit
    first = changes[0]
    day = int(first["day"])
    rate = round_rate(first["old_apr"])
    before = block(daily,max(1,day-4),day,rate)
    previous = block(daily,max(1,day-9),day-5,rate) if day > 5 else before
    state,direction = state_from(previous,before,"none")
    transitions = []
    for i,row in enumerate(changes):
        day = int(row["day"])
        end = int(changes[i+1]["day"]) if i+1 < len(changes) else horizon-1
        if end <= day:
            audit["unobserved_final_changes"] += 1
            continue
        raw_old,raw_new = float(row["old_apr"]),float(row["new_apr"])
        old,new = round_rate(raw_old),round_rate(raw_new)
        if not apr_min <= old <= apr_max or not apr_min <= new <= apr_max:
            raise ValueError("Teacher rates outside the student's APR limits")
        if abs(before["rate"]-old) > 1e-8:
            raise ValueError(f"Broken rate-change chain on day {day}")
        # In these logs, the new rate applies to the next day's observations.
        if any(abs(float(daily[d]["rate_in_force"])-raw_new) > .001
               for d in range(day+1,end+1) if d in daily):
            raise ValueError(f"Applied daily rates disagree with decision on day {day}")
        after = block(daily,day+1,end,new)
        next_state,direction = state_from(before,after,direction)
        move = new-old
        reward = after["score"]-before["score"]+util_weight*100*(after["util"]-before["util"])
        transitions.append(dict(run=run,day=day,end_day=end,days=end-day,teacher_action=row.get("action",""),state=state,next_state=next_state,
            raw_old_rate=raw_old,raw_new_rate=raw_new,rounded_old_rate=old,rounded_new_rate=new,move=move,
            util_before=before["util"],util_after=after["util"],score_before=before["score"],score_after=after["score"],
            reward=reward,terminal=end == horizon-1,
            approximate_action=abs(raw_old-old)>1e-8 or abs(raw_new-new)>1e-8,
            status="pending" if move in MOVES else "skipped_move_not_in_action_set"))
        before,state = after,next_state
    return transitions,audit


class UnrestrictedTable(learner.QTable):
    """Existing jump set, with no directional mask on choice or bootstrap."""
    def row(self,state):
        if state not in self.q:
            self.q[state] = [self.config.get("initial_q",-.01)]*len(MOVES)
            self.n[state] = [0]*len(MOVES)
        return self.q[state],self.n[state]


def apply_transition(table,row):
    if row["status"].startswith("skipped"):
        return False
    index = MOVES.index(row["move"])
    alpha,gamma = table.config["alpha"],table.config["gamma"]
    effective = gamma**(row["days"]/5.0)
    if row["terminal"]:
        q,n = table.row(row["state"])
        before = q[index]
        q[index] += alpha*(row["reward"]-before)
        n[index] += 1
        after = q[index]
    else:
        allowed = learner.allowed_moves(row["rounded_new_rate"],table.config["apr_min"],table.config["apr_max"])
        before,after = table.update(row["state"],index,row["reward"],row["next_state"],allowed,alpha,effective)
    row.update(status="updated",q_before=before,q_after=after,visits=table.n[row["state"]][index],gamma_effective=effective)
    return True


def csv_rows(path):
    data = path.read_bytes()
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")))),hashlib.sha256(data).hexdigest()


def write_json(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=1,sort_keys=True),encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SIGN_LIMITED_FINAL_Q)
    parser.add_argument("--log-dir",type=Path,default=Path(os.environ.get("TEMP","."))/"utilbandit_logs")
    parser.add_argument("--name",default="trend4_c10_offline_ta_round05_unrestricted")
    parser.add_argument("--dry-run",action="store_true")
    opts = parser.parse_args()
    source = load_student_start(opts.source)
    output = (HERE/"results"/opts.name).resolve()
    if output.parent != (HERE/"results").resolve() or output == opts.source.resolve().parent:
        parser.error("Use a separate direct folder under rl_move/results")
    if not opts.dry_run and output.exists() and any(output.iterdir()):
        parser.error("Output is not empty; choose a new name")
    files = sorted(opts.log_dir.glob("*_ta_*_decisions.csv"))
    if not files:
        parser.error("No ta teacher decision logs found")
    old_config = source["config"]
    config = {k:v for k,v in old_config.items() if k not in (
        "target_bases","minimum_new_visits_per_observed_base_state_jump","training_policy",
        "source_q_table","source_sha256","source_block_days")}
    config.update(state="trend4",utilisation_bands=["u <=50%","50% < u <70%","70% <= u <90%","u >=90%"],
        training_policy="unrestricted_epsilon_greedy",action_sign_restrictions=False,
        bootstrap_policy="max_all_apr_legal_moves",offline_learning="q_learning",
        offline_teacher_variant="ta",offline_rate_rounding="nearest_0.5_ties_lower",
        offline_reward="rounded_rate_times_logged_utilisation_change_plus_util_weight",
        discount_time_unit_days=5,source_q_table=source["warm_start"]["source_q_table"],
        source_sha256=source["warm_start"]["source_sha256"],
        offline_state_observation="nonoverlapping_teacher_hold_means_initial_last_two_5day_windows")
    table = UnrestrictedTable(config)
    table.q,table.n,contributors = merge_source_states(source)
    table.episodes_done = source["episodes_done"]
    merged_q = json.loads(json.dumps(table.q))
    inherited = json.loads(json.dumps(table.n))
    all_rows,manifest,rejected = [],[],[]
    totals = Counter()
    for number,path in enumerate(files,1):
        horizon = re.search(r"_(\d+)d_",path.name)
        daily_path = path.with_name(path.name.replace("_decisions.csv","_daily_record.csv"))
        try:
            if horizon is None:
                raise ValueError("No experiment horizon in filename")
            decisions,decision_hash = csv_rows(path)
            daily,daily_hash = csv_rows(daily_path)
            rows,audit = build_transitions(decisions,daily,int(horizon.group(1)),path.stem,
                old_config["util_reward_weight"],old_config["apr_min"],old_config["apr_max"])
        except (ValueError,KeyError,OSError) as error:
            rejected.append(dict(path=str(path),reason=str(error)))
            continue
        totals.update(audit)
        updated = sum(apply_transition(table,row) for row in rows)
        totals["updates"] += updated
        totals["skipped_unsupported_moves"] += len(rows)-updated
        totals["updated_rounded_holds"] += sum(r["status"]=="updated" and r["move"]==0 for r in rows)
        totals["approximate_updates"] += sum(r["status"]=="updated" and r["approximate_action"] for r in rows)
        totals["two_day_updates"] += sum(r["status"]=="updated" and r["days"]==2 for r in rows)
        all_rows.extend(rows)
        manifest.append(dict(decisions=str(path),decisions_sha256=decision_hash,daily_record=str(daily_path),
            daily_sha256=daily_hash,horizon=int(horizon.group(1)),updates=updated,**audit))
        if number%50==0:
            print(f"Read {number}/{len(files)} logs; {totals['updates']} Q updates",flush=True)
    if totals["updates"] == 0:
        raise SystemExit(f"No usable transitions. Rejected: {rejected[:5]}")
    delta = {state:[value-inherited.get(state,[0]*len(MOVES))[i] for i,value in enumerate(n)] for state,n in table.n.items()}
    assert sum(sum(n) for n in delta.values()) == totals["updates"]
    assert all(c >= 0 for n in delta.values() for c in n)
    assert hashlib.sha256(opts.source.read_bytes()).hexdigest() == source["warm_start"]["source_sha256"]
    report = dict(source=source["warm_start"],source_config=old_config,variant="ta",logs_found=len(files),
        trajectories_used=len(manifest),rejected_trajectories=rejected,counts=dict(totals),
        source_states=len(source["q"]),merged_source_states=len(merged_q),states=len(table.q),
        states_with_new_updates=sum(any(n) for n in delta.values()),utilisation_bands=config["utilisation_bands"],
        simulation_episodes_unchanged=table.episodes_done,offline_passes=1,action_sign_restrictions=False,
        action_set=list(MOVES),output=str(output),
        limitations=["Rounded-rate rewards reuse teacher utilisation: approximate offline demonstrations, not measured student outcomes.",
            "Pooled ta logs include other capitals/shocks and regime changes; this is not 10M-only training.",
            "Each raw teacher rate-change hold is one transition; daily waits are not repeatedly credited.",
            "Unsupported rounded jumps are skipped, not split into invented observations.",
            "Values are warm-started across different observation durations; gamma is raised to elapsed_days/5.",
            "Inherited Q estimates are merged by visits, not recomputed from historical raw experience.",
            "Old aggregate history cannot separate exact 50%/90% visits; new raw-log states apply <=50% and >=90% boundaries correctly."])
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_config','rejected_trajectories')},indent=2),flush=True)
    print(f"Rejected trajectories: {len(rejected)}; first reasons: {rejected[:3]}",flush=True)
    if opts.dry_run:
        print("Dry run only; source and output files unchanged.")
        return
    output.mkdir(parents=True,exist_ok=True)
    payload = dict(config=config,moves=list(MOVES),episodes_done=table.episodes_done,q=table.q,n=table.n,
                   offline_trajectories_done=len(manifest),offline_updates_done=totals["updates"],warm_start=source["warm_start"])
    write_json(output/"q_table.json",payload)
    write_json(output/"offline_visits.json",delta)
    write_json(output/"inherited_visits.json",inherited)
    write_json(output/"merged_initial_q.json",dict(q=merged_q,n=inherited,source_states=contributors))
    write_json(output/"report.json",report)
    write_json(output/"manifest.json",manifest)
    with (output/"updates.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=UPDATE_COLUMNS,extrasaction="raise")
        writer.writeheader()
        writer.writerows(all_rows)
    with (output/"q_table.csv").open("w",encoding="utf-8",newline="") as f:
        columns = ["state","move","q_value","visits","inherited_visits","offline_visits"]
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for state in sorted(table.q):
            for i,move in enumerate(MOVES):
                writer.writerow(dict(state=state,move=move,q_value=table.q[state][i],visits=table.n[state][i],
                    inherited_visits=inherited.get(state,[0]*len(MOVES))[i],offline_visits=delta[state][i]))
    learner.QTable.load(output/"q_table.json",config)
    print(f"Saved separately: {output/'q_table.json'}",flush=True)


if __name__ == "__main__":
    main()

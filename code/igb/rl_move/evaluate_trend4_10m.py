#!/usr/bin/env python
"""Frozen evaluation of a four-band Q-table; capital and start APR configurable."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import train_rl_move as base
import offline_update_teacher_logs as offline
import breakeven_floor
from quarter_actions import QUARTER_MOVES
from teacher_jump_policy import STUDENT_START_Q, load_student_start

HERE = Path(__file__).resolve().parent
CHOICE_COLUMNS = ["day","state","move","chosen_by","decision_q","support_visits",
                  "stored_state_q","stored_state_visits","source_states","breakeven","grid_floor"]
FLOOR_COLUMNS = ["day","rate_in_force","n_closed","n_recent","half_life_days","breakeven",
                 "grid_floor","floor_active","above_apr_max","forced_rate"]


class FrozenTable(base.learner.QTable):
    @property
    def moves(self):
        return tuple(self.config.get("action_moves",base.learner.MOVES))

    def allowed_moves(self,rate,apr_min,apr_max):
        return [i for i,m in enumerate(self.moves) if apr_min-1e-9 <= rate+m <= apr_max+1e-9]

    def row(self,state):
        if state in self.q:
            return self.q[state],self.n[state]
        # Evaluation of an unseen state must not change the saved table.
        return [self.config.get("initial_q",-.01)]*len(self.moves),[0]*len(self.moves)

    def choose(self,state,allowed,epsilon,rng,training):
        if training or epsilon != 0:
            raise ValueError("Frozen evaluation requires no training or exploration")
        q,n = self.row(state)
        tried = [i for i in allowed if n[i] > 0]
        sources = []
        decision_q,support = q,n
        how = "best"
        if not tried:
            parts = state.split("|")
            if len(parts)==3 and parts[1]=="ratechg_none":
                sources = [f"{parts[0]}|ratechg_{direction}|{parts[2]}" for direction in ("positive","negative")]
                sources = [key for key in sources if key in self.q]
                support = [sum(self.n[key][i] for key in sources) for i in range(len(q))]
                decision_q = [sum(self.q[key][i]*self.n[key][i] for key in sources)/count
                              if count else self.config.get("initial_q",-.01) for i,count in enumerate(support)]
                tried = [i for i in allowed if support[i] > 0]
                how = "backoff_same_util_score"
        if tried:
            index = max(tried,key=lambda i:(decision_q[i],-abs(self.moves[i])))
        else:
            index,how = self.moves.index(0.),"hold_unknown_state"
        contributors = [key for key in sources if self.n[key][index] > 0] if how=="backoff_same_util_score" else ([state] if n[index] else [])
        self.last_choice = dict(state=state,move=self.moves[index],chosen_by=how,
            decision_q=decision_q[index],support_visits=support[index],stored_state_q=q[index],
            stored_state_visits=n[index],source_states=";".join(contributors))
        return index,how

    def update(self,*args,**kwargs):
        raise RuntimeError("Q updates are disabled in frozen evaluation")


def make_process(table,args,mode,episode,epsilon,decisions,daily):
    training = mode == "train" and getattr(args,"learning",False)
    if (mode != "test" and not training) or not 0<=epsilon<=1 or (not training and epsilon != 0):
        raise ValueError("Frozen tests require epsilon0; explicit training allows epsilon in [0,1]")

    def process(env,financiers,borrowers,days,seed):
        rng = random.Random(seed*1009+episode) if training else None
        me = next(f for f in financiers if f.name == base.LENDER)
        previous,pending = None,None
        readings,choices,floors = [],[],[]
        direction = "none"
        settled = False
        while True:
            yield env.timeout(1)
            day = int(env.now)
            if day >= days:
                if hasattr(args,"folder"):
                    base.append_rows(args.folder/"policy_choices.csv",CHOICE_COLUMNS,choices)
                    base.append_rows(args.folder/"breakeven.csv",FLOOR_COLUMNS,floors)
                return
            rate = float(me.base_apr)
            util = min(1.0,max(0.0,1-me.wallet/max(1.0,me.capital)))
            daily.append(dict(mode=mode,episode=episode,seed=seed,day=day,rate=rate,utilisation=util,score=rate*util))
            readings.append((util,rate*util))
            be_enabled = getattr(args,"be_floor","none") == "tenor30"
            info = breakeven_floor.estimate(me,day,getattr(args,"be_offset",0.),args.apr_min,args.apr_max) if be_enabled else dict(
                n_closed=0,n_recent=0,half_life_days=None,breakeven=None,grid_floor=args.apr_min,
                floor_active=False,above_apr_max=False)
            floor_row = dict(day=day,rate_in_force=rate,**info,forced_rate="")
            if be_enabled:
                floors.append(floor_row)
            override = rate < info["grid_floor"]-1e-9
            length = args.block if settled else 2
            if len(readings) < length and not override and not (training and day == days-1):
                continue
            length = len(readings)
            if settled and getattr(args, "last_day_observation", False):
                block_util, block_score = readings[-1]
            else:
                block_util = sum(v[0] for v in readings) / length
                block_score = sum(v[1] for v in readings) / length
            block = dict(rate=rate,util=block_util,score=block_score,days=length)
            readings = []
            if previous is None:
                previous = block
                if not override:
                    continue
            state,direction = offline.state_from(previous,block,direction)
            allowed = table.allowed_moves(rate,args.apr_min,args.apr_max)
            if pending:
                index = pending.pop("move_index")
                if index is None:
                    q_value,visits = "",0  # A floor override is not a learned jump action.
                else:
                    q,n = table.row(pending["state"])
                    q_value,visits = q[index],n[index]
                delta_util = block["util"] - pending["util_before"]
                util_multiplier = args.util_reward_weight * 100
                if getattr(args, "strong_drop_penalty", False) and delta_util <= -0.10 + 1e-9:
                    util_multiplier = 100
                reward = block["score"] - pending["score_before"] + util_multiplier * delta_util
                after = q_value
                if training and index is not None:
                    next_allowed = breakeven_floor.permitted_moves(rate,table.moves,allowed,info["grid_floor"])
                    # Safety intervention ends this learned transition. The external
                    # floor correction itself must never receive action credit.
                    terminal = override or day+args.block >= days
                    q_value,after = table.learn(pending["state"],index,reward,state,next_allowed,
                        day-pending["decision_day"],terminal)
                    visits = table.n[pending["state"]][index]
                pending.update(rate_after=rate,util_after=block["util"],score_after=block["score"],days_at_rate_after=day-pending["decision_day"],
                    reward=reward,next_state=state,q_before=q_value,q_after=after,visits=visits)
                decisions.append(pending)
                pending = None
            if not settled and not override:
                if abs(previous["util"]-block["util"]) > .02:
                    previous = block
                    continue
                settled = True
                print(f"Utilisation settled day {day}; starting {'learning' if training else 'frozen'} unrestricted decisions",flush=True)
            if override:
                target = info["grid_floor"]
                move = target-rate
                how,index = "breakeven_floor_override",None
                floor_row["forced_rate"] = target
                choices.append(dict(day=day,state=state,move=move,chosen_by=how,decision_q="",support_visits=0,
                    stored_state_q="",stored_state_visits=0,source_states="",breakeven=info["breakeven"],grid_floor=target))
                print(f"Day {day}: breakeven safety floor {rate:g}% -> {target:g}% (BE {info['breakeven']:.6f})",flush=True)
                me.base_apr = target
                pending = dict(mode=mode,episode=episode,seed=seed,decision_day=day,state=state,move=move,
                    move_index=index,chosen_by=how,rate_before=rate,util_before=block["util"],score_before=block["score"])
            elif settled and day+args.block < days:
                allowed = breakeven_floor.permitted_moves(rate,table.moves,allowed,info["grid_floor"])
                index,how = table.choose(state,allowed,epsilon,rng,training)
                move = table.moves[index]
                choices.append(dict(day=day,**table.last_choice,breakeven=info["breakeven"],grid_floor=info["grid_floor"]))
                if how=="backoff_same_util_score":
                    print(f"Day {day}: initial-state backoff {rate:g}% -> {rate+move:g}%; "
                          f"Q={table.last_choice['decision_q']:.6f}, support={table.last_choice['support_visits']} visits",flush=True)
                me.base_apr = rate+move
                pending = dict(mode=mode,episode=episode,seed=seed,decision_day=day,state=state,move=move,
                    move_index=index,chosen_by=how,rate_before=rate,util_before=block["util"],score_before=block["score"])
            previous = block

    return process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=STUDENT_START_Q)
    parser.add_argument("--name",default="trend4_c10_offline_ta_frozen_500d_s30004")
    parser.add_argument("--days",type=int,default=500)
    parser.add_argument("--seed",type=int,default=30004)
    parser.add_argument("--block",type=int,default=5)
    parser.add_argument("--last-day-observation",action="store_true",help="Use the final daily reading after stabilisation")
    parser.add_argument("--capital",type=float,default=10,help="capital in millions")
    parser.add_argument("--shock",type=float,default=0,help="price-volatility shock multiplier")
    parser.add_argument("--start",type=float,default=3,help="initial APR percent")
    parser.add_argument("--be-floor",choices=("none","tenor30"),default="tenor30",
                        help="Stage 0 tenor30 floor; none reproduces no-floor policy")
    parser.add_argument("--be-offset",type=float,choices=(0.,1.,2.),default=0.,help="BE+0/1/2; ignored if no estimate or BE=0")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--output-root",type=Path,default=HERE/"results",help="result root within rl_move/results")
    opts = parser.parse_args()
    if opts.days < 20 or opts.block < 1:
        parser.error("days >=20 and block >=1 required")
    if not math.isfinite(opts.capital) or opts.capital <= 0:
        parser.error("capital must be a positive finite number of millions")
    if not math.isfinite(opts.shock) or opts.shock < 0:
        parser.error("shock must be a finite nonnegative multiplier")
    if not math.isfinite(opts.start) or not 3 <= opts.start <= 30 or not (opts.start*2).is_integer():
        parser.error("start must be on the 0.5-point grid within APR 3-30%")
    source = opts.source.resolve()
    source_bytes = source.read_bytes()
    source_moves = json.loads(source_bytes)["moves"]
    expected_moves = QUARTER_MOVES if source_moves == list(QUARTER_MOVES) else base.learner.MOVES
    payload = load_student_start(source, expected_moves)
    config = {**payload["config"], "action_moves": list(expected_moves)}
    if config.get("state") != "trend4" or config.get("action_sign_restrictions") is not False:
        parser.error("Expected the four-band table with sign rules disabled")
    output_root = opts.output_root.resolve()
    folder = (output_root/opts.name).resolve()
    if not output_root.is_relative_to((HERE/"results").resolve()) or folder.parent != output_root or folder == source.parent:
        parser.error("Use a separate direct results folder")
    args = argparse.Namespace(child="test",episode=payload["episodes_done"],seed=opts.seed,folder=folder,
        capital=opts.capital,days=opts.days,shock=opts.shock,start=opts.start,warmup=4,block=opts.block,apr_min=3.,apr_max=30.,
        alpha=config["alpha"],gamma=config["gamma"],eps_start=0.,eps_end=0.,eps_episodes=40,
        use_rate=False,util_reward_weight=config["util_reward_weight"],be_floor=opts.be_floor,be_offset=opts.be_offset,
        last_day_observation=opts.last_day_observation,strong_drop_penalty=config.get("strong_drop_penalty",False))
    table = FrozenTable(config)
    table.q,table.n,table.episodes_done = payload["q"],payload["n"],payload["episodes_done"]
    fingerprint = json.dumps(dict(q=table.q,n=table.n,episodes=table.episodes_done),sort_keys=True)
    if source.read_bytes() != source_bytes:
        raise RuntimeError("Source Q-table changed while loading")
    print(f"Frozen unrestricted four-band evaluation: {opts.capital:g}M, {opts.days} days, shock {opts.shock:g}, seed {opts.seed}, block {opts.block}.\n"
          f"Start {opts.start:g}%; first decision after utilisation stabilises (zero allowed); epsilon 0%; no Q updates.\n"
          f"Action count: {len(table.moves)}; observations: {'final day of each block' if opts.last_day_observation else 'block mean'}.\n"
          "Missing initial state: same-utilisation/same-score visit-weighted direction backoff.\n"
          f"Breakeven floor: {opts.be_floor}, BE+{opts.be_offset:g}; minimum 30 closed loans; upward 0.5 grid.\n"
          f"Source: {source}\nOutput: {folder}",flush=True)
    if opts.dry_run:
        return
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit("Output exists; choose a new name")
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"q_table.json").write_bytes(source_bytes)
    offline.write_json(folder/"evaluation_config.json",dict(source=str(source),source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        capital_m=opts.capital,days=opts.days,seed=opts.seed,block_days=opts.block,stabilisation_block_days=2,
        exploration=0,learning=False,action_sign_restrictions=False,start_rate=opts.start,shock=opts.shock,source_episodes=table.episodes_done,
        observation_mode="last_day" if opts.last_day_observation else "block_mean",action_count=len(table.moves),
        strong_drop_penalty=args.strong_drop_penalty,
        stable_zero_utilisation_allowed=True,unknown_initial_state_policy="same_util_score_visit_weighted_backoff_then_hold",
        breakeven_rule=opts.be_floor,breakeven_offset=opts.be_offset,breakeven_min_closed=30,
        breakeven_rounding="ceil_to_0.5",breakeven_daily_safety_check=True))
    base.make_daily_process = make_process
    base.run_episode(args,table)
    assert fingerprint == json.dumps(dict(q=table.q,n=table.n,episodes=table.episodes_done),sort_keys=True)
    assert source.read_bytes() == source_bytes
    assert (folder/"q_table.json").read_bytes() == source_bytes
    result = base.read_rows(folder/"episodes.csv")[0]
    decision_rows = base.read_rows(folder/"decisions.csv")
    floor_overrides = sum(row["chosen_by"]=="breakeven_floor_override" for row in decision_rows)
    offline.write_json(folder/"evaluation_summary.json",dict(completed_decisions=len(decision_rows),
        completed_floor_overrides=floor_overrides,completed_rl_decisions=len(decision_rows)-floor_overrides,
        source_q_values_and_visits_unchanged=True))
    print(f"Finished: profit {float(result['total_profit'])/1e6:.3f}M; rank {result['rank']}/{result['lenders']}; "
          f"{result['decisions']} decisions. Source and frozen Q/visit counts unchanged.",flush=True)


if __name__ == "__main__":
    main()

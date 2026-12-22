#!/usr/bin/env python
"""One training episode, warm-started from a separate Q checkpoint."""
import argparse
import hashlib
from pathlib import Path

import evaluate_trend4_10m as policy
import offline_update_teacher_logs as offline
from teacher_jump_policy import load_student_start

HERE = Path(__file__).resolve().parent


class LearningTable(policy.FrozenTable):
    """Keep the established greedy policy; learn the actually observed transitions."""
    def row(self,state):
        if state not in self.q:
            self.q[state] = [self.config.get("initial_q",-.01)]*len(self.moves)
            self.n[state] = [0]*len(self.moves)
        return self.q[state],self.n[state]

    def choose(self,state,allowed,epsilon,rng,training):
        if training and rng.random()<epsilon:
            index=rng.choice(allowed)
            q,n=self.row(state)
            self.last_choice=dict(state=state,move=self.moves[index],chosen_by="explore",
                decision_q=q[index],support_visits=n[index],stored_state_q=q[index],
                stored_state_visits=n[index],source_states=state if n[index] else "")
            return index,"explore"
        return super().choose(state,allowed,0,None,False)

    def save(self,path):
        offline.write_json(path,dict(config=self.config,moves=list(self.moves),episodes_done=self.episodes_done,q=self.q,n=self.n))

    def learn(self,state,index,reward,next_state,allowed,elapsed,terminal=False):
        if elapsed <= 0:
            raise ValueError("Transition must contain observations after the action")
        q,n = self.row(state)
        before = q[index]
        if terminal:
            continuation = 0.
        else:
            if not allowed:
                raise ValueError("Nonterminal transition has no permitted next actions")
            next_q,_ = self.row(next_state)
            continuation = self.config["gamma"]**(elapsed/5.)*max(next_q[i] for i in allowed)
        q[index] += self.config["alpha"]*(reward+continuation-before)
        n[index] += 1
        return before,q[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--folder",required=True,type=Path)
    parser.add_argument("--market",choices=("constant","1c","1e"),default="constant")
    parser.add_argument("--capital",type=float,required=True)
    parser.add_argument("--shock",type=float,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--days",type=int,required=True)
    parser.add_argument("--start",type=float,default=9.)
    parser.add_argument("--block",type=int,default=2)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--quarter-jumps",action="store_true")
    parser.add_argument("--exploration",type=float,default=0.)
    opts = parser.parse_args()
    grid=4 if opts.quarter_jumps else 2
    if not 0<=opts.exploration<=1: parser.error("Exploration must be in [0,1]")
    if opts.days < 20 or opts.block < 1 or not 3 <= opts.start <= 30 or not (opts.start*grid).is_integer():
        parser.error("days >=20, block >=1 and start on the APR 3-30 half-point grid required")
    if not 0 < opts.capital < float("inf") or not 0 <= opts.shock < float("inf"):
        parser.error("Positive finite capital and finite nonnegative shock required")
    source,folder = opts.source.resolve(),opts.folder.resolve()
    if not folder.is_relative_to((HERE/"results").resolve()) or source.is_relative_to(folder):
        parser.error("Use a separate output folder under rl_move/results")
    from quarter_actions import QUARTER_MOVES
    payload = load_student_start(source,QUARTER_MOVES if opts.quarter_jumps else None)
    config = dict(payload["config"])
    if config.get("state") != "trend4" or config.get("action_sign_restrictions") is not False:
        parser.error("Expected unrestricted four-band Q table")
    config.update(training_policy="epsilon_greedy_uniform_legal_with_initial_state_backoff",eps_start=opts.exploration,eps_end=opts.exploration,
        bootstrap_policy="max_apr_and_BE_legal_moves",discount_time_unit_days=5,
        observation_block_days=opts.block,training_start_rate=opts.start,
        block=opts.block,warmup=4,start_rate=opts.start,days=opts.days,capital_m=opts.capital,
        shock=opts.shock,last_episode_market=opts.market,mixed_market_training=True,
        training_market="continual_stage0_stage1_stage1c_stage1e",breakeven_rule="tenor30_BE+0")
    if opts.quarter_jumps: config["action_moves"]=list(QUARTER_MOVES)
    table = LearningTable(config)
    table.q,table.n,table.episodes_done = payload["q"],payload["n"],payload["episodes_done"]
    input_bytes = source.read_bytes()
    input_hash = hashlib.sha256(input_bytes).hexdigest()
    before_visits = sum(map(sum,table.n.values()))
    args = argparse.Namespace(**vars(opts),child="train",episode=table.episodes_done+1,learning=True,
        warmup=4,apr_min=3.,apr_max=30.,alpha=config["alpha"],gamma=config["gamma"],
        eps_start=opts.exploration,eps_end=opts.exploration,eps_episodes=40,use_rate=False,
        util_reward_weight=config["util_reward_weight"],be_floor="tenor30",be_offset=0.)
    args.folder = folder
    print(f"Continual learning episode {args.episode}: {opts.market}, {opts.capital:g}M, "
          f"{opts.days} days, seed {opts.seed}; start {opts.start:g}%, block {opts.block}; epsilon {opts.exploration:g}, BE+0.",flush=True)
    if opts.dry_run:
        return
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit("Output exists; incomplete output is preserved. Use another folder after inspection.")
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"input_q_table.json").write_bytes(input_bytes)
    saved_config=dict(market=opts.market,capital=opts.capital,
        shock=opts.shock,seed=opts.seed,days=opts.days,start=opts.start,block=opts.block,
        source_sha256=input_hash,source_episodes=payload["episodes_done"],exploration=opts.exploration,
        learning=True,sign_rules=False,breakeven="tenor30_BE+0")
    if opts.quarter_jumps: saved_config["action_moves"]=list(QUARTER_MOVES)
    offline.write_json(folder/"training_config.json",saved_config)
    policy.base.make_daily_process = policy.make_process
    policy.base.run_episode(args,table)
    if source.read_bytes() != input_bytes:
        raise RuntimeError("Input checkpoint changed during the episode")
    decisions = policy.base.read_rows(folder/"decisions.csv")
    updates = sum(r["chosen_by"] != "breakeven_floor_override" for r in decisions)
    after_visits = sum(map(sum,table.n.values()))
    if after_visits-before_visits != updates or table.episodes_done != args.episode:
        raise RuntimeError("Q visit/episode accounting does not match completed transitions")
    if opts.market != "constant":
        for suffix in ("daily","schedule"):
            if not (folder/"regime"/f"rl_move_seed{opts.seed}_{suffix}.csv").is_file():
                raise RuntimeError("Regime hook did not write its audit logs")
    offline.write_json(folder/"training_summary.json",dict(input_sha256=input_hash,
        output_sha256=hashlib.sha256((folder/"q_table.json").read_bytes()).hexdigest(),
        episode=args.episode,updates=updates,visits_before=before_visits,visits_after=after_visits,
        completed_decisions=len(decisions),floor_overrides=len(decisions)-updates))
    print(f"Finished episode {args.episode}: {updates} Q updates; {after_visits} total visits.",flush=True)


if __name__ == "__main__":
    main()

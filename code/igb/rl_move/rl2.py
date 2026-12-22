#!/usr/bin/env python
"""RL-2: three utilisation bands, signed gap from best APR, score vs prior best.

RL-1 files/table remain unchanged. This schema starts fresh unless explicitly
loaded from another RL-2 table. Best-score reference resets for each market.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import bounded_score_rl as rl1

base=rl1.base
write_json=rl1.offline.write_json
HERE=Path(__file__).resolve().parent
SCHEMA='rl2_util3_signedgap7_bestscore2'
MOVES=(-5.,-2.,-1.,-.5,-.25,0.,.25,.5,1.,2.,5.)
UTILS=('below50','50to80','above80')
GAPS=('neg_far','neg_mid','neg_small','zero','pos_small','pos_mid','pos_far')
STATES={f'util_{u}|gap_{g}|scorechg_{s}' for u in UTILS for g in GAPS for s in ('positive','negative')}


def util_band(util):
    if not math.isfinite(util) or not 0<=util<=1: raise ValueError('utilisation must be in [0,1]')
    return 'below50' if util<.5 else 'above80' if util>.8 else '50to80'


def gap_band(gap):
    if not math.isfinite(gap): raise ValueError('rate gap must be finite')
    if abs(gap)<=1e-9: return 'zero'
    magnitude=abs(gap)
    size='far' if magnitude>2+1e-9 else 'small' if magnitude<.5-1e-9 else 'mid'
    return ('pos_' if gap>0 else 'neg_')+size


class BestReference:
    def __init__(self):
        self.best=None
        self.history=[]

    def observe(self,day,block,required_days):
        before=dict(self.best) if self.best is not None else None
        gap=block['rate']-before['rate'] if before else 0.
        delta=block['score']-before['score'] if before else 0.
        state=f"util_{util_band(block['util'])}|gap_{gap_band(gap)}|scorechg_{'positive' if delta>=-1e-9 else 'negative'}"
        eligible=block['days']>=required_days
        improved=eligible and (before is None or block['score']>before['score']+1e-9)
        if improved:
            self.best=dict(day=day,rate=block['rate'],score=block['score'],util=block['util'])
        record=dict(day=day,state=state,rate=block['rate'],utilisation=block['util'],score=block['score'],
            observation_days=block['days'],full_observation=eligible,best_known_before=before is not None,
            reference_rate=before['rate'] if before else '',reference_score=before['score'] if before else '',
            signed_rate_gap=gap,score_change_from_best=delta,best_updated=improved,
            best_rate_after=self.best['rate'] if self.best else '',best_score_after=self.best['score'] if self.best else '')
        self.history.append(record)
        return state,record


class RL2Table(rl1.BoundedTable):
    def __init__(self,config):
        if config.get('state')!=SCHEMA: raise ValueError('RL-2 requires its own state schema')
        super().__init__(config)
        self.reference=BestReference()
        self.reward_upper_bound=None
        self.reward_bound_history=[]

    def observe_reward_bound(self,day,rate,reward):
        threshold=self.config.get('reward_upper_bound_threshold')
        if threshold is None or reward>=threshold: return
        before=self.reward_upper_bound
        self.reward_upper_bound=rate if before is None else min(before,rate)
        self.reward_bound_history.append(dict(day=day,rate=rate,reward=reward,
            previous_bound=before,upper_bound=self.reward_upper_bound))

    def check_floor_bound(self,grid_floor):
        if self.reward_upper_bound is not None and grid_floor>self.reward_upper_bound+1e-9:
            raise ValueError('Breakeven floor exceeds reward upper bound; cannot satisfy both limits')

    def allowed_moves(self,rate,apr_min,apr_max):
        allowed=super().allowed_moves(rate,apr_min,apr_max)
        return [i for i in allowed if not self.config.get('no_hold',False) or abs(self.moves[i])>1e-9]

    def action_anchor(self,current_rate):
        if self.config.get('action_anchor','current')=='best' and self.reference.best is not None:
            return self.reference.best['rate']
        return current_rate

    def legal_actions(self,current_rate,grid_floor):
        self.check_floor_bound(grid_floor)
        anchor=self.action_anchor(current_rate)
        allowed=rl1.breakeven_floor.permitted_moves(anchor,self.moves,self.allowed_moves(anchor,3.,30.),grid_floor)
        if self.config.get('no_hold',False):
            allowed=[i for i in allowed if abs(anchor+self.moves[i]-current_rate)>1e-9]
        if self.reward_upper_bound is not None:
            allowed=[i for i in allowed if anchor+self.moves[i]<=self.reward_upper_bound+1e-9]
        return allowed

    def choose(self,state,allowed,epsilon,rng,training):
        allowed=[i for i in allowed if not self.config.get('no_hold',False) or abs(self.moves[i])>1e-9]
        if not allowed: raise ValueError('No permitted RL-2 rate-changing action')
        index,how=super().choose(state,allowed,epsilon,rng,training)
        if index not in allowed:
            # The inherited unknown-state fallback is Hold. Use a deterministic
            # smallest legal jump when Hold is disabled, including epsilon zero.
            index=min(allowed,key=lambda i:(abs(self.moves[i]),-self.moves[i]))
            q,n=self.row(state)
            how='smallest_legal_jump_unknown_state'
            self.last_choice=dict(state=state,move=self.moves[index],chosen_by=how,
                decision_q=q[index],support_visits=n[index],stored_state_q=q[index],
                stored_state_visits=n[index],source_states='')
        return index,how

    def choose_after_reward(self,state,allowed,epsilon,rng,failed_index=None):
        if failed_index is None or not self.config.get('explore_after_negative_reward',False):
            return self.choose(state,allowed,epsilon,rng,True)
        candidates=[i for i in allowed if i!=failed_index] or list(allowed)
        if not candidates: raise ValueError('No legal action after negative reward')
        q,n=self.row(state)
        untried=[i for i in candidates if n[i]==0]
        index=rng.choice(untried or candidates)
        how='forced_explore_negative_reward'
        self.last_choice=dict(state=state,move=self.moves[index],chosen_by=how,
            decision_q=q[index],support_visits=n[index],stored_state_q=q[index],
            stored_state_visits=n[index],source_states=state if n[index] else '')
        return index,how

    def save(self,path):
        write_json(path,dict(config=self.config,moves=list(self.moves),episodes_done=self.episodes_done,q=self.q,n=self.n,
            best_reference=self.reference.best,rate_observations=self.memory.payload(),
            reward_upper_bound=self.reward_upper_bound,reward_bound_history=self.reward_bound_history))


def load_rl2(path,config):
    table=RL2Table(config)
    if path is None: return table
    payload=json.loads(path.read_text(encoding='utf-8'))
    if payload['config'].get('state')!=SCHEMA or payload['moves']!=list(MOVES):
        raise ValueError('Use an RL-2 table; RL-1 Q-values cannot be relabelled into distance-from-best states')
    if payload['config'].get('action_anchor','current')!=config.get('action_anchor','current'):
        raise ValueError('Action anchor changed: start a separate fresh Q-table')
    if set(payload['q'])!=set(payload['n']) or set(payload['q'])-STATES: raise ValueError('Invalid RL-2 states')
    for state,row in payload['q'].items():
        visits=payload['n'][state]
        if len(row)!=len(MOVES) or len(visits)!=len(MOVES) or any(not math.isfinite(v) for v in row) or any(type(n) is not int or n<0 for n in visits):
            raise ValueError('Invalid RL-2 Q/visit row')
    # Algorithm hyperparameters must match; market/capital/seed may change.
    # Exploration is a run policy, not a change to the meaning of stored Q-values.
    for key in ('alpha','gamma','block','strong_drop_penalty','observation_mode'):
        if payload['config'].get(key)!=config[key]: raise ValueError(f'RL-2 setting changed: {key}')
    table.q,table.n,table.episodes_done=payload['q'],payload['n'],int(payload['episodes_done'])
    return table


def make_process(table,args,mode,episode,epsilon,decisions,daily):
    if mode!='train': raise ValueError('RL-2 supports explicit training runs')
    def process(env,financiers,borrowers,days,seed):
        me=next(f for f in financiers if f.name==base.LENDER)
        rng=random.Random(seed*1009+episode)
        previous,pending=None,None
        settled=False; readings=[]; choices=[]; floors=[]; rewards=[]
        last_state=getattr(table,'initial_state','util_below50|gap_zero|scorechg_positive')
        last_audit=dict(reference_rate='',reference_score='',signed_rate_gap='',score_change_from_best='',
            best_rate_after='',best_score_after='')
        try:
            while True:
                yield env.timeout(1)
                day=int(env.now)
                if day>=days: return
                rate=float(me.base_apr)
                util=min(1.,max(0.,1-me.wallet/max(1.,me.capital)))
                daily.append(dict(mode=mode,episode=episode,seed=seed,day=day,rate=rate,utilisation=util,score=rate*util))
                readings.append((util,rate*util))
                # ADDED 2026-12-04: optional environment switches for the CB-3 floor stages (RL_BE_FLOOR=none switches the breakeven floor off;
                # RL_BE_OFFSET=1 or 2 adds that many points to the floor). Unset = unchanged behaviour (floor at breakeven +0).
                import os as _os
                if _os.environ.get('RL_BE_FLOOR','')=='none':
                    info=dict(n_closed=0,n_recent=0,half_life_days=None,breakeven=None,grid_floor=args.apr_min,floor_active=False,above_apr_max=False)
                else:
                    info=rl1.breakeven_floor.estimate(me,day,float(_os.environ.get('RL_BE_OFFSET','0') or 0),args.apr_min,args.apr_max)
                table.check_floor_bound(info['grid_floor'])
                floor_row=dict(day=day,rate_in_force=rate,**info,forced_rate=''); floors.append(floor_row)
                override=rate<info['grid_floor']-1e-9
                # Inspect state/score at the end of the configured observation period.
                # Daily BE interventions remain external safety events.
                if len(readings)<args.block and not override: continue
                length=len(readings)
                block=dict(rate=rate,util=readings[-1][0],score=readings[-1][1],days=length)
                readings=[]
                if length>=args.block:
                    state,audit=table.reference.observe(day,block,args.block)
                    last_state,last_audit=state,audit
                else:
                    # No new best comparison during a partial BE interruption.
                    state,audit=last_state,last_audit
                if previous is None:
                    previous=block
                    if not override: continue
                failed_index=None
                if pending is not None:
                    elapsed=day-pending['decision_day']
                    table.memory.observe(day,state,rate,block['util'],block['score'],elapsed,required_days=args.block)
                    index=pending.pop('move_index')
                    # reward_score_only (RL-6): the reward is the change in score (rate x utilisation) alone.
                    components=rl1.measured_reward(dict(score=pending['score_before'],util=pending['util_before']),block,True,
                        drop_score=bool(getattr(table,'reward_score_only',False)))
                    # ADDED 2026-12-05 (CB-4, user): score change plus a utilisation-change term that counts only when the utilisation
                    # change is more than reward_util_threshold (fraction, 0.10 = 10 points) up or down; weight = reward_util_multiplier (20, the older RL-1 weight).
                    if getattr(table,'reward_util_threshold',None) is not None:
                        _du=components['delta_utilisation']
                        _mult=float(getattr(table,'reward_util_multiplier',20.))
                        _uc=_mult*_du if abs(_du)>float(table.reward_util_threshold)+1e-9 else 0.
                        components=dict(components,util_multiplier=_mult,util_component=_uc,reward=components['delta_score']+_uc)
                    if getattr(table,'reward_score_level',False):
                        # CB-1: the reward is the score (rate x utilisation) of the reading after the action.
                        components=dict(components,util_multiplier=0.,util_component=0.,reward=block['score'])
                    # ADDED 2026-12-08 (CB-7, user): optional table hook that adjusts the reward from the reading after the move (e.g. a fixed
                    # penalty when that reading is a utilisation 'fall'); learners without the hook are unchanged.
                    if hasattr(table,'adjust_reward'):
                        components=table.adjust_reward(components,block,state,pending)   # pending: the decision (rate_before etc.), CB-8
                    if index is not None: table.observe_reward_bound(day,rate,components['reward'])
                    if index is not None and components['reward']<0: failed_index=index
                    rewards.append(dict(decision_day=pending['decision_day'],observed_day=day,**components))
                    if index is None: before,after,visits='','',0
                    else:
                        legal=table.legal_actions(rate,info['grid_floor'])
                        before,after=table.learn(pending['state'],index,components['reward'],state,legal,elapsed,
                            terminal=override or day+args.block>=days or not legal)
                        visits=table.n[pending['state']][index]
                    pending.update(rate_after=rate,util_after=block['util'],score_after=block['score'],
                        days_at_rate_after=elapsed,reward=components['reward'],next_state=state,q_before=before,q_after=after,visits=visits)
                    decisions.append(pending); pending=None
                if not settled and not override:
                    positive_required=table.config.get('settlement_requires_positive_utilisation',False)
                    if (previous['days']<args.block or abs(previous['util']-block['util'])>.02 or
                            (positive_required and block['util']<=1e-9)):
                        previous=block; continue
                    settled=True; print(f'RL-2 utilisation settled day {day}',flush=True)
                if override:
                    anchor=rate
                    target=info['grid_floor']; index=None; move=target-rate; how='breakeven_floor_override'
                    floor_row['forced_rate']=target
                    choice=dict(decision_q='',support_visits=0,stored_state_q='',stored_state_visits=0,source_states='')
                elif settled and day+args.block<days and (probe:=getattr(table,'probe_target',lambda *a:None)(rate,info['grid_floor'])) is not None:
                    # Fixed opening-search jump (RL-4 only): not a Q action, so no Q update.
                    anchor=rate
                    target=probe; index=None; move=target-rate; how='initial_probe'
                    choice=dict(decision_q='',support_visits=0,stored_state_q='',stored_state_visits=0,source_states='')
                elif (settled and day+args.block<days and getattr(table,'floor_follow',False)
                        and not table.legal_actions(rate,info['grid_floor'])):
                    # No jump from the best rate reaches the floor: RL is blocked. The rate
                    # follows the floor (down as well as up); no Q update.
                    anchor=table.action_anchor(rate)
                    target=info['grid_floor']; index=None; move=target-rate; how='breakeven_blocked'
                    choice=dict(decision_q='',support_visits=0,stored_state_q='',stored_state_visits=0,source_states='')
                elif settled and day+args.block<days:
                    anchor=table.action_anchor(rate)
                    legal=table.legal_actions(rate,info['grid_floor'])
                    index,how=table.choose_after_reward(state,legal,epsilon,rng,failed_index)
                    move=table.moves[index]; target=anchor+move
                    choice={k:v for k,v in table.last_choice.items() if k not in ('state','move','chosen_by')}
                else:
                    previous=block; continue
                choices.append(dict(day=day,state=state,move=move,chosen_by=how,rate_before=rate,target_rate=target,action_anchor_rate=anchor,
                    reward_upper_bound=table.reward_upper_bound,
                    **choice,reference_rate=audit['reference_rate'],reference_score=audit['reference_score'],
                    signed_rate_gap=audit['signed_rate_gap'],score_change_from_best=audit['score_change_from_best'],
                    best_rate_after=audit['best_rate_after'],best_score_after=audit['best_score_after'],grid_floor=info['grid_floor']))
                me.base_apr=target
                pending=dict(mode=mode,episode=episode,seed=seed,decision_day=day,state=state,move=move,
                    move_index=index,chosen_by=how,rate_before=rate,util_before=block['util'],score_before=block['score'],action_anchor_rate=anchor)
                previous=block
        finally:
            for name,rows in (('policy_choices.csv',choices),('breakeven.csv',floors),
                (getattr(table,'reference_log_name','best_reference_observations.csv'),table.reference.history),('reward_components.csv',rewards)):
                if rows: base.append_rows(args.folder/name,list(rows[0]),rows)
            write_json(args.folder/getattr(table,'reference_summary_name','best_reference.json'),dict(best=table.reference.best,
                rate_observations=table.memory.payload(),compare_before_update=table.config.get('compare_best_before_update',True)))
            write_json(args.folder/'reward_upper_bound.json',dict(upper_bound=table.reward_upper_bound,
                threshold=table.config.get('reward_upper_bound_threshold'),events=table.reward_bound_history,
                reset_each_market=True))
    return process


def config_for(opts):
    epsilon=getattr(opts,'epsilon',.5)
    block=getattr(opts,'block',1)
    if type(block) is not int or block<1: raise ValueError('Decision period must be a positive number of days')
    if not math.isfinite(epsilon) or not 0<=epsilon<=1: raise ValueError('epsilon must be between 0 and 1')
    bound_threshold=getattr(opts,'reward_upper_bound_threshold',None)
    if bound_threshold is None and getattr(opts,'best_rate_actions',False): bound_threshold=-10.
    if bound_threshold is not None and (not math.isfinite(bound_threshold) or bound_threshold>=0):
        raise ValueError('Reward upper-bound threshold must be finite and negative')
    return dict(learner_id='RL-2',state=SCHEMA,action_moves=list(MOVES),
        no_hold=getattr(opts,'no_hold',False),
        action_anchor='best' if getattr(opts,'best_rate_actions',False) else 'current',
        explore_after_negative_reward=getattr(opts,'explore_after_negative_reward',False),
        reward_upper_bound_threshold=bound_threshold,
        action_sign_restrictions=False,score_boundaries_enabled=False,initial_q=-.01,
        alpha=.1,gamma=.8,util_reward_weight=.2,block=block,start_rate=9.,eps_start=epsilon,eps_end=epsilon,
        force_untried_state_exploration=epsilon>0,strong_drop_penalty=True,
        compare_best_before_update=True,best_reference_reset_each_market=True,
        best_reference_full_observation_days=block,zero_score_change='positive',
        observation_mode='end_of_five_day_period' if block==5 else f'end_of_{block}_day_period',startup_observation_days=block,
        utilisation_bands=['u<50%','50%<=u<=80%','u>80%'],
        rate_gap_bands=['gap<-2','-2<=gap<=-0.5','-0.5<gap<0','gap=0','0<gap<0.5','0.5<=gap<=2','gap>2'],
        reward_rule='delta_score+(100 if delta_util<=-0.10 else20)*delta_util',
        capital_m=opts.capital,shock=opts.shock,days=opts.days)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='rl2_fresh_c40_sh0_s789')
    parser.add_argument('--capital',type=float,default=40.)
    parser.add_argument('--shock',type=float,default=0.)
    parser.add_argument('--seed',type=int,default=789)
    parser.add_argument('--days',type=int,default=365)
    parser.add_argument('--block',type=int,default=1,help='Days between observations and decisions; default daily')
    parser.add_argument('--source',type=Path,help='Optional existing RL-2 table; RL-1 tables are rejected')
    parser.add_argument('--epsilon',type=float,default=.5,help='Exploration probability; zero also disables forced trials')
    parser.add_argument('--no-hold',action='store_true',help='Disable Hold in decisions and Q bootstrap; retain historical Hold values')
    parser.add_argument('--best-rate-actions',action='store_true',help='Apply jumps from the latest best-score APR, instead of current APR')
    parser.add_argument('--explore-after-negative-reward',action='store_true',help='Force a legal trial after a negative reward, even at epsilon zero')
    parser.add_argument('--reward-upper-bound-threshold',type=float,default=None,
        help='Cap future APR at the rate producing a reward below this threshold; best-rate mode defaults to -10')
    parser.add_argument('--dry-run',action='store_true')
    opts=parser.parse_args()
    if opts.days<20 or not math.isfinite(opts.capital) or opts.capital<=0 or not math.isfinite(opts.shock) or opts.shock<0:
        parser.error('days>=20, positive finite capital, finite nonnegative shock required')
    folder=(HERE/'results'/opts.name).resolve(); source=opts.source.resolve() if opts.source else None
    if folder.parent!=(HERE/'results').resolve() or (source and source.is_relative_to(folder)): parser.error('Use a separate direct results folder')
    config=config_for(opts); table=load_rl2(source,config)
    original=source.read_bytes() if source else None
    print(f'RL-2:42 possible states, {len(table.q)} stored; {"fresh" if source is None else "RL-2 warm-start"}; '
        f'{opts.capital:g}M/shock{opts.shock:g}/{opts.days}days/seed{opts.seed}; observations every {opts.block} day(s), BE+0.\n'
        f'State = util3 | signed distance from best7 | score sign vs previously known best2.\n'
        f'Exploration: {opts.epsilon:g}; forced trials: {config["force_untried_state_exploration"]}.\nOutput: {folder}',flush=True)
    if opts.dry_run: return
    if folder.exists() and any(folder.iterdir()): raise SystemExit('Output exists; choose another name')
    folder.mkdir(parents=True,exist_ok=True)
    if original: (folder/'input_q_table.json').write_bytes(original)
    else: table.save(folder/'input_q_table.json')
    write_json(folder/'run_config.json',dict(learner_id='RL-2',source=str(source) if source else None,
        source_sha256=hashlib.sha256(original).hexdigest() if original else None,seed=opts.seed,config=config))
    args=argparse.Namespace(folder=folder,child='train',episode=table.episodes_done+1,seed=opts.seed,
        capital=opts.capital,shock=opts.shock,days=opts.days,start=9.,block=opts.block,warmup=4,learning=True,
        apr_min=3.,apr_max=30.,alpha=.1,gamma=.8,eps_start=opts.epsilon,eps_end=opts.epsilon,eps_episodes=40,
        market='constant',use_rate=False,util_reward_weight=.2)
    base.make_daily_process=make_process
    try: base.run_episode(args,table)
    except Exception as exc:
        table.save(folder/'partial_q_table.json'); write_json(folder/'status.json',dict(status='failed',reason=str(exc)))
        raise
    if source and source.read_bytes()!=original: raise RuntimeError('RL-2 starting source changed')
    write_json(folder/'status.json',dict(status='finished',learner_id='RL-2',episodes=table.episodes_done,
        visited_states=len(table.q),update_visits=sum(map(sum,table.n.values())),best_reference=table.reference.best))
    print('RL-2 finished; RL-1 and its preserved table remain unchanged.',flush=True)


if __name__=='__main__': main()

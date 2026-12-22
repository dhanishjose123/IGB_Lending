#!/usr/bin/env python
"""Separate four-band RL learner: restrict APR to measured best/higher-worse bounds.

Existing running seed-sweep code is imported without changing its files.
The Q table is warm-started; observed-score memory starts fresh for this market.
"""
import argparse
import hashlib
import math
from pathlib import Path
import random

import train_continual_episode as training
import offline_update_teacher_logs as offline
import breakeven_floor
from quarter_actions import QUARTER_MOVES
from teacher_jump_policy import load_student_start

base=training.policy.base
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'results/trend4_quarter_c10to130_sh0_05_1_15_eps50_seedchains/source/q_table.json'


class BoundaryConflict(RuntimeError):
    pass


def drop_adjusted_score(raw_score, previous_util, current_util):
    delta_util = current_util - previous_util
    return raw_score + 100.0 * delta_util if delta_util <= -0.10 + 1e-9 else raw_score


def measured_reward(previous,current,strong_drop_penalty=False,drop_score=False):
    delta_util=current['util']-previous['util']
    delta_score=current['score']-previous['score']
    multiplier=0. if drop_score else (100. if strong_drop_penalty and delta_util<=-.10+1e-9 else 20.)
    return dict(delta_score=delta_score,delta_utilisation=delta_util,util_multiplier=multiplier,
        util_component=multiplier*delta_util,reward=delta_score+multiplier*delta_util)


class ScoreMemory:
    def __init__(self,max_width=.5,enabled=True):
        self.enabled=enabled
        self.max_width=max_width
        self.probe_target=None
        self.rates={}
        self.state_visits={}
        self.bounds=None
        self.events=[]

    def observe(self,day,state,rate,util,score,days,required_days=2):
        self.state_visits[state]=self.state_visits.get(state,0)+1
        key=f'{rate:g}'
        row=self.rates.setdefault(key,dict(rate=rate,visits=0,full_observations=0,
            score_sum=0.,util_sum=0.,max_score=None,util_at_max_score=None))
        row['visits']+=1; row['score_sum']+=score; row['util_sum']+=util
        if days<required_days: return
        row['full_observations']+=1
        if row['max_score'] is None or score>row['max_score']:
            row['max_score'],row['util_at_max_score']=score,util
        if not self.enabled or not self.permitted(rate): return  # Keep observations without changing disabled/saved bounds.
        candidates=[r for r in self.rates.values() if r['max_score'] is not None
            and (self.bounds is None or self.bounds[0]-1e-9<=r['rate']<=self.bounds[1]+1e-9)]
        if not candidates: return
        best=max(candidates,key=lambda r:(r['max_score'],-r['rate']))
        worse=[r for r in candidates if r['rate']>best['rate']+1e-9 and r['max_score']<best['max_score']-1e-9]
        self.probe_target=None
        if not worse: return
        if self.max_width is not None:
            close=[r for r in worse if r['rate']-best['rate']<=self.max_width+1e-9]
            if not close:
                # A measured distant endpoint cannot be relabelled as a closer,
                # untested boundary. Seek an actual quarter-grid observation.
                for step in (.25,.5):
                    target=best['rate']+step
                    seen=self.rates.get(f'{target:g}')
                    if step<=self.max_width+1e-9 and target<=30 and (seen is None or not seen['full_observations']):
                        self.probe_target=target; break
                return
            worse=close
        upper=min(worse,key=lambda r:r['rate'])
        bounds=(best['rate'],upper['rate'])
        if bounds!=self.bounds:
            self.bounds=bounds
            self.events.append(dict(day=day,lower=bounds[0],upper=bounds[1],
                best_score=best['max_score'],best_util=best['util_at_max_score'],
                higher_rate_score=upper['max_score'],higher_rate_util=upper['util_at_max_score']))

    def permitted(self,rate):
        return self.bounds is None or self.bounds[0]-1e-9<=rate<=self.bounds[1]+1e-9

    def require(self,rate):
        if not self.permitted(rate):
            raise BoundaryConflict(f'APR {rate:g}% outside locked bracket {self.bounds}')

    def floor_check(self,floor):
        return bool(self.bounds and floor>self.bounds[1]+1e-9)

    def safety_target(self,rate,floor):
        if self.floor_check(floor):
            return (floor,'breakeven_above_boundary') if abs(rate-floor)>1e-9 else (None,None)
        if rate<floor-1e-9:
            self.require(floor)
            return floor,'breakeven_floor_override'
        if self.bounds and rate>self.bounds[1]+1e-9:
            return self.bounds[1],'return_to_boundary'
        self.require(rate)
        return None,None

    def payload(self):
        return dict(bounds=self.bounds,enabled=self.enabled,max_width=self.max_width,probe_target=self.probe_target,
            rates=self.rates,state_visits=self.state_visits,events=self.events,
            rule='best full-block observed score rate = lower; nearest higher rate with strictly lower max observed score = upper; inclusive; never widen')


class BoundedTable(training.LearningTable):
    def __init__(self,config):
        super().__init__(config)
        self.memory=ScoreMemory(config.get('max_boundary_width',.5),config.get('score_boundaries_enabled',True))

    def allowed_moves(self,rate,apr_min,apr_max):
        self.current_rate=rate
        return [i for i in super().allowed_moves(rate,apr_min,apr_max) if self.memory.permitted(rate+self.moves[i])]

    def choose(self,state,allowed,epsilon,rng,training):
        if self.memory.bounds is None and self.memory.probe_target is not None:
            i=min(allowed,key=lambda j:(abs(self.current_rate+self.moves[j]-self.memory.probe_target),abs(self.moves[j])))
            q,n=self.row(state)
            self.last_choice=dict(state=state,move=self.moves[i],chosen_by='boundary_probe',decision_q=q[i],
                support_visits=n[i],stored_state_q=q[i],stored_state_visits=n[i],source_states=state if n[i] else '')
            return i,'boundary_probe'
        if training and self.config.get('force_untried_state_exploration',False):
            q,n=self.row(state)
            moving=[i for i in allowed if abs(self.moves[i])>1e-9]
            if moving and not any(n[i]>0 for i in moving):
                i=rng.choice(moving)
                self.last_choice=dict(state=state,move=self.moves[i],chosen_by='forced_explore_no_tried_move',
                    decision_q=q[i],support_visits=n[i],stored_state_q=q[i],stored_state_visits=n[i],source_states='')
                return i,'forced_explore_no_tried_move'
        return super().choose(state,allowed,epsilon,rng,training)

    def save(self,path):
        offline.write_json(path,dict(config=self.config,moves=list(self.moves),episodes_done=self.episodes_done,
            q=self.q,n=self.n,score_memory=self.memory.payload()))


def make_process(table,args,mode,episode,epsilon,decisions,daily):
    if mode!='train': raise ValueError('New bounded learner is an explicit training run')
    drop_score = getattr(args, 'drop_score', False)
    def process(env,financiers,borrowers,days,seed):
        me=next(f for f in financiers if f.name==base.LENDER)
        rng=random.Random(seed*1009+episode)
        previous,pending=None,None
        settled=False; direction='none'; readings=[]; choices=[]; floors=[]; observations=[]; rewards=[]
        try:
            while True:
                yield env.timeout(1)
                day=int(env.now)
                if day>=days: return
                rate=float(me.base_apr)
                util=min(1.,max(0.,1-me.wallet/max(1.,me.capital)))
                daily.append(dict(mode=mode,episode=episode,seed=seed,day=day,rate=rate,utilisation=util,score=rate*util))
                readings.append((util,rate*util))
                info=breakeven_floor.estimate(me,day,0.,args.apr_min,args.apr_max)
                forced_target,forced_how=table.memory.safety_target(rate,info['grid_floor'])
                be_external=table.memory.floor_check(info['grid_floor'])
                floor_row=dict(day=day,rate_in_force=rate,**info,forced_rate=''); floors.append(floor_row)
                override=forced_target is not None
                length_required=args.block if settled else 2
                if len(readings)<length_required and not override and day!=days-1: continue
                length=len(readings)
                if settled and getattr(args, 'last_day_observation', False):
                    block_util, block_score = readings[-1]
                else:
                    block_util = sum(reading[0] for reading in readings) / length
                    block_score = sum(reading[1] for reading in readings) / length
                if drop_score and settled and previous is not None:
                    block_score = drop_adjusted_score(block_score, previous['util'], block_util)
                block=dict(rate=rate,util=block_util,score=block_score,days=length)
                readings=[]
                if previous is None:
                    previous=block
                    if not override: continue
                state,direction=offline.state_from(previous,block,direction)
                if pending is not None:
                    elapsed=day-pending['decision_day']
                    table.memory.observe(day,state,rate,block['util'],block['score'],elapsed,required_days=args.block)
                    forced_target,forced_how=table.memory.safety_target(rate,info['grid_floor'])
                    be_external=table.memory.floor_check(info['grid_floor'])
                    override=forced_target is not None
                    observations.append(dict(day=day,state=state,rate=rate,utilisation=block['util'],score=block['score'],
                        observation_days=elapsed,rate_visits=table.memory.rates[f'{rate:g}']['visits'],
                        state_visits=table.memory.state_visits[state],lower=table.memory.bounds[0] if table.memory.bounds else '',
                        upper=table.memory.bounds[1] if table.memory.bounds else ''))
                    index=pending.pop('move_index')
                    components=measured_reward(dict(score=pending['score_before'],util=pending['util_before']),
                        block,getattr(args,'strong_drop_penalty',False),drop_score)
                    reward=components['reward']
                    rewards.append(dict(decision_day=pending['decision_day'],observed_day=day,**components))
                    if index is None: before,after,visits='','',0
                    else:
                        legal=breakeven_floor.permitted_moves(rate,table.moves,
                            table.allowed_moves(rate,3.,30.),info['grid_floor'])
                        before,after=table.learn(pending['state'],index,reward,state,legal,elapsed,
                            terminal=override or be_external or day+args.block>=days)
                        visits=table.n[pending['state']][index]
                    pending.update(rate_after=rate,util_after=block['util'],score_after=block['score'],
                        days_at_rate_after=elapsed,reward=reward,next_state=state,q_before=before,q_after=after,visits=visits)
                    decisions.append(pending); pending=None
                if not settled and not override:
                    if abs(previous['util']-block['util'])>.02:
                        previous=block; continue
                    settled=True
                    print(f'Utilisation settled day {day}; score boundaries {"enabled" if table.memory.enabled else "disabled"}',flush=True)
                if override:
                    target=forced_target
                    index,how,move=None,forced_how,target-rate
                    floor_row['forced_rate']=target
                    choice=dict(decision_q='',support_visits=0,stored_state_q='',stored_state_visits=0,source_states='')
                elif settled and not be_external and day+args.block<days:
                    legal=breakeven_floor.permitted_moves(rate,table.moves,table.allowed_moves(rate,3.,30.),info['grid_floor'])
                    if not legal: raise BoundaryConflict('No existing jump satisfies APR, BE and observed bounds')
                    index,how=table.choose(state,legal,epsilon,rng,True)
                    move=table.moves[index]; target=rate+move
                    choice={k:v for k,v in table.last_choice.items() if k not in ('state','move','chosen_by')}
                    table.memory.require(target)
                else:
                    previous=block; continue
                choices.append(dict(day=day,state=state,move=move,chosen_by=how,rate_before=rate,target_rate=target,
                    **choice,breakeven=info['breakeven'],grid_floor=info['grid_floor'],
                    lower=table.memory.bounds[0] if table.memory.bounds else '',upper=table.memory.bounds[1] if table.memory.bounds else ''))
                me.base_apr=target
                pending=dict(mode=mode,episode=episode,seed=seed,decision_day=day,state=state,move=move,
                    move_index=index,chosen_by=how,rate_before=rate,util_before=block['util'],score_before=block['score'])
                previous=block
        finally:
            for name,rows in (('bounded_choices.csv',choices),('breakeven.csv',floors),('score_observations.csv',observations),('boundary_events.csv',table.memory.events),('reward_components.csv',rewards)):
                if rows: base.append_rows(args.folder/name,list(rows[0]),rows)
            offline.write_json(args.folder/'score_memory.json',table.memory.payload())
    return process


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--name',default='bounded_score_pretrained_c10_sh0_s789')
    parser.add_argument('--capital',type=float,default=10.)
    parser.add_argument('--shock',type=float,default=0.)
    parser.add_argument('--seed',type=int,default=789)
    parser.add_argument('--days',type=int,default=365)
    parser.add_argument('--block',type=int,default=2)
    parser.add_argument('--last-day-observation', action='store_true',
        help='Use the last day’s utilisation and score for decisions after startup stabilisation')
    parser.add_argument('--exploration',type=float,default=.5)
    parser.add_argument('--no-score-boundary',action='store_true')
    objective=parser.add_mutually_exclusive_group()
    objective.add_argument('--strong-drop-penalty',action='store_true',help='Use100*delta_util for falls >=10 percentage points; otherwise20*delta_util')
    objective.add_argument('--drop-score',action='store_true',
        help='Subtract 100 times the utilisation drop from APR times utilisation on falls of at least 10 percentage points')
    parser.add_argument('--fresh',action='store_true',help='Start with no Q entries, visits or pretrained episodes; never read --source')
    parser.add_argument('--force-untried-state-exploration',action='store_true',
        help='Force a legal non-hold action if the state has no tried legal rate-changing action')
    parser.add_argument('--dry-run',action='store_true')
    opts=parser.parse_args()
    if opts.block<1 or not 0<=opts.exploration<=1: parser.error('block>=1 and exploration in [0,1] required')
    if opts.days<20 or not math.isfinite(opts.capital) or opts.capital<=0 or not math.isfinite(opts.shock) or opts.shock<0:
        parser.error('days>=20, positive finite capital, finite nonnegative shock required')
    folder=(HERE/'results'/opts.name).resolve(); source=None if opts.fresh else opts.source.resolve()
    if folder.parent!=(HERE/'results').resolve() or (source is not None and source.is_relative_to(folder)): parser.error('Use a separate direct results folder')
    if opts.fresh:
        payload=dict(config=dict(state='trend4',action_sign_restrictions=False,initial_q=-.01,alpha=.1,gamma=.8,
            util_reward_weight=.2,fresh_initialisation=True),moves=list(QUARTER_MOVES),q={},n={},episodes_done=0)
    else:
        payload=load_student_start(source,QUARTER_MOVES)
    if payload['config'].get('state')!='trend4' or payload['config'].get('action_sign_restrictions') is not False:
        parser.error('Expected unrestricted four-band source')
    config=dict(payload['config']); config.update(action_moves=list(QUARTER_MOVES),
        fresh_initialisation=opts.fresh,initialisation_mode='fresh' if opts.fresh else 'warm_start',
        block=opts.block,start_rate=9.,eps_start=opts.exploration,eps_end=opts.exploration,bounded_score_rule='best_rate_to_higher_lower_score',
        capital_m=opts.capital,shock=opts.shock,days=opts.days,training_market='bounded_measured_score',
        bootstrap_policy='max_APR_BE_and_score_bracket_legal_actions',
        score_memory_reset_each_market=True,boundary_widening=False,
        max_boundary_width=.5,
        score_boundaries_enabled=not opts.no_score_boundary,strong_drop_penalty=opts.strong_drop_penalty,
        drop_score=opts.drop_score,
        score_rule='APR*utilisation +100*delta_util if delta_util<=-0.10 else APR*utilisation' if opts.drop_score else 'APR*utilisation',
        observation_mode='last_day' if opts.last_day_observation else 'block_mean',
        force_untried_state_exploration=opts.force_untried_state_exploration,
        reward_rule=('delta_adjusted_score' if opts.drop_score else
            'delta_score + (100 if delta_util<=-0.10 else20)*delta_util' if opts.strong_drop_penalty else 'delta_score +20*delta_util'),
        breakeven_conflict='temporarily_quote_BE_floor_then_return_to_saved_boundary')
    table=BoundedTable(config); table.q,table.n=payload['q'],payload['n']; table.episodes_done=payload['episodes_done']
    args=argparse.Namespace(folder=folder,child='train',episode=table.episodes_done+1,seed=opts.seed,
        days=opts.days,capital=opts.capital,shock=opts.shock,start=9.,block=opts.block,warmup=4,learning=True,
        apr_min=3.,apr_max=30.,eps_start=opts.exploration,eps_end=opts.exploration,eps_episodes=40,market='constant',
        alpha=config['alpha'],gamma=config['gamma'],use_rate=False,util_reward_weight=.2,
        strong_drop_penalty=opts.strong_drop_penalty,last_day_observation=opts.last_day_observation,drop_score=opts.drop_score)
    original=source.read_bytes() if source is not None else None
    print(f'Separate rate-move RL: {opts.capital:g}M, shock{opts.shock:g}, seed{opts.seed}, {opts.days}days; '
        f'{"fresh" if opts.fresh else "pretrained"}13 actions; epsilon{opts.exploration:g}; block{opts.block}; start9%; BE+0.\n'
        f'Output: {folder}',flush=True)
    if not opts.no_score_boundary:
        print('Bounds use measured best/higher-worse endpoints at most0.5 points apart. BE may temporarily override the upper bound.',flush=True)
    print(f'Score boundaries enabled: {not opts.no_score_boundary}; strong >=10pp drop penalty: {opts.strong_drop_penalty}',flush=True)
    print(f'Score rule: {config["score_rule"]}; reward: {config["reward_rule"]}',flush=True)
    print(f'Force non-hold trial when no legal changing move has visits: {opts.force_untried_state_exploration}',flush=True)
    if opts.dry_run: return
    if folder.exists() and any(folder.iterdir()): raise SystemExit('Output exists; choose a new name')
    folder.mkdir(parents=True,exist_ok=True)
    if original is None:
        offline.write_json(folder/'input_q_table.json',dict(config=config,moves=list(table.moves),episodes_done=0,q={},n={}))
    else: (folder/'input_q_table.json').write_bytes(original)
    offline.write_json(folder/'run_config.json',dict(source=str(source) if source is not None else None,
        source_sha256=hashlib.sha256(original).hexdigest() if original is not None else None,
        capital=opts.capital,shock=opts.shock,seed=opts.seed,days=opts.days,config=config))
    base.make_daily_process=make_process
    try: base.run_episode(args,table)
    except Exception as exc:
        table.save(folder/'partial_q_table.json')
        offline.write_json(folder/'status.json',dict(status='stopped',reason=str(exc),complete_episode=False))
        raise
    if source is not None and source.read_bytes()!=original: raise RuntimeError('Pretrained source changed')
    offline.write_json(folder/'status.json',dict(status='finished',complete_episode=True,
        bounds=table.memory.bounds,episodes=table.episodes_done))
    print('Finished separately; pretrained source and other running training retained.',flush=True)


if __name__=='__main__': main()

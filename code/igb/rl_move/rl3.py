"""RL-3: recent rate/score signs and signed utilisation change; two-day decisions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import rl2

HERE=Path(__file__).resolve().parent
SCHEMA='rl3_rate2_score2_utilchange3'
MOVES=(-1.,-.5,.5,1.)
STATES={f'ratechg_{r}|scorechg_{s}|utilchg_{u}'
    for r in ('positive','negative') for s in ('positive','negative')
    for u in ('fall_over10','within10','rise_over10')}


def make_state(previous,current):
    """Compare consecutive observation endpoints; exact 10pp stays within10."""
    dr=current['rate']-previous['rate'];ds=current['score']-previous['score']
    du=current['util']-previous['util']
    band='fall_over10' if du<-.10-1e-9 else 'rise_over10' if du>.10+1e-9 else 'within10'
    return (f"ratechg_{'negative' if dr < -1e-9 else 'positive'}|"
        f"scorechg_{'negative' if ds < -1e-9 else 'positive'}|utilchg_{band}")


class ChangeReference:
    def __init__(self):
        self.previous=None;self.best=None;self.history=[]

    def observe(self,day,block,required_days):
        previous=self.previous or block
        state=make_state(previous,block)
        record=dict(day=day,state=state,rate=block['rate'],utilisation=block['util'],score=block['score'],
            observation_days=block['days'],reference_rate=previous['rate'],reference_score=previous['score'],
            reference_util=previous['util'],rate_change=block['rate']-previous['rate'],
            utilisation_change=block['util']-previous['util'],score_change=block['score']-previous['score'],
            signed_rate_gap=block['rate']-previous['rate'],score_change_from_best=block['score']-previous['score'],
            best_rate_after='',best_score_after='')
        if block['days']>=required_days:self.previous=dict(block)
        self.history.append(record)
        return state,record


class RL3Table(rl2.RL2Table):
    initial_state='ratechg_positive|scorechg_positive|utilchg_within10'
    reference_log_name='state_change_observations.csv'
    reference_summary_name='state_reference.json'

    def __init__(self,config):
        if config.get('state')!=SCHEMA:raise ValueError('RL-3 requires its own state schema')
        rl2.rl1.BoundedTable.__init__(self,config)
        self.reference=ChangeReference()
        self.reward_upper_bound=None;self.reward_bound_history=[]

    def choose(self,state,allowed,epsilon,rng,training):
        if not allowed:raise ValueError('No permitted RL-3 jump')
        q,n=self.row(state)
        tried=[i for i in allowed if n[i]>0]
        # ADDED 2026-12-06 (user, Stage 0b BE+2): RL_NO_FORCED_EXPLORE=1 switches the forced jump (all Q values of the state negative) off; unset = unchanged.
        if training and self.config.get('force_exploration_all_negative',False) and all(q[i]<0 for i in allowed) and __import__('os').environ.get('RL_NO_FORCED_EXPLORE')!='1':
            fewest=min(n[i] for i in allowed)
            index=rng.choice([i for i in allowed if n[i]==fewest]);how='forced_explore_all_negative'
        elif training and rng.random()<epsilon:
            index=rng.choice(allowed);how='explore'
        elif tried:
            index=max(tried,key=lambda i:(q[i],-abs(self.moves[i])));how='best'
        else:
            index=min(allowed,key=lambda i:(abs(self.moves[i]),-self.moves[i]))
            how='smallest_legal_jump_unknown_state'
        self.last_choice=dict(state=state,move=self.moves[index],chosen_by=how,
            decision_q=q[index],support_visits=n[index],stored_state_q=q[index],
            stored_state_visits=n[index],source_states=state if n[index] else '')
        return index,how

    def save(self,path):
        rl2.write_json(path,dict(config=self.config,moves=list(self.moves),episodes_done=self.episodes_done,
            q=self.q,n=self.n,reward_upper_bound=self.reward_upper_bound,
            reward_bound_history=self.reward_bound_history,change_observations=self.reference.history))


def config_for(opts):
    config=rl2.config_for(argparse.Namespace(capital=opts.capital,shock=opts.shock,days=opts.days,
        block=2,epsilon=opts.epsilon,no_hold=True,best_rate_actions=False,
        explore_after_negative_reward=False,reward_upper_bound_threshold=None))
    config.update(learner_id='RL-3',state=SCHEMA,action_moves=list(MOVES),
        compare_best_before_update=False,
        force_exploration_all_negative=True,
        settlement_requires_positive_utilisation=True,
        state_reference='previous_full_observation_endpoint',zero_change='nonnegative/positive',
        utilisation_change_bands=['du<-10pp','-10pp<=du<=10pp','du>10pp'])
    for key in ('rate_gap_bands','utilisation_bands','best_reference_reset_each_market','best_reference_full_observation_days'):
        config.pop(key,None)
    return config


def load_table(path,config):
    table=RL3Table(config)
    if path is None:return table
    p=json.loads(path.read_text(encoding='utf-8'))
    if p['config'].get('state')!=SCHEMA or p['moves']!=list(MOVES):
        raise ValueError('Only a compatible RL-3 Q-table can be loaded')
    for key in ('block','alpha','gamma','reward_rule','state_reference'):
        if p['config'].get(key)!=config[key]:raise ValueError(f'RL-3 setting changed: {key}')
    if set(p['q'])!=set(p['n']) or set(p['q'])-STATES:raise ValueError('Invalid RL-3 states')
    for state,row in p['q'].items():
        n=p['n'][state]
        if len(row)!=len(MOVES) or len(n)!=len(MOVES) or any(not math.isfinite(v) for v in row) or any(type(v)is not int or v<0 for v in n):
            raise ValueError('Invalid RL-3 Q-values/visits')
    table.q,table.n,table.episodes_done=p['q'],p['n'],int(p['episodes_done'])
    return table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capital',type=float,default=10.)
    parser.add_argument('--shock',type=float,default=0.)
    parser.add_argument('--days',type=int,default=365)
    parser.add_argument('--seed',type=int,default=789)
    parser.add_argument('--epsilon',type=float,default=.25)
    parser.add_argument('--name',default='rl3_fresh_c10_sh0_s789_block2')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    opts=parser.parse_args()
    if opts.days<20 or not math.isfinite(opts.capital) or opts.capital<=0 or not math.isfinite(opts.shock) or opts.shock<0:
        parser.error('Require days>=20, positive capital, nonnegative shock')
    folder=(HERE/'results'/opts.name).resolve();source=opts.source.resolve() if opts.source else None
    if folder.parent!=(HERE/'results').resolve() or (source and source.is_relative_to(folder)):
        parser.error('Use a separate direct results folder')
    config=config_for(opts);table=load_table(source,config)
    print(f'RL-3: 12 states; current-rate jumps {MOVES}; decisions every 2 days; epsilon {opts.epsilon:g}.\n'
        f'All-negative legal Q-values force least-tried exploration; no reward-based APR cap.\nOutput: {folder}',flush=True)
    if opts.dry_run:return
    if folder.exists() and any(folder.iterdir()):raise SystemExit('Output exists; choose another name')
    original=source.read_bytes() if source else None
    folder.mkdir(parents=True)
    if original:(folder/'input_q_table.json').write_bytes(original)
    else:table.save(folder/'input_q_table.json')
    rl2.write_json(folder/'run_config.json',dict(learner_id='RL-3',seed=opts.seed,config=config,
        source=str(source) if source else None,source_sha256=hashlib.sha256(original).hexdigest() if original else None))
    args=argparse.Namespace(folder=folder,child='train',episode=table.episodes_done+1,seed=opts.seed,
        capital=opts.capital,shock=opts.shock,days=opts.days,start=9.,block=2,warmup=4,learning=True,
        apr_min=3.,apr_max=30.,alpha=.1,gamma=.8,eps_start=opts.epsilon,eps_end=opts.epsilon,
        eps_episodes=40,market='constant',use_rate=False,util_reward_weight=.2)
    rl2.base.make_daily_process=rl2.make_process
    try:rl2.base.run_episode(args,table)
    except Exception as exc:
        table.save(folder/'partial_q_table.json')
        rl2.write_json(folder/'status.json',dict(status='failed',learner_id='RL-3',reason=str(exc)))
        raise
    if source and source.read_bytes()!=original:raise RuntimeError('Source Q-table changed')
    rl2.write_json(folder/'status.json',dict(status='finished',learner_id='RL-3',episodes=table.episodes_done,
        visited_states=len(table.q),update_visits=sum(map(sum,table.n.values()))))


if __name__=='__main__':main()

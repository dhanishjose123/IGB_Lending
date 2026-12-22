"""RL-4: signed rate-change band and score-change sign against the best rate.

The best-score rate is kept. Every observed rate is compared with it, put into a
state, and the next jump is applied from the (possibly just updated) best rate.
If a reading scores below the previous best's score, the previous best becomes the anchor.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import rl2
import rl3

HERE=Path(__file__).resolve().parent
SCHEMA='rl4_bestgap6_bestscore2'
MOVES=(-2.,-1.,-.5,-.25,.25,.5,1.,2.)
BANDS=('0to0.5','0.5to2','above2')
START_RATE=3.
PROBE_RATES=(8.,13.)
STATES={f'ratechg_{r}_{b}|scorechg_{s}'
    for r in ('positive','negative') for b in BANDS for s in ('positive','negative')}


def make_state(rate_change,score_change):
    """Upper edges are inclusive: exact 0.5 is 0to0.5, exact 2 is 0.5to2. Zero is positive."""
    if not math.isfinite(rate_change) or not math.isfinite(score_change):
        raise ValueError('Rate and score changes must be finite')
    size=abs(rate_change)
    band='0to0.5' if size<=.5+1e-9 else '0.5to2' if size<=2+1e-9 else 'above2'
    return (f"ratechg_{'negative' if rate_change < -1e-9 else 'positive'}_{band}|"
        f"scorechg_{'negative' if score_change < -1e-9 else 'positive'}")


class BestRateReference:
    """Keep a list of bests. The state compares a reading with the current best.

    After that, a full reading scoring above the best becomes the new best. A full
    reading scoring below the previous best's score drops the current best, so the
    previous best becomes the anchor again (one step back per reading); the state is
    then the rate and score change against that previous best.
    """
    def __init__(self,state_of=None,use_util=False):
        self.best=None;self.stack=[];self.history=[]
        self.allow_revert=True
        self.state_of=state_of or make_state
        self.use_util=use_util      # RL-6: the state also uses the utilisation change from the best

    def _state(self,gap,delta,util_delta,util_level=None):
        if self.use_util=='level':return self.state_of(gap,delta,util_level)    # RL-7: utilisation band of the reading
        return self.state_of(gap,delta,util_delta) if self.use_util else self.state_of(gap,delta)

    def observe(self,day,block,required_days):
        before=dict(self.best) if self.best is not None else None
        previous=dict(self.stack[-2]) if len(self.stack)>1 else None
        gap=block['rate']-before['rate'] if before else 0.
        delta=block['score']-before['score'] if before else 0.
        util_delta=block['util']-before['util'] if before else 0.
        state=self._state(gap,delta,util_delta,block['util'])
        eligible=block['days']>=required_days
        improved=eligible and (before is None or block['score']>before['score']+1e-9)
        reverted=False
        if improved:
            entry=dict(day=day,rate=block['rate'],score=block['score'],util=block['util'])
            # A better score at the same rate updates that rate instead of adding a step.
            if self.stack and abs(self.stack[-1]['rate']-block['rate'])<=1e-9:self.stack[-1]=entry
            else:self.stack.append(entry)
        elif self.allow_revert and eligible and previous is not None and block['score']<previous['score']-1e-9:
            self.stack.pop();reverted=True
        self.best=self.stack[-1] if self.stack else None
        dropped=before if reverted else None
        if reverted:
            # The next jump starts from the previous best, so the state describes
            # this reading against that previous best.
            before=previous
            gap=block['rate']-before['rate'];delta=block['score']-before['score']
            util_delta=block['util']-before['util']
            state=self._state(gap,delta,util_delta,block['util'])
        record=dict(day=day,state=state,rate=block['rate'],utilisation=block['util'],score=block['score'],
            observation_days=block['days'],full_observation=eligible,best_known_before=before is not None,
            reference_rate=before['rate'] if before else '',reference_score=before['score'] if before else '',
            previous_best_rate=previous['rate'] if previous else '',previous_best_score=previous['score'] if previous else '',
            signed_rate_gap=gap,score_change_from_best=delta,util_change_from_best=util_delta,
            best_updated=improved,best_reverted=reverted,
            dropped_best_rate=dropped['rate'] if dropped else '',dropped_best_score=dropped['score'] if dropped else '',
            best_rate_after=self.best['rate'] if self.best else '',best_score_after=self.best['score'] if self.best else '',
            bests_kept=len(self.stack))
        self.history.append(record)
        return state,record


class RL4Table(rl2.RL2Table):
    initial_state='ratechg_positive_0to0.5|scorechg_positive'
    reference_log_name='best_rate_observations.csv'
    reference_summary_name='best_reference.json'
    choose=rl3.RL3Table.choose
    # A learner with other bands or actions (RL-5) overrides these.
    learner_id='RL-4';schema=SCHEMA;move_set=MOVES;state_set=STATES
    state_of=staticmethod(make_state)
    state_uses_util=False
    band_labels=('|dr|<=0.5','0.5<|dr|<=2','|dr|>2')
    decision_days=2

    def __init__(self,config):
        if config.get('state')!=self.schema:raise ValueError(f'{self.learner_id} requires its own state schema')
        rl2.rl1.BoundedTable.__init__(self,config)
        self.reference=BestRateReference(self.state_of,self.state_uses_util)
        self.reward_upper_bound=None;self.reward_bound_history=[]
        # Opening search: reset for each market. A failed probe must not drop a best.
        self.opening_step=float(config.get('opening_climb_step',0.))
        # With an opening climb the fixed list of probe rates is not used.
        self.probes=[] if self.opening_step>0 else list(config.get('probe_rates',()));self.probes_sent=0
        self.reference.allow_revert=not (self.probes or self.opening_step>0)

    def probe_target(self,rate,grid_floor):
        """Next opening-search rate, or None once the search is over (RL takes over)."""
        if self.reference.allow_revert:return None
        # Stop early if the last probe did not raise the best score.
        failed=self.probes_sent and not self.reference.history[-1]['best_updated']
        if self.opening_step>0:
            # Opening climb: keep moving up by the step until the first test that does not raise the best score.
            target=min(30.,rate+self.opening_step)
            if not failed and target>rate+1e-9 and target>=grid_floor-1e-9:
                self.probes_sent+=1
                return target
            self.reference.allow_revert=True
            return None
        while self.probes and not failed:
            target=self.probes.pop(0)
            if target>rate+1e-9 and target>=grid_floor-1e-9:
                self.probes_sent+=1
                return target
        self.probes=[];self.reference.allow_revert=True
        return None


def config_for(opts,learner=RL4Table):
    config=rl2.config_for(argparse.Namespace(capital=opts.capital,shock=opts.shock,days=opts.days,
        block=getattr(opts,'block',learner.decision_days),epsilon=opts.epsilon,no_hold=True,best_rate_actions=True,
        explore_after_negative_reward=False,reward_upper_bound_threshold=None))
    config.update(learner_id=learner.learner_id,state=learner.schema,action_moves=list(learner.move_set),
        # best_rate_actions turns on RL-2's -10 reward APR cap; RL-4 has no cap.
        reward_upper_bound_threshold=None,
        start_rate=getattr(opts,'start',START_RATE),
        probe_rates=[float(r) for r in getattr(opts,'probe_rates',PROBE_RATES)],
        force_exploration_all_negative=True,
        coverage_min_tries=int(getattr(opts,'coverage_min',getattr(learner,'coverage_min',0))),
        opening_climb_step=float(getattr(opts,'opening_climb',getattr(learner,'opening_climb',0.))),
        settlement_requires_positive_utilisation=True,
        state_reference='best_score_rate_before_update',
        best_rule='higher score -> new best; score below previous best score -> previous best becomes anchor and state reference',
        zero_change='nonnegative/positive',
        rate_change_bands=list(learner.band_labels))
    config.update(getattr(learner,'extra_config',{}))
    for key in ('rate_gap_bands','utilisation_bands'):
        config.pop(key,None)
    return config


def load_table(path,config,learner=RL4Table):
    table=learner(config);name=learner.learner_id;moves=list(learner.move_set)
    if path is None:return table
    p=json.loads(path.read_text(encoding='utf-8'))
    if p['config'].get('state')!=learner.schema or p['moves']!=moves:
        raise ValueError(f'Only a compatible {name} Q-table can be loaded')
    for key in ('block','alpha','gamma','reward_rule','state_reference','action_anchor','best_rule'):
        if p['config'].get(key)!=config[key]:raise ValueError(f'{name} setting changed: {key}')
    if set(p['q'])!=set(p['n']) or set(p['q'])-learner.state_set:raise ValueError(f'Invalid {name} states')
    for state,row in p['q'].items():
        n=p['n'][state]
        if len(row)!=len(moves) or len(n)!=len(moves) or any(not math.isfinite(v) for v in row) or any(type(v)is not int or v<0 for v in n):
            raise ValueError(f'Invalid {name} Q-values/visits')
    table.q,table.n,table.episodes_done=p['q'],p['n'],int(p['episodes_done'])
    return table


def main(learner=RL4Table,description=__doc__,default_name='rl4_fresh_c10_sh0_s789_block2_start3'):
    name=learner.learner_id
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--capital',type=float,default=10.)
    parser.add_argument('--shock',type=float,default=0.)
    parser.add_argument('--days',type=int,default=365)
    parser.add_argument('--seed',type=int,default=789)
    parser.add_argument('--epsilon',type=float,default=.25)
    parser.add_argument('--block',type=int,default=learner.decision_days,help='Days between decisions')
    parser.add_argument('--start',type=float,default=START_RATE,help='Opening APR in percent')
    parser.add_argument('--probe-rates',type=float,nargs='*',default=list(PROBE_RATES),
        help='Opening-search rates tried after the start rate; pass with no values to turn off')
    parser.add_argument('--opening-climb',type=float,default=getattr(learner,'opening_climb',0.),
        help='Opening search: climb by this step from the start rate until the first test that does not raise the best score (0 = use --probe-rates)')
    parser.add_argument('--coverage-min',type=int,default=getattr(learner,'coverage_min',0),
        help='Minimum tries per state/action before normal choice resumes (0 = off; RL-6 only)')
    parser.add_argument('--market',default='constant',choices=['constant','1e'],help='ADDED 2026-12-04: 1e = random lender entry and exit market (use with --days 730 --capital 50)')
    parser.add_argument('--type-model',default=None,help='ADDED 2026-12-04: borrower type model string (robustness cells); default = the standard one')
    parser.add_argument('--fixed-rates',nargs='*',default=None,help='ADDED 2026-12-04: fixed-rate lenders in the market, e.g. 3 6 9 ... 30')
    parser.add_argument('--env',action='append',default=None,help='ADDED 2026-12-04: extra KEY=VALUE environment setting for the market, e.g. BORROWER_MARGIN_OVERRIDE=0.03 (repeatable)')
    parser.add_argument('--name',default=default_name)
    parser.add_argument('--source',type=Path,help=f'Optional {name} table to continue from')
    parser.add_argument('--dry-run',action='store_true')
    opts=parser.parse_args()
    if opts.days<20 or not math.isfinite(opts.capital) or opts.capital<=0 or not math.isfinite(opts.shock) or opts.shock<0:
        parser.error('Require days>=20, positive capital, nonnegative shock')
    if not math.isfinite(opts.epsilon) or not 0<=opts.epsilon<=1:
        parser.error('epsilon must be between 0 and 1')
    if opts.block<1:
        parser.error('block must be a positive number of days')
    if opts.coverage_min<0:
        parser.error('coverage-min must be zero or more')
    if not math.isfinite(opts.opening_climb) or opts.opening_climb<0:
        parser.error('opening-climb must be zero or more')
    if not math.isfinite(opts.start) or not 3<=opts.start<=30:
        parser.error('start must be between 3 and 30')
    if not opts.opening_climb and (any(not math.isfinite(r) or not 3<=r<=30 for r in opts.probe_rates) or any(
            b<=a for a,b in zip([opts.start]+opts.probe_rates,opts.probe_rates))):
        parser.error('probe rates must rise from the start rate and stay within 3 to 30')
    folder=(HERE/'results'/opts.name).resolve();source=opts.source.resolve() if opts.source else None
    if folder.parent!=(HERE/'results').resolve() or (source and source.is_relative_to(folder)):
        parser.error('Use a separate direct results folder')
    config=config_for(opts,learner);table=load_table(source,config,learner)
    print(f'{name}: {len(learner.state_set)} states against the best rate; jumps {learner.move_set} applied from the best rate; '
        f'decisions every {opts.block} days; start{opts.start:g}%; opening search '
        f'{"climb +"+format(opts.opening_climb,"g")+" until the first test that does not raise the best score" if opts.opening_climb else opts.probe_rates}; epsilon {opts.epsilon:g}; '
        f'{"loaded Q-table with "+str(len(table.q))+" states" if source else "fresh Q-table"}.\nOutput: {folder}',flush=True)
    if opts.dry_run:return
    if folder.exists() and any(folder.iterdir()):raise SystemExit('Output exists; choose another name')
    original=source.read_bytes() if source else None
    folder.mkdir(parents=True,exist_ok=True)
    if original:(folder/'input_q_table.json').write_bytes(original)
    else:table.save(folder/'input_q_table.json')
    rl2.write_json(folder/'run_config.json',dict(learner_id=name,seed=opts.seed,config=config,
        source=str(source) if source else None,source_sha256=hashlib.sha256(original).hexdigest() if original else None))
    args=argparse.Namespace(folder=folder,child='train',episode=table.episodes_done+1,seed=opts.seed,
        capital=opts.capital,shock=opts.shock,days=opts.days,start=opts.start,block=opts.block,warmup=4,learning=True,
        apr_min=3.,apr_max=30.,alpha=.1,gamma=.8,eps_start=opts.epsilon,eps_end=opts.epsilon,
        eps_episodes=40,market=opts.market,use_rate=False,util_reward_weight=.2,
        type_model=opts.type_model,fixed_rates=opts.fixed_rates,env=opts.env)
    rl2.base.make_daily_process=rl2.make_process
    try:rl2.base.run_episode(args,table)
    except Exception as exc:
        table.save(folder/'partial_q_table.json')
        rl2.write_json(folder/'status.json',dict(status='failed',learner_id=name,reason=str(exc)))
        raise
    if source and source.read_bytes()!=original:raise RuntimeError('Source Q-table changed')
    rl2.write_json(folder/'status.json',dict(status='finished',learner_id=name,episodes=table.episodes_done,
        visited_states=len(table.q),update_visits=sum(map(sum,table.n.values())),best_reference=table.reference.best))


if __name__=='__main__':main()

"""RL-6: rate sign x score sign x utilisation change, with 12 jump sizes.

Each reading is compared with the best-score rate (the best rate is kept, and all
jumps start from it). The state has three parts:
  rate sign          the reading's rate is above/at (positive) or below (negative) the best rate
  score sign         the reading's score is at/above (positive) or below (negative) the best score
  utilisation change utilisation minus the best's utilisation: a rise (or no change), or a fall of
                     0-5, 5-10 or more than 10 percentage points
Jumps from the best rate: -3, -2, -1, -0.5, -0.25, -0.1, +0.1, +0.25, +0.5, +1, +2, +3.
Decisions every 5 days; start 3%. Opening search: climb by +5 (3, 8, 13, 18, ...) while each
test raises the best score; the first test that does not ends the search (capped at 30%).
Best list, step-back rule and break-even handling as RL-5 (see rl4 and rl5).
Reward: only the change in score (rate x utilisation) from the reading before the
action to the reading 5 days later; utilisation has no separate reward term.
"""
import math

import rl5

SCHEMA='rl6_ratesign2_scoresign2_utilchg4'
MOVES=(-3.,-2.,-1.,-.5,-.25,-.1,.1,.25,.5,1.,2.,3.)
UTIL_BANDS=('rise','fall0to5','fall5to10','fallabove10')
STATES={f'ratechg_{r}|scorechg_{s}|utilchg_{u}'
    for r in ('positive','negative') for s in ('positive','negative') for u in UTIL_BANDS}


def util_band(util_change):
    """Utilisation is a fraction, bands are percentage points. No change counts as a rise;
    the upper edge of a fall band is inclusive (a fall of exactly 5 points is fall0to5)."""
    fall=-util_change
    if fall<=1e-9:return 'rise'
    points=fall*100
    return 'fall0to5' if points<=5+1e-9 else 'fall5to10' if points<=10+1e-9 else 'fallabove10'


def make_state(rate_change,score_change,util_change):
    """Zero rate or score change counts as positive."""
    if not all(math.isfinite(v) for v in (rate_change,score_change,util_change)):
        raise ValueError('Rate, score and utilisation changes must be finite')
    return (f"ratechg_{'negative' if rate_change < -1e-9 else 'positive'}|"
        f"scorechg_{'negative' if score_change < -1e-9 else 'positive'}|utilchg_{util_band(util_change)}")


class RL6Table(rl5.RL5Table):
    learner_id='RL-6';schema=SCHEMA;move_set=MOVES;state_set=STATES
    state_of=staticmethod(make_state)
    state_uses_util=True
    initial_state='ratechg_positive|scorechg_positive|utilchg_rise'
    # The reward is only the change in score (rate x utilisation) between the readings before
    # and after the action: no separate utilisation term and no utilisation-fall penalty.
    reward_score_only=True
    # Coverage rule: while an allowed action has fewer than this many tries in the state, one of
    # the least-tried allowed actions is chosen (before exploration and greedy choice).
    coverage_min=20
    # Opening search: from the start rate climb by this step while each test raises the best score;
    # the first test that does not raise it ends the search (replaces the fixed 8% and 13% tests).
    opening_climb=5.
    extra_config={**rl5.RL5Table.extra_config,'reward_rule':'delta_score only (score = rate x utilisation)'}
    band_labels=('rate sign only','score sign only','utilisation vs best: rise, fall<=5, fall 5-10, fall>10 points')


    def choose(self,state,allowed,epsilon,rng,training):
        minimum=self.config.get('coverage_min_tries',0)
        if training and minimum>0:
            q,n=self.row(state)
            short=[i for i in allowed if n[i]<minimum]
            if short:
                fewest=min(n[i] for i in short)
                index=rng.choice([i for i in short if n[i]==fewest]);how='coverage'
                self.last_choice=dict(state=state,move=self.moves[index],chosen_by=how,decision_q=q[index],
                    support_visits=n[index],stored_state_q=q[index],stored_state_visits=n[index],
                    source_states=state if n[index] else '')
                return index,how
        return super().choose(state,allowed,epsilon,rng,training)


def reachable_states():
    """Rate down with a utilisation fall cannot have a higher score, and rate up with a utilisation
    rise cannot have a lower score (score = rate x utilisation), so those four states never occur."""
    return sorted(s for s in STATES if not (
        ('ratechg_negative|scorechg_positive' in s and 'utilchg_rise' not in s) or
        s=='ratechg_positive|scorechg_negative|utilchg_rise'))


def coverage_gap(table,minimum):
    """Updates still missing for every possible state/action pair to reach the minimum."""
    gap=0
    for state in reachable_states():
        n=table.n.get(state,[0]*len(table.moves))
        gap+=sum(max(0,minimum-v) for v in n)
    return gap


def config_for(opts):return rl5.rl4.config_for(opts,RL6Table)


def load_table(path,config):return rl5.rl4.load_table(path,config,RL6Table)


if __name__=='__main__':
    rl5.rl4.main(RL6Table,__doc__,'rl6_fresh_c10_sh0_s789_block5_start3')

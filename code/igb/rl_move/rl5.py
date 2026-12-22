"""RL-5: RL-4 with two rate-size bands (0-0.5, 0.5-1), jumps of 0.25 and 0.5,
and a decision every 5 days (end-of-period reading).

The rates and scores of earlier bests are stored. On a retreat, the rate direction
and score change are measured against the stored previous best (see rl4).
A rate change above 1 can only follow the opening search, a retreat across it or a
break-even override; it is counted in the 0.5-1 band.

If the break-even floor is above the current rate, the rate is raised to it (daily
check). A reading at that rate is an ordinary reading: if its score beats the best it
becomes the new best, and a later reading below the previous best's score steps the
best back. Decisions go on every 5 days from the best rate, and no jump below the
floor is allowed. If no jump from the best reaches the floor, RL is blocked: no
action, no Q update, and the rate follows the floor (down as well as up).
"""
import math

import rl4

SCHEMA='rl5_bestgap4_bestscore2'
MOVES=(-.5,-.25,.25,.5)
BANDS=('0to0.5','0.5to1')
STATES={f'ratechg_{r}_{b}|scorechg_{s}'
    for r in ('positive','negative') for b in BANDS for s in ('positive','negative')}


def make_state(rate_change,score_change):
    """Exact 0.5 is 0to0.5. Anything larger is 0.5to1, including above 1. Zero is positive."""
    if not math.isfinite(rate_change) or not math.isfinite(score_change):
        raise ValueError('Rate and score changes must be finite')
    band='0to0.5' if abs(rate_change)<=.5+1e-9 else '0.5to1'
    return (f"ratechg_{'negative' if rate_change < -1e-9 else 'positive'}_{band}|"
        f"scorechg_{'negative' if score_change < -1e-9 else 'positive'}")


class RL5Table(rl4.RL4Table):
    learner_id='RL-5';schema=SCHEMA;move_set=MOVES;state_set=STATES
    state_of=staticmethod(make_state)
    band_labels=('|dr|<=0.5','|dr|>0.5 (0.5-1; larger changes included)')
    decision_days=5
    floor_follow=True
    extra_config={'floor_follow':'a reading at a breakeven-set rate can become the best if its score is higher; RL decides from the best and is blocked while no jump from it reaches the floor; the rate follows the floor'}


def config_for(opts):return rl4.config_for(opts,RL5Table)


def load_table(path,config):return rl4.load_table(path,config,RL5Table)


if __name__=='__main__':
    rl4.main(RL5Table,__doc__,'rl5_fresh_c10_sh0_s789_block5_start3')

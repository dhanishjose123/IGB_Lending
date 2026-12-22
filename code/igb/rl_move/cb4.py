"""CB-4: contextual bandit with a six-band utilisation-level state and the score-change reward (created 2026-12-05, user design).

Context = utilisation level only (6 states). There is no rate sign, no score sign and no utilisation target.
  utilisation  above 90, 80-90, 70-80, 60-70, 50-60, below 50 (percent; an upper edge belongs to the band below it,
               so exactly 90 is 80-90 and exactly 50 is below 50)
Arms: the same 12 jumps (-3 ... +3) as CB-2 and CB-3, but applied to the PRESENT rate (action_anchor 'current'),
not to the best-score rate. The best-score rate is only tracked by the opening climb; it is not in the state.
Reward: the change in score (rate x utilisation) from the reading before the action to the reading 5 days later
(score after minus score before), PLUS 20 x the utilisation change (a fraction, so 10 points = 0.10 -> 2.0) but only
when that change is more than 10 points up or down; changes of 10 points or less add nothing (weight 20 as in RL-1).
Update: gamma 0 (no next-state value), Q += alpha * (reward - Q). Decisions every 5 days; start 3 percent with the +5
opening climb until the first score drop; best list with step-back; break-even handling; coverage rule
(--coverage-min) off by default. Own state schema: CB-1 ... CB-4 tables cannot be mixed.
"""
import math

import rl6

SCHEMA='cb4_utillevel6'
MOVES=rl6.MOVES
UTIL_BANDS=('above90','80to90','70to80','60to70','50to60','below50')
STATES={f'util_{b}' for b in UTIL_BANDS}


def util_level_band(util):
    """Utilisation is a fraction; bands are in percent with the upper edge inclusive."""
    if not math.isfinite(util) or not -1e-9<=util<=1+1e-9:raise ValueError('utilisation must be in [0,1]')
    points=util*100
    for edge,name in ((90,'above90'),(80,'80to90'),(70,'70to80'),(60,'60to70'),(50,'50to60')):
        if points>edge+1e-9:return name
    return 'below50'


def make_state(rate_change,score_change,util_level):
    """Only the utilisation level is the state; rate and score changes are accepted but not used."""
    if not math.isfinite(rate_change) or not math.isfinite(score_change):
        raise ValueError('Rate and score changes must be finite')
    return f"util_{util_level_band(util_level)}"


class CB4Table(rl6.RL6Table):
    learner_id='CB-4';schema=SCHEMA;move_set=MOVES;state_set=STATES
    state_of=staticmethod(make_state)
    state_uses_util='level'
    initial_state='util_above90'
    reward_score_only=True      # base reward = score after minus score before
    reward_score_level=False
    reward_util_threshold=.10   # plus 20 x utilisation change, only when that change is more than 10 points up or down
    reward_util_multiplier=20.
    coverage_min=0
    band_labels=('rate sign not used','score sign not used','utilisation level: above 90, 80-90, 70-80, 60-70, 50-60, below 50 percent')
    extra_config={**rl6.RL6Table.extra_config,'gamma':0.0,'action_anchor':'current',
        'reward_rule':'score change plus 20 x utilisation change when the utilisation change is more than 10 points up or down (otherwise score change only)',
        'update_rule':'Q += alpha*(reward-Q); no next-state value (contextual bandit)'}


# ADDED 2026-12-06 (user): CB4_REWARD_NOBONUS=1 uses reward = score change only (score after minus score before), without the utilisation-change bonus.
import os as _os
if _os.environ.get('CB4_REWARD_NOBONUS')=='1':
    CB4Table.reward_util_threshold=None
    CB4Table.extra_config={**CB4Table.extra_config,'reward_variant':'score_change_no_bonus',
        'reward_rule':'score change only (score after minus score before); no utilisation-change term'}
# CB4_REWARD_LEVEL=1 (superseded, kept for reference) uses reward = rate x utilisation of the reading after the action (score level,
# as CB-2 and the CB-5 variant), with no utilisation-change bonus.  Trained with this setting, the table lives in cb4lvl20_r* folders.
import os as _os
if _os.environ.get('CB4_REWARD_LEVEL')=='1':
    CB4Table.reward_score_level=True;CB4Table.reward_util_threshold=None
    CB4Table.extra_config={**CB4Table.extra_config,'reward_variant':'rate_x_util_level',
        'reward_rule':'rate x utilisation 5 days after the action (score level); no utilisation-change term'}


def reachable_states():
    """All 6 states can occur."""
    return sorted(STATES)


def coverage_gap(table,minimum):
    """Updates still missing for every state/action pair to reach the minimum."""
    return sum(max(0,minimum-v) for state in reachable_states()
        for v in table.n.get(state,[0]*len(table.moves)))


def config_for(opts):return rl6.rl5.rl4.config_for(opts,CB4Table)


def load_table(path,config):return rl6.rl5.rl4.load_table(path,config,CB4Table)


if __name__=='__main__':
    rl6.rl5.rl4.main(CB4Table,__doc__,'cb4_fresh_c10_sh0_s789_block5_start3')

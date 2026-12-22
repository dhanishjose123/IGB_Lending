"""CB-3: CB-1 with a three-band utilisation-change state.

Context = rate sign x score sign x utilisation change, each against the best-score reading
(10 possible states; 12 labels). Utilisation change has three bands only:
  fallabove10  utilisation is more than 10 percentage points below the best's utilisation
  riseabove10  utilisation is more than 10 percentage points above the best's utilisation
  other        any other change (a move of 10 points or less either way, or no change)
(exactly 10 points counts as 'other').
Arms, reward, update and rules are CB-1's: the same 12 jumps from the best rate (-3 ... +3);
reward = rate x utilisation of the reading 5 days after the action; gamma 0 (no next-state value),
Q += alpha * (reward - Q); decisions every 5 days; start 3% with the +5 opening climb until the first
score drop; best list with step-back; break-even handling; coverage rule (--coverage-min) off by default.
Own state schema: CB-1, CB-2 and CB-3 tables cannot be mixed.
"""
import math
import os

import rl6

SCHEMA='cb3_ratesign2_scoresign2_utilchg3'
MOVES=rl6.MOVES
UTIL_BANDS=('fallabove10','other','riseabove10')
STATES={f'ratechg_{r}|scorechg_{s}|utilchg_{u}'
    for r in ('positive','negative') for s in ('positive','negative') for u in UTIL_BANDS}


def util_band(util_change):
    """Utilisation is a fraction, bands are percentage points; exactly +/-10 points is 'other'."""
    points=util_change*100
    if points>10+1e-9:return 'riseabove10'
    if points<-10-1e-9:return 'fallabove10'
    return 'other'


def make_state(rate_change,score_change,util_change):
    """Zero rate or score change counts as positive."""
    if not all(math.isfinite(v) for v in (rate_change,score_change,util_change)):
        raise ValueError('Rate, score and utilisation changes must be finite')
    return (f"ratechg_{'negative' if rate_change < -1e-9 else 'positive'}|"
        f"scorechg_{'negative' if score_change < -1e-9 else 'positive'}|utilchg_{util_band(util_change)}")


class CB3Table(rl6.RL6Table):
    learner_id='CB-3';schema=SCHEMA;move_set=MOVES;state_set=STATES
    state_of=staticmethod(make_state)
    initial_state='ratechg_positive|scorechg_positive|utilchg_other'
    reward_score_only=False
    reward_score_level=True
    coverage_min=0
    band_labels=('rate sign only','score sign only','utilisation vs best: fall above 10, rise above 10, other (within 10 points)')
    extra_config={**rl6.RL6Table.extra_config,'gamma':0.0,
        'reward_rule':'score level: reward = rate x utilisation of the reading after the action',
        'update_rule':'Q += alpha*(reward-Q); no next-state value (contextual bandit)'}

    def probe_target(self,rate,grid_floor):
        """Opening climb (+5 per step until a step does not raise the best score) plus the climb stop (user 2026-12-08): the climb also ends as
        soon as the last full reading's utilisation is more than 10 points below the HIGHEST utilisation of the earlier full readings (not the
        reading just before).  Used by CB-3 and every learner built on it (CB-6, CB-8, CB-9).
        DEFAULT ON since 2026-12-08 (user: "always choose climb stop rule for CBs"); CB_CLIMB_UTIL_FALL=0 gives the old climb
        (training script --old-climb).  Results before 2026-12-08 without 'tcfall_'/'cs_' in their names used the old climb."""
        if os.environ.get('CB_CLIMB_UTIL_FALL','1')!='0' and not self.reference.allow_revert and self.probes_sent:
            full=[h for h in self.reference.history if h['full_observation']]
            if len(full)>=2 and (full[-1]['utilisation']-max(h['utilisation'] for h in full[:-1]))*100<-10-1e-9:
                self.reference.allow_revert=True
                return None
        return super().probe_target(rate,grid_floor)


def reachable_states():
    """score = rate x utilisation: rate down with a higher score needs a utilisation rise, so a fall above 10
    is impossible there; rate up with a lower score needs a utilisation fall, so a rise above 10 is impossible."""
    return sorted(s for s in STATES if not (
        s=='ratechg_negative|scorechg_positive|utilchg_fallabove10' or
        s=='ratechg_positive|scorechg_negative|utilchg_riseabove10'))


def coverage_gap(table,minimum):
    """Updates still missing for every possible state/action pair to reach the minimum."""
    return sum(max(0,minimum-v) for state in reachable_states()
        for v in table.n.get(state,[0]*len(table.moves)))


def config_for(opts):return rl6.rl5.rl4.config_for(opts,CB3Table)


def load_table(path,config):return rl6.rl5.rl4.load_table(path,config,CB3Table)


if __name__=='__main__':
    rl6.rl5.rl4.main(CB3Table,__doc__,'cb3_fresh_c10_sh0_s789_block5_start3')

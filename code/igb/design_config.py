"""Single source of truth for the manuscript_3 ("real-scale") simulation design.

Every Stage 1-4 script should import its capital grid, tenor, margin, loan size,
wholesaler population/shock settings, and fixed-acceptance threshold from here
instead of holding its own copy. Before this file existed, these values were
duplicated across run_exp.py, egt_apr_simulation.py's own function-signature
defaults, egt_model_selection/run_egt_model_selection.py, train_scorecard.py,
and several robustness scripts independently -- which is how the acceptance-
threshold/margin mismatch (2026-10-23) and the stale-loan-size-vs-capital-grid
gap happened: a value changed in one place silently went stale everywhere else.

Changing a value here is the ONE place to change it. A script that needs to
deliberately deviate (e.g. Stage 4's cardamom_loan_low/high brackets, or a
robustness scenario's intermittent shock probability) should import this
module and override only the specific field it's testing, not redefine
everything from scratch.

Last updated 2026-10-23: 1000-day horizon, 15-45 day tenor (farmer
auction-payment delay; murugan_governance_2024, ramalakshmi_kanchanadevi_
cardamom_2019), 2% margin (measured wholesaler margin; sreedhar_cardamom_
marketing_2024), Rs 2.5-7.5 lakh loan size (lot-value grounded;
spicesboard_price_archive_2026), 50M/100M/200M capital grid (selected to span
distinct system-utilisation regimes: 200M low, 100M intermediate, and 50M
high, while retaining lending activity at every tier), fixed-acceptance
threshold 0.01 (score 0.5 in the rescaled 0.016-0.012*score formula, chosen so
the threshold stays below the margin ceiling), and 50 wholesalers (matching
the 50 distinct buyer companies recorded in one sampled auction report,
idukki_auction19_2026 -- see manuscript_3.tex's Table~tab:default-scenario-
design footnote).
"""
from __future__ import annotations

# --- Financier APR action space -----------------------------------------------
# CURRENT DESIGN: 3% to 30% base-APR range (1.0% fallback grid).
# Grounded in 2% wholesaler margin and 15-45 day transit delays:
# - Breakeven APR: 16.22% for 45-day tenor, 24.33% for 30-day tenor.
# - 0.01 profit-ratio threshold: Max APR is 8.11% (45d), 12.17% (30d), 24.33% (15d).
# Screening can add a premium, but the final offered APR is capped separately at
# STAGE1_APR_MAX (currently 36%).
APR_MIN: float = 3.0
APR_MAX: float = 30.0
# CHANGED 2026-10-27 (restricted per-state menus added, see
# APR_STATE_ACTION_SETS below): this is now the UNION of every state's own
# action menu -- {3,4,5,6} u {7,8,9,10} u {11,12,13,14} -- kept sorted. It still
# serves as the fallback grid for a state with no restriction configured
# (actions_for_state() in egt_apr_simulation.py), and is what
# _apr_action_nearest_middle() falls back to when no per-state menu applies.
APR_ACTIONS: tuple[float, ...] = tuple(float(apr) for apr in range(3, 31))

# ADDED 2026-10-27: the utilization bucket cuts that define pure_rl/
# pure_ucb1's 1-D state (egt_apr_simulation.Financier.apr_rl_state).
# RESTORED 2026-10-27 to (0.333, 0.667) -- 3 states: low/medium/high
# utilization -- now that each state gets its OWN restricted action menu
# (APR_STATE_ACTION_SETS below), so the low/medium/high split is needed
# again for that restriction to mean anything. (Was briefly set to () to
# collapse to a single state while isolating the Q-learning/reward
# mechanics from state-visitation imbalance; that single-state experiment
# is done, this reverts it.)
APR_UTILIZATION_BUCKET_CUTS: tuple[float, ...] = (0.333, 0.667)

# ADDED 2026-10-27: restricts which APRs a pure_rl/pure_ucb1 financier may
# ever choose while in a given utilization state (state[0] -- see
# egt_apr_simulation.Financier.actions_for_state()). Keyed by the
# utilization-bucket index bucket() returns for APR_UTILIZATION_BUCKET_CUTS
# above (0 = low utilization, 1 = medium, 2 = high, given the 2-cut default).
# State 0 (low utilization, financier has spare capital) only ever quotes a
# cheap rate to attract volume; state 1 sits between the two and state 2
# (high utilization, capital-constrained) uses an expensive menu. Each state
# uses four consecutive APR actions at one-percentage-point intervals.
APR_STATE_ACTION_SETS: dict[int, tuple[float, ...]] = {
    0: (3.0, 4.0, 5.0, 6.0),
    1: (7.0, 8.0, 9.0, 10.0),
    2: (11.0, 12.0, 13.0, 14.0),
}


# --- 50-day periodic capital-return learner (experimental) ------------------
# A separate one-state epsilon-greedy bandit. It holds one absolute APR for a
# configured reward block, then updates only that action from the lender's change in
# capital over the block. The first block always starts at 3%. These settings
# are deliberately isolated from the retained Stage 1 learner so historical
# outputs remain reproducible.
RL50_TENOR_RANGE: tuple[int, int] = (15, 45)
RL50_REQUEST_TIMEOUT_RANGE: tuple[int, int] = (5, 5)
RL50_CAPITALS_TO_RUN: tuple[float, ...] = (
    5_000_000.0,
    10_000_000.0,
    20_000_000.0,
)
RL50_UPDATE_INTERVAL_DAYS: int = 50
RL50_APR_ACTIONS: tuple[float, ...] = (3.0, 5.0, 7.0, 9.0, 11.0)
RL50_INITIAL_APR: float = 3.0
RL50_ALPHA: float = 0.25
RL50_FORCE_INITIAL_EXPLORATION: bool = True
RL50_EPSILON_INITIAL: float = 0.50
RL50_EPSILON_MIN: float = 0.05
RL50_EPSILON_TARGET_UPDATES: int = 40

# --- 5-day realised-loan cohort learner (experimental) ---------------------
# The lender may choose a new base APR every COHORT5_DECISION_INTERVAL_DAYS days (currently 2). Loans retain the APR
# action selected when they were issued. At each decision boundary, newly
# closed loans are grouped by that original action and each action is updated
# from its own principal-weighted realised return:
#   (interest + penalty - unrecovered principal) / issued principal.
# No Q update is made for an action with no newly closed loans.
COHORT5_DECISION_INTERVAL_DAYS: int = 2
COHORT5_TENOR_RANGE: tuple[int, int] = RL50_TENOR_RANGE
COHORT5_REQUEST_TIMEOUT_RANGE: tuple[int, int] = RL50_REQUEST_TIMEOUT_RANGE
COHORT5_CAPITALS_TO_RUN: tuple[float, ...] = (
    10_000_000.0,
    50_000_000.0,
    100_000_000.0,
)
# CHANGED 2026-11-02: the cohort RL's APR grid is built from three settings (APR-step tuning, 8 seeds: step 2 beat steps 1 and 3).
# Grid = MIN, MIN+STEP, ... up to TOP.  Step 2 -> 3, 5, 7, ..., 29 (14 options; 30 is not on the grid).  Old grid: STEP 3 -> 3, 6, ..., 30.
COHORT5_APR_MIN: float = 3.0
COHORT5_APR_STEP: float = 2.0
COHORT5_APR_TOP: float = 30.0
COHORT5_APR_ACTIONS: tuple[float, ...] = tuple(
    round(COHORT5_APR_MIN + k * COHORT5_APR_STEP, 6)
    for k in range(int((COHORT5_APR_TOP - COHORT5_APR_MIN) / COHORT5_APR_STEP + 1e-9) + 1)
)
COHORT5_INITIAL_APR: float = COHORT5_APR_MIN
COHORT5_ALPHA: float = 0.25
COHORT5_FORCE_INITIAL_EXPLORATION: bool = True
COHORT5_ZERO_REWARD_NO_LOANS: bool = True   # an action that issued no loans in its block gets reward 0 (idle capital); False = skip the update
COHORT5_RANDOM_START: bool = False   # True: the first APR and the forced initial exploration visit every APR once in RANDOM order; False: grid order starting at COHORT5_INITIAL_APR
COHORT5_EXPLORATION: str = "ladder"   # "sweep" = visit every APR once in grid order (or random order); "ladder" = start in the middle: no loans -> reward 0 for that APR and all dearer, go one step down; loans won -> reward 0 for all cheaper APRs, go one step up; stop where the two meet
COHORT5_CHOICE: str = "highest_positive"   # default cohort choice after the ladder
COHORT_MEAN_CHOICE: str = "highest_positive"  # CohortMean selects the highest observed APR whose mean raw-profit Q is positive
COHORT_MEAN_UTIL_EDGES: tuple[float, ...] = (0.33, 0.66)  # ADDED 2026-11-04: utilisation cut points of Fin_RL_CohortMeanUtil3 (3 states: below 33%, 33-66%, above 66% of capital out on loan); rule = COHORT_MEAN_CHOICE
COHORT_MEAN_UTIL_APR_RANGES: tuple[tuple[float, float], ...] = ((3.0, 15.0), (6.0, 20.0), (9.0, 30.0))  # ADDED 2026-11-04: APR grid (lowest, highest) allowed in each utilisation state of Fin_RL_CohortMeanUtil3: state 0 (low use) 3-15%, state 1 6-20%, state 2 (high use) 9-30%; one entry per state
COHORT_MEAN_WINDOW: int = 100   # ADDED 2026-11-04: CohortMeanUtil3 and CohortMeanCurve take Q = mean profit of the last COHORT_MEAN_WINDOW closed loans at an action (all of them if fewer); 0 = mean of all closed loans. Plain CohortMean is unchanged (all loans).
COHORT_MEAN_CURVES: tuple[tuple[float, float], ...] = ((3.0, 9.0), (5.0, 12.0), (7.0, 14.0), (9.0, 21.0))  # ADDED 2026-11-04: actions of Fin_RL_CohortMeanCurve (one state): APR = a + b x utilisation, i.e. 3+9U, 5+12U, 7+14U, 9+21U (U = share of capital out on loan, 0-1); a curve is named by its intercept a; ordered cheapest to dearest
COHORT_RECENCY_CHOICE: str = __import__("os").environ.get("COHORT_RECENCY_CHOICE_OVERRIDE") or "highest_positive"  # CHANGED 2026-11-04: Fin_RL_CohortRecency's own choice rule (the delayed-UCB recency learner still uses COHORT5_CHOICE)
COHORT5_RECENCY_MODE: str = "window_mean"  # CHANGED 2026-11-04: "window_mean" = plain mean of the last COHORT5_RECENCY_WINDOW closed loans' profit at that APR; "ema" = moving average with COHORT5_RECENCY_ALPHA (since 2026-11-04 the delayed-UCB recency learner uses the same mode and window)
COHORT5_RECENCY_WINDOW: int = int(__import__("os").environ.get("COHORT5_RECENCY_WINDOW", "100"))  # CHANGED 2026-11-04 (was 30); number of most recent closed loans at an APR in the window mean
COHORT5_TIE_BREAK: str = "up"      # when several APRs share the best Q: "lowest", "highest", "up" (keep the held APR if tied for best, else the tied APR just above it), or "stay" (keep the held APR if it is tied for best, else the highest)
COHORT5_LADDER_INSTANT: bool = False   # ladder exploration moves on every bid result (loan won / bid lost or declined), not once per decision interval
COHORT5_LADDER_REWARD_SCALE: float = 0.0   # ladder: tested APR wins a loan -> reward +scale x projected profit; bid rejected -> penalty -scale x projected profit for that APR and every dearer one (projected profit = lot x APR x tenor/365, as a share of initial capital); 0 = plain zeros
COHORT5_LADDER_START_APR: float | None = 15.0   # first APR the ladder tries (must be in COHORT5_APR_ACTIONS); None = middle of the grid
COHORT5_LADDER_DOWN_ONLY: bool = False   # ADDED 2026-11-07: cautious cold start: the ladder only goes DOWN from its start APR (never up) and stays until COHORT5_LADDER_MIN_LOANS loans are won and the first loan has closed
COHORT5_LADDER_MIN_LOANS: int = 5          # ADDED 2026-11-07: used only when COHORT5_LADDER_DOWN_ONLY is True
COHORT5_COLD_START: str = "ladder"   # ADDED 2026-11-07: how the NEW lender rl_cohort_recency_cautious starts: "ladder" (from COHORT5_LADDER_START_APR = 15%, down when rejected, up when accepted, until the first loan closes) or "random" (random APR in COHORT5_COLD_START_RANGE). Lending is capped at COHORT5_COLD_START_UTIL_CAP of capital until its first loan closes
COHORT5_COLD_START_UTIL_CAP: float = 0.0   # CHANGED 2026-11-07: utilisation cap removed (0 = no cap). A value such as 0.20 limits the cautious lender to that share of capital until its first loan closes
COHORT5_COLD_START_UTIL_CAP_20: float = 0.20   # ADDED 2026-11-07: limit used by the variant rl_cohort_recency_cautious20 (share of capital until its first loan closes)
COHORT5_COLD_START_UTIL_CAP_10: float = 0.10   # ADDED 2026-11-07: variant rl_cohort_recency_cautious10: total lending limit (share of capital) until its first loan closes
COHORT5_COLD_START_RATE_CAP: float = 0.02   # ... and at most this share of capital lent at any one APR during that exploration
COHORT5_CAUTIOUS10_Q_DAYS: float = 30.0   # ADDED 2026-11-07: cautious10 only: Q = mean profit of the loans closed at that APR in the last 30 days (not the last COHORT5_RECENCY_WINDOW loans); 0 = use the loan window
COHORT5_REEXPLORE_UTIL_CAP: float = 0.05   # ADDED 2026-11-07: cautious10 explores again (ladder from the start APR) when every recorded Q is exactly 0; total lending is limited to this share of capital until a new loan closes
COHORT5_DEF_Q_MODE: str = "expected_profit"   # ADDED 2026-11-08: cautious10_def only: "expected_profit" = Q is the expected profit per loan at the APR = interest at that APR - (defaulted/closed loans at the APR over the whole run) x (average unpaid amount of all defaults so far); the highest Q is quoted. Others: "history" = lowest default probability, "count" / "share" = lowest default count / share in the last 30 days
COHORT5_DEF_EXPLORE_UTIL_CAP: float = 1.0   # ADDED 2026-11-08: cautious10_def ladder exploration: total lending may not exceed this share of capital until the exploration ends
COHORT5_DEF_EXPLORE_UNTIL_DEFAULT: bool = False   # the exploration ends when the first default has been seen (a default rate exists); then it jumps to the lowest APR with a positive expected profit. False = ends when the first loan closes
COHORT5_DEF_EXPLORE_MAX_LOANS: int = 0     # ADDED 2026-11-08: cautious10_def with COHORT5_DEF_SWEEP = False: the ladder exploration (start 15%, up when a bid wins, down when it loses, until the first loan closes) may issue at most this many loans in total
COHORT5_DEF_SWEEP: bool = False              # ADDED 2026-11-08: cautious10_def only: start at the lowest rate and stay at each rate until COHORT5_DEF_SWEEP_LOANS loans were won there, up to COHORT5_DEF_SWEEP_END_APR, then stop exploring
COHORT5_DEF_SWEEP_LOANS: int = 10
COHORT5_DEF_SWEEP_END_APR: float = 15.0
COHORT5_DEF_SWEEP_MAX_BIDS: int = 100        # move on from a rate after this many bids even if it won fewer than COHORT5_DEF_SWEEP_LOANS loans (a rate nobody accepts)
COHORT5_DEF_SWEEP_UTIL_CAP: float = 0.0      # no lending limit during the sweep (10 loans at each of 13 rates would not fit under 10%)
COHORT5_DEF_EXPLORE_CLOSED_LOANS: int = 100   # ADDED 2026-11-08: cautious10_def: the ladder exploration stops when this many loans have matured (closed); it then jumps to the lowest APR with a positive expected profit (pooled formula)
COHORT5_DEF_LIVE_EXPECTED: bool = True   # ADDED 2026-11-08 (user): expected profit re-calculated at every decision; lowest APR with positive expected profit is quoted
COHORT5_DEF_PICK: str = "recency_zones"   # ADDED 2026-11-08 (user): Q = acceptance probability x live expected profit; quote the highest Q among APRs with positive expected profit ("lowest_positive" = old rule)
COHORT5_DEF_UTIL_UP: float = 0.5   # ADDED 2026-11-09 (user): utilisation above this -> one step up (pick "util_step")
COHORT5_DEF_UTIL_LOW: float = 0.30   # ADDED 2026-11-09 (user): pick "util_days": utilisation below this for COHORT5_DEF_UTIL_DAYS days -> one step down
COHORT5_DEF_UTIL_HIGH: float = 0.60   # utilisation above this for COHORT5_DEF_UTIL_DAYS days -> one step up
COHORT5_DEF_UTIL_DAYS: float = 5.0
COHORT5_DEF_ZONE_Q_DAYS: float = 30.0   # ADDED 2026-11-09 (user): pick "recency_zones": Q of an APR = mean profit of the loans closed at that APR in the last 30 days (0 = last COHORT5_RECENCY_WINDOW closed loans)
COHORT5_DEF_LADDER_START_APR: float | None = 3.0   # ADDED 2026-11-09 (user): Cautious10Def exploration ladder starts here (lowest rate), moves up when a bid wins a loan and down when it fails; None = COHORT5_LADDER_START_APR
COHORT5_DEF_NO_RANDOM: bool = True   # ADDED 2026-11-09 (user): Cautious10Def (pick "recency_zones") makes no random epsilon tries after exploration
COHORT5_DEF_EXPLORE_ZONE_FIXED: bool = True   # ADDED 2026-11-09 (user): Cautious10Def exploration without ladder: highest APR of the state in the first two states, lowest APR in the last state, until 100 loans have closed
COHORT5_DEF_TWO_DAY_ONLY: bool = False   # ADDED 2026-11-09 (user): Cautious10Def (recency_zones): after exploration the quote changes only at the 2-day decision, never at a loan closing
COHORT5_DEF_WAIT_AT_STEP: bool = True   # ADDED 2026-11-09 (user): Cautious10Def (recency_zones): when no Q is positive the quote steps up one point, then STAYS there until a loan issued at that APR has closed
COHORT5_DEF_ALL_NEG_HIGHEST: bool = True   # ADDED 2026-11-09 (user): Cautious10Def (recency_zones): if every APR allowed in the current state has closed loans and none has a positive Q, quote the highest allowed APR
COHORT5_ACCDOWN_Q_DAYS: float = 30.0   # ADDED 2026-11-09 (user): Recency AccDown: window (days) of Q and of the acceptance probability
COHORT5_ACCDOWN_MIN_ACCEPT: float = 0.50   # step one APR down when the acceptance probability of the quoted APR is below this ...
COHORT5_ACCDOWN_WAIT_AT_STEP: bool = True   # ADDED 2026-11-09 (user): Recency AccDown: when no Q is positive, step up one grid step and stay there until a loan issued at that APR has closed
COHORT5_ACCDOWN_NO_RANDOM: bool = True   # ADDED 2026-11-09 (user): Recency AccDown makes no random epsilon tries
COHORT5_ACCDOWN_STAY_ACCEPT: float = 0.50   # ADDED 2026-11-09 (user): Recency AccDown: no positive Q and 30-day acceptance of the held APR below this -> stay at the APR (no step up)
COHORT5_ACCDOWN_NEG_STEPS_UP: bool = True   # ADDED 2026-11-09 (user): Recency AccDown: when the held APR has closed loans and a negative Q, step up even if its acceptance is below COHORT5_ACCDOWN_STAY_ACCEPT
COHORT5_ACCDOWN_BE_OVERRIDES_NEGQ: bool = (__import__("os").environ.get("ACC_BE_OVERRIDE", "1") != "0")   # ADDED 2026-11-11 (user): when the breakeven floor is known, a step down ignores the negative-Q guards and may go down to the breakeven rate (env ACC_BE_OVERRIDE=0 = old guards)
COHORT5_ACCDOWN_NO_STEP_TO_NEG: bool = True   # ADDED 2026-11-09 (user): Recency AccDown: never step down to an APR whose own Q is negative
COHORT5_ACCDOWN_ACC_DAYS: float = 5.0   # ADDED 2026-11-09 (user): Recency AccDown: the acceptance probability is measured over the last 5 days of bids (Q stays on COHORT5_ACCDOWN_Q_DAYS)
COHORT5_ACCDOWN_PROBE_PROB: float = 0.10   # ADDED 2026-11-09 (user): at this share of the 2-day decisions the next higher APR is quoted (probe) to learn its acceptance probability
COHORT5_ACCDOWN_ZERO_MIN_BIDS: int = 10   # ADDED 2026-11-09 (user): zero acceptance over the last ACC_DAYS days (at least this many bids) -> step one APR down, overriding every other rule
COHORT5_ACCDOWN_APR_STEP: float | None = None   # ADDED 2026-11-09 (user): Recency AccDown quotes on a 1-point APR grid (3, 4, 5, ...); None = the Recency grid (COHORT5_APR_STEP)
COHORT5_ACCDOWN_EXPLORE_MIN_BIDS: int = 5   # ADDED 2026-11-09 (user): Recency AccDown exploration from COHORT5_LADDER_START_APR: at least this many bids at an APR; no loan won in them -> one step down; ends when the first loan has closed (0 = the Recency ladder)
COHORT5_ACCDOWN_TWO_DAY_ONLY: bool = False   # ADDED 2026-11-09 (user): Recency AccDown changes its quote only at the 2-day decision, never at a loan closing
COHORT5_ACCDOWN_ZERO_DAYS: float = 10.0   # ADDED 2026-11-09 (user): Recency AccDown: zero acceptance (step one APR down, overriding every rule) is judged over the last 10 days of bids
COHORT5_ACCDOWN_PROBE_BOTH: bool = True   # ADDED 2026-11-09 (user): Recency AccDown: a probe goes to the immediate higher OR the immediate lower APR (False = only higher)
COHORT5_ACCDOWN_DROP: float = 0.20   # ADDED 2026-11-09 (user): Recency AccDown: step one APR down when the acceptance probability of the APR fell by this much (absolute) from the previous ACC_DAYS days to the last ACC_DAYS days
COHORT5_ACCDOWN_ZERO_RULE: bool = False   # CHANGED 2026-11-10 (user): the zero-acceptance step-down rule of Recency AccDown is OFF (True = on). The test of zero acceptance is still used for the downward probe.
COHORT5_ACCDOWN_DROP_RULE: bool = False   # CHANGED 2026-11-10 (user): the "significant fall of acceptance" step-down rule of Recency AccDown is OFF (True = on)
COHORT5_ACCDOWN_PROBE_RULE: bool = False   # CHANGED 2026-11-10 (user): probe rule removed
COHORT5_ACCDOWN_STEPDOWN_RULE: bool = True   # CHANGED 2026-11-10 (user): the 25%-acceptance step-down rule removed
COHORT5_ACCDOWN_STAY_LOWER_BIDS: bool = True   # ADDED 2026-11-10 (user): in the stay situation (no positive Q, acceptance below STAY_ACCEPT) a share of the bids is made at the next lower APR
COHORT5_ACCDOWN_STAY_LOWER_SHARE: float = 0.25   # share of bids at the next lower APR, drawn at random on every bid
COHORT5_ACCDOWN_EVENT_ONLY: bool = True   # ADDED 2026-11-10 (user): after the exploration, AccDown decides its APR only when a loan closes, not every 2 days
COHORT5_ACCDOWN_UP_RULE: bool = True   # ADDED 2026-11-10 (user): step one APR up when the acceptance probability of the quoted APR is above UP_ACCEPT
COHORT5_ACCDOWN_UP_ACCEPT: float = 0.50
COHORT5_ACCDOWN_UP_BID_SHARE: float = 0.0   # ADDED 2026-11-10 (user): when the quoted APR has a positive Q, this share of the bids (drawn on every bid) goes to the next higher APR
COHORT5_ACCDOWN_NEGLOW_SHARE: float = 0.0   # ADDED 2026-11-10 (user): no positive Q anywhere -> this share of the bids (drawn on every bid) goes to the next lower APR when that APR's Q is negative
COHORT5_ACCDOWN_STAY_RULE: bool = False   # CHANGED 2026-11-10 (user): stay rule (and its 25% lower bids) removed
COHORT5_ACCDOWN_NOCLOSED_LOW_SHARE: float = 0.05   # ADDED 2026-11-10 (user): quoted APR has no closed loan yet -> this share of the bids (drawn on every bid) goes to the next lower APR
COHORT5_ACCDOWN_TICK_STEPDOWN: bool = False   # ADDED 2026-11-10 (user): AccDown steps one APR down at the 2-day tick when acceptance of the held APR (last ACC_DAYS days, MIN_BIDS bids) is below MIN_ACCEPT, even before a loan at that APR has closed; not when the held APR has closed loans with a negative Q, never to an APR with a negative Q
COHORT5_ACCDOWN_BID_STEPDOWN: bool = False   # ADDED 2026-11-10 (user): the low-acceptance step down (acc_tick_stepdown rules) is decided on every bid
COHORT5_ACCDOWN_CHANGE_TEST: bool = (__import__("os").environ.get("ACC_CHANGE_TEST", "1") != "0")   # ADDED 2026-11-10 (user): every CHANGE_DAYS days compare the acceptance of the held APR in the last window with the window before (z test); a significant FALL steps one APR down
COHORT5_ACCDOWN_CHANGE_DAYS: float = 5.0   # window length and test interval (days)
COHORT5_ACCDOWN_CHANGE_Z: float = 2.0   # step down when z <= -this (about 95% confidence)
COHORT5_ACCDOWN_CHANGE_RESET: bool = True   # ADDED 2026-11-10 (user): when the change test fires, empty the Q table and ignore loans issued before today when they close, then step one APR down
COHORT5_ACCDOWN_BE_FLOOR: bool = (__import__("os").environ.get("ACC_BE_FLOOR", "1") != "0")   # ADDED 2026-11-10 (user): AccDown never bids below today's breakeven APR (lowest grid APR at or above it); set the environment variable ACC_BE_FLOOR=0 to switch it off
COHORT5_ACCDOWN_BE_LOANS: int = int(__import__("os").environ.get("ACC_BE_LOANS", "250"))   # the breakeven APR is computed from the last BE_LOANS closed loans
COHORT5_ACCDOWN_BE_DAYS: float = float(__import__("os").environ.get("ACC_BE_DAYS", "0"))   # > 0: the breakeven is computed from the loans closed in the last BE_DAYS days instead of the last BE_LOANS loans (environment variable ACC_BE_DAYS)
COHORT5_ACCDOWN_BE_STEPS_BELOW: int = int(__import__("os").environ.get("ACC_BE_BELOW", "0"))   # ADDED 2026-11-11 (user): the floor is this many grid steps below the breakeven rate (1 = one step below)
COHORT5_ACCDOWN_BE_MIN_LOANS: int = 30   # no floor until at least this many loans closed in the window
COHORT5_ACCDOWN_NEGLOW_REQUIRE_NEG: bool = True   # CHANGED 2026-11-10 (user): rule 6 sends the share of bids to the next lower APR whatever that APR's Q is (True = only when its Q is negative)
COHORT5_ACCDOWN_POSQ_LOW_SHARE: float = 0.01   # ADDED 2026-11-10 (user): quoted APR has a positive Q -> this share of the bids (drawn on every bid) goes to the next lower APR
COHORT5_ACCDOWN_ABOVE_NEG: bool = False   # ADDED 2026-11-10 (user): after choosing the highest positive-Q APR, if a higher APR has a negative Q quote one step above the highest negative APR
COHORT5_ACCDOWN_MIN_BIDS: int = 20   # ... and it has at least this many bids in the window (and Q > 0)
COHORT5_DEF_ZONES: tuple = ((0.10, 3.0, 6.0), (0.30, 6.0, 12.0), (1.01, 12.0, 30.0))   # ADDED 2026-11-09 (user): pick "util_zones": (utilisation upper bound, lowest APR, highest APR) per state; last state also only above the break-even
COHORT5_DEF_ZONE_CHOICE: str = "highest_positive"   # ADDED 2026-11-09 (user): pick "recency_zones": quote the LOWEST allowed APR with a positive Q ("highest_positive" = the Recency choice)
COHORT5_DEF_TEST_LOANS: int = 10   # ADDED 2026-11-09 (user): an APR counts as tested after this many closed loans ...
COHORT5_DEF_TEST_BIDS: int = 20    # ... or after this many bids without enough loans
COHORT5_DEF_BREAKEVEN: bool = False   # CHANGED 2026-11-09 (user): False = NO break-even rule (no jump to the break-even APR after the exploration, no break-even floor in the top state)
COHORT5_DEF_DRY_RELEASE: bool = True   # ADDED 2026-11-09 (user): 5 dry days (utilisation < LOW) release the break-even floor; a won loan restores it
COHORT5_DEF_EXPLORE_MIN_APR: float = 0.0   # CHANGED 2026-11-09 (user): no 7% minimum during the exploration
COHORT5_DEF_APR_STEP: float = 1.0   # ADDED 2026-11-09 (user): Cautious10Def quotes on a 1-point APR grid (3, 4, 5, ...); other lenders keep COHORT5_APR_STEP
COHORT5_DEF_MIN_APR: float = 0.0   # ADDED 2026-11-09 (user): this lender never quotes below 7% (exploration and afterwards)
COHORT5_DEF_ACC_MIN_BIDS: int = 5   # ADDED 2026-11-08: bids an APR needs before its acceptance probability is trusted
COHORT5_DEF_Q_SOURCE: str = "mean_profit"   # ADDED 2026-11-08: cautious10_def: "mean_profit" = the Q table is the MEAN realized profit per closed loan at each APR; the lowest APR with a positive mean is quoted. "formula" = expected-profit formula (see COHORT5_DEF_SELECT)
COHORT5_DEF_INTEREST: str = "size_x_time"   # ADDED 2026-11-08: cautious10_def: interest at APR a = a/100 x (average loan size) x (average time factor, years = interest / (APR x principal)); "mean_ratio" = mean of interest / APR
COHORT5_DEF_SELECT: str = "lowest_positive"   # ADDED 2026-11-08: cautious10_def: "lowest_positive" = quote the APR with the lowest positive expected profit per loan (lowest APR above break-even); "highest" = the highest-Q APR among recorded APRs
COHORT5_DEF_FILTER_MIN_BIDS: int = 20          # an APR is skipped as 'nobody accepts it' only after this many bids
COHORT5_DEF_POOLED: bool = True            # ADDED 2026-11-08: cautious10_def: one default probability (all closed loans, all APRs) and one average default loss for every APR; only the interest depends on the APR. False = default probability of the APR itself
COHORT5_DEF_MIN_ACCEPT: float = 0.01       # ADDED 2026-11-08: cautious10_def: a rate whose probability of acceptance (won bids / bids) is below this is left out of the Q table (0.01 = 1%)
COHORT5_DEF_Q_TIMES_ACCEPT: bool = False   # CHANGED 2026-11-08 (user): cautious10_def: Q = expected profit per loan only (NOT multiplied by the probability of acceptance). True = Q = acceptance x expected profit
COHORT5_DEF_UP_PROB: float = 0.05   # ADDED 2026-11-08: cautious10_def only: share of decisions that quote the grid step just above the lowest-default APR (cautious10 keeps COHORT5_CAUTIOUS10_UP_PROB = 25%)
COHORT5_CAUTIOUS10_UP_PROB: float = 0.25   # ADDED 2026-11-07: cautious10 only: when some APR has a positive Q, this share of decisions quotes the next APR above the best positive one
COHORT5_COLD_START_RANGE: tuple = (3.0, 15.0)   # random mode: APRs tried before the first loan closes
COHORT5_Q_MODE: str = "cumulative_profit"   # "average_return" = moving average of return on principal (default design); "cumulative_profit" = running total of the action's closed-loan profit / initial capital
COHORT5_Q_SCALE: str = "none"   # CHANGED 2026-11-04: cumulative_profit Q = running total of closed-loan profit in plain rupees ("none"); "initial_capital" = the same total divided by the lender's initial capital (the old scale). With one fixed capital the two give identical choices; only the size of the Q numbers differs.
# --- Stage 1c: random regime switching (regime_extras.py, run_stage1c_regime.py), ADDED 2026-11-04 -------------------
# The capital level and scenario path change at random times during one 730-day
# Stage 1c run. This horizon is intentionally separate from the 365-day general
# simulation horizon below.
REGIME_CAPITALS: tuple[float, ...] = (25_000_000.0, 50_000_000.0, 100_000_000.0)    # capital levels (contributed capital per lender)
REGIME_SCENARIOS: tuple[str, ...] = ("probability_only",)  # fallback for random mode; price_volatility builds the changing path below
STAGE1C_DAYS: int = 730             # changing-capital/changing-scenario evaluation horizon
REGIME_DAYS: int = STAGE1C_DAYS     # compatibility name used by the Stage 1c runners
REGIME_MIN_DAYS: int = 30           # shortest regime
REGIME_MEAN_DAYS: int = 60          # mean regime length (minimum + an exponential extra)
REGIME_SEED_OFFSET: int = 101       # added to seed * 7919 for the regime generator (separate from the market's random stream)
# ADDED 2026-11-10 (user): optional price-volatility-anchored scenario path for Stage 1c. "random" (default) = the old rule above.
# "price_volatility" = low/medium/high follow the real cardamom price volatility: the order is low <-> medium <-> high (never low <-> high directly),
# from medium the next state is high with probability REGIME_PRICE_P_MEDIUM_TO_HIGH (else low), and each stay lasts a length resampled from the
# real spells of that state (volatility = std of 30-day price moves over the last REGIME_VOL_WINDOW days, split in thirds; Nov 2014 - Jun 2026).
# "none_default" (no shocks) is added as a calmer state beyond low: from low the next state is none with probability REGIME_PRICE_P_LOW_TO_NONE, and none always returns to low (no data for it).
REGIME_PATH_MODE: str = "price_volatility"           # "random" or "price_volatility"
REGIME_VOL_WINDOW: int = 90                 # days over which the real volatility was measured (documents REGIME_PRICE_SPELLS)
REGIME_PRICE_SPELLS: dict = {"low": [236, 20, 54, 136, 82, 41, 2, 130, 118, 59, 15, 11, 68, 90, 218], "medium": [37, 5, 21, 11, 2, 50, 125, 76, 46, 59, 70, 16, 64, 9, 58, 34, 31, 8, 29, 20, 2, 84, 110, 16, 19, 3, 104, 10, 10, 30, 105, 19, 40], "high": [1, 38, 35, 9, 48, 10, 43, 34, 54, 354, 171, 96, 63, 133, 153, 63, 44, 42]}
REGIME_PRICE_P_MEDIUM_TO_HIGH: float = 0.55   # real data: 18 of 33 spells after medium were high
REGIME_PRICE_P_LOW_TO_NONE: float = 0.30      # ASSUMPTION (no data): share of low spells followed by a no-shock spell
REGIME_PRICE_MIN_SPELL: int = 7               # shortest stay in days (real spells of 1-6 days are crossings of the cut-off)
REGIME_PRICE_USE_NONE: bool = True
# The separate rl_cohort_mean_loan_return strategy ignores COHORT5_Q_MODE and
# estimates the unweighted mean realised rupee profit per closed loan.
COHORT5_RECENCY_ALPHA: float = 0.10  # newest closed loan's weight in recency learners; older observations decay by 0.90 per closure
COHORT5_DELAYED_UCB_BONUS_RUPEES: float = 25_000.0  # raw-profit DelayedUCB variants; 0.05 x midpoint principal of INR 500,000
COHORT5_DELAYED_UCB_PROBE_LOANS: int = 1  # maximum issued loans per upward probe
COHORT5_EPSILON_INITIAL: float = float(__import__("os").environ.get("COHORT5_EPSILON_INITIAL", "0.08"))   # env override for hp_search.py (2026-11-04)
COHORT5_EPSILON_MIN: float = 0.01
COHORT5_EPSILON_TARGET_DECISIONS: int = int(__import__("os").environ.get("COHORT5_EPSILON_TARGET_DECISIONS", "50"))  # 50 decisions x 2 days = 100 days

# Compatibility aliases for the first experimental name. New runs should use
# COHORT5_* and rl_cohort_5day so filenames and reports describe the design.
COHORT10_DECISION_INTERVAL_DAYS = COHORT5_DECISION_INTERVAL_DAYS
COHORT10_TENOR_RANGE = COHORT5_TENOR_RANGE
COHORT10_REQUEST_TIMEOUT_RANGE = COHORT5_REQUEST_TIMEOUT_RANGE
COHORT10_CAPITALS_TO_RUN = COHORT5_CAPITALS_TO_RUN
COHORT10_APR_ACTIONS = COHORT5_APR_ACTIONS
COHORT10_INITIAL_APR = COHORT5_INITIAL_APR
COHORT10_ALPHA = COHORT5_ALPHA
COHORT10_FORCE_INITIAL_EXPLORATION = COHORT5_FORCE_INITIAL_EXPLORATION
COHORT10_EPSILON_INITIAL = COHORT5_EPSILON_INITIAL
COHORT10_EPSILON_MIN = COHORT5_EPSILON_MIN
COHORT10_EPSILON_TARGET_DECISIONS = COHORT5_EPSILON_TARGET_DECISIONS

# Contextual Thompson sampler: 3 utilisation bands x 3 capital-performance
# states. The zero-centred weak prior lets realised rewards dominate quickly.
THOMPSON_UTILIZATION_CUTS: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0)
THOMPSON_HEAVY_LOSS_FRACTION: float = 0.05
THOMPSON_PRIOR_MEAN: float = 0.0
THOMPSON_PRIOR_WEIGHT: float = 1.0
THOMPSON_REWARD_STD: float = 0.05
THOMPSON_NO_LOAN_REWARD: float = 0.0

# Compatibility aliases for historical scripts and result reproduction.
RL5_TENOR_RANGE = RL50_TENOR_RANGE
RL5_REQUEST_TIMEOUT_RANGE = RL50_REQUEST_TIMEOUT_RANGE
RL5_CAPITALS_TO_RUN = RL50_CAPITALS_TO_RUN
RL5_UPDATE_INTERVAL_DAYS = RL50_UPDATE_INTERVAL_DAYS
RL5_APR_ACTIONS = RL50_APR_ACTIONS
RL5_INITIAL_APR = RL50_INITIAL_APR
RL5_ALPHA = RL50_ALPHA
RL5_FORCE_INITIAL_EXPLORATION = RL50_FORCE_INITIAL_EXPLORATION
RL5_EPSILON_INITIAL = RL50_EPSILON_INITIAL
RL5_EPSILON_MIN = RL50_EPSILON_MIN
RL5_EPSILON_TARGET_UPDATES = RL50_EPSILON_TARGET_UPDATES

# ADDED 2026-10-27: a SEPARATE base-rate learner, "pure_rl_smooth" --
# strategy name and implementation fully independent of pure_rl/
# pure_rl_reduced_actions/pure_ucb1 above, which are all discrete-action
# table learners. Instead of picking a discrete APR value, pure_rl_smooth
# picks one of these small number of candidate STRAIGHT-LINE curves
# (low, high) -- same shape as Fin_SimpleUtil's rule_linear_tuned,
# apr = low + (high - low) * utilization, clamped to [APR_MIN, APR_MAX] --
# and the chosen curve is evaluated fresh at the financier's own current
# utilization every day. So the discrete part being learned is only WHICH
# curve to use (a bandit over a handful of curves); the APR it actually
# quotes varies smoothly and continuously with utilization, never jumping
# between fixed steps the way the table learners above do. Ordered
# conservative (cheap at low utilization, moderate at high) to aggressive
# (expensive throughout), spanning the full APR_MIN-APR_MAX range.
APR_SMOOTH_CURVES: tuple[tuple[float, float], ...] = (
    (3.0, 8.0),
    (5.0, 10.0),
    (7.0, 12.0),
    (9.0, 13.0),
    (11.0, 15.0),
)

# Borrower-screening adjustments are percentage points added to the base APR.
# Keep the range compact so the screening learner can distinguish its actions
# within the 3%-30% base-APR design; the final offered APR is capped separately.
BORROWER_PREMIUM_MIN: float = 0.0     # CHANGED 2026-10-31: every screening premium is 0..10 points
BORROWER_PREMIUM_MAX: float = float(__import__("os").environ.get("SCREENING_MAX_PREMIUM", "10"))   # ADDED 2026-12-17 (user): default 10; the quoted APR stays within APR_MAX
BORROWER_PREMIUM_ACTIONS: tuple[float, ...] = tuple(float(premium) for premium in range(0, 11))   # discrete RL screen premiums 0..10 in 1-point steps
BORROWER_PREMIUM_ROUNDING: str = "half_up"  # 1.5 -> 2; avoid Python banker's rounding
BORROWER_RL_WHOLESALER_UPDATE_DAYS: int = 2
BORROWER_RL_WHOLESALER_INITIAL_PREMIUM: float = 5.0
"""Batch interval for the wholesaler-number/premium RL screening table."""
# ADDED 2026-11-01: the discrete RL screen ("rl_shared", Fin_RL_RLscreen) has ONE state: it learns a single Q value per premium action.
# False = use the profit-history states of the earlier design.
BORROWER_RL_SCREEN_ONE_STATE: bool = True

# Weighted Bayesian payoff screening (enabled by --profit-scoring).  A loan
# earning or losing 2% of principal contributes one unit of evidence; larger
# outcomes contribute proportionally up to the cap.  The cap prevents one
# extreme default from determining the borrower's score indefinitely.
BAYES_PAYOFF_REFERENCE_RETURN: float = 0.02
BAYES_PAYOFF_MAX_WEIGHT: float = 4.0
# ADDED 2026-11-03: where the payoff-severity weight scale comes from (same weight for Bayes, Scorecard and GBM).
#   "running": w = min(|rho|, P) / M, with M = the median and P = the PAYOFF_WEIGHT_CAP_PERCENTILE-th percentile of |rho| over
#              all closed loans of all lenders so far (refreshed every PAYOFF_WEIGHT_REFRESH closes; a loan's weight is fixed
#              when it closes, no look-ahead). w = 1 until PAYOFF_WEIGHT_MIN_LOANS loans have closed.   [selected]
#   "fixed":   the two numbers above (BAYES_PAYOFF_REFERENCE_RETURN, BAYES_PAYOFF_MAX_WEIGHT).
BAYES_MARGIN_WEIGHT: bool = True   # ADDED 2026-11-04: Bayes weights each closed loan by its full profit margin |rho| / median |rho| (no cap), so its score is about gains / (gains + losses): 0.5 at break-even, and one default that loses 23x a good loan's profit counts 23x. False = the capped weight below (Scorecard and GBM always use the capped weight)
PAYOFF_WEIGHT_MODE: str = "running"
PAYOFF_WEIGHT_CAP_PERCENTILE: float = 95.0
PAYOFF_WEIGHT_MIN_LOANS: int = 50
PAYOFF_WEIGHT_REFRESH: int = 50

# CHANGED 2026-10-27: reduced RL screening's borrower-profitability state
# from 6 buckets (cuts (-0.20, -0.05, 0.0, 0.05, 0.15)) to 3. Kept the two
# cut points that matter most -- 0% (loss-making vs profitable) and 5% (the
# modest-vs-solid profitability line) -- and dropped the finer -20%/-5%/15%
# splits. Bucket meanings with these 2 cuts (see
# egt_apr_simulation.Financier.borrower_rl_state, bucket()):
#   0: EWMA profit ratio < 0%      (loss-making)
#   1: 0% to 5%                    (modestly profitable) -- also the
#                                   cold-start default for a borrower with
#                                   no closed-loan history yet
#   2: >= 5%                       (solidly profitable)
BORROWER_PROFIT_BUCKET_CUTS: tuple[float, ...] = (0.0, 0.05)

# ADDED 2026-10-27: "rl_smooth" borrower screening -- the screening-side
# counterpart to APR_SMOOTH_CURVES above. Instead of a discrete
# (profitability bucket, premium action) table like "rl" screening uses,
# it learns which of these candidate (low, high) premium curves to use,
# then evaluates the curve CONTINUOUSLY against the borrower's shared profit
# ratio from completed loans across all financiers: a borrower at or below
# BORROWER_SMOOTH_PROFIT_RANGE's low
# end gets charged near "high"; one at or above the high end gets charged
# near "low" (can go negative, i.e. a discount); profit ratios between the
# two ends interpolate smoothly. The range (-20% to +15%) matches the old
# 6-bucket layout's outer cut points, so the normalisation covers the same
# span of borrower performance the discrete version did.
# CHANGED 2026-10-31: same range as every other screener (SCREENING_PROFIT_RANGE): -0.8% .. +0.3%.
# 2-state RL screen: loss state is normalised over -0.8%..0, profit state over 0..+0.3%.
BORROWER_SMOOTH_PROFIT_RANGE: tuple[float, float] = (-0.008, 0.003)
# CHANGED 2026-10-31: three curves, all ending at 10 (premium for the least profitable borrower) and
# falling to 0 / 4 / 6 for the most profitable one. Single state: Q is kept per curve only.
BORROWER_SMOOTH_PREMIUM_CURVES: tuple[tuple[float, float], ...] = (
    (0.0, 10.0),
    (4.0, 10.0),
    (6.0, 10.0),
)

# CHANGED 2026-10-31: the Stage 2 RL screen has TWO STATES (rl_screen_2state.py): the borrower's shared profit
# history is >= 0 (profit) or < 0 (loss); each state has its own premium curves (low, high). Within a state the
# premium falls from "high" to "low" as the borrower's profit ratio rises across that state's range.
# Set BORROWER_SMOOTH_2STATE = False to go back to the single-state list above.
BORROWER_SMOOTH_2STATE: bool = True
BORROWER_SMOOTH_PROFIT_CURVES: tuple[tuple[float, float], ...] = ((0.0, 0.0),)   # profit state: no premium
BORROWER_SMOOTH_LOSS_CURVES: tuple[tuple[float, float], ...] = ((0.0, 10.0), (2.0, 10.0), (4.0, 10.0))

# ADDED 2026-10-27: single source of truth for which borrower-screening
# methods Stage 2 and Stage 3 compare, so neither script hardcodes its own
# lineup any more.
#
# STAGE2_SCREENING_METHODS: Stage 2's screening-selection comparison (all
# financiers share the same "pure_rl" base rate; only the screening method
# differs). CHANGED 2026-10-27: the RL-screening entry now points at
# "rl_smooth_shared" (extra_scoring.py) -- the continuous-curve screening
# learner ("rl_smooth" in egt_apr_simulation.py), but reading the borrower's
# SHARED cross-financier history (same information egt/bayes/rl_shared read)
# instead of only this lender's own private loan history, so the comparison
# still isolates the learning rule rather than also varying how much
# information each method sees. Replaces the earlier private-history
# "rl_smooth" entry, and before that "rl_shared" (the discrete RL screen),
# which is no longer part of this comparison.
STAGE2_SCREENING_METHODS: tuple[tuple[str, str], ...] = (
    ("Fin_RL_ETS", "egt"),
    ("Fin_RL_Scorecard", "scorecard_online"),
    # ("Fin_RL_Bayes", "bayes"),   # DISCARDED 2026-12-10 (user): main screeners are ETS, GBM, Scorecard, RateQ, ProfitEMA
    #                              # (+ breakeven screener). Earlier Stage 2 runs had Bayes: design_config.py.before_discard_screeners.bak
    ("Fin_RL_GBM", "gbm"),
)
STAGE2_SCREENING_REFERENCES: tuple[tuple[str, str], ...] = (
    ("Fin_RL_None", "none"),
)

# Stage 2a isolates the ETS score-update equation. Every candidate uses the
# same Smooth-RL base-rate learner and the common BORROWER_EGT_ALPHA/ETA below.
# This is a model-form comparison, not a separate parameter tuning exercise.
STAGE2A_ETS_MODELS: tuple[tuple[str, str], ...] = (
    ("Fin_RL_ETS_Logit", "egt"),
    ("Fin_RL_ETS_Replicator", "egt_replicator"),
    ("Fin_RL_ETS_Linear", "egt_linear_reinforcement"),
    ("Fin_RL_ETS_Fermi", "egt_fermi"),
    ("Fin_RL_ETS_BestResponse", "egt_best_response"),
)

# Stage 3 carries every retained Stage 1 base-rate lender forward with ETS
# held fixed, so screening no longer varies and the Stage 1 comparison is
# repeated under the selected borrower-screening method.
# The implementation key is ``egt``; lender labels retain ``ETS`` because
# that is the method name used in the manuscript and outputs.
# --- Simulation horizon -----------------------------------------------------
# DECISION 2026-10-25: 1,000-day evaluation horizon for full convergence,
# matching manuscript_3.tex's stated design (requests stop at day 1,000; the
# simulator then permits outstanding loans to close, subject to a 500-day
# maximum drain period -- that separate 500-day cap is hardcoded in
# egt_apr_simulation.py's run_simulation() drain loop, not here).
# RESTORED 2026-10-26: back to 1,000 -- this was left at 500 from a
# convergence-check test run (see stage_results/stage1_500d_* outputs) and
# had drifted from the documented design; 500 was never meant to be the
# permanent default. Epsilon decays by valid Q-update count rather than by
# calendar time, so this change does not affect exploration scheduling.
# General experiment horizon. Stage 1c regime switching uses REGIME_DAYS = 730
# instead; command-line --days options can still override either runner.
DAYS = 365
STAGE2_DAYS: int = 365

# --- APR RL exploration schedule -------------------------------------------
# Epsilon follows actual learning experience rather than calendar time.
# A projected reward is written at issue and the realised reward replaces the
# state-action value at closure. Exploration reaches its minimum after 5,000
# valid updates.
# CHANGED 2026-10-27: 0.25, not 1.0. At alpha=1.0 each update fully replaces
# the previous Q-value (no memory at all of anything earlier) -- which also
# made the manuscript's own description of the Q-value as "an exponentially
# weighted mean of rewards" literally false, since pure replacement isn't a
# weighted mean of anything. At 0.25, Q_new = 0.75*Q_old + 0.25*reward is a
# genuine exponentially weighted moving average: each new reward (win,
# competitive loss, or wholesaler-declined quote) nudges the estimate rather
# than overwriting it outright, so a single unlucky or lucky outcome can no
# longer flip an action's whole learned value in one step.
APR_ALPHA: float = 0.25
APR_GAMMA: float = 0.95
APR_EPSILON_INITIAL: float = 0.08
APR_EPSILON_MIN: float = 0.01
APR_EPSILON_DECAY_MODE: str = "updates"
APR_EPSILON_TARGET_UPDATES: int = 5_000
APR_EPSILON_CALENDAR_DECAY: float = 0.85

# --- APR RL realised-reward risk preference -------------------------------
# The completed design applies the observed loss once in the realised reward.
APR_DEFAULT_LOSS_MULTIPLIER: float = 1.0

# ADDED 2026-10-27, REMOVED (set to 1.0) 2026-10-27: was doubling a negative
# realised reward (pure_rl / pure_ucb1, at loan closure) after
# normalize_loan_reward -- a loss-averse shaping so a bad outcome (default,
# or any other way the realised reward ends up negative) weighed twice as
# heavily as an equally-sized gain. At 1.0 this multiplier is a no-op:
# loss_averse_realized_reward() now returns the plain normalized reward,
# positive or negative, with no extra weight either way.
APR_NEGATIVE_REALIZED_REWARD_MULTIPLIER: float = 1.0

# Compatibility reward policy used by the older Stage 1--4 runners. The active
# Util-Profit learner study does not use this switch. Variant I is retained only
# for reproducing archived runs; new compatibility runs default to the simpler
# realised-only Variant B.
LEGACY_SELECTED_REWARD_VARIANT: str = "I"
SELECTED_REWARD_VARIANT: str = __import__("os").environ.get(
    "SELECTED_REWARD_VARIANT_OVERRIDE", "B"
)

# ADDED 2026-10-27 (flat penalty), REMOVED 2026-10-27 (constant deleted):
# losing a competitive bid (the wholesaler took a different lender's quote)
# used to cost this same flat penalty regardless of the APR actually quoted
# -- replacing an earlier formula, -0.25 * normalize(lost_interest,
# lot_amount), that scaled with the quoted APR and so penalised a 15% quote
# ~5x harder than a 3% quote for the same loss. The user then asked to
# remove the lost-bid penalty entirely: losing the price competition is now
# reward = 0 (see the `eligible_quotes` loop in egt_apr_simulation.py) --
# this constant is no longer referenced anywhere.

# ADDED 2026-10-27: when set, run_simulation() records a snapshot of every
# pure_rl/pure_ucb1 financier's Q-table every this-many simulated days (in
# addition to the final snapshot everyone always gets, in Q_Tables), so the
# learning trajectory over the run can be inspected, not just the end state.
# None/0 = off (default) -- no extra memory/time cost unless explicitly asked
# for via this setting or run_simulation(q_snapshot_interval_days=...).
# Keep a short learning trace for the base-rate and borrower-screening Q
# tables.  This records the table every two simulation days; it does not
# fabricate screening updates when no loan has closed.
APR_Q_SNAPSHOT_INTERVAL_DAYS: int | None = 1

# --- Projected-reward discount used only by Variants E and G -----------------
# Scale projected interest at loan origination by the empirical collection ratio.
# For 15-45 day tenors and 2% margin, collected/projected interest averages 0.49.
PROJECTION_FACTOR: float = 0.49

# Fixed issue-time observation used by reward Variant I. It replaces the
# contractual projected-interest reward. Lost quotations and borrower declines
# receive no issue reward; loan closure still supplies the realised outcome.
APR_ISSUE_REWARD: float = 0.0001

# --- Borrower-screening RL exploration schedule ---------------------------
# Screening receives one valid Q update when one of its own loans closes.
# Decay therefore follows those learning events, rather than calendar time or
# closed loans observed elsewhere in the shared ledger.
BORROWER_EPSILON_INITIAL: float = 0.10
BORROWER_ALPHA: float = 0.10
BORROWER_GAMMA: float = 0.95
BORROWER_EPSILON_MIN: float = 0.01
BORROWER_EPSILON_DECAY_MODE: str = "updates"
BORROWER_EPSILON_TARGET_UPDATES: int = 5_000
BORROWER_EPSILON_CALENDAR_DECAY: float = 0.85

# Fixed parameters for the evolutionary screening rule.  Keeping these here
# prevents Stage 2-4 from silently using a local eta or learning rate.
BORROWER_EGT_ALPHA: float = 0.30
BORROWER_EGT_ETA: float = 0.5       # 2026-11-04: 0.5 (with ETS_GAP_SCALE = "spread" the gap is in spreads, so eta is smaller than on the raw gap). The Stage 2 mapping JSON may override it with _ets_eta (currently none).

# --- Stage 2: screeners on equal footing, untuned (ADDED 2026-10-31) ------------
# Every score-based screener (ETS, Bayes, Scorecard, GBM) maps its 0..1 score linearly onto the premium range
# BORROWER_PREMIUM_MIN..MAX (score 0 -> 10 points, score 1 -> 0 points). A tuning run may override this per method
# through --mapping-json. Learner settings below are the MIDDLE setting of each 3-setting grid in
# stage2_rough_tune_screeners.py; the RL screen uses BORROWER_ALPHA / BORROWER_EPSILON_* above, Bayes uses
# BAYES_PAYOFF_* above, ETS and the profit rule use BORROWER_EGT_ALPHA.
SCREENING_SCORE_MAPPING: tuple[float, float] = (0.0, 1.0)
# Score scale from the observed range of a wholesaler's profitability to the lenders (return = repaid - taken, as a
# fraction of principal taken; Stage 2 run of 2026-10-31: worst wholesaler about -0.8%, best about +0.3%).
# ProfitEMA: score = clip((smoothed profit - low) / (high - low), 0, 1); no history = 0.5.
# ETS: each closed loan's profit ratio is normalised the same way, payoff = clip((rho - low) / (high - low), 0, 1), so a loan
# that repays scores about 1 whatever the rate charged and a default scores 0 (ETS_PAYOFF_TARGET = "loan").
SCREENING_PROFIT_RANGE: tuple[float, float] = (-0.008, 0.003)
# ADDED 2026-11-03: how a wholesaler's cumulative profit ratio (repaid - taken) / taken, over all its closed loans from all
# lenders, becomes a 0..1 score (ProfitEMA score, and the ETS payoff when ETS_PAYOFF_TARGET = "cumulative"/"loan").
#   "minmax": score = (ratio - lowest) / (highest - lowest), where lowest / highest are the smallest / largest cumulative
#             profit ratio among the wholesalers that have at least one closed loan RIGHT NOW (running, only closed loans:
#             no look-ahead). Neutral 0.5 until SCREENING_SCALE_MIN_WHOLESALERS wholesalers have history, or if all are equal.
#   "percentile": the same, with lowest / highest replaced by SCREENING_SCALE_PERCENTILES (5th / 95th) of those ratios, so one
#             extreme wholesaler cannot squeeze everyone else's score into a narrow band; ratios beyond them score 0 or 1.   [selected 2026-11-03]
#   "fixed":  the hand-set SCREENING_PROFIT_RANGE above (the earlier behaviour).
SCREENING_PROFIT_SCALE: str = "percentile"
SCREENING_SCALE_PERCENTILES: tuple[float, float] = (5.0, 95.0)
SCREENING_SCALE_MIN_WHOLESALERS: int = 10
# ProfitEMA update weight on the wholesaler's latest cumulative profit ratio, applied each time one of its loans closes:
# m <- (1 - a) * m + a * ratio. 1.0 = m is the latest windowed ratio itself (the window below already gives the recency);
# 0.30 = 70% old m + 30% newest ratio (the original ProfitEMA).
# ETS keeps BORROWER_EGT_ALPHA.
PROFIT_EMA_ALPHA: float = 1.0
# ADDED 2026-11-03: which closed loans make up a wholesaler's profit ratio (ProfitEMA input, the min-max book and the ETS payoff).
#   0  = all of its closed loans from all lenders (cumulative; old loans dilute a recent default wave).
#   N  = only its last N closed loans (by closing day) from all lenders: a recent-window ratio, so a drift into default
#        shows up after a few closes even for a wholesaler with a long history. Fewer than N closed loans: all of them.
# ADDED 2026-11-04: ONE history window for every screener: only a wholesaler's last SCREENING_HISTORY_WINDOW closed loans
# (by closing day, all lenders) are used by ProfitEMA, ETS (profit ratio and the percentile scale), Bayes (the weighted
# evidence), and the Scorecard / GBM features (the five screeners; the RL screeners are not changed).
# This is the ONE place to change it. 0 = all closed loans. Fewer closed loans than the window: all of them.
SCREENING_HISTORY_WINDOW: int = 100
PROFIT_RATIO_WINDOW: int = SCREENING_HISTORY_WINDOW      # was 30; kept as an alias, change SCREENING_HISTORY_WINDOW only
SCORECARD_LEARNING_RATE: float = 0.05
SCORECARD_L2: float = 1e-4
GBM_N_TREES: int = 50
GBM_MAX_DEPTH: int = 3
GBM_MIN_LOANS: int = 200
GBM_REFIT_EVERY: int = 200
# Extra Stage 2 lenders, added automatically (no CLI flags needed). Same Smooth-RL base rate as the others.
STAGE2_PROFIT_SCORING: bool = True      # Bayes / Scorecard / GBM learn from lender profit, like ETS
STAGE2_EXTRA_METHODS: tuple[tuple[str, str], ...] = (
    ("Fin_RL_ProfitEMA", "profit_ema"),   # simple smoothed-profit rule (premium map -0.03..0.0 of profit ratio)
)
STAGE2_INCLUDE_PROFIT_EMA: bool = True
# RateQ borrower screener. For each wholesaler it groups shared cross-lender
# loans by the premium charged and learns the mean realised profit ratio in
# each premium grid from up to the latest 100 loans.
STAGE2_INCLUDE_RATE_Q: bool = True    # 2026-11-04: True = Fin_RL_RateQ runs in the ordinary Stage 2 with the other screeners (2026-11-03 it was False and RateQ had its own stage, --rl-screener, which still works)
# Stage 2 RL screener lineup: these Stage 2 lenders (the no-screening floor and ETS as the reference screener) plus Fin_RL_RateQ.
STAGE2_RL_SCREENER_LINEUP: tuple[str, ...] = ("Fin_RL_None", "Fin_RL_ETS")
RATE_SCREEN_EDGES: tuple[float, ...] = tuple(float(x) for x in range(0, 11, int(__import__("os").environ.get("RATE_SCREEN_GRID_STEP", "1"))))  # one-point premium grids: 0, 1, 2, ..., 10
RATE_SCREEN_BIN_LABEL: str = "lower"   # "lower": a bin is labelled by its lower edge and holds [edge, edge + step); "upper": labelled by its upper edge, holds (previous edge, edge]
RATE_SCREEN_WINDOW: int = 30             # a wholesaler's last 30 closed loans (all lenders) fill its Q values
RATE_SCREEN_MIN_LOANS: int = 0           # use borrower-specific Q as soon as any closed-loan evidence exists; an empty bin has no defined Q
RATE_SCREEN_USE_OWN: bool = True       # Each wholesaler uses its own cross-lender loan history, so RateQ is borrower-specific.
RATE_SCREEN_FALLBACK_TO_POOL: bool = False  # Keep False: sparse borrower bins remain unknown instead of borrowing evidence from other wholesalers.
RATE_SCREEN_HISTORY_SCOPE: str = __import__("os").environ.get("RATE_SCREEN_HISTORY_SCOPE", "shared")
# "shared": the wholesaler's closed loans from every lender feed RateQ.
# "local": only the focal RateQ lender's own closed loans feed its table.
if RATE_SCREEN_HISTORY_SCOPE not in ("shared", "local"):
    raise ValueError("RATE_SCREEN_HISTORY_SCOPE must be 'shared' or 'local'")
RATE_SCREEN_POOL_WINDOW: int = 1000      # the pool = the last 1000 closed loans of all wholesalers
RATE_SCREEN_DEFAULT_TARGET: float = float(__import__("os").environ.get("RATE_SCREEN_DEFAULT_TARGET", "5.0"))  # no-history premium: a wholesaler with no closed loan yet starts at premium 5 (was 0, 2026-11-04)
RATE_SCREEN_EPSILON: float = float(__import__("os").environ.get("RATE_SCREEN_EPSILON", "0.05"))        # probability of moving the target one bin up or down (local exploration)
RATE_SCREEN_MIN_Q: float = 0.0           # a bin counts as profitable when its Q (profit / principal) is above this; target = lowest such bin
RATE_SCREEN_DUMP_EVERY: int = int(__import__("os").environ.get("RATE_SCREEN_DUMP_EVERY", "500"))         # >0: every N closed loans write the Q table to stage_results/rateq_qtable_<pid>.csv (0 = off; for checks only)
RATE_SCREEN_LOG_DAYS: int = int(__import__("os").environ.get("RATE_SCREEN_LOG_DAYS", "10"))           # >0: every N simulated days append the whole Q table (all wholesalers x bins) to stage_results/rateq_qtable_days_<pid>.csv (0 = off; for checks only)
# ADDED 2026-10-31: a second ETS lender (Fin_RL_ETS200) with a steep update (eta 200, near on/off), shown beside the
# ETS lender that uses BORROWER_EGT_ETA (20). Same alpha, same 0..1 score, same mapping, same base rate.
# --- Design B wholesaler types (type_default_extras.py), ADDED 2026-10-31 ---------
# Every wholesaler follows one exponential per-loan shock-probability grid up to 50%.
# Curvature 12.1062 gives a 4.65% population mean; the smallest probability is near zero.
# TYPE_SCALE_TO_TARGET = False keeps these probabilities fixed across scenarios; low / medium / high
# then differ in loss size, not default frequency.
# True rescales them so the average equals the scenario target (2% / 5% / 10%), the earlier behaviour.
TYPE_SHOCK_FREE: int = 0
# ADDED 2026-11-15 per chat (the 7,560-cell factorial sweep in exp_factorial\): read from the
# environment so a launcher can vary this without editing the file. The default is exactly the value
# the design had before, so a run that sets nothing behaves identically.
TYPE_SCALE_TO_TARGET: bool = (__import__("os").environ.get("TYPE_SCALE_TO_TARGET", "0") not in ("", "0", "false", "False"))
TYPE_PROBABILITY_CURVATURE: float = float(__import__("os").environ.get("TYPE_PROBABILITY_CURVATURE_OVERRIDE", "12.1062"))   # ADDED 2026-12-06: env override for the risk-curve shape sweep; unset = 12.1062 exactly
TYPE_PROBABILITY_SCALE: float = float(__import__("os").environ.get("TYPE_PROBABILITY_SCALE", "1.0"))      # ADDED 2026-11-05: multiplies every wholesaler probability (capped at 1); 1.0 = the design; used only by the robustness stage
TYPE_PROBABILITY_BAND_UPPER_FRACTIONS: tuple[float, ...] = (1.0,)
DEFAULT_BORROWER_TYPE_MODEL: str = (
    "0,0.50,0,0.02,0.05,0.10,0.02,25,55,0.71,0.82,1.37"
)
# ADDED 2026-10-31: information equal footing. True = Scorecard and GBM learn from EVERY lender's closed loans (one shared
# model each), like ETS and Bayes which read the shared ledger. False = each lender trains on its own loans only.
SCREENING_SHARED_LEARNING: bool = (__import__("os").environ.get("SCREENING_SHARED_LEARNING", "1") not in ("0", "false", "False"))   # CHANGED 2026-12-12: env switch for Stage 2b (shared vs own ledger); default True as before
# ADDED 2026-10-31: the profit target of ETS (and ETS200). The ETS score is updated ONCE per closed loan, at close.
#   "cumulative": the wholesaler's cumulative profit over all its closed loans from all lenders, (repaid - taken) / taken,
#                 rescaled to 0..1 over SCREENING_PROFIT_RANGE (same quantity and same scale as ProfitEMA)   [selected]
#   "loan":       that single loan's lender profit ratio, rescaled the same way
#   "old":        the earlier behaviour: portfolio payoff, updated at issue AND at close
ETS_PAYOFF_TARGET: str = "cumulative"
# ADDED 2026-11-03: what the ETS payoff x is compared with to get the gap that moves the score.
#   "population":  gap = x - (average scaled payoff of ALL wholesalers that have history right now). The score keeps rising
#                  while the wholesaler stays above the population and falls while it stays below (needs ETS_PAYOFF_TARGET
#                  = "cumulative"; the neutral value 0.5 is used until SCREENING_SCALE_MIN_WHOLESALERS wholesalers have
#                  history, so the gap is 0 and the score does not move before that)   [selected]
#   "own_average": the earlier rule: gap = x - (0.7 * old average + 0.3 * x) of that wholesaler (BORROWER_EGT_ALPHA)
ETS_GAP_REFERENCE: str = "population"
# ADDED 2026-11-04: scale of that gap (needs ETS_GAP_REFERENCE = "population").
#   "raw":    gap = x - population average (the earlier rule; a good wholesaler can gain at most 1 - average, a bad one can lose up to the average).
#   "spread": gap = (x - population average) / spread, where spread = the standard deviation of the scaled payoffs x of all
#             wholesalers with history right now (not below ETS_GAP_MIN_SPREAD), and the result is limited to +-ETS_GAP_CLIP.
#             The gap is then in "spreads from the population", so it does not shrink or blow up when the wholesalers become alike or
#             different. It is larger than the raw gap, so use a smaller BORROWER_EGT_ETA with it.
ETS_GAP_SCALE: str = "spread"
# ADDED 2026-11-04: update rule of the ETS score, applied once per closed loan.
#   "logit":                score = sigmoid(logit(score) + eta * gap)   (earlier rule; the gaps add up, so the score ends at 0 or 1)
#   "linear_reinforcement": score = score + eta * (x - score), x = the wholesaler's 0..1 payoff (last-30-loan profit on the percentile
#                           scale). The score moves toward x by a fraction eta each loan (eta must be in 0..1), so it follows x and stays graded.
#                           The gap and ETS_GAP_SCALE are not used.   [selected 2026-11-04]
#   "fermi":                score = score + alpha * (sigmoid(eta * gap) - score)   (BORROWER_EGT_ALPHA, uses the gap)
ETS_UPDATE_RULE: str = "linear_reinforcement"
ETS_GAP_MIN_SPREAD: float = 0.05
ETS_GAP_CLIP: float = 3.0
STAGE2_INCLUDE_ETS_HI: bool = False
ETS_HI_ETA: float = 20.0       # the steeper ETS, on the same normalised payoff scale (4x BORROWER_EGT_ETA)
# Historical RL-switch settings, kept only so the archived rl_switch_extras.py still imports. The runners no longer accept
# --rl-switch / --rl-wholesaler-2day (removed 2026-11-03: Fin_RL_RateQ is the only RL screener).
STAGE2_INCLUDE_RL_SWITCH: bool = False
RL_SWITCH_ACTIONS: tuple[float, ...] = (0.0, 10.0)

# --- Borrower loan terms -----------------------------------------------------
# Each wholesaler can seek financing on the daily auction cycle. A new request
# is generated after a uniformly drawn 1-2 day interval; this allows daily
# participation without forcing every wholesaler to borrow on every auction day.
# ADDED 2026-12-06 (user: show how request frequency influences the market): env BORROWER_REQUEST_RANGE="2-4" sets the interval range; unset keeps (1, 2) exactly.
def _env_request_range(default: tuple[int, int] = (1, 2)) -> tuple[int, int]:
    raw = __import__("os").environ.get("BORROWER_REQUEST_RANGE", "").replace("-", ",")
    try:
        lo, hi = (int(float(x)) for x in raw.split(",")[:2])
    except (ValueError, TypeError):
        return default
    return (lo, hi) if 0 < lo <= hi else default


BORROWER_REQUEST_TIMEOUT_RANGE: tuple[int, int] = _env_request_range()

# Tenor (days), drawn uniformly per loan. It represents the wholesaler's
# inventory-to-sale financing period: the lot is held until resale and the loan
# is repaid from sale proceeds. Direct holding-time data are unavailable; the
# cited farmer auction-payment delay provides only an indirect short-term
# benchmark elsewhere in the same supply chain.
# CHANGED 2026-10-24: back to the manuscript_3 value (15-45 days), from the
# manuscript_2 isolation-test value (200-300) used for the reproduction check.
# ADDED 2026-11-15 per chat (the 7,560-cell factorial sweep in exp_factorial\): read from the
# environment so a launcher can vary this without editing the file. The default is exactly the value
# the design had before, so a run that sets nothing behaves identically.
# BORROWER_TENOR_RANGE="60,100" sets a 60-100 day tenor; unset keeps the cited 15-45 days.
def _env_tenor_range(default: tuple[int, int] = (15, 45)) -> tuple[int, int]:
    raw = __import__("os").environ.get("BORROWER_TENOR_RANGE", "").replace("-", ",")
    try:
        lo, hi = (int(float(x)) for x in raw.split(",")[:2])
    except (ValueError, TypeError):
        return default
    return (lo, hi) if 0 < lo <= hi else default


BORROWER_TENOR_RANGE: tuple[int, int] = _env_tenor_range()

# Trading margin at baseline (no shock). Back to the measured Channel-II
# wholesaler margin (1.88%) in sreedhar_cardamom_marketing_2024, rounded to
# 2% -- the manuscript_2-margin isolation test (0.20) is over for now.
BORROWER_MARGIN: float = float(__import__("os").environ.get("BORROWER_MARGIN_OVERRIDE", "0.02"))

# Loan size (Rs), drawn uniformly per loan -- the lot value of a single
# auctioned lot (quantity sold / number of lots x average clearing price),
# 10th-90th percentile of 1,994 Jan 2023-June 2026 auction sessions. The model
# uses 100% LTV as an explicit workflow rule: one finance request settles the
# full value of one accepted lot. This is not an estimate of market LTV.
# RESTORED 2026-10-24: back to the cited design value, Rs 2.5-7.5 lakh
# (250,000-750,000; spicesboard_price_archive_2026) -- the Rs 2-7 lakh used
# for today's isolation tests was an uncited round number, not this.
def _env_lot_range(default: tuple[float, float] = (250_000.0, 750_000.0)) -> tuple[float, float]:
    raw = __import__("os").environ.get("BORROWER_LOT_AMOUNT_RANGE", "").replace("-", ",")
    try:
        lo, hi = (float(x) for x in raw.split(",")[:2])
    except (ValueError, TypeError):
        return default
    return (lo, hi) if 0 < lo <= hi else default


BORROWER_LOT_AMOUNT_RANGE: tuple[float, float] = _env_lot_range()

# --- Financier capital grid --------------------------------------------------
# CHANGED 2026-10-25: use 50M/100M/200M per lender. The earlier
# 20M/80M/200M grid produced about 95% system utilization at its lowest tier,
# which constrained loan issuance and left too few RL updates in a 500-day
# convergence check. The new grid retains the 200M upper tier while easing
# the lower tier's capital constraint. This remains a stylised design choice.
CAPITALS_TO_RUN: list[float] = [50_000_000.0, 100_000_000.0, 200_000_000.0]

# Evaluation seeds are shared by every retained stage entry point.  Stage 4
# uses a disjoint set so robustness is evaluated out of sample.
HELD_OUT_SEEDS: tuple[int, ...] = (
    789, 1011, 1213, 1415, 1617, 1819, 2021, 2223, 2425, 2627,
    2829, 3031, 3233, 3435, 3637, 3839, 4041, 4243, 4445, 4647,
    4849, 5051, 5253, 5455, 5657, 5859, 6061, 6263, 6465, 6667,
)
# Extended Stage 1 replication pool.  The additional seeds continue the
# pre-existing deterministic spacing and remain disjoint from ROBUSTNESS_SEEDS.
# Later stages retain the original 30 held-out seeds.
STAGE1_EXTENDED_SEEDS: tuple[int, ...] = HELD_OUT_SEEDS + (
    6869, 7071, 7273, 7475, 7677, 7879, 8081, 8283, 8485, 8687,
    8889, 9091, 9293, 9495, 9697, 9899, 10101, 10303, 10505, 10707,
    10909, 11111, 11313, 11515, 11717, 11919, 12121, 12323, 12525, 12727,
)
# ADDED 2026-11-05 (review concern 5): 30 NEW seeds for the confirmatory run, used only after every algorithm and hyper-parameter is frozen.
# Disjoint from HELD_OUT_SEEDS (development), STAGE1_EXTENDED_SEEDS, ROBUSTNESS_SEEDS and TUNING_SEEDS.  Read by run_stage2_parallel.ps1,
# run_stage3_parallel.ps1, run_thompson_30seeds.ps1 and run_stage2c_rateq_shared_vs_local.py when called with their seed-set option set to confirm.
CONFIRMATORY_SEEDS: tuple[int, ...] = tuple(range(13001, 13031))
ROBUSTNESS_SEEDS: tuple[int, ...] = tuple(range(7001, 7031))
TUNING_SEEDS: tuple[int, ...] = (42, 123, 456, 777)

# ADDED 2026-11-05: every stage / experiment has its own seed list, no two overlap (checked by seed_overlap_check below).
# 1a HELD_OUT_SEEDS | 1b HYPERPARAM_SEEDS | 1c sensitivity ROBUSTNESS_SEEDS | 1c convergence CONVERGENCE_SEEDS | 1d STAGE1D_SEEDS
# 2 STAGE2_SEEDS | 2b STAGE2B_SEEDS | 2c STAGE2C_SEEDS | 3 STAGE3_SEEDS | robust ROBUST_ENV_SEEDS | confirm CONFIRMATORY_SEEDS
CONVERGENCE_SEEDS: tuple[int, ...] = tuple(range(7101, 7131))
STAGE1D_SEEDS: tuple[int, ...] = tuple(range(7201, 7231))
ROBUST_ENV_SEEDS: tuple[int, ...] = tuple(range(7501, 7531))
STAGE2_SEEDS: tuple[int, ...] = tuple(range(8001, 8031))
STAGE2B_SEEDS: tuple[int, ...] = tuple(range(9001, 9031))
STAGE2C_SEEDS: tuple[int, ...] = tuple(range(9501, 9531))
STAGE3_SEEDS: tuple[int, ...] = tuple(range(10001, 10031))
STAGE1E_SEEDS: tuple[int, ...] = tuple(range(7301, 7331))      # Stage 1e (regime switching, not built yet)
STAGE1F_SEEDS: tuple[int, ...] = tuple(range(7401, 7431))      # Stage 1f (fixed rate vs Recency RL and SimpleUtil, around the Stage 1d best rate)

# Stage 1f scenario-specific fixed-rate benchmark. Rates were selected on the
# separate tuning seed 7401 and are held fixed for evaluation seeds 7402 onward.
STAGE1F_CHOSEN_FIXED_RATES: dict[tuple[int, str], float] = {
    (50, "low_default"): 12.0,
    (50, "medium_default"): 12.0,
    (50, "high_default"): 15.0,
    (100, "low_default"): 9.0,
    (100, "medium_default"): 9.0,
    (100, "high_default"): 9.0,
    (200, "low_default"): 9.0,
    (200, "medium_default"): 9.0,
    (200, "high_default"): 12.0,
}

# Stage 1 compares one selected RL learner with SimpleUtil and fixed rates.
STAGE1_FIXED_RATES: tuple[float, ...] = (3.0, 12.0, 24.0)
# ADDED 2026-11-02: Stage 1 market settings, so run_stage1_base_rate*.py needs no flags for them (same role as the STAGE2_* settings below).
STAGE1_FIXED_ACCEPTANCE: bool = True        # every wholesaler uses the fixed acceptance threshold (FIXED_ACCEPTANCE_THRESHOLD)
STAGE1_TYPE_MODEL: str = DEFAULT_BORROWER_TYPE_MODEL
STAGE1_DROP_NONE_DEFAULT: bool = True       # run the low / medium / high default scenarios only (no 'none_default')
# ADDED 2026-11-01: end-of-run report (stage1_report.py), part of every stage right after the statistical analysis:
# system utilisation and default rate per scenario, winner and RL returns per scenario x capital, the terms of every lender,
# and the Q-table progression of the learners. Written next to the merged summary as <name>_report.md / _report.xlsx /
# _qprogress_<lender>.png.
STAGE1_REPORT: bool = True
STAGE_REPORT: bool = True          # the same report after Stages 2, 3 and 4 (Q progression is logged there too)
STAGE1_Q_PROGRESS_DAYS: int = 1    # Q-table progression is recorded daily
STAGE1_APR_MAX: float = 36.0

# Named online ModelPick variant.  This lender starts at 3%, uses acceptance
# when a state has no Q evidence, and then selects from state-specific Q values.
MODEL_PICK_ONLINE_NAME: str = "Fin_ModelPickAcceptanceQ"

# --- Active base-rate policies -------------------------------------------------
# The current learner-selection study (Anchor / Fullmem / Hillfit / UtilCurve)
# is configured and launched from utilbandit. The main design configuration no
# longer selects a Q-table or contextual-bandit learner. These deterministic
# policies remain here for compatibility with the stage runners.
BASE_RATE_LENDERS: dict[str, tuple[str, str, str]] = {
    "step85":     ("Fin_Step85",     "rule_util_profit_estimator", "Selected Step Rule 85 adaptive base-rate policy"),
    "simple_util": ("Fin_SimpleUtil", "rule_linear_tuned", "No learning: APR = low + (high-low) x utilisation"),
    "rule_util":   ("Fin_RuleUtil",   "rule_util",         "No learning: 3-tier step rule on utilisation"),
    "rule_suite":  ("Fin_RuleSuite",  "rule_suite",        "Six deterministic adaptive rule comparators"),
    "rule_ladder_only": ("Fin_LadderOnly", "rule_ladder_only", "APR ladder search followed by a fixed rate; no Q updates or later exploration"),
}

# Historical learned base-rate policies. Kept only so dedicated legacy scripts
# can reproduce earlier experiments; none is active in STAGE1_BASE_RATE_LENDERS,
# STAGE2_BASE_RATE, or STAGE3_FINANCIERS.
LEGACY_BASE_RATE_LENDERS: dict[str, tuple[str, str, str]] = {
    "smooth_rl":   ("Fin_RL_Smooth",   "pure_rl_smooth",    "Smooth RL: Q over APR curves low+(high-low)*utilisation"),
    "discrete_rl": ("Fin_RL",          "pure_rl",           "Discrete RL: Q over fixed APR points per utilisation state"),
    "rl_payoff":   ("Fin_RL_Payoff",   "pure_rl_payoff",    "Discrete RL, state = utilisation x payoff bucket"),
    "ucb1":        ("Fin_UCB1",        "pure_ucb1",         "UCB1 bandit over the discrete APR points"),
    "linucb":      ("Fin_LinUCB",      "linucb_contextual", "LinUCB contextual bandit (linucb_extras.py, --linucb)"),
    # Retained for historical reproduction; it is not an active Stage 1 candidate.
    "rl_50day":    ("Fin_RL_50DayCapital", "rl_50day_capital", "Historical one-state learner updated from 50-day capital returns"),
    "rl_cohort_5day": ("Fin_RL_Cohort5", "rl_cohort_5day", "One-state learner updated from realised loan cohorts by APR action every 5 days"),
    "rl_cohort_mean_loan_return": ("Fin_RL_CohortMean", "rl_cohort_mean_loan_return", "Bandit-style cohort learner: mean realised rupee profit per closed loan and issue-time APR; no principal normalization"),
    "rl_cohort_mean_util3": ("Fin_RL_CohortMeanUtil3", "rl_cohort_mean_util3", "CohortMean with 3 utilisation states: one table of mean realised rupee profit per closed loan and APR for each state (cuts COHORT_MEAN_UTIL_EDGES); one shared ladder first"),
    "rl_cohort_mean_curve": ("Fin_RL_CohortMeanCurve", "rl_cohort_mean_curve", "CohortMean with one state whose actions are APR-versus-utilisation lines (COHORT_MEAN_CURVES): one table of mean realised rupee profit per closed loan and line"),
    "rl_cohort_recency_loan_return": ("Fin_RL_CohortRecency", "rl_cohort_recency_loan_return", "Bandit-style cohort learner: recency-weighted realised rupee profit per closed loan and issue-time APR; no principal normalization"),
    "rl_cohort_recency_cautious": ("Fin_RL_CohortRecencyCautious", "rl_cohort_recency_cautious", "NEW 2026-11-07: Recency RL with a cautious cold start: ladder from 15% (down when rejected, up when accepted, until the first loan closes) or random 3-15%, no utilisation cap; afterwards identical to Recency RL"),
    "rl_cohort_recency_cautious20": ("Fin_RL_CohortRecencyCautious20", "rl_cohort_recency_cautious20", "NEW 2026-11-07: as rl_cohort_recency_cautious, with lending limited to 20% of capital until the first loan closes (COHORT5_COLD_START_UTIL_CAP_20)"),
    "rl_cohort_recency_accdown": ("Fin_RL_CohortRecencyAccDown", "rl_cohort_recency_accdown", "NEW 2026-11-09: Recency with Q = mean profit of the last 30 days; steps one APR down when the 30-day acceptance of the quoted APR is below 25% but its Q is positive"),
    "rl_cohort_recency_cautious10_def": ("Fin_RL_CohortRecencyCautious10Def", "rl_cohort_recency_cautious10_def", "NEW 2026-11-08: as rl_cohort_recency_cautious10, but Q = share of loans defaulted in the last 30 days and the APR with the lowest default share is quoted"),
    "rl_cohort_recency_cautious10": ("Fin_RL_CohortRecencyCautious10", "rl_cohort_recency_cautious10", "NEW 2026-11-07: as rl_cohort_recency_cautious, lending limited to 10% of capital in total and 2% of capital at any one APR until the first loan closes"),
    "rl_cohort_delayed_ucb": ("Fin_RL_DelayedUCB", "rl_cohort_delayed_ucb", "Pending-aware UCB over issue-time APRs; Q is mean realised rupee profit per closed loan, without principal normalization"),
    "rl_cohort_delayed_ucb_recency": ("Fin_RL_DelayedUCBRecency", "rl_cohort_delayed_ucb_recency", "Pending-aware UCB over issue-time APRs; Q is an EMA of realised rupee profit per closed loan, without principal normalization"),
    "rl_2state":   ("Fin_RL_2State",   "pure_rl_smooth",    "Separate Smooth RL with 2 states (profit / loss), own curves per state (RL_2STATE_* below)"),
    "rl_6state":   ("Fin_RL_6State",   "pure_rl_smooth",    "Separate Smooth RL with 6 states: profit / loss x average-utilisation band (RL_6STATE_* below)"),
    "thompson":    ("Fin_RL_Thompson", "thompson_contextual", "Contextual Thompson sampling (thompson_extras.py, --thompson)"),
}
# Compatibility candidates for the older Stage 1--4 runners. The current
# learner-selection study is Anchor / Fullmem / Hillfit / UtilCurve and is
# configured in utilbandit, not through STAGE1_SELECTED_RL. RecencyAccDown is
# archived after its completed regime experiment; its implementation and
# registry entry remain available for reproducing those historical results.
STAGE1_RL_LENDERS: tuple[str, ...] = ()
STAGE1_RL_LENDERS_RETIRED: tuple[str, ...] = (
    "smooth_rl",
    "discrete_rl",
    "rl_payoff",
    "ucb1",
    "linucb",
    "rl_50day",
    "rl_cohort_5day",
    "rl_cohort_mean_loan_return",
    "rl_cohort_mean_util3",
    "rl_cohort_mean_curve",
    "rl_cohort_recency_accdown",
    "rl_cohort_recency_cautious",
    "rl_cohort_recency_cautious20",
    "rl_cohort_recency_cautious10",
    "rl_cohort_recency_cautious10_def",
    "rl_cohort_delayed_ucb",
    "rl_cohort_delayed_ucb_recency",
    "rl_2state",
    "rl_6state",
    "thompson",
)
# CHANGED 2026-11-04 (was "rl_cohort_5day"): CohortMean is the best learner so far on the 1-seed, 9-cell checks (seed 789, 200 days;
# rule highest_positive except Cohort5): CohortMean +0.82%, recency with a 30-loan mean +0.57%, Cohort5 +0.44% (lowest_positive), DelayedUCB -0.23%, SimpleUtil +0.3%.
# One seed only: confirm on 10 and 30 seeds before using it in the manuscript. Stages 2-4 follow this setting.
import os as _os
# ADDED 2026-11-04: pre-trained Scorecard + GBM (shared models). A JSON written by a training run (SAVE) and read at the start of
# every later run (LOAD); see run_pretrain_scoring.ps1. Empty = every run starts from zero, as before. Environment variables
# SCORING_PRETRAINED_LOAD_JSON / SCORING_PRETRAINED_SAVE_JSON set them without editing this file.
SCORING_PRETRAINED_LOAD_JSON: str = _os.environ.get("SCORING_PRETRAINED_LOAD_JSON", "")
SCORING_PRETRAINED_SAVE_JSON: str = _os.environ.get("SCORING_PRETRAINED_SAVE_JSON", "")
# Which screeners start from the pre-trained prior when SCORING_PRETRAINED_LOAD_JSON is set (remove a name to start that one blank):
#   scorecard  weights, bias and input statistics            gbm         the training rows (trees are refitted on load)
#   bayes      Beta prior = BAYES_PRETRAINED_STRENGTH * (profitable, loss-making) share of the training evidence
#   ets        a wholesaler with no history starts at the mean ETS score of the training wholesalers (not 0.5)
#   profit_ema a wholesaler with no closed loans starts at the mean ProfitEMA score of the training wholesalers (not 0.5)
#   rate_q     the pooled RateQ bins start with the last RATE_SCREEN_Q_WINDOW loans of each bin from training
# Only population-level knowledge is carried over; no wholesaler's own score or loan history.
SCORING_PRIOR_SCREENERS: tuple[str, ...] = ("scorecard", "gbm", "bayes", "ets", "profit_ema", "rate_q")
BAYES_PRETRAINED_STRENGTH: float = 2.0     # weight of the pre-trained Bayes prior (2 = the same strength as the blank Beta(1,1))
LEGACY_STAGE1_SELECTED_RL: str = "rl_cohort_recency_accdown"
STAGE1_SELECTED_RL: str = _os.environ.get("STAGE1_SELECTED_RL_OVERRIDE") or "simple_util"
if STAGE1_SELECTED_RL in STAGE1_RL_LENDERS_RETIRED:
    raise SystemExit(
        f"STAGE1_SELECTED_RL={STAGE1_SELECTED_RL!r} is a legacy learner. "
        f"The compatibility runner accepts {STAGE1_RL_LENDERS}; archived learner code and "
        f"results are retained for reproducibility."
    )
if STAGE1_SELECTED_RL not in BASE_RATE_LENDERS:
    raise ValueError(
        f"STAGE1_SELECTED_RL must be an active policy in {tuple(BASE_RATE_LENDERS)}, "
        f"got {STAGE1_SELECTED_RL!r}"
    )
STAGE1_BASE_RATE_LENDERS: tuple[str, ...] = tuple(
    dict.fromkeys((STAGE1_SELECTED_RL, "simple_util"))
)

# Stage 3 carries the selected Stage 1 RL learner and all Stage 1 comparators
# forward under one common screening method.
STAGE3_SCREENING: str = _os.environ.get("STAGE3_SCREENING", "profit_ema")   # 2026-11-04: set the environment variable STAGE3_SCREENING=rl_rate to run Stage 3 with the RateQ screener on every lender (names end in _RateQ)
_STAGE3_SUFFIX: str = {"profit_ema": "ProfitEMA", "rl_rate": "RateQ"}.get(STAGE3_SCREENING, STAGE3_SCREENING)
_STAGE3_RL_NAME, _STAGE3_RL_STRATEGY, _ = BASE_RATE_LENDERS[STAGE1_SELECTED_RL]
_STAGE3_RL_INITIAL_APR = (
    9.0
    if STAGE1_SELECTED_RL == "step85"
    else COHORT5_INITIAL_APR
    if STAGE1_SELECTED_RL in ("rl_cohort_5day", "rl_cohort_mean_loan_return", "rl_cohort_mean_util3", "rl_cohort_mean_curve", "rl_cohort_recency_loan_return", "rl_cohort_recency_accdown", "rl_cohort_recency_cautious", "rl_cohort_recency_cautious20", "rl_cohort_recency_cautious10", "rl_cohort_recency_cautious10_def", "rl_cohort_delayed_ucb", "rl_cohort_delayed_ucb_recency")
    else RL50_INITIAL_APR if STAGE1_SELECTED_RL == "rl_50day" else APR_MIN
)
STAGE3_FINANCIERS: tuple[tuple[str, str, str, float], ...] = (
    (f"{_STAGE3_RL_NAME}_{_STAGE3_SUFFIX}", _STAGE3_RL_STRATEGY, STAGE3_SCREENING, _STAGE3_RL_INITIAL_APR),
    *tuple(
        (f"Fin_{rate:g}pct_{_STAGE3_SUFFIX}", f"fixed_{rate:g}", STAGE3_SCREENING, rate)
        for rate in STAGE1_FIXED_RATES
    ),
)
STAGE2_BASE_RATE: str = STAGE1_SELECTED_RL
STAGE2_APR_MAX: float = STAGE1_APR_MAX
# ADDED 2026-10-31: Stage 2 run settings that used to be command-line flags (a flag on the command line still overrides these).
STAGE2_FIXED_ACCEPTANCE: bool = True      # every wholesaler uses the fixed acceptance threshold (FIXED_ACCEPTANCE_THRESHOLD)
STAGE2_DIAG: bool = True                  # write the premium-distribution diagnostics
STAGE2_CAPITALS_M: tuple = (25, 50, 100) # Same capital grid as the Stage 1 regime experiment, in millions.
STAGE2_TYPE_MODEL: str = DEFAULT_BORROWER_TYPE_MODEL  # Backward-compatible alias.

# --- Smooth-RL state and curve options for Stage 1 (ADDED 2026-10-31) ---------
# What used to be command-line flags / environment variables. A flag or env var still overrides these.
#   RL_STATE: "none" (one Q per curve) | "util" (3 utilisation buckets) | "menu" | "profit" | "profit3"
#             (profit / loss / heavy loss) | "util6" (3 utilisation buckets x profit/loss[/heavy loss], fixed APR options)
RL_STATE: str = "none"
RL_CURVES: str = ""                    # LOW:HIGH pairs for the profit state, e.g. "3:30,6:30,9:30,12:30,15:30"; "" = default five curves
# profit3 / profit modes: curves used in the loss and heavy-loss states, and the heavy-loss cut (share of initial capital)
RL_LOSS_CURVES: str = "7:11,11:15"
RL_HEAVY_CURVES: str = "11:15,13:15"
RL_HEAVY_LOSS: float = 0.02
# util6 mode: groups separated by ';' = profit low/mid/high utilisation, then loss low/mid/high utilisation,
# then (only if RL_UTIL6_HEAVY_LIMIT > 0) heavy-loss low/mid/high. Each group = the APR options (%) of that state.
RL_UTIL6_ACTIONS: str = ("3,4,5,6,7,8,9;6,7,8,9,10,11,12;12,13,14,15,16,17,18;"
                         "18,19,20,21,22,23,24;18,19,20,21,22,23,24;24,25,26,27,28,29,30;"
                         "18,19,20,21,22;22,23,24,25,26;27,28,29,30")
RL_UTIL6_LOSS_LIMIT: float = 0.0       # loss state when cumulative profit / initial capital < -limit
RL_UTIL6_HEAVY_LIMIT: float = 0.02     # > 0 adds the 3 heavy-loss states (9 states); 0 = 6 states
RL_TIE_FIRST: bool = True              # equal Q-values -> pick the lowest APR option

# --- Separate 2-state lender "Fin_RL_2State" (ADDED 2026-10-31) -------------------------------------------
# Smooth RL whose state is profit (cumulative net profit >= 0) or loss (< 0). Each state has its own APR curves,
# written LOW:HIGH (APR = LOW + (HIGH-LOW) x utilisation). It runs NEXT TO Fin_RL_Smooth, which keeps RL_STATE above.
# Add "rl_2state" to STAGE1_BASE_RATE_LENDERS (or pass --rl-2state) to include it.
# RESTORED 2026-10-31: the best-tested curves (3 seeds: 1.06; 30 seeds: tied with SimpleUtil). The all-30% curves (3:30,6:30,9:30 / 15:30,18:30,21:30) lent too little.
RL_2STATE_PROFIT_CURVES: str = "3:15,6:18,9:24,12:30"
RL_2STATE_LOSS_CURVES: str = "12:30,15:30,18:30"
# ADDED 2026-10-31: Fin_RL_6State splits each state by the lender's AVERAGE utilisation over the last RL_6STATE_WINDOW days
# (bands cut at RL_6STATE_EDGES: <0.33, 0.33-0.67, >=0.67) -> 6 states. Curve groups are separated by ';':
# profit/low use, profit/mid, profit/high, loss/low, loss/mid, loss/high. A curve is LOW:HIGH[:POWER]:
# APR = LOW + (HIGH-LOW) x utilisation^POWER; POWER 2 = quadratic (stays low at moderate use, climbs steeply near full).
# This is the SEPARATE lender Fin_RL_6State (--rl-6state); Fin_RL_2State keeps the plain 2 states above.
RL_6STATE_WINDOW: int = 10
RL_6STATE_EDGES: tuple = (0.33, 0.67)
RL_6STATE_CURVES: str = ("3:30:1:1.0,6:30:1:1.0,9:30:1:1.0;3:30:1:0.8,6:30:1:0.8,9:30:1:0.8;3:30:1:0.6,6:30:1:0.6,9:30:1:0.6;"
                              "15:30:1:1.0,18:30:1:1.0,21:30:1:1.0;15:30:1:0.8,18:30:1:0.8,21:30:1:0.8;15:30:1:0.6,18:30:1:0.6,21:30:1:0.6")

# --- Default financier lineup -------------------------------------------------
# MOVED 2026-10-27: previously hardcoded inside run_exp.py (BASE_FINANCIERS,
# FINANCIER_NAMES, APR_STRATEGIES, WHOLESALER_POLICIES, PURE_RL_FINANCIERS,
# BASE_APRS all lived there). This is run_exp.py's own standalone default
# lineup -- the lender set used when run_exp.main() runs without a script
# overriding these globals first. A script that builds its own purpose-built
# lineup (e.g. run_stage1_base_rate.py's lineup()/configure(), which adds
# toggles for SimpleUtil/RuleUtil/UCB1/fixed-rate lenders via CLI flags) is
# deliberately defining its own experiment and is not meant to read this.
# Each tuple is (financier_name, apr_strategy, wholesaler_policy).
BASE_FINANCIERS: list[tuple[str, str, str]] = [
    ("Fin_RL_Borrower_RL", "pure_rl", "rl"),
    ("Fin_RL_Borrower_EGT", "pure_rl", "egt"),
    ("Fin_RL_None", "pure_rl", "none"),
    ("Fin_6pct", "fixed_6", "none"),
    ("fixed_10ct", "fixed_10", "none"),
    ("Fin_14pct", "fixed_14", "none"),
    ("Fin_20pct", "fixed_20", "none"),
]

# --- Fixed-acceptance rule ----------------------------------------------------
# DECISION 2026-10-25: the main design applies this threshold directly. It is
# not converted into a synthetic borrower/lender score.
# ADDED 2026-11-15 per chat (the 7,560-cell factorial sweep in exp_factorial\): read from the
# environment so a launcher can vary this without editing the file. The default is exactly the value
# the design had before, so a run that sets nothing behaves identically.
# The threshold is the share of the lot value a wholesaler will pay as interest, so it also caps the
# APR: max APR = threshold x 365 / tenor. It must stay below the wholesaler margin.
FIXED_ACCEPTANCE_THRESHOLD: float = float(__import__("os").environ.get("FIXED_ACCEPTANCE_THRESHOLD", "0.01"))


# --- APR menu allowed in each LOSS state (ADDED 2026-11-15 per chat: "let us fix the apr in these:
# below -0.2 apr should be 25 to 30, -0.2 to -0.1 20 to 30, 0 to -0.1 18 to 30") ----------------
# When the lender's trailing 30-day net profit ratio is negative, it may only quote the HIGH end of
# the ladder; the deeper the loss, the higher the floor. Keyed by the net-profit BIN INDEX of
# egt_apr_simulation.net_profit_bin (with the default NET_PROFIT_MIN_PCT=-0.2 and step 0.1):
#     0 -> below -0.2%      APR 25-30
#     1 -> -0.2% to -0.1%   APR 20-30
#     2 -> -0.1% to 0%      APR 18-30
# Every other bin (0% and above) keeps the full 3-30 menu. Both the UCB1 state machine
# (Financier.actions_for_state) and the ModelPick/LinUCB/bandit menu (_online_rate_menu) read this,
# so all eight online learners are restricted the same way. Override with
# NET_PROFIT_LOSS_APR_RANGES="0:25-30,1:20-30,2:18-30", or set it to "" to switch the rule off.
def _parse_loss_apr_ranges(raw: str) -> dict[int, tuple[float, float]]:
    out: dict[int, tuple[float, float]] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            key, span = part.split(":")
            lo, hi = span.split("-")
            out[int(key)] = (float(lo), float(hi))
        except ValueError:
            continue
    return out


NET_PROFIT_LOSS_APR_RANGES: dict[int, tuple[float, float]] = _parse_loss_apr_ranges(
    __import__("os").environ.get("NET_PROFIT_LOSS_APR_RANGES", "0:25-30,1:20-30,2:18-30")
)

# --- APR menu allowed in each UTILISATION bin while profit is NOT negative (ADDED 2026-11-15 per
# chat: "in 0-0.33 limit apr for positive profit make it 3-15 then 6-24 and 9-30") --------------
# Keyed by the utilisation bin of the UCB1 state (state[0]), the same 3 bins LinUCB and the bandits
# use for their continuous utilisation (0 = 0-33.3%, 1 = 33.3-66.7%, 2 = 66.7-100%):
#     0 -> APR 3-15      spare capital, quote cheap to win volume
#     1 -> APR 6-24
#     2 -> APR 9-30      capital-constrained, only the dear end
# This applies ONLY when the net-profit bin is 0% or above; a loss state uses
# NET_PROFIT_LOSS_APR_RANGES above instead, whatever the utilisation. Override with
# POSITIVE_UTIL_APR_RANGES="0:3-15,1:6-24,2:9-30", or "" to switch the rule off (full 3-30 menu).
POSITIVE_UTIL_APR_RANGES: dict[int, tuple[float, float]] = _parse_loss_apr_ranges(
    __import__("os").environ.get("POSITIVE_UTIL_APR_RANGES", "0:3-15,1:6-24,2:9-30")
)

# DECISION 2026-10-21 (restated 2026-10-23): fixed acceptance is THE ONLY
# acceptance design used anywhere in the manuscript -- not an optional extra
# that needs a --fixed-acceptance flag remembered on every run.
# REMOVED 2026-10-27: the old score-dependent acceptance rule (0.016 -
# 0.012*score) that this flag used to toggle has been deleted from
# egt_apr_simulation.Borrower.decide_accept_loan() entirely -- there is no
# longer a diagnostic fallback to switch to, so this flag is no longer read
# anywhere and is kept only so any script that still sets it does not error.
FIXED_ACCEPTANCE_ENABLED: bool = True

# --- Wholesaler population ---------------------------------------------------
# CONFIRMED 2026-10-27: 50 wholesalers is the current design value (the
# 2026-10-24 isolation test that temporarily reverted this to manuscript_2's
# 39 is over; this matches DEFAULT_SCENARIOS_TO_RUN's shock_profile_counts
# below, which all sum to 50).
# ADDED 2026-12-06 (user: show how the number of wholesalers influences the market): env WHOLESALER_COUNT_OVERRIDE sets the count; unset keeps 50 exactly.
def _env_wholesaler_count(default: int = 50) -> int:
    try:
        v = int(float(__import__("os").environ.get("WHOLESALER_COUNT_OVERRIDE", "")))
    except (ValueError, TypeError):
        return default
    return v if v > 0 else default


WHOLESALER_COUNT: int = _env_wholesaler_count()

# Default-shock-profile scenarios.
# REMOVED 2026-11-13: these dicts used to also carry "Design A"'s medium_shock_probability/
# medium_shock_range/high_shock_probability/high_shock_range -- the discrete-severity shock
# mechanism built into egt_apr_simulation.py/run_exp.py directly. Dropped because every active
# run passes --type-model, which installs "Design B" (type_default_extras.py): it reads only
# shock_profile_counts (for its headcount), assigns every wholesaler a default PROBABILITY off
# one continuous exponential curve (TYPE_PROBABILITY_CURVATURE), and gets its loss SEVERITY from
# the type-model spec string's own v_low/v_med/v_high, not from these fields. run_exp.py's call
# site now falls back to the simulator's own medium_shock_range/high_shock_range defaults via
# .get() if these keys are ever absent, so older/non-type-model runs still work unchanged; the
# Design A implementation itself is untouched in egt_apr_simulation.py/run_exp.py.
LEGACY_SCENARIOS_TO_RUN: list[dict] = [
    {
        "name": "low_default",
        "disable_defaults": False,
        "shock_profile_counts": {"none": 48, "medium": 1, "high": 1},
    },
    {
        "name": "medium_default",
        "disable_defaults": False,
        "shock_profile_counts": {"none": 47, "medium": 2, "high": 1},
    },
    {
        "name": "high_default",
        "disable_defaults": False,
        "shock_profile_counts": {"none": 45, "medium": 3, "high": 2},
    },
]

# Probability-only experiment profile. The ModelPick capital/shock grid uses
# this compatibility profile so the type model supplies all 50 wholesalers
# from the exponential probability curve without low/medium/high scenario
# profile assignments.
PROBABILITY_ONLY_SCENARIO: dict = {
    "name": "probability_only",
    "disable_defaults": False,
    "shock_profile_counts": {"none": WHOLESALER_COUNT},
}

# Current shared design: all active stage launchers use the single probability
# curve and vary capital/shock multiplier rather than named default scenarios.
DEFAULT_SCENARIOS_TO_RUN: list[dict] = [PROBABILITY_ONLY_SCENARIO]

# Robustness "unseen stress mix" scenario; its type-model probabilities are
# also unchanged when TYPE_SCALE_TO_TARGET=False.
ROBUSTNESS_UNSEEN_MIX_SCENARIO: dict = {
    "name": "unseen_mix",
    "disable_defaults": False,
    "shock_profile_counts": {"none": 40, "medium": 6, "high": 4},
}

# --- Upside margin branch (DISABLED by default, 2026-10-23) -----------------
# Real 30-day cardamom price moves are roughly symmetric in frequency (47%
# down / 49% up, cardamom_price_data_updated.xlsx) and the upside tail is
# actually LARGER in magnitude than the downside tail, so margin in this
# model only ever moving DOWN from the 2% baseline (never up) is a known
# asymmetry. DECISION 2026-10-23: rather than add an upside mechanism with
# numbers chosen to "look about the right size" (not derived from the real
# upside percentiles, and the kind of unreviewed invented-parameter choice a
# reviewer has already flagged on this project before), the asymmetry is
# documented as an explicit Limitations-section caveat in the manuscript
# instead, and this branch is left wired into egt_apr_simulation.py's
# Borrower/repayment_process but switched OFF (probability 0.0) so it has no
# effect on any current result. Re-enable only by deriving the range from
# the real upside percentiles with the same percentile-mapping method used
# for the downside shocks, not by re-guessing a number.
UP_SHOCK_PROBABILITY: float = 0.0
UP_SHOCK_RANGE: tuple[float, float] = (0.03, 0.06)


# Diagnostic CSV files lender_profit_by_wholesaler_<run>.csv and lender_profit_range_<run>.csv (profit of each lender on each
# wholesaler). Not used by any stage report; one file per run, so they pile up. False = do not write them (2026-11-03).
WRITE_LENDER_PROFIT_BY_WHOLESALER: bool = False


# Active RateQ Q is the share of loss-making loans among up to the latest
# RATE_SCREEN_Q_WINDOW closed loans in each wholesaler/premium grid.
RATE_SCREEN_Q_KIND: str = "loss_rate_window"
# "loss_rate_window" = loss-making loans / closed loans in the latest-N window.
# "loss_count_window" = number of loans with realised profit below zero in the latest-N window.
# "mean_raw_profit_window" = sum of raw realised profit / number of loans in the latest-N window.
# "cumulative_profit_window" = sum of raw realised profit from the latest N loans in the grid.
# "mean_profit_window" = mean profit ratio (profit / principal) of the latest N loans in the grid.
# "profit" = the earlier total profit / total principal of the last RATE_SCREEN_WINDOW (own) or RATE_SCREEN_POOL_WINDOW (pooled) loans.
RATE_SCREEN_Q_WINDOW: int = int(__import__("os").environ.get("RATE_SCREEN_Q_WINDOW", SCREENING_HISTORY_WINDOW))      # the common history window (100)
RATE_SCREEN_MAX_LOSS_PROB: float = 0.05
# Quote one grid above the highest premium grid that contains a loss-making
# loan. No recorded loss uses zero; a loss at the top grid remains capped at 10.
RATE_SCREEN_PICK: str = "above_highest_loss"

# ADDED 2026-11-04: how the RateQ premium follows from the chosen bin.
# "premium_action": the selected grid label is the quoted premium itself.
# "target_minus_base": the earlier rule, premium = bin - the lender's base APR.
RATE_SCREEN_PREMIUM_RULE: str = "premium_action"
RATE_SCREEN_PREMIUM_BIN_BASE: float = 2.0

# ADDED 2026-11-04 (Stage 2b search): with RATE_SCREEN_PICK="above_highest_loss" a premium grid counts as "has a loss" when its loss rate
# is ABOVE this threshold (0 = any loss at all, the earlier rule).  Environment override: RATE_SCREEN_LOSS_THRESHOLD.
RATE_SCREEN_LOSS_THRESHOLD: float = float(__import__("os").environ.get("RATE_SCREEN_LOSS_THRESHOLD", "0.0"))

# ADDED 2026-11-04 (Stage 2b search): RateQ exploration decay.  The chance of moving the premium one grid up or down starts at
# RATE_SCREEN_EPSILON and falls linearly to RATE_SCREEN_EPSILON_MIN over RATE_SCREEN_EPSILON_DECAY_LOANS closed loans of that wholesaler
# (all lenders' loans, as in its Q table).  0 = no decay: epsilon stays at RATE_SCREEN_EPSILON (the earlier behaviour).
RATE_SCREEN_EPSILON_MIN: float = float(__import__("os").environ.get("RATE_SCREEN_EPSILON_MIN", "0.01"))
RATE_SCREEN_EPSILON_DECAY_LOANS: int = int(__import__("os").environ.get("RATE_SCREEN_EPSILON_DECAY_LOANS", "0"))


# --- Stage 1c: sensitivity and convergence of the frozen learner (ADDED 2026-11-05) -----------------------------------------------
# EDIT THE VALUES HERE to change what stage1c_sensitivity.py tests.  Each factor changes ONE setting at a time; the baseline of a factor is the current
# value of that setting itself (printed by `python stage1c_sensitivity.py --dry-run`).  A tested value is applied in memory for one job only.
# "via": "cfg" = a design_config setting; "env" = an environment setting read by the simulator extras.  "part": "learner" = run as Stage 1 (the base-rate
# learner alone against SimpleUtil and the fixed rates); "screener" = run as Stage 3 (Recency RL + Premium-Q against SimpleUtil + Premium-Q).
SENSITIVITY_SEEDS_N: int = 5                       # seeds per condition: the first N of ROBUSTNESS_SEEDS
SENSITIVITY_FACTORS: dict = {
    "window":            {"setting": "COHORT5_RECENCY_WINDOW",         "values": [50, 200],      "via": "env", "part": "learner"},    # loans per APR
    "ladder_start":      {"setting": "COHORT5_LADDER_START_APR",      "values": [5.0, 25.0],    "via": "cfg", "part": "learner"},    # cold start
    "ladder_down_only":  {"setting": "COHORT5_LADDER_DOWN_ONLY",       "values": [True],         "via": "cfg", "part": "learner"},    # ADDED 2026-11-07: cautious cold start (down-only ladder, min loans, wait for first closed loan)
    "decision_interval": {"setting": "COHORT10_DECISION_INTERVAL_DAYS", "values": [1, 5],      "via": "cfg", "part": "learner"},    # days between base APRs
    "choice":            {"setting": "COHORT_RECENCY_CHOICE",         "values": ["best_q"],    "via": "cfg", "part": "learner"},    # choice rule
    "premq_window":      {"setting": "RATE_SCREEN_Q_WINDOW",          "values": [50, 200],      "via": "env", "part": "screener"},
    "premq_start":       {"setting": "RATE_SCREEN_DEFAULT_TARGET",    "values": [0.0, 10.0],    "via": "env", "part": "screener"},
    "premq_loss":        {"setting": "RATE_SCREEN_LOSS_THRESHOLD",    "values": [0.05, 0.10],   "via": "env", "part": "screener"},
}
# Convergence check of the frozen learner (part of Stage 1c): long runs, ONE cell, several cold starts.
CONVERGENCE_DAYS: list = [500, 1000]
CONVERGENCE_CELL: tuple = (100, "probability_only")  # (capital in millions, shared probability design)
CONVERGENCE_LADDER_STARTS: list = [5.0, 15.0, 25.0]
CONVERGENCE_SEEDS_N: int = 5


# --- Per-stage run settings (ADDED 2026-11-05): every stage launcher reads its seeds, days, capitals, scenarios and workers from here -------------
# EDIT HERE to change a stage; nothing is hard-coded in the launchers.  "seed_set" is the NAME of a seed tuple in this file.  Stages: 1a variant selection,
# 1b hyper-parameter search, 1c sensitivity and convergence, 1d best fixed rate per cell, 2 screening, 2b shared history, 3 combined policy, confirm = confirmatory
# runs of stages 2, 2b and 3 on new seeds, robust = environment robustness.  The Stage 1a winner is recorded in stage_layout.SELECTED_RL.
HYPERPARAM_SEEDS: tuple[int, ...] = (42, 123, 456, 777, 101)     # Stage 1b only: disjoint from HELD_OUT, ROBUSTNESS and CONFIRMATORY seeds
_ALL_STRESS = ["probability_only"]
STAGE_SETTINGS: dict = {
    "1a": {"seed_set": "HELD_OUT_SEEDS", "n_seeds": 30, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30,
           "variants": ["Recency RL", "Util3", "Curve", "DelayedUCB-Recency", "LadderOnly", "Thompson", "LinUCB", "LinUCB-all"]},
    "1b": {"seed_set": "HYPERPARAM_SEEDS", "n_seeds": 5, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30,   # CHANGED 2026-11-06: 1b tunes on all capitals and all stress levels (was high_default only)
           "search": {"step": [1, 2, 3], "eps": [0.04, 0.08, 0.16], "decay": [25, 50, 100]}},
    "1c": {"seed_set": "ROBUSTNESS_SEEDS", "n_seeds": SENSITIVITY_SEEDS_N, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30},
    "1e": {"seed_set": "STAGE1E_SEEDS", "n_seeds": 30, "days": 730, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30},   # placeholder: regime switching, script not built yet
    "1f": {"seed_set": "STAGE1F_SEEDS", "n_seeds": 1, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30,   # ADDED 2026-11-06: per cell, fixed lender at best rate -3 / best / +3 competes with Recency RL and SimpleUtil
           "offsets": [-3.0, 0.0, 3.0]},
    "1d": {"seed_set": "STAGE1D_SEEDS", "n_seeds": 3, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30,   # CHANGED 2026-11-06: Stage 1d = best FIXED rate per cell (coarse grid first); regime switching is dropped
           "rates": [3.0, 6.0, 9.0, 12.0, 15.0]},
    "2":  {"seed_set": "STAGE2_SEEDS", "n_seeds": 30, "days": 365, "capitals": [25, 50, 100], "scenarios": _ALL_STRESS, "workers": 30},
    "2b": {"seed_set": "STAGE2B_SEEDS", "n_seeds": 30, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30},   # CHANGED 2026-11-05: all capitals and all stress levels
    "2c": {"seed_set": "STAGE2C_SEEDS", "n_seeds": 5, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30,   # ADDED 2026-11-05: hyperparameter search of RateQ (Premium-Q)
           "search": {"grid": [1, 2], "decay": [0, 50, 150, 400], "eps": [0.05, 0.10, 0.20]}},
    "3":  {"seed_set": "STAGE3_SEEDS", "n_seeds": 30, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30},
    "confirm": {"seed_set": "CONFIRMATORY_SEEDS", "n_seeds": 30, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30,
                "stages": ["2", "2b", "3"]},
    "robust": {"seed_set": "ROBUST_ENV_SEEDS", "n_seeds": 30, "days": 365, "capitals": [50, 100, 200], "scenarios": _ALL_STRESS, "workers": 30},
}


# --- Environment robustness conditions (stage "robust"), ADDED 2026-11-05 -------------------------------------------------------------
# One factor at a time around the baseline; edit, add or remove entries here and run robust.py again (finished jobs are not repeated).
# Keys of a condition (all optional; missing = the design as it is):
#   mean_target (float)       scale the risk grid, shape unchanged, so the population mean default probability is this (capped at 1 per wholesaler)
#   p_min, p_max, curvature   shape of the risk grid (probability_grid in type_default_extras.py);  shock_free = wholesalers never hit
#   margin, tenor (a,b), timeout (a,b)   borrower margin, loan tenor in days, days between requests
#   up_prob, up_range (a,b)   favourable outcomes: probability per loan and size of the gain
#   needs_code (str)          needs simulator code that does not exist yet: robust.py lists it and skips it
ROBUST_CONDITIONS: dict = {
    "baseline": {},
    "level_1p0": {"mean_target": 0.010}, "level_2p3": {"mean_target": 0.023}, "level_9p3": {"mean_target": 0.093}, "level_15": {"mean_target": 0.15},
    "shape_equal": {"p_min": 0.0465, "p_max": 0.0465}, "shape_flat": {"p_max": 0.093, "curvature": 0.12}, "shape_mild": {"p_max": 0.15, "curvature": 2.67},
    "shape_medium": {"p_max": 0.30, "curvature": 6.86}, "shape_steep": {"p_max": 0.80, "curvature": 21.09},
    "shape_older": {"shock_free": 20, "p_min": 0.005, "p_max": 0.15, "curvature": 1e-6},
    "up_10pct": {"up_prob": 0.10, "up_range": (0.01, 0.03)}, "up_20pct": {"up_prob": 0.20, "up_range": (0.01, 0.03)},
    "tenor_short": {"tenor": (7, 21)}, "tenor_long": {"tenor": (30, 90)},
    "requests_slow": {"timeout": (2, 4)}, "requests_daily": {"timeout": (1, 1)},
    "margin_1": {"margin": 0.01}, "margin_3": {"margin": 0.03}, "margin_5": {"margin": 0.05}, "margin_10": {"margin": 0.10},
    "ltv_80": {"needs_code": "loan-to-value 80%"}, "ltv_60": {"needs_code": "loan-to-value 60%"},
    "risk_reshuffle": {"needs_code": "borrower risk reshuffled every ~60 days"},
}

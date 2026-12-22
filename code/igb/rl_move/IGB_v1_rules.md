# IGB_v1 rules (saved 2026-12-11)

IGB = Information-Gain Bound search. Code: `rl_move/igb_v1.py` (fixes every setting) on `rl_move/cb14.py` (on `cb11.py`).
Trained rate table: `rl_move/IGB_v1_rate_table.json`. Tests: `rl_move/test_cb14.py`.

## Bounds
- Start at 3 %. The utilisation read at 3 % (latest reading there) is the **reference**.
- **Upper bound**: a rate whose utilisation is more than **10 points** below the reference fails and is stored as a failed rate; the upper bound is the closest failed rate above the lower bound (30 % if none).
- **Lower bound**: any rate within the 10 points whose score (rate x utilisation) is **above the lower bound's** becomes the new lower bound (above or below the old one). Within the 10 points but not scoring higher: a failed rate.
- The lower bound (held rate) is re-read after a failed trial; if its utilisation falls more than 10 points it is dropped and the best-scoring remaining passed rate is held (3 % if none).
- Every rate tried is stored with its scores (`rate_scores.csv`, `search.json` `tried_rates`).
- Once upper - lower is **0.25 or less**, the held rate is kept (still re-read every block).

## Next rate
- A contextual bandit with 3 arms: below ((3 + L)/2), between ((L + U)/2), above ((U + 30)/2); reward = gap closed; 18 contexts (gap band x upper found/open x utilisation band).
- Trained on seeds 61001-61030 x 30/60/100M, no shock, 3 rounds, epsilon 0.2. The trained table picks **between** in every context, so in use IGB_v1 is a bisection of the bounds. Frozen (no learning, no exploration).

## Decisions
Every **5 days**.

## Breakeven floor
- Floor = breakeven estimate **+1** (BE+1), rounded up to 0.5, at least 3 %.
- **Floor fall (SRS rule)**: while utilisation is below 5 %, the floor's breakeven falls 0.5 for every 2 days (back up above the band; cleared after 30 new closed loans).
- While the floor is **above the lower bound**, IGB lends at the floor; those readings are not judged and the bounds are kept (a pending return to the held rate waits). When the floor falls below the lower bound IGB returns to its bounds.

## Results
| Test | IGB_v1 | Reference |
|---|---|---|
| Stage 1d robustness grid, 60 cells x SRS seeds 59301-59310 (paired with SRS u5m) | 46.58M per seed | SRS 48.94M (IGB_v1 - SRS -2.36M, sd 3.33, higher in 2/10 seeds, 283/600 runs); LUR 23.94M; best fixed per run 51.10M; 39 runs lose money |

Other variants on the same grid: no floor fall 46.87M; floor fall 0.2 with 2-day decisions 26.75M.
Known weakness: in the heaviest-loss cells (L3) IGB_v1 is behind SRS; in run n3t75lowL3_s59302 it still loses (-0.35M) with the floor fall.

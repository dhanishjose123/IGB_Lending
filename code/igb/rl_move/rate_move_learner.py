"""Rate-move Q-learner (added 2026-11-29). Separate from RateQ, GJC and GJS; changes none of them.

Every BLOCK days the learner holds one rate, then:
  state  = (utilisation level, utilisation change, score change), present block against the previous block
  action = a rate move from MOVES
  reward = mean score of the next block - mean score of the present block        (score of a day = rate x utilisation)
  update = Q(s,a) <- Q(s,a) + alpha * (reward + gamma * max Q(s',a') - Q(s,a))
This file holds no simulator code.
"""
from __future__ import annotations

import json
from pathlib import Path

MOVES = (-5.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
HOLD = MOVES.index(0.0)

# Fixed group limits: starting values, NOT tuned. A value exactly on a limit goes to the middle / flat group.
UTIL_LOW = 0.40
UTIL_HIGH = 0.75
UTIL_FLAT = 0.05      # utilisation change, as a fraction (0.05 = 5 percentage points)
SCORE_FLAT = 0.05     # score change, as a share of the previous score
RATE_LOW = 12.0       # only used with use_rate=True
RATE_HIGH = 21.0
EPS = 1e-9


def _level(value: float, low: float, high: float) -> str:
    if value < low - EPS:
        return "low"
    if value > high + EPS:
        return "high"
    return "middle"


def _change(value: float, flat: float) -> str:
    if value < -flat - EPS:
        return "down"
    if value > flat + EPS:
        return "up"
    return "flat"


def make_state(prev: dict, now: dict, use_rate: bool = False) -> str:
    """prev / now = blocks {"rate", "util", "score"}."""
    if abs(prev["score"]) > EPS:
        score_change = (now["score"] - prev["score"]) / abs(prev["score"])
    else:
        score_change = 1.0 if now["score"] > EPS else 0.0
    parts = [
        "util_" + _level(now["util"], UTIL_LOW, UTIL_HIGH),
        "utilchg_" + _change(now["util"] - prev["util"], UTIL_FLAT),
        "scorechg_" + _change(score_change, SCORE_FLAT),
    ]
    if use_rate:
        parts.append("rate_" + _level(now["rate"], RATE_LOW, RATE_HIGH))
    return "|".join(parts)


def allowed_moves(rate: float, apr_min: float, apr_max: float) -> list[int]:
    """A move past the APR limits is blocked, so the recorded move is always the move that happened."""
    return [i for i, m in enumerate(MOVES) if apr_min - EPS <= rate + m <= apr_max + EPS]


class QTable:
    def __init__(self, config: dict):
        self.config = dict(config)
        self.q: dict[str, list[float]] = {}
        self.n: dict[str, list[int]] = {}
        self.episodes_done = 0

    def row(self, state: str) -> tuple[list[float], list[int]]:
        if state not in self.q:
            self.q[state] = [0.0] * len(MOVES)
            self.n[state] = [0] * len(MOVES)
        return self.q[state], self.n[state]

    def choose(self, state: str, allowed: list[int], epsilon: float, rng, training: bool) -> tuple[int, str]:
        """Returns (move index, how it was chosen)."""
        q, n = self.row(state)
        nearby = lambda ids: rng.choices(ids, weights=[1.0 / (1.0 + abs(MOVES[i])) for i in ids])[0]
        if training:
            if rng.random() < epsilon:
                return nearby(allowed), "explore"
            best = max(q[i] for i in allowed)
            return nearby([i for i in allowed if q[i] >= best - EPS]), "best"
        # frozen test: only moves that were really tried count (an untried 0 means unknown); nothing tried = hold
        tried = [i for i in allowed if n[i] > 0]
        if not tried:
            return HOLD, "hold_unknown_state"
        return max(tried, key=lambda i: (q[i], -abs(MOVES[i]))), "best"

    def update(self, state: str, move: int, reward: float, next_state: str, next_allowed: list[int],
               alpha: float, gamma: float) -> tuple[float, float]:
        q, n = self.row(state)
        next_q, _ = self.row(next_state)
        before = q[move]
        q[move] = before + alpha * (reward + gamma * max(next_q[i] for i in next_allowed) - before)
        n[move] += 1
        return before, q[move]

    def save(self, path: Path) -> None:
        payload = {"config": self.config, "moves": list(MOVES), "episodes_done": self.episodes_done, "q": self.q, "n": self.n}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, config: dict) -> "QTable":
        table = cls(config)
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["config"] != config or payload["moves"] != list(MOVES):
                raise SystemExit(f"{path} was trained with other settings:\n  saved: {payload['config']}\n  now:   {config}\n"
                                 "Use a new --name for a new setting.")
            table.q, table.n, table.episodes_done = payload["q"], payload["n"], int(payload["episodes_done"])
        return table

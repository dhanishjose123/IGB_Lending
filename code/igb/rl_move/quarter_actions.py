"""Opt-in thirteen-action table migration; preserve legacy action values by move."""
import copy
from rate_move_learner import MOVES

QUARTER_MOVES=tuple(sorted((*MOVES,-.25,.25)))


def expand(payload):
    if payload["moves"]!=list(MOVES): raise ValueError("Expected legacy eleven-action source")
    result=copy.deepcopy(payload)
    result["moves"]=list(QUARTER_MOVES)
    result["config"]["action_moves"]=list(QUARTER_MOVES)
    result["config"]["action_sign_restrictions"]=False
    result["config"]["action_expansion"]="legacy values and visits retained; +/-0.25 initial_q, zero visits"
    for state in payload["q"]:
        result["q"][state]=[payload["q"][state][MOVES.index(m)] if m in MOVES else payload["config"].get("initial_q",-.01) for m in QUARTER_MOVES]
        result["n"][state]=[payload["n"][state][MOVES.index(m)] if m in MOVES else 0 for m in QUARTER_MOVES]
    return result

"""Map a teacher's APR target to the student's existing jump action set.

This prepares the next experiment; it does not launch or change any run.
The student stays on a 0.5-point grid and executes only existing MOVES.
"""
from decimal import Decimal, ROUND_HALF_DOWN
import hashlib
import json
from math import isfinite
from pathlib import Path

from rate_move_learner import MOVES, allowed_moves

SIGN_LIMITED_FINAL_Q = Path(__file__).resolve().parent / "results/trend_c10_sign_limited_base4_8_12_16_20/q_table.json"
STUDENT_START_Q = Path(__file__).resolve().parent / "results/trend4_c10_offline_ta_round05_unrestricted/q_table.json"


def load_student_start(source=STUDENT_START_Q,expected_moves=None):
    """Load an independent copy of the latest completed student's table.

    No fallback to an initial table or live checkpoint. The future runner must
    branch these Q-values/visit counts and keep its output separate from source.
    """
    source = Path(source).resolve()
    if source.name != "q_table.json":
        raise ValueError("Use the completed run's q_table.json, not a live checkpoint")
    if not source.is_file():
        raise FileNotFoundError(f"Final Q-table not available yet: {source}; finish the source run first")
    data = source.read_bytes()
    payload = json.loads(data)
    moves = tuple(MOVES if expected_moves is None else expected_moves)
    if payload["moves"] != list(moves) or payload["config"].get("state") not in ("trend","trend4"):
        raise ValueError("The student requires the expected action set and trend states")
    if set(payload["q"]) != set(payload["n"]):
        raise ValueError("Source Q and visit states differ")
    for state, row in payload["q"].items():
        counts = payload["n"][state]
        if len(row) != len(moves) or len(counts) != len(moves):
            raise ValueError(f"Wrong source row length for {state}")
        if any(not isfinite(value) for value in row) or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError(f"Invalid source Q/visits for {state}")
    payload["warm_start"] = dict(source_q_table=str(source),source_sha256=hashlib.sha256(data).hexdigest(),
                                 source_episodes=payload["episodes_done"])
    return payload


def select_teacher_jump(student_rate, teacher_rate, apr_min=3.0, apr_max=30.0):
    """Return the nearest permitted one-step action and its audit metadata.

    Round the teacher's target to 0.5 points (exact ties go lower), then select
    the existing jump that gets closest to it. Ties favour the smaller move.
    An unchanged target can require several separately observed student moves.
    This teacher-guided policy uses APR legality, not the earlier sign mask.
    """
    student, teacher = float(student_rate), float(teacher_rate)
    if not all(isfinite(v) for v in (student,teacher,apr_min,apr_max)):
        raise ValueError("APR values must be finite")
    if apr_min > apr_max or not apr_min <= student <= apr_max:
        raise ValueError("Student APR must be within valid APR bounds")
    step = Decimal("0.5")
    if Decimal(str(student))/step != (Decimal(str(student))/step).to_integral_value():
        raise ValueError("Student must start on the 0.5-point APR grid")
    bounded = min(apr_max,max(apr_min,teacher))
    target = float((Decimal(str(bounded))/step).to_integral_value(rounding=ROUND_HALF_DOWN)*step)
    target = min(apr_max,max(apr_min,target))
    candidates = allowed_moves(student,apr_min,apr_max)
    if not candidates:
        raise ValueError("No existing student action is APR-legal")
    index = min(candidates,key=lambda i:(abs(student+MOVES[i]-target),abs(MOVES[i]),MOVES[i]))
    actual = student+MOVES[index]
    return dict(move_index=index,move=MOVES[index],student_before=student,
                teacher_target=teacher,rounded_target=target,student_after=actual,
                target_reached=abs(actual-target)<1e-9,tracking_error=actual-teacher)

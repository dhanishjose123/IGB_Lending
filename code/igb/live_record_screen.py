"""Live Scorecard screening from the wholesaler's record, with weekly retraining and federation (user 2026-12-16, Part A).

Installed by run_stage2_u5o.py only when env LIVE_LOG is set. With LIVE_SCREEN unset it only records the loans.

LIVE_SCREEN = own | federated | pooled    (lenders with the scorecard_online screener)
  record     the wholesaler's loans with EVERY lender closed in the last LIVE_HALF_LIFE days (28), each weighted
             0.5 ** (age / half-life): money lost / lent, profit / lent, log(1 + number of loans)
  empty      the riskiest values this lender has seen (highest money lost, lowest profit, no loans); before it has seen
             any record, the pre-trained average
  model      starts from the pre-trained Scorecard; every 7 days retrained on the lender's own closed loans, recent ones
             weighted more (same half-life), held to its current weights with strength LIVE_PENALTY (0.1)
  federated  the lenders' weights are then averaged (weighted by summed loan weights) and all continue from the average
  pooled     one model trained on every lender's loans (upper limit)
The premium follows the Stage 2 rule: 10 x predicted default probability (screening_mapping_extras).
LIVE_LOG: one row per loan issued, written when the run ends.
LIVE_LOAD / LIVE_SAVE: each lender's weights are carried from one cell's run into the next, so a
lender does not train from fresh. The loan records and riskiest-seen values start empty in every run: carrying the values
would give every wholesaler about the top premium at the start of a cell.
"""
import atexit, json, math, os
from pathlib import Path

import numpy as np

import egt_apr_simulation as sim
import extra_scoring
from wholesaler_record_test import fit

ROOT = Path(__file__).resolve().parent
MODE = os.environ.get("LIVE_SCREEN", "")
HALF = float(os.environ.get("LIVE_HALF_LIFE", "28"))
LAM = float(os.environ.get("LIVE_PENALTY", "0.1"))
STEP = 7
ENV = None                       # the simulation clock, set by the runner's hook

_sc = json.loads((ROOT / "stage_results" / "scorecard_pretrained_u5m.json").read_text())["scorecard"]
START = np.array(_sc["weights"] + [_sc["bias"]], dtype=float)
MEAN = np.array(_sc["mean"], dtype=float)
SD = np.sqrt(np.array(_sc["m2"], dtype=float) / (_sc["count"] - 1))

_lenders, _weights, _worst, _issued = {}, {}, {}, []
_loaded = {}
_next = STEP


def _today() -> int:
    if ENV is None:
        raise RuntimeError("live_record_screen: the simulation clock was not set")
    return int(ENV.now)


def _z(raw) -> np.ndarray:
    return np.clip((np.asarray(raw, dtype=float) - MEAN) / SD, -5, 5)


def record(borrower, day):
    """(features, None if the record is empty) from every lender's loans closed in the last HALF days before `day`."""
    lent = lost = earned = 0.0
    n = 0
    for loan in borrower.loans:
        if not loan.closed or loan.closed_day is None or not day - HALF <= loan.closed_day < day:
            continue
        v = 0.5 ** ((day - loan.closed_day) / HALF)
        lent += v * loan.principal
        lost += v * (max(0.0, loan.principal - loan.total_principal_paid) if loan.is_default else 0.0)
        earned += v * (loan.total_interest_paid + loan.total_penalty_paid)
        n += 1
    if not n:
        return None
    return _z([lost / lent, (earned - lost) / lent, math.log1p(n)])


def _retrain(day):
    rows = {}
    for name, fin in _lenders.items():
        closed = [x for x in fin.loans if x.closed and x.closed_day is not None and x.closed_day < day and getattr(x, "_live_x", None) is not None]
        if closed:
            rows[name] = (np.array([np.r_[x._live_x, 1.0] for x in closed]),
                          np.array([float(bool(x.is_default)) for x in closed]),
                          np.array([0.5 ** ((day - x.closed_day) / HALF) for x in closed]))
    if not rows:
        return
    if MODE == "pooled":
        X, y, v = (np.concatenate([r[i] for r in rows.values()]) for i in range(3))
        w = fit(X, y, next(iter(_weights.values())), LAM, v)
        for name in _weights:
            _weights[name] = w
        return
    total = {}
    for name, (X, y, v) in rows.items():
        _weights[name] = fit(X, y, _weights[name], LAM, v)
        total[name] = v.sum()
    if MODE == "federated":
        avg = np.average([_weights[n] for n in total], axis=0, weights=list(total.values()))
        for name in _weights:
            _weights[name] = avg


def _register(fin):
    if fin.name not in _lenders:
        _lenders[fin.name] = fin
        if fin.name in _loaded:
            _weights[fin.name] = np.array(_loaded[fin.name]["weights"], dtype=float)
        else:
            _weights[fin.name] = next(iter(_weights.values())).copy() if MODE == "pooled" and _weights else START.copy()


def probability(fin, borrower) -> float:
    global _next
    day = _today()
    _register(fin)
    if day >= _next:
        _retrain(day)
        _next = (day // STEP + 1) * STEP
    x = record(borrower, day)
    if x is None:
        none = _z([0.0, 0.0, 0.0])[2]
        worst = _worst.get(fin.name)
        x = np.array([worst[0], worst[1], none]) if worst else np.zeros(3)
    else:
        lost, profit = _worst.get(fin.name, (-np.inf, np.inf))
        _worst[fin.name] = (max(lost, x[0]), min(profit, x[1]))
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(np.r_[x, 1.0] @ _weights[fin.name]))))))


def score(fin, borrower) -> float:
    return 1.0 - probability(fin, borrower)


def _write():
    path = Path(os.environ["LIVE_LOG"])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("lender,borrower,start_day,close_day,principal,apr,premium,pd,closed,is_default,lost,earned\n")
        for fin, loan, pd_hat in _issued:
            lost = max(0.0, loan.principal - loan.total_principal_paid) if loan.closed and loan.is_default else 0.0
            fh.write(f"{fin},{loan.borrower.name},{loan.start_day},{loan.closed_day if loan.closed else ''},{loan.principal:.2f},"
                     f"{loan.apr:.6f},{loan.risk_premium_at_issue},{'' if pd_hat is None else f'{pd_hat:.8f}'},{int(loan.closed)},"
                     f"{int(bool(loan.closed and loan.is_default))},{lost:.2f},{loan.total_interest_paid + loan.total_penalty_paid:.2f}\n")


def _save():
    state = {n: {"weights": [float(v) for v in w], "worst": [float(v) for v in _worst[n]] if n in _worst else None}
             for n, w in _weights.items()}
    Path(os.environ["LIVE_SAVE"]).write_text(json.dumps(state), encoding="utf-8")


def install():
    if os.environ.get("LIVE_LOAD"):
        _loaded.update(json.loads(Path(os.environ["LIVE_LOAD"]).read_text(encoding="utf-8")))
    if os.environ.get("LIVE_SAVE"):
        atexit.register(_save)
    if MODE:
        if MODE not in ("own", "federated", "pooled"):
            raise SystemExit(f"LIVE_SCREEN={MODE!r} is not own, federated or pooled")
        extra_scoring._SCORERS["scorecard_online"] = score
    original_issue_loan = sim.Financier.issue_loan

    def issue_loan(self, borrower, request, start_day):
        pd_hat = x = None
        if MODE and self.wholesaler_policy == "scorecard_online":
            _register(self)
            pd_hat = probability(self, borrower)
            x = record(borrower, _today())
        loan = original_issue_loan(self, borrower, request, start_day)
        if loan is not None:
            loan._live_x = x
            _issued.append((self.name, loan, pd_hat))
        return loan

    sim.Financier.issue_loan = issue_loan
    atexit.register(_write)

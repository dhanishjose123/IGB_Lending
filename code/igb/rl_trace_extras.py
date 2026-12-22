"""Q-table trace for the Smooth RL lender (off unless install() is called; add it with --trace-q).

Writes one CSV row for every quote and every Q update of the traced lender(s):
  event  quote     the lender chose a curve and quoted an APR (before any outcome is known)
         issue     its quote won: the loan was issued, projected-reward update at issue
         close     the loan closed: realised-reward update (interest + penalty - default loss)
         lost_bid  its quote lost on price to another lender (reward 0)
         other     any other update (borrower declined, capital short...), reward 0
  columns: pid (process of the simulation) and run (counter inside that process), day, lender, event, curve,
           utilisation, apr, epsilon, reward, q_before_*, q_after_*, visits_*, principal, borrower, default
Nothing about the simulation changes: the tracer only reads. Without install() nothing happens.
"""
from __future__ import annotations
import csv
import inspect
import os

import egt_apr_simulation as sim

PREFIX = "Fin_RL_Smooth"
MAXQ = 42
_S = {"file": None, "writer": None, "run": 0, "last_day": -1, "orig": {}, "rfile": None, "rwriter": None, "cur": None, "req_id": 0}


def _qvec(fin):
    q = getattr(fin, "pure_rl_smooth_q", {}) or {}
    return [q.get(i) for i in range(MAXQ)]


def _nvec(fin):
    n = getattr(fin, "pure_rl_smooth_visit_counts", {}) or {}
    return [n.get(i, 0) for i in range(MAXQ)]


def _row(**kw):
    kw["pid"] = os.getpid()
    _S["writer"].writerow(kw)
    _S["file"].flush()


def install(path: str) -> None:
    if _S["orig"]:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "w", newline="")
    cols = (["pid", "run", "req", "amount", "day", "lender", "event", "curve", "utilisation", "apr", "epsilon", "reward", "principal", "borrower", "default"]
            + [f"q_before_{i}" for i in range(MAXQ)] + [f"q_after_{i}" for i in range(MAXQ)] + [f"visits_{i}" for i in range(MAXQ)])
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    _S.update(file=f, writer=w)
    rpath = os.path.splitext(path)[0] + "_requests.csv"
    rf = open(rpath, "w", newline="")
    rw = csv.DictWriter(rf, fieldnames=["pid", "run", "req", "day", "borrower", "amount", "n_quotes", "best_apr", "winner",
                                        "traced_quote", "traced_won", "all_quotes"])
    rw.writeheader()
    _S.update(rfile=rf, rwriter=rw)
    _S["orig"]["choose"] = sim.Financier.choose_pure_rl_smooth_curve
    _S["orig"]["update"] = sim.Financier.update_pure_rl_smooth_q_value
    _S["orig"]["quote"] = sim.Financier.quote_apr_for_borrower
    _S["orig"]["issue"] = sim.Financier.issue_loan

    def traced(fin) -> bool:
        return str(getattr(fin, "name", "")).startswith(PREFIX)

    def _tick(day):
        if day is not None and day < _S["last_day"]:
            _S["run"] += 1
            _S["req_id"] = 0
            _S["cur"] = None
        if _S["run"] == 0:
            _S["run"] = 1
        if day is not None:
            _S["last_day"] = day

    def _finalize():
        c = _S["cur"]
        if c is None:
            return
        qs = c["quotes"]
        elig = [v[0] for v in qs.values() if not v[1]]
        tq = next((v[0] for k, v in qs.items() if k.startswith(PREFIX)), None)
        _S["rwriter"].writerow(dict(
            pid=os.getpid(), run=c["run"], req=c["id"], day=c["day"], borrower=c["borrower"], amount=round(c["amount"], 0),
            n_quotes=len(elig), best_apr=None if not elig else round(min(elig), 3), winner=c["winner"] or "none",
            traced_quote=None if tq is None else round(tq, 3), traced_won=int(bool(c["winner"] and c["winner"].startswith(PREFIX))),
            all_quotes="; ".join(f"{k}={v[0]:.2f}{'(rejected)' if v[1] else ''}" for k, v in qs.items())))
        _S["rfile"].flush()
        _S["cur"] = None

    def quote(self, borrower, lot_amount):
        out = _S["orig"]["quote"](self, borrower, lot_amount)
        c = _S["cur"]
        bname = getattr(borrower, "name", None)
        if c is None or self.name in c["quotes"] or c["borrower"] != bname or c["amount"] != lot_amount:
            _finalize()
            _S["req_id"] += 1
            c = _S["cur"] = dict(id=_S["req_id"], run=_S["run"] or 1, day=_S["last_day"], borrower=bname, amount=float(lot_amount),
                                 quotes={}, winner=None)
        c["quotes"][self.name] = (float(out[0]), bool(out[1].get("reject")))
        return out

    def issue_loan(self, *args, **kwargs):
        loan = _S["orig"]["issue"](self, *args, **kwargs)
        c = _S["cur"]
        if c is not None and loan is not None:
            c["winner"] = self.name
            loan._req = c["id"]
        return loan

    def choose(self, current_day):
        out = _S["orig"]["choose"](self, current_day)
        if traced(self):
            _tick(current_day)
            u = float(getattr(self, "utilization", 0.0))
            try:
                apr = self.apr_from_smooth_curve(out, u)
            except Exception:
                apr = None
            try:
                eps = self.effective_apr_epsilon(current_day)
            except Exception:
                eps = None
            q = _qvec(self)
            c = _S["cur"]
            _row(run=_S["run"], req=(_S["req_id"] + 1), amount=None, day=current_day, lender=self.name, event="quote", curve=out, utilisation=round(u, 4),
                 apr=None if apr is None else round(apr, 3), epsilon=None if eps is None else round(eps, 4),
                 **{f"q_before_{i}": q[i] for i in range(MAXQ)}, **{f"q_after_{i}": q[i] for i in range(MAXQ)},
                 **{f"visits_{i}": v for i, v in enumerate(_nvec(self))})
        return out

    def update(self, curve_idx, reward, **kwargs):
        if not traced(self):
            return _S["orig"]["update"](self, curve_idx, reward, **kwargs)
        before = _qvec(self)
        fr = inspect.currentframe().f_back
        names = fr.f_code.co_name
        loc = fr.f_locals
        phase = kwargs.get("reward_phase")
        loan = loc.get("loan")
        if phase == "close":
            event = "close"
        elif names == "issue_loan":
            event = "issue"
        elif "loser" in loc:
            event = "lost_bid"
        else:
            event = "other"
        res = _S["orig"]["update"](self, curve_idx, reward, **kwargs)
        after = _qvec(self)
        day = kwargs.get("current_day")
        _tick(day)
        c = _S["cur"]
        rid = getattr(loan, "_req", None) if loan is not None else (None if c is None else c["id"])
        amt = float(getattr(loan, "principal", 0.0)) if loan is not None else (None if c is None else c["amount"])
        _row(run=_S["run"], req=rid, amount=None if amt is None else round(amt, 0), day=day, lender=self.name, event=event, curve=curve_idx,
             utilisation=round(float(getattr(self, "utilization", 0.0)), 4), reward=None if reward is None else round(float(reward), 6),
             principal=None if loan is None else round(float(getattr(loan, "principal", 0.0)), 0),
             borrower=None if loan is None else getattr(getattr(loan, "borrower", None), "name", None),
             default=None if (loan is None or event != "close") else int(bool(getattr(loan, "is_default", False))),
             **{f"q_before_{i}": before[i] for i in range(MAXQ)}, **{f"q_after_{i}": after[i] for i in range(MAXQ)},
             **{f"visits_{i}": v for i, v in enumerate(_nvec(self))})
        return res

    sim.Financier.quote_apr_for_borrower = quote
    sim.Financier.issue_loan = issue_loan
    sim.Financier.choose_pure_rl_smooth_curve = choose
    sim.Financier.update_pure_rl_smooth_q_value = update

"""Breakeven premium screener (user, 2026-12-12): policy name "wholesaler_breakeven_cb".

"Wholesaler" = the borrower.  The lender finds the profitability of each wholesaler from the ledger (all of that wholesaler's
closed loans, equal weight; the lender's own loans by default, every lender's with WBCB_POOL=all) and turns it into the
wholesaler's breakeven BE_b (the UTS formula, borrower_breakeven.estimate).  The premium quoted to the wholesaler is

    premium = clip(BE_b + offset - base_rate, WBCB_MIN_PREMIUM, 10)

DEFAULT (user 2026-12-12, no bandit): offset 0 and WBCB_MIN_PREMIUM 0, so premium = 0 if the base rate is at or above the
wholesaler's breakeven, else the premium that lifts the quote to the breakeven, at most 10 points.
Plain mode (default, WBCB_BANDIT=0): offset = WBCB_OFFSET (default 0), no learning.

Contextual bandit (WBCB_BANDIT=1, user 2026-12-12):
  * arms = offsets from the breakeven: -5 -4 -3 -2 -1 +1 +2 +3 +4 +5 (WBCB_OFFSETS);
  * a decision for EACH wholesaler every average-tenor period h (h = the wholesaler's average loan length from the ledger,
    WBCB_TENOR_DEFAULT = 30 days until known); the chosen offset is held for the whole period;
  * context at the decision = how the wholesaler's profitability CHANGED: profit per unit principal of its loans closed in the
    period that just ended (day-h, day] minus that of the period before (day-2h, day-h], in % of principal:
        0 unknown (either period has no closed loan), 1 big fall (below -WBCB_CHG_BIG), 2 fall (-BIG to -SMALL),
        3 flat (within +-SMALL), 4 rise (SMALL to BIG), 5 big rise (above BIG);   defaults BIG = 1, SMALL = 0.2;
  * reward of a loan = annualised profit per unit principal (premium_linucb.annualised_reward, clipped to [-1, 1]), stored
    against the (context, offset) it was issued under when it closes (plain average), also after its period has ended;
  * choice: any offset not yet tried in the context first (so every BE type gets tried), then epsilon-greedy on the stored
    averages (WBCB_EPS, default 0.1).  One table is learned across all wholesalers.
A wholesaler with no closed loan (BE_b unknown) is quoted WBCB_START (default 5, the initial premium) and nothing is learned; a wholesaler whose closed
loans all lost gets the maximum premium (no learning).  Declined requests are never used.

Environment variables:
    WBCB_BANDIT       1 = bandit; default 0 = plain premium BE + WBCB_OFFSET - base, no learning
    WBCB_OFFSET       fixed offset of the plain premium, default 0
    WBCB_OFFSETS      bandit arms, default -5,-4,-3,-2,-1,1,2,3,4,5
    WBCB_CHG_BIG, WBCB_CHG_SMALL   thresholds of the profitability-change bands (% of principal), default 1 and 0.2
    WBCB_TENOR_DEFAULT   period length before the wholesaler's average tenor is known, default 30
    WBCB_EPS          exploration rate once every offset has been tried in the context, default 0.1
    WBCB_MIN_PREMIUM  lowest premium, default 0 (user 2026-12-12: no negative premium; the premium is 0 when the base rate is at or
                      above the breakeven, else BE - base up to 10 points); -30 allows discounts below the base rate
    WBCB_START        initial premium while BE_b is unknown (wholesaler with no closed loan in the ledger), default 5 (user
                      2026-12-12: "let us start with initial premium 5"); 0 = lend at the base rate until there is history
    WBCB_START_LOANS  closed loans of the wholesaler before BE_b is used, default 0 (no minimum)
    WBCB_WINDOW       "all" (default: total profitability = every closed loan, equal weight), "tenor" or "decay"
    WBCB_POOL         "own" (default: the lender's own loans to the wholesaler) or "all" (every lender's loans)
    WBCB_TABLE        JSON path: the table is loaded from it at start (if present) and saved every 50 updates and at exit
    WBCB_FROZEN       1 = greedy, no exploration, no updates (evaluation with a trained table)
"""
from __future__ import annotations

import atexit
import json
import os
import random

CTX_NAMES = ("unknown", "big fall", "fall", "flat", "rise", "big rise")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def min_premium() -> float:
    """Lowest premium (negative = a discount when the wholesaler's breakeven is below the base rate)."""
    return _env_float("WBCB_MIN_PREMIUM", 0.0)


def max_premium(default: float) -> float:
    """Highest premium (points). WBCB_MAX_PREMIUM unset = the market's own limit (10); added 2026-12-16 (user): it may go higher.
    The quoted APR still stays within the market's APR limit (30 %)."""
    return _env_float("WBCB_MAX_PREMIUM", default)


def default_offsets() -> tuple[float, ...]:
    raw = os.environ.get("WBCB_OFFSETS", "-5,-4,-3,-2,-1,1,2,3,4,5")
    return tuple(float(x) for x in raw.split(",") if x.strip())


def ledger_loans(borrower, lender) -> list:
    """The wholesaler's loans in the ledger: this lender's own (default) or every lender's (WBCB_POOL=all)."""
    loans = borrower.loans
    if os.environ.get("WBCB_POOL", "own").strip().lower() != "all":
        loans = [loan for loan in loans if getattr(loan, "financier", None) is lender]
    return loans


def consented(borrower) -> bool:
    """Whether the wholesaler lets lenders read its record.  Every wholesaler does, unless it is named in
    WBCB_NO_CONSENT (comma-separated names) or has the attribute consent = False."""
    refused = {x.strip() for x in os.environ.get("WBCB_NO_CONSENT", "").split(",") if x.strip()}
    return getattr(borrower, "consent", True) and getattr(borrower, "name", None) not in refused


def own_estimate(borrower, lender, day) -> dict:
    """Breakeven of this wholesaler from the ledger (cached per day and loan count)."""
    import borrower_breakeven as _bb
    loans = ledger_loans(borrower, lender)
    window = os.environ.get("WBCB_WINDOW", "all").strip().lower()
    key = (day, id(lender), os.environ.get("WBCB_POOL", "own"), len(loans), sum(1 for loan in loans if loan.closed), window,
           os.environ.get("SCR_BE_MIN", ""))
    cache = borrower.__dict__.setdefault("_wbcb_cache", {})
    if key not in cache:
        if len(cache) > 64:
            cache.clear()
        cache[key] = _bb.estimate(loans, day, window=window)
    return cache[key]


def period_profit(loans, lo: float, hi: float):
    """Profit per unit principal, in %, of the loans closed in (lo, hi] (principal-weighted); None when none closed."""
    import borrower_breakeven as _bb
    num = den = 0.0
    for loan in loans:
        if loan.closed and loan.closed_day is not None and lo < float(loan.closed_day) <= hi and float(loan.principal) > 0:
            num += _bb.profitability(loan) * float(loan.principal)
            den += float(loan.principal)
    return None if den <= 0 else 100.0 * num / den


def change_band(change) -> int:
    """0 unknown, 1 big fall, 2 fall, 3 flat, 4 rise, 5 big rise (change in profit per principal, % points)."""
    if change is None:
        return 0
    big, small = _env_float("WBCB_CHG_BIG", 1.0), _env_float("WBCB_CHG_SMALL", 0.2)
    if change < -big:
        return 1
    if change < -small:
        return 2
    if change <= small:
        return 3
    return 4 if change <= big else 5


_LIVE: list = []


def _save_all():
    for b in _LIVE:
        try:
            b.save()
        except OSError:
            pass


class BreakevenPremiumCB:
    """Tabular contextual bandit over the BE offsets; one decision per wholesaler per average-tenor period; plain-average Q."""

    def __init__(self, offsets=None, eps=None, path=None, frozen=None, seed=None):
        self.offsets = tuple(offsets) if offsets is not None else default_offsets()
        self.eps = _env_float("WBCB_EPS", 0.1) if eps is None else float(eps)
        self.frozen = (os.environ.get("WBCB_FROZEN", "0") == "1") if frozen is None else bool(frozen)
        self.rng = random.Random(seed) if seed is not None else random
        self.q: dict[tuple, dict[float, float]] = {}
        self.n: dict[tuple, dict[float, int]] = {}
        self.updates = 0
        self.history: list = []        # (day, wholesaler, ctx, offset, this_period_profit, previous_period_profit)
        self.path = path if path is not None else (os.environ.get("WBCB_TABLE") or None)
        if self.path:
            self.load(self.path)
            if not self.frozen:
                if not _LIVE:
                    atexit.register(_save_all)
                _LIVE.append(self)

    def _row(self, ctx):
        if ctx not in self.q:
            self.q[ctx] = {a: 0.0 for a in self.offsets}
            self.n[ctx] = {a: 0 for a in self.offsets}
        return self.q[ctx]

    def choose(self, ctx) -> float:
        """Untried offsets first (in the listed order), then epsilon-greedy on the stored average rewards."""
        row = self._row(ctx)
        if not self.frozen:
            untried = [a for a in self.offsets if self.n[ctx][a] == 0]
            if untried:
                return untried[0]
            if self.rng.random() < self.eps:
                return self.rng.choice(self.offsets)
        best = max(row.values())
        return self.rng.choice([a for a in self.offsets if row[a] >= best - 1e-12])

    def decide(self, borrower, lender, day, h, loans):
        """(ctx, offset) of the wholesaler's current period; a new decision when the last period has run h days."""
        state = borrower.__dict__.setdefault("_wbcb_period", {})
        cur = state.get(id(lender))
        if cur is not None and day - cur["start"] < cur["h"]:
            return cur["ctx"], cur["offset"]
        this = period_profit(loans, day - h, day)
        prev = period_profit(loans, day - 2 * h, day - h)
        ctx = (change_band(None if this is None or prev is None else this - prev),)
        offset = self.choose(ctx)
        state[id(lender)] = dict(start=day, h=h, ctx=ctx, offset=offset)
        self.history.append((day, borrower.name, ctx, offset, this, prev))
        return ctx, offset

    def update(self, ctx, offset: float, reward: float) -> None:
        if self.frozen:
            return
        row = self._row(ctx)
        self.n[ctx][offset] += 1
        row[offset] += (float(reward) - row[offset]) / self.n[ctx][offset]
        self.updates += 1
        if self.path and self.updates % 50 == 0:
            self.save()

    def table_rows(self) -> list:
        return [dict(context=CTX_NAMES[k[0]] if len(k) == 1 and 0 <= k[0] < len(CTX_NAMES) else str(k), offset=a,
                     n=self.n[k][a], mean_reward=round(self.q[k][a], 5))
                for k in sorted(self.q) for a in self.offsets]

    def decision_rows(self) -> list:
        return [dict(day=d, wholesaler=w, context=CTX_NAMES[c[0]], offset=o,
                     profit_this=None if t is None else round(t, 3), profit_previous=None if p is None else round(p, 3))
                for d, w, c, o, t, p in self.history]

    def save(self, path=None):
        path = path or self.path
        if not path:
            return
        data = {"offsets": list(self.offsets), "updates": self.updates,
                "q": {json.dumps(list(k)): {str(a): v for a, v in row.items()} for k, row in self.q.items()},
                "n": {json.dumps(list(k)): {str(a): v for a, v in row.items()} for k, row in self.n.items()}}
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)

    def load(self, path) -> bool:
        if not os.path.exists(path):
            return False
        with open(path) as fh:
            data = json.load(fh)
        for k, row in data.get("q", {}).items():
            ctx = tuple(json.loads(k))
            self._row(ctx)
            for a in self.offsets:
                if str(a) in row:
                    self.q[ctx][a] = float(row[str(a)])
                    self.n[ctx][a] = int(data["n"][k][str(a)])
        self.updates = int(data.get("updates", 0))
        return True


def quote(bandit: BreakevenPremiumCB, borrower, lender, day, base_apr, p_min=0.0, p_max=10.0):
    """Returns (premium, ctx, offset, info).  ctx and offset are None when the quote is not learned from
    (start premium, all loans lost, or plain mode)."""
    def clip(v):
        return max(float(p_min), min(float(p_max), float(v)))

    if not consented(borrower):                         # no consent: the record is not read, highest premium
        return clip(p_max), None, None, dict(stage="no_consent", be=None, n_closed=0)
    est = own_estimate(borrower, lender, day)
    if est["n_closed"] < int(_env_float("WBCB_START_LOANS", 0)):
        return clip(_env_float("WBCB_START", 5.0)), None, None, dict(stage="start", be=None, n_closed=est["n_closed"])
    last = borrower.__dict__.setdefault("_wbcb_last", {})
    key = id(lender)
    if est["all_lost"]:
        last[key] = float("inf")
    elif est["breakeven"] is not None:
        last[key] = est["breakeven"]
    be = last.get(key)
    if be is None:
        return clip(_env_float("WBCB_START", 5.0)), None, None, dict(stage="start", be=None, n_closed=est["n_closed"])
    if be == float("inf"):
        return clip(p_max), None, None, dict(stage="all_lost", be=be, n_closed=est["n_closed"])
    if os.environ.get("WBCB_BANDIT", "0") != "1":       # plain premium: BE + fixed offset - base
        offset = _env_float("WBCB_OFFSET", 0.0)
        return clip(be + offset - float(base_apr)), None, None, dict(stage="premium", be=be, offset=offset, n_closed=est["n_closed"])
    h = est.get("window_days") or _env_float("WBCB_TENOR_DEFAULT", 30.0)
    ctx, offset = bandit.decide(borrower, lender, day, float(h), ledger_loans(borrower, lender))
    return clip(be + offset - float(base_apr)), ctx, offset, dict(stage="bandit", be=be, n_closed=est["n_closed"])

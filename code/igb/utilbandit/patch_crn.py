"""COMMON RANDOM NUMBERS patch for the policy-replacement experiment (added 2026-12-08, reviewer request).

Patches the COPIES of the code in an isolated work folder (never the project's own files):
  1. egt_apr_simulation.py: with EGT_CRN=1, market randomness no longer uses the shared global stream.
       - each wholesaler has its own stream for request times, lot sizes and tenors, seeded from (seed, wholesaler);
       - each request has its own streams, seeded from (seed, wholesaler, request number), for the repayment delay
         and the price shock, and a separate one for the tie-break between equal quotes.
     So the same request on the same day carries the same shock whichever lender funds it, and a lender's policy
     cannot shift the draws of the market.  With EGT_CRN unset or 0 every draw is the original global draw (unchanged).
     EGT_CRN_LOG=<path> writes every request (day, lot, tenor) and every shock draw to a CSV for the check.
  2. run_stage1_base_rate.py: EGT_FOCAL_FIXED=<rate> adds one extra fixed-rate lender named Fin_Focal<rate>pct
     (a separate name, so it can sit beside the competitor with the same rate).
  3. utilbandit/run_compare_design_cap50m_noshock_300d.ps1: EGT_NO_UTS=1 leaves the UTS lender out;
     EGT_EXTRA_ARGS="--no-simple-util" is passed on to run_stage1_base_rate.py.

Use:  python -B utilbandit\\patch_crn.py <work folder>
Every anchor must occur exactly once, or nothing is written.  Running it twice is safe (already patched = no change).
"""
from __future__ import annotations

import sys
from pathlib import Path

MARK = "COMMON RANDOM NUMBERS (policy-replacement experiment"

SIM_EDITS = [
    ("    random.seed(seed)\n    env = simpy.Environment()\n",
     "    random.seed(seed)\n    _crn_reset(seed)\n    env = simpy.Environment()\n"),
    ("        yield env.timeout(random.randint(timeout_low, timeout_high))\n",
     "        yield env.timeout(_crn_req_rng(borrower).randint(timeout_low, timeout_high))\n"),
    ("        lot_amount = random.uniform(lot_low, lot_high)\n",
     "        lot_amount = _crn_req_rng(borrower).uniform(lot_low, lot_high)\n"),
    ("        tenor = random.randint(int(tenor_low), int(tenor_high))\n",
     "        tenor = _crn_req_rng(borrower).randint(int(tenor_low), int(tenor_high))\n"
     "        _crn_r, _crn_t, _crn_k = _crn_request_rngs(borrower, env.now, lot_amount, tenor)\n"),
    ("        financier, offered_apr, screen = random.choice(candidates)\n",
     "        financier, offered_apr, screen = (_crn_t or random).choice(candidates)\n"),
    ("        repay_delay = int(tenor * random.uniform(0.9, 1.02))\n",
     "        repay_delay = int(tenor * (_crn_r or random).uniform(0.9, 1.02))\n"
     "        _crn_attach(loan, _crn_r, _crn_k, financier)\n"),
    ("    realized_margin = loan.borrower.margin\n    shock_hit = random.random() < loan.borrower.shock_probability\n",
     "    realized_margin = loan.borrower.margin\n    _rng = _crn_take(loan) or random\n"
     "    shock_hit = _rng.random() < loan.borrower.shock_probability\n"),
    ("        shock_multiplier = random.uniform(low, high)\n",
     "        shock_multiplier = _rng.uniform(low, high)\n"),
    ("    elif loan.borrower.up_shock_probability > 0 and random.random() < loan.borrower.up_shock_probability:\n",
     "    elif loan.borrower.up_shock_probability > 0 and _rng.random() < loan.borrower.up_shock_probability:\n"),
    ("        realized_margin = random.uniform(low, high)\n\n    repayment_days = max(1, delay)\n",
     "        realized_margin = _rng.uniform(low, high)\n\n    _crn_log_shock(loan, shock_hit, realized_margin)\n"
     "    repayment_days = max(1, delay)\n"),
]

SIM_HELPERS = '''

# ---- COMMON RANDOM NUMBERS (policy-replacement experiment, added 2026-12-08 by utilbandit/patch_crn.py) ----
# Present only in the isolated copy of the policy-replacement runner.  EGT_CRN=1 switches it on; otherwise every
# helper returns the global random module / None, so the draws are exactly the original ones.
_CRN = {"seed": 0, "n": {}, "req": {}, "loan": {}, "rows_req": [], "rows_shock": []}


def _crn_on() -> bool:
    return os.environ.get("EGT_CRN", "0") == "1"


def _crn_reset(seed) -> None:
    _CRN.update(seed=int(seed), n={}, req={}, loan={})


def _crn_req_rng(borrower):
    if not _crn_on():
        return random
    r = _CRN["req"].get(borrower.name)
    if r is None:
        r = random.Random(f"crn|{_CRN['seed']}|{borrower.name}|requests")
        _CRN["req"][borrower.name] = r
    return r


def _crn_request_rngs(borrower, day, lot_amount, tenor):
    if not _crn_on():
        return None, None, 0
    k = _CRN["n"].get(borrower.name, 0) + 1
    _CRN["n"][borrower.name] = k
    if os.environ.get("EGT_CRN_LOG"):
        _CRN["rows_req"].append((_CRN["seed"], borrower.name, k, float(day), round(float(lot_amount), 4), int(tenor)))
    base = f"crn|{_CRN['seed']}|{borrower.name}|{k}"
    return random.Random(base + "|loan"), random.Random(base + "|tie"), k


def _crn_attach(loan, rng, k, financier) -> None:
    if rng is not None:
        _CRN["loan"][id(loan)] = (rng, k, getattr(financier, "name", ""))


def _crn_take(loan):
    item = _CRN["loan"].get(id(loan))
    return item[0] if item else None


def _crn_log_shock(loan, shock_hit, realized_margin) -> None:
    item = _CRN["loan"].pop(id(loan), None)
    if item and os.environ.get("EGT_CRN_LOG"):
        _CRN["rows_shock"].append((_CRN["seed"], loan.borrower.name, item[1], item[2], int(bool(shock_hit)),
                                   round(float(realized_margin), 10)))


def _crn_write_log() -> None:
    path = os.environ.get("EGT_CRN_LOG")
    if not path or not (_CRN["rows_req"] or _CRN["rows_shock"]):
        return
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "seed", "borrower", "request", "day_or_lender", "lot_or_hit", "tenor_or_margin"])
        for s, b, k, day, lot, ten in _CRN["rows_req"]:
            w.writerow(["request", s, b, k, day, lot, ten])
        for s, b, k, fin, hit, m in _CRN["rows_shock"]:
            w.writerow(["shock", s, b, k, fin, hit, m])


import atexit as _crn_atexit
_crn_atexit.register(_crn_write_log)
'''

LINEUP_OLD = ('    for r in fixed_rates:\n'
              '        out.append((f"Fin_{r:g}pct{sfx}", f"fixed_{r:g}", policy, r))\n')
LINEUP_NEW = LINEUP_OLD + (
    '    if os.environ.get("EGT_FOCAL_FIXED"):   # ADDED 2026-12-08 (patch_crn.py, policy-replacement copy only)\n'
    '        _fr = float(os.environ["EGT_FOCAL_FIXED"])\n'
    '        out.append((f"Fin_Focal{_fr:g}pct{sfx}", f"fixed_{_fr:g}", policy, _fr))\n')

PS_EDITS = [
    ('$env:UTIL_PROFIT_ESTIMATOR = "1"',
     '$env:UTIL_PROFIT_ESTIMATOR = $(if ($env:EGT_NO_UTS -eq "1") { "0" } else { "1" })   # EGT_NO_UTS: patch_crn.py'),
    ('$ErrorActionPreference = "Stop"',
     '$ErrorActionPreference = "Stop"\n$crnExtra = @(); if ($env:EGT_EXTRA_ARGS) { $crnExtra = @($env:EGT_EXTRA_ARGS -split "\\s+" | Where-Object { $_ }) }   # patch_crn.py'),
]
PS_TAIL_OLD = "            --out-tag $tag\n    }\n    if ($LASTEXITCODE"
PS_TAIL_NEW = "            --out-tag $tag `\n            @crnExtra\n    }\n    if ($LASTEXITCODE"


def apply(text: str, edits, name: str) -> str:
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{name}: anchor found {n} times (need exactly 1): {old[:80]!r}")
        text = text.replace(old, new)
    return text


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    work = Path(sys.argv[1])
    sim = work / "egt_apr_simulation.py"
    s1 = work / "run_stage1_base_rate.py"
    ps = work / "utilbandit" / "run_compare_design_cap50m_noshock_300d.ps1"
    for p in (sim, s1, ps):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    out = {}
    t = sim.read_text(encoding="utf-8")
    if MARK in t:
        print(f"{sim.name}: already patched")
    else:
        if "\nimport os\n" not in t or "\nimport random\n" not in t:
            raise SystemExit(f"{sim.name}: expected 'import os' and 'import random'")
        out[sim] = apply(t, SIM_EDITS, sim.name) + SIM_HELPERS
    t = s1.read_text(encoding="utf-8")
    if "EGT_FOCAL_FIXED" in t:
        print(f"{s1.name}: already patched")
    else:
        if "\nimport os\n" not in t:
            raise SystemExit(f"{s1.name}: expected 'import os'")
        out[s1] = apply(t, [(LINEUP_OLD, LINEUP_NEW)], s1.name)
    t = ps.read_text(encoding="utf-8")
    if "patch_crn.py" in t:
        print(f"{ps.name}: already patched")
    else:
        out[ps] = apply(apply(t, PS_EDITS, ps.name), [(PS_TAIL_OLD, PS_TAIL_NEW)], ps.name)
    for p, text in out.items():          # all anchors checked first: write only when every file passed
        p.write_text(text, encoding="utf-8", newline="")
        print(f"patched {p}")


if __name__ == "__main__":
    main()

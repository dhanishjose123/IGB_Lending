"""Optional change to the wholesaler's loan-acceptance rule (off unless install() is called).

In the simulator a wholesaler accepts a quote only if its expected profit ratio exceeds
0.016 - 0.012 * s, where s is the score of the lender that made the quote
(Financier.borrower_strategy_score): the shared ETS score for the ETS, RL-screening and
no-screening lenders, and each method's own score for the scorecard, gradient boosting
and Bayesian lenders. The score therefore affects which quotes are accepted, not only the
risk premium. (Before 2026-10-23 this was 0.08 - 0.06 * s, calibrated to the former 20%
main-design margin; rescaled to the current 2% margin design so the threshold stays below
the wholesaler's maximum possible profit ratio, which is capped at the margin itself.)

install() makes the rule score-independent: every wholesaler uses the same fixed
threshold -- design_config.FIXED_ACCEPTANCE_THRESHOLD (0.01), the actual design choice --
for every lender. Pricing and screening are unchanged, so any difference from the main run
shows how much of the result came from the score-dependent acceptance rule rather than from
screening itself.

Nothing else in the simulator is changed, and without install() results are identical.
"""
from __future__ import annotations

import design_config as cfg
import egt_apr_simulation as sim

_ORIGINAL = sim.Borrower.decide_accept_loan


def install(threshold: float = cfg.FIXED_ACCEPTANCE_THRESHOLD) -> float:
    """Use a direct fixed threshold in the acceptance rule and return it."""
    fixed = float(threshold)

    def decide_accept_loan(self, tenor, lot_amount, offered_apr, score=None, threshold=None):
        return _ORIGINAL(self, tenor, lot_amount, offered_apr, score=score, threshold=fixed)

    sim.Borrower.decide_accept_loan = decide_accept_loan
    sim.Borrower._acceptance_fixed_threshold = fixed
    return fixed


def uninstall() -> None:
    sim.Borrower.decide_accept_loan = _ORIGINAL
    if hasattr(sim.Borrower, "_acceptance_fixed_threshold"):
        del sim.Borrower._acceptance_fixed_threshold

"""IGB_v5 in the main market with a loan-to-value ratio L below 100 % (robustness test, 2026-12-21).  L = env MARKET_LTV (default 1).

A lot of value V is financed with a loan P = L x V.  In the simulator all amounts are relative to the loan, so:
  loan size            lot range x L
  wholesaler's margin  m V = (m / L) P        -> the type-model base margin is passed as 0.02 / L by the runner
  acceptance           (m V - interest) / V > threshold   <=>  (m/L) P - interest > (threshold / L) P
  default              sale proceeds (1 + r) V = (1 + r) / L x P, so the realised margin on the loan is (1 + r) / L - 1
With L = 1 nothing changes.  The wholesaler's own (1 - L) V is assumed available.  Command line as cb12.py.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
L = float(os.environ.get('MARKET_LTV', '1'))

import design_config as dcfg            # noqa: E402

if L != 1:                              # before run_exp is imported, which copies these values
    dcfg.BORROWER_LOT_AMOUNT_RANGE = tuple(x * L for x in dcfg.BORROWER_LOT_AMOUNT_RANGE)
    dcfg.FIXED_ACCEPTANCE_THRESHOLD = dcfg.FIXED_ACCEPTANCE_THRESHOLD / L

import egt_apr_simulation as sim        # noqa: E402
import type_default_extras as tde       # noqa: E402
import igb_v5                           # noqa: E402
import cb11                             # noqa: E402

if L != 1:
    original_install = tde.install

    def install(*args, **kwargs):
        out = original_install(*args, **kwargs)
        inner = sim.Borrower.shock_multiplier_range.fget
        sim.Borrower.shock_multiplier_range = property(lambda b: tuple((1.0 + r) / L - 1.0 for r in inner(b)))
        print(f'loan-to-value {L:g}: default margin adjusted', flush=True)
        return out

    tde.install = install

if __name__ == '__main__':
    cb11.Search = igb_v5.Search
    cb11.main()

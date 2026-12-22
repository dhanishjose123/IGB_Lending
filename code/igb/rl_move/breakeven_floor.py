"""Stage 0 tenor30 BE floor, using only this financier's closed loans.

Formula matches adaptive_extras._breakeven_tenor30 with Stage 0's minimum
30 closed loans. The RL adapter rounds the floor UP to its 0.5 APR grid.
"""
import math


def profitability(loan):
    principal = float(loan.principal)
    unpaid = max(0.,principal-float(loan.total_principal_paid))
    return (float(loan.total_interest_paid)+float(loan.total_penalty_paid)-unpaid)/principal


def estimate(financier,day,offset=0.,apr_min=3.,apr_max=30.,minimum=30):
    loans = [loan for loan in getattr(financier,"loans",[]) if loan.closed and loan.closed_day is not None
             and loan.closed_day <= day and loan.principal > 0 and float(loan.apr) > 0]
    recent = [loan for loan in loans if float(loan.closed_day) > float(day)-30]
    base = recent or loans
    h = sum(float(loan.tenor_days) for loan in base)/len(base) if base else None
    be = None
    if len(loans) >= minimum and h is not None and h > 0:
        weights = [.5**(max(0.,float(day)-float(loan.closed_day))/h) for loan in loans]
        ratios = [profitability(loan) for loan in loans]
        lost = [i for i,r in enumerate(ratios) if r <= 0]
        won = [i for i,r in enumerate(ratios) if r > 0]
        if not lost:
            be = 0.
        elif won:
            total = sum(weights)
            wl,ww = sum(weights[i] for i in lost),sum(weights[i] for i in won)
            if total > 0 and wl > 0 and ww > 0:
                p = wl/total
                loss = -sum(ratios[i]*weights[i] for i in lost)/wl
                k = sum(weights[i]*ratios[i]/float(loans[i].apr) for i in won)/ww
                if k > 0 and p < 1:
                    be = max(0.,p/(1-p)*loss/k)
    active = be is not None and be > 0
    raw_floor = max(apr_min,be+offset) if active else apr_min
    capped = min(apr_max,raw_floor)
    # A numerical epsilon avoids turning a computed 5.000000000000001 into 5.5.
    grid_floor = min(apr_max,max(apr_min,math.ceil((capped-1e-9)*2)/2))
    return dict(n_closed=len(loans),n_recent=len(recent),half_life_days=h,breakeven=be,
                grid_floor=grid_floor,floor_active=active,above_apr_max=raw_floor > apr_max+1e-9)


def permitted_moves(rate,moves,apr_allowed,grid_floor):
    return [i for i in apr_allowed if rate+moves[i] >= grid_floor-1e-9]

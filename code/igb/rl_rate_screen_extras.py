"""Rate-bin Q screener ("rl_rate", lender Fin_RL_RateQ), added 2026-11-03. The only RL borrower screener in the active design.

Idea: group a wholesaler's shared cross-lender loans by the premium charged,
estimate the recent loss-making-loan rate in each observed grid, and quote one
grid above the highest premium at which a loss has been observed.

  Bins:    one-point premium grids 0, 1, 2, ..., 10, labelled by their lower edge.
  State:   the wholesaler itself (each wholesaler has its own row).
  Q value: Q[wholesaler][grid] is loss-making loans / closed loans among up to the latest 100 loans in that premium grid. Empty grids stay unknown; no cross-wholesaler fallback is used.
  Target:  one grid above the highest grid with a recorded loss; no loss uses premium 0 and the top grid is capped at 10. RATE_SCREEN_EPSILON may move the target one adjacent grid.
  Premium: the selected grid label itself.
  Score:   for the score logger (Stage 2a) and diagnostics, s = 1 - (premium - min) / (max - min), the decision itself, without exploration.

The Q values are recomputed from the closed-loan record (the table is not stored), so nothing is learned from loans that were never made:
a rate that wholesalers refuse produces no loans and stays unknown.
Install BEFORE screening_mapping_extras so its diagnostics see the final premium.
"""
from __future__ import annotations

import random
from collections import deque

import design_config as cfg
import egt_apr_simulation as sim
import extra_scoring

POLICY = "rl_rate"
_STATE: dict = {"orig_screen": None, "orig_learn": None}


def edges() -> tuple[float, ...]:
    return tuple(float(x) for x in cfg.RATE_SCREEN_EDGES)


def rate_bin(apr: float, bin_edges: tuple[float, ...] | None = None) -> float:
    """Upper-edge label of the bin a total APR (percent) falls in: 5 for up to 5, 10 for above 5 up to 10, ..."""
    bin_edges = bin_edges or edges()
    if str(getattr(cfg, "RATE_SCREEN_BIN_LABEL", "upper")) == "lower":
        chosen = bin_edges[0]                  # labelled by the LOWER edge: 3 holds 3 to 7.99, 8 holds 8 to 12.99, ...; below the first edge: the first bin
        for edge in bin_edges:
            if float(apr) >= edge - 1e-9:
                chosen = edge
        return chosen
    for edge in bin_edges:
        if float(apr) <= edge + 1e-9:
            return edge
    return bin_edges[-1]


class RatePool:
    """Last `maxlen` closed loans as per-bin sums [profit, principal, count]; adding a loan drops the oldest one beyond maxlen."""

    def __init__(self, maxlen: int):
        self.maxlen = int(maxlen)
        self.rows: deque = deque()
        self.bin_rows = {edge: deque() for edge in edges()}   # mean_profit_window mode: the last RATE_SCREEN_Q_WINDOW profit ratios of each bin
        self.acc = {edge: [0.0, 0.0, 0, 0] for edge in edges()}   # profit, principal, loans, loans with a loss
        self.total = 0                                            # closed loans ever added (for the exploration decay)

    def add(self, apr: float, profit: float, principal: float) -> None:
        edge = rate_bin(apr)
        cell = self.acc[edge]
        self.total += 1
        if raw_profit_window_mode() or loss_window_mode():
            window = int(cfg.RATE_SCREEN_Q_WINDOW)
            rows = self.bin_rows[edge]
            cell[0] += profit
            cell[1] += 1.0
            cell[2] += 1
            cell[3] += 1 if profit < 0.0 else 0
            rows.append(profit)
            if window > 0 and len(rows) > window:
                old = rows.popleft()
                cell[0] -= old
                cell[1] -= 1.0
                cell[2] -= 1
                cell[3] -= 1 if old < 0.0 else 0
            return
        if mean_window_mode():
            # ADDED 2026-11-04: Q of a bin = the MEAN profit ratio (profit / principal of each loan) of the last RATE_SCREEN_Q_WINDOW closed
            # loans in that bin. Stored as cell = [sum of ratios, number of loans (as the 'principal' field), loans, loans with a loss],
            # so profit / principal below is that mean.
            ratio = profit / principal if abs(principal) > 1e-9 else 0.0
            window = int(cfg.RATE_SCREEN_Q_WINDOW)
            rows = self.bin_rows[edge]
            cell[0] += ratio
            cell[1] += 1.0
            cell[2] += 1
            cell[3] += 1 if ratio < 0.0 else 0
            rows.append(ratio)
            if window > 0 and len(rows) > window:
                old = rows.popleft()
                cell[0] -= old
                cell[1] -= 1.0
                cell[2] -= 1
                cell[3] -= 1 if old < 0.0 else 0
            return
        cell[0] += profit
        cell[1] += principal
        cell[2] += 1
        cell[3] += 1 if profit < 0.0 else 0
        self.rows.append((edge, profit, principal))
        if self.maxlen > 0 and len(self.rows) > self.maxlen:
            old_edge, old_profit, old_principal = self.rows.popleft()
            old = self.acc[old_edge]
            old[0] -= old_profit
            old[1] -= old_principal
            old[2] -= 1
            old[3] -= 1 if old_profit < 0.0 else 0


def _own_pool(borrower) -> RatePool:
    pool = borrower.__dict__.get("_rate_own")
    if pool is None:
        pool = borrower.__dict__["_rate_own"] = RatePool(int(cfg.RATE_SCREEN_WINDOW))
    return pool


def _local_pool(borrower, financier=None) -> RatePool:
    """History belonging to one RateQ lender and one borrower."""
    pools = borrower.__dict__.setdefault("_rate_local_pools", {})
    if financier is None and len(pools) == 1:
        return next(iter(pools.values()))
    key = getattr(financier, "name", "__rateq_diagnostic__")
    pool = pools.get(key)
    if pool is None:
        pool = pools[key] = RatePool(int(cfg.RATE_SCREEN_WINDOW))
    return pool


def history_scope(financier=None) -> str:
    """Return the evidence scope, allowing mixed-scope lenders in one market."""
    name = str(getattr(financier, "name", ""))
    if "RateQ_Shared" in name:
        return "shared"
    if "RateQ_Local" in name:
        return "local"
    return str(getattr(cfg, "RATE_SCREEN_HISTORY_SCOPE", "shared"))


def _history_pool(borrower, financier=None) -> RatePool:
    """Borrower-specific evidence visible to the focal RateQ lender."""
    return _local_pool(borrower, financier) if history_scope(financier) == "local" else _own_pool(borrower)


def _shared_pool(borrower) -> RatePool:
    store = borrower.__dict__.get("_run_store")
    if store is None:
        store = borrower.__dict__["_run_store"] = {}
    pool = store.get("rate_pool")
    if pool is None:
        pool = store["rate_pool"] = RatePool(int(cfg.RATE_SCREEN_POOL_WINDOW))
        for edge, ratios in (sim.PRETRAINED_PRIORS.get("rate_q") or {}).items():      # pre-trained prior: the last loans of each bin
            for ratio in ratios:
                pool.add(float(edge), float(ratio), 1.0)
    return pool


def mean_window_mode() -> bool:
    return str(getattr(cfg, "RATE_SCREEN_Q_KIND", "profit")) == "mean_profit_window"


def cumulative_profit_window_mode() -> bool:
    return str(getattr(cfg, "RATE_SCREEN_Q_KIND", "profit")) == "cumulative_profit_window"


def mean_raw_profit_window_mode() -> bool:
    return str(getattr(cfg, "RATE_SCREEN_Q_KIND", "profit")) == "mean_raw_profit_window"


def loss_count_window_mode() -> bool:
    return str(getattr(cfg, "RATE_SCREEN_Q_KIND", "profit")) == "loss_count_window"


def loss_rate_window_mode() -> bool:
    return str(getattr(cfg, "RATE_SCREEN_Q_KIND", "profit")) == "loss_rate_window"


def loss_window_mode() -> bool:
    return loss_count_window_mode() or loss_rate_window_mode()


def raw_profit_window_mode() -> bool:
    return cumulative_profit_window_mode() or mean_raw_profit_window_mode()


def loss_mode() -> bool:
    return str(getattr(cfg, "RATE_SCREEN_Q_KIND", "profit")) == "loss_prob"


def cell_q(cell) -> float:
    """Q of one bin under the configured RateQ statistic."""
    if cell[2] <= 0:                            # an emptied bin (the oldest loan left the window) has no Q; principal can keep a rounding residue
        return 0.0
    if loss_count_window_mode():
        return float(cell[3])
    if loss_rate_window_mode():
        return float(cell[3]) / float(cell[2])
    if cumulative_profit_window_mode():
        return cell[0]
    if mean_raw_profit_window_mode():
        return cell[0] / cell[2]
    return cell[3] / cell[2] if loss_mode() else cell[0] / (cell[1] if abs(cell[1]) > 1e-9 else 1.0)


def is_good(value: float) -> bool:
    """A bin pays: loss probability at or below RATE_SCREEN_MAX_LOSS_PROB, or profit ratio above RATE_SCREEN_MIN_Q."""
    if loss_mode():
        return value <= float(cfg.RATE_SCREEN_MAX_LOSS_PROB)
    return value > float(cfg.RATE_SCREEN_MIN_Q)


def q_values(borrower, financier=None) -> dict[float, float]:
    """Q of every premium grid that has usable data for this wholesaler."""
    min_loans = int(cfg.RATE_SCREEN_MIN_LOANS)
    own, shared = _history_pool(borrower, financier).acc, _shared_pool(borrower).acc
    q: dict[float, float] = {}
    local = history_scope(financier) == "local"
    use_own = True if local else bool(getattr(cfg, "RATE_SCREEN_USE_OWN", True))
    fallback_to_pool = False if local else bool(getattr(cfg, "RATE_SCREEN_FALLBACK_TO_POOL", False))
    for edge in edges():
        if use_own and own[edge][2] >= min_loans and own[edge][1] > 0.0:
            q[edge] = cell_q(own[edge])
        elif (not use_own or fallback_to_pool) and shared[edge][2] >= min_loans and shared[edge][1] > 0.0:
            q[edge] = cell_q(shared[edge])
    return q


def _climb(q: dict, bin_edges: tuple, start: float, default: float) -> float:
    """From the start bin upward: skip bins KNOWN to lose money, stop at the first bin that is unknown (it is tried) or that pays.
    The start bin without data gives the default itself; every bin known to lose: the top bin."""
    for edge in bin_edges:
        if edge < start:
            continue
        if edge not in q or is_good(q[edge]):
            return default if edge == start and edge not in q else edge
    return bin_edges[-1]


def target_rate(borrower, explore: bool, financier=None) -> float:
    bin_edges = edges()
    q = q_values(borrower, financier)
    default = float(cfg.RATE_SCREEN_DEFAULT_TARGET)
    start = rate_bin(default, bin_edges)
    below = [edge for edge, value in q.items() if edge < start and is_good(value)]
    pick = str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive"))
    if loss_rate_window_mode() and pick == "above_highest_loss":
        loss_edges = [edge for edge, value in q.items() if value > float(getattr(cfg, "RATE_SCREEN_LOSS_THRESHOLD", 0.0))]
        if not q:
            target = start                          # no closed loan for this wholesaler yet: the starting premium RATE_SCREEN_DEFAULT_TARGET (2026-11-04)
        elif loss_edges:
            highest_loss = max(loss_edges)
            target = bin_edges[min(bin_edges.index(highest_loss) + 1, len(bin_edges) - 1)]
        else:
            target = bin_edges[0]
    elif loss_rate_window_mode() and pick == "lowest_loss_rate":
        target = min(q, key=lambda edge: (q[edge], edge)) if q else bin_edges[0]
    elif loss_count_window_mode() and pick == "lowest_loss_count":
        target = min(q, key=lambda edge: (q[edge], edge)) if q else bin_edges[0]
    elif loss_mode() and q:                       # loss probability: lowest bin at or under the limit, else the bin with the minimum loss probability
        ok = [edge for edge, value in q.items() if is_good(value)]
        target = min(ok) if ok else min(q, key=lambda edge: (q[edge], edge))
    elif not loss_mode() and str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive")) == "loss_boundary":
        negative = [edge for edge, value in q.items() if value < 0.0]
        target = max(negative) if negative else bin_edges[0]
    elif not loss_mode() and q and str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive")) == "highest_q":
        target = min(q, key=lambda edge: (-q[edge], edge))     # ADDED 2026-11-04: the bin with the HIGHEST mean Q among the bins that have data, even if it is not above 0 (ties: the lower bin)
    elif not loss_mode() and str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive")) == "best_q":
        ok = [edge for edge, value in q.items() if is_good(value)]      # profit Q: the bin with the HIGHEST Q (ties: the lower bin), if it is above 0
        target = min(ok, key=lambda edge: (-q[edge], edge)) if ok else _climb(q, bin_edges, start, default)   # no bin pays: climb past the bins known to lose
    elif not loss_mode() and str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive")) == "all_positive_lowest_else_best_q":
        positive = [edge for edge, value in q.items() if value > 0.0]
        if q and len(positive) == len(q):
            target = bin_edges[0]
        else:
            target = min(positive, key=lambda edge: (-q[edge], edge)) if positive else bin_edges[0]
    elif not loss_mode() and str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive")) == "highest_positive_q":
        ok = [edge for edge, value in q.items() if value > 0.0]
        target = min(ok, key=lambda edge: (-q[edge], edge)) if ok else bin_edges[0]
    elif not loss_mode() and str(getattr(cfg, "RATE_SCREEN_PICK", "lowest_positive")) == "highest_positive":
        ok = [edge for edge, value in q.items() if is_good(value)]      # profit Q: the HIGHEST bin that has made money (Q above 0)
        target = max(ok) if ok else bin_edges[0]
    elif below:                                   # a cheaper bin is known to pay: use the lowest one
        target = min(below)
    else:                                       # climb from the default only while a bin is KNOWN to lose money
        target = _climb(q, bin_edges, start, default)
    if explore and random.random() < current_epsilon(borrower, financier):
        j = bin_edges.index(rate_bin(target, bin_edges)) + random.choice((-1, 1))
        if 0 <= j < len(bin_edges):
            target = bin_edges[j]
    return target


def current_epsilon(borrower, financier=None) -> float:
    """Exploration chance now: RATE_SCREEN_EPSILON, falling linearly to RATE_SCREEN_EPSILON_MIN over RATE_SCREEN_EPSILON_DECAY_LOANS closed
    loans of this wholesaler (0 = no decay)."""
    eps0 = float(cfg.RATE_SCREEN_EPSILON)
    decay = int(getattr(cfg, "RATE_SCREEN_EPSILON_DECAY_LOANS", 0))
    if decay <= 0:
        return eps0
    eps_min = min(eps0, float(getattr(cfg, "RATE_SCREEN_EPSILON_MIN", 0.0)))
    if history_scope(financier) == "local":
        used = _local_pool(borrower, financier).total
    else:
        used = _own_pool(borrower).total if bool(cfg.RATE_SCREEN_USE_OWN) else _shared_pool(borrower).total
    return eps0 - (eps0 - eps_min) * min(1.0, used / decay)


def premium_for(financier, borrower, explore: bool) -> float:
    target = target_rate(borrower, explore, financier)
    rule = str(getattr(cfg, "RATE_SCREEN_PREMIUM_RULE", "target_minus_base"))
    if rule == "premium_action":
        premium = sim.clamp(float(target), financier.borrower_min_risk_premium,
                            financier.borrower_max_risk_premium)
    elif rule == "scaled_bin":
        bin_edges = edges()
        bin_number = bin_edges.index(rate_bin(target, bin_edges))
        span = financier.borrower_max_risk_premium - financier.borrower_min_risk_premium
        premium = financier.borrower_min_risk_premium + span * bin_number / len(bin_edges)
        premium = sim.clamp(premium, financier.borrower_min_risk_premium,
                            financier.borrower_max_risk_premium)
    elif rule == "bin_offset":
        premium = sim.clamp(float(target) - float(getattr(cfg, "RATE_SCREEN_PREMIUM_BIN_BASE", 2.0)),   # 3 + bin - 5 = bin - 2; independent of base APR
                            financier.borrower_min_risk_premium, financier.borrower_max_risk_premium)
    else:
        premium = sim.clamp(target - float(financier.base_apr), financier.borrower_min_risk_premium,
                            financier.borrower_max_risk_premium)
    if rule != "scaled_bin" and getattr(cfg, "BORROWER_PREMIUM_ROUNDING", "half_up") == "half_up":
        premium = sim.clamp(sim.round_premium_half_up(premium), financier.borrower_min_risk_premium,
                            financier.borrower_max_risk_premium)
    return premium


def score_from_premium(financier, premium: float) -> float:
    span = max(1e-9, financier.borrower_max_risk_premium - financier.borrower_min_risk_premium)
    return 1.0 - (premium - financier.borrower_min_risk_premium) / span


def score_rl_rate(financier, borrower) -> float:
    return score_from_premium(financier, premium_for(financier, borrower, explore=False))


def dump_q_table(path: str, borrowers: dict) -> None:
    """Write one row per wholesaler and bin: own loans, own Q, pooled loans, pooled Q, the Q used (blank = unknown)."""
    import csv
    min_loans = int(cfg.RATE_SCREEN_MIN_LOANS)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["wholesaler", "premium_grid", "own_loans", "own_Q", "pool_loans", "pool_Q", "Q_used", "is_target"])
        for name, b in sorted(borrowers.items()):
            own, shared, q = _history_pool(b).acc, _shared_pool(b).acc, q_values(b)
            tgt = target_rate(b, explore=False)
            for edge in edges():
                oq = cell_q(own[edge]) if own[edge][2] > 0 else ""
                pq = cell_q(shared[edge]) if shared[edge][2] > 0 else ""
                used = q[edge] if edge in q else ""
                w.writerow([name, edge, own[edge][2], oq, shared[edge][2], pq, used, int(edge == tgt)])


_RUN_IDS: dict = {}


def dump_day_snapshot(path: str, borrowers: dict, day: int, run_key: int) -> None:
    """Append the Q table as of `day`: one row per wholesaler and rate bin (header written once)."""
    import csv
    import os
    run = _RUN_IDS.setdefault(run_key, len(_RUN_IDS) + 1)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["run", "day", "wholesaler", "premium_grid", "own_loans", "own_Q", "pool_loans", "pool_Q", "Q_used", "is_target"])
        for name, b in sorted(borrowers.items()):
            own, shared, q = _history_pool(b).acc, _shared_pool(b).acc, q_values(b)
            tgt = target_rate(b, explore=False)
            for edge in edges():
                oq = round(cell_q(own[edge]), 4) if own[edge][2] > 0 else ""
                pq = round(cell_q(shared[edge]), 4) if shared[edge][2] > 0 else ""
                used = round(q[edge], 4) if edge in q else ""
                w.writerow([run, day, name, edge, own[edge][2], oq, shared[edge][2], pq, used, int(edge == tgt)])


def install() -> None:
    if _STATE["orig_screen"] is not None:
        return
    sim.VALID_WHOLESALER_POLICIES.add(POLICY)
    extra_scoring._SCORERS[POLICY] = score_rl_rate
    orig_screen = sim.Financier.screen_borrower
    orig_learn = sim.Financier.update_borrower_learning
    _STATE["orig_screen"], _STATE["orig_learn"] = orig_screen, orig_learn

    def screen_borrower(self, borrower, requested_amount):
        out = orig_screen(self, borrower, requested_amount)
        if self.wholesaler_policy == POLICY:
            premium = premium_for(self, borrower, explore=True)
            out["risk_premium"] = premium
            out["score"] = score_from_premium(self, premium)
        return out

    def update_borrower_learning(self, loan, summary, *args, **kwargs):
        result = orig_learn(self, loan, summary, *args, **kwargs)
        profit, principal = float(summary["fin_profit"]), float(summary["principal"])
        premium_at_issue = float(loan.risk_premium_at_issue)
        _own_pool(loan.borrower).add(premium_at_issue, profit, principal)
        if self.wholesaler_policy == POLICY:
            _local_pool(loan.borrower, self).add(premium_at_issue, profit, principal)
        _shared_pool(loan.borrower).add(premium_at_issue, profit, principal)
        every = int(getattr(cfg, "RATE_SCREEN_DUMP_EVERY", 0))
        log_days = int(getattr(cfg, "RATE_SCREEN_LOG_DAYS", 0))
        if every > 0 or log_days > 0:
            import os
            store = loan.borrower.__dict__["_run_store"]
            store.setdefault("rate_borrowers", {})[loan.borrower.name] = loan.borrower
            if every > 0:
                store["rate_closed"] = store.get("rate_closed", 0) + 1
                if store["rate_closed"] % every == 0:
                    dump_q_table(os.path.join("stage_results", f"rateq_qtable_{os.getpid()}.csv"), store["rate_borrowers"])
            if log_days > 0 and loan.closed_day is not None:
                nxt = store.get("rate_next_log_day", log_days)
                if loan.closed_day >= nxt:
                    dump_day_snapshot(os.path.join("stage_results", f"rateq_qtable_days_{os.getpid()}.csv"),
                                      store["rate_borrowers"], int(loan.closed_day), id(store))
                    store["rate_next_log_day"] = (int(loan.closed_day) // log_days + 1) * log_days
        return result

    sim.Financier.screen_borrower = screen_borrower
    sim.Financier.update_borrower_learning = update_borrower_learning


def uninstall() -> None:
    if _STATE["orig_screen"] is None:
        return
    sim.Financier.screen_borrower = _STATE["orig_screen"]
    sim.Financier.update_borrower_learning = _STATE["orig_learn"]
    _STATE["orig_screen"] = _STATE["orig_learn"] = None

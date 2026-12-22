"""Six extra contextual-bandit APR policies (ADDED 2026-11-15 per chat: "can u build this rl
variants also, so other variants we will try now is ucb1, linucb1 total 8").

With the existing UCB1 (exp_ucb1/, 156 discrete states) and LinUCB (linucb/, 52 net-profit states
x per-(state,rate) ridge on x=[1,util]) this makes EIGHT online APR learners that all see the same
two signals and choose from the same menu:

    context : util_avg             = 30-day average daily utilisation  (UTIL_AVG_DAYS)
              net_profit_ratio_pct = 100 * profit / principal of the loans CLOSED in the trailing
                                     30 days, pooled over the lender's own book, defaults included
                                     (NET_PROFIT_DAYS / NET_PROFIT_STEP_PCT / NET_PROFIT_MAX_PCT)
              (the discrete net-profit state is a 0.1-point grid over -0.2%..2.5% with the loss
               side binned and a coarse tail [2.5,5%), [5,10%), >=10%: 31 bins -- see
               state_netprofit_mid)
    arms    : APR 3, 4, ..., 30 %  (MODEL_PICK_ONLINE_RATE_LO/HI/STEP)
    reward  : realised profit of a closed loan as % of its principal

The policies here are selected with MODEL_PICK_ONLINE_POLICY=<name> exactly like "linucb", and are
driven from the same decision tick in model_pick_extras.py, so the only thing that differs between
the eight lenders is how the arm is scored:

    lints          Linear Thompson Sampling. Same per-(state,rate) ridge posterior as LinUCB, but
                   instead of adding ALPHA*sqrt(x'A^-1 x) it DRAWS theta ~ N(theta_hat, v^2 A^-1)
                   and scores theta.x. Exploration comes from the draw, not from a bonus.
    linucb_shared  ONE ridge model for every arm and every state, with the APR itself as a feature:
                   z = [1, util, netprofit, apr/10, (apr/10)^2]. Neighbouring APRs then share
                   evidence instead of each of the 28 arms learning alone -- the main weakness of
                   plain LinUCB here, since profit varies smoothly with the rate. Score is the
                   ridge UCB theta.z + ALPHA*sqrt(z'A^-1 z).
    gpucb          Gaussian-process UCB over (util, netprofit, apr) with an RBF kernel: score is
                   mu(z) + BETA*sigma(z) from the exact GP posterior on the most recent
                   BANDIT_GP_MAX_ROWS observations (the GP is cubic in the row count, so it is
                   capped and refitted per decision tick).
    forest         Random-forest bandit: a RandomForestRegressor on the same three features; the
                   mean over trees is the estimate and the spread ACROSS trees is the uncertainty,
                   score = mean + BETA*std. Handles non-linear effects without a kernel.
    knn            KNN bandit: for each arm, the k nearest past contexts (by util, netprofit) among
                   the loans closed at that arm; score = their mean profit + ALPHA/sqrt(n). No
                   fitted model at all, so it matches exp_rollrate_knn's offline feature table.
    neural         Neural bandit (NeuralUCB/Thompson in spirit): BANDIT_NEURAL_MODELS small MLPs
                   trained on bootstrap resamples; score = their mean + BETA*spread. The most
                   flexible and the most data-hungry of the eight -- expect it to need more than one
                   1000-day run to beat the linear models.

Cold start is deliberately identical to LinUCB's: until a policy has at least BANDIT_MIN_ROWS
closed loans to learn from, every arm scores the same and the quoted APR is an effectively random
draw from the whole menu (a tiny jitter breaks the tie). That keeps the eight lenders comparable
over the first weeks of a run, when none of them knows anything yet.

Every tunable is an environment variable so a launcher can sweep it without editing the file:

    BANDIT_ALPHA         (0.25)  exploration weight of the UCB-style policies (linucb_shared, knn)
    BANDIT_BETA          (1.0)   uncertainty weight of the sampling/ensemble policies (gpucb,
                                 forest, neural)
    BANDIT_LINTS_V       (0.25)  posterior scale of Linear Thompson Sampling
    BANDIT_MIN_ROWS      (10)    closed loans needed before a policy stops drawing at random
    BANDIT_KNN_K         (10)    neighbours per arm (knn)
    BANDIT_GP_MAX_ROWS   (400)   newest rows kept for the GP
    BANDIT_GP_LENGTH     (1.0)   RBF length scale on the scaled features (gpucb)
    BANDIT_GP_NOISE      (0.1)   observation noise of the GP
    BANDIT_FOREST_TREES  (60)    trees in the forest bandit
    BANDIT_NEURAL_MODELS (3)     bootstrap MLPs in the neural bandit
    BANDIT_NEURAL_HIDDEN (16)    hidden units per MLP
    BANDIT_SEED          (0)     added to RANDWIN_SEED for this module's own draws

This module holds NO lender/engine code: model_pick_extras.py owns the decision tick, the loan
book and the state key, and calls score_arms() once per tick. Nothing here is used unless
MODEL_PICK_ONLINE_POLICY names one of POLICIES, so the UCB1, LinUCB and cumulative-Q paths are
untouched by its presence.
"""

from __future__ import annotations

import atexit
import csv
import math
import os
import random
import warnings

import numpy as np

POLICIES = ("lints", "linucb_shared", "gpucb", "forest", "knn", "neural")

# Policies whose discrete history key is the 52-bin net-profit state (the same key LinUCB uses).
# Every policy here uses it: the per-arm ones (lints, knn) need it to group evidence, and the
# shared-model ones carry the numeric net-profit value recovered from the label as a feature.
NETPROFIT_STATE_POLICIES = POLICIES


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_i(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return int(default)


def state_netprofit_mid(state: str) -> float:
    """Numeric net-profit context (percent) recovered from a 52-bin state label.

    The labels are written by model_pick_extras._linucb_state: "netprofit <0%",
    "netprofit 0.25-0.30%", "netprofit >=2.50%". The shared-model policies need a NUMBER, so the
    open bins take the step just outside the grid (one step below 0, one step above the maximum)
    and a closed bin takes its midpoint. Anything unrecognised scores 0.0 rather than raising, so
    an unexpected key can never stop a run.
    """
    nl = os.environ.get("NET_LOSS_STATE", "0").strip().lower() in ("1", "true", "yes")    # ADDED 2026-11-16: net loss margin state (bins 0.05 from -2 to 0)
    step = _env_f("NET_PROFIT_STEP_PCT", _env_f("NET_LOSS_STEP_PCT", 0.1) if nl else 0.1)
    max_pct = _env_f("NET_PROFIT_MAX_PCT", 0.0 if nl else 2.5)
    min_pct = _env_f("NET_PROFIT_MIN_PCT", -2.0 if nl else -0.2)
    s = str(state).split("|")[0].strip()    # drop the optional " | tenor ..." part
    if "<" in s:                      # the open loss bin, e.g. "netprofit <-0.20%"
        return min_pct - 0.5 * step
    if ">=" in s:                     # the open top bin, e.g. "netprofit >=10.00%"
        try:
            top = float(s.split(">=", 1)[1].rstrip("%").strip())
        except ValueError:
            top = max_pct
        return top * 1.25             # a representative value inside an unbounded bin
    try:
        body = s.split("netprofit", 1)[1].strip().rstrip("%")
        lo, hi = body.split("..")     # "-0.20..-0.10", "0.00..0.10"
        return 0.5 * (float(lo) + float(hi))
    except (IndexError, ValueError):
        return 0.0


def state_tenor_mid(state: str) -> float:
    """Average-tenor context (hundreds of days) from the optional " | tenor 50-200" part of a state label.

    ADDED 2026-11-16 per chat ("along with net loss bin value add avg tenor"): TENOR_STATE=1 adds the lender's
    own average recent loan tenor to the state key. The shared-model policies need a NUMBER, so a closed bin takes
    its midpoint (0-50 -> 25 days, 50-200 -> 125, 200-300 -> 250) and the open bin "300+" takes 350 days; the
    result is in units of 100 days. A label without a tenor part (TENOR_STATE off) returns 0.0 - a constant column.
    """
    s = str(state)
    if "| tenor" not in s:
        return 0.0
    body = s.split("| tenor", 1)[1].strip()
    try:
        if body.endswith("+"):
            return float(body[:-1]) * 1.17 / 100.0
        lo, hi = body.split("-")
        return 0.5 * (float(lo) + float(hi)) / 100.0
    except (ValueError, IndexError):
        return 0.0


def _rng(st: dict) -> random.Random:
    """One stable RNG per financier state dict (so a rerun with the same seed repeats exactly)."""
    key = "bandit_rng"
    if key not in st:
        st[key] = random.Random(_env_i("RANDWIN_SEED", 0) + _env_i("BANDIT_SEED", 0) + 90171)
    return st[key]


def _np_rng(st: dict) -> np.random.Generator:
    key = "bandit_np_rng"
    if key not in st:
        st[key] = np.random.default_rng(
            _env_i("RANDWIN_SEED", 0) + _env_i("BANDIT_SEED", 0) + 90171
        )
    return st[key]


def _tie(rate_menu, st: dict) -> dict[float, float]:
    """Cold start: every arm equal, broken only by jitter -> a uniform random draw from the menu."""
    rng = _rng(st)
    return {round(float(r), 6): rng.random() * 1e-9 for r in rate_menu}


# --------------------------------------------------------------------------------------------
# Carried evidence store (ADDED 2026-11-15 per chat: "the q tables should be passed between the
# cells"). UCB1 and LinUCB carry a JSON table between cells; these six policies hold no table at
# all -- they refit from the lender's own loan book every tick -- so what they carry instead is the
# OBSERVATION ROWS (util, net profit, APR, realised profit %). With BANDIT_STATE_PATH set, the rows
# of every finished cell are appended to that CSV and loaded again at the start of the next cell, so
# a policy keeps learning across the grid exactly as LinUCB does. Without it, each cell starts
# empty (the earlier behaviour). BANDIT_STATE_MAX_ROWS caps the file, newest rows kept.
# --------------------------------------------------------------------------------------------
_STORE: dict = {"path": None, "prior": [], "loaded": False, "atexit": False, "seen": []}


def _store_path() -> str | None:
    return os.environ.get("BANDIT_STATE_PATH") or None


def _load_store() -> list[tuple[float, float, float, float, float]]:
    """Rows carried in from earlier cells: [(util, netprofit_pct, apr_pct, profit_pct, tenor_ctx), ...]."""
    if _STORE["loaded"]:
        return _STORE["prior"]
    _STORE["loaded"] = True
    path = _store_path()
    _STORE["path"] = path
    rows: list[tuple[float, float, float, float, float]] = []
    if path and os.path.exists(path):
        try:
            with open(path, newline="", encoding="utf-8") as fh:
                for rec in csv.DictReader(fh):
                    rows.append((float(rec["util"]), float(rec["net_profit_pct"]),
                                 float(rec["apr_pct"]), float(rec["profit_pct"]),
                                 float(rec.get("tenor_ctx") or 0.0)))
            print(f"[bandit_extras] carried {len(rows)} observation row(s) in from {path}",
                  flush=True)
        except (OSError, KeyError, ValueError) as exc:
            print(f"[bandit_extras] could not read {path} ({exc!r}); starting empty", flush=True)
            rows = []
    _STORE["prior"] = rows
    if path and not _STORE["atexit"]:
        _STORE["atexit"] = True
        atexit.register(_save_store)
    return rows


def _save_store() -> None:
    """Write the carried rows plus everything this cell observed, newest last."""
    path = _STORE["path"]
    if not path:
        return
    cap = _env_i("BANDIT_STATE_MAX_ROWS", 50000)
    rows = list(_STORE["prior"])
    for q_loans, profit_pct in _STORE["seen"]:
        try:
            rows.extend(_rows_from_book(q_loans, profit_pct))
        except Exception:   # noqa: BLE001 - a half-torn-down book at exit must not break the save
            continue
    rows = rows[-cap:]
    tmp = f"{path}.tmp"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["util", "net_profit_pct", "apr_pct", "profit_pct", "tenor_ctx"])
            for row in rows:
                writer.writerow([round(row[0], 6), round(row[1], 6), round(row[2], 6),
                                 round(row[3], 6), round(row[4], 6)])
        os.replace(tmp, path)
        print(f"[bandit_extras] saved {len(rows)} observation row(s) to {path}", flush=True)
    except OSError as exc:
        print(f"[bandit_extras] could not save {path} ({exc!r})", flush=True)


def _rows_from_book(q_loans, profit_pct):
    """This cell's own closed loans as (util, netprofit_pct, apr_pct, profit_pct)."""
    out = []
    continuous_context = os.environ.get("MODEL_PICK_ONLINE_POLICY", "").strip().lower() == "neural"
    for (state, rate), loans in q_loans.items():
        binned_p_ctx = state_netprofit_mid(state)
        binned_t_ctx = state_tenor_mid(state)
        rate_f = float(rate)
        for loan, util in loans:
            if getattr(loan, "closed", False):
                p_ctx = (
                    getattr(loan, "_bandit_perf_pct_at_issue", None)
                    if continuous_context else binned_p_ctx
                )
                t_ctx = (
                    getattr(loan, "_bandit_tenor_ctx_at_issue", None)
                    if continuous_context else binned_t_ctx
                )
                if p_ctx is None:
                    p_ctx = binned_p_ctx
                if t_ctx is None:
                    t_ctx = binned_t_ctx
                out.append((float(util), p_ctx, rate_f, float(profit_pct(loan)), t_ctx))
    return out


def _rows_all(q_loans, profit_pct):
    """Every closed loan the lender has recorded, as (util, netprofit_pct, apr_pct, profit_pct).

    q_loans is model_pick_extras' st["online_q_loans"]: {(state_label, rate): [(loan, util), ...]}
    recorded at the moment the loan was WON, so util/state are the context the arm was chosen in.
    """
    carried = _load_store()
    if not any(book is q_loans for book, _ in _STORE["seen"]):
        _STORE["seen"].append((q_loans, profit_pct))
    return list(carried) + _rows_from_book(q_loans, profit_pct)


def _rows_by_arm(state, q_loans, profit_pct):
    """Closed loans of the CURRENT state only, grouped by arm: {rate: [(util, profit_pct), ...]}."""
    out: dict[float, list[tuple[float, float]]] = {}
    _load_store()      # make sure the carried rows are loaded and the save-at-exit hook is registered
    if not any(book is q_loans for book, _ in _STORE["seen"]):
        _STORE["seen"].append((q_loans, profit_pct))   # FIX 2026-11-16: lints never registered its book, so its rows were never carried
    for (s, rate), loans in q_loans.items():
        if s != state:
            continue
        got = [(float(util), float(profit_pct(loan))) for loan, util in loans
               if getattr(loan, "closed", False)]
        if got:
            out.setdefault(round(float(rate), 6), []).extend(got)
    # Carried rows (BANDIT_STATE_PATH) belong to this state when their net-profit context matches
    # the state's own bin midpoint, so lints keeps its per-(state,arm) posterior across cells too.
    mid = state_netprofit_mid(state)
    t_mid = state_tenor_mid(state)
    step = _env_f("NET_PROFIT_STEP_PCT", _env_f("NET_LOSS_STEP_PCT", 0.1))
    for util, p_ctx, apr, prof, t_ctx in _load_store():
        if abs(p_ctx - mid) <= 0.5 * step and abs(t_ctx - t_mid) < 1e-6:
            out.setdefault(round(float(apr), 6), []).append((float(util), float(prof)))
    return out


def _features(util, netprofit, apr, tenor=0.0):
    """Shared-model design row: APR enters linearly AND squared, so one model covers every arm
    and a profit curve that turns over (interest rises with the rate, acceptance falls) can be
    represented. The /10 scaling keeps the squared term on the same order as the other columns."""
    a = apr / 10.0
    return [1.0, util, netprofit, tenor, a, a * a]


def _scale(train: np.ndarray):
    """Standardise feature columns; returns (scaled, transform). A zero-variance column is left
    alone so a run where utilisation never moves cannot produce a divide-by-zero."""
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (train - mu) / sd, lambda z: (z - mu) / sd


# --------------------------------------------------------------------------------------------
# 1. Linear Thompson Sampling -- per (state, arm) ridge posterior, sampled instead of bonused
# --------------------------------------------------------------------------------------------
def _score_lints(state, rate_menu, util_now, q_loans, profit_pct, st):
    by_arm = _rows_by_arm(state, q_loans, profit_pct)
    if sum(len(v) for v in by_arm.values()) < _env_i("BANDIT_MIN_ROWS", 10):
        return _tie(rate_menu, st), []
    v = _env_f("BANDIT_LINTS_V", 0.25)
    ridge = _env_f("MODEL_PICK_LINUCB_RIDGE", 1.0)
    gen = _np_rng(st)
    x_now = np.array([1.0, float(util_now)])
    scores, rows = {}, []
    for rate in rate_menu:
        key = round(float(rate), 6)
        A = ridge * np.eye(2)
        b = np.zeros(2)
        obs = by_arm.get(key, [])
        for util, prof in obs:
            xr = np.array([1.0, float(util)])
            A += np.outer(xr, xr)
            b += prof * xr
        Ainv = np.linalg.inv(A)
        theta_hat = Ainv @ b
        # One posterior draw per arm per tick: theta ~ N(theta_hat, v^2 A^-1).
        cov = (v * v) * Ainv
        theta = gen.multivariate_normal(theta_hat, cov, method="cholesky")
        scores[key] = float(theta @ x_now)
        rows.append((key, len(obs), float(theta_hat @ x_now), scores[key]))
    return scores, rows


# --------------------------------------------------------------------------------------------
# 2. Shared-parameter LinUCB -- one ridge over every arm, APR as a feature
# --------------------------------------------------------------------------------------------
def _score_linucb_shared(state, rate_menu, util_now, q_loans, profit_pct, st):
    rows_all = _rows_all(q_loans, profit_pct)
    if len(rows_all) < _env_i("BANDIT_MIN_ROWS", 10):
        return _tie(rate_menu, st), []
    alpha = _env_f("BANDIT_ALPHA", 0.25)
    ridge = _env_f("MODEL_PICK_LINUCB_RIDGE", 1.0)
    d = 6
    A = ridge * np.eye(d)
    b = np.zeros(d)
    for util, p_ctx, apr, prof, t_ctx in rows_all:
        z = np.array(_features(util, p_ctx, apr, t_ctx))
        A += np.outer(z, z)
        b += prof * z
    Ainv = np.linalg.inv(A)
    theta = Ainv @ b
    p_now = state_netprofit_mid(state)
    t_now = state_tenor_mid(state)
    scores, rows = {}, []
    for rate in rate_menu:
        key = round(float(rate), 6)
        z = np.array(_features(float(util_now), p_now, key, t_now))
        mean = float(theta @ z)
        bonus = float(np.sqrt(max(0.0, z @ Ainv @ z)))
        scores[key] = mean + alpha * bonus
        rows.append((key, len(rows_all), mean, scores[key]))
    return scores, rows


# --------------------------------------------------------------------------------------------
# 3. GP-UCB -- exact Gaussian-process posterior over (util, netprofit, apr)
# --------------------------------------------------------------------------------------------
def _score_gpucb(state, rate_menu, util_now, q_loans, profit_pct, st):
    rows_all = _rows_all(q_loans, profit_pct)
    if len(rows_all) < _env_i("BANDIT_MIN_ROWS", 10):
        return _tie(rate_menu, st), []
    cap = _env_i("BANDIT_GP_MAX_ROWS", 400)
    rows_all = rows_all[-cap:]           # newest rows only: the GP is O(n^3) per tick
    beta = _env_f("BANDIT_BETA", 1.0)
    length = _env_f("BANDIT_GP_LENGTH", 1.0)
    noise = _env_f("BANDIT_GP_NOISE", 0.1)
    X = np.array([[u, p, t, a / 10.0] for u, p, a, _, t in rows_all])
    y = np.array([r[3] for r in rows_all])
    Xs, tf = _scale(X)
    y_mean = y.mean()
    yc = y - y_mean

    def k(a, b):
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-0.5 * d2 / (length * length))

    K = k(Xs, Xs) + noise * np.eye(len(Xs))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        K += 1e-6 * np.eye(len(Xs))
        L = np.linalg.cholesky(K)
    a_vec = np.linalg.solve(L.T, np.linalg.solve(L, yc))
    p_now = state_netprofit_mid(state)
    t_now = state_tenor_mid(state)
    Z = tf(np.array([[float(util_now), p_now, t_now, float(r) / 10.0] for r in rate_menu]))
    Ks = k(Z, Xs)
    mu = Ks @ a_vec + y_mean
    V = np.linalg.solve(L, Ks.T)
    var = np.maximum(0.0, 1.0 - (V * V).sum(axis=0))
    sd = np.sqrt(var)
    scores, rows = {}, []
    for i, rate in enumerate(rate_menu):
        key = round(float(rate), 6)
        scores[key] = float(mu[i] + beta * sd[i])
        rows.append((key, len(rows_all), float(mu[i]), scores[key]))
    return scores, rows


# --------------------------------------------------------------------------------------------
# 4. Random-forest bandit -- spread across trees as the uncertainty
# --------------------------------------------------------------------------------------------
def _score_forest(state, rate_menu, util_now, q_loans, profit_pct, st):
    rows_all = _rows_all(q_loans, profit_pct)
    if len(rows_all) < max(_env_i("BANDIT_MIN_ROWS", 10), 20):
        return _tie(rate_menu, st), []
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:
        return _score_linucb_shared(state, rate_menu, util_now, q_loans, profit_pct, st)
    X = np.array([[u, p, t, a] for u, p, a, _, t in rows_all])
    y = np.array([r[3] for r in rows_all])
    model = RandomForestRegressor(
        n_estimators=_env_i("BANDIT_FOREST_TREES", 60),
        min_samples_leaf=2,
        random_state=_env_i("RANDWIN_SEED", 0) + _env_i("BANDIT_SEED", 0) + 11,
        n_jobs=1,
    )
    model.fit(X, y)
    beta = _env_f("BANDIT_BETA", 1.0)
    p_now = state_netprofit_mid(state)
    Z = np.array([[float(util_now), p_now, state_tenor_mid(state), float(r)] for r in rate_menu])
    per_tree = np.array([est.predict(Z) for est in model.estimators_])
    mu = per_tree.mean(axis=0)
    sd = per_tree.std(axis=0)
    scores, rows = {}, []
    for i, rate in enumerate(rate_menu):
        key = round(float(rate), 6)
        scores[key] = float(mu[i] + beta * sd[i])
        rows.append((key, len(rows_all), float(mu[i]), scores[key]))
    return scores, rows


# --------------------------------------------------------------------------------------------
# 5. KNN bandit -- nearest past contexts per arm, no fitted model
# --------------------------------------------------------------------------------------------
def _score_knn(state, rate_menu, util_now, q_loans, profit_pct, st):
    rows_all = _rows_all(q_loans, profit_pct)
    if len(rows_all) < _env_i("BANDIT_MIN_ROWS", 10):
        return _tie(rate_menu, st), []
    alpha = _env_f("BANDIT_ALPHA", 0.25)
    k = _env_i("BANDIT_KNN_K", 10)
    p_now = state_netprofit_mid(state)
    # Scale the two context columns so neither dominates the distance.
    t_now = state_tenor_mid(state)
    ctx = np.array([[u, p, t] for u, p, _, _, t in rows_all])
    sd = ctx.std(axis=0)
    sd[sd < 1e-9] = 1.0
    by_rate: dict[float, list[tuple[float, float]]] = {}
    for u, p, a, prof, t in rows_all:
        d = math.sqrt(((u - float(util_now)) / sd[0]) ** 2 + ((p - p_now) / sd[1]) ** 2
                      + ((t - t_now) / sd[2]) ** 2)
        by_rate.setdefault(round(float(a), 6), []).append((d, prof))
    scores, rows = {}, []
    for rate in rate_menu:
        key = round(float(rate), 6)
        obs = sorted(by_rate.get(key, []))[:k]
        n = len(obs)
        if n == 0:
            # Never tried here: score it as an optimistic unknown so it still gets explored.
            mean, bonus = 0.0, alpha * 2.0
        else:
            mean = sum(p for _, p in obs) / n
            bonus = alpha / math.sqrt(n)
        scores[key] = mean + bonus
        rows.append((key, n, mean, scores[key]))
    return scores, rows


# --------------------------------------------------------------------------------------------
# 6. Neural bandit -- bootstrap ensemble of small MLPs
# --------------------------------------------------------------------------------------------
def _score_neural(state, rate_menu, util_now, q_loans, profit_pct, st):
    rows_all = _rows_all(q_loans, profit_pct)
    if len(rows_all) < max(_env_i("BANDIT_MIN_ROWS", 10), 40):
        return _tie(rate_menu, st), []
    try:
        from sklearn.neural_network import MLPRegressor
    except ImportError:
        return _score_linucb_shared(state, rate_menu, util_now, q_loans, profit_pct, st)
    n_models = _env_i("BANDIT_NEURAL_MODELS", 3)
    hidden = _env_i("BANDIT_NEURAL_HIDDEN", 16)
    beta = _env_f("BANDIT_BETA", 1.0)
    X = np.array([[u, p, t, a / 10.0] for u, p, a, _, t in rows_all])
    y = np.array([r[3] for r in rows_all])
    Xs, tf = _scale(X)
    gen = _np_rng(st)
    p_now = float(st.get("bandit_current_perf_pct", state_netprofit_mid(state)))
    t_now = float(st.get("bandit_current_tenor_ctx", state_tenor_mid(state)))
    Z = tf(np.array([[float(util_now), p_now, t_now, float(r) / 10.0] for r in rate_menu]))
    preds = []
    for m in range(n_models):
        idx = gen.integers(0, len(Xs), len(Xs))     # bootstrap resample -> ensemble spread
        net = MLPRegressor(
            hidden_layer_sizes=(hidden,),
            max_iter=400,
            random_state=_env_i("RANDWIN_SEED", 0) + _env_i("BANDIT_SEED", 0) + m,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # max_iter ConvergenceWarning is harmless here
                net.fit(Xs[idx], y[idx])
        except Exception:
            continue
        preds.append(net.predict(Z))
    if not preds:
        return _score_linucb_shared(state, rate_menu, util_now, q_loans, profit_pct, st)
    P = np.array(preds)
    mu = P.mean(axis=0)
    sd = P.std(axis=0) if len(preds) > 1 else np.zeros_like(mu)
    scores, rows = {}, []
    for i, rate in enumerate(rate_menu):
        key = round(float(rate), 6)
        scores[key] = float(mu[i] + beta * sd[i])
        rows.append((key, len(rows_all), float(mu[i]), scores[key]))
    return scores, rows


_SCORERS = {
    "lints": _score_lints,
    "linucb_shared": _score_linucb_shared,
    "gpucb": _score_gpucb,
    "forest": _score_forest,
    "knn": _score_knn,
    "neural": _score_neural,
}


def score_arms(policy, state, rate_menu, util_now, q_loans, profit_pct, st):
    """Score every arm of the menu for one decision tick.

    policy      one of POLICIES (MODEL_PICK_ONLINE_POLICY)
    state       the 52-bin net-profit label of the current context
    rate_menu   the APR menu (3..30 by default)
    util_now    30-day average utilisation, the continuous half of the context
    q_loans     st["online_q_loans"]: {(state, rate): [(loan, util_at_win), ...]}
    profit_pct  callable(loan) -> realised profit as % of principal (the reward)
    st          the financier's ModelPick state dict (used only to keep RNGs stable)

    Returns ({rate: score}, [(rate, n_obs, mean_estimate, score), ...]) -- the second value is for
    the per-tick CSV log, so a run can be audited arm by arm like LinUCB's linucb_table.csv.
    Any failure inside a scorer falls back to the cold-start tie rather than killing the run:
    a bandit that cannot score must still quote something.
    """
    fn = _SCORERS.get(policy)
    if fn is None:
        return _tie(rate_menu, st), []
    try:
        scores, rows = fn(state, rate_menu, util_now, q_loans, profit_pct, st)
    except Exception as exc:   # never let a scorer stop a 1000-day run
        print(f"[bandit_extras] {policy} scoring failed ({exc!r}); drawing at random this tick",
              flush=True)
        return _tie(rate_menu, st), []
    if not scores:
        return _tie(rate_menu, st), []
    # Tiny jitter so exactly-tied arms (a fresh state, or a flat model) are a random draw.
    rng = _rng(st)
    return {r: v + rng.random() * 1e-9 for r, v in scores.items()}, rows

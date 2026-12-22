"""ROLLRATE MODEL LENDER (ADDED 2026-11-16 per chat: "i need to do a 40M shock 0.4 test with this
learner as lender along with fixed 6 and 12").

Fin_RollRateModel quotes its APR from a model ALREADY TRAINED offline on the KNN table
(train_rollrate_offline_model.py -> rollrate_offline_*_model.joblib, a bundle holding knn, ridge, gp,
rf, linear and gbm fitted on every row). Nothing is learned inside the run, so it is as cheap as a
fixed-rate lender: one feature computation and one model.predict() every REFRESH days.

Every REFRESH days (default 30, from START_DAY = 60) it builds the SAME two features the table uses,
pooled over every lender in the market:
    util_avg             = mean daily utilization over the trailing 30 days
    net_profit_ratio_pct = 100 * sum(profit) / sum(principal) of loans CLOSED in the trailing 30 days,
                           defaults included (profit = interest + penalty - unpaid principal)
asks the chosen model for the best rate and quotes it (clamped to [3, 30]) until the next refresh.
Before START_DAY there is no 30-day history, so it quotes START_APR (default 15).

Install with run_stage1_base_rate.py (the env var's PRESENCE adds the lender Fin_RollRateModel):
    ROLLRATE_MODEL_JOBLIB=<path to rollrate_offline_*_model.joblib>
    ROLLRATE_MODEL_NAME=knn|gbm|rf|linear|ridge|gp     (default knn)
    ROLLRATE_MODEL_REFRESH=30  ROLLRATE_MODEL_START_DAY=60  ROLLRATE_MODEL_START_APR=15
    ROLLRATE_MODEL_WINDOW=30
    ROLLRATE_MODEL_ADAPT=1 ROLLRATE_MODEL_STEP=0.5 ROLLRATE_MODEL_MIN_ISSUED=5   (adaptive hill-climb, see update_apr)
Each daily history row gets "rollrate_model_feat_util", "rollrate_model_feat_profit" and
"rollrate_model_rate" so a run shows what it saw and quoted.
"""
from __future__ import annotations

import os

import numpy as np

import egt_apr_simulation as sim

_INSTALLED = False
RATE_MIN, RATE_MAX = 3.0, 30.0


def _profit(loan) -> float:
    loss = max(0.0, loan.principal - loan.total_principal_paid)
    return float(loan.total_interest_paid + loan.total_penalty_paid - loss)


def _shortfall(loans, prior: float = 0.008) -> float:
    """ADDED 2026-11-16: how far a loan's REAL profit falls short of its projected interest, as a share of principal, on this
    lender's closed loans (defaults, late penalties and all). Used to turn a projected interest into an EXPECTED profit for loans
    that are still open. Before any loan has closed it returns PRIOR (about 0.8% of principal)."""
    p = sum(float(l.principal) for l in loans if l.closed_day is not None)
    if p <= 0:
        return prior
    gap = sum(float(l.projected_interest_at_issue) - _profit(l) for l in loans if l.closed_day is not None)
    return gap / p


def _pooled_features(market, day: int, window: int) -> tuple[float, float]:
    lo = day - window
    utils, psum, profit = [], 0.0, 0.0
    for fin in market:
        for row in fin.history:
            if lo <= row["day"] < day:
                utils.append(float(row["utilization"]))
        for loan in fin.loans:
            cd = loan.closed_day
            if cd is not None and lo <= cd < day:
                psum += float(loan.principal)
                profit += _profit(loan)
    util_avg = float(np.mean(utils)) if utils else 0.0
    net_pct = 100.0 * profit / psum if psum > 0 else 0.0
    return util_avg, net_pct


def install(joblib_path: str | None = None) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    import joblib

    path = joblib_path or os.environ.get("ROLLRATE_MODEL_JOBLIB")
    if not path or not os.path.exists(path):
        raise SystemExit(f"ROLLRATE_MODEL_JOBLIB not found: {path!r}")
    bundle = joblib.load(path)
    name = os.environ.get("ROLLRATE_MODEL_NAME", "knn")
    if name not in bundle:
        raise SystemExit(f"model '{name}' not in {path}; has {[k for k in bundle if k not in ('features', 'n_train_rows')]}")
    model = bundle[name]
    feats = list(bundle.get("features", ["util_avg", "net_profit_ratio_pct"]))
    if feats != ["util_avg", "net_profit_ratio_pct"]:
        raise SystemExit(f"{path} was trained on {feats}, expected ['util_avg', 'net_profit_ratio_pct']")
    refresh = int(os.environ.get("ROLLRATE_MODEL_REFRESH", "30"))
    window = int(os.environ.get("ROLLRATE_MODEL_WINDOW", "30"))
    start_day = int(os.environ.get("ROLLRATE_MODEL_START_DAY", "60"))
    start_apr = float(os.environ.get("ROLLRATE_MODEL_START_APR", "15"))
    rate_log = os.environ.get("ROLLRATE_MODEL_RATE_LOG", "")
    max_step = float(os.environ.get("ROLLRATE_MODEL_MAX_STEP", "0"))      # >0: variable step (large when own profit is volatile, small when stable)
    min_step = float(os.environ.get("ROLLRATE_MODEL_MIN_STEP", "0.25"))
    warmup = int(os.environ.get("ROLLRATE_MODEL_WARMUP", "3"))            # first decisions always use MAX_STEP
    var_ref = float(os.environ.get("ROLLRATE_MODEL_VAR_REF", "0.5"))      # coefficient of variation that earns the full MAX_STEP
    stab_u = float(os.environ.get("ROLLRATE_MODEL_STAB_UTIL", "0.02"))     # feature variability (std over last 5 readings) below which the market counts as stable
    stab_n = float(os.environ.get("ROLLRATE_MODEL_STAB_NET", "0.05"))
    chg_u = float(os.environ.get("ROLLRATE_MODEL_CHG_UTIL", "0.05"))       # a bigger move than this in util (std over 5 readings) turns expected profit back on
    chg_n = float(os.environ.get("ROLLRATE_MODEL_CHG_NET", "0.10"))
    stab_runs = int(os.environ.get("ROLLRATE_MODEL_STAB_RUNS", "3"))       # stable this many decisions in a row => drop the expected-profit logic
    expected_on = os.environ.get("ROLLRATE_MODEL_EXPECTED", "0") == "1"   # 0 (default): no expected profit anywhere; 1: old hint
    bid_window = int(os.environ.get("ROLLRATE_MODEL_BID_WINDOW", "10"))    # days over which the number of bids won is compared with the days before
    bid_tol = float(os.environ.get("ROLLRATE_MODEL_BID_TOL", "0.10"))      # a change in bids of this size (10%) moves the rate up or down
    quiet_days = int(os.environ.get("ROLLRATE_MODEL_QUIET_DAYS", "0"))   # no "go cheaper" before this day (market still starting up)
    var_stop = float(os.environ.get("ROLLRATE_MODEL_VAR_STOP", "0.10"))     # start phase ends when util/net variability (std/mean) is at most this
    stop_on = os.environ.get("ROLLRATE_MODEL_STOP_ON", "any")              # "any" = either feature settled is enough; "both" = both must be
    fit_start = int(os.environ.get("ROLLRATE_MODEL_FIT_START", "20"))      # first day the learner may use its memory (before: start rate, go down if no bids)
    mature_age = int(os.environ.get("ROLLRATE_MODEL_MATURE_AGE", "50"))    # a period's loans count as finished this many days after it ends
    min_mature = int(os.environ.get("ROLLRATE_MODEL_MIN_MATURE", "5"))
    slow_days = int(os.environ.get("ROLLRATE_MODEL_SLOW_DAYS", "30"))     # 0 = decide every REFRESH days
    product_mode = os.environ.get("ROLLRATE_MODEL_PRODUCT", "0") == "1"      # ADDED 2026-11-16: hill-climb on (own net margin x own util)
    pm_step0 = float(os.environ.get("ROLLRATE_MODEL_PRODUCT_STEP", "2"))      # first rate move (points); halves after a worse result, never below PRODUCT_MIN_STEP
    pm_min_step = float(os.environ.get("ROLLRATE_MODEL_PRODUCT_MIN_STEP", "1"))
    pm_wait = int(os.environ.get("ROLLRATE_MODEL_PRODUCT_WAIT", "3"))
    pm_look = int(os.environ.get("ROLLRATE_MODEL_PRODUCT_LOOKBACK", "0")) or refresh   # days of own loans/util measured at each decision         # holds at the best rate before it probes again
    util_ctrl = os.environ.get("ROLLRATE_MODEL_UTIL_CTRL", "0") == "1"
    util_gain = float(os.environ.get("ROLLRATE_MODEL_UTIL_GAIN", "8"))     # rate points per 1.0 of util error
    util_step = float(os.environ.get("ROLLRATE_MODEL_UTIL_STEP", "1.5"))   # max rate move per decision
    util_min = float(os.environ.get("ROLLRATE_MODEL_UTIL_MIN", "6"))
    util_max = float(os.environ.get("ROLLRATE_MODEL_UTIL_MAX", "20"))
    own_feat = os.environ.get("ROLLRATE_MODEL_OWN_FEATURES", "1") == "1"
    ret_window = int(os.environ.get("ROLLRATE_MODEL_RET_WINDOW", "30"))     # ADDED 2026-11-16 ("30 day returns"): returns are measured over this many days (5 = old behaviour)     # finished periods needed before the fit is used
    init_rate = float(os.environ.get("ROLLRATE_MODEL_INIT_RATE", "0"))   # >0 with ADAPT=1: start here and ignore the model
    adapt = os.environ.get("ROLLRATE_MODEL_ADAPT", "0") == "1"   # 1 = model gives only the START rate, then hill-climb on own results
    step = float(os.environ.get("ROLLRATE_MODEL_STEP", "0.5"))    # rate change per decision, in APR points
    min_issued = int(os.environ.get("ROLLRATE_MODEL_MIN_ISSUED", "5"))  # fewer own loans than this in a period => lower the rate

    sim.VALID_APR_STRATEGIES.add("rollrate_model")
    original = sim.Financier.update_apr

    def update_apr(self, current_day, *args, **kwargs):
        result = original(self, current_day, *args, **kwargs)
        if self.apr_strategy == "rollrate_model":
            st = self.__dict__.setdefault("_rollrate_model_state", {
                "rate": start_apr, "bucket": -1, "last_day": -1, "util": None, "net": None})
            day = int(current_day)
            if day != st["last_day"]:                 # once a day, not once per bid
                st["last_day"] = day
                if day >= start_day:
                    bucket = (day - start_day) // max(1, refresh)
                    if bucket != st["bucket"]:
                        first = st["bucket"] < 0
                        st["bucket"] = bucket
                        market = getattr(self, "_market_financiers", [self])
                        if own_feat:     # ADDED 2026-11-16 ("features from this lender only"): own utilization and own net profit ratio
                            market = [self]
                        u, n = _pooled_features(market, day, window)
                        own_profit = own_ret = own_issued = float("nan")
                        pred = float("nan")
                        if product_mode and not first:
                            # ADDED 2026-11-16 ("raise util only while margin x util keeps rising"): every REFRESH days the lender measures, for the
                            # loans it ISSUED during the period that have closed by now, its OWN net margin (profit / principal, %) and its OWN util
                            # over the period; P = margin x util. It moves the rate by STEP in one direction (down first: a lower rate raises util);
                            # if P rises it keeps going, if P falls it goes back to the best rate and tries the other side with half the step
                            # (not below PRODUCT_MIN_STEP). After a worse result on both sides at the smallest step it stays at the best rate for
                            # PRODUCT_WAIT periods, re-measures it, and probes again.
                            pm = st.setdefault("pm", {"best_rate": st["rate"], "best_P": None, "dir": -1, "step": pm_step0, "worse": 0, "wait": 0, "tried": []})
                            coh = [l for l in self.loans if day - pm_look <= l.start_day < day]
                            dn = [l for l in coh if l.closed_day is not None]
                            pr_ = float(sum(l.principal for l in dn))
                            marg = 100.0 * float(sum(_profit(l) for l in dn)) / pr_ if pr_ > 0 else 0.0
                            ru = [float(r_["utilization"]) for r_ in self.history if day - pm_look <= r_["day"] < day]
                            own_u = float(np.mean(ru)) if ru else 0.0
                            P = marg * own_u if len(coh) >= min_issued else 0.0
                            pm["tried"].append((day, st["rate"], own_u, marg, P))
                            mode_, new = "pm_hold", st["rate"]
                            if pm["best_P"] is None:                                   # first measurement: start probing downward
                                pm["best_rate"], pm["best_P"] = st["rate"], P
                                new, mode_ = st["rate"] + pm["dir"] * pm["step"], "pm_probe"
                            elif pm["wait"] > 0:                                       # settled: stay, re-measure the best rate
                                pm["wait"] -= 1; pm["best_P"] = P if st["rate"] == pm["best_rate"] else pm["best_P"]
                                mode_ = "pm_settled"
                                if pm["wait"] == 0:
                                    pm["dir"], pm["worse"] = -pm["dir"], 0
                                    new, mode_ = pm["best_rate"] + pm["dir"] * pm["step"], "pm_reprobe"
                            elif P > pm["best_P"]:                                     # better: keep going the same way
                                pm["best_rate"], pm["best_P"], pm["worse"] = st["rate"], P, 0
                                new, mode_ = st["rate"] + pm["dir"] * pm["step"], "pm_keep_going"
                            else:                                                      # worse: back to the best rate, other side, smaller step
                                pm["worse"] += 1
                                if pm["worse"] >= 2 and pm["step"] <= pm_min_step + 1e-9:
                                    pm["wait"] = pm_wait
                                    new, mode_ = pm["best_rate"], "pm_settle"
                                else:
                                    pm["dir"] = -pm["dir"]; pm["step"] = max(pm_min_step, pm["step"] / 2)
                                    new, mode_ = pm["best_rate"] + pm["dir"] * pm["step"], "pm_revert"
                            st["rate"] = float(min(RATE_MAX, max(RATE_MIN, new)))
                            st["mode"], st["step"], st["mature_n"], st["exp_profit"] = mode_, pm["step"], len(pm["tried"]), P
                            own_issued = len(coh); own_ret = marg
                        elif util_ctrl and not first:
                            # ADDED 2026-11-16 ("model of ideal util per net margin: the max util it can safely go"): hold own util at
                            # TARGET = clip(0.58 + 0.5 * market_net%, 0.40, 0.90) (poly-2 fit on 848 lender-windows). Util above target ->
                            # raise the rate (win fewer loans); below -> lower it. No loans won -> lower.
                            target = float(min(0.90, max(0.40, 0.58 + 0.5 * n)))
                            ru = [float(r_["utilization"]) for r_ in self.history if day - refresh <= r_["day"] < day]
                            own_u = float(np.mean(ru)) if ru else 0.0
                            own_issued = int(sum(1 for l in self.loans if day - refresh <= l.start_day < day))
                            err = own_u - target
                            if own_issued < min_issued:
                                delta, mode_ = -util_step, "down"
                            elif abs(err) <= 0.03:
                                delta, mode_ = 0.0, "hold"
                            else:
                                delta, mode_ = float(np.clip(util_gain * err, -util_step, util_step)), ("util_up" if err > 0 else "util_down")
                            st["rate"] = float(min(util_max, max(util_min, st["rate"] + delta)))
                            st["mode"], st["step"], st["mature_n"], st["exp_profit"] = mode_, abs(delta), 0, target
                        elif (not adapt) or first:
                            # plain mode: the model sets the rate every time; adaptive mode: the model sets only the START rate
                            pred = float(model.predict(np.array([[u, n]]))[0])
                            st["rate"] = float(min(RATE_MAX, max(RATE_MIN, pred)))
                            if adapt and init_rate > 0:       # ADDED 2026-11-16 ("forget knn model, it starts 12"): fixed start rate, no model
                                st["rate"] = float(min(RATE_MAX, max(RATE_MIN, init_rate)))
                            st.setdefault("dir", -1)
                            st.setdefault("prev_obj", None)
                        else:
                            # ADDED 2026-11-16 ("start 15 for 50 days, go down if no bids; the adaptive learner notes features,
                            # rate and returns from the beginning; large swings while returns are volatile, fine-tune when stable"):
                            # MEMORY LEARNER (no RL). Every REFRESH days it
                            #   1. closes the period that just ended and stores (rate quoted, util, net, period dates);
                            #   2. looks at its own loans: closed profit/return in the period, loans issued;
                            #   3. decides the next rate:  loans issued < MIN_ISSUED -> go down (not winning bids);
                            #      after FIT_START days with >= MIN_MATURE mature cohorts -> fit profit ~ rate, rate^2, util, net on the
                            #      memory (recent periods weighted more) and move to the best rate within +-step of the current one;
                            #      otherwise hold the rate.
                            lo = day - refresh
                            closed = [l for l in self.loans if l.closed_day is not None and max(0, day - max(ret_window, refresh)) <= l.closed_day < day]
                            own_profit = float(sum(_profit(l) for l in closed))
                            psum = float(sum(l.principal for l in closed))
                            own_ret = 100.0 * own_profit / psum if psum > 0 else 0.0
                            own_issued = int(sum(1 for l in self.loans if lo <= l.start_day < day))
                            cur = st.get("cur")
                            if cur is not None:
                                cur.update(end=day, own_profit=own_profit, own_ret=own_ret, issued=own_issued)
                                st.setdefault("memory", []).append(cur)
                            hist = st.setdefault("hist", [])
                            hist.append(own_profit)
                            # variable step: coefficient of variation of the last 4 periods' own closed profit
                            cur_step = step
                            if max_step > 0:
                                last = hist[-4:]
                                mean = abs(float(np.mean(last)))
                                cv = float(np.std(last)) / mean if mean > 0 and len(last) >= 2 else 1.0
                                nfit = st.get("nfit", 0)
                                cur_step = max_step if nfit < warmup else min(max_step, max(min_step, max_step * cv / var_ref))
                            # feature variability (ADDED 2026-11-16): std of util and net over the last 5 readings.
                            #   small for STAB_RUNS decisions in a row  -> expected-profit logic OFF (only real closed-loan profit is used)
                            #   big (>= CHG_UTIL or CHG_NET)           -> expected-profit logic back ON, starting from projected profit
                            mem0 = st.get("memory", [])
                            fu = [r_["u"] for r_ in mem0[-4:]] + [u]
                            fn = [r_["n"] for r_ in mem0[-4:]] + [n]
                            st["fstd_u"], st["fstd_n"] = float(np.std(fu)), float(np.std(fn))
                            if len(fu) >= 4 and st["fstd_u"] < stab_u and st["fstd_n"] < stab_n:
                                st["stab_runs"] = st.get("stab_runs", 0) + 1
                            else:
                                st["stab_runs"] = 0
                            # ADDED 2026-11-16 ("until there is no major variability in BOTH features, take expected profit as a hint"):
                            # the expected-profit hint stays on while util or net still varies, and is dropped for good only when both
                            # have been steady for STAB_RUNS decisions AND enough finished periods exist to learn from real profit alone.
                            n_real = 0
                            for rec_ in mem0:
                                if rec_["end"] > day - mature_age:
                                    continue
                                coh_ = [l for l in self.loans if rec_["start"] <= l.start_day < rec_["end"]]
                                if len(coh_) >= min_issued and sum(1 for l in coh_ if l.closed_day is not None) >= 0.7 * len(coh_):
                                    n_real += 1
                            st["n_real"] = n_real
                            if st["stab_runs"] >= stab_runs and n_real >= min_mature:
                                st["expected_off"] = True
                            if st["fstd_u"] >= chg_u or st["fstd_n"] >= chg_n:
                                st["expected_off"] = False
                            # expected (projected) profit of the loans this lender won in the period just ended
                            sf0 = _shortfall(self.loans)
                            exp_profit = float(sum(l.projected_interest_at_issue - sf0 * l.principal
                                                   for l in self.loans if lo <= l.start_day < day))
                            st["exp_profit"] = exp_profit
                            # ADDED 2026-11-16 ("check the number of bids it got in the last 10 days; if it varies by 10% it should move
                            # up or down accordingly"): bids won in the last BID_WINDOW days vs the BID_WINDOW days before.
                            #   fewer by >= 10% -> the rate is too dear, move DOWN;  more by >= 10% -> room to charge more, move UP.
                            n_now = sum(1 for l in self.loans if day - bid_window <= l.start_day < day)
                            n_prev = sum(1 for l in self.loans if day - 2 * bid_window <= l.start_day < day - bid_window)
                            bid_chg = (n_now - n_prev) / n_prev if n_prev >= min_issued else 0.0
                            bid_dir = -1 if bid_chg <= -bid_tol else (1 if bid_chg >= bid_tol else 0)
                            st["bid_chg"], st["bid_dir"] = bid_chg, bid_dir
                            # CHANGED 2026-11-16 ("this should stop when the variability in any of the features is only 10 percent"):
                            # the bids-only start phase no longer ends on a fixed day. It ends (for good) once, after FIT_START days, the
                            # relative variability (std / mean over the last 5 readings) of util or net is <= VAR_STOP (10%).
                            mu_u, mu_n = float(np.mean(fu)), float(np.mean(fn))
                            cv_u = float(np.std(fu)) / abs(mu_u) if abs(mu_u) > 1e-9 else float("inf")
                            cv_n = float(np.std(fn)) / abs(mu_n) if abs(mu_n) > 1e-9 else float("inf")
                            st["cv_u"], st["cv_n"] = cv_u, cv_n
                            ok_u, ok_n = cv_u <= var_stop, cv_n <= var_stop
                            settled_now = (ok_u and ok_n) if stop_on == "both" else (ok_u or ok_n)
                            if not st.get("settled") and day >= fit_start and len(fu) >= 5 and settled_now:
                                st["settled"] = True
                                st["settle_day"] = day
                            # ADDED 2026-11-16 ("decide only every 30 days, observe returns after loans mature, once util changes little"):
                            # after the start phase, a decision is taken only every SLOW_DAYS days; in between the rate is held.
                            wait = bool(st.get("settled") and slow_days > 0 and (day - st["settle_day"]) % slow_days >= refresh)
                            early = not st.get("settled", False)
                            ehist = st.setdefault("ehist", [])
                            ehist.append(exp_profit)
                            if early and max_step > 0:
                                last = ehist[-4:]
                                mean = abs(float(np.mean(last)))
                                cv = float(np.std(last)) / mean if mean > 0 and len(last) >= 2 else 1.0
                                cur_step = max_step if len(ehist) <= warmup else min(max_step, max(min_step, max_step * cv / var_ref))
                            mode = "hold"
                            mature_n = 0
                            new_rate = st["rate"]
                            if wait:
                                mode = "wait"
                            elif own_issued < min_issued:
                                if day >= quiet_days:           # the first days have no borrowers yet: do not read "no loans" as a signal
                                    mode = "down"               # not winning bids -> go cheaper
                                    new_rate = st["rate"] - cur_step
                            elif early:
                                # CHANGED 2026-11-16 ("initially start at 15; if no bids go down; if it wins bids and they vary by a wide
                                # margin it should move"): before FIT_START the rate follows the BIDS only -- no loans: lower it (above);
                                # loans won but bids fell/rose by >= BID_TOL against the previous BID_WINDOW days: move down/up; else hold 15.
                                if bid_dir != 0:
                                    mode = "bids_down" if bid_dir < 0 else "bids_up"
                                    new_rate = st["rate"] + bid_dir * cur_step
                            # REMOVED 2026-11-16 ("remove expected profit condition"): the rule "wins loans but projected profit <= 0 -> go up"
                            elif day >= fit_start:
                                # ADDED 2026-11-16 ("use expected profit if it won loans, later replace it with the real reward, and once the
                                # feature changes are small remove the expected-profit logic; check the variability of the features"):
                                # a period's value = for each loan issued in it, the REAL profit if the loan has closed, otherwise the
                                # EXPECTED profit (projected interest minus the loss rate seen so far on this lender's closed loans).
                                # Once util and net have varied little for STAB_RUNS decisions in a row, the expected part is switched
                                # off for good and only real, closed-loan profit (mature periods) is used.
                                mem = st.get("memory", [])
                                # REMOVED 2026-11-16 ("remove expected profit"): by default the fit learns from REAL closed-loan profit only.
                                # Set ROLLRATE_MODEL_EXPECTED=1 to bring the old expected-profit hint (with its on/off rules) back.
                                use_exp = expected_on and not st.get("expected_off", False)
                                sf_all = _shortfall(self.loans)
                                rows = []
                                m_ = max(1, int(round(ret_window / refresh)))
                                for k_ in range(m_ - 1, len(mem)):
                                    recs = mem[k_ - m_ + 1:k_ + 1]
                                    w_start, w_end = recs[0]["start"], recs[-1]["end"]
                                    cohort = [l for l in self.loans if w_start <= l.start_day < w_end]
                                    if len(cohort) < min_issued * m_ / 2.0:
                                        continue
                                    done = [l for l in cohort if l.closed_day is not None]
                                    pr_ = float(sum(l.principal for l in cohort))
                                    if pr_ <= 0:
                                        continue
                                    if use_exp:
                                        val = float(sum(_profit(l) for l in done)) + float(sum(
                                            l.projected_interest_at_issue - sf_all * l.principal
                                            for l in cohort if l.closed_day is None))
                                    else:
                                        if w_end > day - mature_age or len(done) < 0.7 * len(cohort):
                                            continue
                                        val = float(sum(_profit(l) for l in done))
                                    val = 100.0 * val / pr_          # 30-day RETURN (%), not absolute profit
                                    rows.append((float(np.mean([r_["rate"] for r_ in recs])), float(np.mean([r_["u"] for r_ in recs])),
                                                 float(np.mean([r_["n"] for r_ in recs])), val, w_end))
                                mature_n = len(rows)
                                rate_spread = float(np.std([r_[0] for r_ in rows])) if rows else 0.0
                                if mature_n >= min_mature and rate_spread < 0.5:
                                    # memory has seen (almost) one rate only -> a fit would be guesswork; probe up and down instead
                                    st["probe"] = -st.get("probe", 1)
                                    mode = "explore"
                                    new_rate = st["rate"] + st["probe"] * min(cur_step, 1.5)
                                elif mature_n >= min_mature:
                                    cur_step = min(cur_step, 2.0)   # never jump far on a thin memory
                                    A = np.array([[r_, r_ * r_, u_, n_] for r_, u_, n_, _, _ in rows], dtype=float)
                                    yv = np.array([p_ for _, _, _, p_, _ in rows], dtype=float)
                                    wv = np.array([0.97 ** ((day - e_) / refresh) for *_, e_ in rows], dtype=float)
                                    mu, sd = A.mean(0), A.std(0) + 1e-9
                                    ym, ys = yv.mean(), yv.std() + 1e-9
                                    Z = np.c_[np.ones(len(A)), (A - mu) / sd]
                                    W = np.diag(wv)
                                    beta = np.linalg.solve(Z.T @ W @ Z + 0.1 * np.eye(Z.shape[1]), Z.T @ W @ ((yv - ym) / ys))
                                    cand = np.arange(max(RATE_MIN, st["rate"] - cur_step), min(RATE_MAX, st["rate"] + cur_step) + 1e-9, 0.25)
                                    Zc = np.c_[np.ones(len(cand)), (np.c_[cand, cand * cand, np.full_like(cand, u), np.full_like(cand, n)] - mu) / sd]
                                    pc = Zc @ beta
                                    if bid_dir < 0:                # bids fell -> only cheaper rates allowed
                                        keep = cand <= st["rate"] + 1e-9
                                    elif bid_dir > 0:              # bids rose -> only dearer rates allowed
                                        keep = cand >= st["rate"] - 1e-9
                                    else:
                                        keep = np.ones(len(cand), dtype=bool)
                                    if keep.any():
                                        cand, pc = cand[keep], pc[keep]
                                    new_rate = float(cand[int(np.argmax(pc))])
                                    if bid_dir != 0 and (new_rate - st["rate"]) * bid_dir <= 0:
                                        new_rate = st["rate"] + bid_dir * min_step   # follow the bids by at least the smallest step
                                    mode = "fit"
                                    st["nfit"] = st.get("nfit", 0) + 1
                            st["dir"] = 1 if new_rate > st["rate"] else (-1 if new_rate < st["rate"] else 0)
                            st["step"], st["mode"], st["mature_n"] = cur_step, mode, mature_n
                            st["rate"] = float(min(RATE_MAX, max(RATE_MIN, new_rate)))
                        st["cur"] = {"start": day, "rate": st["rate"], "u": u, "n": n}
                        st["util"], st["net"] = u, n
                        rate_delta = st["rate"] - st.get("last_logged", st["rate"])    # how much the rate moved at this decision
                        st["last_logged"] = st["rate"]
                        st["rate_delta"] = rate_delta
                        if rate_log:
                            new = not os.path.exists(rate_log)
                            with open(rate_log, "a", encoding="utf-8") as fh:
                                if new:
                                    fh.write("day,util_avg,net_profit_ratio_pct,model_prediction,own_closed_profit,own_return_pct,own_loans_issued,direction,step,mode,cohorts_used,uses_expected_profit,projected_profit,feat_std_util,feat_std_net,bids_change,bid_signal,start_phase,cv_util,cv_net,rate_change,quoted_rate\n")
                                fh.write(f"{day},{u:.5f},{n:.5f},{pred:.4f},{own_profit:.2f},{own_ret:.4f},{own_issued},{st.get('dir', 0)},{st.get('step', 0):.3f},{st.get('mode', 'start')},{st.get('mature_n', 0)},{int(not st.get('expected_off', False))},{st.get('exp_profit', float('nan')):.0f},{st.get('fstd_u', float('nan')):.4f},{st.get('fstd_n', float('nan')):.4f},{st.get('bid_chg', float('nan')):.3f},{st.get('bid_dir', 0)},{int(not st.get('settled', False))},{st.get('cv_u', float('nan')):.3f},{st.get('cv_n', float('nan')):.3f},{st['rate_delta']:.3f},{st['rate']:.4f}\n")
            self.base_apr = sim.clamp(st["rate"], self.min_offer_apr, self.max_offer_apr)
            if self.history:
                self.history[-1]["new_apr"] = self.base_apr
                self.history[-1]["apr_strategy"] = self.apr_strategy
                self.history[-1]["rollrate_model_rate"] = st["rate"]
                self.history[-1]["rollrate_model_feat_util"] = st["util"]
                self.history[-1]["rollrate_model_feat_profit"] = st["net"]
        return result

    sim.Financier.update_apr = update_apr
    print(f"ROLLRATE MODEL lender installed: model '{name}' from {path}; refresh {refresh}d from day "
          f"{start_day}, window {window}d, start APR {start_apr:g}%, rate range [{RATE_MIN:g}, {RATE_MAX:g}].",
          flush=True)

#!/usr/bin/env python
"""Does federation help when borrowers change and lenders use only RECENT loans? (2026-12-16)

Offline replay of the loan logs of run_loanlog_defaults.py. Rules (fixed before any test run):
- A lender sees only ITS OWN loans.
- Inputs of a loan, at the day it starts: this lender's loans to this wholesaler closed in the last W days:
  share of them defaulted (a COUNT share) and log(1 + their number).
- Every 90 days each lender refits a logistic model on its own loans closed in the last W days (or on its last 90 loans),
  and uses it for the loans starting in the next 90 days. Nothing later than the refit day is used.
- W = 100 days, with the last 90 loans, decayed loans (half-life 100 days), 30 days and all history as comparisons.
  With decay, federation weights each lender by the sum of its loan weights.
- local:     each lender's own fit.
  federated: the lenders' fitted weights averaged, weighted by the number of loans in each fit. Only weights are shared.
  pooled:    one fit on all lenders' loans in the window (upper bound; needs shared records).
  fixed:     the start model, never refitted.
- Start model: one logistic fit on the loans of the tuning logs that closed before the change day. The two slopes of every fit are pulled towards it with strength lam, chosen per
  method and window on the tuning logs only; the constant is left almost free (LAM_CONST), so a change in the level can be followed.
- Measure: log loss on every loan, predicted before its outcome is known. Also before the change (day 180), in the 90 days
  just after it (no refit has seen it yet), later (day 270 on), and for the two lenders with the fewest loans.

    python -B federation_window.py --settings base h_who h_level h_both        (after the runs: tuning 93001-, test 94001-)
    python -B federation_window.py --settings base --tune-n 5 --test-first 93006 --test-n 5    (small set, tuning seeds only)
    python -B federation_window.py --settings h_level --smoke                  (code check on the single trial log)
Results: federation_window_results/<setting>/  (report.txt, per_seed.csv)
"""
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STEP, BURN = 90, 30          # refit every STEP days (user rule: every 90 days, so at days 0, 90, 180, 270); loans starting before day BURN are not scored (no history yet)
WINDOWS = [100, "n90", "decay", 30, 10_000]     # 100 days is the main case; "n90" = each lender's last 90 closed loans;
# "decay" = all closed loans, a loan closed d days before the refit counting 0.5 ** (d / HALF_LIFE) (user, 2026-12-16)
HALF_LIFE = 100.0
LAST_N = 90
CHANGE_DAY, AFTER = 180, 90    # borrowers change at day 180; "after change" = days 180-269, before the first refit that has seen it


def days_of(W):
    """Days of history used for the inputs: with a loan-count or decayed training set the inputs still use 100 days."""
    return 100 if isinstance(W, str) else W


def label(W):
    if isinstance(W, str):
        return "90loans" if W == "n90" else W
    return "all" if W > 365 else str(W)
LAMS = [0.001, 0.01, 0.1, 0.5, 2.0, 10.0]     # penalty on the two slopes, chosen on tuning
LAM_CONST = 0.001     # penalty on the constant: small, so the model can follow a change in the default level (only stops runaway)


def features(df, W):
    """For every loan: own-lender history with this borrower, closed in the last W days before its start."""
    X = np.zeros((len(df), 3))
    X[:, 2] = 1.0
    for _, g in df.groupby(["lender", "borrower"], sort=False):
        order = np.argsort(g.close_day.values, kind="stable")
        close = g.close_day.values[order]
        cum = np.r_[0, np.cumsum(g.is_default.values[order])]
        start = g.start_day.values
        hi = np.searchsorted(close, start, side="left")           # closed before the start day
        lo = np.searchsorted(close, start - W, side="left")
        n = hi - lo
        d = cum[hi] - cum[lo]
        X[g.index.values, 0] = np.where(n > 0, d / np.maximum(n, 1), 0.0)
        X[g.index.values, 1] = np.log1p(n)
    return X


def objective(w, X, y, prior, lam, v):
    """v: weight of each loan (the loss is their weighted mean)."""
    z = np.clip(X @ w, -30, 30)
    pen = np.array([lam, lam, min(lam, LAM_CONST)])
    return float(np.average(np.logaddexp(0.0, z) - y * z, weights=v) + 0.5 * np.sum(pen * (w - prior) ** 2))


def fit(X, y, prior, lam, iters=40, v=None):
    """Logistic regression with a penalty towards prior on the mean loss: lam on the slopes, LAM_CONST on the constant. Newton steps, halved until the objective
    goes down (a full step can run away when a window has very few defaults)."""
    v = np.ones(len(y)) if v is None else v
    w = prior.copy()
    f = objective(w, X, y, prior, lam, v)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        pen = np.array([lam, lam, min(lam, LAM_CONST)])
        g = X.T @ (v * (p - y)) / v.sum() + pen * (w - prior)
        H = (X.T * (v * p * (1 - p))) @ X / v.sum() + np.diag(pen)
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-4:
            f2 = objective(w - t * step, X, y, prior, lam, v)
            if f2 <= f:
                break
            t /= 2
        if t <= 1e-4:
            break
        w, f = w - t * step, f2
        if np.abs(t * step).max() < 1e-6:
            break
    return w


def replay(df, X, method, W, lam, prior):
    """Predicted default probability of every loan."""
    start, close, y = df.start_day.values, df.close_day.values, df.is_default.values.astype(float)
    lender = pd.factorize(df.lender, sort=True)[0]
    nL = lender.max() + 1
    pred = np.zeros(len(df))
    for t in range(0, int(start.max()) + 1, STEP):
        now = (start >= t) & (start < t + STEP)
        v = np.ones(len(df))
        if W == "decay":
            seen = close < t
            v = 0.5 ** (np.maximum(t - close, 0) / HALF_LIFE)
        elif W == "n90":
            seen = np.zeros(len(df), dtype=bool)
            for l in range(nL):
                idx = np.where((close < t) & (lender == l))[0]
                seen[idx[np.argsort(close[idx], kind="stable")][-LAST_N:]] = True
        else:
            seen = (close < t) & (close >= t - W)
        models = [prior] * nL
        if method == "pooled" and seen.any():
            models = [fit(X[seen], y[seen], prior, lam, v=v[seen])] * nL
        elif method in ("local", "federated"):
            fits, counts = [], []
            for l in range(nL):
                m = seen & (lender == l)
                fits.append(fit(X[m], y[m], prior, lam, v=v[m]) if m.any() else prior)
                counts.append(float(v[m].sum()))      # the loan count, or the sum of the decayed weights
            models = fits
            if method == "federated" and sum(counts):
                models = [np.average(np.array(fits), axis=0, weights=counts)] * nL
        for l in range(nL):
            m = now & (lender == l)
            if m.any():
                pred[m] = 1 / (1 + np.exp(-np.clip(X[m] @ models[l], -30, 30)))
    return pred


def loss(y, p):
    if not len(y):
        return float("nan")
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def measures(df, p):
    y, s = df.is_default.values, df.start_day.values
    use = s >= BURN
    after = use & (s >= CHANGE_DAY) & (s < CHANGE_DAY + AFTER)
    sizes = df.lender.value_counts()
    small = use & df.lender.isin(list(sizes.index[-2:])).values
    out = dict(all=loss(y[use], p[use]), after_change=loss(y[after], p[after]), small_lenders=loss(y[small], p[small]))
    out["before"] = loss(y[use & (s < CHANGE_DAY)], p[use & (s < CHANGE_DAY)])
    later = use & (s >= CHANGE_DAY + AFTER)
    out["later"] = loss(y[later], p[later])
    return out


def run_setting(setting, a):
    logdir = ROOT / "stage_results" / (f"loanlogs_trial/{setting}" if a.smoke else f"loanlogs_{setting}")
    tune_seeds = [789] if a.smoke else list(range(a.tune_first, a.tune_first + a.tune_n))
    test_seeds = [789] if a.smoke else list(range(a.test_first, a.test_first + a.test_n))

    def load(s):
        f = logdir / f"loanlog_s{s}.csv"
        if not f.exists():
            raise SystemExit(f"missing log {f}; record it with run_loanlog_defaults.py")
        return pd.read_csv(f)[["lender", "borrower", "start_day", "close_day", "is_default"]]

    tune = [load(s) for s in tune_seeds]
    feats = {W: [features(d, days_of(W)) for d in tune] for W in WINDOWS}
    specs = [("fixed", 100, None)] + [(m, W, None) for W in WINDOWS for m in ("local", "federated", "pooled")]
    start_model, chosen = {}, {}
    for W in WINDOWS:
        # only loans that started AND closed before the change day: the start model must not know what comes later
        keep = [(d.close_day.values < CHANGE_DAY) for d in tune]
        X = np.vstack([F[k] for F, k in zip(feats[W], keep)])
        y = np.concatenate([d.is_default.values[k] for d, k in zip(tune, keep)]).astype(float)
        start_model[W] = fit(X, y, np.array([0.0, 0.0, -3.0]), 1e-4, iters=200)
        print(f"  start model, window {W}: {np.round(start_model[W], 2)}", flush=True)
        if np.abs(start_model[W]).max() > 50:
            raise SystemExit("the start model did not converge")
        for m in ("local", "federated", "pooled"):
            score = {lam: np.mean([measures(d, replay(d, F, m, W, lam, start_model[W]))["all"] for d, F in zip(tune[:3], feats[W][:3])])
                     for lam in LAMS}
            chosen[(m, W)] = min(score, key=score.get)
    rows = []
    for s in test_seeds:
        d = load(s)
        F = {W: features(d, days_of(W)) for W in WINDOWS}
        for m, W, _ in specs:
            p = replay(d, F[W], m, W, chosen.get((m, W), 0.0), start_model[W])
            rows.append(dict(seed=s, method=m, window=label(W), default_rate=float(d.is_default.mean()), **measures(d, p)))
        print(f"{setting}: seed {s} done", flush=True)
    res = pd.DataFrame(rows)
    out = ROOT / "federation_window_results" / (setting + ("_smoke" if a.smoke else "_small" if (a.tune_n, a.test_n) != (10, 30) else ""))
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "per_seed.csv", index=False)
    cols = ["all", "before", "after_change", "later", "small_lenders"]
    lines = [f"setting={setting} seeds={len(test_seeds)} default rate {res.default_rate.mean():.4f}; lam chosen on tuning: "
             + ", ".join(f"{m}/{label(W)}={v}" for (m, W), v in chosen.items()),
             "log loss (lower is better), mean over seeds",
             res.groupby(["window", "method"])[cols].mean().round(4).to_string(), "", "local minus federated, per seed (positive = federation helps)"]
    for win, g in res[res.method != "fixed"].groupby("window"):
        for c in ["all", "after_change", "small_lenders"]:
            t = g.pivot(index="seed", columns="method", values=c)
            diff = t["local"] - t["federated"]
            ci = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
            lines.append(f"  window {win:>3}, {c:<13}: {diff.mean():+.4f} +- {ci:.4f}, federated better in {(diff > 0).sum()}/{len(diff)} seeds")
    lines += ["", "never refitted (fixed) minus method, window 100 (positive = adapting helps)"]
    for c in ["all", "after_change"]:
        fixed = res[res.method == "fixed"].set_index("seed")[c]
        for m in ("local", "federated", "pooled"):
            diff = fixed - res[(res.method == m) & (res.window == "100")].set_index("seed")[c]
            lines.append(f"  {c:<13} {m:<9}: {diff.mean():+.4f}, better than fixed in {(diff > 0).sum()}/{len(diff)} seeds")
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", nargs="+", default=["base", "h_who", "h_level", "h_both"])
    ap.add_argument("--tune-first", type=int, default=93001)
    ap.add_argument("--test-first", type=int, default=94001)
    ap.add_argument("--tune-n", type=int, default=10)
    ap.add_argument("--test-n", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    for s in a.settings:
        run_setting(s, a)


if __name__ == "__main__":
    main()

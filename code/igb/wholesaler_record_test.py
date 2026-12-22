#!/usr/bin/env python
"""Federation + a wholesaler-approved record (user's design, 2026-12-16).

Lenders share only model weights. A wholesaler may let a lender verify its last N closed loans (all lenders) on the ledger.
Setting h_who: the average default rate is constant; at day 180 WHICH wholesalers are risky changes.

Inputs:  count     share of the last N closed loans that defaulted, log(1 + number)
         scorecard the Scorecard's three inputs (money lost, profit, number; N = 100), from the log columns
Record:  own       this lender's loans only
         approved  the wholesaler's loans with every lender (every wholesaler approves in this test)
Model:   fixed     the start model (fitted on base tuning loans closed before day 180)
         every 30 days, each loan weighted 0.5 ** (age / 30 days); alone or federated (weights averaged)
Penalty chosen on tuning seeds 93001-93005; scored on 93006-93010. The final test seeds 94001- are not used.

    python -B wholesaler_record_test.py
"""
import math
import numpy as np
import pandas as pd

import federation_window as fw

STEP, HALF_LIFE = 30, 30.0
TUNE, TEST = range(93001, 93006), range(93006, 93011)
LAMS = [0.001, 0.01, 0.1, 0.5, 2.0]


def load(setting, seed):
    return pd.read_csv(f"stage_results/loanlogs_{setting}/loanlog_s{seed}.csv")


def count_features(d, approved, N):
    """Share defaulted and log(1+number) of the last N loans closed before the loan starts."""
    X = np.ones((len(d), 3))
    for _, g in d.groupby(["borrower"] if approved else ["lender", "borrower"], sort=False):
        order = np.argsort(g.close_day.values, kind="stable")
        close = g.close_day.values[order]
        cum = np.r_[0, np.cumsum(g.is_default.values[order])]
        hi = np.searchsorted(close, g.start_day.values, side="left")
        lo = np.maximum(hi - N, 0)
        n = hi - lo
        X[g.index.values, 0] = np.where(n > 0, (cum[hi] - cum[lo]) / np.maximum(n, 1), 0.0)
        X[g.index.values, 1] = np.log1p(n)
    return X


def scorecard_features(d, approved, stats):
    cols = ["default_rate", "profit_pct", "log_closed_loans"]
    if not approved:
        cols = ["own_" + c for c in cols]
    mean, sd = stats
    return np.column_stack([np.clip((d[cols].values - mean) / sd, -5, 5), np.ones(len(d))])


def fit(X, y, prior, lam, v, iters=40):
    pen = np.full(len(prior), lam)
    pen[-1] = min(lam, fw.LAM_CONST)

    def obj(w):
        z = np.clip(X @ w, -30, 30)
        return np.average(np.logaddexp(0.0, z) - y * z, weights=v) + 0.5 * np.sum(pen * (w - prior) ** 2)

    w, f = prior.copy(), obj(prior)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        step = np.linalg.solve((X.T * (v * p * (1 - p))) @ X / v.sum() + np.diag(pen), X.T @ (v * (p - y)) / v.sum() + pen * (w - prior))
        t = 1.0
        while t > 1e-4 and obj(w - t * step) > f:
            t /= 2
        if t <= 1e-4:
            break
        w = w - t * step
        f = obj(w)
        if np.abs(t * step).max() < 1e-6:
            break
    return w


def replay(d, X, start_w, lam, federated):
    s, c, y = d.start_day.values, d.close_day.values, d.is_default.values.astype(float)
    lender = pd.factorize(d.lender, sort=True)[0]
    p = np.zeros(len(d))
    for t in range(0, int(s.max()) + 1, STEP):
        ws, ns = [], []
        for l in range(lender.max() + 1):
            seen = (c < t) & (lender == l)
            if lam is None or not seen.any():
                ws.append(start_w)
                ns.append(0.0)
                continue
            v = 0.5 ** ((t - c[seen]) / HALF_LIFE)
            ws.append(fit(X[seen], y[seen], start_w, lam, v))
            ns.append(v.sum())
        if federated and sum(ns):
            ws = [np.average(ws, axis=0, weights=ns)] * len(ws)
        for l in range(lender.max() + 1):
            now = (s >= t) & (s < t + STEP) & (lender == l)
            p[now] = 1 / (1 + np.exp(-np.clip(X[now] @ ws[l], -30, 30)))
    return p


def scores(d, p):
    s, y = d.start_day.values, d.is_default.values
    out = {}
    for name, lo, hi in (("before", 90, 180), ("after", 180, 270), ("later", 270, 366)):
        m = (s >= lo) & (s < hi)
        yy, pp = y[m], p[m]
        n1 = yy.sum()
        r = pd.Series(pp).rank().values
        out[f"auc_{name}"] = (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
        out[f"caught_{name}"] = yy[r > 0.9 * len(r)].sum() / n1
    m = s >= 30
    out["log_loss"] = fw.loss(y[m], p[m])
    return out


def main():
    sc = fw.ROOT / "stage_results" / "scorecard_pretrained_u5m.json"
    import json
    sc = json.loads(sc.read_text())["scorecard"]
    stats = (np.array(sc["mean"]), np.sqrt(np.array(sc["m2"]) / (sc["count"] - 1)))
    base = [load("base", s) for s in TUNE]
    data = {s: load("h_who", s) for s in (*TUNE, *TEST)}
    variants = [("count, last 100", lambda d, a: count_features(d, a, 100)),
                ("count, last 30", lambda d, a: count_features(d, a, 30)),
                ("scorecard, 100", lambda d, a: scorecard_features(d, a, stats))]
    rows = []
    for vname, make in variants:
        for approved in (False, True):
            record = "approved" if approved else "own"
            if vname.startswith("scorecard"):
                start_w = np.array(sc["weights"] + [sc["bias"]])
            else:
                Xs = [make(d, approved) for d in base]
                keep = [d.close_day.values < 180 for d in base]
                X = np.vstack([x[k] for x, k in zip(Xs, keep)])
                y = np.concatenate([d.is_default.values[k] for d, k in zip(base, keep)]).astype(float)
                start_w = fw.fit(X, y, np.array([0.0, 0.0, -3.0]), 1e-4, iters=200)
            F = {s: make(d, approved) for s, d in data.items()}
            lam = min(LAMS, key=lambda v: np.mean([scores(data[s], replay(data[s], F[s], start_w, v, False))["log_loss"] for s in TUNE]))
            for model, v, fed in (("fixed", None, False), ("alone", lam, False), ("federated", lam, True)):
                for s in TEST:
                    rows.append(dict(inputs=vname, record=record, model=model, seed=s, **scores(data[s], replay(data[s], F[s], start_w, v, fed))))
            print(f"done: {vname}, {record}, penalty {lam}, start weights {np.round(start_w, 2)}", flush=True)
    res = pd.DataFrame(rows)
    out = fw.ROOT / "wholesaler_record_results"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "per_seed_tuning.csv", index=False)
    g = res.groupby(["inputs", "record", "model"], sort=False)[["auc_before", "auc_after", "auc_later", "caught_after", "log_loss"]].mean().round(3)
    print(g.to_string())
    t = res.pivot_table(index=["inputs", "record", "seed"], columns="model", values="log_loss")
    d = (t["alone"] - t["federated"]).groupby(level=[0, 1], sort=False)
    print("\nalone minus federated log loss (positive = federation helps), runs better of 5")
    for k, x in d:
        print(f"  {k[0]:<16} {k[1]:<9} {x.mean():+.4f}  {(x > 0).sum()}/{len(x)}")
    (out / "report_tuning.txt").write_text(g.to_string(), encoding="utf-8")


if __name__ == "__main__":
    main()

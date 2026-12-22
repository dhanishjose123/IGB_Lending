"""Screening validation logger (reviewer comment 4, 2026-12-17).

Run in a market WITHOUT screening. Every lender keeps a shadow GBM and a shadow scorecard, built as in the screening runs
(pre-trained u5m, then updated from that lender's OWN closed loans with the lender-profit label and payoff weight). The
shadows score each loan when it is issued and change no price or decision.

Files in the run folder:
  validation_loans.csv        one row per closed loan: inputs at issue, scores at issue, default and loss outcome
  validation_wholesalers.csv  end-of-run score of every wholesaler by each lender's shadow GBM
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import egt_apr_simulation as sim
import extra_scoring as es

ROOT = Path(__file__).resolve().parents[0]
MODELS = {"gbm": ROOT / "stage_results" / "gbm_pretrained_u5m.json",
          "scorecard": ROOT / "stage_results" / "scorecard_pretrained_u5m.json"}
_S: dict = {"rows": [], "shadow": {}, "folder": None, "prior": None}


def _shadow(fin):
    pair = _S["shadow"].get(fin.name)
    if pair is None:
        if _S["prior"] is None:
            _S["prior"] = {k: json.loads(p.read_text(encoding="utf-8"))[k] for k, p in MODELS.items()}
        gbm = es.OnlineGBM()
        gbm.import_state(_S["prior"]["gbm"])
        card = es.OnlineLogit(len(es.ONLINE_FEATURE_INDEX), es.ONLINE_LEARNING_RATE, es.ONLINE_L2)
        card.import_state(_S["prior"]["scorecard"])
        pair = _S["shadow"][fin.name] = (gbm, card)
    return pair


def install(folder) -> None:
    _S["folder"] = Path(folder)
    orig_issue = sim.Financier.issue_loan
    orig_learn = sim.Financier.update_borrower_learning

    def issue_loan(self, borrower, request, start_day):
        features = es._online_inputs(borrower.scorecard_features())      # history before this loan
        gbm, card = _shadow(self)
        scores = (gbm.default_probability(features), card.default_probability(features))
        loan = orig_issue(self, borrower, request, start_day)
        loan.__dict__["_validation"] = (features, scores, start_day)
        return loan

    def update_borrower_learning(self, loan, summary, *args, **kwargs):
        out = orig_learn(self, loan, summary, *args, **kwargs)
        seen = loan.__dict__.get("_validation")
        if seen is not None:
            features, (p_gbm, p_card), start = seen
            loss = bool(summary["fin_profit"] < 0.0)
            weight = loan.__dict__.get("_payoff_weight", 1.0)
            gbm, card = _shadow(self)
            gbm.update(features, loss, weight)
            card.update(features, loss, weight)
            _S["rows"].append(dict(
                lender=self.name, wholesaler=loan.borrower.name, p_true=getattr(loan.borrower, "_td_p", float("nan")),
                start_day=start, close_day=loan.closed_day, tenor=loan.tenor_days, principal=round(loan.principal, 2),
                apr=loan.apr, hist_default_rate=features[0], hist_profit_pct=features[1], hist_log_n=features[2],
                p_gbm=p_gbm, p_scorecard=p_card, is_default=int(bool(summary["is_default"])), loss=int(loss),
                profit_ratio=float(summary["fin_profit"]) / max(1.0, float(loan.principal))))
        return out

    sim.Financier.issue_loan = issue_loan
    sim.Financier.update_borrower_learning = update_borrower_learning


def _write(path: Path, rows: list) -> None:
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def write(borrowers) -> None:
    _write(_S["folder"] / "validation_loans.csv", _S["rows"])
    items = borrowers.values() if isinstance(borrowers, dict) else borrowers
    rows = []
    for b in items:
        features = es._online_inputs(b.scorecard_features())
        for lender, (gbm, _) in _S["shadow"].items():
            rows.append(dict(lender=lender, wholesaler=b.name, p_true=getattr(b, "_td_p", float("nan")),
                             p_gbm=gbm.default_probability(features)))
    _write(_S["folder"] / "validation_wholesalers.csv", rows)

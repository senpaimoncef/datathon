"""Tests des métriques et du score de risque du dashboard."""
import pandas as pd
from services.dashboard_insights import compute_metrics, risk_score, executive_summary, interpret


def _df(neg_ratio=0.8, n=100):
    sentiments = ["negative"] * int(n * neg_ratio) + ["neutral"] * (n - int(n * neg_ratio))
    return pd.DataFrame({
        "Sentiment": sentiments,
        "Likes": [10] * n,
        "Shares": [5] * n,
        "Author": [f"a{i%3}" for i in range(n)],
        "agressivite": [2] * n,
        "DateOnly": ["2026-01-01"] * n,
    })


def test_risk_score_in_range():
    rs = risk_score(compute_metrics(_df()))
    assert 0 <= rs["score"] <= 100
    assert rs["niveau"] in {"faible", "modéré", "élevé", "critique"}


def test_high_negative_raises_risk():
    low = risk_score(compute_metrics(_df(neg_ratio=0.05)))["score"]
    high = risk_score(compute_metrics(_df(neg_ratio=0.95)))["score"]
    assert high > low


def test_interpretation_triggers_on_high_negative():
    m = compute_metrics(_df(neg_ratio=0.9))
    msgs = interpret(m, gini_impact=0.9)
    assert any("défavorable" in x or "Gini" in x for x in msgs)


def test_executive_summary_keys():
    s = executive_summary(_df())
    for k in ["niveau", "score", "diagnostic", "conclusion", "priorite", "action"]:
        assert k in s

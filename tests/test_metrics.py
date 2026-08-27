from __future__ import annotations

import numpy as np
import pytest

from churn_guard.config import BusinessConfig
from churn_guard.models.metrics import (
    campaign_outcome,
    classification_report,
    ks_statistic,
    lift_at_k,
    optimize_threshold,
)


@pytest.fixture
def business() -> BusinessConfig:
    return BusinessConfig(customer_ltv=900.0, offer_cost=60.0, offer_success_rate=0.35)


def test_ks_is_one_for_perfect_separation():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.8, 0.9])
    assert ks_statistic(y, proba) == pytest.approx(1.0)


def test_ks_is_near_zero_for_random_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    assert ks_statistic(y, rng.random(5000)) < 0.1


def test_lift_at_k_for_perfect_ranking():
    y = np.array([1] * 100 + [0] * 900)
    proba = np.concatenate([np.linspace(0.9, 1.0, 100), np.linspace(0.0, 0.1, 900)])
    # Базовый уровень 10%, в топ-10% сидит весь отток -> lift = 10
    assert lift_at_k(y, proba, 0.1) == pytest.approx(10.0)


def test_campaign_profit_matches_manual_arithmetic(business):
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.1])
    outcome = campaign_outcome(y, proba, threshold=0.5, business=business)

    # Контактируем троих: 2 TP + 1 FP.
    # Доход 2 * 900 * 0.35 = 630, расход 3 * 60 = 180 -> 450.
    assert outcome.contacted == 3
    assert outcome.true_positives == 2
    assert outcome.false_positives == 1
    assert outcome.profit == pytest.approx(450.0)
    assert outcome.roi == pytest.approx(450.0 / 180.0, rel=1e-3)


def test_zero_threshold_contacts_everyone(business):
    y = np.array([1, 0, 0, 0])
    proba = np.array([0.9, 0.4, 0.2, 0.05])
    outcome = campaign_outcome(y, proba, threshold=0.0, business=business)
    assert outcome.contacted == 4
    assert outcome.contacted_share == 1.0


def test_optimal_threshold_beats_default_half(business):
    """Порог 0.5 не оптимален, когда цена ошибки асимметрична.

    Пропущенный отток стоит 900 * 0.35 = 315, лишний оффер — 60.
    Разумная стратегия — контактировать шире, то есть снижать порог.
    """
    rng = np.random.default_rng(42)
    n = 5000
    y = rng.binomial(1, 0.18, n)
    proba = np.clip(rng.normal(np.where(y == 1, 0.55, 0.3), 0.15), 0.01, 0.99)

    best, curve = optimize_threshold(y, proba, business)
    best_profit = max(row["profit"] for row in curve)
    at_half = campaign_outcome(y, proba, 0.5, business).profit

    assert best_profit >= at_half
    assert best < 0.5


def test_unprofitable_economics_lead_to_high_threshold():
    """Если оффер дороже спасённого клиента, кампанию надо сворачивать."""
    business = BusinessConfig(customer_ltv=100.0, offer_cost=90.0, offer_success_rate=0.1)
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 2000)
    proba = np.clip(rng.normal(np.where(y == 1, 0.6, 0.3), 0.15), 0.01, 0.99)

    best, _curve = optimize_threshold(y, proba, business)
    outcome = campaign_outcome(y, proba, best, business)
    assert business.value_per_saved_customer < 0
    assert outcome.contacted_share < 0.05


def test_classification_report_contains_expected_keys():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.3, 1000)
    proba = np.clip(rng.normal(np.where(y == 1, 0.6, 0.4), 0.2), 0, 1)
    report = classification_report(y, proba, 0.5)
    assert {"roc_auc", "pr_auc", "brier", "ks", "lift@10%", "f1"} <= set(report)
    assert 0.0 <= report["roc_auc"] <= 1.0

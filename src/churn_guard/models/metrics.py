"""Метрики качества и бизнес-метрика ретеншн-кампании."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churn_guard.config import BusinessConfig


def ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Kolmogorov–Smirnov: максимальный разрыв CDF классов.

    В кредитном скоринге и телекоме KS до сих пор основная метрика
    приёмки, поэтому считаем её рядом с AUC.
    """
    y_true = np.asarray(y_true)
    order = np.argsort(y_proba)
    y_sorted = y_true[order]
    pos, neg = y_sorted.sum(), (1 - y_sorted).sum()
    if pos == 0 or neg == 0:
        return 0.0
    cum_pos = np.cumsum(y_sorted) / pos
    cum_neg = np.cumsum(1 - y_sorted) / neg
    return float(np.max(np.abs(cum_pos - cum_neg)))


def lift_at_k(y_true: np.ndarray, y_proba: np.ndarray, k: float = 0.1) -> float:
    """Во сколько раз больше оттока в топ-k% скоринга, чем в среднем.

    Именно так задачу видит маркетинг: бюджет кампании ограничен, обзвонить
    можно только верхушку списка.
    """
    y_true = np.asarray(y_true)
    n_top = max(1, int(len(y_true) * k))
    top_idx = np.argsort(y_proba)[::-1][:n_top]
    base = y_true.mean()
    if base == 0:
        return 0.0
    return float(y_true[top_idx].mean() / base)


@dataclass(frozen=True)
class CampaignOutcome:
    """Результат ретеншн-кампании при фиксированном пороге."""

    threshold: float
    contacted: int
    contacted_share: float
    true_positives: int
    false_positives: int
    precision: float
    recall: float
    profit: float
    profit_per_customer: float
    roi: float


def campaign_outcome(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    business: BusinessConfig,
) -> CampaignOutcome:
    """Считает деньги, а не только матрицу ошибок.

    Модель прибыли:
      * оффер уходит каждому, чей скор >= порога, и стоит `offer_cost`;
      * из тех, кто реально ушёл бы (TP), доля `offer_success_rate`
        остаётся и приносит `customer_ltv`;
      * FP — чистые расходы: скидка тому, кто и так не собирался уходить;
      * FN — упущенная выгода, в profit не входит (это не расход), но
        именно её сокращает снижение порога.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    predicted = (y_proba >= threshold).astype(int)

    tp = int(np.sum((predicted == 1) & (y_true == 1)))
    fp = int(np.sum((predicted == 1) & (y_true == 0)))
    contacted = tp + fp
    n = len(y_true)

    gain = tp * business.customer_ltv * business.offer_success_rate
    cost = contacted * business.offer_cost
    profit = gain - cost

    return CampaignOutcome(
        threshold=round(float(threshold), 4),
        contacted=contacted,
        contacted_share=round(contacted / n, 4) if n else 0.0,
        true_positives=tp,
        false_positives=fp,
        precision=round(tp / contacted, 4) if contacted else 0.0,
        recall=round(tp / max(int(y_true.sum()), 1), 4),
        profit=round(float(profit), 2),
        profit_per_customer=round(float(profit / n), 4) if n else 0.0,
        roi=round(float(profit / cost), 4) if cost else 0.0,
    )


def optimize_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    business: BusinessConfig,
    *,
    grid_size: int = 200,
) -> tuple[float, list[dict]]:
    """Ищет порог с максимальной ожидаемой прибылью.

    Порог 0.5 — артефакт `predict()`, а не бизнес-решение. При юнит-экономике
    из конфига оптимум обычно лежит заметно ниже: пропущенный отток стоит
    дороже лишней скидки.
    """
    grid = np.linspace(0.01, 0.95, grid_size)
    curve = [asdict(campaign_outcome(y_true, y_proba, t, business)) for t in grid]
    best = max(curve, key=lambda row: row["profit"])
    return float(best["threshold"]), curve


def classification_report(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Ранжирование + калибровка + качество решения при пороге."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier": round(float(brier_score_loss(y_true, y_proba)), 5),
        "ks": round(ks_statistic(y_true, y_proba), 4),
        "lift@10%": round(lift_at_k(y_true, y_proba, 0.1), 3),
        "lift@20%": round(lift_at_k(y_true, y_proba, 0.2), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "positive_rate": round(float(y_pred.mean()), 4),
    }

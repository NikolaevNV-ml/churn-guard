"""Мониторинг дрейфа данных и предсказаний.

Модель не «ломается» — под ней меняются данные. Здесь считается PSI по
каждому признаку, KS для числовых и отдельно дрейф самих предсказаний.
Реализовано руками, без evidently: PSI — двадцать строк, зато видно, что
именно считается, и нет тяжёлой зависимости в рантайме сервиса.

Общепринятые пороги PSI: < 0.1 стабильно, 0.1–0.25 наблюдаем,
> 0.25 требует вмешательства.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from churn_guard.config import DriftConfig

RARE_BUCKET = "__other__"


def _psi_from_shares(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    """PSI = sum((a - e) * ln(a / e)).

    eps защищает от деления на ноль и от -inf в логарифме, когда категория
    исчезла из одного из срезов.
    """
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference: pd.Series, current: pd.Series, n_bins: int = 10) -> float:
    """Бины строятся по квантилям референса и переиспользуются для current.

    Если считать бины отдельно для каждого среза, PSI всегда получится
    около нуля — сравнивать нужно одну и ту же сетку.
    """
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    return _psi_from_shares(ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum())


def categorical_psi(reference: pd.Series, current: pd.Series, top_k: int = 20) -> float:
    ref = reference.astype("object").fillna("__nan__")
    cur = current.astype("object").fillna("__nan__")
    keep = set(ref.value_counts().head(top_k).index)

    ref_shares = ref.where(ref.isin(keep), RARE_BUCKET).value_counts(normalize=True)
    cur_shares = cur.where(cur.isin(keep), RARE_BUCKET).value_counts(normalize=True)
    categories = sorted(set(ref_shares.index) | set(cur_shares.index))

    return _psi_from_shares(
        np.array([ref_shares.get(c, 0.0) for c in categories]),
        np.array([cur_shares.get(c, 0.0) for c in categories]),
    )


@dataclass(frozen=True)
class DriftReport:
    features: pd.DataFrame
    prediction_drift: dict[str, float]
    n_reference: int
    n_current: int

    @property
    def alerts(self) -> list[str]:
        return self.features.loc[self.features["verdict"] == "alert", "feature"].tolist()

    @property
    def warnings(self) -> list[str]:
        return self.features.loc[self.features["verdict"] == "warning", "feature"].tolist()

    def to_dict(self) -> dict:
        return {
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "prediction_drift": self.prediction_drift,
            "alerts": self.alerts,
            "warnings": self.warnings,
            "features": self.features.to_dict(orient="records"),
        }

    def summary(self) -> str:
        lines = [f"Строк: reference={self.n_reference}, current={self.n_current}"]
        if self.alerts:
            lines.append(f"ALERT (PSI > порога): {', '.join(self.alerts)}")
        if self.warnings:
            lines.append(f"WARNING: {', '.join(self.warnings)}")
        if not self.alerts and not self.warnings:
            lines.append("Значимого дрейфа не обнаружено.")
        if self.prediction_drift:
            lines.append(
                "Дрейф предсказаний: PSI={psi:.4f}, средний скор {ref_mean:.4f} -> "
                "{cur_mean:.4f}".format(**self.prediction_drift)
            )
        return "\n".join(lines)


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    numeric: list[str],
    categorical: list[str],
    cfg: DriftConfig,
) -> DriftReport:
    rows: list[dict] = []

    for col in numeric:
        if col not in reference or col not in current:
            continue
        psi = numeric_psi(reference[col], current[col], cfg.n_bins)
        ref_values = reference[col].dropna().to_numpy(dtype=float)
        cur_values = current[col].dropna().to_numpy(dtype=float)
        ks_stat, p_value = (
            stats.ks_2samp(ref_values, cur_values)
            if len(ref_values) and len(cur_values)
            else (0.0, 1.0)
        )
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(p_value), 6),
                "ref_mean": round(float(np.mean(ref_values)), 4) if len(ref_values) else None,
                "cur_mean": round(float(np.mean(cur_values)), 4) if len(cur_values) else None,
                "missing_share_delta": round(
                    float(current[col].isna().mean() - reference[col].isna().mean()), 4
                ),
            }
        )

    for col in categorical:
        if col not in reference or col not in current:
            continue
        psi = categorical_psi(reference[col], current[col])
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "psi": round(psi, 4),
                "ks_stat": None,
                "ks_pvalue": None,
                "ref_mean": None,
                "cur_mean": None,
                "missing_share_delta": round(
                    float(current[col].isna().mean() - reference[col].isna().mean()), 4
                ),
            }
        )

    features = pd.DataFrame(rows)
    if not features.empty:
        features["verdict"] = pd.cut(
            features["psi"],
            bins=[-np.inf, cfg.psi_warning, cfg.psi_alert, np.inf],
            labels=["stable", "warning", "alert"],
        ).astype(str)
        features = features.sort_values("psi", ascending=False).reset_index(drop=True)

    return DriftReport(
        features=features,
        prediction_drift={},
        n_reference=len(reference),
        n_current=len(current),
    )


def prediction_drift(
    reference_proba: np.ndarray,
    current_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Дрейф распределения скоров.

    Самый практичный сигнал: таргет приезжает с лагом в месяцы, а скоры
    доступны сразу. Скачок среднего скора — повод проверить пайплайн
    признаков раньше, чем упадёт фактическая конверсия.
    """
    psi = numeric_psi(pd.Series(reference_proba), pd.Series(current_proba), n_bins)
    return {
        "psi": round(psi, 4),
        "ref_mean": round(float(np.mean(reference_proba)), 4),
        "cur_mean": round(float(np.mean(current_proba)), 4),
        "ref_p90": round(float(np.quantile(reference_proba, 0.9)), 4),
        "cur_p90": round(float(np.quantile(current_proba, 0.9)), 4),
    }

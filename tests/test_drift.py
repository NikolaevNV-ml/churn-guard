from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn_guard.config import DriftConfig
from churn_guard.data.generate import generate_dataset
from churn_guard.monitoring.drift import (
    categorical_psi,
    detect_drift,
    numeric_psi,
    prediction_drift,
)


@pytest.fixture
def drift_cfg() -> DriftConfig:
    return DriftConfig(psi_warning=0.1, psi_alert=0.25, n_bins=10)


def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(size=10_000))
    assert numeric_psi(values, values) == pytest.approx(0.0, abs=1e-9)


def test_psi_stays_low_for_same_distribution_different_samples():
    """Разные выборки из одного распределения не должны давать ложную тревогу."""
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(size=20_000))
    b = pd.Series(rng.normal(size=20_000))
    assert numeric_psi(a, b) < 0.05


def test_psi_grows_with_shift_magnitude():
    rng = np.random.default_rng(2)
    base = pd.Series(rng.normal(size=20_000))
    small = pd.Series(rng.normal(0.2, 1.0, 20_000))
    large = pd.Series(rng.normal(1.5, 1.0, 20_000))
    assert numeric_psi(base, small) < numeric_psi(base, large)
    assert numeric_psi(base, large) > 0.25


def test_psi_is_symmetric_enough_and_finite_on_disjoint_support():
    """Разошедшиеся носители не должны давать inf из-за log(0)."""
    a = pd.Series(np.arange(1000, dtype=float))
    b = pd.Series(np.arange(5000, 6000, dtype=float))
    value = numeric_psi(a, b)
    assert np.isfinite(value) and value > 0.25


def test_numeric_psi_ignores_missing_values():
    rng = np.random.default_rng(3)
    a = pd.Series(rng.normal(size=5000))
    b = a.copy()
    b.iloc[:500] = np.nan
    assert numeric_psi(a, b) < 0.05


def test_categorical_psi_detects_share_change():
    ref = pd.Series(["a"] * 700 + ["b"] * 300)
    same = pd.Series(["a"] * 690 + ["b"] * 310)
    shifted = pd.Series(["a"] * 300 + ["b"] * 700)
    assert categorical_psi(ref, same) < 0.05
    assert categorical_psi(ref, shifted) > 0.25


def test_detect_drift_flags_shifted_features(drift_cfg):
    reference = generate_dataset(6000, seed=10)
    current = generate_dataset(6000, seed=11, drift=True)

    report = detect_drift(
        reference,
        current,
        numeric=["monthly_charges", "age", "support_calls_3m", "tenure_months"],
        categorical=["internet_service", "contract_type", "region"],
        cfg=drift_cfg,
    )

    flagged = set(report.alerts) | set(report.warnings)
    assert "monthly_charges" in flagged
    assert "internet_service" in flagged
    # Контракты генератор не трогает -> ложной тревоги быть не должно
    assert "contract_type" not in report.alerts
    assert report.n_current == 6000


def test_detect_drift_is_quiet_on_stable_data(drift_cfg):
    reference = generate_dataset(6000, seed=12)
    current = generate_dataset(6000, seed=13)
    report = detect_drift(
        reference,
        current,
        numeric=["monthly_charges", "age", "avg_download_gb"],
        categorical=["contract_type", "payment_method"],
        cfg=drift_cfg,
    )
    assert report.alerts == []
    assert "Значимого дрейфа не обнаружено" in report.summary()


def test_verdict_column_uses_configured_thresholds(drift_cfg):
    reference = generate_dataset(4000, seed=14)
    current = generate_dataset(4000, seed=15, drift=True)
    report = detect_drift(
        reference,
        current,
        numeric=["monthly_charges"],
        categorical=[],
        cfg=drift_cfg,
    )
    row = report.features.iloc[0]
    expected = "alert" if row["psi"] > drift_cfg.psi_alert else "warning"
    assert row["verdict"] in {expected, "stable"}


def test_prediction_drift_reports_mean_shift():
    rng = np.random.default_rng(4)
    reference = rng.beta(2, 8, 5000)
    current = rng.beta(4, 6, 5000)
    result = prediction_drift(reference, current)
    assert result["cur_mean"] > result["ref_mean"]
    assert result["psi"] > 0.1

from __future__ import annotations

import pandas as pd
import pytest

from churn_guard.data.generate import generate_dataset
from churn_guard.data.loader import dataset_fingerprint, time_split


def test_generator_is_deterministic():
    left = generate_dataset(500, seed=123)
    right = generate_dataset(500, seed=123)
    pd.testing.assert_frame_equal(left, right)


def test_generator_respects_base_rate():
    df = generate_dataset(20_000, base_rate=0.25, seed=1)
    assert df["churn"].mean() == pytest.approx(0.25, abs=0.02)


def test_generator_signal_matches_domain_logic():
    """Отток должен быть выше на помесячном контракте и при звонках в поддержку.

    Если генератор сломается и метка станет случайной, тест упадёт раньше,
    чем мы начнём отлаживать модель.
    """
    df = generate_dataset(20_000, seed=3)
    by_contract = df.groupby("contract_type")["churn"].mean()
    assert by_contract["month-to-month"] > by_contract["two_year"]

    many_calls = df.loc[df["support_calls_3m"] >= 3, "churn"].mean()
    no_calls = df.loc[df["support_calls_3m"] == 0, "churn"].mean()
    assert many_calls > no_calls


def test_drift_flag_shifts_distributions():
    reference = generate_dataset(5000, seed=4)
    current = generate_dataset(5000, seed=4, drift=True)
    assert current["monthly_charges"].mean() > reference["monthly_charges"].mean()
    fiber_ref = (reference["internet_service"] == "fiber").mean()
    fiber_cur = (current["internet_service"] == "fiber").mean()
    assert fiber_cur > fiber_ref + 0.1


def test_new_customers_have_missing_total_charges():
    df = generate_dataset(3000, seed=5)
    assert df.loc[df["tenure_months"] <= 1, "total_charges"].isna().all()


def test_time_split_has_no_temporal_leakage(raw_df, cfg):
    """Каждая последующая часть строго позже предыдущей по дате скоринга.

    Именно эта проверка ловит самую дорогую ошибку в задачах оттока —
    случайный сплит вместо хронологического.
    """
    split = time_split(raw_df, cfg)
    train_max = split.X_train["snapshot_date"].max()
    valid_min = split.X_valid["snapshot_date"].min()
    valid_max = split.X_valid["snapshot_date"].max()
    test_min = split.X_test["snapshot_date"].min()

    assert train_max <= valid_min
    assert valid_max <= test_min
    assert len(split.y_train) + len(split.y_valid) + len(split.y_test) == len(raw_df)


def test_split_does_not_leak_target_into_features(raw_df, cfg):
    split = time_split(raw_df, cfg)
    assert cfg.data.target not in split.X_train.columns
    assert cfg.data.id_column not in split.X_train.columns


def test_fingerprint_changes_with_data():
    a = generate_dataset(200, seed=1)
    b = generate_dataset(200, seed=2)
    assert dataset_fingerprint(a) != dataset_fingerprint(b)
    assert dataset_fingerprint(a) == dataset_fingerprint(generate_dataset(200, seed=1))

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.validation import check_is_fitted

from churn_guard.features.build import (
    DateFeatureBuilder,
    RareCategoryGrouper,
    RatioFeatureBuilder,
    build_feature_pipeline,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure_months": [1, 12, 24],
            "monthly_charges": [100.0, 50.0, 80.0],
            "total_charges": [np.nan, 540.0, 1800.0],
            "support_calls_3m": [3, 0, 1],
            "num_services": [4, 2, 3],
            "snapshot_date": pd.to_datetime(["2024-01-15", "2023-07-01", "2022-03-20"]),
        }
    )


def test_ratio_builder_computes_expected_values(frame):
    out = RatioFeatureBuilder().fit_transform(frame)
    # 540 / 12 = 45, текущий платёж 50 -> цена выросла на 5
    assert out.loc[1, "avg_charge_per_month"] == pytest.approx(45.0)
    assert out.loc[1, "charge_delta"] == pytest.approx(5.0)
    assert out.loc[1, "charge_delta_ratio"] == pytest.approx(5.0 / 45.0, rel=1e-4)
    assert out.loc[0, "is_new_customer"] == 1
    assert out.loc[2, "is_new_customer"] == 0


def test_ratio_builder_propagates_missing_instead_of_guessing(frame):
    """Пропуск в total_charges не должен превращаться в ноль.

    Ноль здесь означал бы «клиент не платил ничего», что неправда:
    значение просто не посчитано. Заполнение — работа импьютера.
    """
    out = RatioFeatureBuilder().fit_transform(frame)
    assert np.isnan(out.loc[0, "avg_charge_per_month"])


def test_ratio_builder_survives_zero_tenure():
    df = pd.DataFrame(
        {
            "tenure_months": [0],
            "monthly_charges": [70.0],
            "total_charges": [0.0],
            "support_calls_3m": [1],
            "num_services": [1],
        }
    )
    out = RatioFeatureBuilder().fit_transform(df)
    assert np.isfinite(out["avg_charge_per_month"]).all()


def test_ratio_builder_does_not_mutate_input(frame):
    original = frame.copy(deep=True)
    RatioFeatureBuilder().fit_transform(frame)
    pd.testing.assert_frame_equal(frame, original)


def test_date_builder_drops_raw_column(frame):
    out = DateFeatureBuilder(column="snapshot_date").fit_transform(frame)
    assert "snapshot_date" not in out.columns
    assert out["snapshot_month"].tolist() == [1.0, 7.0, 3.0]
    assert out["snapshot_quarter"].tolist() == [1.0, 3.0, 1.0]


def test_rare_grouper_collapses_infrequent_categories():
    df = pd.DataFrame({"region": ["a"] * 97 + ["b", "c", "d"]})
    grouper = RareCategoryGrouper(threshold=0.02).fit(df)
    out = grouper.transform(df)
    assert set(out["region"].unique()) == {"a", "__rare__"}


def test_rare_grouper_maps_unseen_category_at_predict_time():
    """Категория, которой не было в трейне, не должна ломать инференс."""
    train = pd.DataFrame({"region": ["a"] * 50 + ["b"] * 50})
    grouper = RareCategoryGrouper(threshold=0.05).fit(train)
    out = grouper.transform(pd.DataFrame({"region": ["mars"]}))
    assert out["region"].iloc[0] == "__rare__"


def test_feature_pipeline_output_is_finite_and_stable(cfg, raw_df):
    pipeline = build_feature_pipeline(cfg, scale=False)
    features = [*cfg.feature_columns, cfg.data.time_column]
    train = raw_df.iloc[:2000][features]
    test = raw_df.iloc[2000:][features]

    pipeline.fit(train)
    check_is_fitted(pipeline.named_steps["preprocess"])

    transformed = pipeline.transform(test)
    assert np.isfinite(transformed).all(), "После импьютации не должно остаться NaN/inf"
    assert transformed.shape[0] == len(test)
    # Ширина матрицы фиксируется на fit: в проде колонки не должны «плавать»
    assert pipeline.transform(train).shape[1] == transformed.shape[1]


def test_pipeline_is_invariant_to_column_order(cfg, raw_df):
    """ColumnTransformer обращается к колонкам по имени, а не по позиции."""
    pipeline = build_feature_pipeline(cfg, scale=False)
    features = [*cfg.feature_columns, cfg.data.time_column]
    train = raw_df.iloc[:1500][features]
    pipeline.fit(train)

    shuffled = train.iloc[:100][list(reversed(features))]
    np.testing.assert_allclose(
        pipeline.transform(train.iloc[:100]), pipeline.transform(shuffled), rtol=1e-9
    )

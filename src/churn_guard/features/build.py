"""Feature engineering как часть sklearn-пайплайна.

Ключевое требование: всё, что делается с признаками, живёт внутри
эстиматора. Тогда `joblib.load(model).predict_proba(raw_df)` в API даёт
ровно то же, что и на обучении — без параллельной реализации фич в
сервисе и без класса ошибок «в проде забыли поделить на tenure».

Все трансформеры реализуют `get_feature_names_out`, поэтому важность
признаков и SHAP читаются в человеческих именах.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_guard.config import Config

RATIO_FEATURES = [
    "avg_charge_per_month",
    "charge_delta",
    "charge_delta_ratio",
    "calls_per_year",
    "services_per_currency",
    "is_new_customer",
]
DATE_FEATURES = ["snapshot_month", "snapshot_quarter"]


class RatioFeatureBuilder(BaseEstimator, TransformerMixin):
    """Отношения и разности, которые дерево само не выведет.

    Дерево делает только осевые разрезы, поэтому `total / tenure` ему
    недоступно как понятие — его нужно подать явно. Самый сильный признак
    здесь `charge_delta`: насколько текущий платёж выше исторического
    среднего. Это прокси недавнего повышения цены — классический триггер
    оттока.
    """

    def __init__(self, epsilon: float = 1e-6) -> None:
        self.epsilon = epsilon

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> RatioFeatureBuilder:
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        tenure = X["tenure_months"].astype(float).clip(lower=1)
        monthly = X["monthly_charges"].astype(float)
        total = X["total_charges"].astype(float)

        avg_charge = total / tenure
        X["avg_charge_per_month"] = avg_charge
        X["charge_delta"] = monthly - avg_charge
        X["charge_delta_ratio"] = (monthly - avg_charge) / (avg_charge + self.epsilon)
        X["calls_per_year"] = X["support_calls_3m"].astype(float) * 4.0
        X["services_per_currency"] = X["num_services"].astype(float) / (monthly + self.epsilon)
        X["is_new_customer"] = (X["tenure_months"] <= 3).astype(int)

        # У новичков total_charges пуст -> производные тоже NaN.
        # Не заполняем здесь: этим займётся импьютер, а флаг is_new_customer
        # сохранит для модели сам факт пропуска.
        return X.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        base = list(input_features if input_features is not None else self.feature_names_in_)
        return np.asarray(base + RATIO_FEATURES, dtype=object)


class DateFeatureBuilder(BaseEstimator, TransformerMixin):
    """Календарные признаки из даты скоринга.

    Сознательно без «дней с эпохи»: такой признак монотонно растёт, на
    out-of-time периоде уходит за пределы обучающего диапазона, и дерево
    начинает экстраполировать константой. Оставляем только циклическое —
    месяц и квартал, они переносятся на будущее.
    """

    def __init__(self, column: str = "snapshot_date", drop: bool = True) -> None:
        self.column = column
        self.drop = drop

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> DateFeatureBuilder:
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.column not in X.columns:
            X["snapshot_month"] = np.nan
            X["snapshot_quarter"] = np.nan
            return X
        dates = pd.to_datetime(X[self.column], errors="coerce")
        X["snapshot_month"] = dates.dt.month.astype(float)
        X["snapshot_quarter"] = dates.dt.quarter.astype(float)
        if self.drop:
            X = X.drop(columns=[self.column])
        return X

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        base = list(input_features if input_features is not None else self.feature_names_in_)
        if self.drop and self.column in base:
            base.remove(self.column)
        return np.asarray(base + DATE_FEATURES, dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Схлопывает редкие категории в `__rare__`.

    Регион `arctic` встречается в 0.5% строк: OHE даёт почти пустую
    колонку, на которой дерево переобучается, а в новом срезе она может
    вообще отсутствовать. Порог берём по обучающей выборке и фиксируем.
    """

    def __init__(self, threshold: float = 0.01, placeholder: str = "__rare__") -> None:
        self.threshold = threshold
        self.placeholder = placeholder

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> RareCategoryGrouper:
        X = pd.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        self.frequent_: dict[str, set] = {}
        for col in X.columns:
            freq = X[col].astype("object").value_counts(normalize=True, dropna=True)
            self.frequent_[col] = set(freq[freq >= self.threshold].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        for col, keep in self.frequent_.items():
            if col not in X.columns:
                continue
            values = X[col].astype("object")
            X[col] = values.where(values.isin(keep) | values.isna(), self.placeholder)
        return X.astype("object")

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        base = input_features if input_features is not None else self.feature_names_in_
        return np.asarray(list(base), dtype=object)


def build_preprocessor(cfg: Config, *, scale: bool) -> ColumnTransformer:
    """ColumnTransformer поверх инженерных признаков.

    `scale=True` нужен линейным моделям; для градиентного бустинга
    масштабирование бесполезно и только замедляет.
    """
    numeric = [*cfg.features.numeric, *RATIO_FEATURES, *DATE_FEATURES]
    categorical = list(cfg.features.categorical)

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        [
            ("rare", RareCategoryGrouper(threshold=cfg.features.rare_category_threshold)),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric),
            ("cat", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_feature_pipeline(cfg: Config, *, scale: bool) -> Pipeline:
    """Полная предобработка: сырой DataFrame -> матрица признаков."""
    return Pipeline(
        [
            ("ratios", RatioFeatureBuilder()),
            ("dates", DateFeatureBuilder(column=cfg.data.time_column)),
            ("preprocess", build_preprocessor(cfg, scale=scale)),
        ]
    )

"""Фабрика эстиматоров: пайплайн собирается по имени модели из конфига."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_guard.config import Config
from churn_guard.features.build import build_feature_pipeline

#: Линейным моделям нужен StandardScaler, деревьям — нет.
NEEDS_SCALING = {"logreg"}


def _build_classifier(name: str, params: dict[str, Any], seed: int) -> BaseEstimator:
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        defaults: dict[str, Any] = {
            "objective": "binary",
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        return LGBMClassifier(**{**defaults, **params})

    if name == "logreg":
        defaults = {"max_iter": 2000, "random_state": seed, "class_weight": "balanced"}
        return LogisticRegression(**{**defaults, **params})

    raise ValueError(f"Неизвестная модель: {name!r}. Доступно: lightgbm, logreg")


def build_model(cfg: Config, *, params: dict[str, Any] | None = None) -> Pipeline:
    """Возвращает end-to-end пайплайн: сырой DataFrame -> вероятность оттока."""
    name = cfg.model.name
    model_params = cfg.model.params if params is None else params
    feature_pipeline = build_feature_pipeline(cfg, scale=name in NEEDS_SCALING)
    classifier = _build_classifier(name, dict(model_params), cfg.seed)
    return Pipeline([*feature_pipeline.steps, ("classifier", classifier)])

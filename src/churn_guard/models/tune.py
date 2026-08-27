"""Подбор гиперпараметров через Optuna.

Оптимизируем average_precision, а не accuracy или ROC-AUC: класс
несбалансирован (18%), а решение принимается по верхушке скоринга — PR-AUC
чувствительна ровно к этому. Валидация — стратифицированный K-fold внутри
обучающего периода, тестовый OOT-срез в подборе не участвует вообще.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn_guard.config import Config
from churn_guard.models.factory import build_model

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 150),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        }
    if model_name == "logreg":
        return {
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "penalty": "l2",
        }
    raise ValueError(f"Нет пространства поиска для модели {model_name!r}")


def tune(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Config,
) -> tuple[dict[str, Any], float, optuna.Study]:
    """Возвращает лучшие параметры, лучший CV-скор и объект study."""
    cv = StratifiedKFold(n_splits=cfg.tuning.cv_folds, shuffle=True, random_state=cfg.seed)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, cfg.model.name)
        model = build_model(cfg, params=params)
        scores = cross_val_score(
            model, X, y, cv=cv, scoring=cfg.tuning.metric, n_jobs=1, error_score="raise"
        )
        # Штрафуем нестабильность: параметры с высоким разбросом по фолдам
        # обычно разваливаются на новом периоде.
        return float(np.mean(scores) - 0.5 * np.std(scores))

    sampler = optuna.samplers.TPESampler(seed=cfg.seed, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=cfg.tuning.n_trials,
        timeout=cfg.tuning.timeout,
        show_progress_bar=False,
    )

    logger.info("Лучший CV-скор (%s): %.4f", cfg.tuning.metric, study.best_value)
    best = {**cfg.model.params, **study.best_params}
    return best, float(study.best_value), study

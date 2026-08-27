"""Обучение: CV -> (опционально) тюнинг -> калибровка -> порог -> OOT-оценка.

Порядок шагов не случаен и это главное содержание модуля:

1. Кросс-валидация на train — оценка дисперсии качества.
2. Optuna — только на train, тест не трогаем.
3. Калибровка на valid. Бустинг выдаёт «уверенные» скоры, которые не равны
   вероятностям; но бизнес-порог считается через ожидаемую прибыль, а она
   требует именно вероятность. Без калибровки экономика посчитана неверно.
4. Порог — тоже на valid. Подбор порога по тесту — утечка.
5. OOT-тест трогаем ровно один раз, в самом конце.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn_guard.config import Config
from churn_guard.data.loader import Split, dataset_fingerprint, load_dataset, time_split
from churn_guard.models.bundle import (
    ModelBundle,
    ModelMetadata,
    current_environment,
    read_git_sha,
    utc_now,
)
from churn_guard.models.factory import build_model
from churn_guard.models.metrics import (
    campaign_outcome,
    classification_report,
    optimize_threshold,
)
from churn_guard.tracking import get_tracker

logger = logging.getLogger(__name__)


def _calibrate(estimator, X_valid: pd.DataFrame, y_valid: pd.Series, method: str):
    """Калибровка уже обученного пайплайна на отложенной выборке.

    В sklearn >= 1.6 `cv="prefit"` заменён на `FrozenEstimator`; поддерживаем
    оба пути, чтобы репозиторий не ломался на разных версиях.
    """
    try:
        from sklearn.frozen import FrozenEstimator

        calibrated = CalibratedClassifierCV(FrozenEstimator(estimator), method=method)
    except ImportError:  # pragma: no cover - sklearn < 1.6
        calibrated = CalibratedClassifierCV(estimator, method=method, cv="prefit")
    return calibrated.fit(X_valid, y_valid)


def cross_validate_model(X: pd.DataFrame, y: pd.Series, cfg: Config) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=cfg.tuning.cv_folds, shuffle=True, random_state=cfg.seed)
    result: dict[str, float] = {}
    for scoring in ("roc_auc", "average_precision"):
        scores = cross_val_score(build_model(cfg), X, y, cv=cv, scoring=scoring, n_jobs=1)
        result[f"cv_{scoring}_mean"] = round(float(scores.mean()), 4)
        result[f"cv_{scoring}_std"] = round(float(scores.std()), 4)
    return result


def train_pipeline(
    cfg: Config,
    *,
    split: Split | None = None,
    run_cv: bool = True,
    save: bool = True,
) -> tuple[ModelBundle, dict[str, Any]]:
    """Полный цикл обучения. Возвращает готовый артефакт и отчёт."""
    fingerprint = None
    if split is None:
        df = load_dataset(cfg.data.reference_path)
        fingerprint = dataset_fingerprint(df)
        split = time_split(df, cfg)

    logger.info("Размеры выборок: %s", split.describe())
    tracker = get_tracker(cfg.tracking)
    report: dict[str, Any] = {"splits": split.describe(), "model": cfg.model.name}

    params: dict[str, Any] = dict(cfg.model.params)

    if cfg.tuning.enabled:
        from churn_guard.models.tune import tune

        logger.info("Запускаю подбор гиперпараметров: %d трайлов", cfg.tuning.n_trials)
        params, best_score, study = tune(split.X_train, split.y_train, cfg)
        report["tuning"] = {
            "best_cv_score": round(best_score, 4),
            "metric": cfg.tuning.metric,
            "n_trials": len(study.trials),
            "best_params": params,
        }

    if run_cv:
        cv_metrics = cross_validate_model(split.X_train, split.y_train, cfg)
        report["cross_validation"] = cv_metrics
        tracker.log_metrics(cv_metrics)
        logger.info("CV: %s", cv_metrics)

    # --- Обучение и калибровка -----------------------------------------
    model = build_model(cfg, params=params)
    model.fit(split.X_train, split.y_train)

    if cfg.calibration.enabled:
        estimator = _calibrate(model, split.X_valid, split.y_valid, cfg.calibration.method)
        report["calibration"] = {"method": cfg.calibration.method, "fitted_on": "valid"}
    else:
        estimator = model
        report["calibration"] = {"method": None}

    valid_proba = estimator.predict_proba(split.X_valid)[:, 1]
    threshold, curve = optimize_threshold(split.y_valid.to_numpy(), valid_proba, cfg.business)
    logger.info("Оптимальный по прибыли порог: %.3f", threshold)

    report["valid"] = classification_report(split.y_valid.to_numpy(), valid_proba, threshold)
    report["threshold"] = {
        "value": threshold,
        "selected_on": "valid",
        "criterion": "expected_campaign_profit",
        "curve": curve[::10],  # прореженная кривая для графика
    }

    # --- Единственный контакт с OOT-тестом ------------------------------
    test_proba = estimator.predict_proba(split.X_test)[:, 1]
    report["test_oot"] = classification_report(split.y_test.to_numpy(), test_proba, threshold)
    report["test_oot_campaign"] = asdict(
        campaign_outcome(split.y_test.to_numpy(), test_proba, threshold, cfg.business)
    )
    baseline = asdict(campaign_outcome(split.y_test.to_numpy(), test_proba, 0.5, cfg.business))
    contact_all = asdict(campaign_outcome(split.y_test.to_numpy(), test_proba, 0.0, cfg.business))
    report["baselines"] = {"threshold_0.5": baseline, "contact_everyone": contact_all}

    logger.info("OOT: %s", report["test_oot"])
    logger.info(
        "Прибыль кампании: оптимальный порог %.0f против %.0f при 0.5",
        report["test_oot_campaign"]["profit"],
        baseline["profit"],
    )

    metadata = ModelMetadata(
        model_name=cfg.model.name,
        trained_at=utc_now(),
        git_sha=read_git_sha(),
        data_fingerprint=fingerprint,
        n_train_rows=len(split.y_train),
        feature_columns=list(split.X_train.columns),
        params=params,
        metrics={"valid": report["valid"], "test_oot": report["test_oot"]},
        business=asdict(cfg.business),
        environment=current_environment(),
    )
    bundle = ModelBundle(estimator=estimator, threshold=threshold, metadata=metadata)

    tracker.log_params({"model": cfg.model.name, **params})
    tracker.log_metrics(report["valid"], prefix="valid_")
    tracker.log_metrics(report["test_oot"], prefix="oot_")
    tracker.log_metrics({"threshold": threshold, "profit": report["test_oot_campaign"]["profit"]})

    if save:
        path = bundle.save(cfg.paths.models_dir)
        tracker.log_artifact(path)
        report["model_path"] = str(path)
        logger.info("Модель сохранена: %s", path)

    tracker.finish()
    return bundle, report


def permutation_importance_report(
    bundle: ModelBundle,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_repeats: int = 5,
    seed: int = 42,
    top_k: int = 15,
) -> list[dict[str, float]]:
    """Permutation importance на OOT-срезе.

    Встроенный `feature_importances_` LightGBM считает частоту сплитов и
    систематически завышает признаки с большим числом уникальных значений.
    Перестановочная важность отвечает на нужный вопрос: насколько просядет
    PR-AUC на невиданных данных, если этот признак сломается.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        bundle.estimator,
        X,
        y,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    rows = [
        {
            "feature": str(name),
            "importance_mean": round(float(mean), 5),
            "importance_std": round(float(std), 5),
        }
        for name, mean, std in zip(
            X.columns, result.importances_mean, result.importances_std, strict=False
        )
    ]
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    return rows[:top_k]


def compare_with_baseline(cfg: Config, split: Split) -> dict[str, dict[str, float]]:
    """Обучает логрег рядом с бустингом на одном и том же сплите.

    Без бейзлайна цифра «PR-AUC 0.60» не значит ничего. Если разрыв с
    логрегом внутри шума — сложную модель в прод тащить незачем.

    Сравниваются некалиброванные модели: калибровка меняет ранжирование
    (изотоническая регрессия склеивает соседние скоры в ступеньки), и
    сравнивать калиброванного кандидата с сырым бейзлайном нечестно.
    Бустинг берёт параметры из конфига — те, что реально поедут в прод.
    """
    from dataclasses import replace

    comparison: dict[str, dict[str, float]] = {}
    for name in ("logreg", "lightgbm"):
        params = cfg.model.params if name == cfg.model.name else {}
        local_cfg = replace(cfg, model=replace(cfg.model, name=name, params=params))
        model = build_model(local_cfg)
        model.fit(split.X_train, split.y_train)
        proba = model.predict_proba(split.X_test)[:, 1]
        comparison[name] = classification_report(split.y_test.to_numpy(), proba, 0.5)
    return comparison


def calibration_tradeoff(
    cfg: Config,
    split: Split,
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Сравнивает отсутствие калибровки, Platt и изотоническую регрессию.

    Здесь легко унаследовать чужой вывод вместо своего. Расхожее правило
    «бустинг плохо калиброван, ставь изотонику» верно для агрессивно
    обученных моделей; у сильно регуляризованной с малым learning_rate
    скоры уже близки к вероятностям, и изотоника только вредит.

    Различие между методами не косметическое:
      * Platt строго монотонен -> порядок объектов сохраняется, метрики
        ранжирования не меняются ни на цифру;
      * изотоническая регрессия монотонна нестрого -> соседние скоры
        схлопываются в ступеньки, появляются связки, PR-AUC падает.

    Функция ничего не выбирает за инженера, а кладёт три строки в отчёт.
    """
    model = build_model(cfg, params=params)
    model.fit(split.X_train, split.y_train)
    y_test = split.y_test.to_numpy()

    result = {"none": classification_report(y_test, model.predict_proba(split.X_test)[:, 1], 0.5)}
    for method in ("sigmoid", "isotonic"):
        calibrated = _calibrate(model, split.X_valid, split.y_valid, method)
        result[method] = classification_report(
            y_test, calibrated.predict_proba(split.X_test)[:, 1], 0.5
        )
    return result


def probability_bins(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Таблица калибровки: предсказанная вероятность против фактической."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_proba)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop", labels=False)
    grouped = df.groupby("bin", observed=True).agg(
        mean_predicted=("p", "mean"), fraction_positive=("y", "mean"), count=("y", "size")
    )
    # Обращаемся по ключу, а не через атрибут: `row.count` — это метод
    # pandas, а не колонка, и молча вернёт связанный метод.
    return [
        {
            "bin": int(idx),
            "mean_predicted": round(float(row["mean_predicted"]), 4),
            "fraction_positive": round(float(row["fraction_positive"]), 4),
            "count": int(row["count"]),
        }
        for idx, row in grouped.iterrows()
    ]

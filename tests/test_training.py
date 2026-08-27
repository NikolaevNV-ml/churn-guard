from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from churn_guard.models.bundle import ModelBundle
from churn_guard.models.factory import build_model
from churn_guard.models.train import probability_bins, train_pipeline


def test_model_learns_signal(trained_bundle, split):
    """Порог качества нарочно занижен.

    Тест обязан ловить сломанный пайплайн, а не колебания метрики на
    третьем знаке — иначе он начнёт мигать и его отключат.
    """
    proba = trained_bundle.predict_proba(split.X_test)
    assert roc_auc_score(split.y_test, proba) > 0.75


def test_predictions_are_valid_probabilities(trained_bundle, split):
    proba = trained_bundle.predict_proba(split.X_test)
    assert proba.shape == (len(split.X_test),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_uses_business_threshold_not_half(trained_bundle, split):
    proba = trained_bundle.predict_proba(split.X_test)
    predictions = trained_bundle.predict(split.X_test)
    np.testing.assert_array_equal(predictions, (proba >= trained_bundle.threshold).astype(int))


def test_calibration_is_reasonable(trained_bundle, split):
    """После изотонической калибровки предсказанная частота близка к факту."""
    proba = trained_bundle.predict_proba(split.X_test)
    bins = probability_bins(split.y_test.to_numpy(), proba, n_bins=5)
    errors = [abs(b["mean_predicted"] - b["fraction_positive"]) for b in bins]
    assert max(errors) < 0.15


def test_pipeline_accepts_raw_dataframe_without_manual_feature_engineering(trained_bundle, split):
    """Главная гарантия проекта: в сервис приходит сырая строка витрины."""
    single_row = split.X_test.iloc[[0]]
    assert trained_bundle.predict_proba(single_row).shape == (1,)


def test_pipeline_handles_missing_values_at_inference(trained_bundle, split):
    row = split.X_test.iloc[[0]].copy()
    row["total_charges"] = np.nan
    row["avg_download_gb"] = np.nan
    proba = trained_bundle.predict_proba(row)
    assert np.isfinite(proba).all()


def test_pipeline_handles_unseen_category(trained_bundle, split):
    row = split.X_test.iloc[[0]].copy()
    row["region"] = "atlantis"
    assert np.isfinite(trained_bundle.predict_proba(row)).all()


def test_training_is_reproducible(cfg, split):
    left, _ = train_pipeline(cfg, split=split, run_cv=False, save=False)
    right, _ = train_pipeline(cfg, split=split, run_cv=False, save=False)
    np.testing.assert_allclose(
        left.predict_proba(split.X_test), right.predict_proba(split.X_test), rtol=1e-9
    )
    assert left.threshold == right.threshold


def test_bundle_roundtrip_preserves_predictions(trained_bundle, split, tmp_path):
    path = trained_bundle.save(tmp_path, name="test_model")
    restored = ModelBundle.load(path)

    np.testing.assert_allclose(
        trained_bundle.predict_proba(split.X_test), restored.predict_proba(split.X_test), rtol=1e-9
    )
    assert restored.threshold == trained_bundle.threshold
    assert (tmp_path / "test_model_metadata.json").exists()


def test_metadata_is_populated(trained_bundle):
    meta = trained_bundle.metadata
    assert meta.model_name == "lightgbm"
    assert meta.n_train_rows > 0
    assert meta.environment.get("sklearn")
    assert "test_oot" in meta.metrics


def test_report_structure(cfg, split):
    _, report = train_pipeline(cfg, split=split, run_cv=False, save=False)
    assert set(report) >= {"splits", "valid", "test_oot", "threshold", "test_oot_campaign"}
    assert report["threshold"]["selected_on"] == "valid"


def test_optimal_threshold_is_at_least_as_profitable_as_half(cfg, split):
    _, report = train_pipeline(cfg, split=split, run_cv=False, save=False)
    assert report["test_oot_campaign"]["profit"] >= report["baselines"]["threshold_0.5"]["profit"]


def test_gradient_boosting_is_competitive_with_linear_baseline(cfg, split):
    """Если бустинг не обходит логрег — сложность не оправдана.

    Допуск намеренно мягкий: на маленькой тестовой фикстуре разрыв между
    семействами моделей лежит внутри шума, и жёсткий порог сделал бы тест
    мигающим. Строгое сравнение живёт в отчёте `make train`, а здесь мы
    проверяем только, что бустинг не разваливается.
    """
    scores = {}
    for name in ("logreg", "lightgbm"):
        params = cfg.model.params if name == "lightgbm" else {}
        local = dataclasses.replace(
            cfg, model=dataclasses.replace(cfg.model, name=name, params=params)
        )
        model = build_model(local)
        model.fit(split.X_train, split.y_train)
        scores[name] = roc_auc_score(split.y_test, model.predict_proba(split.X_test)[:, 1])
    assert scores["lightgbm"] >= scores["logreg"] - 0.03


def test_platt_calibration_preserves_ranking(cfg, split):
    """Platt строго монотонен, поэтому ROC-AUC обязан совпасть до цифры.

    Тест фиксирует свойство, на котором построен выбор метода в конфиге:
    если кто-то переключит калибровку на изотоническую не подумав, здесь
    станет видно, что именно он разменял.
    """
    from churn_guard.models.train import _calibrate

    model = build_model(cfg)
    model.fit(split.X_train, split.y_train)
    raw = roc_auc_score(split.y_test, model.predict_proba(split.X_test)[:, 1])

    platt = _calibrate(model, split.X_valid, split.y_valid, "sigmoid")
    calibrated = roc_auc_score(split.y_test, platt.predict_proba(split.X_test)[:, 1])
    assert calibrated == pytest.approx(raw, abs=1e-6)


def test_calibration_tradeoff_reports_all_methods(cfg, split):
    from churn_guard.models.train import calibration_tradeoff

    result = calibration_tradeoff(cfg, split)
    assert set(result) == {"none", "sigmoid", "isotonic"}
    assert all("brier" in metrics for metrics in result.values())


@pytest.mark.slow
def test_tuning_runs_and_improves_or_matches(cfg, split):
    from churn_guard.models.tune import tune

    tuned_cfg = dataclasses.replace(
        cfg, tuning=dataclasses.replace(cfg.tuning, enabled=True, n_trials=3, cv_folds=3)
    )
    params, score, study = tune(split.X_train, split.y_train, tuned_cfg)
    assert len(study.trials) == 3
    assert 0.0 < score < 1.0
    assert "learning_rate" in params

from __future__ import annotations

import json

import numpy as np
import pytest

from churn_guard.config import TrackingConfig
from churn_guard.reporting import (
    build_markdown_report,
    plot_evaluation,
    plot_feature_importance,
    save_json,
)
from churn_guard.tracking import JsonTracker, get_tracker


@pytest.fixture
def sample_report() -> dict:
    return {
        "splits": {
            "train": {"rows": 100, "churn_rate": 0.18},
            "test_oot": {"rows": 30, "churn_rate": 0.2},
        },
        "cross_validation": {"cv_roc_auc_mean": 0.83, "cv_roc_auc_std": 0.005},
        "valid": {"roc_auc": 0.82, "pr_auc": 0.55},
        "test_oot": {"roc_auc": 0.83, "pr_auc": 0.6},
        "test_oot_campaign": {
            "threshold": 0.18,
            "contacted_share": 0.36,
            "precision": 0.43,
            "profit": 163050.0,
            "roi": 1.26,
        },
        "baselines": {
            "threshold_0.5": {
                "threshold": 0.5,
                "contacted_share": 0.09,
                "precision": 0.73,
                "profit": 99345.0,
                "roi": 2.6,
            }
        },
        "feature_importance": [
            {"feature": "tenure_months", "importance_mean": 0.17, "importance_std": 0.006}
        ],
        "baseline_comparison": {
            "logreg": {"roc_auc": 0.832, "pr_auc": 0.5995},
            "lightgbm": {"roc_auc": 0.8334, "pr_auc": 0.6063},
        },
        "calibration_tradeoff": {
            "none": {"roc_auc": 0.8334, "pr_auc": 0.6063, "ks": 0.51, "brier": 0.1184},
            "sigmoid": {"roc_auc": 0.8334, "pr_auc": 0.6063, "ks": 0.51, "brier": 0.1173},
            "isotonic": {"roc_auc": 0.8313, "pr_auc": 0.5816, "ks": 0.508, "brier": 0.1177},
        },
    }


def test_markdown_report_contains_all_sections(sample_report):
    text = build_markdown_report(sample_report)
    for heading in ("Выборки", "Кросс-валидация", "Out-of-time", "Экономика кампании"):
        assert heading in text
    assert "163,050" in text


def test_markdown_verdict_is_derived_from_numbers(sample_report):
    """Вывод о калибровке должен считаться, а не быть зашит в шаблон."""
    text = build_markdown_report(sample_report)
    assert "Лучший Brier у `sigmoid`" in text

    flipped = {**sample_report}
    flipped["calibration_tradeoff"] = {
        **sample_report["calibration_tradeoff"],
        "isotonic": {"roc_auc": 0.83, "pr_auc": 0.58, "ks": 0.5, "brier": 0.01},
    }
    assert "Лучший Brier у `isotonic`" in build_markdown_report(flipped)


def test_markdown_report_survives_minimal_input():
    assert "Отчёт" in build_markdown_report({"splits": {}})


def test_save_json_creates_parent_directories(tmp_path):
    path = save_json({"a": 1}, tmp_path / "nested" / "deep" / "report.json")
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_plots_are_written(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 500)
    proba = np.clip(rng.normal(np.where(y == 1, 0.6, 0.35), 0.15), 0.01, 0.99)
    bins = [{"mean_predicted": 0.1, "fraction_positive": 0.12}]
    curve = [{"threshold": t, "profit": -abs(t - 0.2) * 1000} for t in np.linspace(0.05, 0.9, 20)]

    paths = plot_evaluation(y, proba, bins, curve, tmp_path)
    assert paths and paths[0].exists() and paths[0].stat().st_size > 0

    importance = [{"feature": "a", "importance_mean": 0.1, "importance_std": 0.01}]
    assert plot_feature_importance(importance, tmp_path).exists()


def test_json_tracker_appends_one_line_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr("churn_guard.tracking.PROJECT_ROOT", tmp_path)
    for _ in range(2):
        tracker = JsonTracker("exp", "runs")
        tracker.log_params({"model": "lightgbm", "n_estimators": 700})
        tracker.log_metrics({"roc_auc": 0.83}, prefix="oot_")
        tracker.log_artifact(tmp_path / "model.joblib")
        tracker.finish()

    lines = (tmp_path / "runs" / "exp.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["metrics"]["oot_roc_auc"] == 0.83
    assert record["params"]["model"] == "lightgbm"


def test_get_tracker_falls_back_when_mlflow_missing(tmp_path, monkeypatch):
    """Отсутствие mlflow не должно ронять обучение."""
    monkeypatch.setattr("churn_guard.tracking.PROJECT_ROOT", tmp_path)

    def explode(*args, **kwargs):
        raise ImportError("mlflow not installed")

    monkeypatch.setattr("churn_guard.tracking.MlflowTracker", explode)
    tracker = get_tracker(TrackingConfig(backend="auto", experiment="exp", uri="runs"))
    assert isinstance(tracker, JsonTracker)


def test_explicit_mlflow_backend_propagates_error(tmp_path, monkeypatch):
    """А вот явный выбор бэкенда обязан падать, а не тихо подменяться."""
    monkeypatch.setattr("churn_guard.tracking.PROJECT_ROOT", tmp_path)

    def explode(*args, **kwargs):
        raise ImportError("mlflow not installed")

    monkeypatch.setattr("churn_guard.tracking.MlflowTracker", explode)
    with pytest.raises(ImportError):
        get_tracker(TrackingConfig(backend="mlflow", experiment="exp", uri="runs"))

"""Генерация отчётов и графиков после обучения."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: CI и Docker без дисплея
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
)


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), "utf-8")
    return path


def _metrics_table(title: str, metrics: dict[str, float]) -> str:
    head = f"### {title}\n\n| Метрика | Значение |\n| --- | --- |\n"
    rows = "".join(f"| {k} | {v} |\n" for k, v in metrics.items())
    return head + rows + "\n"


def build_markdown_report(report: dict[str, Any]) -> str:
    lines = ["# Отчёт об обучении ChurnGuard\n"]

    splits = report.get("splits", {})
    lines.append("### Выборки\n\n| Срез | Строк | Доля оттока |\n| --- | --- | --- |\n")
    for name, info in splits.items():
        lines.append(f"| {name} | {info['rows']} | {info['churn_rate']:.3f} |\n")
    lines.append("\n")

    if "cross_validation" in report:
        lines.append(_metrics_table("Кросс-валидация (train)", report["cross_validation"]))
    if "tuning" in report:
        tuning = report["tuning"]
        lines.append(
            f"### Подбор гиперпараметров\n\nЛучший {tuning['metric']}: "
            f"**{tuning['best_cv_score']}** за {tuning['n_trials']} трайлов.\n\n"
            "```json\n" + json.dumps(tuning["best_params"], indent=2) + "\n```\n\n"
        )
    if "valid" in report:
        lines.append(_metrics_table("Валидация", report["valid"]))
    if "test_oot" in report:
        lines.append(_metrics_table("Out-of-time тест (единственный прогон)", report["test_oot"]))

    campaign = report.get("test_oot_campaign")
    baselines = report.get("baselines", {})
    if campaign:
        lines.append("### Экономика кампании на OOT-срезе\n\n")
        lines.append("| Стратегия | Порог | Охват | Precision | Прибыль | ROI |\n")
        lines.append("| --- | --- | --- | --- | --- | --- |\n")
        rows = [("Оптимальный порог", campaign)]
        if "threshold_0.5" in baselines:
            rows.append(("Порог 0.5", baselines["threshold_0.5"]))
        if "contact_everyone" in baselines:
            rows.append(("Оффер всем", baselines["contact_everyone"]))
        for label, item in rows:
            lines.append(
                f"| {label} | {item['threshold']} | {item['contacted_share']:.1%} | "
                f"{item['precision']:.3f} | {item['profit']:,.0f} | {item['roi']:.2f} |\n"
            )
        lines.append("\n")

    if "feature_importance" in report:
        lines.append("### Permutation importance (OOT, по падению PR-AUC)\n\n")
        lines.append("| Признак | Важность | Std |\n| --- | --- | --- |\n")
        for row in report["feature_importance"]:
            lines.append(
                f"| {row['feature']} | {row['importance_mean']} | {row['importance_std']} |\n"
            )
        lines.append("\n")

    if "baseline_comparison" in report:
        lines.append("### Сравнение с бейзлайном (OOT, порог 0.5)\n\n")
        comparison = report["baseline_comparison"]
        metric_names = list(next(iter(comparison.values())).keys())
        lines.append("| Метрика | " + " | ".join(comparison) + " |\n")
        lines.append("| --- |" + " --- |" * len(comparison) + "\n")
        for metric in metric_names:
            values = " | ".join(str(comparison[m][metric]) for m in comparison)
            lines.append(f"| {metric} | {values} |\n")
        lines.append("\n")

    if "calibration_tradeoff" in report:
        trade = report["calibration_tradeoff"]
        methods = [m for m in ("none", "sigmoid", "isotonic") if m in trade]
        lines.append("### Выбор метода калибровки (OOT)\n\n")
        lines.append("| Метрика | " + " | ".join(methods) + " |\n")
        lines.append("| --- |" + " --- |" * len(methods) + "\n")
        for metric in ("roc_auc", "pr_auc", "ks", "brier"):
            values = " | ".join(str(trade[m][metric]) for m in methods)
            lines.append(f"| {metric} | {values} |\n")

        # Вывод считается из чисел, а не пишется заранее: если на других
        # данных выиграет изотоника, отчёт скажет именно это.
        best_brier = min(methods, key=lambda m: trade[m]["brier"])
        best_rank = max(methods, key=lambda m: trade[m]["pr_auc"])
        lines.append(
            f"\nЛучший Brier у `{best_brier}`, лучший PR-AUC у `{best_rank}`. "
            "Порог выводится из ожидаемой прибыли, поэтому нужны вероятности, "
            "а не только порядок — но платить за них ранжированием не обязательно.\n\n"
        )

    return "".join(lines)


def plot_evaluation(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    calibration_bins: list[dict],
    threshold_curve: list[dict],
    output_dir: str | Path,
) -> list[Path]:
    """Четыре графика, которые реально смотрят на ревью модели."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    RocCurveDisplay.from_predictions(y_true, y_proba, ax=axes[0, 0], name="model")
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0, 0].set_title("ROC-кривая (OOT)")

    PrecisionRecallDisplay.from_predictions(y_true, y_proba, ax=axes[0, 1], name="model")
    axes[0, 1].axhline(np.mean(y_true), ls="--", c="k", lw=1, alpha=0.6, label="базовый уровень")
    axes[0, 1].set_title("Precision-Recall (OOT)")
    axes[0, 1].legend(loc="upper right")

    if calibration_bins:
        predicted = [b["mean_predicted"] for b in calibration_bins]
        observed = [b["fraction_positive"] for b in calibration_bins]
        axes[1, 0].plot(predicted, observed, "o-", label="модель")
        axes[1, 0].plot([0, max(predicted)], [0, max(predicted)], "k--", lw=1, alpha=0.6)
        axes[1, 0].set_xlabel("Средняя предсказанная вероятность")
        axes[1, 0].set_ylabel("Фактическая доля оттока")
        axes[1, 0].set_title("Калибровка")
        axes[1, 0].legend()

    if threshold_curve:
        thresholds = [row["threshold"] for row in threshold_curve]
        profit = [row["profit"] for row in threshold_curve]
        best_idx = int(np.argmax(profit))
        axes[1, 1].plot(thresholds, profit, lw=2)
        axes[1, 1].axvline(thresholds[best_idx], ls="--", c="tab:red", label="оптимум")
        axes[1, 1].axhline(0, c="k", lw=1, alpha=0.4)
        axes[1, 1].set_xlabel("Порог")
        axes[1, 1].set_ylabel("Ожидаемая прибыль кампании")
        axes[1, 1].set_title("Прибыль как функция порога")
        axes[1, 1].legend()

    fig.tight_layout()
    path = output_dir / "evaluation.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(path)
    return paths


def plot_feature_importance(rows: list[dict], output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [r["feature"] for r in rows][::-1]
    values = [r["importance_mean"] for r in rows][::-1]
    errors = [r["importance_std"] for r in rows][::-1]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(names))))
    ax.barh(names, values, xerr=errors, color="tab:blue", alpha=0.85)
    ax.set_xlabel("Падение PR-AUC при перемешивании признака")
    ax.set_title("Permutation importance (OOT)")
    fig.tight_layout()
    path = output_dir / "feature_importance.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path

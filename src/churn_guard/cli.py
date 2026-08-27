"""Единая точка входа: `python -m churn_guard.cli <команда>`.

argparse, а не typer/click — минус зависимость ради подкоманд, которых
пять штук. Каждая команда делает один шаг пайплайна и может запускаться
отдельно, что важно для оркестраторов вроде Airflow.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

from churn_guard.config import PROJECT_ROOT, Config, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("churn_guard")


# --------------------------------------------------------------------- data
def cmd_generate_data(args: argparse.Namespace, cfg: Config) -> int:
    from churn_guard.data.generate import generate_dataset

    out_dir = PROJECT_ROOT / cfg.data.dir
    out_dir.mkdir(parents=True, exist_ok=True)

    reference = generate_dataset(cfg.data.n_rows, base_rate=cfg.data.base_rate, seed=cfg.seed)
    reference.to_parquet(cfg.data.reference_path, index=False)
    logger.info(
        "Reference: %s строк, доля оттока %.3f -> %s",
        len(reference),
        reference[cfg.data.target].mean(),
        cfg.data.reference_path,
    )

    current = generate_dataset(
        max(2000, cfg.data.n_rows // 4),
        base_rate=cfg.data.base_rate + 0.05,
        seed=cfg.seed + 1,
        start="2025-01-01",
        end="2025-07-01",
        drift=True,
    )
    current.to_parquet(cfg.data.current_path, index=False)
    logger.info(
        "Current (со сдвигом распределений): %s строк -> %s",
        len(current),
        cfg.data.current_path,
    )
    return 0


# -------------------------------------------------------------------- train
def cmd_train(args: argparse.Namespace, cfg: Config) -> int:
    from churn_guard.data.loader import load_dataset, time_split
    from churn_guard.models.train import (
        calibration_tradeoff,
        compare_with_baseline,
        permutation_importance_report,
        probability_bins,
        train_pipeline,
    )
    from churn_guard.reporting import (
        build_markdown_report,
        plot_evaluation,
        plot_feature_importance,
        save_json,
    )

    df = load_dataset(cfg.data.reference_path)
    split = time_split(df, cfg)
    bundle, report = train_pipeline(cfg, split=split, run_cv=not args.skip_cv)

    if not args.fast:
        logger.info("Считаю permutation importance...")
        report["feature_importance"] = permutation_importance_report(
            bundle, split.X_test, split.y_test, seed=cfg.seed
        )
        logger.info("Сравниваю с бейзлайном...")
        report["baseline_comparison"] = compare_with_baseline(cfg, split)
        report["calibration_tradeoff"] = calibration_tradeoff(cfg, split)

    test_proba = bundle.predict_proba(split.X_test)
    report["calibration_bins"] = probability_bins(split.y_test.to_numpy(), test_proba)

    reports_dir = cfg.paths.reports_dir
    save_json(report, reports_dir / "training_report.json")
    (reports_dir / "training_report.md").write_text(build_markdown_report(report), "utf-8")

    plot_evaluation(
        split.y_test.to_numpy(),
        test_proba,
        report["calibration_bins"],
        report["threshold"]["curve"],
        reports_dir,
    )
    if "feature_importance" in report:
        plot_feature_importance(report["feature_importance"], reports_dir)

    logger.info("Отчёты записаны в %s", reports_dir)
    print(json.dumps(report["test_oot"], indent=2, ensure_ascii=False))
    return 0


# ----------------------------------------------------------------- evaluate
def cmd_evaluate(args: argparse.Namespace, cfg: Config) -> int:
    from churn_guard.data.loader import load_dataset, time_split
    from churn_guard.models.bundle import ModelBundle
    from churn_guard.models.metrics import campaign_outcome, classification_report

    bundle = ModelBundle.load(args.model or cfg.paths.models_dir / "model.joblib")
    df = load_dataset(args.data or cfg.data.reference_path)

    if cfg.data.target in df.columns:
        split = time_split(df, cfg)
        X, y = split.X_test, split.y_test
    else:
        raise SystemExit("В данных нет колонки таргета — оценивать не на чем")

    proba = bundle.predict_proba(X)
    metrics = classification_report(y.to_numpy(), proba, bundle.threshold)
    campaign = dataclasses.asdict(
        campaign_outcome(y.to_numpy(), proba, bundle.threshold, cfg.business)
    )
    print(json.dumps({"metrics": metrics, "campaign": campaign}, indent=2, ensure_ascii=False))
    return 0


# -------------------------------------------------------------------- drift
def cmd_drift(args: argparse.Namespace, cfg: Config) -> int:
    from churn_guard.data.loader import load_dataset
    from churn_guard.models.bundle import ModelBundle
    from churn_guard.monitoring.drift import detect_drift, prediction_drift
    from churn_guard.reporting import save_json

    reference = load_dataset(args.reference or cfg.data.reference_path)
    current = load_dataset(args.current or cfg.data.current_path)

    report = detect_drift(
        reference,
        current,
        numeric=cfg.features.numeric,
        categorical=cfg.features.categorical,
        cfg=cfg.drift,
    )

    model_path = Path(args.model or cfg.paths.models_dir / "model.joblib")
    pred_drift: dict[str, float] = {}
    if model_path.exists():
        bundle = ModelBundle.load(model_path)
        features = [c for c in cfg.feature_columns if c in reference.columns]
        features.append(cfg.data.time_column)
        pred_drift = prediction_drift(
            bundle.predict_proba(reference[features]),
            bundle.predict_proba(current[features]),
        )
        report = dataclasses.replace(report, prediction_drift=pred_drift)

    save_json(report.to_dict(), cfg.paths.reports_dir / "drift_report.json")
    print(report.features.to_string(index=False))
    print()
    print(report.summary())

    if args.fail_on_alert and report.alerts:
        logger.error("Обнаружен критический дрейф — код возврата 1 для CI/оркестратора")
        return 1
    return 0


# -------------------------------------------------------------------- serve
def cmd_serve(args: argparse.Namespace, cfg: Config) -> int:
    import uvicorn

    uvicorn.run(
        "churn_guard.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churn-guard",
        description="Прогноз оттока абонентов: данные, обучение, оценка, дрейф, сервис",
    )
    parser.add_argument("--config", type=Path, default=None, help="Путь к YAML-конфигу")
    parser.add_argument(
        "--model-name", dest="model__name", default=None, choices=["lightgbm", "logreg"]
    )
    parser.add_argument("--tune", dest="tuning__enabled", action="store_true", default=None)
    parser.add_argument("--n-trials", dest="tuning__n_trials", type=int, default=None)
    parser.add_argument("--seed", dest="seed", type=int, default=None)

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("generate-data", help="Сгенерировать reference и current датасеты")

    train = sub.add_parser("train", help="Обучить модель и собрать отчёты")
    train.add_argument("--skip-cv", action="store_true", help="Пропустить кросс-валидацию")
    train.add_argument("--fast", action="store_true", help="Без importance и бейзлайна")

    evaluate = sub.add_parser("evaluate", help="Оценить сохранённую модель")
    evaluate.add_argument("--model", type=Path, default=None)
    evaluate.add_argument("--data", type=Path, default=None)

    drift = sub.add_parser("drift", help="Отчёт о дрейфе данных и предсказаний")
    drift.add_argument("--reference", type=Path, default=None)
    drift.add_argument("--current", type=Path, default=None)
    drift.add_argument("--model", type=Path, default=None)
    drift.add_argument("--fail-on-alert", action="store_true", help="Ненулевой exit code при alert")

    serve = sub.add_parser("serve", help="Поднять FastAPI-сервис")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    return parser


COMMANDS = {
    "generate-data": cmd_generate_data,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "drift": cmd_drift,
    "serve": cmd_serve,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {
        key: value
        for key, value in vars(args).items()
        if "__" in key or key == "seed"
        if value is not None
    }
    cfg = load_config(args.config, **overrides)
    return COMMANDS[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())

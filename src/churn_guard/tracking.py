"""Логирование экспериментов.

MLflow — стандарт, но тянуть его как жёсткую зависимость ради pet-проекта
неправильно: CI начинает ставить полкилограмма пакетов, а `make train` не
работает без сервера. Поэтому интерфейс один, бэкенда два: если mlflow
установлен — пишем в него, иначе в JSONL. Код обучения об этом не знает.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from churn_guard.config import PROJECT_ROOT, TrackingConfig


class Tracker(Protocol):
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None: ...
    def log_artifact(self, path: str | Path) -> None: ...
    def finish(self) -> None: ...


class JsonTracker:
    """Минимальный бэкенд: одна строка JSON на запуск в `runs.jsonl`."""

    def __init__(self, experiment: str, uri: str) -> None:
        self.path = PROJECT_ROOT / uri / f"{experiment}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.record: dict[str, Any] = {
            "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "params": {},
            "metrics": {},
            "artifacts": [],
        }

    def log_params(self, params: dict[str, Any]) -> None:
        self.record["params"].update({k: _jsonable(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        self.record["metrics"].update({f"{prefix}{k}": v for k, v in metrics.items()})

    def log_artifact(self, path: str | Path) -> None:
        self.record["artifacts"].append(str(path))

    def finish(self) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(self.record, ensure_ascii=False, default=str) + "\n")


class MlflowTracker:
    def __init__(self, experiment: str, uri: str) -> None:
        import mlflow

        self._mlflow = mlflow
        mlflow.set_tracking_uri((PROJECT_ROOT / uri).as_uri())
        mlflow.set_experiment(experiment)
        self._run = mlflow.start_run()

    def log_params(self, params: dict[str, Any]) -> None:
        self._mlflow.log_params({k: _jsonable(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        clean = {
            f"{prefix}{k}".replace("@", "_at_").replace("%", "pct"): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        self._mlflow.log_metrics(clean)

    def log_artifact(self, path: str | Path) -> None:
        self._mlflow.log_artifact(str(path))

    def finish(self) -> None:
        self._mlflow.end_run()


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def get_tracker(cfg: TrackingConfig) -> Tracker:
    if cfg.backend in {"auto", "mlflow"}:
        try:
            return MlflowTracker(cfg.experiment, cfg.uri)
        except Exception:
            if cfg.backend == "mlflow":
                raise
    return JsonTracker(cfg.experiment, cfg.uri)

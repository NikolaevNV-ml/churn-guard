"""Типизированная конфигурация проекта.

Один YAML-файл -> дерево dataclass'ов. Никаких глобальных словарей и
`cfg["data"]["target"]` по всему коду: опечатка ловится на импорте, а не
на 40-й минуте обучения.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

T = TypeVar("T")


@dataclass(frozen=True)
class DataConfig:
    dir: str = "data"
    raw_file: str = "churn_reference.parquet"
    current_file: str = "churn_current.parquet"
    n_rows: int = 30_000
    base_rate: float = 0.18
    target: str = "churn"
    id_column: str = "customer_id"
    time_column: str = "snapshot_date"
    oot_fraction: float = 0.2
    valid_fraction: float = 0.2

    @property
    def reference_path(self) -> Path:
        return PROJECT_ROOT / self.dir / self.raw_file

    @property
    def current_path(self) -> Path:
        return PROJECT_ROOT / self.dir / self.current_file


@dataclass(frozen=True)
class FeaturesConfig:
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    rare_category_threshold: float = 0.01


@dataclass(frozen=True)
class ModelConfig:
    name: str = "lightgbm"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TuningConfig:
    enabled: bool = False
    n_trials: int = 30
    timeout: int = 600
    cv_folds: int = 5
    metric: str = "average_precision"


@dataclass(frozen=True)
class CalibrationConfig:
    enabled: bool = True
    method: str = "isotonic"


@dataclass(frozen=True)
class BusinessConfig:
    """Экономика удержания.

    customer_ltv        — сколько приносит удержанный клиент;
    offer_cost          — во сколько обходится сам оффер (шлём всем, кого
                          пометили как churn, независимо от исхода);
    offer_success_rate  — доля реально уходящих, которых оффер спасает.
    """

    customer_ltv: float = 900.0
    offer_cost: float = 60.0
    offer_success_rate: float = 0.35

    @property
    def value_per_saved_customer(self) -> float:
        return self.customer_ltv * self.offer_success_rate - self.offer_cost


@dataclass(frozen=True)
class DriftConfig:
    psi_warning: float = 0.1
    psi_alert: float = 0.25
    n_bins: int = 10


@dataclass(frozen=True)
class PathsConfig:
    artifacts: str = "artifacts"
    models: str = "artifacts/models"
    reports: str = "artifacts/reports"

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / self.models

    @property
    def reports_dir(self) -> Path:
        return PROJECT_ROOT / self.reports


@dataclass(frozen=True)
class TrackingConfig:
    backend: str = "auto"
    experiment: str = "churn-guard"
    uri: str = "artifacts/mlruns"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    business: BusinessConfig = field(default_factory=BusinessConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @property
    def feature_columns(self) -> list[str]:
        return [*self.features.numeric, *self.features.categorical]


def _build(cls: type[T], payload: dict[str, Any]) -> T:
    """Рекурсивно собирает dataclass из словаря, отбрасывая лишние ключи."""
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(payload) - known
    if unknown:
        raise ValueError(f"Неизвестные ключи для {cls.__name__}: {sorted(unknown)}")

    # `from __future__ import annotations` превращает аннотации в строки,
    # поэтому типы полей резолвим через get_type_hints.
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in payload.items():
        target_type = hints[name]
        if is_dataclass(target_type) and isinstance(value, dict):
            kwargs[name] = _build(target_type, value)  # type: ignore[arg-type]
        else:
            kwargs[name] = value
    return cls(**kwargs)  # type: ignore[return-value]


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Читает YAML и возвращает `Config`.

    `overrides` — плоские точечные ключи для CLI:
    `load_config(model__name="logreg")`.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with path.open(encoding="utf-8") as fh:
        payload: dict[str, Any] = yaml.safe_load(fh) or {}

    for dotted, value in overrides.items():
        if value is None:
            continue
        node: dict[str, Any] = payload
        *parents, leaf = dotted.split("__")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value

    return _build(Config, payload)

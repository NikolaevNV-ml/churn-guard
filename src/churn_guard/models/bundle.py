"""Артефакт модели = эстиматор + порог + метаданные.

Голый `model.pkl` бесполезен через три месяца: неизвестно, на чём обучен,
какой порог использовать и заведётся ли он на текущем sklearn. Поэтому
сохраняем один объект `ModelBundle`, а рядом — человекочитаемый JSON.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator

SCHEMA_VERSION = "1.0"


@dataclass
class ModelMetadata:
    model_name: str
    trained_at: str
    schema_version: str = SCHEMA_VERSION
    git_sha: str | None = None
    data_fingerprint: str | None = None
    n_train_rows: int = 0
    feature_columns: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    business: dict[str, float] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)


@dataclass
class ModelBundle:
    estimator: BaseEstimator
    threshold: float
    metadata: ModelMetadata

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Решение принимается по бизнес-порогу, а не по 0.5."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def save(self, directory: str | Path, name: str = "model") -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.joblib"
        joblib.dump(self, path, compress=3)
        (directory / f"{name}_metadata.json").write_text(
            json.dumps(
                {"threshold": self.threshold, **asdict(self.metadata)},
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def load(path: str | Path) -> ModelBundle:
        bundle: ModelBundle = joblib.load(Path(path))
        current = sklearn.__version__
        trained_with = bundle.metadata.environment.get("sklearn")
        if trained_with and trained_with != current:
            # Не падаем, но предупреждаем: расхождение версий — типовая
            # причина «в проде другие предсказания».
            import warnings

            warnings.warn(
                f"Модель обучена на scikit-learn {trained_with}, сейчас {current}",
                RuntimeWarning,
                stacklevel=2,
            )
        return bundle


def current_environment() -> dict[str, str]:
    env = {"python": platform.python_version(), "sklearn": sklearn.__version__}
    try:
        import lightgbm

        env["lightgbm"] = lightgbm.__version__
    except ImportError:  # pragma: no cover
        pass
    return env


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_git_sha() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None

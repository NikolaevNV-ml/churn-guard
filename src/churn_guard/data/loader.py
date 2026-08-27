"""Загрузка данных и разбиение по времени."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from churn_guard.config import Config


@dataclass(frozen=True)
class Split:
    """Три непересекающиеся по времени части выборки."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def describe(self) -> dict[str, dict[str, float]]:
        return {
            name: {"rows": len(y), "churn_rate": round(float(y.mean()), 4)}
            for name, y in [
                ("train", self.y_train),
                ("valid", self.y_valid),
                ("test_oot", self.y_test),
            ]
        }


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Сгенерируйте данные: `python -m churn_guard.cli generate-data`"
        )
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".gz"}:
        return pd.read_csv(path, parse_dates=["snapshot_date"])
    raise ValueError(f"Неподдерживаемый формат: {path.suffix}")


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Короткий детерминированный хэш содержимого — попадает в метаданные модели.

    Позволяет ответить на вопрос «на каких данных обучена модель в проде»
    без DVC и внешнего стораджа.
    """
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return digest.hexdigest()[:16]


def time_split(df: pd.DataFrame, cfg: Config) -> Split:
    """Хронологическое разбиение train / valid / out-of-time test.

    Случайный shuffle-split для оттока — самообман: в проде модель всегда
    предсказывает будущее по прошлому. OOT-срез честно показывает, сколько
    качества теряется при сдвиге во времени.
    """
    data = df.sort_values(cfg.data.time_column).reset_index(drop=True)
    target = cfg.data.target
    # Дату оставляем внутри X: признаки из неё считает пайплайн, а не скрипт,
    # иначе прод пришлось бы повторять эту логику руками.
    features = [c for c in cfg.feature_columns if c in data.columns]
    if cfg.data.time_column in data.columns:
        features = [*features, cfg.data.time_column]

    n = len(data)
    n_test = int(n * cfg.data.oot_fraction)
    n_dev = n - n_test
    n_valid = int(n_dev * cfg.data.valid_fraction)
    n_train = n_dev - n_valid

    if min(n_train, n_valid, n_test) < 1:
        raise ValueError(f"Слишком мало строк ({n}) для выбранных долей сплита")

    train = data.iloc[:n_train]
    valid = data.iloc[n_train:n_dev]
    test = data.iloc[n_dev:]

    return Split(
        X_train=train[features].copy(),
        y_train=train[target].copy(),
        X_valid=valid[features].copy(),
        y_valid=valid[target].copy(),
        X_test=test[features].copy(),
        y_test=test[target].copy(),
    )

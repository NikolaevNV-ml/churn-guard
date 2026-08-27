"""Общие фикстуры.

Обучение настоящей модели стоит секунд, поэтому `trained_bundle` имеет
scope="session": один прогон на весь набор тестов.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from churn_guard.config import Config, load_config
from churn_guard.data.generate import generate_dataset
from churn_guard.data.loader import time_split


@pytest.fixture(scope="session")
def cfg() -> Config:
    base = load_config()
    return dataclasses.replace(
        base,
        model=dataclasses.replace(
            base.model,
            params={"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15, "verbose": -1},
        ),
        tuning=dataclasses.replace(base.tuning, enabled=False, cv_folds=3),
    )


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return generate_dataset(4000, seed=7)


@pytest.fixture(scope="session")
def split(raw_df: pd.DataFrame, cfg: Config):
    return time_split(raw_df, cfg)


@pytest.fixture(scope="session")
def trained_bundle(cfg: Config, split):
    from churn_guard.models.train import train_pipeline

    bundle, _ = train_pipeline(cfg, split=split, run_cv=False, save=False)
    return bundle

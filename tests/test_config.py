from __future__ import annotations

import dataclasses

import pytest

from churn_guard.config import BusinessConfig, load_config


def test_default_config_loads_and_is_nested():
    cfg = load_config()
    assert cfg.model.name in {"lightgbm", "logreg"}
    assert cfg.data.target == "churn"
    assert cfg.features.numeric and cfg.features.categorical


def test_feature_columns_merges_numeric_and_categorical():
    cfg = load_config()
    assert set(cfg.feature_columns) == set(cfg.features.numeric) | set(cfg.features.categorical)


def test_overrides_use_dotted_keys():
    cfg = load_config(model__name="logreg", tuning__n_trials=7, seed=99)
    assert cfg.model.name == "logreg"
    assert cfg.tuning.n_trials == 7
    assert cfg.seed == 99


def test_unknown_key_fails_loudly(tmp_path):
    """Опечатка в YAML должна падать на загрузке, а не молча игнорироваться."""
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  nmae: lightgbm\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Неизвестные ключи"):
        load_config(path)


def test_business_value_per_saved_customer():
    business = BusinessConfig(customer_ltv=1000.0, offer_cost=100.0, offer_success_rate=0.4)
    assert business.value_per_saved_customer == pytest.approx(300.0)


def test_config_is_immutable():
    """frozen=True: конфиг нельзя случайно поправить в середине пайплайна."""
    cfg = load_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1  # type: ignore[misc]

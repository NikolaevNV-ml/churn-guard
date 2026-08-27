from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from churn_guard.api import app as app_module

VALID_CUSTOMER = {
    "snapshot_date": "2024-11-01",
    "tenure_months": 6,
    "contract_type": "month-to-month",
    "payment_method": "electronic_check",
    "internet_service": "fiber",
    "region": "central",
    "age": 29,
    "num_services": 4,
    "has_tech_support": 0,
    "has_online_security": 0,
    "has_streaming": 1,
    "monthly_charges": 104.5,
    "total_charges": 560.0,
    "support_calls_3m": 3,
    "late_payments_12m": 2,
    "avg_download_gb": 210.4,
}


@pytest.fixture
def client(trained_bundle, monkeypatch):
    """Подкладываем обученную в фикстуре модель вместо чтения с диска."""
    monkeypatch.setattr(app_module.registry, "bundle", trained_bundle, raising=False)
    monkeypatch.setattr(app_module.registry, "loaded_from", None, raising=False)
    with TestClient(app_module.app) as test_client:
        monkeypatch.setattr(app_module.registry, "bundle", trained_bundle, raising=False)
        yield test_client


@pytest.fixture
def empty_client(monkeypatch):
    monkeypatch.setattr(app_module.registry, "bundle", None, raising=False)
    return TestClient(app_module.app)


def test_health_reports_ok_when_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_health_is_degraded_but_alive_without_model(empty_client):
    """Сервис без модели отвечает 200, иначе оркестратор будет его убивать."""
    response = empty_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"


def test_predict_returns_expected_contract(client):
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200

    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_flag"] in (0, 1)
    assert body["risk_band"] in ("low", "medium", "high")
    assert body["churn_flag"] == int(body["churn_probability"] >= body["threshold"])


def test_high_risk_profile_scores_above_low_risk(client):
    """Осмысленная проверка: рискованный профиль должен получить скор выше.

    Тест на бизнес-логику, а не на схему ответа: он падает, если признаки
    в сервисе перепутаны местами.
    """
    loyal = {
        **VALID_CUSTOMER,
        "contract_type": "two_year",
        "tenure_months": 60,
        "support_calls_3m": 0,
        "late_payments_12m": 0,
        "payment_method": "bank_transfer_auto",
        "has_tech_support": 1,
        "monthly_charges": 45.0,
        "total_charges": 2700.0,
        "internet_service": "dsl",
        "age": 55,
    }
    risky_score = client.post("/predict", json=VALID_CUSTOMER).json()["churn_probability"]
    loyal_score = client.post("/predict", json=loyal).json()["churn_probability"]
    assert risky_score > loyal_score


def test_optional_fields_may_be_null(client):
    payload = {**VALID_CUSTOMER, "total_charges": None, "avg_download_gb": None}
    assert client.post("/predict", json=payload).status_code == 200


def test_batch_prediction_preserves_order_and_count(client):
    loyal = {**VALID_CUSTOMER, "contract_type": "two_year", "tenure_months": 60}
    response = client.post("/predict/batch", json={"customers": [VALID_CUSTOMER, loyal]})
    assert response.status_code == 200

    body = response.json()
    assert body["count"] == 2
    single = client.post("/predict", json=VALID_CUSTOMER).json()
    assert body["predictions"][0]["churn_probability"] == pytest.approx(single["churn_probability"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", 5),
        ("tenure_months", -3),
        ("monthly_charges", -10.0),
        ("contract_type", "lifetime"),
        ("internet_service", "satellite"),
        ("has_streaming", 7),
    ],
)
def test_invalid_payload_is_rejected_with_422(client, field, value):
    payload = {**VALID_CUSTOMER, field: value}
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_required_field_is_rejected(client):
    payload = {k: v for k, v in VALID_CUSTOMER.items() if k != "contract_type"}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_returns_503_without_model(empty_client):
    assert empty_client.post("/predict", json=VALID_CUSTOMER).status_code == 503


def test_model_info_exposes_provenance(client):
    body = client.get("/model/info").json()
    assert body["model_name"] == "lightgbm"
    assert body["n_train_rows"] > 0
    assert "test_oot" in body["metrics"]


def test_latency_header_is_present(client):
    response = client.get("/health")
    assert float(response.headers["X-Process-Time-Ms"]) >= 0


def test_openapi_schema_is_generated(client):
    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "/predict/batch" in schema["paths"]

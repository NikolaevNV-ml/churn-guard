"""Схемы запросов и ответов.

Валидация на входе — не формальность: пайплайн молча съест отрицательный
tenure и вернёт правдоподобную ерунду. Пусть лучше сервис вернёт 422.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

Contract = Literal["month-to-month", "one_year", "two_year"]
Payment = Literal["electronic_check", "mailed_check", "bank_transfer_auto", "credit_card_auto"]
Internet = Literal["fiber", "dsl", "none"]


class CustomerFeatures(BaseModel):
    """Сырые признаки клиента — ровно в том виде, в каком они лежат в витрине."""

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }

    snapshot_date: date = Field(description="Дата, на которую делается скоринг")
    tenure_months: Annotated[int, Field(ge=0, le=600)]
    contract_type: Contract
    payment_method: Payment
    internet_service: Internet
    region: str = Field(min_length=1, max_length=64)
    age: Annotated[int, Field(ge=18, le=120)]
    num_services: Annotated[int, Field(ge=0, le=20)]
    has_tech_support: Annotated[int, Field(ge=0, le=1)]
    has_online_security: Annotated[int, Field(ge=0, le=1)]
    has_streaming: Annotated[int, Field(ge=0, le=1)]
    monthly_charges: Annotated[float, Field(ge=0, le=10_000)]
    total_charges: Annotated[float | None, Field(ge=0, le=1_000_000)] = None
    support_calls_3m: Annotated[int, Field(ge=0, le=200)]
    late_payments_12m: Annotated[int, Field(ge=0, le=200)]
    avg_download_gb: Annotated[float | None, Field(ge=0, le=100_000)] = None

    @field_validator("region")
    @classmethod
    def normalize_region(cls, value: str) -> str:
        return value.strip().lower()


class PredictionResponse(BaseModel):
    churn_probability: float = Field(description="Калиброванная вероятность оттока")
    churn_flag: int = Field(description="1, если вероятность >= бизнес-порога")
    threshold: float
    risk_band: Literal["low", "medium", "high"]
    expected_value_of_offer: float = Field(
        description="Ожидаемая прибыль от retention-оффера этому клиенту, в валюте LTV"
    )
    model_version: str


class BatchPredictRequest(BaseModel):
    customers: Annotated[list[CustomerFeatures], Field(min_length=1, max_length=1000)]


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    trained_at: str
    threshold: float
    n_train_rows: int
    metrics: dict
    environment: dict
    data_fingerprint: str | None = None
    git_sha: str | None = None

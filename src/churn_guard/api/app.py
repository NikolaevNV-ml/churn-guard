"""FastAPI-сервис инференса.

Модель грузится один раз в lifespan, а не на каждый запрос. `/health`
отвечает 200 даже без модели, но с `status: degraded` — иначе оркестратор
будет бесконечно перезапускать под, который на самом деле жив, просто
артефакт не подмонтирован.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Request, status

from churn_guard.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from churn_guard.config import PROJECT_ROOT, load_config
from churn_guard.models.bundle import ModelBundle

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "model.joblib"
LOW_RISK_BAND, HIGH_RISK_BAND = 0.25, 0.6


class ModelRegistry:
    """Держатель загруженной модели. Позволяет подменять её в тестах."""

    def __init__(self) -> None:
        self.bundle: ModelBundle | None = None
        self.loaded_from: Path | None = None

    def load(self, path: str | Path | None = None) -> None:
        path = Path(path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        if not path.exists():
            logger.warning("Артефакт модели не найден: %s. Сервис стартует в degraded.", path)
            return
        self.bundle = ModelBundle.load(path)
        self.loaded_from = path
        logger.info("Модель загружена: %s (версия %s)", path, self.version)

    @property
    def version(self) -> str | None:
        if self.bundle is None:
            return None
        meta = self.bundle.metadata
        return f"{meta.model_name}-{meta.trained_at[:10]}-{meta.git_sha or 'nogit'}"

    def require(self) -> ModelBundle:
        if self.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Модель не загружена. Запустите обучение или задайте MODEL_PATH.",
            )
        return self.bundle


registry = ModelRegistry()
router = APIRouter()


def _risk_band(probability: float) -> str:
    if probability < LOW_RISK_BAND:
        return "low"
    return "medium" if probability < HIGH_RISK_BAND else "high"


def _to_frame(customers: list[CustomerFeatures]) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump() for c in customers])
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def _build_responses(bundle: ModelBundle, df: pd.DataFrame) -> list[PredictionResponse]:
    proba = bundle.predict_proba(df)
    business = bundle.metadata.business or {}
    ltv = float(business.get("customer_ltv", 0.0))
    success = float(business.get("offer_success_rate", 0.0))
    cost = float(business.get("offer_cost", 0.0))

    responses = []
    for value in proba:
        # Ожидаемая ценность оффера: спасаем клиента только если он реально
        # уходит (вероятность p) и оффер сработал; издержки платим всегда.
        expected_value = float(value) * ltv * success - cost
        responses.append(
            PredictionResponse(
                churn_probability=round(float(value), 5),
                churn_flag=int(value >= bundle.threshold),
                threshold=round(bundle.threshold, 4),
                risk_band=_risk_band(float(value)),
                expected_value_of_offer=round(expected_value, 2),
                model_version=str(registry.version),
            )
        )
    return responses


@router.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    loaded = registry.bundle is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=registry.version,
    )


@router.get("/model/info", response_model=ModelInfoResponse, tags=["service"])
def model_info() -> ModelInfoResponse:
    bundle = registry.require()
    meta = bundle.metadata
    return ModelInfoResponse(
        model_name=meta.model_name,
        model_version=str(registry.version),
        trained_at=meta.trained_at,
        threshold=round(bundle.threshold, 4),
        n_train_rows=meta.n_train_rows,
        metrics=meta.metrics,
        environment=meta.environment,
        data_fingerprint=meta.data_fingerprint,
        git_sha=meta.git_sha,
    )


@router.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(customer: CustomerFeatures) -> PredictionResponse:
    bundle = registry.require()
    return _build_responses(bundle, _to_frame([customer]))[0]


@router.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    bundle = registry.require()
    predictions = _build_responses(bundle, _to_frame(payload.customers))
    return BatchPredictResponse(predictions=predictions, count=len(predictions))


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Модель грузится один раз на старте процесса, а не на каждый запрос.
        registry.load()
        yield
        registry.bundle = None

    cfg = load_config()

    app = FastAPI(
        title="ChurnGuard API",
        description=(
            "Скоринг оттока абонентов. Порог классификации подобран по "
            "ожидаемой прибыли retention-кампании, а не по F1."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.config = cfg

    @app.middleware("http")
    async def add_latency_header(request: Request, call_next: Any):
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
        return response

    app.include_router(router)
    return app


app = create_app()

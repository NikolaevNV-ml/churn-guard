"""Генератор синтетического, но правдоподобного датасета по оттоку.

Почему синтетика, а не Kaggle-CSV: репозиторий остаётся самодостаточным
(`make data` работает без регистрации и скачиваний), а главное — мы знаем
истинную причинную структуру и можем управляемо ломать распределения,
чтобы проверять мониторинг дрейфа.

Данные не «случайный шум с меткой»: таргет порождается логистической
моделью от признаков, с нелинейностями и взаимодействиями, пропусками и
шумом разметки. Потолок качества ограничен байесовской ошибкой, поэтому
ROC-AUC ~0.85, а не подозрительные 0.99.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTRACTS = ["month-to-month", "one_year", "two_year"]
CONTRACT_P = [0.55, 0.25, 0.20]

PAYMENTS = ["electronic_check", "mailed_check", "bank_transfer_auto", "credit_card_auto"]
PAYMENT_P = [0.34, 0.20, 0.23, 0.23]

INTERNET = ["fiber", "dsl", "none"]
INTERNET_P = [0.44, 0.38, 0.18]

REGIONS = [
    "central",
    "north-west",
    "south",
    "volga",
    "ural",
    "siberia",
    "far-east",
    "north-caucasus",
    "kaliningrad",
    "arctic",
]
REGION_P = [0.26, 0.16, 0.14, 0.13, 0.10, 0.09, 0.06, 0.04, 0.015, 0.005]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _solve_intercept(logits: np.ndarray, target_rate: float) -> float:
    """Подбирает сдвиг логитов так, чтобы средняя вероятность = target_rate.

    Бисекция вместо «на глазок»: base rate становится параметром конфига,
    а не побочным эффектом коэффициентов.
    """
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(logits + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_dataset(
    n_rows: int = 30_000,
    *,
    base_rate: float = 0.18,
    seed: int = 42,
    start: str = "2022-01-01",
    end: str = "2024-12-01",
    drift: bool = False,
) -> pd.DataFrame:
    """Возвращает сырой датафрейм с таргетом `churn`.

    Параметры
    ---------
    drift:
        Если True — имитирует «продакшн через полгода»: агрессивная
        миграция на fiber, рост цен, перегруженная поддержка и подросшая
        доля молодых абонентов. Это и ковариативный сдвиг, и сдвиг
        base rate одновременно.
    """
    rng = np.random.default_rng(seed)

    internet_p = [0.62, 0.24, 0.14] if drift else INTERNET_P
    price_shift = 12.0 if drift else 0.0
    calls_shift = 0.9 if drift else 0.0
    age_shift = -4.0 if drift else 0.0

    # Схема витрины: одна строка = клиент на дату скоринга (snapshot_date),
    # таргет = ушёл ли он в следующие 3 месяца. Именно так задача выглядит
    # в проде, и именно поэтому сплит идёт по snapshot_date.
    #
    # Важно, что стаж разыгрывается независимо от даты снапшота. Иначе
    # хронологический сплит превратился бы в сплит по стажу: в тесте
    # оказались бы одни новички, и оценка качества стала бы бессмысленной.
    snapshot = pd.to_datetime(
        rng.integers(
            pd.Timestamp(start).value // 10**9,
            pd.Timestamp(end).value // 10**9,
            size=n_rows,
        ),
        unit="s",
    ).floor("D")
    tenure = np.clip(np.round(rng.gamma(shape=1.7, scale=11.0, size=n_rows)), 1, 84)

    # Лёгкий тренд по времени: конкурент постепенно отъедает рынок.
    # Без него out-of-time срез ничем не отличался бы от обычного холдаута.
    span_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    period_position = np.asarray((snapshot - pd.Timestamp(start)).days / span_days, dtype=float)

    contract = rng.choice(CONTRACTS, size=n_rows, p=CONTRACT_P)
    payment = rng.choice(PAYMENTS, size=n_rows, p=PAYMENT_P)
    internet = rng.choice(INTERNET, size=n_rows, p=internet_p)
    region = rng.choice(REGIONS, size=n_rows, p=REGION_P)

    age = np.clip(rng.normal(43 + age_shift, 14, n_rows), 18, 88).round().astype(int)

    # Число доп. услуг зависит от типа интернета: без интернета продавать нечего.
    lam = np.where(internet == "fiber", 3.2, np.where(internet == "dsl", 2.1, 0.6))
    num_services = np.clip(rng.poisson(lam), 0, 8)

    def _bernoulli(probabilities: np.ndarray) -> np.ndarray:
        return (rng.random(n_rows) < probabilities).astype(int)

    has_tech_support = _bernoulli(np.where(internet == "none", 0.05, 0.34))
    has_online_security = _bernoulli(np.where(internet == "none", 0.03, 0.29))
    has_streaming = _bernoulli(np.where(internet == "fiber", 0.55, 0.22))

    base_price = np.where(internet == "fiber", 78.0, np.where(internet == "dsl", 52.0, 21.0))
    monthly = (
        base_price
        + 6.5 * num_services
        + 4.0 * has_streaming
        + rng.normal(0, 6.5, n_rows)
        + price_shift
    )
    monthly = np.clip(monthly, 15.0, None).round(2)

    # Исторический средний чек ниже текущего: цены индексировались.
    historical_multiplier = np.clip(rng.normal(0.93, 0.05, n_rows), 0.7, 1.05)
    total = (monthly * tenure * historical_multiplier).round(2)

    support_calls = rng.poisson(
        np.clip(0.35 + 0.55 * (internet == "fiber") + 0.02 * monthly / 10 + calls_shift, 0.05, None)
    )
    late_payments = rng.poisson(
        np.where(payment == "electronic_check", 1.1, np.where(payment == "mailed_check", 0.7, 0.25))
    )
    download = np.clip(
        rng.gamma(shape=2.0, scale=np.where(internet == "fiber", 90.0, 35.0)), 0, 1500
    ).round(1)

    # --- Порождающая модель таргета -------------------------------------
    # Региональные эффекты: конкурентное давление сильно различается по
    # регионам. Это не шум, а устойчивый сегментный сдвиг — линейная
    # модель поймает его через OHE, а вот взаимодействия ниже уже нет.
    region_effect = dict(
        zip(
            REGIONS,
            [-0.15, 0.55, -0.30, 0.10, 0.35, -0.45, 0.70, -0.20, 0.25, -0.60],
            strict=True,
        )
    )
    region_logit = np.vectorize(region_effect.get)(region).astype(float)

    logits = (
        -0.030 * tenure
        + 0.9 * np.exp(-tenure / 6.0) * 3.0  # ранний отток: резкий пик первых месяцев
        + 1.05 * (contract == "month-to-month")
        + 0.15 * (contract == "one_year")
        + 0.26 * support_calls
        + 0.31 * late_payments
        + 0.013 * (monthly - 70.0)
        + 0.45 * (internet == "fiber")
        - 0.55 * has_tech_support
        - 0.30 * has_online_security
        - 0.40 * (payment == "bank_transfer_auto")
        - 0.25 * (payment == "credit_card_auto")
        - 0.015 * (age - 43)
        - 0.09 * num_services
        + region_logit
        # --- Взаимодействия, ради которых здесь вообще нужны деревья ------
        # Дорогой тариф на помесячном контракте бьёт сильнее суммы эффектов.
        + 0.012 * (monthly - 70.0) * (contract == "month-to-month")
        # Звонки в поддержку на оптике — это аварии, а не вопросы по счёту.
        + 0.30 * support_calls * (internet == "fiber")
        # Техподдержка спасает только тех, кто в неё звонит.
        - 0.35 * has_tech_support * np.minimum(support_calls, 3)
        # Молодые на длинном контракте почти не уходят: некуда деваться.
        - 0.60 * (age < 30) * (contract == "two_year")
        + 0.55 * period_position  # медленный рост оттока во времени
        + rng.normal(0, 0.55, n_rows)  # неустранимый шум -> байесовская ошибка
    )
    logits = logits + _solve_intercept(logits, base_rate)
    churn = (rng.random(n_rows) < _sigmoid(logits)).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CU{idx:07d}" for idx in range(n_rows)],
            "snapshot_date": snapshot,
            "tenure_months": tenure.astype(int),
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
            "region": region,
            "age": age,
            "num_services": num_services,
            "has_tech_support": has_tech_support,
            "has_online_security": has_online_security,
            "has_streaming": has_streaming,
            "monthly_charges": monthly,
            "total_charges": total,
            "support_calls_3m": support_calls,
            "late_payments_12m": late_payments,
            "avg_download_gb": download,
            "churn": churn,
        }
    )

    # Пропуски как в реальной выгрузке: total_charges не посчитан у новичков,
    # avg_download_gb теряется при сбоях биллинга.
    df.loc[df["tenure_months"] <= 1, "total_charges"] = np.nan
    df.loc[rng.random(n_rows) < 0.03, "avg_download_gb"] = np.nan

    return df.sort_values("snapshot_date").reset_index(drop=True)

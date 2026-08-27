.PHONY: help install data train train-tuned evaluate drift test lint format api docker-build docker-run clean all

PYTHON ?= python3

help:  ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Установить проект в режиме разработки
	$(PYTHON) -m pip install -e ".[dev]"

data:  ## Сгенерировать датасеты
	$(PYTHON) -m churn_guard.cli generate-data

train:  ## Обучить модель с параметрами из конфига
	$(PYTHON) -m churn_guard.cli train

train-tuned:  ## Обучить с подбором гиперпараметров Optuna
	$(PYTHON) -m churn_guard.cli --tune --n-trials 40 train

evaluate:  ## Оценить сохранённую модель на OOT
	$(PYTHON) -m churn_guard.cli evaluate

drift:  ## Отчёт о дрейфе reference против current
	$(PYTHON) -m churn_guard.cli drift

test:  ## Тесты с покрытием
	$(PYTHON) -m pytest --cov=src/churn_guard --cov-report=term-missing

lint:  ## Проверка стиля и типов
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:  ## Автоформатирование
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

api:  ## Локальный запуск сервиса
	$(PYTHON) -m churn_guard.cli serve --reload

docker-build:  ## Собрать образ
	docker build -t churn-guard:latest .

docker-run:  ## Запустить сервис в контейнере
	docker run --rm -p 8000:8000 -v $(PWD)/artifacts:/app/artifacts churn-guard:latest

all: data train test  ## Полный прогон: данные -> обучение -> тесты

clean:  ## Удалить артефакты и кэши
	rm -rf artifacts .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +

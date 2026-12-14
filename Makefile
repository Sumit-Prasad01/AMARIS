ifeq ($(OS),Windows_NT)
VENV_BIN := .venv/Scripts
else
VENV_BIN := .venv/bin
endif

PYTHON := $(if $(wildcard $(VENV_BIN)/python*),$(VENV_BIN)/python,python)

.PHONY: install up down api ui test lint format smoke

install:
	uv sync --frozen --group dev --inexact

up:
	docker compose up -d

down:
	docker compose down

api:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000

ui:
	$(PYTHON) -m streamlit run frontend/app.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

smoke:
	$(PYTHON) scripts/smoke_test.py --cleanup

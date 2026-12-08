.PHONY: install data regime portfolio all test api

install:
	pip install -r requirements-dev.txt

data:
	python scripts/download_data.py

regime:
	python scripts/run_regime_study.py

portfolio:
	python scripts/run_portfolio_study.py

all: regime portfolio

test:
	pytest -q

api:
	uvicorn quantai.api:app --reload --port 8000

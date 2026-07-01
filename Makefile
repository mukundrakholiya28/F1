# F1 MLOps Race Prediction Pipeline Makefile

PYTHON = python
YEAR ?= 2026
ROUND ?= 7
START_YEAR ?= 2026
END_YEAR ?= 2026
SESSION ?=

.PHONY: help install ingest features train-qualy train-race train-all predict orchestrate clean

help:
	@echo "======================================================================"
	@echo "F1 MLOps Race Prediction Pipeline Commands:"
	@echo "======================================================================"
	@echo "  make install               - Install python dependencies"
	@echo "  make ingest                - Ingest session data"
	@echo "                               Parameters: START_YEAR, END_YEAR, ROUND, SESSION"
	@echo "                               Example: make ingest START_YEAR=2026 END_YEAR=2026 ROUND=7"
	@echo "  make features              - Run feature engineering/extraction"
	@echo "  make train-qualy           - Train the qualifying model (Model 1)"
	@echo "  make train-race            - Train the race standings model (Model 2)"
	@echo "  make train-all             - Train both qualifying and race models"
	@echo "  make predict               - Run predictions"
	@echo "                               Parameters: YEAR, ROUND"
	@echo "                               Example: make predict YEAR=2026 ROUND=7"
	@echo "  make orchestrate           - Run the MLOps calendar orchestrator daemon"
	@echo "                               Parameters: YEAR"
	@echo "                               Example: make orchestrate YEAR=2026"
	@echo "  make clean                 - Clean up cache files and python artifacts"
	@echo "======================================================================"

install:
	pip install -r requirements.txt

ingest:
	$(PYTHON) main.py ingest --start-year $(START_YEAR) --end-year $(END_YEAR) $(if $(ROUND),--round $(ROUND),) $(if $(SESSION),--session $(SESSION),)

features:
	$(PYTHON) main.py extract-features --start-year 2021 --end-year 2026

train-qualy:
	$(PYTHON) main.py train-qualy

train-race:
	$(PYTHON) main.py train-race

train-all: train-qualy train-race

predict:
	$(PYTHON) main.py predict --year $(YEAR) --round $(ROUND)

orchestrate:
	$(PYTHON) main.py orchestrate --year $(YEAR)

clean:
	python -c "import shutil, glob; [shutil.rmtree(p, ignore_errors=True) for p in glob.glob('**/__pycache__', recursive=True)]"

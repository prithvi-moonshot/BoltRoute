# Common development commands

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: venv install test run

venv:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip

install: venv
	$(PIP) install -e ".[dev]"

run:
	$(PYTHON) -m boltroute.cli

test:
	$(PYTHON) -m pytest

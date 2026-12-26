PYTHON ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
PRE_COMMIT ?= .venv/bin/pre-commit
TEX ?= tectonic

.PHONY: all lint format hooks test notebook paper metrics check

all: test notebook paper check

lint:
	$(RUFF) check .
	$(RUFF) format --check .

format:
	$(RUFF) check --fix .
	$(RUFF) format .

hooks:
	$(PRE_COMMIT) install

test:
	$(PYTHON) -m pytest -q

notebook:
	$(PYTHON) scripts/run_notebook.py

paper:
	$(PYTHON) -m sandpile.paper $(TEX)

metrics:
	$(PYTHON) -m scripts.metrics

check:
	$(PYTHON) scripts/check_outputs.py

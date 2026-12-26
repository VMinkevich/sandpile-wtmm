PYTHON ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
PRE_COMMIT ?= .venv/bin/pre-commit
TEX = tectonic

.PHONY: all all-en lint format hooks test notebook notebook-en paper paper-en metrics metrics-en check

all: test notebook paper check
all-en: test notebook-en paper-en check

notebook-en paper-en metrics-en: EDITION = --en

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

notebook notebook-en:
	$(PYTHON) scripts/run_notebook.py $(EDITION)

paper paper-en:
	$(PYTHON) -m sandpile.paper $(EDITION) $(TEX)

metrics metrics-en:
	$(PYTHON) -m scripts.metrics $(EDITION)

check:
	$(PYTHON) scripts/check_outputs.py

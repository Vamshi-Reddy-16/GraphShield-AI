PYTHON ?= python3

.PHONY: setup doctor data validate train evaluate test dev demo
setup:
	$(PYTHON) -m pip install -e '.[dev]'

doctor:
	$(PYTHON) scripts/doctor.py

data:
	$(PYTHON) -m backend.cli data

validate:
	$(PYTHON) -m backend.cli validate

train:
	$(PYTHON) -m backend.cli train

evaluate:
	$(PYTHON) -m backend.cli evaluate

test:
	$(PYTHON) -m pytest -q

dev:
	$(PYTHON) -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000

demo: data train evaluate


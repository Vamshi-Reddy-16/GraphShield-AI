PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: setup setup-graph graph-health environment-audit doctor data validate train evaluate test dev demo fetch-amlsim train-gnn evaluate-gnn train-amlsim research-suite audit-amlsim mlops-smoke dvc-repro
setup:
	$(PYTHON) -m pip install -e '.[dev]'

setup-graph:
	$(PYTHON) -m pip install -e '.[dev,gnn,advanced]'

graph-health:
	$(PYTHON) scripts/graph_health.py

environment-audit:
	$(PYTHON) scripts/environment_audit.py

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

train-gnn:
	$(PYTHON) -m ml.gnn_train --dataset amlsim

evaluate-gnn:
	$(PYTHON) -m ml.gnn_train --dataset amlsim --evaluate-only

train-amlsim:
	$(PYTHON) -m ml.amlsim_benchmark

research-suite:
	$(PYTHON) -m ml.research_suite

audit-amlsim:
	$(PYTHON) scripts/audit_amlsim.py

fetch-amlsim:
	$(PYTHON) scripts/fetch_amlsim.py

mlops-smoke:
	$(PYTHON) scripts/mlops_smoke.py

dvc-repro:
	DVC_SITE_CACHE_DIR=.dvc/site-cache dvc repro && DVC_SITE_CACHE_DIR=.dvc/site-cache dvc status && DVC_SITE_CACHE_DIR=.dvc/site-cache dvc dag


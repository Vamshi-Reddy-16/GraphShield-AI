PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: setup setup-graph graph-health environment-audit doctor data validate train evaluate test dev stop demo build-artifacts train-serving-gnn validate-serving-artifacts benchmark-inference serving-smoke fetch-amlsim fetch-elliptic train-gnn train-gnn-advanced train-embeddings train-elliptic benchmark-scalability train-temporal-gnn train-optuna evaluate-gnn train-amlsim research-suite audit-amlsim audit-elliptic audit-protocols mlops-smoke dvc-repro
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

stop:
	@echo "No background service is managed by Make; stop the foreground uvicorn process with Ctrl-C."

build-artifacts: data
	$(PYTHON) scripts/build_serving_artifacts.py

train-serving-gnn: data
	$(PYTHON) scripts/build_gnn_serving_artifacts.py

validate-serving-artifacts: build-artifacts train-serving-gnn
	$(PYTHON) -c "from backend.core.serving import artifact_health, gnn_artifact_health; print({'classical': artifact_health(), 'graph': gnn_artifact_health()})"

benchmark-inference: validate-serving-artifacts
	$(PYTHON) -c "from backend.core.serving import timed_infer, infer_gnn; print(timed_infer('tx-0001')); print(infer_gnn('acct-001'))"

serving-smoke: validate-serving-artifacts
	$(PYTHON) -c "from fastapi.testclient import TestClient; from backend.app import app; c=TestClient(app); print(c.post('/v1/inference', json={'model_id':'synthetic-graphsage-v1','node_id':'acct-001'}).json())"

demo: data build-artifacts train evaluate

train-gnn:
	$(PYTHON) -m ml.gnn_train --dataset amlsim

train-gnn-advanced:
	$(PYTHON) -m ml.advanced_gnn --epochs 10

train-embeddings:
	$(PYTHON) -m ml.embeddings

train-elliptic:
	$(PYTHON) -m ml.elliptic_benchmark

benchmark-scalability:
	$(PYTHON) scripts/scalability_benchmark.py

train-temporal-gnn:
	$(PYTHON) -m ml.temporal_gnn

train-optuna:
	$(PYTHON) -m ml.optuna_benchmark

evaluate-gnn:
	$(PYTHON) -m ml.gnn_train --dataset amlsim --evaluate-only

train-amlsim:
	$(PYTHON) -m ml.amlsim_benchmark

research-suite:
	$(PYTHON) -m ml.research_suite

audit-amlsim:
	$(PYTHON) scripts/audit_amlsim.py

audit-elliptic:
	$(PYTHON) scripts/audit_elliptic.py

audit-protocols:
	$(PYTHON) -m ml.protocols

fetch-amlsim:
	$(PYTHON) scripts/fetch_amlsim.py

fetch-elliptic:
	$(PYTHON) scripts/fetch_elliptic.py

mlops-smoke:
	$(PYTHON) scripts/mlops_smoke.py

dvc-repro:
	DVC_SITE_CACHE_DIR=.dvc/site-cache $(PYTHON) -m dvc repro && DVC_SITE_CACHE_DIR=.dvc/site-cache $(PYTHON) -m dvc status && DVC_SITE_CACHE_DIR=.dvc/site-cache $(PYTHON) -m dvc dag


PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: setup setup-graph setup-postgres setup-xai setup-embeddings build-knowledge-index semantic-search-smoke evaluate-graphrag continuous-evaluation generate-research-pdf graph-health environment-audit doctor data validate train evaluate test dev stop demo build-artifacts train-serving-gnn train-serving-suite validate-serving-artifacts validate-serving-suite benchmark-inference benchmark-serving-suite serving-smoke neo4j-smoke graph-import start-worker worker-smoke fetch-amlsim fetch-elliptic train-gnn train-gnn-advanced train-embeddings train-elliptic benchmark-scalability train-temporal-gnn train-optuna evaluate-gnn train-amlsim research-suite audit-amlsim audit-elliptic audit-protocols mlops-smoke dvc-repro postgres-smoke kafka-smoke hetero-research link-research transformer-research v3-research backup-verify telemetry-smoke
setup:
	$(PYTHON) -m pip install -e '.[dev]'

setup-graph:
	$(PYTHON) -m pip install -e '.[dev,gnn,advanced]'

setup-postgres:
	$(PYTHON) -m pip install -e '.[dev,postgres]'

setup-xai:
	$(PYTHON) -m pip install -e '.[dev,xai]'

setup-embeddings:
	$(PYTHON) -m pip install -e '.[dev,semantic]'

build-knowledge-index:
	$(PYTHON) -c "from backend.core.semantic import build_index; print(build_index())"

semantic-search-smoke: build-knowledge-index
	$(PYTHON) -c "from backend.core.semantic import search; print(search('temporal graph leakage'))"

evaluate-graphrag: build-knowledge-index
	$(PYTHON) research/evaluate_graphrag.py

continuous-evaluation: train-serving-suite
	$(PYTHON) -m ml.continuous_evaluation

generate-research-pdf:
	$(PYTHON) scripts/generate_reports.py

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

train-serving-suite: data
	$(PYTHON) scripts/build_serving_suite.py

validate-serving-artifacts: build-artifacts train-serving-gnn
	$(PYTHON) -c "from backend.core.serving import artifact_health, gnn_artifact_health; print({'classical': artifact_health(), 'graph': gnn_artifact_health()})"

validate-serving-suite: build-artifacts train-serving-suite
	$(PYTHON) -c "from backend.core.serving import gnn_artifact_health; from scripts.build_serving_suite import ARCHITECTURES; print({name: gnn_artifact_health('synthetic-' + name + '-v1') for name in ARCHITECTURES})"

benchmark-inference: validate-serving-artifacts
	$(PYTHON) -c "from backend.core.serving import timed_infer, infer_gnn; print(timed_infer('tx-0001')); print(infer_gnn('acct-001'))"

benchmark-serving-suite: validate-serving-suite
	PYTHONPATH=. $(PYTHON) scripts/benchmark_serving.py

serving-smoke: validate-serving-artifacts
	$(PYTHON) -c "from fastapi.testclient import TestClient; from backend.app import app; c=TestClient(app); print(c.post('/v1/inference', json={'model_id':'synthetic-graphsage-v1','node_id':'acct-001'}).json())"

neo4j-smoke:
	GRAPHSHIELD_NEO4J_URI=$${GRAPHSHIELD_NEO4J_URI:-bolt://127.0.0.1:7687} GRAPHSHIELD_NEO4J_USER=$${GRAPHSHIELD_NEO4J_USER:-neo4j} GRAPHSHIELD_NEO4J_PASSWORD=$${GRAPHSHIELD_NEO4J_PASSWORD:-test-password-123} $(PYTHON) -m pytest -q tests/test_neo4j_integration.py

graph-import: data
	GRAPHSHIELD_GRAPH_BACKEND=neo4j $(PYTHON) -c "import os, pandas as pd; from graph.repository import configured_repository; from backend.core.config import DATA_DIR; frame=pd.read_csv(DATA_DIR/'synthetic_ci_fixture.csv', parse_dates=['timestamp']); print(configured_repository().ingest(frame, 'synthetic_ci_fixture'))"

start-worker:
	$(PYTHON) scripts/redis_worker.py

worker-smoke:
	GRAPHSHIELD_JOB_BACKEND=redis $(PYTHON) -m pytest -q tests/test_redis_worker.py

postgres-smoke:
	$(PYTHON) scripts/postgres_smoke.py

kafka-smoke:
	$(PYTHON) scripts/kafka_smoke.py

hetero-research:
	$(PYTHON) -m ml.heterogeneous

link-research:
	$(PYTHON) -m ml.link_prediction

transformer-research:
	$(PYTHON) -m ml.v3_graph_research

v3-research: hetero-research link-research transformer-research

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

backup-verify:
	$(PYTHON) scripts/backup_verify.py

telemetry-smoke:
	$(PYTHON) -c "from backend.app import app; from fastapi.testclient import TestClient; print(TestClient(app).get('/v1/system/telemetry').json())"


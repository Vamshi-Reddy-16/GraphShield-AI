import logging
import os
import uuid
from typing import Union

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from backend.core import agents, redis_jobs
from backend.core.auth import csrf_valid, login, register, revoke, session
from backend.core.classical_explanations import explain_logistic
from backend.core.config import DATA_DIR, REPORT_DIR
from backend.core.copilot import answer as copilot_answer
from backend.core.drift import psi
from backend.core.events import TransactionObserved, events
from backend.core.explanations import explain_gnn
from backend.core.jobs import manager
from backend.core.knowledge import graph_neighborhood as knowledge_neighborhood
from backend.core.knowledge import health as knowledge_health
from backend.core.knowledge import search as knowledge_search
from backend.core.monitoring import monitor
from backend.core.pdf_reports import investigation as investigation_pdf
from backend.core.pdf_reports import research as research_pdf
from backend.core.postgres import health as postgres_health
from backend.core.replay import replay_events
from backend.core.semantic import health as semantic_health
from backend.core.semantic import search as semantic_search
from backend.core.serving import (
    ArtifactError,
    artifact_health,
    gnn_artifact_health,
    infer_gnn,
    timed_infer,
)
from backend.core.storage import (
    case_events,
    create_case,
    create_review,
    get_case,
    list_cases,
    list_model_records,
    list_reviews,
    model_events,
    register_model,
    transition_model,
    update_case,
    update_review,
)
from backend.core.telemetry import instrument_app
from backend.core.trust import assess as assess_evidence
from backend.core.trust import validate_citations
from graph.repository import configured_repository
from graph.temporal import bounded_neighbors, build_transaction_graph
from scripts.build_serving_suite import ARCHITECTURES

logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","message":"%(message)s"}')
app = FastAPI(
    title="GraphShield-AI", version="4.1.0", description="Research-only fraud intelligence API"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
TELEMETRY_STATUS = instrument_app(app)


def require_api_key(request: Request):
    expected = os.getenv("GRAPHSHIELD_API_TOKEN")
    if expected and request.headers.get("x-api-key") != expected:
        raise HTTPException(401, "missing or invalid API token")


def require_review_actor(request: Request):
    expected = os.getenv("GRAPHSHIELD_API_TOKEN")
    if expected:
        if request.headers.get("x-api-key") != expected:
            raise HTTPException(401, "missing or invalid API token")
        return {"role": "administrator", "auth": "api_key"}
    actor = session(request.cookies.get("graphshield_session"))
    if actor and actor["role"] in {"administrator", "analyst"}:
        if request.method not in {"GET", "HEAD"} and not csrf_valid(actor, request.headers.get("x-csrf-token")):
            raise HTTPException(403, "CSRF validation failed")
        return actor
    if os.getenv("GRAPHSHIELD_AUTH_REQUIRED", "0") == "1":
        raise HTTPException(401, "authentication required")
    return {"role": "demo", "auth": "local_demo"}


class AnalysisRequest(BaseModel):
    amount: float = Field(gt=0, le=100000000)
    sender: str = Field(min_length=1, max_length=128)
    receiver: str = Field(min_length=1, max_length=128)


class ReviewCreate(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=128)
    dataset_id: str = Field(min_length=1, max_length=128)
    state: str = Field(
        default="pending", pattern="^(pending|needs_evidence|reviewed|dismissed|escalated)$"
    )
    note: str = Field(default="", max_length=4000)


class ReviewUpdate(BaseModel):
    state: str = Field(pattern="^(pending|needs_evidence|reviewed|dismissed|escalated)$")
    note: str = Field(default="", max_length=4000)


class JobCreate(BaseModel):
    task: str = Field(pattern="^historical_replay$")
    start: int = Field(default=0, ge=0, le=100000)
    limit: int = Field(default=50, ge=1, le=100)


class InferenceRequest(BaseModel):
    model_id: str = Field(default="synthetic-logistic-v1", min_length=1, max_length=128)
    transaction_id: Union[str, None] = Field(default=None, min_length=1, max_length=128)
    node_id: Union[str, None] = Field(default=None, min_length=1, max_length=128)
    observation_cutoff: Union[str, None] = Field(default=None, max_length=64)
    context_depth: Union[int, None] = Field(default=None, ge=0, le=2)
    context_limit: int = Field(default=50, ge=1, le=100)


class BatchInferenceRequest(BaseModel):
    requests: list[InferenceRequest] = Field(min_length=1, max_length=100)


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=256)
    password: str = Field(min_length=12, max_length=256)
    role: str = Field(default="viewer", pattern="^(administrator|researcher|analyst|viewer)$")


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=256)
    password: str = Field(min_length=1, max_length=256)


class CaseCreate(BaseModel):
    project_id: str = Field(default="local-demo", min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=200)
    node_id: str = Field(min_length=1, max_length=128)
    dataset_id: str = Field(min_length=1, max_length=128)
    status: str = Field(default="OPEN", pattern="^(OPEN|UNDER_REVIEW|NEEDS_EVIDENCE|RESOLVED|DISMISSED)$")
    priority: str = Field(default="normal", pattern="^(low|normal|high|critical)$")
    tags: list[str] = Field(default_factory=list, max_length=20)
    evidence: dict = Field(default_factory=dict)
    assigned_to: Union[str, None] = Field(default=None, max_length=256)


class CaseUpdate(BaseModel):
    project_id: str = Field(default="local-demo", min_length=1, max_length=128)
    status: str = Field(pattern="^(OPEN|UNDER_REVIEW|NEEDS_EVIDENCE|RESOLVED|DISMISSED)$")
    note: str = Field(default="", max_length=4000)


class CopilotRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    evidence: dict = Field(default_factory=dict)


class ExplanationRequest(BaseModel):
    model_id: str = Field(default="synthetic-graphsage-v1", min_length=1, max_length=128)
    node_id: str = Field(min_length=1, max_length=128)
    observation_cutoff: Union[str, None] = Field(default=None, max_length=64)
    epochs: int = Field(default=10, ge=1, le=30)


class ClassicalExplanationRequest(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=128)


class ModelRegistrationRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    architecture: str = Field(min_length=1, max_length=64)
    dataset_id: str = Field(min_length=1, max_length=128)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    feature_schema: list[str] = Field(min_length=1, max_length=100)
    validation_evidence: dict = Field(min_length=1)
    mlflow_run_id: Union[str, None] = Field(default=None, max_length=128)


class ModelTransitionRequest(BaseModel):
    state: str = Field(pattern="^(EXPERIMENTAL|CANDIDATE|VALIDATED|CHAMPION|CHALLENGER|ARCHIVED|REJECTED)$")


class DriftRequest(BaseModel):
    reference: list[float] = Field(min_length=1, max_length=1000)
    current: list[float] = Field(min_length=1, max_length=1000)


class EventRequest(TransactionObserved):
    pass


class KnowledgeQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=10)


class AgentInvestigationRequest(BaseModel):
    project_id: str = Field(default="local-demo", min_length=1, max_length=128)
    node_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=500)
    model_id: str = Field(default="synthetic-graphsage-v1", min_length=1, max_length=128)


def load_frame():
    path = DATA_DIR / "synthetic_ci_fixture.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["timestamp"])


@app.middleware("http")
async def correlation(request: Request, call_next):
    started = __import__("time").perf_counter()
    request.state.correlation_id = request.headers.get("x-correlation-id", str(uuid.uuid4()))
    response = await call_next(request)
    monitor.record_http(request.method, request.url.path, response.status_code, (__import__("time").perf_counter() - started) * 1000)
    response.headers["x-correlation-id"] = request.state.correlation_id
    return response


@app.get("/health")
def health():
    return {"status": "ok", "service": "graphshield-api", "research_only": True}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return monitor.prometheus()


@app.get("/v1/system/telemetry")
def telemetry_status():
    return {"service": "graphshield-api", "telemetry": TELEMETRY_STATUS, "privacy": "request bodies and identifiers are excluded"}


@app.get("/ready")
def ready():
    return {
        "status": "ready" if load_frame() is not None else "degraded",
        "dataset": "synthetic_ci_fixture",
    }


@app.post("/v1/auth/register", status_code=201)
def auth_register(payload: RegisterRequest):
    if os.getenv("GRAPHSHIELD_ALLOW_REGISTRATION", "0") != "1":
        raise HTTPException(403, "local registration is disabled")
    try:
        return register(payload.email, payload.password, payload.role)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/v1/auth/login")
def auth_login(payload: LoginRequest):
    result = login(payload.email, payload.password)
    if result is None:
        raise HTTPException(401, "invalid credentials")
    token, csrf, actor = result
    response = JSONResponse({"user": actor, "csrf_token": csrf, "expires_in_seconds": 8 * 60 * 60})
    response.set_cookie("graphshield_session", token, httponly=True, samesite="lax", secure=False, max_age=8 * 60 * 60)
    response.set_cookie("graphshield_csrf", csrf, httponly=False, samesite="lax", secure=False, max_age=8 * 60 * 60)
    return response


@app.post("/v1/auth/logout")
def auth_logout(request: Request):
    revoke(request.cookies.get("graphshield_session"))
    response = JSONResponse({"status": "logged_out"})
    response.delete_cookie("graphshield_session")
    response.delete_cookie("graphshield_csrf")
    return response


@app.get("/v1/auth/me")
def auth_me(request: Request):
    actor = session(request.cookies.get("graphshield_session"))
    if actor is None:
        raise HTTPException(401, "authentication required")
    return {key: value for key, value in actor.items() if key != "csrf_hash"}


@app.get("/v1/datasets")
def datasets():
    frame = load_frame()
    result = [
        {
            "id": "synthetic_ci_fixture",
            "status": "available" if frame is not None else "missing",
            "rows": len(frame) if frame is not None else 0,
            "labels": "0=non-fraud, 1=fraud, -1=unknown",
            "category": "synthetic_ci_fixture",
        }
    ]
    audit = REPORT_DIR / "amlsim_data_audit.json"
    if audit.exists():
        result.append(
            {
                "id": "ibm_amlsim_20k_cycle200",
                "status": "available",
                **__import__("json").loads(audit.read_text()),
            }
        )
    elliptic_audit = REPORT_DIR / "elliptic_data_audit.json"
    if elliptic_audit.exists():
        result.append(
            {
                "id": "elliptic_bitcoin_pyG_mirror",
                "status": "local_research_only",
                "category": "restricted_research_dataset",
                **__import__("json").loads(elliptic_audit.read_text()),
            }
        )
    return result


@app.get("/v1/transactions/{transaction_id}")
def transaction(transaction_id: str):
    frame = load_frame()
    if frame is None:
        raise HTTPException(503, "dataset unavailable")
    rows = frame[frame.transaction_id == transaction_id]
    if rows.empty:
        raise HTTPException(404, "transaction not found")
    row = rows.iloc[0].to_dict()
    row["timestamp"] = str(row["timestamp"])
    return {
        "transaction": row,
        "risk": {"status": "insufficient_evidence", "model_available": False},
    }


@app.post("/v1/transactions/analyze")
def analyze(request: AnalysisRequest):
    return {
        "risk_status": "manual_review_required",
        "model_available": False,
        "amount": request.amount,
        "evidence": ["No trained production model is loaded; this is a simulation endpoint."],
    }


@app.get("/v1/graph/{node_id}")
def graph(node_id: str, depth: int = Query(1, ge=0, le=2), limit: int = Query(50, ge=1, le=100)):
    frame = load_frame()
    if frame is None:
        raise HTTPException(503, "dataset unavailable")
    return bounded_neighbors(build_transaction_graph(frame), node_id, depth=depth, limit=limit)


@app.get("/v1/graph-backend")
def graph_backend():
    configured = os.getenv("GRAPHSHIELD_GRAPH_BACKEND", "networkx").lower()
    if configured == "neo4j":
        try:
            configured_repository()
            return {"backend": "neo4j", "available": True, "mode": "optional"}
        except RuntimeError as exc:
            return {"backend": "neo4j", "available": False, "mode": "optional", "reason": str(exc)}
    return {"backend": "networkx", "available": True, "mode": "offline_fallback"}


@app.get("/v1/reports/classical")
def classical_report():
    path = REPORT_DIR / "classical_benchmark.json"
    if not path.exists():
        raise HTTPException(404, "benchmark has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/gnn")
def gnn_report():
    path = REPORT_DIR / "gnn_amlsim_suite.json"
    if not path.exists():
        raise HTTPException(404, "GNN suite has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/gnn-advanced")
def gnn_advanced_report():
    path = REPORT_DIR / "gnn_advanced_suite.json"
    if not path.exists():
        raise HTTPException(404, "advanced GNN suite has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/embeddings")
def embeddings_report():
    path = REPORT_DIR / "embedding_suite.json"
    if not path.exists():
        raise HTTPException(404, "embedding suite has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/temporal-gnn")
def temporal_gnn_report():
    path = REPORT_DIR / "temporal_gnn_amlsim.json"
    if not path.exists():
        raise HTTPException(404, "temporal GNN experiment has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/graphrag-evaluation")
def graphrag_evaluation_report():
    path = REPORT_DIR / "graphrag_evaluation.json"
    if not path.exists():
        raise HTTPException(404, "Graph RAG evaluation has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/evaluation/continuous")
def continuous_evaluation_report():
    path = REPORT_DIR / "continuous_evaluation.json"
    if not path.exists():
        raise HTTPException(404, "continuous evaluation has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/evaluation/v4-continuous")
def v4_continuous_evaluation_report():
    path = REPORT_DIR / "v4_continuous_evaluation.json"
    if not path.exists():
        raise HTTPException(404, "v4 delayed-label continuous evaluation has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/scalability")
def scalability_report():
    path = REPORT_DIR / "scalability_benchmark.json"
    if not path.exists():
        raise HTTPException(404, "scalability benchmark has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/protocol-audit")
def protocol_audit():
    path = REPORT_DIR / "temporal_protocol_audit.json"
    if not path.exists():
        raise HTTPException(404, "protocol audit has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/research-suite")
def research_suite():
    path = REPORT_DIR / "amlsim_research_suite.json"
    if not path.exists():
        raise HTTPException(404, "research suite has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/experiments/amlsim-classical")
def amlsim_classical():
    path = REPORT_DIR / "amlsim_classical_benchmark.json"
    if not path.exists():
        raise HTTPException(404, "AMLSim classical benchmark has not been run")
    return __import__("json").loads(path.read_text())


@app.get("/v1/data/audit/{dataset_id}")
def data_audit(dataset_id: str):
    if dataset_id == "ibm_amlsim_20k_cycle200":
        path = REPORT_DIR / "amlsim_data_audit.json"
    elif dataset_id == "synthetic_ci_fixture":
        path = DATA_DIR.parent / "datasets" / "manifests" / "synthetic_ci_fixture.json"
    else:
        raise HTTPException(404, "dataset audit not found")
    if not path.exists():
        raise HTTPException(404, "dataset audit not found")
    return __import__("json").loads(path.read_text())


@app.get("/v1/models")
def models():
    serving_models = []
    for architecture in ARCHITECTURES:
        model_id = f"synthetic-{architecture}-v1"
        health = gnn_artifact_health(model_id)
        serving_models.append({"id": model_id, "state": "active_offline_demo" if health["available"] else "unavailable", "serving_capable": health["available"], "architecture": architecture, "artifact": f"models/{model_id}.{{json,pt}}", "reason": None if health["available"] else health["reason"]})
    return {
        "items": [
            {
                "id": "synthetic-classical-benchmark",
                "state": "measured",
                "artifact": "reports/classical_benchmark.json",
            },
            {
                "id": "amlsim-classical-benchmark",
                "state": "measured",
                "artifact": "reports/amlsim_classical_benchmark.json",
            },
            {
                "id": "amlsim-gnn-suite",
                "state": "measured",
                "artifact": "reports/gnn_amlsim_suite.json",
            },
            {
                "id": "amlsim-temporal-sage-gru",
                "state": "measured_retrospective",
                "artifact": "reports/temporal_gnn_amlsim.json",
            },
            {
                "id": "synthetic-logistic-v1",
                "state": "active_offline_demo" if artifact_health()["available"] else "unavailable",
                "serving_capable": artifact_health()["available"],
                "artifact": "models/synthetic_logistic_v1.json",
            },
            *serving_models,
            {"id": "production-detector", "state": "unavailable", "artifact": None},
        ]
    }


@app.get("/v1/model-registry")
def model_registry():
    serving_models = []
    for architecture in ARCHITECTURES:
        model_id = f"synthetic-{architecture}-v1"
        health = gnn_artifact_health(model_id)
        serving_models.append({"id": model_id, "state": "active_offline_demo" if health["available"] else "unavailable", "serving_capable": health["available"], "reason": None if health["available"] else health["reason"]})
    return {
        "items": [
            {
                "id": "synthetic-logistic-v1",
                "state": "active_offline_demo" if artifact_health()["available"] else "unavailable",
                "serving_capable": artifact_health()["available"],
                "reason": None if artifact_health()["available"] else artifact_health()["reason"],
            },
            {
                "id": "amlsim-classical-benchmark",
                "state": "measured",
                "serving_capable": False,
                "reason": "research report only; no trusted model artifact loaded",
            },
            {
                "id": "amlsim-gnn-suite",
                "state": "measured",
                "serving_capable": False,
                "reason": "research report only; no trusted model artifact loaded",
            },
            {
                "id": "production-detector",
                "state": "unavailable",
                "serving_capable": False,
                "reason": "no production detector is configured",
            },
            *serving_models,
        ],
        "policy": "Only configured trusted artifacts may become serving-capable; unavailable identifiers are never substituted.",
    }


@app.get("/v1/models/{model_id}")
def model_detail(model_id: str):
    item = next((entry for entry in model_registry()["items"] if entry["id"] == model_id), None)
    if item is None:
        raise HTTPException(404, "model identifier unavailable")
    return item


@app.get("/v1/models/{model_id}/health")
def model_health(model_id: str):
    if model_id in {f"synthetic-{architecture}-v1" for architecture in ARCHITECTURES}:
        return gnn_artifact_health(model_id)
    if model_id != "synthetic-logistic-v1":
        raise HTTPException(404, "model identifier unavailable")
    return artifact_health()


@app.post("/v1/inference")
def inference(payload: InferenceRequest):
    if payload.model_id in {f"synthetic-{architecture}-v1" for architecture in ARCHITECTURES}:
        if not payload.node_id:
            raise HTTPException(422, "node_id is required for graph model inference")
        try:
            return infer_gnn(
                payload.node_id,
                cutoff=payload.observation_cutoff,
                depth=payload.context_depth,
                limit=payload.context_limit,
                model_id=payload.model_id,
            )
        except ArtifactError as exc:
            raise HTTPException(503, str(exc)) from exc
    if payload.model_id != "synthetic-logistic-v1":
        raise HTTPException(404, "requested model is unavailable; no substitution performed")
    if not payload.transaction_id:
        raise HTTPException(422, "transaction_id is required for classical model inference")
    try:
        result = timed_infer(payload.transaction_id)
        monitor.record(payload.model_id, result["inference_ms"])
        return result
    except ArtifactError as exc:
        monitor.record(payload.model_id, 0, "unavailable_or_invalid")
        raise HTTPException(503, str(exc)) from exc


@app.post("/v1/inference/batch")
def batch_inference(payload: BatchInferenceRequest):
    results = []
    for item in payload.requests:
        try:
            if item.model_id in {f"synthetic-{architecture}-v1" for architecture in ARCHITECTURES}:
                if not item.node_id:
                    raise HTTPException(422, "node_id is required for graph model inference")
                result = infer_gnn(item.node_id, item.observation_cutoff, item.context_depth, item.context_limit, item.model_id)
            elif item.model_id == "synthetic-logistic-v1":
                if not item.transaction_id:
                    raise HTTPException(422, "transaction_id is required for classical model inference")
                result = timed_infer(item.transaction_id)
            else:
                raise HTTPException(404, "requested model is unavailable; no substitution performed")
            monitor.record(item.model_id, result["inference_ms"])
            results.append(result)
        except ArtifactError as exc:
            monitor.record(item.model_id, 0, "unavailable_or_invalid")
            raise HTTPException(503, str(exc)) from exc
    return {"items": results, "count": len(results)}


@app.get("/v1/reviews")
def reviews(limit: int = Query(50, ge=1, le=100)):
    return {"items": list_reviews(limit), "limit": limit}


@app.post("/v1/reviews", status_code=201)
def create_review_route(payload: ReviewCreate, request: Request):
    require_review_actor(request)
    review_id = str(uuid.uuid4())
    create_review(
        review_id, payload.transaction_id, payload.dataset_id, payload.state, payload.note
    )
    return {"review_id": review_id, "state": payload.state}


@app.patch("/v1/reviews/{review_id}")
def update_review_route(review_id: str, payload: ReviewUpdate, request: Request):
    require_review_actor(request)
    if update_review(review_id, payload.state, payload.note) == 0:
        raise HTTPException(404, "review not found")
    return {"review_id": review_id, "state": payload.state}


@app.get("/v1/cases")
def cases(project_id: str = Query("local-demo", min_length=1, max_length=128), limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=100000)):
    return {"items": list_cases(project_id, limit, offset), "project_id": project_id, "limit": limit, "offset": offset}


@app.post("/v1/cases", status_code=201)
def create_case_route(payload: CaseCreate, request: Request):
    actor = require_review_actor(request)
    case_id = str(uuid.uuid4())
    create_case(case_id, payload.project_id, payload.title, payload.node_id, payload.dataset_id, payload.status, payload.priority, payload.tags, payload.evidence, payload.assigned_to or actor.get("email"))
    return {"case_id": case_id, "status": payload.status, "project_id": payload.project_id}


@app.get("/v1/cases/{case_id}")
def case_detail(case_id: str, project_id: str = Query("local-demo", min_length=1, max_length=128)):
    result = get_case(case_id, project_id)
    if result is None:
        raise HTTPException(404, "case not found")
    result["events"] = case_events(case_id, project_id)
    return result


@app.patch("/v1/cases/{case_id}")
def update_case_route(case_id: str, payload: CaseUpdate, request: Request):
    actor = require_review_actor(request)
    if update_case(case_id, payload.project_id, payload.status, payload.note, actor.get("email", actor.get("role", "local_demo"))) == 0:
        raise HTTPException(404, "case not found")
    return {"case_id": case_id, "status": payload.status}


@app.get("/v1/cases/{case_id}/events")
def case_event_route(case_id: str, project_id: str = Query("local-demo", min_length=1, max_length=128)):
    if get_case(case_id, project_id) is None:
        raise HTTPException(404, "case not found")
    return {"items": case_events(case_id, project_id)}


@app.get("/v1/cases/{case_id}/report.pdf")
def case_report_pdf(case_id: str, request: Request, project_id: str = Query("local-demo", min_length=1, max_length=128)):
    require_review_actor(request)
    case = get_case(case_id, project_id)
    if case is None:
        raise HTTPException(404, "case not found")
    try:
        content = investigation_pdf(case, case_events(case_id, project_id))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return Response(content=content, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{case_id}.pdf"'})


@app.get("/v1/reports/research.pdf")
def research_report_pdf(request: Request):
    require_review_actor(request)
    payload = {}
    for name in ("v3_graph_research", "heterogeneous_synthetic", "link_prediction_synthetic", "graphrag_evaluation", "continuous_evaluation"):
        path = REPORT_DIR / f"{name}.json"
        if path.exists():
            payload[name] = __import__("json").loads(path.read_text())
    try:
        content = research_pdf(payload)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return Response(content=content, media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="graphshield-v3-research.pdf"'})


@app.post("/v1/copilot/query")
def copilot_query(payload: CopilotRequest, request: Request):
    actor = session(request.cookies.get("graphshield_session"))
    if os.getenv("GRAPHSHIELD_AUTH_REQUIRED", "0") == "1" and actor is None:
        raise HTTPException(401, "authentication required")
    try:
        return copilot_answer(payload.question, evidence=payload.evidence)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/v1/knowledge/health")
def knowledge_graph_health():
    graph_status = knowledge_health()
    return {**graph_status, "knowledge_graph": graph_status, "semantic_index": semantic_health()}


@app.get("/v1/knowledge/search")
def knowledge_search_route(q: str = Query(min_length=1, max_length=500), limit: int = Query(5, ge=1, le=10)):
    try:
        return knowledge_search(q, limit=limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/v1/knowledge/neighborhood/{node_id}")
def knowledge_neighborhood_route(node_id: str, limit: int = Query(20, ge=1, le=50)):
    return knowledge_neighborhood(node_id, limit=limit)


@app.post("/v1/graphrag/query")
def graph_rag_query(payload: KnowledgeQueryRequest, request: Request):
    actor = session(request.cookies.get("graphshield_session"))
    if os.getenv("GRAPHSHIELD_AUTH_REQUIRED", "0") == "1" and actor is None:
        raise HTTPException(401, "authentication required")
    try:
        lexical = knowledge_search(payload.question, limit=payload.limit)
        semantic = semantic_search(payload.question, limit=payload.limit)
        # Reciprocal-rank fusion keeps both retrieval paths visible and avoids
        # making the latent-semantic baseline look like a generative model.
        ranked: dict[str, dict] = {}
        for rank, item in enumerate(lexical["results"], 1):
            ranked.setdefault(item["document_id"], {**item, "retrieval_methods": []})["rrf"] = ranked.get(item["document_id"], {}).get("rrf", 0) + 1 / (60 + rank)
            ranked[item["document_id"]]["retrieval_methods"].append("lexical")
        for rank, item in enumerate(semantic["results"], 1):
            ranked.setdefault(item["document_id"], {**item, "retrieval_methods": []})["rrf"] = ranked.get(item["document_id"], {}).get("rrf", 0) + 1 / (60 + rank)
            ranked[item["document_id"]]["retrieval_methods"].append("semantic")
        fused = sorted(ranked.values(), key=lambda item: item["rrf"], reverse=True)[:payload.limit]
        graph_context = [knowledge_neighborhood(f"document:{item['document_id']}", limit=10) for item in fused]
        citations = [{"source": item["source"], "document_id": item["document_id"]} for item in fused[:3]]
        evidence = assess_evidence(payload.question, lexical["results"])
        citation_validation = validate_citations(citations)
        if not fused or fused[0]["rrf"] <= 0 or not evidence["answerable"] or not citation_validation["valid"]:
            return {"assistant": "local_graph_rag", "answer": "Insufficient grounded evidence was retrieved for this question.", "abstained": True, "retrieval_method": "lexical+semantic+graph_rrf", "evidence_references": [], "citations": [], "graph_context": [], "retrieval_scores": [], "answerability": evidence, "citation_validation": citation_validation, "limitations": "Evidence sufficiency policy abstained rather than generating an unsupported answer."}
        claim = {"text": f"Retrieved project evidence most closely matches {fused[0]['title']}.", "supporting_citations": citations}
        return {"assistant": "local_graph_rag", "answer": f"Retrieved project evidence most closely matches {fused[0]['title']}. Review the cited sources before drawing a conclusion; model scores remain research indicators.", "abstained": False, "retrieval_method": "lexical+semantic+graph_rrf", "claims": [claim], "evidence_references": citations, "citations": citations, "graph_context": graph_context, "retrieval_scores": [{"document_id": item["document_id"], "rrf": item["rrf"], "methods": item["retrieval_methods"]} for item in fused], "answerability": evidence, "citation_validation": citation_validation, "evidence_coverage": 1.0, "semantic_metadata": semantic_health(), "limitations": "Deterministic local retrieval; no external LLM or restricted dataset content."}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/v1/retrieval/semantic")
def semantic_search_route(q: str = Query(min_length=1, max_length=500), limit: int = Query(5, ge=1, le=10)):
    try:
        return semantic_search(q, limit=limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/v1/agents/investigations", status_code=202)
def start_agent_investigation(payload: AgentInvestigationRequest, request: Request):
    actor = require_review_actor(request)
    if actor.get("role") not in {"administrator", "researcher", "analyst", "demo"}:
        raise HTTPException(403, "agent investigations require an authorized research role")
    try:
        return agents.start(project_id=payload.project_id, node_id=payload.node_id, question=payload.question, model_id=payload.model_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/v1/agents/investigations/{workflow_id}")
def agent_investigation_status(workflow_id: str):
    result = agents.get(workflow_id)
    if result is None:
        raise HTTPException(404, "workflow not found")
    return result


@app.get("/v1/agents/investigations/{workflow_id}/trace")
def agent_investigation_trace(workflow_id: str):
    result = agents.get(workflow_id)
    if result is None:
        raise HTTPException(404, "workflow not found")
    return {"workflow_id": workflow_id, "trace": result["trace"]}


@app.post("/v1/agents/investigations/{workflow_id}/cancel")
def cancel_agent_investigation(workflow_id: str, request: Request):
    require_review_actor(request)
    result = agents.cancel(workflow_id)
    if result is None:
        raise HTTPException(404, "workflow not found")
    return {"workflow_id": workflow_id, "status": result["status"]}


@app.post("/v1/explanations/gnn")
def gnn_explanation(payload: ExplanationRequest):
    if payload.model_id not in {f"synthetic-{architecture}-v1" for architecture in ARCHITECTURES}:
        raise HTTPException(404, "requested explanation model is unavailable")
    try:
        return explain_gnn(payload.node_id, cutoff=payload.observation_cutoff, epochs=payload.epochs, model_id=payload.model_id)
    except ArtifactError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/v1/explanations/classical")
def classical_explanation(payload: ClassicalExplanationRequest):
    try:
        return explain_logistic(payload.transaction_id)
    except ArtifactError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/v1/monitoring")
def monitoring():
    return monitor.snapshot()


@app.post("/v1/monitoring/drift")
def monitoring_drift(payload: DriftRequest):
    return psi(payload.reference, payload.current)


@app.get("/v1/events")
def event_metrics():
    return events.snapshot()


@app.post("/v1/events/transaction", status_code=202)
def transaction_event(payload: EventRequest):
    def process(event):
        result = {"transaction_id": event.transaction_id, "dataset_id": event.dataset_id}
        if event.node_id:
            model_id = "synthetic-graphsage-v1"
            try:
                scored = infer_gnn(event.node_id, model_id=model_id)
                monitor.record(model_id, scored["inference_ms"], score=scored.get("risk_score"))
                result["inference"] = scored
            except (ArtifactError, ValueError) as exc:
                result["inference_unavailable"] = type(exc).__name__
        return result

    return events.publish(payload, process)


@app.get("/v1/infrastructure/postgresql")
def postgresql_status():
    return postgres_health()


@app.get("/v1/governance/models")
def governance_models():
    return {"items": list_model_records(), "states": ["EXPERIMENTAL", "CANDIDATE", "VALIDATED", "CHAMPION", "CHALLENGER", "ARCHIVED", "REJECTED"]}


@app.post("/v1/governance/models", status_code=201)
def governance_register(payload: ModelRegistrationRequest, request: Request):
    actor = require_review_actor(request)
    if actor.get("role") not in {"administrator", "researcher", "demo"}:
        raise HTTPException(403, "model registration requires researcher or administrator role")
    if payload.model_id in {f"synthetic-{architecture}-v1" for architecture in ARCHITECTURES}:
        health = gnn_artifact_health(payload.model_id)
    elif payload.model_id == "synthetic-logistic-v1":
        health = artifact_health()
    else:
        raise HTTPException(400, "model is not a configured trusted serving artifact")
    if not health.get("available") or health.get("checksum") != payload.artifact_sha256:
        raise HTTPException(400, "artifact validation failed")
    register_model(payload.model_id, payload.version, payload.architecture, payload.dataset_id, payload.artifact_sha256, payload.feature_schema, payload.validation_evidence, payload.mlflow_run_id, actor.get("email", actor.get("role", "local_demo")))
    return {"model_id": payload.model_id, "state": "EXPERIMENTAL"}


@app.post("/v1/governance/models/{model_id}/transition")
def governance_transition(model_id: str, payload: ModelTransitionRequest, request: Request):
    actor = require_review_actor(request)
    if actor.get("role") not in {"administrator", "researcher", "demo"}:
        raise HTTPException(403, "model promotion requires researcher or administrator role")
    if transition_model(model_id, payload.state, actor.get("email", actor.get("role", "local_demo"))) == 0:
        raise HTTPException(404, "model governance record not found")
    return {"model_id": model_id, "state": payload.state}


@app.get("/v1/governance/models/{model_id}/events")
def governance_events(model_id: str):
    return {"items": model_events(model_id)}


@app.get("/v1/replay")
def replay(start: int = Query(0, ge=0, le=100000), limit: int = Query(50, ge=1, le=100)):
    return {
        "transport": "offline_historical_replay",
        "simulated": True,
        "start": start,
        "limit": limit,
        "events": replay_events(start, limit),
    }


@app.post("/v1/jobs", status_code=202)
def submit_job(payload: JobCreate, request: Request):
    require_api_key(request)
    if os.getenv("GRAPHSHIELD_JOB_BACKEND", "local") == "redis":
        try:
            return redis_jobs.submit(payload.task, payload.start, payload.limit, request.headers.get("idempotency-key"))
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
    job = manager.submit(
        payload.task,
        start=payload.start,
        limit=payload.limit,
        idempotency_key=request.headers.get("idempotency-key"),
    )
    return job.public()


@app.get("/v1/jobs/{job_id}")
def job_status(job_id: str):
    if os.getenv("GRAPHSHIELD_JOB_BACKEND", "local") == "redis":
        try:
            job = redis_jobs.get(job_id)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        if job is None:
            raise HTTPException(404, "job not found")
        return job
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.public()


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request):
    require_api_key(request)
    job = manager.cancel(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.public()

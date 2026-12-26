import logging
import os
import uuid

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.core.auth import csrf_valid, login, register, revoke, session
from backend.core.config import DATA_DIR, REPORT_DIR
from backend.core.jobs import manager
from backend.core.replay import replay_events
from backend.core.serving import ArtifactError, artifact_health, timed_infer
from backend.core.storage import create_review, list_reviews, update_review
from graph.temporal import bounded_neighbors, build_transaction_graph

logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","message":"%(message)s"}')
app = FastAPI(
    title="GraphShield-AI", version="0.1.0", description="Research-only fraud intelligence API"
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
    transaction_id: str = Field(min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=256)
    password: str = Field(min_length=12, max_length=256)
    role: str = Field(default="viewer", pattern="^(administrator|researcher|analyst|viewer)$")


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=256)
    password: str = Field(min_length=1, max_length=256)


def load_frame():
    path = DATA_DIR / "synthetic_ci_fixture.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["timestamp"])


@app.middleware("http")
async def correlation(request: Request, call_next):
    request.state.correlation_id = request.headers.get("x-correlation-id", str(uuid.uuid4()))
    response = await call_next(request)
    response.headers["x-correlation-id"] = request.state.correlation_id
    return response


@app.get("/health")
def health():
    return {"status": "ok", "service": "graphshield-api", "research_only": True}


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
            {"id": "production-detector", "state": "unavailable", "artifact": None},
        ]
    }


@app.get("/v1/model-registry")
def model_registry():
    return {
        "items": [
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
    if model_id != "synthetic-logistic-v1":
        raise HTTPException(404, "model identifier unavailable")
    return artifact_health()


@app.post("/v1/inference")
def inference(payload: InferenceRequest):
    if payload.model_id != "synthetic-logistic-v1":
        raise HTTPException(404, "requested model is unavailable; no substitution performed")
    try:
        return timed_infer(payload.transaction_id)
    except ArtifactError as exc:
        raise HTTPException(503, str(exc)) from exc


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
    job = manager.submit(
        payload.task,
        start=payload.start,
        limit=payload.limit,
        idempotency_key=request.headers.get("idempotency-key"),
    )
    return job.public()


@app.get("/v1/jobs/{job_id}")
def job_status(job_id: str):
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

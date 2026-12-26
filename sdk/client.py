from __future__ import annotations

import json
import urllib.parse
import urllib.request
from urllib.error import HTTPError


class GraphShieldClient:
    """Small dependency-free client for the local research API."""

    def __init__(self, base_url="http://127.0.0.1:8000", api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _request(self, path: str, payload: dict | None = None, method: str = "GET") -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.loads(response.read().decode())
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"GraphShield API {exc.code}: {detail}") from exc

    def health(self) -> dict:
        return self._request("/health")

    def transaction(self, transaction_id: str) -> dict:
        with urllib.request.urlopen(
            self.base_url + "/v1/transactions/" + transaction_id
        ) as response:
            return json.loads(response.read().decode())

    def gnn_experiment(self) -> dict:
        return self._request("/v1/experiments/gnn")

    def graph(self, node_id: str, depth: int = 1, limit: int = 50) -> dict:
        return self._request(f"/v1/graph/{urllib.parse.quote(node_id)}?depth={depth}&limit={limit}")

    def inference(self, *, model_id: str, transaction_id: str | None = None, node_id: str | None = None, context_depth: int | None = None) -> dict:
        payload = {"model_id": model_id, "transaction_id": transaction_id, "node_id": node_id}
        if context_depth is not None:
            payload["context_depth"] = context_depth
        return self._request("/v1/inference", payload, "POST")

    def batch_inference(self, requests: list[dict]) -> dict:
        return self._request("/v1/inference/batch", {"requests": requests}, "POST")

    def create_case(self, title: str, node_id: str, dataset_id: str, evidence: dict | None = None) -> dict:
        return self._request("/v1/cases", {"title": title, "node_id": node_id, "dataset_id": dataset_id, "evidence": evidence or {}}, "POST")

    def cases(self, project_id: str = "local-demo") -> dict:
        return self._request(f"/v1/cases?project_id={urllib.parse.quote(project_id)}")

    def copilot(self, question: str, evidence: dict | None = None) -> dict:
        return self._request("/v1/copilot/query", {"question": question, "evidence": evidence or {}}, "POST")

    def explain_gnn(self, node_id: str, epochs: int = 10) -> dict:
        return self._request("/v1/explanations/gnn", {"model_id": "synthetic-graphsage-v1", "node_id": node_id, "epochs": epochs}, "POST")

    def create_review(self, transaction_id: str, dataset_id: str, note: str = "") -> dict:
        return self._request("/v1/reviews", {"transaction_id": transaction_id, "dataset_id": dataset_id, "state": "pending", "note": note}, "POST")

    def semantic_search(self, question: str, limit: int = 5) -> dict:
        return self._request(f"/v1/retrieval/semantic?q={urllib.parse.quote(question)}&limit={limit}")

    def graph_rag(self, question: str, limit: int = 5) -> dict:
        return self._request("/v1/graphrag/query", {"question": question, "limit": limit}, "POST")

    def start_investigation(self, node_id: str, question: str, model_id: str = "synthetic-graphsage-v1", project_id: str = "local-demo") -> dict:
        return self._request("/v1/agents/investigations", {"node_id": node_id, "question": question, "model_id": model_id, "project_id": project_id}, "POST")

    def investigation(self, workflow_id: str) -> dict:
        return self._request(f"/v1/agents/investigations/{urllib.parse.quote(workflow_id)}")

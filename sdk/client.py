import json
import urllib.request


class GraphShieldClient:
    """Small dependency-free client for the local research API."""

    def __init__(self, base_url="http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def health(self) -> dict:
        with urllib.request.urlopen(self.base_url + "/health") as response:
            return json.loads(response.read().decode())

    def transaction(self, transaction_id: str) -> dict:
        with urllib.request.urlopen(
            self.base_url + "/v1/transactions/" + transaction_id
        ) as response:
            return json.loads(response.read().decode())

    def gnn_experiment(self) -> dict:
        with urllib.request.urlopen(self.base_url + "/v1/experiments/gnn") as response:
            return json.loads(response.read().decode())

    def create_review(self, transaction_id: str, dataset_id: str, note: str = "") -> dict:
        payload = json.dumps({"transaction_id": transaction_id, "dataset_id": dataset_id, "state": "pending", "note": note}).encode()
        request = urllib.request.Request(self.base_url + "/v1/reviews", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read().decode())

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

from sdk.client import GraphShieldClient


def test_sdk_graph_inference_case_and_copilot(monkeypatch):
    monkeypatch.setenv("GRAPHSHIELD_AUTH_REQUIRED", "0")
    sdk = GraphShieldClient("http://testserver")

    # Exercise the public method payloads without network access by replacing
    # only the transport boundary.
    calls = []

    def fake_request(path, payload=None, method="GET"):
        calls.append((path, payload, method))
        return {"ok": True}

    sdk._request = fake_request
    assert sdk.inference(model_id="synthetic-graphsage-v1", node_id="acct-001")["ok"]
    assert sdk.batch_inference([{"model_id": "synthetic-logistic-v1", "transaction_id": "tx-0001"}])["ok"]
    assert sdk.create_case("Demo", "acct-001", "synthetic_ci_fixture")["ok"]
    assert sdk.copilot("What are the limitations?")["ok"]
    assert calls[0][0] == "/v1/inference"
    assert calls[1][0] == "/v1/inference/batch"

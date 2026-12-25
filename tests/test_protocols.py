from ml.protocols import audit


def test_protocol_audit_rejects_future_window_claims():
    report = audit()
    assert report["protocols"]["future_window"]["status"] == "not_evaluated"
    if report.get("status") != "not_acquired":
        assert report["protocols"]["retrospective_transductive"]["status"] == "valid"
        assert report["feature_scaling"] == "must fit on training mask only"

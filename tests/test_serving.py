import json

import pytest

from backend.core.serving import ArtifactError, load_artifact


def test_serving_artifact_rejects_missing_and_corrupt_files(tmp_path):
    with pytest.raises(ArtifactError, match="unavailable"):
        load_artifact(tmp_path / "missing.json")
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(json.dumps({"model_id": "synthetic-logistic-v1", "artifact_sha256": "bad"}))
    with pytest.raises(ArtifactError, match="checksum"):
        load_artifact(corrupt)

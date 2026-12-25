# Model registry policy

The API separates measured research reports from serving-capable artifacts.
Current benchmark reports are `measured` and `serving_capable: false`; the API
does not silently load or substitute them for a production detector.

A model may become serving-capable only when all of these are present:

1. Trusted configured artifact path.
2. SHA-256 checksum recorded in registry metadata.
3. Compatible feature schema and dataset/task identifier.
4. Validation-selected calibration metadata.
5. Inference smoke test.
6. Explicit promotion to `Candidate`, `Validated`, or `Active`.

Unknown model IDs return HTTP 404. Predictions are research indicators and do
not authorize users, change review decisions, or establish wrongdoing.

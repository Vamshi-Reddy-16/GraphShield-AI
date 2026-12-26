"""Generate permitted synthetic research PDFs and verify their signatures."""

import json

from backend.core.config import REPORT_DIR
from backend.core.pdf_reports import research


def main():
    payload = {}
    for name in ("v3_graph_research", "heterogeneous_synthetic", "link_prediction_synthetic", "graphrag_evaluation", "continuous_evaluation"):
        path = REPORT_DIR / f"{name}.json"
        if path.exists():
            payload[name] = json.loads(path.read_text())
    output = REPORT_DIR / "graphshield_v3_research.pdf"
    output.write_bytes(research(payload))
    print(json.dumps({"path": str(output), "bytes": output.stat().st_size, "pdf_signature": output.read_bytes()[:5].decode()}))


if __name__ == "__main__":
    main()

import pandas as pd

from backend.core.config import DATA_DIR


def replay_events(start: int = 0, limit: int = 50):
    frame = pd.read_csv(DATA_DIR / "synthetic_ci_fixture.csv", parse_dates=["timestamp"]).sort_values("timestamp")
    rows = frame.iloc[start : start + limit]
    return [{**row, "timestamp": str(row["timestamp"]), "simulated": True, "risk_status": "manual_review_required"} for row in rows.to_dict("records")]

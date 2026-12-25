import argparse
import json

import pandas as pd

from backend.core.config import DATA_DIR, REPORT_DIR, SEED
from graph.temporal import validate_schema
from ml.benchmark import run_benchmark
from ml.fixture import write_fixture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["data", "validate", "train", "evaluate"])
    args = parser.parse_args()
    path = DATA_DIR / "synthetic_ci_fixture.csv"
    if args.command == "data":
        frame = write_fixture(path, SEED)
        print(
            json.dumps({"dataset": "synthetic_ci_fixture", "rows": len(frame), "path": str(path)})
        )
    else:
        if not path.exists():
            write_fixture(path, SEED)
        frame = pd.read_csv(path, parse_dates=["timestamp"])
        if args.command == "validate":
            validate_schema(frame)
            print(
                json.dumps(
                    {
                        "status": "valid",
                        "rows": len(frame),
                        "unknown": int((frame.label == -1).sum()),
                    }
                )
            )
        else:
            result = run_benchmark(frame, REPORT_DIR / "classical_benchmark.json")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

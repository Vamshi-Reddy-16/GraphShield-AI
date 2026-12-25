"""Deterministic, explicitly synthetic transaction fixture."""

from pathlib import Path

import numpy as np
import pandas as pd


def make_fixture(n=600, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2024-01-01", periods=n, freq="h")
    senders = np.array([f"acct-{i:03d}" for i in rng.integers(0, 60, n)])
    receivers = np.array([f"acct-{i:03d}" for i in rng.integers(60, 120, n)])
    amount = np.round(rng.lognormal(3.0, 0.8, n), 2)
    burst = (np.arange(n) % 37 < 3) & (amount > np.quantile(amount, 0.82))
    label = np.where(burst, 1, 0)
    unknown = np.arange(n) % 113 == 0
    label = label.astype(object)
    label[unknown] = -1
    return pd.DataFrame(
        {
            "transaction_id": [f"tx-{i:04d}" for i in range(n)],
            "timestamp": timestamps,
            "sender": senders,
            "receiver": receivers,
            "amount": amount,
            "channel": rng.choice(["card", "wire", "mobile"], n),
            "label": label,
            "synthetic": True,
        }
    )


def write_fixture(path: Path, seed=42):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = make_fixture(seed=seed)
    frame.to_csv(path, index=False)
    return frame

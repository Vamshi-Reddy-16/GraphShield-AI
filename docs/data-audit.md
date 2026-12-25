# Dataset audit

| Candidate | Publisher | Access/licensing status | Use in default pipeline |
|---|---|---|---|
| Elliptic Bitcoin | [PyG dataset docs](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.EllipticBitcoinDataset.html); Kaggle mirror | Download/redistribution terms must be checked at acquisition time | Not bundled |
| PaySim | Publicly circulated Kaggle copy; original paper | License and redistribution terms need direct confirmation | Not bundled |
| IBM AMLSim | [IBM-Labs/AMLSim](https://github.com/IBM-Labs/AMLSim) | Code is Apache-2.0; generated AML data has separate terms | Not bundled |
| IBM AML-Data | [IBM/AML-Data](https://github.com/IBM/AML-Data) | README states the actual data is CDLA-Sharing-1.0 | Not bundled |
| IEEE-CIS | [Kaggle competition](https://www.kaggle.com/c/ieee-fraud-detection/data) | Subject to competition rules; not redistributed | Not bundled |

This table is a screening record, not a license grant. The repository ships
only `synthetic_ci_fixture`, which is generated locally and contains no private
financial information. Real-data manifests must record publisher URL, version,
license, SHA-256, schema, temporal range, label semantics, missingness,
duplicates, graph counts, and unknown-label counts before use.

The authorized AMLSim sample used for local experiments is stored under
ignored `data/raw/amlsim/`, with checksum and provenance in
`datasets/manifests/amlsim_20k_cycle200.json`. It is independently published
synthetic simulation data. The exact audit is in
`reports/amlsim_data_audit.json`; it is not committed as raw data.


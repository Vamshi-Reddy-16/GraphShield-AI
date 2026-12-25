# GraphShield-AI: Research Platform Protocol

## Abstract

GraphShield-AI is a local research platform for studying fraud-risk ranking
with transaction features and temporal graph context. It intentionally
separates model outputs from analyst decisions and labels synthetic data as
synthetic.

## Method

The reproducible CI fixture contains 600 timestamped directed transactions,
with 594 known labels and 6 unknown labels. Known events are split chronologically
60/20/20. Historical graph features count only earlier sender/receiver events;
future edges are excluded from feature generation. Models are compared with
PR-AUC, fraud-class recall/precision, MCC, and latency rather than accuracy
alone.

## Results and limitations

Measured results are stored in `reports/classical_benchmark.json`. They are
only fixture results and must not be generalized to real financial crime. The
current implementation does not claim a GNN was trained, because PyTorch
Geometric is optional and must be separately verified. Real public datasets
remain opt-in because their access and redistribution terms differ.


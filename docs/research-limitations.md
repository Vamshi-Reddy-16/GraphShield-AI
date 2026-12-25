# Research limitations and evidence freeze

GraphShield-AI reports research indicators, not confirmed criminal conduct. The
AMLSim data is a generated virtual-world simulation. Elliptic is retained as a
local research-only dataset and its raw data, predictions, checkpoints, and
derived experiment artifacts are not redistributed by this repository.

## Evaluation boundaries

- AMLSim graph experiments are retrospective node-classification studies with a
  graph edge cutoff and disjoint masks. They are not operational future-fraud
  forecasts because the dataset does not provide defensible outcome-label
  timestamps.
- The snapshot SAGE+GRU study is retrospective temporal representation learning.
  It uses historical snapshots but does not establish future-label causality.
- Elliptic experiments use known labels only. The 157,205 unknown labels are not
  treated as licit. Its original feature semantics and historical availability
  are not proven operational.
- PR-AUC means `average_precision_score` throughout the registry. Values from
  incompatible datasets or split protocols are not directly comparable.

## Model interpretation

Permutation importance and graph neighborhoods describe model evidence or
statistical association. They do not establish causality. An anomaly is not
proof of fraud, and analyst review states are simulated local workflow records.

## Engineering boundaries

The local job manager is an in-process bounded executor. It is not a distributed
worker and does not claim exactly-once delivery. No production model artifact is
currently loaded by the API; research reports are explicitly not serving-capable.
Redis, Kafka, browser automation, and Docker runtime verification remain
optional capabilities until independently executed.

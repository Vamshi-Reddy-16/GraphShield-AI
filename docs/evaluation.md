# Evaluation protocol

The AMLSim GNN suite uses a transductive temporal snapshot: transaction edges
are restricted to events at or before the 60th-percentile training cutoff, and
node labels are split into disjoint, stratified train/validation/test masks.
This is not an inductive future-node benchmark. Validation PR-AUC selects the
best checkpoint; test metrics are read once after selection. Unknown labels in
the shipped fixture are excluded rather than relabelled.

The classical AMLSim benchmark uses the same fixed node masks and chooses score
thresholds on validation F1 only. Calibration is fit on validation outputs and
never on final test labels. `reports/` contains measured JSON artifacts for the
classical benchmark, GNN suite, calibration/anomaly suite, and data audit.


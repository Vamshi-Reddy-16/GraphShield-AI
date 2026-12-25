# Experimental protocol

The offline experiment uses a deterministic synthetic fixture solely for CI
and development. Events are sorted by timestamp and split 60/20/20 into train,
validation, and test partitions. Unknown labels are excluded from supervised
metrics, not converted to legitimate. Historical graph features are generated
from prior events only. Model choice must use validation PR-AUC or fraud recall;
test metrics are reported once after selection. Results in
`reports/classical_benchmark.json` are measured locally and are not claims about
real-world fraud detection performance.


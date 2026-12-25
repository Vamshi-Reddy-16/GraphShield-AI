# Model governance

Model lifecycle states are `candidate`, `validated`, `active`, `archived`, and
`rejected`. Promotion requires a recorded dataset checksum, split manifest,
validation PR-AUC, fraud recall at the chosen review capacity, calibration
diagnostics, and a human-readable limitation note. A model recommendation is
not an analyst decision. Rollback is the act of selecting a previous validated
artifact; no artifact is loaded implicitly when it is unavailable.


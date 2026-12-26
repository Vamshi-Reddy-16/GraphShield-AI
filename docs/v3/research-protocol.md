# v3 research protocol

V3 uses separate evidence tracks:

1. **Synthetic serving:** deterministic fixtures validate contracts and
   application integration.
2. **Synthetic research:** heterogeneous and link-prediction experiments
   validate implementation mechanics with known splits.
3. **AMLSim research:** historical simulation benchmarks retain their
   documented temporal and label limitations.
4. **Elliptic local research:** restricted artifacts remain local-only.

For link prediction, positive edges are split chronologically and negatives
are sampled non-edges. An unknown relationship is not treated as a confirmed
negative. For heterogeneous learning, entity types and relations are
explicitly synthetic and must not be inferred for AMLSim or Elliptic.

All model selection uses validation data. Final test labels are protected.
Metrics use average precision for the reported precision-recall summary.
Results include runtime and limitations, and are not operational future-fraud
claims when outcome timing is unavailable.

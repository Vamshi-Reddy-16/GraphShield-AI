# Technical interview guide

1. **Why PR-AUC?** Fraud prevalence is low; PR-AUC focuses on positive retrieval and is more informative than accuracy alone.
2. **What is message passing?** A node updates its representation from its own features and an aggregation of neighbor messages.
3. **How does GraphSAGE differ from GCN?** GraphSAGE learns an aggregation function that can be applied to unseen nodes; GCN uses normalized neighborhood propagation.
4. **What does attention add?** It learns edge-neighborhood weighting, but attention is not causal evidence.
5. **Why PNA?** PNA combines multiple aggregators and degree-scalers; it can capture different neighborhood statistics but costs more compute.
6. **What is temporal leakage?** Future edges, labels, or statistics entering a historical prediction pathway.
7. **Why preserve unknown labels?** Unknown is missing supervision, not a legitimate outcome.
8. **Transductive versus inductive?** Transductive methods may use the fixed graph structure; inductive methods must generalize to unseen nodes or graphs.
9. **Why calibrate?** A ranking score is not automatically a reliable probability; calibration aligns scores with observed frequencies.
10. **What does GNNExplainer show?** A local subgraph/feature mask that supports a model output, not a causal explanation.
11. **Why keep analyst decisions separate?** Model recommendations must not be recorded as human conclusions.
12. **How is class imbalance handled?** Training-only weighting/resampling and validation-selected thresholds; validation/test populations remain unchanged.
13. **What does the Elliptic unknown class mean?** The label is unavailable and is excluded from known-label supervised metrics.
14. **Why is AMLSim not bank telemetry?** It is a published simulation, useful for reproducible research but not evidence of production behavior.
15. **What does the temporal GRU experiment prove?** It measures retrospective temporal representation learning under the stated split; it does not prove future fraud prediction.
16. **How are model artifacts governed?** Only trusted configured files with checksums and compatible schemas may become serving-capable.
17. **Why not expose every research report as an API model?** Reports do not contain trusted loadable model artifacts or serving contracts.
18. **What is the local job manager?** A bounded in-process executor with idempotency and explicit lifecycle states; it is not a distributed worker.
19. **What is the main negative finding?** Degree-only Elliptic graph features were near prevalence and did not improve the benchmark.
20. **What remains unverified?** Browser E2E, Docker runtime, Redis/Kafka, and production-grade authentication unless their runtimes are executed.
21. **What is the ethical boundary?** Scores flag research indicators for review; they do not identify criminals or replace investigators.
22. **Why use validation thresholds?** Thresholds are selected before final test evaluation to protect test independence.
23. **What is a graph snapshot?** The graph induced by events observed up to a configured cutoff.
24. **Why report latency?** Review systems have analyst-capacity constraints; latency is part of deployment feasibility.
25. **What would you improve next?** Authorized timestamped labels, calibrated serving artifacts, browser/container verification, and graph-group-aware uncertainty.

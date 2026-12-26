# v4 evaluation protocol

## Retrieval

The permitted project-document corpus is evaluated with a fixed 50-question
development partition and a 50-question evaluation partition. Lexical, LSA
semantic, graph, and reciprocal-rank-fused retrieval are measured with Recall@1,
Recall@3, Recall@5, MRR, citation precision, mean latency, and p95 latency.
Answerability is assessed independently from ranking using query-term coverage,
retrieval score, and permitted corpus membership. Unsupported questions must
abstain rather than receive a generated answer.

The report records the provider and limitations. LSA is not described as a
transformer embedding model. The earlier v3 measurements remain historical and
are not overwritten by this run.

## Continuous evaluation

The v4 replay uses synthetic events with event timestamps and outcome labels that
become available one day later. Scores are produced for every event, but outcome
metrics include only labels available by the replay cutoff. The fixture contains
both classes and records champion and challenger predictions independently.

Metrics include average precision, thresholded precision and recall, Brier score,
label counts, disagreement, processing time, and failed-event count. The
challenger is shadow-only and cannot replace the champion automatically.

## Dataset governance

Public experiments use permitted synthetic fixtures and project documentation.
Restricted Elliptic data and derived local artifacts are not included in this
evaluation package.

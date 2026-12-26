# Graph RAG evaluation

`research/evaluate_graphrag.py` runs 100 documented questions: 50
development questions and 50 held-out evaluation questions. It compares
lexical, LSA semantic, graph-neighborhood and fused retrieval. The report
records Recall@1/3/5, MRR, citation precision, latency and abstention.

The current LSA provider is a reproducible baseline. The held-out unanswerable
queries demonstrate an unresolved limitation: retrieval can return generic
documents even when a question is unsupported, so abstention requires better
evidence-threshold calibration. This is preserved as a negative finding.

# Retrieval and Graph RAG

The v3 offline retrieval stack uses two explicit paths:

- TF-IDF lexical retrieval over permitted project documents.
- A local latent-semantic vector index using TF-IDF plus truncated SVD,
  persisted with a version and source metadata.

The default index reports `sklearn_tfidf_truncated_svd` and does not claim to
be MiniLM. The optional `sentence-transformers` dependency is installable, but
the `all-MiniLM-L6-v2` weights were not acquired in the current environment
because Hugging Face DNS was unavailable. Therefore no MiniLM result is
reported.

Graph RAG applies reciprocal-rank fusion to lexical and latent-semantic
results, then adds bounded knowledge-graph neighborhoods and source citations.
It abstains when no supported evidence is returned.

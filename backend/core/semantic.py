"""Versioned offline latent-semantic vector retrieval.

This is a reproducible local vector index, not a downloaded foundation model.
It uses TF-IDF followed by truncated SVD (LSA) and records that distinction in
every response. A sentence-transformers provider can be added later only when
its weights and license are available locally.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from backend.core.config import DATA_DIR
from backend.core.knowledge import KnowledgeDocument, _load_documents

INDEX_DIR = DATA_DIR / "knowledge_index"
METADATA = INDEX_DIR / "metadata.json"
VECTORIZER = INDEX_DIR / "vectorizer.json"
EMBEDDINGS = INDEX_DIR / "embeddings.npy"
_CACHE: tuple[dict, np.ndarray] | None = None


def _chunks() -> tuple[KnowledgeDocument, ...]:
    chunks: list[KnowledgeDocument] = []
    for document in _load_documents():
        for offset in range(0, len(document.text), 900):
            text = document.text[offset : offset + 900]
            index = offset // 900
            chunks.append(KnowledgeDocument(f"{document.document_id}:chunk-{index}", document.title, text, document.source, document.access))
    return tuple(chunks)


def build_index() -> dict:
    global _CACHE
    documents = _chunks()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    matrix = vectorizer.fit_transform([document.text for document in documents])
    dimensions = max(1, min(64, matrix.shape[1] - 1, matrix.shape[0] - 1))
    reducer = TruncatedSVD(n_components=dimensions, random_state=42)
    embeddings = normalize(reducer.fit_transform(matrix)).astype("float32")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS, embeddings)
    metadata = {
        "index_version": "lsa-docs-v1",
        "embedding_provider": "sklearn_tfidf_truncated_svd",
        "embedding_model_revision": "scikit-learn-1.x-random-state-42",
        "dimensions": int(embeddings.shape[1]),
        "documents": [{"document_id": document.document_id, "source": document.source, "access": document.access, "chunk_sha256": hashlib.sha256(document.text.encode()).hexdigest()} for document in documents],
        "external_weights": False,
        "limitations": "Latent semantic baseline; no sentence-transformers weights were acquired in this environment.",
    }
    METADATA.write_text(json.dumps(metadata, indent=2))
    VECTORIZER.write_text(json.dumps({"vocabulary": {str(key): int(value) for key, value in vectorizer.vocabulary_.items()}, "idf": vectorizer.idf_.tolist()}))
    _CACHE = (metadata, embeddings)
    return metadata


def _ensure() -> tuple[dict, np.ndarray]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    if not METADATA.exists() or not EMBEDDINGS.exists():
        build_index()
    _CACHE = (json.loads(METADATA.read_text()), np.load(EMBEDDINGS))
    return _CACHE


def search(query: str, limit: int = 5) -> dict:
    if not query.strip() or len(query) > 500:
        raise ValueError("query must contain 1-500 characters")
    started = time.perf_counter()
    metadata, embeddings = _ensure()
    documents = _chunks()
    # Refit on the permitted corpus for the query projection. This is small,
    # deterministic and avoids unsafe pickle deserialization of vectorizers.
    corpus = [document.text for document in documents]
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    matrix = tfidf.fit_transform(corpus)
    reducer = TruncatedSVD(n_components=embeddings.shape[1], random_state=42)
    reducer.fit(matrix)
    query_embedding = normalize(reducer.transform(tfidf.transform([query]))).astype("float32")[0]
    scores = embeddings @ query_embedding
    order = np.argsort(-scores)[:limit]
    results = [{"document_id": documents[i].document_id, "title": documents[i].title, "score": float(scores[i]), "source": documents[i].source, "access": documents[i].access} for i in order]
    return {"query": query, "retrieval": "latent_semantic_vector", "index_version": metadata["index_version"], "embedding_model": metadata["embedding_provider"], "dimensions": metadata["dimensions"], "latency_ms": (time.perf_counter() - started) * 1000, "results": results, "limitations": metadata["limitations"]}


def health() -> dict:
    metadata, embeddings = _ensure()
    return {"available": True, "index_version": metadata["index_version"], "embedding_provider": metadata["embedding_provider"], "dimensions": int(embeddings.shape[1]), "documents": len(metadata["documents"]), "external_weights": metadata["external_weights"], "limitations": metadata["limitations"]}

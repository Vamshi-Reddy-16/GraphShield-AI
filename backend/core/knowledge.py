"""Small, provenance-aware knowledge graph and hybrid retrieval engine.

The v3 assistant indexes only repository documentation and synthetic registry
facts. It is deliberately deterministic: no external model or network call is
required, and every result carries a source reference.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.core.config import ROOT


@dataclass(frozen=True)
class KnowledgeDocument:
    document_id: str
    title: str
    text: str
    source: str
    access: str = "public"


_DOCUMENTS: tuple[KnowledgeDocument, ...] | None = None
_VECTOR: TfidfVectorizer | None = None
_MATRIX = None
_GRAPH: nx.MultiDiGraph | None = None


def _load_documents() -> tuple[KnowledgeDocument, ...]:
    paths = [ROOT / "README.md", ROOT / "docs" / "research-limitations.md"]
    paths.extend(sorted((ROOT / "docs").glob("*.md")))
    documents: list[KnowledgeDocument] = []
    seen: set[Path] = set()
    for path in paths:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        documents.append(KnowledgeDocument(path.stem, path.stem.replace("-", " "), text, str(path.relative_to(ROOT))))
    return tuple(documents)


def _build_graph(documents: tuple[KnowledgeDocument, ...]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_node("dataset:synthetic_ci_fixture", kind="Dataset", access="synthetic")
    graph.add_node("model:synthetic-graphsage-v1", kind="Model", access="public")
    graph.add_node("model:synthetic-pna-v1", kind="Model", access="public")
    graph.add_edge("model:synthetic-graphsage-v1", "dataset:synthetic_ci_fixture", relation="EVALUATED_ON")
    graph.add_edge("model:synthetic-pna-v1", "dataset:synthetic_ci_fixture", relation="EVALUATED_ON")
    for document in documents:
        node_id = f"document:{document.document_id}"
        graph.add_node(node_id, kind="Document", title=document.title, source=document.source, access=document.access)
        if "dataset" in document.text.lower():
            graph.add_edge(node_id, "dataset:synthetic_ci_fixture", relation="DESCRIBES")
        if "graphsage" in document.text.lower():
            graph.add_edge(node_id, "model:synthetic-graphsage-v1", relation="DOCUMENTS")
        if "pna" in document.text.lower():
            graph.add_edge(node_id, "model:synthetic-pna-v1", relation="DOCUMENTS")
    return graph


def _ensure() -> None:
    global _DOCUMENTS, _VECTOR, _MATRIX, _GRAPH
    if _DOCUMENTS is not None:
        return
    _DOCUMENTS = _load_documents()
    _VECTOR = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    _MATRIX = _VECTOR.fit_transform([d.text for d in _DOCUMENTS])
    _GRAPH = _build_graph(_DOCUMENTS)


def search(query: str, *, limit: int = 5) -> dict:
    if not query.strip() or len(query) > 500:
        raise ValueError("query must contain 1-500 characters")
    _ensure()
    assert _VECTOR is not None and _MATRIX is not None and _DOCUMENTS is not None
    started = time.perf_counter()
    scores = (_MATRIX @ _VECTOR.transform([query]).T).toarray().ravel()
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:limit]
    results = []
    for index, score in ranked:
        document = _DOCUMENTS[index]
        snippet = re.sub(r"\s+", " ", document.text).strip()[:420]
        results.append({"document_id": document.document_id, "title": document.title, "score": float(score), "snippet": snippet, "source": document.source, "access": document.access})
    return {"query": query, "retrieval": "tfidf_lexical", "index_version": "v3-docs-1", "latency_ms": (time.perf_counter() - started) * 1000, "results": results}


def graph_neighborhood(node_id: str, limit: int = 20) -> dict:
    _ensure()
    assert _GRAPH is not None
    if node_id not in _GRAPH:
        return {"node_id": node_id, "nodes": [], "edges": [], "bounded": True}
    nodes = list(nx.single_source_shortest_path_length(_GRAPH.to_undirected(), node_id, cutoff=2))[:limit]
    node_set = set(nodes)
    edges = [{"source": u, "target": v, "relation": data.get("relation")} for u, v, data in _GRAPH.edges(data=True) if u in node_set and v in node_set]
    return {"node_id": node_id, "nodes": [{"id": n, **_GRAPH.nodes[n]} for n in nodes], "edges": edges, "bounded": True, "limit": limit}


def query(question: str, *, limit: int = 5) -> dict:
    results = search(question, limit=limit)
    graph_hits = []
    for item in results["results"]:
        graph_hits.append(graph_neighborhood(f"document:{item['document_id']}", limit=10))
    if not results["results"] or results["results"][0]["score"] <= 0:
        return {"assistant": "local_graph_rag", "answer": "Insufficient grounded evidence was retrieved for this question.", "abstained": True, "citations": [], "retrieval": results, "graph_context": []}
    citations = [{"source": item["source"], "document_id": item["document_id"]} for item in results["results"][:3]]
    answer = f"The retrieved project evidence most closely matches {results['results'][0]['title']}. Review the cited source before drawing a conclusion; model scores are research indicators, not proof of wrongdoing."
    return {"assistant": "local_graph_rag", "answer": answer, "abstained": False, "citations": citations, "retrieval": results, "graph_context": graph_hits}


def health() -> dict:
    _ensure()
    assert _DOCUMENTS is not None and _GRAPH is not None
    return {"available": True, "documents": len(_DOCUMENTS), "knowledge_nodes": _GRAPH.number_of_nodes(), "knowledge_edges": _GRAPH.number_of_edges(), "index_version": "v3-docs-1", "external_provider": False}

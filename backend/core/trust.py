"""Evidence sufficiency and citation validation for deterministic Graph RAG."""

from __future__ import annotations

import re

from backend.core.knowledge import _load_documents

IGNORED_QUERY_TERMS = {"graphshield", "iteration", "question", "please", "what", "which", "does", "about", "project"}


def _terms(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z][a-z0-9_-]{2,}", text.lower()) if token not in IGNORED_QUERY_TERMS}


def assess(question: str, results: list[dict]) -> dict:
    corpus_terms = _terms(" ".join(document.text for document in _load_documents()))
    query_terms = _terms(question)
    overlap = sorted(query_terms & corpus_terms)
    top_score = max((float(item.get("score", 0)) for item in results), default=0.0)
    # A single generic word can occur in many project documents without
    # supporting the question as a whole.  Require meaningful query coverage
    # while retaining support for concise one-term questions.
    query_coverage = len(overlap) / max(len(query_terms), 1)
    sufficient = bool(overlap) and top_score >= 0.05 and query_coverage >= 0.5 and bool(results)
    reason = "supported_terms_and_retrieval_score" if sufficient else "insufficient_corpus_support"
    return {"answerable": sufficient, "reason": reason, "query_terms": sorted(query_terms), "matched_terms": overlap, "query_coverage": query_coverage, "top_score": top_score}


def validate_citations(citations: list[dict]) -> dict:
    documents = {document.document_id: document for document in _load_documents()}
    valid = []
    invalid = []
    for citation in citations:
        source = citation.get("source", "")
        document_id = citation.get("document_id", "")
        if source and document_id.split(":", 1)[0] in documents:
            valid.append(citation)
        else:
            invalid.append(citation)
    return {"valid": not invalid and bool(valid), "valid_count": len(valid), "invalid_count": len(invalid), "valid_citations": valid, "invalid_citations": invalid}

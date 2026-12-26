"""Bounded PDF generation for synthetic investigation and research reports."""

from __future__ import annotations

import json
from io import BytesIO


def _document(title: str, sections: list[tuple[str, str]]) -> bytes:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:  # pragma: no cover - optional report dependency
        raise RuntimeError("PDF reports unavailable; install the pdf optional extra") from exc
    stream = BytesIO()
    document = SimpleDocTemplate(stream, pagesize=letter, title=title)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for heading, content in sections:
        story.extend([Paragraph(heading, styles["Heading2"]), Paragraph(content.replace("&", "&amp;"), styles["BodyText"]), Spacer(1, 8)])
    document.build(story)
    return stream.getvalue()


def investigation(case: dict, events: list[dict]) -> bytes:
    evidence = json.dumps(case.get("evidence", {}), sort_keys=True)[:4000]
    return _document("GraphShield-AI Synthetic Investigation Dossier", [
        ("Case", f"{case.get('case_id')} · {case.get('title')} · status {case.get('status')} · priority {case.get('priority')}"),
        ("Dataset and scope", f"Dataset: {case.get('dataset_id')}. This dossier is limited to permitted synthetic research data and does not establish wrongdoing."),
        ("Model evidence", evidence),
        ("Review history", json.dumps(events, sort_keys=True)[:4000]),
        ("Limitations", "Model scores and explanations are research indicators. Human review remains independent, and restricted Elliptic material is not included."),
    ])


def research(reports: dict[str, dict]) -> bytes:
    sections = [("Methodology", "GraphShield-AI v3 reports bounded synthetic research, historical AMLSim research, and restricted local Elliptic research separately."), ("Measured evidence", json.dumps(reports, sort_keys=True)[:7000]), ("Ethical limitations", "No real accounts or transactions are connected. Predictions are not proof of criminal conduct. Dataset restrictions govern artifact publication.")]
    return _document("GraphShield-AI v3 Research Report", sections)

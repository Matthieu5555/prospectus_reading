"""Logic agent - non-LLM aggregation of exploration findings.

Thin async wrapper around domain/logic.py. Derives extraction strategies
(ISIN, fee, cross-references) from exploration discoveries and the
knowledge graph. No LLM calls.
"""

from __future__ import annotations

from fundreader.domain.logic import aggregate_document_logic
from fundreader.pydantic_models.exploration_models import (
    DocumentSkeleton,
    ExplorationNotes,
)
from fundreader.pydantic_models.logic_models import DocumentLogic
from fundreader.core.document_knowledge import DocumentKnowledge


async def compute_document_logic(
    exploration_notes: list[ExplorationNotes],
    knowledge: DocumentKnowledge,
    skeleton: DocumentSkeleton | None = None,
) -> DocumentLogic:
    """Aggregate exploration findings into document-level extraction logic.

    Non-LLM agent: delegates entirely to :func:`aggregate_document_logic`.

    Args:
        exploration_notes: Findings from all explorer agents.
        knowledge: Accumulated document knowledge graph.
        skeleton: Optional document skeleton (for appendix map).

    Returns:
        DocumentLogic with ISIN/fee strategies, cross-refs, and observations.
    """
    return aggregate_document_logic(exploration_notes, knowledge, skeleton)

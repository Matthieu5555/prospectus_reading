"""Critic agent -- LLM verification of extracted data against source text.

A second LLM pass that catches hallucinations and typos.  The critic re-reads
the same pages the reader saw and checks every extracted value against the
original text, flagging mismatches, wrong page references, and invented
numbers.  It also assigns per-field confidence scores so downstream code
knows which values to trust and which need human review.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field

from fundreader.agents.types import AgentConfig, AgentResources
from fundreader.pydantic_models.critic_models import (
    CriticResult as _PydanticCriticResult,
)
from fundreader.prompts.critic_prompt import CRITIC_SYSTEM_PROMPT, build_critic_prompt

logger = logging.getLogger(__name__)

# Confidence string -> numeric score mapping
_CONFIDENCE_SCORES: dict[str, float] = {
    "high": 1.0,
    "medium": 0.7,
    "low": 0.3,
    "not_found": 0.0,
}

_FALLBACK_CONFIDENCE = 0.5


# ---------------------------------------------------------------------------
# Agent-level result dataclass (required by task specification)
# ---------------------------------------------------------------------------

@dataclass
class CriticResult:
    """Lightweight result from critic verification.

    Attributes:
        corrections: Mapping of field_name -> corrected value for wrong extractions.
        critical_errors: Errors that must be fixed before the data is usable.
        confidence_scores: Per-field confidence as a float (0.0 to 1.0).
        summary: Human-readable verification summary.
    """

    corrections: dict = field(default_factory=dict)
    critical_errors: list[str] = field(default_factory=list)
    confidence_scores: dict[str, float] = field(default_factory=dict)
    summary: str = ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pydantic_to_critic_result(pydantic_result: _PydanticCriticResult) -> CriticResult:
    """Convert the pydantic CriticResult from the LLM into our dataclass."""
    corrections: dict = {}
    confidence_scores: dict[str, float] = {}

    for v in pydantic_result.verifications:
        confidence_scores[v.field_name] = _CONFIDENCE_SCORES.get(
            v.confidence, _FALLBACK_CONFIDENCE
        )
        if v.correction is not None:
            corrections[v.field_name] = v.correction

    # Build a readable summary
    total = len(pydantic_result.verifications)
    high = sum(1 for v in pydantic_result.verifications if v.confidence == "high")
    n_corrections = len(corrections)
    summary = (
        f"Verified {total} fields: {high} high-confidence, "
        f"{n_corrections} corrections, "
        f"overall confidence {pydantic_result.overall_confidence:.2f}"
    )

    return CriticResult(
        corrections=corrections,
        critical_errors=list(pydantic_result.critical_errors),
        confidence_scores=confidence_scores,
        summary=summary,
    )


def _apply_corrections(entity_data: dict, critic_result: CriticResult) -> dict:
    """Apply critic corrections to entity data (deep copy, non-mutating)."""
    corrected = copy.deepcopy(entity_data)
    for field_name, corrected_value in critic_result.corrections.items():
        if field_name in corrected:
            corrected[field_name] = corrected_value
    return corrected


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def verify_extraction(
    entity_data: dict,
    source_text: str,
    parsed_tables: list | None,
    resources: AgentResources,
    config: AgentConfig,
) -> tuple[dict, CriticResult]:
    """Verify extracted data against source text using an LLM critic.

    Sends the extraction data and source text to the LLM for verification,
    parses the response into corrections and confidence scores, applies
    corrections, and returns the corrected data alongside the critic result.

    Args:
        entity_data: Extracted fields for a single entity (dict with values).
        source_text: Source document text the extraction was based on.
        parsed_tables: Optional list of parsed tables for ground-truth lookup.
        resources: Shared pipeline resources (LLM client, cost tracker, etc.).
        config: Agent configuration (model selection, etc.).

    Returns:
        Tuple of (corrected_entity_data, CriticResult).
    """
    # Determine entity metadata from the data itself
    entity_type = entity_data.get("entity_type", "subfund")
    entity_name = entity_data.get("name", "Unknown")
    if isinstance(entity_name, dict):
        # Handle provenance-wrapped values
        entity_name = entity_name.get("value", "Unknown")

    # Convert parsed_tables list to dict if needed (prompt builder expects dict)
    tables_dict: dict | None = None
    if parsed_tables:
        tables_dict = {}
        for table in parsed_tables:
            if hasattr(table, "table_type"):
                tables_dict[table.table_type] = table
            elif isinstance(table, dict) and "table_type" in table:
                tables_dict[table["table_type"]] = table

    # Build the prompt
    extracted_json = json.dumps(entity_data, indent=2, default=str)
    user_prompt = build_critic_prompt(
        entity_type=entity_type,
        entity_name=entity_name,
        extracted_data_json=extracted_json,
        source_text=source_text,
        parsed_tables=tables_dict,
    )

    try:
        async with resources.semaphore:
            pydantic_result = await resources.llm.complete_structured(
                system_prompt=CRITIC_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=config.critic_model,
                response_model=_PydanticCriticResult,
                agent="critic",
            )

        critic_result = _pydantic_to_critic_result(pydantic_result)

    except Exception as e:
        logger.warning("Critic verification failed: %s", e)
        critic_result = CriticResult(
            corrections={},
            critical_errors=[f"Critic error: {e}"],
            confidence_scores={},
            summary=f"Critic failed: {e}",
        )

    corrected_data = _apply_corrections(entity_data, critic_result)
    return corrected_data, critic_result

"""Umbrella extractor agent -- extracts umbrella-level fields from the prospectus.

LLM agent that reads umbrella-specific pages to extract entity information and
umbrella-level constraints that apply to all sub-funds, using a two-pass strategy
that first reads bounded intro/outro pages for entities and then targets
TOC-guided sections for constraints.
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

from fundreader.core.value_helpers import is_not_found as _is_not_found, get_raw_value as _get_raw_value
from fundreader.prompts.reader_prompt import (
    UMBRELLA_EXTRACTOR_PROMPT,
    UMBRELLA_CONSTRAINT_PROMPT,
)

if TYPE_CHECKING:
    from fundreader.agents.types import AgentConfig, AgentResources
    from fundreader.core.pdf_reader import PDFReader
    from fundreader.pydantic_models.exploration_models import DocumentSkeleton
    from fundreader.pydantic_models.planning_models import PlannerOutput
    from fundreader.state import ScannedTable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Umbrella page selection
# ---------------------------------------------------------------------------

# Max pages for entity extraction (intro + outro)
_ENTITY_INTRO_PAGES = 10
_ENTITY_OUTRO_PAGES = 10

# Constraint section patterns for TOC matching
_CONSTRAINT_TOC_PATTERNS = [
    "investment restriction",
    "investment powers",
    "general investment",
    "risk management",
    "derivative",
    "financial derivative",
    "use of derivatives",
    "leverage",
    "borrowing",
    "securities lending",
]


def _select_entity_pages(page_count: int) -> list[int]:
    """Select intro + outro pages for entity extraction.

    Returns a bounded set of pages that contain umbrella entity info
    (title page, management company, depositary, auditor, etc.).
    These are always near the start and end of the document.
    """
    intro_end = min(_ENTITY_INTRO_PAGES, page_count)
    intro = list(range(1, intro_end + 1))

    outro_start = max(page_count - _ENTITY_OUTRO_PAGES + 1, intro_end + 1)
    outro = list(range(outro_start, page_count + 1))

    return intro + outro


def _select_constraint_pages_from_skeleton(
    skeleton: DocumentSkeleton,
    page_count: int,
) -> list[int]:
    """Find constraint-related pages using the document skeleton (TOC).

    Matches section titles against known constraint patterns and returns
    the page ranges for those sections.
    """
    pages: set[int] = set()
    for section in skeleton.sections:
        title_lower = section.title.lower()
        for pattern in _CONSTRAINT_TOC_PATTERNS:
            if pattern in title_lower:
                # Include this section's page range
                start_page = section.page
                end_page = section.end_page if hasattr(section, "end_page") and section.end_page else start_page + 5
                end_page = min(end_page, page_count)
                pages.update(range(start_page, end_page + 1))
                break
    return sorted(pages)


# ---------------------------------------------------------------------------
# Page reading helpers
# ---------------------------------------------------------------------------

def _read_page_blocks(pdf: PDFReader, pages: list[int]) -> str:
    """Read pages in contiguous blocks for efficiency.

    Groups consecutive pages and reads them as ranges to minimise
    PDF reader calls.
    """
    if not pages:
        return ""

    sorted_pages = sorted(pages)
    blocks: list[tuple[int, int]] = []
    start = sorted_pages[0]
    end = sorted_pages[0]

    for page in sorted_pages[1:]:
        if page == end + 1:
            end = page
        else:
            blocks.append((start, end))
            start = page
            end = page
    blocks.append((start, end))

    texts = []
    for block_start, block_end in blocks:
        text = pdf.read_pages(block_start, block_end)
        texts.append(text)

    return "\n\n".join(texts)


# ---------------------------------------------------------------------------
# Constraint field descriptions (inline to keep this module self-contained)
# ---------------------------------------------------------------------------

_CONSTRAINT_FIELD_DESCRIPTIONS: dict[str, str] = {
    "investment_restrictions": "Binding limits on what the fund may invest in (concentration, asset type, sector)",
    "leverage_policy": "Maximum leverage expressed as % of NAV or via VaR methodology",
    "derivatives_usage": "Rules on use of financial derivative instruments (hedging, EPM, speculative)",
    "borrowing_limit": "Maximum temporary borrowing as % of NAV",
}

_CONSTRAINT_FIELDS = list(_CONSTRAINT_FIELD_DESCRIPTIONS.keys())


# ---------------------------------------------------------------------------
# Public agent function
# ---------------------------------------------------------------------------

async def extract_umbrella(
    pdf: PDFReader,
    skeleton: DocumentSkeleton | None,
    plan: PlannerOutput,
    scanned_tables: list[ScannedTable],
    resources: AgentResources,
    config: AgentConfig,
) -> dict:
    """Extract umbrella-level fields from the prospectus.

    Two-pass approach:
      Pass 1 -- Entity info (name, depositary, management company, etc.)
                from bounded intro + outro pages.
      Pass 2 -- Constraints (investment restrictions, leverage, derivatives)
                from TOC-guided sections or the plan's umbrella_pages.

    Args:
        pdf: PDF reader for the current document.
        skeleton: Document skeleton (TOC) if available.
        plan: Planner output with umbrella_pages and umbrella_name.
        scanned_tables: Pre-scanned tables (unused here but kept for signature consistency).
        resources: Shared agent resources (LLM client, cost tracker, etc.).
        config: Agent configuration (model selection, etc.).

    Returns:
        Dict of umbrella fields, each in provenance format::

            {"name": {"value": "...", "source_page": N, ...}, ...}
    """
    page_count = pdf.page_count
    model = config.smart_model  # Umbrella is high-impact, use smart model

    # =================================================================
    # Pass 1: Entity information (always bounded, never overflows)
    # =================================================================
    entity_pages = _select_entity_pages(page_count)
    logger.info("Umbrella pass 1: entity info from %d pages", len(entity_pages))

    entity_text = _read_page_blocks(pdf, entity_pages)
    logger.debug("Entity text length: %d chars", len(entity_text))

    try:
        async with resources.semaphore:
            entity_response = await resources.llm.complete(
                system_prompt=UMBRELLA_EXTRACTOR_PROMPT,
                user_prompt=f"Extract umbrella information from:\n\n{entity_text}",
                model=model,
                agent="umbrella_extractor",
            )
        umbrella_data: dict[str, Any] = entity_response.content
    except Exception as exc:
        logger.error("Umbrella entity extraction failed: %s", exc)
        # Fallback: return at least the umbrella name from the plan
        umbrella_data = {
            "name": {
                "value": plan.umbrella_name,
                "source_page": None,
                "source_quote": None,
                "rationale": "Umbrella name from plan (entity extraction failed)",
                "confidence": 1.0,
            }
        }

    # =================================================================
    # Pass 2: Umbrella-level constraints
    # =================================================================
    constraint_pages: list[int] = []

    # Prefer TOC-guided pages from skeleton
    if skeleton:
        constraint_pages = _select_constraint_pages_from_skeleton(skeleton, page_count)

    # Fall back to planner's umbrella_pages (minus entity pages already read)
    if not constraint_pages and plan.umbrella_pages:
        entity_set = set(entity_pages)
        constraint_pages = [p for p in plan.umbrella_pages if p not in entity_set]

    if constraint_pages:
        logger.info(
            "Umbrella pass 2: constraints from %d pages", len(constraint_pages),
        )
        constraint_text = _read_page_blocks(pdf, constraint_pages)

        if constraint_text.strip():
            fields_desc = "\n".join(
                f"- {field}: {_CONSTRAINT_FIELD_DESCRIPTIONS[field]}"
                for field in _CONSTRAINT_FIELDS
            )

            try:
                async with resources.semaphore:
                    constraint_response = await resources.llm.complete(
                        system_prompt=UMBRELLA_CONSTRAINT_PROMPT.format(
                            fields_desc=fields_desc,
                        ),
                        user_prompt=(
                            "Extract umbrella-level constraints from:\n\n"
                            + constraint_text
                        ),
                        model=model,
                        agent="umbrella_constraints",
                    )
                constraint_data: dict[str, Any] = constraint_response.content

                # Merge: only fill fields that are missing or NOT_FOUND
                for field_name, value in constraint_data.items():
                    existing = umbrella_data.get(field_name)
                    if not existing or _is_not_found(existing):
                        umbrella_data[field_name] = value

            except Exception as exc:
                logger.warning("Umbrella constraint extraction failed: %s", exc)
    else:
        logger.info("Umbrella pass 2: no constraint pages identified, skipping")

    # =================================================================
    # Ensure name is always present
    # =================================================================
    existing_name = umbrella_data.get("name")
    name_val = _get_raw_value(existing_name)
    if not name_val or name_val == "NOT_FOUND":
        umbrella_data["name"] = {
            "value": plan.umbrella_name,
            "source_page": None,
            "source_quote": None,
            "rationale": "Umbrella name from plan (fallback)",
            "confidence": 1.0,
        }

    return umbrella_data



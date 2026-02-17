"""Fund extractor agent -- extracts per-fund data from the prospectus.

LLM agent that reads a single fund's dedicated pages to extract fund-level
fields and share class data, with support for critic-driven re-extraction
when the verification pass flags issues.
"""

from __future__ import annotations

import json
import logging
from typing import Any, TYPE_CHECKING

from fundreader.agents.types import FundExtractionResult
from fundreader.core.value_helpers import is_not_found as _is_not_found, get_raw_value as _get_raw_value
from fundreader.prompts.reader_prompt import (
    SUBFUND_EXTRACTOR_PROMPT,
    SHARE_CLASS_EXTRACTOR_PROMPT,
    GLEANING_FUND_PROMPT,
    GLEANING_SHARE_CLASS_PROMPT,
    ISIN_EXTRACTION_PROMPT,
    FEE_EXTRACTION_PROMPT,
    CONSTRAINT_EXTRACTION_PROMPT,
)

if TYPE_CHECKING:
    from fundreader.agents.types import AgentConfig, AgentResources
    from fundreader.core.pdf_reader import PDFReader
    from fundreader.state import ScannedTable

logger = logging.getLogger(__name__)

# Constraint fields that qualify for gleaning / search passes
_CONSTRAINT_FIELDS = [
    "investment_restrictions",
    "leverage_policy",
    "derivatives_usage",
]

_CONSTRAINT_FIELD_DESCRIPTIONS: dict[str, str] = {
    "investment_restrictions": "Binding limits on what the fund may invest in",
    "leverage_policy": "Maximum leverage expressed as % of NAV or via VaR",
    "derivatives_usage": "Rules on use of financial derivative instruments",
}


# ---------------------------------------------------------------------------
# Public agent function
# ---------------------------------------------------------------------------

async def extract_fund(
    fund_name: str,
    recipe: Any,
    pdf: PDFReader,
    scanned_tables: list[ScannedTable],
    resources: AgentResources,
    config: AgentConfig,
    critic_feedback: str | None = None,
    extraction_context: str | None = None,
) -> FundExtractionResult:
    """Extract all data for a single fund.

    Performs up to four steps:
      1. Extract fund-level fields (investment restrictions, leverage, etc.)
      2. Extract share classes (ISINs, fees, currencies, etc.)
      3. Gleaning passes for missed constraints / share classes (optional)
      4. Table-assisted enrichment from scanned broadcast tables

    When *critic_feedback* is provided, the feedback is injected into the
    LLM prompts so the model can correct flagged issues.

    Args:
        fund_name: Canonical name of the fund to extract.
        recipe: A FundExtractionTask (or similar) with ``dedicated_pages``,
            ``isin_lookup``, ``fee_lookup``, etc.
        pdf: PDF reader for the current document.
        scanned_tables: Pre-scanned tables from table scan phase.
        resources: Shared agent resources (LLM client, cost tracker, etc.).
        config: Agent configuration (model selection, gleaning passes, etc.).
        critic_feedback: Optional textual feedback from the critic agent
            describing issues found in a previous extraction attempt.

    Returns:
        FundExtractionResult with fund_data, share_classes, and pages_read.
    """
    model = config.reader_model
    llm = resources.llm

    # Resolve pages from recipe
    dedicated_pages: list[int] = getattr(recipe, "dedicated_pages", []) or []

    if not dedicated_pages:
        logger.warning("[%s] No dedicated pages, returning minimal result", fund_name)
        return FundExtractionResult(
            fund_name=fund_name,
            fund_data={
                "name": {
                    "value": fund_name,
                    "source_page": None,
                    "source_quote": None,
                    "rationale": "Fund name from recipe (no dedicated pages)",
                    "confidence": 1.0,
                },
            },
            share_classes=[],
            pages_read=[],
        )

    # Read the fund's dedicated pages
    pages_text = pdf.read_pages(dedicated_pages[0], dedicated_pages[-1])

    # -----------------------------------------------------------------
    # Step 1: Extract fund-level fields
    # -----------------------------------------------------------------
    fund_data = await _extract_subfund(
        fund_name=fund_name,
        pages_text=pages_text,
        llm=llm,
        semaphore=resources.semaphore,
        model=model,
        gleaning_passes=config.gleaning_passes,
        critic_feedback=critic_feedback,
        extraction_context=extraction_context,
    )

    # -----------------------------------------------------------------
    # Step 2: Extract share classes
    # -----------------------------------------------------------------
    share_classes = await _extract_share_classes(
        fund_name=fund_name,
        pages_text=pages_text,
        llm=llm,
        semaphore=resources.semaphore,
        model=model,
        gleaning_passes=config.gleaning_passes,
        critic_feedback=critic_feedback,
        extraction_context=extraction_context,
    )

    # -----------------------------------------------------------------
    # Step 3: Table-assisted enrichment from scanned tables
    # -----------------------------------------------------------------
    _enrich_from_scanned_tables(
        fund_name=fund_name,
        fund_data=fund_data,
        share_classes=share_classes,
        recipe=recipe,
        scanned_tables=scanned_tables,
    )

    return FundExtractionResult(
        fund_name=fund_name,
        fund_data=fund_data,
        share_classes=share_classes,
        pages_read=dedicated_pages,
    )


# ---------------------------------------------------------------------------
# Internal extraction helpers
# ---------------------------------------------------------------------------

async def _extract_subfund(
    fund_name: str,
    pages_text: str,
    llm: Any,
    semaphore: Any,
    model: str,
    gleaning_passes: int = 1,
    critic_feedback: str | None = None,
    extraction_context: str | None = None,
) -> dict[str, Any]:
    """Extract fund-level fields with optional gleaning.

    If critic_feedback is provided, it is appended to the user prompt so
    the LLM can address previously flagged issues.
    If extraction_context is provided (from recipe + umbrella), it is
    injected before the page text to give the LLM hints about where
    to find specific fields.
    """
    system_prompt = SUBFUND_EXTRACTOR_PROMPT.format(fund_name=fund_name)

    user_prompt = f'Extract information for "{fund_name}" from:\n\n'
    if extraction_context:
        user_prompt += f"## Extraction Hints\n{extraction_context}\n\n"
    user_prompt += pages_text

    if critic_feedback:
        user_prompt += (
            f"\n\n## Critic Feedback (address these issues)\n{critic_feedback}"
        )

    async with semaphore:
        response = await llm.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            agent="fund_extractor",
        )

    result: dict[str, Any] = response.content

    # Ensure name is set with provenance format
    existing_name = result.get("name")
    if not isinstance(existing_name, dict) or "value" not in existing_name:
        result["name"] = {
            "value": fund_name,
            "source_page": None,
            "source_quote": None,
            "rationale": "Fund name from extraction task",
            "confidence": 1.0,
        }

    # Gleaning passes for constraints
    for _pass_num in range(2, gleaning_passes + 1):
        missing_constraints = [
            f for f in _CONSTRAINT_FIELDS if _is_not_found(result.get(f))
        ]
        if not missing_constraints:
            break  # All constraints found

        prev_extraction = json.dumps(
            {field: _get_raw_value(result.get(field)) for field in _CONSTRAINT_FIELDS},
            indent=2,
        )

        gleaning_prompt = GLEANING_FUND_PROMPT.format(
            previous_extraction=prev_extraction,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(result)},
            {"role": "user", "content": gleaning_prompt},
        ]

        async with semaphore:
            gleaning_response = await llm.complete_with_history(
                messages=messages,
                model=model,
                agent="fund_gleaning",
            )

        additions = gleaning_response.content.get("additions", {})
        if not additions:
            break

        for field, value in additions.items():
            if field in _CONSTRAINT_FIELDS and _is_not_found(result.get(field)):
                if not _is_not_found(value):
                    result[field] = value

    return result


async def _extract_share_classes(
    fund_name: str,
    pages_text: str,
    llm: Any,
    semaphore: Any,
    model: str,
    gleaning_passes: int = 1,
    critic_feedback: str | None = None,
    extraction_context: str | None = None,
) -> list[dict[str, Any]]:
    """Extract share classes with optional gleaning.

    If critic_feedback is provided, it is appended to the user prompt so
    the LLM can address previously flagged issues.
    """
    system_prompt = SHARE_CLASS_EXTRACTOR_PROMPT.format(fund_name=fund_name)

    user_prompt = f'Extract share classes for "{fund_name}" from:\n\n'
    if extraction_context:
        user_prompt += f"## Extraction Hints\n{extraction_context}\n\n"
    user_prompt += pages_text

    if critic_feedback:
        user_prompt += (
            f"\n\n## Critic Feedback (address these issues)\n{critic_feedback}"
        )

    async with semaphore:
        response = await llm.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            agent="fund_extractor",
        )

    result: dict[str, Any] = response.content
    share_classes: list[dict[str, Any]] = result.get("share_classes", [])

    # Gleaning passes -- find missed share classes
    for _pass_num in range(2, gleaning_passes + 1):
        if not share_classes:
            break

        prev_names = [
            _get_raw_value(sc.get("name")) or "Unknown"
            for sc in share_classes
        ]
        prev_extraction = json.dumps(
            {"extracted_names": prev_names, "count": len(share_classes)},
            indent=2,
        )

        gleaning_prompt = GLEANING_SHARE_CLASS_PROMPT.format(
            previous_extraction=prev_extraction,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(result)},
            {"role": "user", "content": gleaning_prompt},
        ]

        async with semaphore:
            gleaning_response = await llm.complete_with_history(
                messages=messages,
                model=model,
                agent="fund_gleaning",
            )

        additional = gleaning_response.content.get("additional_share_classes", [])
        if not additional:
            break

        # Merge new share classes (avoid duplicates by name)
        existing_names = {
            (_get_raw_value(sc.get("name")) or "").lower()
            for sc in share_classes
        }
        for sc in additional:
            name_lower = (_get_raw_value(sc.get("name")) or "").lower()
            if name_lower and name_lower not in existing_names:
                share_classes.append(sc)
                existing_names.add(name_lower)

    return share_classes


# ---------------------------------------------------------------------------
# Table enrichment
# ---------------------------------------------------------------------------

def _enrich_from_scanned_tables(
    fund_name: str,
    fund_data: dict[str, Any],
    share_classes: list[dict[str, Any]],
    recipe: Any,
    scanned_tables: list[ScannedTable],
) -> None:
    """Enrich share class data with pre-scanned broadcast tables.

    Looks up ISINs and fees from scanned tables using the recipe's
    lookup instructions (isin_lookup, fee_lookup).
    """
    if not scanned_tables or not share_classes:
        return

    # Build page->table index for fast lookup
    table_by_page: dict[int, list[ScannedTable]] = {}
    for t in scanned_tables:
        table_by_page.setdefault(t.page, []).append(t)

    # ISIN lookup
    isin_lookup = getattr(recipe, "isin_lookup", None)
    if isin_lookup and getattr(isin_lookup, "table_pages", None):
        _lookup_field_from_tables(
            share_classes=share_classes,
            table_by_page=table_by_page,
            lookup_pages=isin_lookup.table_pages,
            field_name="isin",
            target_columns=["ISIN", "Isin", "ISIN Code"],
        )

    # Fee lookup
    fee_lookup = getattr(recipe, "fee_lookup", None)
    if fee_lookup and getattr(fee_lookup, "table_pages", None):
        for fee_field, fee_cols in [
            ("management_fee", ["Management Fee", "Mgmt Fee", "Annual Fee", "TER"]),
            ("entry_fee", ["Entry Fee", "Subscription Fee", "Max Entry"]),
            ("exit_fee", ["Exit Fee", "Redemption Fee", "Max Exit"]),
            ("ongoing_charges", ["Ongoing Charges", "TER", "OCF"]),
            ("performance_fee", ["Performance Fee", "Perf Fee"]),
        ]:
            _lookup_field_from_tables(
                share_classes=share_classes,
                table_by_page=table_by_page,
                lookup_pages=fee_lookup.table_pages,
                field_name=fee_field,
                target_columns=fee_cols,
            )


def _lookup_field_from_tables(
    share_classes: list[dict[str, Any]],
    table_by_page: dict[int, list[ScannedTable]],
    lookup_pages: list[int],
    field_name: str,
    target_columns: list[str],
) -> None:
    """Look up a field value for each share class from scanned tables.

    Matches share class names against table rows and fills in NOT_FOUND fields.
    """
    # Collect all rows from matching pages
    all_rows: list[dict[str, str]] = []
    source_page: int | None = None
    for page in lookup_pages:
        for table in table_by_page.get(page, []):
            all_rows.extend(table.rows)
            if source_page is None:
                source_page = page

    if not all_rows:
        return

    for sc in share_classes:
        if not _is_not_found(sc.get(field_name)):
            continue  # Already has a value

        sc_name = (_get_raw_value(sc.get("name")) or "").lower()
        if not sc_name:
            continue

        # Try to find a matching row
        for row in all_rows:
            # Try common name columns
            for name_col in ["Share Class", "Class", "Name", "Fund"]:
                row_name = (row.get(name_col) or "").lower()
                if row_name and (sc_name in row_name or row_name in sc_name):
                    # Found a match -- look for target column
                    for col in target_columns:
                        if col in row and row[col]:
                            sc[field_name] = {
                                "value": row[col],
                                "source_page": source_page,
                                "source_quote": None,
                                "rationale": f"From table lookup (column: {col})",
                                "confidence": 0.95,
                                "source_type": "table",
                            }
                            break
                    break  # Stop after first name-column match



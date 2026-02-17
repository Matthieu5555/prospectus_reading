"""Document logic aggregation -- pure strategy derivation from exploration.

Determines how to extract ISINs, fees, and other fields based on what
exploration discovered about the document's structure. No LLM calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.core.document_knowledge import DocumentKnowledge, FindingType
    from fundreader.pydantic_models.exploration_models import ExplorationNotes
    from fundreader.pydantic_models.logic_models import (
        DocumentLogic,
        ISINStrategy,
        FeeStrategy,
        CrossReferenceResolution,
    )
    from fundreader.pydantic_models.exploration_models import DocumentSkeleton


def aggregate_document_logic(
    exploration_notes: list[ExplorationNotes],
    knowledge: DocumentKnowledge,
    skeleton: DocumentSkeleton | None = None,
) -> DocumentLogic:
    """Aggregate exploration findings into a DocumentLogic structure.

    Pure function. No LLM call. Derives extraction strategies from
    exploration discoveries and knowledge graph state.

    Args:
        exploration_notes: Findings from all explorer agents.
        knowledge: Accumulated document knowledge.
        skeleton: Document structure (for appendix map).

    Returns:
        DocumentLogic with ISIN/fee strategies, cross-refs, and observations.
    """
    from fundreader.pydantic_models.logic_models import DocumentLogic
    from fundreader.domain.page_selection import compute_table_pages

    if not exploration_notes:
        return _create_default_logic()

    table_pages = compute_table_pages(exploration_notes)
    isin_pages = table_pages.get("isin_table", [])
    fee_pages = table_pages.get("fee_table", [])

    isin_strategy = determine_isin_strategy(isin_pages, knowledge)
    fee_strategy = determine_fee_strategy(fee_pages, knowledge)
    cross_refs = aggregate_cross_refs(exploration_notes)

    appendix_map: dict[str, tuple[int, int]] = {}
    if skeleton and hasattr(skeleton, "appendix_map"):
        for name, pages in skeleton.appendix_map.items():
            if isinstance(pages, (list, tuple)) and len(pages) >= 2:
                appendix_map[name] = (pages[0], pages[-1])

    observations = build_observations(
        isin_strategy, fee_strategy, isin_pages, fee_pages, knowledge
    )

    return DocumentLogic(
        isin_strategy=isin_strategy,
        fee_strategy=fee_strategy,
        resolved_cross_references=cross_refs,
        appendix_map=appendix_map,
        section_boundaries={},
        observations=observations,
    )


def determine_isin_strategy(
    isin_pages: list[int],
    knowledge: DocumentKnowledge,
) -> ISINStrategy:
    """Determine ISIN extraction strategy from exploration findings.

    Priority: external > consolidated_table > per_fund_inline.

    Args:
        isin_pages: Pages where ISIN tables were found.
        knowledge: Document knowledge with external references.

    Returns:
        ISINStrategy indicating where and how to find ISINs.
    """
    from fundreader.pydantic_models.logic_models import ISINStrategy

    ext_ref = knowledge.get_external_ref_for_field("isin")
    if ext_ref:
        return ISINStrategy(
            location="external",
            external_doc=ext_ref.external_doc,
            table_pages=None,
            lookup_column=None,
            value_column="ISIN",
        )

    if isin_pages:
        lookup_col = find_lookup_column("isin", knowledge)
        return ISINStrategy(
            location="consolidated_table",
            table_pages=isin_pages,
            lookup_column=lookup_col,
            value_column="ISIN",
        )

    return ISINStrategy(
        location="per_fund_inline",
        table_pages=None,
        lookup_column=None,
        value_column="ISIN",
    )


def determine_fee_strategy(
    fee_pages: list[int],
    knowledge: DocumentKnowledge,
) -> FeeStrategy:
    """Determine fee extraction strategy from exploration findings.

    Priority: external > consolidated_table > per_fund_inline.

    Args:
        fee_pages: Pages where fee tables were found.
        knowledge: Document knowledge with external references.

    Returns:
        FeeStrategy indicating where and how to find fees.
    """
    from fundreader.pydantic_models.logic_models import FeeStrategy

    ext_ref = knowledge.get_external_ref_for_field("fee")
    if ext_ref:
        return FeeStrategy(
            location="external",
            external_doc=ext_ref.external_doc,
            table_pages=None,
            lookup_column=None,
            fee_columns={},
        )

    if fee_pages:
        lookup_col = find_lookup_column("fee", knowledge)
        return FeeStrategy(
            location="consolidated_table",
            table_pages=fee_pages,
            lookup_column=lookup_col,
            fee_columns={},
        )

    return FeeStrategy(
        location="per_fund_inline",
        table_pages=None,
        lookup_column=None,
        fee_columns={},
    )


def find_lookup_column(
    field_name: str,
    knowledge: DocumentKnowledge,
) -> str | None:
    """Find the best lookup column for a table from knowledge findings.

    Searches table location findings for a column that can identify
    fund/share class rows. Tries common column names in priority order.

    Args:
        field_name: Field to find lookup column for (e.g. "isin", "fee").
        knowledge: Document knowledge with table findings.

    Returns:
        Column name (e.g. "Fund Name") or None if not found.
    """
    from fundreader.core.document_knowledge import FindingType

    table_findings = [
        f
        for f in knowledge.get_findings_by_type(FindingType.TABLE_LOCATION)
        if f.field_name == field_name
    ]
    for finding in table_findings:
        cols = finding.metadata.get("columns", [])
        for candidate in ["Fund Name", "Sub-Fund", "Share Class", "Class", "Name"]:
            if candidate in cols:
                return candidate
    return None


def aggregate_cross_refs(
    exploration_notes: list[ExplorationNotes],
) -> list[CrossReferenceResolution]:
    """Aggregate cross-reference resolutions from all exploration notes.

    Handles defensive cases where LLM returns list instead of single int
    for target_page.

    Args:
        exploration_notes: All exploration agent outputs.

    Returns:
        Deduplicated list of resolved cross-references.
    """
    from fundreader.pydantic_models.logic_models import CrossReferenceResolution

    cross_refs: list[CrossReferenceResolution] = []

    for notes in exploration_notes:
        for xref in notes.cross_references or []:
            if xref.target_page:
                if isinstance(xref.target_page, list):
                    target_pages = [p for p in xref.target_page if isinstance(p, int)]
                else:
                    target_pages = [xref.target_page]

                if target_pages:
                    cross_refs.append(
                        CrossReferenceResolution(
                            reference_text=xref.text,
                            target_pages=target_pages,
                            field_hint=xref.field_hint,
                            source_page=xref.source_page,
                        )
                    )

    return cross_refs


def build_observations(
    isin_strategy: ISINStrategy,
    fee_strategy: FeeStrategy,
    isin_pages: list[int],
    fee_pages: list[int],
    knowledge: DocumentKnowledge,
) -> list[str]:
    """Build human-readable observations about document structure.

    Args:
        isin_strategy: Determined ISIN strategy.
        fee_strategy: Determined fee strategy.
        isin_pages: Pages with ISIN tables.
        fee_pages: Pages with fee tables.
        knowledge: Document knowledge for external ref details.

    Returns:
        List of observation strings for logging and audit.
    """
    obs: list[str] = []

    if isin_strategy.location == "external":
        ext_ref = knowledge.get_external_ref_for_field("isin")
        doc = ext_ref.external_doc if ext_ref else "external document"
        obs.append(f"ISINs are documented in {doc}, not in this prospectus")
    elif isin_strategy.location == "consolidated_table":
        obs.append(f"ISIN table found on pages {isin_pages}")
    else:
        obs.append("ISINs appear inline within fund sections")

    if fee_strategy.location == "external":
        ext_ref = knowledge.get_external_ref_for_field("fee")
        doc = ext_ref.external_doc if ext_ref else "external document"
        obs.append(f"Fees are documented in {doc}")
    elif fee_strategy.location == "consolidated_table":
        obs.append(f"Fee table found on pages {fee_pages}")
    else:
        obs.append("Fees appear inline within fund sections")

    external_count = len(knowledge.external_refs)
    if external_count > 0:
        external_fields = [ref.field_name for ref in knowledge.external_refs]
        obs.append(f"External references: {', '.join(set(external_fields))}")

    obs.append("Logic derived from exploration (no LLM call)")
    return obs


def _create_default_logic() -> DocumentLogic:
    """Create default logic when no exploration notes are available."""
    from fundreader.pydantic_models.logic_models import (
        DocumentLogic,
        ISINStrategy,
        FeeStrategy,
    )

    return DocumentLogic(
        isin_strategy=ISINStrategy(
            location="per_fund_inline",
            table_pages=None,
            lookup_column=None,
            value_column="ISIN",
        ),
        fee_strategy=FeeStrategy(
            location="per_fund_inline",
            table_pages=None,
            lookup_column=None,
            fee_columns={},
        ),
        observations=["Default logic used - no exploration notes available"],
    )

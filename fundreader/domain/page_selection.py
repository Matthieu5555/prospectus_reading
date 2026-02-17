"""Pure functions for page selection and plan enrichment.

Computes which PDF pages belong to which fund, validates umbrella page
assignments, and enriches planner output with computed page ranges and
table lookups. All functions are pure with no LLM calls or side effects.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from fundreader.core.config import ExtractionConfig
from fundreader.core.fund_names import FundNameMapping, strip_umbrella_prefix
from fundreader.pydantic_models.exploration_models import (
    DocumentSkeleton,
    ExplorationNotes,
)
from fundreader.pydantic_models.planning_models import (
    FundExtractionTask,
    PageLookup,
    PlannerOutput,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. compress_exploration_notes
# ---------------------------------------------------------------------------

def compress_exploration_notes(exploration_notes: list[ExplorationNotes]) -> str:
    """Compress exploration notes to fit within LLM context limits.

    The full JSON dump of many exploration notes for a large document can
    exceed LLM context limits. This function produces a compact summary that
    preserves the information the planner needs (fund names, page assignments,
    table locations) while dropping verbose fields (full observations,
    descriptions, cross-reference text).

    Args:
        exploration_notes: All exploration notes from Phase 1.

    Returns:
        Compact JSON string suitable for the planner prompt.
    """
    compressed: list[dict] = []
    for note in exploration_notes:
        entry: dict = {
            "page_start": note.page_start,
            "page_end": note.page_end,
        }

        if note.toc_pages:
            entry["toc_pages"] = note.toc_pages
        if note.umbrella_info_pages:
            entry["umbrella_info_pages"] = note.umbrella_info_pages

        # Funds: keep name, page, has_dedicated_section (small payload)
        if note.funds_mentioned:
            entry["funds_mentioned"] = [
                {
                    "name": f.name,
                    "page": f.page,
                    "has_dedicated_section": f.has_dedicated_section,
                }
                for f in note.funds_mentioned
            ]

        # Tables: keep structure info, drop notes
        if note.tables:
            entry["tables"] = [
                {
                    "table_type": t.table_type,
                    "page_start": t.page_start,
                    "page_end": t.page_end,
                    "columns": t.columns[:5] if t.columns else [],
                    "has_fund_name_column": t.has_fund_name_column,
                }
                for t in note.tables
            ]

        # Cross-references: only keep internal refs with target pages
        internal_refs = [
            {
                "source_page": cr.source_page,
                "target_page": cr.target_page,
                "field_hint": cr.field_hint,
            }
            for cr in note.cross_references
            if not cr.is_external and cr.target_page
        ]
        if internal_refs:
            entry["cross_references"] = internal_refs

        # Page index: compress to one-line-per-page summary
        if note.page_index:
            entry["page_index"] = [
                {
                    "page": p.page,
                    "type": p.content_type,
                    **({"fund": p.fund_name} if p.fund_name else {}),
                }
                for p in note.page_index
            ]

        compressed.append(entry)

    return json.dumps(compressed, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 2. normalize_plan_fund_names
# ---------------------------------------------------------------------------

def normalize_plan_fund_names(
    plan: PlannerOutput,
    name_mapping: FundNameMapping,
) -> PlannerOutput:
    """Normalize fund names in the plan using pre-computed deduplication.

    The LLM planner may return names that are duplicates or variants.
    This function normalizes them to canonical forms and updates the plan
    in place.

    Args:
        plan: The planner output to normalize.
        name_mapping: Pre-computed name deduplication mapping.

    Returns:
        The same plan object with normalized fund names.
    """
    # Normalize fund_names list
    seen_canonical: set[str] = set()
    normalized_names: list[str] = []
    for name in plan.fund_names:
        canonical = name_mapping.name_to_canonical.get(name, name)
        if canonical not in seen_canonical:
            seen_canonical.add(canonical)
            normalized_names.append(canonical)

    # Normalize fund_tasks
    seen_task_names: set[str] = set()
    normalized_tasks: list[FundExtractionTask] = []
    for task in plan.fund_tasks:
        canonical = name_mapping.name_to_canonical.get(task.fund_name, task.fund_name)
        if canonical not in seen_task_names:
            seen_task_names.add(canonical)
            normalized_tasks.append(
                FundExtractionTask(
                    fund_name=canonical,
                    dedicated_pages=task.dedicated_pages,
                    isin_lookup=task.isin_lookup,
                    fee_lookup=task.fee_lookup,
                    share_class_lookup=task.share_class_lookup,
                )
            )

    # Update plan
    plan.fund_names = normalized_names
    plan.fund_tasks = normalized_tasks
    plan.total_funds = len(normalized_names)
    plan.fund_name_variants = name_mapping.name_to_canonical

    # Add observation about deduplication
    if name_mapping.duplicates_found > 0:
        plan.observations.append(
            f"Deduplicated {name_mapping.duplicates_found} duplicate fund name variants"
        )

    return plan


# ---------------------------------------------------------------------------
# 3. compute_page_ranges
# ---------------------------------------------------------------------------

def compute_page_ranges(
    exploration_notes: list[ExplorationNotes],
    total_pages: int,
    skeleton: DocumentSkeleton | None = None,
    default_section_size: int = ExtractionConfig.UMBRELLA_MIN_GAP,
) -> dict[str, list[int]]:
    """Compute page ranges for funds using skeleton as primary source.

    Strategy (in order of preference):
    1. TOC skeleton -- section boundaries from document structure (most reliable)
    2. Explorer page_index -- pages tagged with fund_name (filtered to first block)
    3. funds_mentioned -- infer ranges from first mention of each fund

    Args:
        exploration_notes: All exploration notes.
        total_pages: Total pages in document.
        skeleton: DocumentSkeleton with TOC-derived section boundaries.
        default_section_size: Default pages per fund if range cannot be inferred.

    Returns:
        Dict mapping fund name to list of page numbers.
    """
    page_ranges: dict[str, list[int]] = {}

    # Strategy 1: Use skeleton (TOC-based) -- most reliable
    if skeleton and skeleton.sections:
        page_ranges = compute_ranges_from_skeleton(skeleton)
        if page_ranges:
            return page_ranges

    # Strategy 2: Use page_index from explorers (with first-contiguous-block filter)
    page_ranges = compute_ranges_from_page_index(exploration_notes)
    if page_ranges:
        return page_ranges

    # Strategy 3: Fall back to funds_mentioned (legacy heuristic)
    page_ranges = compute_ranges_from_funds_mentioned(
        exploration_notes, total_pages, default_section_size
    )
    return page_ranges


# ---------------------------------------------------------------------------
# 4. compute_ranges_from_skeleton
# ---------------------------------------------------------------------------

def compute_ranges_from_skeleton(
    skeleton: DocumentSkeleton,
) -> dict[str, list[int]]:
    """Extract fund page ranges from TOC skeleton.

    Uses section boundaries defined in the document's table of contents.
    This is the most reliable source since it comes from the document itself.

    Both exact names and umbrella-prefix-stripped normalized names are stored
    to help with matching variant fund names downstream.

    Args:
        skeleton: DocumentSkeleton with TOC section boundaries.

    Returns:
        Dict mapping fund name (exact and normalized) to list of page numbers.
    """
    page_ranges: dict[str, list[int]] = {}

    for section in skeleton.sections:
        if section.section_type == "fund_section" and section.fund_name:
            fund_name = section.fund_name
            pages = list(range(section.page_start, section.page_end + 1))

            # Store with exact name
            page_ranges[fund_name] = pages

            # Also store with normalized name (helps match variant names)
            normalized = strip_umbrella_prefix(fund_name)
            if normalized != fund_name:
                page_ranges[normalized] = pages

    return page_ranges


# ---------------------------------------------------------------------------
# 5. compute_ranges_from_page_index
# ---------------------------------------------------------------------------

def compute_ranges_from_page_index(
    exploration_notes: list[ExplorationNotes],
) -> dict[str, list[int]]:
    """Extract fund page ranges from explorer page_index entries.

    Collects pages tagged with ``fund_name``, then filters to the first
    contiguous block to exclude appendix mentions that are not part of the
    fund's dedicated section.

    Args:
        exploration_notes: All exploration notes.

    Returns:
        Dict mapping fund name to list of page numbers.
    """
    page_ranges: dict[str, list[int]] = {}

    for note in exploration_notes:
        for entry in note.page_index:
            if entry.fund_name:
                fund_name = entry.fund_name
                if fund_name not in page_ranges:
                    page_ranges[fund_name] = []
                if entry.page not in page_ranges[fund_name]:
                    page_ranges[fund_name].append(entry.page)

    # Filter to first contiguous block for each fund
    for fund_name in page_ranges:
        sorted_pages = sorted(page_ranges[fund_name])
        page_ranges[fund_name] = get_first_contiguous_block(sorted_pages)

    return page_ranges


# ---------------------------------------------------------------------------
# 6. compute_ranges_from_funds_mentioned
# ---------------------------------------------------------------------------

def compute_ranges_from_funds_mentioned(
    exploration_notes: list[ExplorationNotes],
    total_pages: int,
    default_section_size: int,
) -> dict[str, list[int]]:
    """Infer page ranges from funds_mentioned entries.

    Uses the first mention of each fund (where ``has_dedicated_section`` is
    True) and infers the section extends until the next fund starts.  This is
    the last-resort fallback.

    Args:
        exploration_notes: All exploration notes.
        total_pages: Total pages in document.
        default_section_size: Default section size when no next fund exists.

    Returns:
        Dict mapping fund name to list of page numbers.
    """
    page_ranges: dict[str, list[int]] = {}
    funds: list[tuple[str, int]] = []

    for note in exploration_notes:
        for fund in note.funds_mentioned:
            if fund.has_dedicated_section:
                funds.append((fund.name, fund.page))

    if not funds:
        return {}

    funds.sort(key=lambda x: x[1])

    for i, (name, start_page) in enumerate(funds):
        if i + 1 < len(funds):
            next_start = funds[i + 1][1]
            end_page = max(start_page, next_start - 1)
        else:
            end_page = min(start_page + default_section_size - 1, total_pages)

        # Limit section size to avoid reading too many pages
        end_page = min(end_page, start_page + 5)  # Max 6 pages per fund

        page_ranges[name] = list(range(start_page, end_page + 1))

    return page_ranges


# ---------------------------------------------------------------------------
# 7. get_first_contiguous_block
# ---------------------------------------------------------------------------

def get_first_contiguous_block(pages: list[int]) -> list[int]:
    """Extract the first contiguous block of pages.

    Given ``[5, 6, 75, 76, 77]``, returns ``[5, 6]``.  This filters out
    appendix mentions that are not part of the fund's dedicated section.

    Args:
        pages: Sorted list of page numbers.

    Returns:
        The first contiguous sub-sequence of *pages*.
    """
    if not pages:
        return []

    result = [pages[0]]
    for i in range(1, len(pages)):
        if pages[i] == pages[i - 1] + 1:
            result.append(pages[i])
        else:
            break
    return result


# ---------------------------------------------------------------------------
# 8. compute_table_pages
# ---------------------------------------------------------------------------

def compute_table_pages(
    exploration_notes: list[ExplorationNotes],
) -> dict[str, list[int]]:
    """Extract table page locations from page_index.

    Scans all exploration notes for page_index entries whose content_type is
    one of ``fee_table``, ``isin_table``, or ``share_class_table`` and groups
    the page numbers by type.

    Args:
        exploration_notes: All exploration notes.

    Returns:
        Dict mapping table type to sorted list of pages, e.g.
        ``{"fee_table": [52, 53], "isin_table": [200, 201]}``.
    """
    table_pages: dict[str, list[int]] = {}

    for note in exploration_notes:
        for entry in note.page_index:
            if entry.content_type in ("fee_table", "isin_table", "share_class_table"):
                table_type = entry.content_type
                if table_type not in table_pages:
                    table_pages[table_type] = []
                if entry.page not in table_pages[table_type]:
                    table_pages[table_type].append(entry.page)

    for table_type in table_pages:
        table_pages[table_type].sort()

    return table_pages


# ---------------------------------------------------------------------------
# 9. compute_umbrella_pages
# ---------------------------------------------------------------------------

def compute_umbrella_pages(
    plan_umbrella_pages: list[int],
    exploration_notes: list[ExplorationNotes],
    total_pages: int,
) -> list[int]:
    """Compute validated umbrella pages from exploration data.

    Strategy:
    1. **Validate planner pages** -- reject if excessive (> MAX_UMBRELLA_PAGES),
       if they cover nearly all pages, or if their span exceeds 80% of the
       document.
    2. If planner pages are valid and reasonable, use them.
    3. Collect ``umbrella_info_pages`` and ``general_info`` page_index entries
       from explorers as fallback.
    4. If nothing found, fall back to heuristic: first N + last M pages.

    Args:
        plan_umbrella_pages: Pages from LLM planner (may be wrong).
        exploration_notes: Exploration notes with umbrella_info_pages.
        total_pages: Total pages in document.

    Returns:
        Validated list of umbrella pages, capped at MAX_UMBRELLA_PAGES.
    """
    max_pages = ExtractionConfig.MAX_UMBRELLA_PAGES
    intro_pages = ExtractionConfig.UMBRELLA_INTRO_PAGES
    end_pages = ExtractionConfig.UMBRELLA_END_PAGES

    # Validate planner pages first
    planner_pages = plan_umbrella_pages or []
    planner_page_count = len(planner_pages)

    # Reject excessive planner output
    if planner_page_count > max_pages:
        logger.warning(
            "Planner returned %d umbrella pages (> %d), "
            "rejecting and using heuristic.",
            planner_page_count,
            max_pages,
        )
        planner_pages = []
        planner_page_count = 0

    # Reject if planner returned nearly ALL pages
    if planner_page_count > 0 and planner_page_count >= total_pages * 0.9:
        logger.warning(
            "Planner returned %d/%d pages (%.0f%% of document), "
            "rejecting as likely planner bug.",
            planner_page_count,
            total_pages,
            planner_page_count / total_pages * 100,
        )
        planner_pages = []
        planner_page_count = 0

    # Check for large span
    if planner_page_count > 0:
        span = planner_pages[-1] - planner_pages[0] + 1
        if span > total_pages * 0.8:
            logger.warning(
                "Planner umbrella pages span %d pages "
                "(80%%+ of %d-page document), rejecting as likely planner bug.",
                span,
                total_pages,
            )
            planner_pages = []
            planner_page_count = 0

    # If planner pages are valid and reasonable, use them
    if 0 < planner_page_count <= max_pages:
        return sorted(planner_pages)

    # Collect umbrella_info_pages from all exploration notes
    collected_pages: set[int] = set()
    for note in exploration_notes:
        collected_pages.update(note.umbrella_info_pages)

    # Also collect pages with "general_info" content type from page_index
    for note in exploration_notes:
        for entry in note.page_index:
            if entry.content_type == "general_info":
                collected_pages.add(entry.page)

    if collected_pages:
        result = sorted(collected_pages)
        if len(result) > max_pages:
            logger.info(
                "Exploration found %d umbrella pages, truncating to %d",
                len(result),
                max_pages,
            )
            return result[:intro_pages] + result[-(max_pages - intro_pages):]
        return result

    # Fallback heuristic: first N pages + last M pages
    logger.info(
        "No valid umbrella pages from planner or exploration, "
        "using heuristic (first %d + last %d)",
        intro_pages,
        end_pages,
    )
    fallback: list[int] = []

    # First few pages (legal structure, UCITS status)
    fallback.extend(range(1, min(intro_pages + 1, total_pages + 1)))

    # Last pages (service providers, management company often in appendices)
    end_start = max(total_pages - end_pages + 1, intro_pages + 1)
    if end_start <= total_pages:
        fallback.extend(range(end_start, total_pages + 1))

    return sorted(set(fallback))


# ---------------------------------------------------------------------------
# 10. enrich_plan_with_pages
# ---------------------------------------------------------------------------

def enrich_plan_with_pages(
    plan: PlannerOutput,
    exploration_notes: list[ExplorationNotes],
    total_pages: int,
    skeleton: DocumentSkeleton | None = None,
) -> PlannerOutput:
    """Enrich planner output with computed page ranges and lookup info.

    Uses skeleton (TOC) as primary source, with fallbacks:
    1. Skeleton sections -- TOC-derived fund section boundaries (most reliable)
    2. Explorer page_index -- pages tagged with fund_name
    3. funds_mentioned -- infer ranges from first mention

    The function also validates umbrella pages and attaches table lookup
    instructions (fee, ISIN, share class) to each fund task.

    Args:
        plan: The planner output to enrich.
        exploration_notes: Exploration notes with page_index.
        total_pages: Total pages in document.
        skeleton: DocumentSkeleton with TOC section boundaries.

    Returns:
        Enriched planner output (mutated in place and returned).
    """
    # Validate and compute umbrella pages
    plan.umbrella_pages = compute_umbrella_pages(
        plan.umbrella_pages,
        exploration_notes,
        total_pages,
    )

    # Compute page ranges -- skeleton is primary source, page_index is fallback
    page_ranges = compute_page_ranges(exploration_notes, total_pages, skeleton)

    # Compute table pages from page_index
    table_pages = compute_table_pages(exploration_notes)

    # Enrich fund tasks
    for task in plan.fund_tasks:
        # ALWAYS use computed page ranges if available (more reliable than LLM guesses)
        pages = lookup_fund_pages(task.fund_name, page_ranges)
        if pages:
            task.dedicated_pages = pages

        # Add fee lookup if missing and we have fee_table pages
        if not task.fee_lookup and "fee_table" in table_pages:
            task.fee_lookup = PageLookup(
                table_pages=table_pages["fee_table"],
                lookup_column="Fund Name",
                lookup_value=task.fund_name,
            )

        # Add ISIN lookup if missing and we have isin_table pages
        if not task.isin_lookup and "isin_table" in table_pages:
            task.isin_lookup = PageLookup(
                table_pages=table_pages["isin_table"],
                lookup_column="Fund Name",
                lookup_value=task.fund_name,
            )

        # Add share class lookup if missing and we have share_class_table pages
        if not task.share_class_lookup and "share_class_table" in table_pages:
            task.share_class_lookup = PageLookup(
                table_pages=table_pages["share_class_table"],
                lookup_column="Fund Name",
                lookup_value=task.fund_name,
            )

    return plan


# ---------------------------------------------------------------------------
# 11. lookup_fund_pages
# ---------------------------------------------------------------------------

def lookup_fund_pages(
    fund_name: str,
    page_ranges: dict[str, list[int]],
) -> list[int] | None:
    """Look up fund pages, trying both exact and normalized names.

    First attempts an exact match against *page_ranges*. If that fails,
    strips the umbrella prefix from *fund_name* and tries a normalized
    lookup (handles ``"JPM - Fund X"`` vs ``"Fund X"``).

    Args:
        fund_name: The fund name to look up.
        page_ranges: Dict mapping fund names to page lists.

    Returns:
        List of page numbers if found, ``None`` otherwise.
    """
    # Try exact match
    if fund_name in page_ranges:
        return page_ranges[fund_name]

    # Try normalized name
    normalized = strip_umbrella_prefix(fund_name)
    if normalized in page_ranges:
        return page_ranges[normalized]

    return None


# ---------------------------------------------------------------------------
# Cross-reference page expansion
# ---------------------------------------------------------------------------

_MAX_XREF_PAGES = 6  # Cap extra pages to avoid context bloat


def expand_pages_with_cross_refs(
    dedicated_pages: list[int],
    exploration_notes: list[ExplorationNotes],
    fund_name: str | None = None,
) -> list[int]:
    """Add cross-referenced target pages that originate from within dedicated_pages.

    When the explorer detects "See Section 3.2" on page 55 and resolves it
    to page 15, this function adds page 15 to the fund's reading list
    (if page 55 is in dedicated_pages).

    Args:
        dedicated_pages: Current page list for the fund.
        exploration_notes: All exploration notes (with resolved cross-refs).
        fund_name: Optional fund name (currently unused, reserved for
            fund-specific filtering in future).

    Returns:
        Expanded sorted page list, or the original if no cross-refs match.
    """
    page_set = set(dedicated_pages)
    xref_pages: set[int] = set()

    for notes in exploration_notes:
        for xref in getattr(notes, "cross_references", []):
            # Skip external references and unresolved ones
            if getattr(xref, "is_external", False) or getattr(xref, "target_page", None) is None:
                continue
            # Only follow refs that originate from within this fund's pages
            if xref.source_page in page_set and xref.target_page not in page_set:
                xref_pages.add(xref.target_page)

    if not xref_pages:
        return dedicated_pages

    extra = sorted(xref_pages)[:_MAX_XREF_PAGES]
    return sorted(page_set | set(extra))

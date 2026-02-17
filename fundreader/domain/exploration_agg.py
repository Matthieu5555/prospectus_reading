"""Pure aggregation and resolution functions for exploration results.

Merges and deduplicates the per-chunk exploration notes into consolidated
document-level structures. All functions are pure with no LLM calls or
side effects.
"""

from __future__ import annotations

from typing import Any

from fundreader.pydantic_models.exploration_models import (
    DocumentInventory,
    DocumentSkeleton,
    ExplorationNotes,
    ExplicitAbsence,
    ExternalFieldRef,
    FieldPresence,
)
from fundreader.state import ScannedTable


def aggregate_inventories(
    exploration_notes: list[ExplorationNotes],
) -> DocumentInventory:
    """Merge inventories from multiple explorers into a single master inventory.

    Aggregation strategy (UNION-based):
      - fields_present: UNION -- if any explorer found it, it is present.
        When the same field appears in multiple explorers the page lists are
        merged, the higher confidence is kept, and the first non-None
        table_type / notes value wins.
      - fields_absent: only fields that appear in *no* explorer's
        ``fields_present`` or ``fields_external`` are kept.
      - fields_external: UNION by field_name (first occurrence wins).
      - explicit_absences: UNION by field_name (first occurrence wins).
      - toc_entries: UNION by section_name (first occurrence wins).

    Args:
        exploration_notes: Results from all parallel explorers.

    Returns:
        A single ``DocumentInventory`` representing the whole document.
    """
    fields_by_name: dict[str, FieldPresence] = {}
    fields_external: dict[str, ExternalFieldRef] = {}
    explicit_absences: dict[str, ExplicitAbsence] = {}
    toc_entries: dict[str, Any] = {}  # section_name -> TOCEntry

    for notes in exploration_notes:
        inv = notes.inventory

        # Aggregate fields_present (UNION, merge pages)
        for fp in inv.fields_present:
            if fp.field_name in fields_by_name:
                existing = fields_by_name[fp.field_name]
                merged_pages = sorted(set(existing.pages) | set(fp.pages))
                fields_by_name[fp.field_name] = FieldPresence(
                    field_name=fp.field_name,
                    pages=merged_pages,
                    table_type=fp.table_type or existing.table_type,
                    confidence=max(fp.confidence, existing.confidence),
                    notes=fp.notes or existing.notes,
                )
            else:
                fields_by_name[fp.field_name] = fp

        # Aggregate fields_external (UNION, first wins)
        for ef in inv.fields_external:
            if ef.field_name not in fields_external:
                fields_external[ef.field_name] = ef

        # Aggregate explicit_absences (UNION, first wins)
        for ea in inv.explicit_absences:
            if ea.field_name not in explicit_absences:
                explicit_absences[ea.field_name] = ea

        # Aggregate toc_entries (UNION with deduplication)
        for entry in inv.toc_entries:
            if entry.section_name not in toc_entries:
                toc_entries[entry.section_name] = entry

    # Compute fields_absent: only if no explorer found it present
    # AND it is not in fields_external (which means it exists elsewhere)
    all_absent: set[str] = set()
    for notes in exploration_notes:
        all_absent.update(notes.inventory.fields_absent)

    final_absent = all_absent - set(fields_by_name.keys()) - set(fields_external.keys())

    return DocumentInventory(
        fields_present=list(fields_by_name.values()),
        fields_absent=sorted(final_absent),
        fields_external=list(fields_external.values()),
        explicit_absences=list(explicit_absences.values()),
        toc_entries=list(toc_entries.values()),
    )


def build_table_context(
    scanned_tables: list[ScannedTable],
    pages_with_tables: set[int],
) -> str:
    """Build a context string describing pre-scanned tables for a page range.

    The resulting string is appended to explorer prompts so the LLM knows
    which pages contain tables and what their columns look like.

    Only tables whose page falls within ``pages_with_tables`` are included.
    Pass the full set of desired pages (e.g. ``set(range(start, end + 1))``)
    to filter by chunk boundaries.

    Args:
        scanned_tables: All tables discovered during the table-scan phase.
        pages_with_tables: Set of page numbers to include tables for.

    Returns:
        A multi-line context string, or an empty string when there are no
        matching tables.
    """
    if not scanned_tables:
        return ""

    tables_in_range = [
        t for t in scanned_tables if t.page in pages_with_tables
    ]
    if not tables_in_range:
        return ""

    ctx = "\n\nTABLES DETECTED ON THESE PAGES:\n"
    for t in tables_in_range:
        # Show first 4 columns
        cols = ", ".join(t.columns[:4])
        if len(t.columns) > 4:
            cols += "..."
        ctx += f"- Page {t.page}: {t.col_count} cols ({cols}), {t.row_count} rows\n"

    return ctx


def resolve_cross_references(
    notes: list[ExplorationNotes],
    skeleton: DocumentSkeleton | None,
) -> list[ExplorationNotes]:
    """Resolve internal cross-references to actual page numbers.

    Uses the document skeleton to turn textual references such as
    "See Appendix E" into concrete page numbers by calling
    ``skeleton.resolve_reference_single``.

    External references (``is_external=True``) are left untouched.
    References that already have a ``target_page`` set are skipped.

    Args:
        notes: Exploration notes from all explorers.
        skeleton: Document skeleton with section mappings.  If ``None``,
            the notes are returned unchanged.

    Returns:
        The same list of ``ExplorationNotes`` with ``target_page`` filled
        in where resolution succeeded.  The list is mutated in place and
        also returned for convenience.
    """
    if skeleton is None:
        return notes

    for note in notes:
        for xref in note.cross_references or []:
            # Skip external references
            if getattr(xref, "is_external", False):
                continue

            # Skip if already resolved
            if xref.target_page is not None:
                continue

            # Try to resolve using skeleton
            resolved_page = skeleton.resolve_reference_single(xref.text)
            if resolved_page is not None:
                xref.target_page = resolved_page

    return notes


def infer_lookup_column(columns: list[str]) -> str | None:
    """Infer the best lookup column from a list of table column headers.

    Checks the headers against a priority-ordered list of common
    fund-name column labels (e.g. "Fund Name", "Sub-Fund", "Fund").
    Matching is case-insensitive.  If none of the known candidates
    match, the first column is returned as a fallback.

    Args:
        columns: Column header strings from a discovered table.

    Returns:
        The original-cased column name that best serves as a lookup key,
        or ``None`` if the column list is empty.
    """
    if not columns:
        return None

    candidates = ["Fund Name", "Sub-Fund", "Fund", "Name", "Share Class", "Class"]
    columns_lower = {c.lower(): c for c in columns}

    for candidate in candidates:
        if candidate.lower() in columns_lower:
            return columns_lower[candidate.lower()]

    return columns[0]

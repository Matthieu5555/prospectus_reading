"""External-reference scanning agent (non-LLM).

Detects when field values live in external documents (KIID, Annual Report,
Supplement, etc.) rather than in the prospectus itself.  Uses two complementary
heuristics -- table-cell detection and proximity-based text matching -- so that
downstream stages can skip fields that will never be found in this document.

No LLM calls: pure heuristic scanning for speed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fundreader.domain.external_refs import (
    COLUMN_TO_FIELD,
    EXTERNAL_DOCS,
    FIELD_KEYWORDS,
    REFERRAL_PHRASES,
    scan_tables_for_external_refs,
    scan_text_for_external_refs,
)
from fundreader.state import ScannedTable

if TYPE_CHECKING:
    from fundreader.core.pdf_reader import PDFReader
    from fundreader.core.pipeline_logger import PipelineLogger


async def scan_external_refs(
    pdf: PDFReader,
    scanned_tables: list[ScannedTable],
    logger: PipelineLogger | None = None,
) -> dict[str, str]:
    """Scan a PDF for fields that reference external documents.

    Runs two detection passes:

    1. **Table-cell detection** -- checks pre-scanned tables for cells like
       "See KIID" instead of actual values.  Very accurate because table
       structure is unambiguous.
    2. **Proximity-based text matching** -- finds sentences where a field
       keyword, a referral phrase, and an external document name co-occur.

    Table-detected references take priority: if a field is found in both
    passes, the table result wins.

    Args:
        pdf: PDF reader for the current document.
        scanned_tables: Tables previously extracted by the table-scan phase.
        logger: Optional pipeline logger for progress messages.

    Returns:
        Dict mapping canonical field names to the external document they
        reference (e.g. ``{"ongoing_charges": "KIID"}``).
    """

    def _log(msg: str) -> None:
        if logger is not None:
            logger.log("ExternalRefScan", msg)

    # -----------------------------------------------------------------
    # Step 1: Scan tables for reference cells
    # -----------------------------------------------------------------
    table_refs = scan_tables_for_external_refs(
        scanned_tables=scanned_tables,
        field_keywords=FIELD_KEYWORDS,
        external_docs=EXTERNAL_DOCS,
        column_to_field=COLUMN_TO_FIELD,
    )
    if table_refs:
        _log(f"Table detection found {len(table_refs)} external ref(s): {list(table_refs.keys())}")

    # -----------------------------------------------------------------
    # Step 2: Scan text for proximity-based references
    # -----------------------------------------------------------------
    total_pages = pdf.page_count
    # Sample pages: first 15 + last 10 (where this info typically appears)
    pages_to_scan = list(range(1, min(16, total_pages + 1)))
    if total_pages > 25:
        pages_to_scan.extend(range(total_pages - 9, total_pages + 1))
    pages_to_scan = sorted(set(pages_to_scan))

    text_refs: dict[str, str] = {}
    for page_num in pages_to_scan:
        try:
            page_text = pdf.read_pages(page_num, page_num)
        except Exception:
            continue

        page_refs = scan_text_for_external_refs(
            text=page_text,
            field_keywords=FIELD_KEYWORDS,
            referral_phrases=REFERRAL_PHRASES,
            external_docs=EXTERNAL_DOCS,
        )
        for field_name, doc_name in page_refs.items():
            if field_name not in text_refs:
                text_refs[field_name] = doc_name

    if text_refs:
        _log(f"Text proximity found {len(text_refs)} external ref(s): {list(text_refs.keys())}")

    # -----------------------------------------------------------------
    # Step 3: Merge results (table refs take priority)
    # -----------------------------------------------------------------
    merged: dict[str, str] = {**text_refs, **table_refs}

    if merged:
        _log(f"Total: {len(merged)} field(s) marked as external")
    else:
        _log("No external references detected")

    return merged

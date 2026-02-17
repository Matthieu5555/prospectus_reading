"""Table scan agent -- builds a raw table inventory from every page using PyMuPDF.

Scans the entire PDF for tables before extraction begins, producing only raw
structure without classification or interpretation, which downstream agents handle.
"""

from __future__ import annotations

from fundreader.core.table_extraction import TableExtractor
from fundreader.core.pdf_reader import PDFReader
from fundreader.core.pipeline_logger import PipelineLogger
from fundreader.state import ScannedTable


async def scan_tables(
    pdf: PDFReader,
    logger: PipelineLogger | None = None,
) -> list[ScannedTable]:
    """Scan all pages in a PDF for tables and return raw table data.

    This is a non-LLM agent: it uses PyMuPDF's built-in table detection
    to discover every table in the document. Results are returned as a flat
    list of ScannedTable dataclasses for the orchestrator to merge into state.

    Args:
        pdf: PDF reader for the document.
        logger: Optional pipeline logger for progress reporting.

    Returns:
        List of ScannedTable with raw structural data (no interpretation).
    """
    total_pages = pdf.page_count
    pdf_path = str(pdf.path)

    if logger:
        logger.start_phase("TableScan", total=total_pages, model="")

    extractor = TableExtractor()

    # Use the internal extraction method which returns per-page raw table dicts
    # with keys: page, columns, rows, bbox
    raw_tables = extractor._extract_tables_with_pymupdf(pdf_path, 1, total_pages)

    tables: list[ScannedTable] = []
    pages_seen: set[int] = set()

    for raw in raw_tables:
        pages_seen.add(raw["page"])
        tables.append(
            ScannedTable(
                page=raw["page"],
                bbox=raw["bbox"],
                columns=raw["columns"],
                rows=raw["rows"],
                row_count=len(raw["rows"]),
                col_count=len(raw["columns"]),
            )
        )

    if logger:
        pages_with = len(pages_seen)
        logger.info(
            f"Found {len(tables)} tables on {pages_with} pages "
            f"(scanned {total_pages} pages total)"
        )
        logger.end_phase(f"{len(tables)} tables on {pages_with} pages")

    return tables

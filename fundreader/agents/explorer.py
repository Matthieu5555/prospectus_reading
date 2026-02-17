"""Explorer agent -- maps document structure via parallel chunk exploration.

Chunks the PDF and sends each page range to the LLM in parallel to build a
page-by-page index of fund sections, tables, cross-references, and inventory
without extracting any data.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from fundreader.core.config import adaptive_chunk_size
from fundreader.core.smart_chunker import skeleton_from_native_toc
from fundreader.prompts.explorer_prompt import (
    EXPLORER_SYSTEM_PROMPT,
    build_explorer_prompt,
)
from fundreader.pydantic_models.exploration_models import ExplorationNotes

if TYPE_CHECKING:
    from fundreader.agents.types import AgentConfig, AgentResources
    from fundreader.core.pdf_reader import PDFReader
    from fundreader.pydantic_models.exploration_models import DocumentSkeleton
    from fundreader.state import ScannedTable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: build table context for a page range
# ---------------------------------------------------------------------------

def _build_table_context(
    scanned_tables: list[ScannedTable],
    page_start: int,
    page_end: int,
) -> str:
    """Build a context string describing tables detected in *page_start..page_end*.

    This lets the explorer know where structural tables were found so it can
    report table types and locations more accurately.
    """
    tables_in_range = [
        t for t in scanned_tables if page_start <= t.page <= page_end
    ]
    if not tables_in_range:
        return ""

    ctx = "\n\nTABLES DETECTED ON THESE PAGES:\n"
    for t in tables_in_range:
        cols = ", ".join(t.columns[:4])
        if len(t.columns) > 4:
            cols += "..."
        ctx += f"- Page {t.page}: {t.col_count} cols ({cols}), {t.row_count} rows\n"
    return ctx


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def explore_chunk(
    pages_text: str,
    page_range: tuple[int, int],
    skeleton_context: str,
    table_context: str,
    resources: AgentResources,
    config: AgentConfig,
) -> ExplorationNotes:
    """Send one document chunk to the LLM for structured exploration.

    Args:
        pages_text: Pre-loaded text for the page range.
        page_range: ``(page_start, page_end)`` -- 1-indexed, inclusive.
        skeleton_context: Document structure context (from skeleton) to help
            resolve cross-references.  May be empty.
        table_context: Pre-scan table context for the page range.  May be empty.
        resources: Shared pipeline resources (LLM client, semaphore, etc.).
        config: Agent configuration (model names, etc.).

    Returns:
        Populated ``ExplorationNotes`` for the chunk.
    """
    page_start, page_end = page_range

    combined_context = skeleton_context + table_context

    user_prompt = build_explorer_prompt(
        pages_text, page_start, page_end, combined_context,
    )

    try:
        notes: ExplorationNotes = await resources.llm.complete_structured(
            system_prompt=EXPLORER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model=config.exploration_model,
            response_model=ExplorationNotes,
            agent="explorer",
        )

        # Ensure page range is set correctly (guard against LLM hallucination)
        notes.page_start = page_start
        notes.page_end = page_end
        return notes

    except Exception as exc:
        logger.warning("Explorer failed for pages %d-%d: %s", page_start, page_end, exc)
        return ExplorationNotes(
            page_start=page_start,
            page_end=page_end,
            observations=[f"Explorer error: {exc}"],
        )


async def explore_document(
    pdf: PDFReader,
    skeleton: DocumentSkeleton | None,
    scanned_tables: list[ScannedTable],
    resources: AgentResources,
    config: AgentConfig,
) -> list[ExplorationNotes]:
    """Chunk the document and explore all chunks in parallel.

    Orchestrates the full exploration pass:
    1. Compute adaptive chunk size for the document length.
    2. Generate page-range chunks.
    3. Build shared skeleton context string.
    4. Launch ``explore_chunk`` tasks bounded by the shared semaphore.
    5. Collect results, returning one ``ExplorationNotes`` per chunk.

    Args:
        pdf: PDF reader for the current document.
        skeleton: Optional document skeleton (native TOC) for cross-ref context.
        scanned_tables: Tables found during the pre-scan phase.
        resources: Shared pipeline resources.
        config: Agent configuration.

    Returns:
        List of ``ExplorationNotes``, one per successfully explored chunk.
        Failed chunks yield a minimal ``ExplorationNotes`` with an error
        observation rather than being silently dropped.
    """
    total_pages = pdf.page_count

    # Adaptive chunk size for large documents
    effective_chunk_size = adaptive_chunk_size(total_pages, base_size=config.chunk_size)
    chunks = pdf.get_page_chunks(effective_chunk_size)

    if effective_chunk_size != config.chunk_size:
        logger.info(
            "Adaptive chunking: %d -> %d pages/chunk for %d-page document",
            config.chunk_size, effective_chunk_size, total_pages,
        )
    logger.info("Exploring %d pages in %d chunks", total_pages, len(chunks))

    # Pre-compute skeleton context (shared across all chunks)
    skeleton_context = skeleton.to_explorer_context() if skeleton else ""

    # ---- parallel exploration with semaphore ----

    async def _explore_one(start: int, end: int) -> ExplorationNotes:
        async with resources.semaphore:
            pages_text = pdf.read_pages(start, end)
            table_ctx = _build_table_context(scanned_tables, start, end)
            return await explore_chunk(
                pages_text=pages_text,
                page_range=(start, end),
                skeleton_context=skeleton_context,
                table_context=table_ctx,
                resources=resources,
                config=config,
            )

    tasks = [_explore_one(start, end) for start, end in chunks]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # ---- collect results ----

    exploration_notes: list[ExplorationNotes] = []
    failed_count = 0

    for i, result in enumerate(results):
        if isinstance(result, BaseException):
            start, end = chunks[i]
            logger.error("Explorer gather exception for pages %d-%d: %s", start, end, result)
            failed_count += 1
            exploration_notes.append(
                ExplorationNotes(
                    page_start=start,
                    page_end=end,
                    observations=[f"Explorer exception: {result}"],
                )
            )
        else:
            exploration_notes.append(result)

    if failed_count:
        logger.warning("%d / %d explorer chunks failed", failed_count, len(chunks))

    return exploration_notes

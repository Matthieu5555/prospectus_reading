"""Skeleton agent - extract document structure from native PDF TOC.

Non-LLM agent that wraps core/smart_chunker.py's skeleton extraction.
Returns a DocumentSkeleton if the PDF has a native table of contents,
otherwise returns None.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fundreader.core.smart_chunker import skeleton_from_native_toc
from fundreader.pydantic_models.exploration_models import DocumentSkeleton

if TYPE_CHECKING:
    from fundreader.core.pdf_reader import PDFReader
    from fundreader.core.pipeline_logger import PipelineLogger


async def extract_skeleton(
    pdf: PDFReader,
    logger: PipelineLogger | None = None,
) -> DocumentSkeleton | None:
    """Extract document skeleton from native PDF TOC.

    This is a non-LLM agent: it reads the PDF's built-in table of contents
    and converts it to a DocumentSkeleton via skeleton_from_native_toc().

    Args:
        pdf: PDF reader for the current document.
        logger: Optional pipeline logger for diagnostics.

    Returns:
        DocumentSkeleton if a native TOC was found with sections, None otherwise.
    """
    native_toc = pdf.get_toc()

    if not native_toc:
        if logger:
            logger.info("No native TOC found")
        return None

    if logger:
        logger.info(f"Found native TOC with {len(native_toc)} entries")

    skeleton = skeleton_from_native_toc(native_toc, pdf.page_count)

    if skeleton and skeleton.sections:
        if logger:
            logger.info(
                f"Built skeleton with {len(skeleton.sections)} sections",
            )
        return skeleton

    if logger:
        logger.info("Native TOC produced no usable sections")
    return None

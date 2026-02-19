"""PDF function tools for OpenAI Agents SDK.

Seven @function_tool functions that agents use to interact with PDFs.
Each receives the PipelineContext via RunContextWrapper to access
the PyMuPDF document handle. The context is never sent to the LLM.
"""
import base64

from agents import RunContextWrapper, function_tool

from fundreader.orchestrator.state import PipelineContext


@function_tool
async def read_page_text(
    wrapper: RunContextWrapper[PipelineContext],
    page_num: int,
) -> str:
    """Extract text content from a single PDF page.

    Args:
        page_num: 1-indexed page number.
    """
    doc = wrapper.context.pdf_document
    if page_num < 1 or page_num > len(doc):
        return f"Error: page {page_num} out of range (1-{len(doc)})"
    page = doc[page_num - 1]
    return page.get_text()


@function_tool
async def read_page_image(
    wrapper: RunContextWrapper[PipelineContext],
    page_num: int,
) -> str:
    """Render a PDF page as a base64-encoded PNG image for vision analysis.

    Args:
        page_num: 1-indexed page number.
    """
    doc = wrapper.context.pdf_document
    if page_num < 1 or page_num > len(doc):
        return f"Error: page {page_num} out of range (1-{len(doc)})"
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("ascii")


@function_tool
async def read_page_range_text(
    wrapper: RunContextWrapper[PipelineContext],
    start_page: int,
    end_page: int,
) -> str:
    """Extract text content from a range of pages (inclusive).

    Args:
        start_page: 1-indexed start page.
        end_page: 1-indexed end page (inclusive).
    """
    doc = wrapper.context.pdf_document
    start = max(1, start_page)
    end = min(len(doc), end_page)
    parts: list[str] = []
    for i in range(start, end + 1):
        page = doc[i - 1]
        text = page.get_text()
        parts.append(f"--- Page {i} ---\n{text}")
    return "\n".join(parts)


@function_tool
async def search_text(
    wrapper: RunContextWrapper[PipelineContext],
    query: str,
    start_page: int = 1,
    end_page: int = 0,
) -> str:
    """Search for text across PDF pages. Returns matching pages with snippets.

    Args:
        query: Text to search for (case-insensitive).
        start_page: 1-indexed start page (default: 1).
        end_page: 1-indexed end page (default: last page). 0 means last page.
    """
    doc = wrapper.context.pdf_document
    start = max(1, start_page)
    end = end_page if end_page > 0 else len(doc)
    end = min(end, len(doc))
    query_lower = query.lower()

    matches: list[str] = []
    for i in range(start, end + 1):
        page = doc[i - 1]
        text = page.get_text()
        if query_lower in text.lower():
            # Extract a snippet around the match
            idx = text.lower().index(query_lower)
            snippet_start = max(0, idx - 100)
            snippet_end = min(len(text), idx + len(query) + 100)
            snippet = text[snippet_start:snippet_end].strip()
            matches.append(f"Page {i}: ...{snippet}...")

    if not matches:
        return f"No matches found for '{query}' in pages {start}-{end}."
    return "\n\n".join(matches)


@function_tool
async def extract_tables(
    wrapper: RunContextWrapper[PipelineContext],
    page_num: int,
) -> str:
    """Extract tables from a PDF page as structured data.

    Returns tables as tab-separated text with headers.

    Args:
        page_num: 1-indexed page number.
    """
    doc = wrapper.context.pdf_document
    if page_num < 1 or page_num > len(doc):
        return f"Error: page {page_num} out of range (1-{len(doc)})"
    page = doc[page_num - 1]
    tables = page.find_tables()

    if not tables.tables:
        return f"No tables found on page {page_num}."

    results: list[str] = []
    for i, table in enumerate(tables.tables):
        data = table.extract()
        if not data:
            continue
        rows_text: list[str] = []
        for row in data:
            cells = [str(cell) if cell is not None else "" for cell in row]
            rows_text.append("\t".join(cells))
        results.append(f"Table {i + 1}:\n" + "\n".join(rows_text))

    return "\n\n".join(results) if results else f"No table data extracted from page {page_num}."


@function_tool
async def get_toc(
    wrapper: RunContextWrapper[PipelineContext],
) -> str:
    """Retrieve the PDF table of contents as structured data.

    Returns TOC entries as: level | title | page_number
    """
    doc = wrapper.context.pdf_document
    toc = doc.get_toc()

    if not toc:
        return "No table of contents found in this PDF."

    lines: list[str] = []
    for level, title, page in toc:
        indent = "  " * (level - 1)
        lines.append(f"{indent}{title} (page {page})")
    return "\n".join(lines)


@function_tool
async def get_page_count(
    wrapper: RunContextWrapper[PipelineContext],
) -> int:
    """Get the total number of pages in the PDF."""
    return len(wrapper.context.pdf_document)


# All tools for convenient import
ALL_TOOLS = [
    read_page_text,
    read_page_image,
    read_page_range_text,
    search_text,
    extract_tables,
    get_toc,
    get_page_count,
]

"""Main pipeline orchestrator: runs stages in sequence.

Stages 1-3 (understanding): Cartographer → Scouts → Strategist
Stages 4-6 (extraction): Implemented in Story 3.4

The orchestrator mediates all agent communication — agents never
talk to each other directly. Each stage produces typed results
that feed the next stage.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import fitz  # PyMuPDF
from agents import Runner, trace

from fundreader.agents.cartographer import cartographer_agent
from fundreader.agents.scout import scout_agent
from fundreader.agents.strategist import strategist_agent
from fundreader.models.errors import ExtractionError, ErrorType
from fundreader.models.internal import (
    ChunkExploration,
    DocumentMap,
    ExtractionPlan,
)
from fundreader.orchestrator.state import PipelineContext, RuntimeConfig


def _compute_chunks(page_count: int, chunk_size: int = 30) -> list[tuple[int, int]]:
    """Split a document into chunks for parallel Scout exploration.

    Args:
        page_count: Total pages in the document.
        chunk_size: Target pages per chunk.

    Returns:
        List of (start_page, end_page) tuples (1-indexed, inclusive).
    """
    chunks: list[tuple[int, int]] = []
    start = 1
    while start <= page_count:
        end = min(start + chunk_size - 1, page_count)
        chunks.append((start, end))
        start = end + 1
    return chunks


async def run_understanding(
    pdf_path: str | Path,
    config: RuntimeConfig | None = None,
) -> tuple[DocumentMap, list[ChunkExploration], ExtractionPlan]:
    """Run the understanding pipeline (stages 1-3).

    Stage 1: Cartographer maps document structure
    Stage 2: Scouts explore chunks in parallel
    Stage 3: Strategist synthesizes extraction plan

    Args:
        pdf_path: Path to the PDF file.
        config: Optional runtime configuration.

    Returns:
        Tuple of (DocumentMap, list[ChunkExploration], ExtractionPlan).

    Raises:
        ExtractionError: If the PDF is scanned or structure is unmappable.
        FileNotFoundError: If the PDF doesn't exist.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if config is None:
        config = RuntimeConfig()

    doc = fitz.open(str(pdf_path))
    ctx = PipelineContext(pdf_document=doc, config=config)

    with trace("fundreader-understanding", metadata={"pdf": pdf_path.name}):
        # ── Stage 1: Cartographer ──
        print(f"[Stage 1] Cartographer mapping {pdf_path.name} ({len(doc)} pages)...", file=sys.stderr)

        result = await Runner.run(
            cartographer_agent,
            f"Map the structure of this {len(doc)}-page UCITS fund prospectus.",
            context=ctx,
            max_turns=25,
        )
        doc_map: DocumentMap = result.final_output

        if doc_map.is_scanned:
            raise ExtractionError(
                f"PDF appears to be scanned/image-only: {pdf_path.name}",
                agent="cartographer",
                stage="understanding",
                error_type=ErrorType.SCANNED_PDF,
            )

        print(
            f"[Stage 1] Done: {len(doc_map.sections)} sections, "
            f"{len(doc_map.funds_detected)} funds, "
            f"{len(doc_map.tables)} tables",
            file=sys.stderr,
        )

        # ── Stage 2: Scouts (parallel) ──
        chunks = _compute_chunks(doc_map.page_count)
        max_concurrent = config.max_concurrent

        print(
            f"[Stage 2] Scouting {len(chunks)} chunks "
            f"(concurrency={max_concurrent})...",
            file=sys.stderr,
        )

        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_scout(chunk: tuple[int, int]) -> ChunkExploration:
            async with semaphore:
                r = await Runner.run(
                    scout_agent,
                    f"Explore pages {chunk[0]}-{chunk[1]} of this prospectus. "
                    f"Report all entities, fields, and tables you find.",
                    context=ctx,
                    max_turns=15,
                )
                return r.final_output

        explorations: list[ChunkExploration] = await asyncio.gather(
            *(run_scout(c) for c in chunks)
        )

        total_entities = sum(len(e.entities_found) for e in explorations)
        total_fields = sum(len(e.fields_found) for e in explorations)
        print(
            f"[Stage 2] Done: {total_entities} entities, "
            f"{total_fields} fields across {len(explorations)} chunks",
            file=sys.stderr,
        )

        # ── Stage 3: Strategist ──
        print("[Stage 3] Strategist building extraction plan...", file=sys.stderr)

        # Build the strategist's input: DocumentMap + all explorations
        strategist_input = _build_strategist_input(doc_map, explorations)

        result = await Runner.run(
            strategist_agent,
            strategist_input,
            context=ctx,
            max_turns=10,
        )
        plan: ExtractionPlan = result.final_output

        print(
            f"[Stage 3] Done: {len(plan.fund_assignments)} fund assignments, "
            f"{len(plan.table_groups)} table groups",
            file=sys.stderr,
        )

    doc.close()
    return doc_map, explorations, plan


def _build_strategist_input(
    doc_map: DocumentMap,
    explorations: list[ChunkExploration],
) -> str:
    """Build a text summary for the Strategist from prior stage results."""
    parts: list[str] = []

    parts.append("# Document Structure (from Cartographer)\n")
    parts.append(f"Pages: {doc_map.page_count}")
    parts.append(f"Scanned: {doc_map.is_scanned}\n")

    if doc_map.sections:
        parts.append("## Sections")
        for i, s in enumerate(doc_map.sections):
            parts.append(f"  [{i}] {s.title} (pages {s.start_page}-{s.end_page}, scope={s.scope})")

    if doc_map.funds_detected:
        parts.append("\n## Funds Detected")
        for f in doc_map.funds_detected:
            ranges = ", ".join(f"{s}-{e}" for s, e in f.page_ranges)
            parts.append(f"  - {f.canonical_name} (pages: {ranges})")

    if doc_map.tables:
        parts.append("\n## Tables")
        for t in doc_map.tables:
            cols = ", ".join(t.columns) if t.columns else "unknown columns"
            parts.append(f"  - Page {t.page}: {t.table_type} ({cols})")

    if doc_map.external_references:
        parts.append("\n## External References")
        for r in doc_map.external_references:
            parts.append(f"  - Page {r.page}: {r.field_name} → {r.document_name}")

    parts.append("\n\n# Scout Explorations\n")
    for exp in explorations:
        parts.append(f"## Pages {exp.chunk_range[0]}-{exp.chunk_range[1]}")
        if exp.entities_found:
            parts.append(f"  Entities: {', '.join(exp.entities_found)}")
        if exp.fields_found:
            parts.append(f"  Fields: {', '.join(exp.fields_found)}")
        if exp.tables_found:
            for t in exp.tables_found:
                parts.append(f"  Table page {t.page}: {t.table_type}")
        if exp.notes:
            parts.append(f"  Notes: {exp.notes}")
        parts.append("")

    return "\n".join(parts)

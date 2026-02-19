"""Extractor agent: per-fund structured data extraction.

Reads assigned pages and extracts all ProspectusGraph fields for
a single fund, with full provenance on every value.
"""
from pathlib import Path

from agents import Agent

from fundreader.core.config import EXECUTION_MODEL
from fundreader.models.internal import FundExtraction
from fundreader.orchestrator.state import PipelineContext
from fundreader.tools.pdf import (
    read_page_image,
    read_page_range_text,
    read_page_text,
    search_text,
)

SYSTEM_PROMPT = (Path(__file__).parent.parent / "prompts" / "extractor.md").read_text()

extractor_agent = Agent[PipelineContext](
    name="Extractor",
    instructions=SYSTEM_PROMPT,
    tools=[read_page_range_text, read_page_text, search_text, read_page_image],
    output_type=FundExtraction,
    model=EXECUTION_MODEL,
)

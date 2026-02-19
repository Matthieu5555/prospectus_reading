"""Cartographer agent: maps document structure via vision + TOC.

The first agent in the pipeline. Produces a DocumentMap that all
downstream agents use to understand where things are.
"""
from pathlib import Path

from agents import Agent

from fundreader.core.config import REASONING_MODEL
from fundreader.models.internal import DocumentMap
from fundreader.orchestrator.state import PipelineContext
from fundreader.tools.pdf import (
    get_page_count,
    get_toc,
    read_page_image,
    read_page_text,
)

SYSTEM_PROMPT = (Path(__file__).parent.parent / "prompts" / "cartographer.md").read_text()

cartographer_agent = Agent[PipelineContext](
    name="Cartographer",
    instructions=SYSTEM_PROMPT,
    tools=[get_toc, get_page_count, read_page_text, read_page_image],
    output_type=DocumentMap,
    model=REASONING_MODEL,
)

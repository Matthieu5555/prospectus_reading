"""Scout agent: explores document chunks to discover entities and fields.

Multiple Scout instances run in parallel, each assigned a different
chunk of the document. Results are collected by the orchestrator
and passed to the Strategist.
"""
from pathlib import Path

from agents import Agent

from fundreader.core.config import EXECUTION_MODEL
from fundreader.models.internal import ChunkExploration
from fundreader.orchestrator.state import PipelineContext
from fundreader.tools.pdf import read_page_range_text, search_text

SYSTEM_PROMPT = (Path(__file__).parent.parent / "prompts" / "scout.md").read_text()

scout_agent = Agent[PipelineContext](
    name="Scout",
    instructions=SYSTEM_PROMPT,
    tools=[read_page_range_text, search_text],
    output_type=ChunkExploration,
    model=EXECUTION_MODEL,
)

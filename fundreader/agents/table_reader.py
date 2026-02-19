"""Table Reader agent: parses PDF tables into structured data.

Reads tables from specific pages and maps columns to
ProspectusGraph schema fields.
"""
from pathlib import Path

from agents import Agent

from fundreader.core.config import EXECUTION_MODEL
from fundreader.models.internal import TableExtraction
from fundreader.orchestrator.state import PipelineContext
from fundreader.tools.pdf import extract_tables, read_page_text

SYSTEM_PROMPT = (Path(__file__).parent.parent / "prompts" / "table_reader.md").read_text()

table_reader_agent = Agent[PipelineContext](
    name="TableReader",
    instructions=SYSTEM_PROMPT,
    tools=[extract_tables, read_page_text],
    output_type=TableExtraction,
    model=EXECUTION_MODEL,
)

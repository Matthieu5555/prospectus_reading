"""Strategist agent: synthesizes exploration into an extraction plan.

Receives the DocumentMap and ChunkExplorations, produces an
ExtractionPlan with per-fund page assignments.
"""
from pathlib import Path

from agents import Agent

from fundreader.core.config import REASONING_MODEL
from fundreader.models.internal import ExtractionPlan
from fundreader.orchestrator.state import PipelineContext

SYSTEM_PROMPT = (Path(__file__).parent.parent / "prompts" / "strategist.md").read_text()

strategist_agent = Agent[PipelineContext](
    name="Strategist",
    instructions=SYSTEM_PROMPT,
    tools=[],
    output_type=ExtractionPlan,
    model=REASONING_MODEL,
)

"""Critic agent: independently verifies extractions against source pages.

Re-reads source pages and cross-checks extracted values to catch
hallucinations and scope misclassifications.
"""
from pathlib import Path

from agents import Agent

from fundreader.core.config import REASONING_MODEL
from fundreader.models.internal import VerificationResult
from fundreader.orchestrator.state import PipelineContext
from fundreader.tools.pdf import read_page_text, search_text

SYSTEM_PROMPT = (Path(__file__).parent.parent / "prompts" / "critic.md").read_text()

critic_agent = Agent[PipelineContext](
    name="Critic",
    instructions=SYSTEM_PROMPT,
    tools=[read_page_text, search_text],
    output_type=VerificationResult,
    model=REASONING_MODEL,
)

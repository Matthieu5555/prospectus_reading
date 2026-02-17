"""Orchestrator: LLM-powered pipeline coordination.

The orchestrator runs a staged pipeline where each stage dispatches to
autonomous agents. The orchestrator LLM intervenes at decision points
between stages to assess quality and adapt strategy.
"""

from fundreader.orchestrator.engine import Orchestrator

__all__ = ["Orchestrator"]

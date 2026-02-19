"""Agent registry for Fundreader v2.

ALL_AGENTS maps agent role names to their Agent instances.
Populated as each agent is implemented (Stories 2.1-2.3, 3.1-3.2, 4.1).
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agents import Agent

ALL_AGENTS: dict[str, Agent] = {}

__all__ = ["ALL_AGENTS"]

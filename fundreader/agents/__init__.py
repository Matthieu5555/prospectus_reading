"""Agent registry for Fundreader v2.

ALL_AGENTS maps agent role names to their Agent instances.
"""
from fundreader.agents.cartographer import cartographer_agent
from fundreader.agents.scout import scout_agent
from fundreader.agents.strategist import strategist_agent

ALL_AGENTS = {
    "cartographer": cartographer_agent,
    "scout": scout_agent,
    "strategist": strategist_agent,
    # "extractor": added in Story 3.1
    # "table_reader": added in Story 3.2
    # "critic": added in Story 4.1
}

__all__ = ["ALL_AGENTS"]

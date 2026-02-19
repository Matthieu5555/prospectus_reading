"""Agent registry for Fundreader v2.

ALL_AGENTS maps agent role names to their Agent instances.
"""
from fundreader.agents.cartographer import cartographer_agent
from fundreader.agents.critic import critic_agent
from fundreader.agents.extractor import extractor_agent
from fundreader.agents.scout import scout_agent
from fundreader.agents.strategist import strategist_agent
from fundreader.agents.table_reader import table_reader_agent

ALL_AGENTS = {
    "cartographer": cartographer_agent,
    "scout": scout_agent,
    "strategist": strategist_agent,
    "extractor": extractor_agent,
    "table_reader": table_reader_agent,
    "critic": critic_agent,
}

__all__ = ["ALL_AGENTS"]

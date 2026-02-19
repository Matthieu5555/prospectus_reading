"""Centralized configuration for Fundreader v2.

All model names, concurrency limits, retry parameters, and thresholds
live here. Override defaults via environment variables.
"""
import os
from typing import Final

# =============================================================================
# Model Configuration
# =============================================================================

REASONING_MODEL: Final[str] = os.environ.get(
    "FUNDREADER_REASONING_MODEL", "gpt-4o"
)
"""Model for reasoning-intensive agents: Cartographer, Strategist, Critic."""

EXECUTION_MODEL: Final[str] = os.environ.get(
    "FUNDREADER_EXECUTION_MODEL", "gpt-4o-mini"
)
"""Model for high-volume execution agents: Scout, Extractor, Table Reader."""

# =============================================================================
# Concurrency & Retry
# =============================================================================

MAX_CONCURRENT: Final[int] = int(
    os.environ.get("FUNDREADER_MAX_CONCURRENT", "5")
)
"""Maximum number of agents running in parallel."""

MAX_RETRIES: Final[int] = 3
"""Maximum retry attempts for failed LLM API calls."""

RETRY_BASE_DELAY: Final[float] = 4.0
"""Base delay in seconds for exponential backoff (4s, 8s, 16s)."""


# =============================================================================
# Confidence Thresholds
# =============================================================================

class ConfidenceThresholds:
    """Thresholds for classifying extraction confidence."""
    HIGH: Final[float] = 0.8
    LOW: Final[float] = 0.5

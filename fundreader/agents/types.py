"""Shared type definitions for all agents.

This module defines the common types that agents use for their inputs and outputs.
Each agent is a deep module: one async function with a typed interface.
Agents receive immutable context and return typed results.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.core.pdf_reader import PDFReader
    from fundreader.core.llm_client import LLMClient
    from fundreader.core.cost_tracker import CostTracker
    from fundreader.core.pipeline_logger import PipelineLogger
    from fundreader.core.document_knowledge import DocumentKnowledge
    from fundreader.core.graph_store import GraphStore
    from fundreader.core.knowledge_consolidator import KnowledgeConsolidator
    from fundreader.pydantic_models.critic_models import CriticResult
    from fundreader.pydantic_models.exploration_models import (
        DocumentSkeleton,
        ExplorationNotes,
    )
    from fundreader.pydantic_models.planning_models import PlannerOutput
    from fundreader.pydantic_models.recipe_models import (
        FundExtractionRecipe,
        ExtractionRecipeSet,
    )
    from fundreader.pydantic_models.logic_models import DocumentLogic
    from fundreader.state import FrozenExtractionState, ScannedTable


# ---------------------------------------------------------------------------
# Agent configuration (frozen, injected by orchestrator)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentConfig:
    """Configuration for agent execution.

    Immutable settings injected by the orchestrator. Agents should not
    modify these or create their own configuration.

    Attributes:
        smart_model: Model for high-impact reasoning (exploration, planning).
        fast_model: Model for routine extraction (reader, critic).
        exploration_model: Model for explorers (defaults to smart_model).
        planner_model: Model for planner (defaults to smart_model).
        reader_model: Model for per-fund extraction.
        critic_model: Model for verification.
        chunk_size: Pages per exploration chunk.
        use_critic: Whether to run critic verification.
        gleaning_passes: Number of extraction passes (1 = no gleaning).
        max_funds: Limit number of funds to extract (testing).
        discover_bonus: Whether to discover fields beyond schema.
        max_concurrent: Max parallel LLM calls within a stage.
    """

    smart_model: str
    fast_model: str
    exploration_model: str
    planner_model: str
    reader_model: str
    critic_model: str
    chunk_size: int = 30
    use_critic: bool = True
    gleaning_passes: int = 1
    max_funds: int | None = None
    discover_bonus: bool = False
    max_concurrent: int = 5


# ---------------------------------------------------------------------------
# Agent resources (shared, injected by orchestrator)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentResources:
    """Shared resources available to all agents.

    Created once by the orchestrator. Agents receive this as a read-only
    dependency. The semaphore bounds concurrent LLM calls.

    Attributes:
        pdf: PDF reader for the current document.
        llm: LLM client for structured completions.
        semaphore: Concurrency limiter for API calls.
        cost_tracker: Records token usage and costs.
        logger: Structured pipeline logger.
        knowledge: Shared document knowledge store (append-only).
        store: Shared entity graph store (append-only).
        consolidator: Knowledge conflict resolver.
    """

    pdf: PDFReader
    llm: LLMClient
    semaphore: asyncio.Semaphore
    cost_tracker: CostTracker
    logger: PipelineLogger
    knowledge: DocumentKnowledge
    store: GraphStore
    consolidator: KnowledgeConsolidator


# ---------------------------------------------------------------------------
# Agent result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EntityResolutionResult:
    """Result from the entity resolver agent.

    Attributes:
        canonical_funds: Deduplicated list of fund names (authoritative).
        fund_name_variants: Mapping from variant name to canonical name.
        total_mentions: Total fund mentions found across all explorers.
        duplicates_merged: Number of duplicate mentions merged.
        low_confidence_filtered: Number of low-confidence funds removed.
    """

    canonical_funds: list[str]
    fund_name_variants: dict[str, str]
    umbrella_name: str | None = None
    total_mentions: int = 0
    duplicates_merged: int = 0
    low_confidence_filtered: int = 0


@dataclass(frozen=True)
class FundExtractionResult:
    """Result from extracting a single fund.

    Attributes:
        fund_name: Canonical name of the fund.
        fund_data: Extracted fund-level fields (dict with provenance).
        share_classes: Extracted share class data.
        critic_results: Critic verification results (empty if critic disabled).
        pages_read: Pages that were read during extraction.
    """

    fund_name: str
    fund_data: dict[str, Any]
    share_classes: list[dict[str, Any]] = field(default_factory=list)
    critic_results: list[CriticResult] = field(default_factory=list)
    pages_read: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class ResolverResult:
    """Result from the failure recovery agent.

    Attributes:
        total_actionable: Fields that needed resolution.
        resolved_count: Fields successfully resolved.
        upgraded_to_typed: Fields upgraded from EXTRACTION_FAILED to typed reason.
        still_failed: Fields that couldn't be resolved.
        funds_data: Updated funds data with resolved values.
    """

    total_actionable: int = 0
    resolved_count: int = 0
    upgraded_to_typed: int = 0
    still_failed: int = 0
    funds_data: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class OrchestratorDecision:
    """Structured decision from the orchestrator LLM.

    Returned by decision points between stages. The orchestrator engine
    interprets these to control pipeline flow.

    Attributes:
        action: What to do next.
        target_agent: Which agent to retry/adjust (if applicable).
        parameters: Adjusted parameters for retry (e.g. different chunk_size).
        reasoning: LLM's explanation of the decision.
    """

    action: Literal[
        "proceed",           # Continue to next stage
        "retry_agent",       # Re-run a specific agent with different parameters
        "skip_stage",        # Skip a stage (e.g., skip critic for small docs)
        "adjust_strategy",   # Change extraction strategy mid-run
        "abort",             # Unrecoverable situation
    ]
    target_agent: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""


@dataclass(frozen=True)
class ExtractionStrategy:
    """Extraction strategy chosen by the orchestrator after understanding the document.

    Attributes:
        mode: Overall extraction approach.
        chunk_size_override: Override default chunk size (for problematic docs).
        skip_critic: Whether to skip critic (for small/simple docs).
        skip_broadcast: Whether to skip broadcast table parsing.
        max_retries: Max retries per fund extraction.
        notes: Human-readable strategy rationale.
    """

    mode: Literal["standard", "defensive", "minimal"] = "standard"
    chunk_size_override: int | None = None
    skip_critic: bool = False
    skip_broadcast: bool = False
    max_retries: int = 1
    notes: str = ""

"""Pipeline state with event sourcing and immutable snapshots for agents.

Each field is written exactly once by one owning stage, and agents receive frozen
snapshots so they cannot mutate shared state. The orchestrator is the sole writer,
merging typed agent results explicitly while maintaining a full audit trail.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.pydantic_models.exploration_models import (
        DocumentSkeleton,
        ExplorationNotes,
    )
    from fundreader.pydantic_models.logic_models import DocumentLogic
    from fundreader.pydantic_models.planning_models import PlannerOutput
    from fundreader.pydantic_models.recipe_models import ExtractionRecipeSet
    from fundreader.pydantic_models.critic_models import CriticResult
    from fundreader.core.document_knowledge import DocumentKnowledge
    from fundreader.core.graph_store import GraphStore
    from fundreader.core.errors import PipelineErrors


# ---------------------------------------------------------------------------
# Event log
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    """Immutable record of a pipeline action.

    Every agent start, completion, failure, and orchestrator decision
    is recorded as an Event for observability and debugging.

    Attributes:
        timestamp: When the event occurred.
        stage: Pipeline stage name (e.g. "understand", "extract").
        agent: Agent that produced this event (e.g. "explorer", "fund_extractor").
        event_type: Category of event.
        data: Arbitrary structured data (agent result summaries, error details, etc.).
    """

    timestamp: datetime
    stage: str
    agent: str
    event_type: Literal["started", "completed", "failed", "decision", "retry"]
    data: dict[str, Any] = field(default_factory=dict)


def event(
    stage: str,
    agent: str,
    event_type: Literal["started", "completed", "failed", "decision", "retry"],
    **data: Any,
) -> Event:
    """Create an event with the current timestamp."""
    return Event(
        timestamp=datetime.now(),
        stage=stage,
        agent=agent,
        event_type=event_type,
        data=data,
    )


# ---------------------------------------------------------------------------
# Scanned table (moved from table_scan_phase to avoid phase_base dependency)
# ---------------------------------------------------------------------------

@dataclass
class ScannedTable:
    """A table discovered during the table scan phase.

    Contains RAW structural data only. No interpretation or classification.

    Attributes:
        page: Page number where the table is (1-indexed).
        bbox: Bounding box (x0, y0, x1, y1) on the page.
        columns: Column headers as found (raw strings).
        rows: Data rows as list of dicts mapping column -> value.
        row_count: Number of data rows.
        col_count: Number of columns.
    """

    page: int
    bbox: tuple[float, float, float, float]
    columns: list[str]
    rows: list[dict[str, str]]
    row_count: int
    col_count: int


# ---------------------------------------------------------------------------
# Mutable extraction state (orchestrator-owned)
# ---------------------------------------------------------------------------

@dataclass
class ExtractionState:
    """Mutable state built incrementally by the orchestrator.

    Only the orchestrator writes to this (via merge functions); agents receive
    frozen snapshots and return typed results. Each stage result field is
    written exactly once.

    The knowledge stores (knowledge, store) are append-only and thread-safe,
    so parallel agents within a stage can safely write to them.
    """

    # --- Stage 1: Document Understanding ---
    skeleton: DocumentSkeleton | None = None
    scanned_tables: list[ScannedTable] = field(default_factory=list)
    pages_with_tables: set[int] = field(default_factory=set)
    external_refs: dict[str, str] = field(default_factory=dict)
    exploration_notes: list[ExplorationNotes] = field(default_factory=list)

    # --- Stage 1.5: Entity Resolution ---
    canonical_funds: list[str] = field(default_factory=list)
    fund_name_variants: dict[str, str] = field(default_factory=dict)

    # --- Stage 2: Planning ---
    document_logic: DocumentLogic | None = None
    extraction_plan: PlannerOutput | None = None
    recipes: ExtractionRecipeSet | None = None

    # --- Stage 3: Extraction ---
    umbrella_data: dict[str, Any] = field(default_factory=dict)
    funds_data: list[dict[str, Any]] = field(default_factory=list)
    broadcast_data: dict[str, list[dict]] = field(default_factory=dict)
    parsed_broadcast_tables: int = 0
    critic_results: list[CriticResult] = field(default_factory=list)
    discovered_fields: list[Any] = field(default_factory=list)
    schema_suggestions: list[Any] = field(default_factory=list)

    # --- Shared append-only stores ---
    knowledge: DocumentKnowledge | None = None
    store: GraphStore | None = None
    errors: PipelineErrors | None = None

    # --- Audit trail ---
    events: list[Event] = field(default_factory=list)
    extraction_audit: str = ""

    def record(self, evt: Event) -> None:
        """Append an event to the audit trail."""
        self.events.append(evt)

    def snapshot(self) -> FrozenExtractionState:
        """Create an immutable view for agent consumption.

        Returns a frozen dataclass with read-only collections.
        Agents can read everything but cannot modify state.
        """
        return FrozenExtractionState(
            skeleton=self.skeleton,
            scanned_tables=tuple(self.scanned_tables),
            pages_with_tables=frozenset(self.pages_with_tables),
            external_refs=MappingProxyType(self.external_refs) if self.external_refs else MappingProxyType({}),
            exploration_notes=tuple(self.exploration_notes),
            canonical_funds=tuple(self.canonical_funds),
            fund_name_variants=MappingProxyType(self.fund_name_variants) if self.fund_name_variants else MappingProxyType({}),
            document_logic=self.document_logic,
            extraction_plan=self.extraction_plan,
            recipes=self.recipes,
            umbrella_data=MappingProxyType(self.umbrella_data) if self.umbrella_data else MappingProxyType({}),
            funds_data=tuple(self.funds_data),
            broadcast_data=MappingProxyType(self.broadcast_data) if self.broadcast_data else MappingProxyType({}),
            parsed_broadcast_tables=self.parsed_broadcast_tables,
            critic_results=tuple(self.critic_results),
            # Knowledge stores: read-only access through the snapshot
            # These are thread-safe for reads; only the orchestrator coordinates writes
            knowledge=self.knowledge,
            store=self.store,
        )


# ---------------------------------------------------------------------------
# Frozen state snapshot (agent-facing)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenExtractionState:
    """Immutable view of extraction state for agent consumption.

    Agents receive this instead of ExtractionState. All mutable collections
    are replaced with immutable equivalents (tuple, frozenset, MappingProxyType).
    """

    skeleton: DocumentSkeleton | None
    scanned_tables: tuple[ScannedTable, ...]
    pages_with_tables: frozenset[int]
    external_refs: MappingProxyType
    exploration_notes: tuple[ExplorationNotes, ...]
    canonical_funds: tuple[str, ...]
    fund_name_variants: MappingProxyType
    document_logic: DocumentLogic | None
    extraction_plan: PlannerOutput | None
    recipes: ExtractionRecipeSet | None
    umbrella_data: MappingProxyType
    funds_data: tuple[dict, ...]
    broadcast_data: MappingProxyType
    parsed_broadcast_tables: int
    critic_results: tuple[CriticResult, ...]
    knowledge: DocumentKnowledge | None
    store: GraphStore | None

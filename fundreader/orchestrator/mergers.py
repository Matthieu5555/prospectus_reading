"""Typed state merge functions.

Each function takes the mutable ExtractionState and an agent result,
and writes the result into the correct state fields. This is the only
code that mutates ExtractionState — agents never touch it directly.
"""

from __future__ import annotations

from fundreader.state import ExtractionState, ScannedTable, event

# Import types used at runtime
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.pydantic_models.exploration_models import (
        DocumentSkeleton,
        ExplorationNotes,
    )
    from fundreader.pydantic_models.logic_models import DocumentLogic
    from fundreader.pydantic_models.planning_models import PlannerOutput
    from fundreader.agents.types import (
        EntityResolutionResult,
        FundExtractionResult,
        ResolverResult,
        ExtractionStrategy,
    )


# ---------------------------------------------------------------------------
# Stage 1: Document Understanding
# ---------------------------------------------------------------------------


def merge_skeleton(
    state: ExtractionState,
    skeleton: DocumentSkeleton | None,
) -> None:
    """Merge the document skeleton into state."""
    state.skeleton = skeleton
    state.record(event("understand", "skeleton", "completed"))


def merge_table_scan(
    state: ExtractionState,
    tables: list[ScannedTable],
) -> None:
    """Merge scanned tables into state, computing pages_with_tables."""
    state.scanned_tables = tables
    state.pages_with_tables = {t.page for t in tables}
    state.record(event(
        "understand", "table_scan", "completed",
        table_count=len(tables),
    ))


def merge_external_refs(
    state: ExtractionState,
    refs: dict[str, str],
) -> None:
    """Merge external reference scan results into state."""
    state.external_refs = refs
    state.record(event(
        "understand", "external_refs", "completed",
        ref_count=len(refs),
    ))


def merge_exploration(
    state: ExtractionState,
    notes: list[ExplorationNotes],
) -> None:
    """Merge exploration notes from all explorer chunks into state."""
    state.exploration_notes = notes
    state.record(event(
        "understand", "explorer", "completed",
        chunk_count=len(notes),
    ))


# ---------------------------------------------------------------------------
# Stage 1.5: Entity Resolution
# ---------------------------------------------------------------------------


def merge_entity_resolution(
    state: ExtractionState,
    result: EntityResolutionResult,
) -> None:
    """Merge entity resolution results into state."""
    state.canonical_funds = result.canonical_funds
    state.fund_name_variants = result.fund_name_variants
    state.record(event(
        "understand", "entity_resolver", "completed",
        total_mentions=result.total_mentions,
        canonical_count=len(result.canonical_funds),
        duplicates_merged=result.duplicates_merged,
    ))


# ---------------------------------------------------------------------------
# Stage 2: Planning
# ---------------------------------------------------------------------------


def merge_logic(
    state: ExtractionState,
    logic: DocumentLogic,
) -> None:
    """Merge document logic analysis into state."""
    state.document_logic = logic
    state.record(event("plan", "logic", "completed"))


def merge_plan(
    state: ExtractionState,
    plan: PlannerOutput,
) -> None:
    """Merge extraction plan into state."""
    state.extraction_plan = plan
    state.record(event(
        "plan", "planner", "completed",
        total_funds=plan.total_funds,
    ))


def merge_recipes(
    state: ExtractionState,
    recipes: Any,
) -> None:
    """Merge extraction recipes into state."""
    state.recipes = recipes
    state.record(event("plan", "recipe", "completed"))


def merge_strategy(
    state: ExtractionState,
    strategy: ExtractionStrategy,
) -> None:
    """Record an extraction strategy decision as an event.

    The strategy is used by the orchestrator to configure downstream
    agents but does not have a dedicated state field — it is recorded
    in the event log only.
    """
    state.record(event(
        "plan", "assembler", "decision",
        mode=strategy.mode,
        notes=strategy.notes,
    ))


# ---------------------------------------------------------------------------
# Stage 3: Extraction
# ---------------------------------------------------------------------------


def merge_umbrella(
    state: ExtractionState,
    umbrella_data: dict,
) -> None:
    """Merge umbrella-level extracted data into state."""
    state.umbrella_data = umbrella_data
    state.record(event("extract", "umbrella_extractor", "completed"))


def merge_fund_extraction(
    state: ExtractionState,
    result: FundExtractionResult,
) -> None:
    """Merge a single fund's extraction result into state.

    Appends the fund data dict and extends the critic results list.
    """
    state.funds_data.append(result.fund_data)
    state.critic_results.extend(result.critic_results)
    state.record(event(
        "extract", "fund_extractor", "completed",
        fund_name=result.fund_name,
    ))


# ---------------------------------------------------------------------------
# Stage 4: Assemble / Recovery
# ---------------------------------------------------------------------------


def merge_failure_recovery(
    state: ExtractionState,
    result: ResolverResult,
) -> None:
    """Merge failure recovery results, replacing funds_data entirely."""
    state.funds_data = result.funds_data
    state.record(event(
        "assemble", "failure_recovery", "completed",
        total_actionable=result.total_actionable,
        resolved_count=result.resolved_count,
        upgraded_to_typed=result.upgraded_to_typed,
        still_failed=result.still_failed,
    ))

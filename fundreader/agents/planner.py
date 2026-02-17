"""Planner agent -- synthesizes exploration notes into an extraction plan.

The planner exists so each downstream reader agent gets a focused context
window containing only the pages relevant to its fund.  Without planning,
the reader would have to scan the entire document, wasting tokens and
increasing the chance of cross-fund confusion.

It synthesizes exploration notes into a concrete extraction plan: a list of
funds, the page ranges each fund lives on, and pointers to any consolidated
tables (ISIN / fee) that should be parsed once and looked up per fund.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fundreader.core.fund_names import FundNameMapping
from fundreader.domain.page_selection import (
    compress_exploration_notes,
    enrich_plan_with_pages,
    normalize_plan_fund_names,
)
from fundreader.prompts.planner_prompt import (
    PLANNER_SYSTEM_PROMPT,
    build_planner_prompt,
)
from fundreader.pydantic_models.planning_models import (
    FundExtractionTask,
    PlannerOutput,
)

if TYPE_CHECKING:
    from fundreader.agents.types import AgentConfig, AgentResources
    from fundreader.pydantic_models.exploration_models import (
        DocumentSkeleton,
        ExplorationNotes,
    )

logger = logging.getLogger(__name__)


async def create_plan(
    exploration_notes: list[ExplorationNotes],
    canonical_funds: list[str],
    skeleton: DocumentSkeleton | None,
    fund_name_variants: dict[str, str],
    resources: AgentResources,
    config: AgentConfig,
) -> PlannerOutput:
    """Create an extraction plan from exploration notes.

    This is the main entry point for the planner agent.  It:
    1. Builds compact context from exploration notes and skeleton.
    2. Calls the LLM with the planner prompt to generate a raw plan.
    3. Parses the response into a ``PlannerOutput``.
    4. Normalizes fund names using the canonical fund list.
    5. Ensures every canonical fund has a task (even if the LLM missed it).
    6. Enriches the plan with computed page ranges via ``page_selection``.

    Args:
        exploration_notes: All exploration notes from the exploration phase.
        canonical_funds: Authoritative deduplicated fund list from entity
            resolution.
        skeleton: Document skeleton with TOC-derived section boundaries
            (may be ``None`` if no TOC was found).
        fund_name_variants: Mapping from every observed fund name variant
            to its canonical form.
        resources: Shared pipeline resources (LLM client, PDF reader, etc.).
        config: Agent configuration (model names, concurrency settings).

    Returns:
        ``PlannerOutput`` with fund tasks, page assignments, broadcast
        tables, and umbrella page list.
    """
    total_pages = resources.pdf.page_count

    # 1. Build compact context for the LLM
    notes_json = compress_exploration_notes(exploration_notes)

    # 2. Build the name mapping used for normalization
    name_mapping = FundNameMapping(
        canonical_names=canonical_funds,
        name_to_canonical=fund_name_variants,
        duplicates_found=len(fund_name_variants) - len(canonical_funds),
    )

    # 3. Call LLM to generate the raw extraction plan
    try:
        async with resources.semaphore:
            plan = await resources.llm.complete_structured(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=build_planner_prompt(
                    notes_json, total_pages, len(exploration_notes)
                ),
                model=config.planner_model,
                response_model=PlannerOutput,
                agent="planner",
            )

        # 4. Normalize fund names using entity resolution results
        plan = normalize_plan_fund_names(plan, name_mapping)

        # 5. Ensure ALL canonical funds have tasks (planner may have missed some)
        _ensure_all_funds_have_tasks(plan, canonical_funds)

    except Exception as e:
        logger.error("Planner LLM call failed: %s", e)
        plan = _build_fallback_plan(
            canonical_funds, name_mapping, error=e
        )

    # 6. Enrich with computed page ranges from skeleton / page_index
    plan = enrich_plan_with_pages(
        plan,
        exploration_notes,
        total_pages,
        skeleton=skeleton,
    )

    return plan


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_all_funds_have_tasks(
    plan: PlannerOutput,
    canonical_funds: list[str],
) -> None:
    """Ensure every canonical fund appears in the plan.

    The LLM may miss funds or use variant names that were not mapped back.
    This function adds stub tasks for any missing funds and keeps
    ``fund_names`` / ``total_funds`` in sync.

    Mutates *plan* in place.
    """
    existing_task_funds = {task.fund_name for task in plan.fund_tasks}

    for fund_name in canonical_funds:
        if fund_name not in existing_task_funds:
            plan.fund_tasks.append(
                FundExtractionTask(
                    fund_name=fund_name,
                    dedicated_pages=[],
                )
            )
        if fund_name not in plan.fund_names:
            plan.fund_names.append(fund_name)

    plan.total_funds = len(plan.fund_names)


def _build_fallback_plan(
    canonical_funds: list[str],
    name_mapping: FundNameMapping,
    *,
    error: Exception,
) -> PlannerOutput:
    """Build a minimal plan when the LLM call fails.

    Ensures downstream phases still have a valid ``PlannerOutput`` to
    work with, even if page assignments are empty (they will be filled
    in by ``enrich_plan_with_pages``).
    """
    return PlannerOutput(
        umbrella_name="Unknown",
        total_funds=len(canonical_funds),
        fund_names=list(canonical_funds),
        umbrella_pages=[1, 2, 3],
        fund_tasks=[
            FundExtractionTask(fund_name=name, dedicated_pages=[])
            for name in canonical_funds
        ],
        fund_name_variants=name_mapping.name_to_canonical,
        observations=[f"Planner error: {error}"],
    )

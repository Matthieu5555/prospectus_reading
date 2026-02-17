"""LLM decision points for the orchestrator.

The orchestrator's stage flow is deterministic, but it consults the LLM between
stages for strategy selection, quality assessment, final acceptance gating, and
error recovery -- decisions where human-like judgment matters.
"""

from __future__ import annotations

import json
import logging
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.agents.types import (
        AgentResources,
        AgentConfig,
        OrchestratorDecision,
        ExtractionStrategy,
        FundExtractionResult,
    )
    from fundreader.state import ExtractionState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _parse_decision(
    response_content: Any,
    default_action: str,
) -> OrchestratorDecision:
    """Parse an LLM response into an OrchestratorDecision.

    Handles both pre-parsed dicts (from LLMClient) and raw strings.
    Falls back to *default_action* on any parse failure.
    """
    from fundreader.agents.types import OrchestratorDecision

    try:
        if isinstance(response_content, str):
            data = json.loads(response_content)
        elif isinstance(response_content, dict):
            data = response_content
        else:
            raise TypeError(f"Unexpected response type: {type(response_content)}")

        action = data.get("action", default_action)
        # Validate action is one of the allowed literals
        allowed = {"proceed", "retry_agent", "skip_stage", "adjust_strategy", "abort"}
        if action not in allowed:
            logger.warning("Unknown action '%s', defaulting to '%s'", action, default_action)
            action = default_action

        return OrchestratorDecision(
            action=action,
            target_agent=data.get("target_agent"),
            parameters=data.get("parameters", {}),
            reasoning=data.get("reasoning", ""),
        )
    except Exception:
        logger.warning(
            "Failed to parse orchestrator decision, defaulting to '%s'",
            default_action,
            exc_info=True,
        )
        return OrchestratorDecision(
            action=default_action,
            reasoning=f"Parse failure — defaulted to {default_action}",
        )


# ---------------------------------------------------------------------------
# 1. Strategy selection (after document understanding)
# ---------------------------------------------------------------------------


async def decide_strategy(
    state: ExtractionState,
    resources: AgentResources,
    config: AgentConfig,
) -> ExtractionStrategy:
    """Choose an extraction strategy based on document understanding results.

    Called after skeleton, table scan, external-ref scan, exploration, and
    entity resolution are complete.
    """
    from fundreader.agents.types import ExtractionStrategy

    system_prompt = (
        "You are a pipeline orchestrator for UCITS fund prospectus extraction.\n"
        "Based on the document analysis below, choose an extraction strategy.\n\n"
        "Rules:\n"
        '- "standard": Normal extraction with critic verification\n'
        '- "defensive": For complex docs (>200 pages, >20 funds, or many external refs). '
        "Use larger chunks, more retries.\n"
        '- "minimal": For simple docs (<50 pages, <5 funds). '
        "Skip broadcast tables, reduce gleaning.\n\n"
        "Respond in JSON: "
        '{"mode": "standard"|"defensive"|"minimal", '
        '"chunk_size_override": null|int, '
        '"skip_critic": bool, '
        '"skip_broadcast": bool, '
        '"max_retries": 1|2|3, '
        '"notes": "reasoning"}'
    )

    total_pages = resources.pdf.total_pages
    num_funds = len(state.canonical_funds)
    has_skeleton = state.skeleton is not None
    num_tables = len(state.scanned_tables)
    num_external_refs = len(state.external_refs)
    num_exploration_chunks = len(state.exploration_notes)

    user_prompt = (
        f"Document analysis summary:\n"
        f"- Total pages: {total_pages}\n"
        f"- Funds found: {num_funds}\n"
        f"- Skeleton found: {has_skeleton}\n"
        f"- Tables scanned: {num_tables}\n"
        f"- External references: {num_external_refs}\n"
        f"- Exploration chunks: {num_exploration_chunks}\n"
    )

    try:
        async with resources.semaphore:
            response = await resources.llm.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=config.fast_model,
                agent="orchestrator",
            )

        data = response.content if isinstance(response.content, dict) else {}

        strategy = ExtractionStrategy(
            mode=data.get("mode", "standard"),
            chunk_size_override=data.get("chunk_size_override"),
            skip_critic=bool(data.get("skip_critic", False)),
            skip_broadcast=bool(data.get("skip_broadcast", False)),
            max_retries=int(data.get("max_retries", 1)),
            notes=data.get("notes", ""),
        )
        logger.info("Strategy decided: mode=%s (%s)", strategy.mode, strategy.notes)
        return strategy

    except Exception:
        logger.warning("Strategy decision failed, using default (standard)", exc_info=True)
        return ExtractionStrategy()


# ---------------------------------------------------------------------------
# 2. Quality assessment (after fund extraction)
# ---------------------------------------------------------------------------


async def assess_quality(
    state: ExtractionState,
    fund_results: list[FundExtractionResult],
    resources: AgentResources,
    config: AgentConfig,
) -> OrchestratorDecision:
    """Assess extraction quality and decide whether to proceed, retry, or abort.

    Called after the fund-extraction stage completes for all funds.
    """
    system_prompt = (
        "You are assessing extraction quality for a UCITS fund prospectus.\n"
        "Review the extraction summary and decide what to do.\n\n"
        "Rules:\n"
        '- "proceed": Quality is acceptable (>70% fields found per fund on average)\n'
        '- "retry_agent": One or more funds have >50% NOT_FOUND. '
        "Specify which funds to retry in parameters.retry_funds (list of fund names).\n"
        '- "abort": Clearly broken extraction (>80% NOT_FOUND across all funds)\n\n'
        "Never retry more than once. If this is already a retry, always proceed.\n\n"
        "Respond in JSON: "
        '{"action": "proceed"|"retry_agent"|"abort", '
        '"target_agent": "fund_extractor"|null, '
        '"parameters": {}, '
        '"reasoning": "..."}'
    )

    # Build per-fund summaries
    fund_summaries: list[str] = []
    for fr in fund_results:
        total_fields = len(fr.fund_data)
        not_found = sum(
            1
            for v in fr.fund_data.values()
            if isinstance(v, str) and "NOT_FOUND" in v
        )
        critic_count = len(fr.critic_results)
        fund_summaries.append(
            f"  - {fr.fund_name}: {not_found}/{total_fields} NOT_FOUND, "
            f"{critic_count} critic checks"
        )

    user_prompt = (
        f"Extraction summary:\n"
        f"- Total funds extracted: {len(fund_results)}\n"
        f"Per-fund breakdown:\n" + "\n".join(fund_summaries) + "\n"
    )

    try:
        async with resources.semaphore:
            response = await resources.llm.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=config.fast_model,
                agent="orchestrator",
            )

        content = response.content if isinstance(response.content, dict) else response.raw_content
        decision = _parse_decision(content, default_action="proceed")
        logger.info("Quality assessment: %s (%s)", decision.action, decision.reasoning)
        return decision

    except Exception:
        logger.warning("Quality assessment failed, defaulting to proceed", exc_info=True)
        from fundreader.agents.types import OrchestratorDecision

        return OrchestratorDecision(
            action="proceed",
            reasoning="Quality assessment LLM call failed — defaulted to proceed",
        )


# ---------------------------------------------------------------------------
# 3. Final quality gate (after assembly)
# ---------------------------------------------------------------------------


async def final_quality_gate(
    state: ExtractionState,
    resources: AgentResources,
    config: AgentConfig,
) -> OrchestratorDecision:
    """Final quality check after output assembly.

    Called after all funds are assembled into the final output structure.
    """
    system_prompt = (
        "You are the final quality gate for a UCITS fund prospectus extraction.\n"
        "Review the overall extraction quality and decide if the output is acceptable.\n\n"
        "Rules:\n"
        '- "proceed": Output is acceptable, publish it\n'
        '- "retry_agent": Specific funds need re-extraction. '
        "Only if <3 funds are problematic.\n"
        '- "abort": Extraction is fundamentally broken\n\n'
        "Respond in JSON: "
        '{"action": "proceed"|"retry_agent"|"abort", '
        '"target_agent": null, '
        '"parameters": {}, '
        '"reasoning": "..."}'
    )

    # Compute overall NOT_FOUND rate
    total_fields = 0
    total_not_found = 0
    for fund in state.funds_data:
        for v in fund.values():
            total_fields += 1
            if isinstance(v, str) and "NOT_FOUND" in v:
                total_not_found += 1

    not_found_rate = (total_not_found / total_fields * 100) if total_fields else 0.0

    # Resolver stats
    resolver_info = "none"
    if hasattr(state, "resolver_result") and state.resolver_result is not None:
        rr = state.resolver_result
        resolver_info = (
            f"resolved {rr.resolved_count}/{rr.total_actionable}, "
            f"still_failed={rr.still_failed}"
        )

    user_prompt = (
        f"Final quality summary:\n"
        f"- Total funds: {len(state.funds_data)}\n"
        f"- Total fields: {total_fields}\n"
        f"- NOT_FOUND fields: {total_not_found} ({not_found_rate:.1f}%)\n"
        f"- Resolver stats: {resolver_info}\n"
    )

    try:
        async with resources.semaphore:
            response = await resources.llm.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=config.fast_model,
                agent="orchestrator",
            )

        content = response.content if isinstance(response.content, dict) else response.raw_content
        decision = _parse_decision(content, default_action="proceed")
        logger.info("Final quality gate: %s (%s)", decision.action, decision.reasoning)
        return decision

    except Exception:
        logger.warning("Final quality gate failed, defaulting to proceed", exc_info=True)
        from fundreader.agents.types import OrchestratorDecision

        return OrchestratorDecision(
            action="proceed",
            reasoning="Final quality gate LLM call failed — defaulted to proceed",
        )


# ---------------------------------------------------------------------------
# 4. Error classification
# ---------------------------------------------------------------------------


async def classify_error(
    error: Exception,
    agent_name: str,
    retry_count: int,
    resources: AgentResources,
    config: AgentConfig,
) -> OrchestratorDecision:
    """Classify a pipeline error and decide recovery action.

    Called when any agent raises an unhandled exception.
    """
    system_prompt = (
        "You are classifying a pipeline error to decide recovery action.\n\n"
        "Rules:\n"
        '- "retry_agent": Transient errors (timeout, rate limit, parse error). Max 2 retries.\n'
        '- "skip_stage": Non-critical agent failed (e.g., critic, external_refs). '
        "Can continue without.\n"
        '- "abort": Critical failure (PDF unreadable, no funds found, auth error)\n'
        "- If retry_count >= 2, never retry — either skip or abort.\n\n"
        "Respond in JSON: "
        '{"action": "retry_agent"|"skip_stage"|"abort", '
        '"target_agent": "...", '
        '"parameters": {}, '
        '"reasoning": "..."}'
    )

    user_prompt = (
        f"Error details:\n"
        f"- Agent: {agent_name}\n"
        f"- Error type: {type(error).__name__}\n"
        f"- Error message: {str(error)[:500]}\n"
        f"- Retry count so far: {retry_count}\n"
    )

    try:
        async with resources.semaphore:
            response = await resources.llm.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=config.fast_model,
                agent="orchestrator",
            )

        content = response.content if isinstance(response.content, dict) else response.raw_content
        # Default depends on retry count
        fallback = "retry_agent" if retry_count < 2 else "abort"
        decision = _parse_decision(content, default_action=fallback)
        logger.info(
            "Error classified for %s (retry #%d): %s (%s)",
            agent_name,
            retry_count,
            decision.action,
            decision.reasoning,
        )
        return decision

    except Exception:
        from fundreader.agents.types import OrchestratorDecision

        if retry_count < 2:
            logger.warning(
                "Error classification failed for %s, defaulting to retry",
                agent_name,
                exc_info=True,
            )
            return OrchestratorDecision(
                action="retry_agent",
                target_agent=agent_name,
                reasoning="Error classification LLM call failed — defaulted to retry",
            )
        else:
            logger.warning(
                "Error classification failed for %s (retries exhausted), defaulting to abort",
                agent_name,
                exc_info=True,
            )
            return OrchestratorDecision(
                action="abort",
                target_agent=agent_name,
                reasoning="Error classification LLM call failed and retries exhausted — defaulted to abort",
            )

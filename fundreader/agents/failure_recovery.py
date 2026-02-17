"""Failure recovery agent -- resolves NOT_FOUND fields via targeted re-extraction.

Runs after the main extraction phase to recover fields that were not found, using
specialized pattern-matching resolvers and knowledge-base lookups. Fields that
remain unresolved are upgraded to typed NOT_FOUND reasons for downstream reporting.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from typing import Any, TYPE_CHECKING

from fundreader.core.field_searchers import get_resolver
from fundreader.core.value_helpers import get_raw_value, is_actionable_not_found
from fundreader.state import ScannedTable

if TYPE_CHECKING:
    from fundreader.agents.types import AgentConfig, AgentResources, ResolverResult
    from fundreader.core.document_knowledge import DocumentKnowledge
    from fundreader.core.pdf_reader import PDFReader

logger = logging.getLogger(__name__)

# Fields to check at the fund level
_FUND_FIELDS = [
    "investment_restrictions",
    "leverage_policy",
    "derivatives_usage",
    "benchmark",
    "currency_base",
]

# Fields to check at the share-class level
_SHARE_CLASS_FIELDS = [
    "isin",
    "management_fee",
    "ongoing_charges",
    "entry_fee",
    "exit_fee",
    "dividend_dates",
    "dividend_frequency",
    "valuation_point",
    "dealing_cutoff",
    "settlement_period",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _collect_actionable_fields(funds_data: list[dict]) -> list[dict[str, Any]]:
    """Collect all EXTRACTION_FAILED values from funds data.

    Returns a list of dicts with keys:
        type:        "fund" | "share_class"
        target:      The mutable dict (fund_data or share_class dict)
        field_name:  Field that failed
        entity_name: Human-readable name for logging
    """
    actionable: list[dict[str, Any]] = []

    for fund_data in funds_data:
        fund_name = get_raw_value(fund_data.get("name"), "Unknown")

        # Fund-level fields
        for field_name in _FUND_FIELDS:
            value = fund_data.get(field_name)
            if is_actionable_not_found(value):
                actionable.append({
                    "type": "fund",
                    "target": fund_data,
                    "field_name": field_name,
                    "entity_name": fund_name,
                })

        # Share-class-level fields
        for sc in fund_data.get("share_classes", []):
            sc_name = get_raw_value(sc.get("name"), "Unknown")
            full_name = f"{fund_name} - {sc_name}"

            for field_name in _SHARE_CLASS_FIELDS:
                value = sc.get(field_name)
                if is_actionable_not_found(value):
                    actionable.append({
                        "type": "share_class",
                        "target": sc,
                        "field_name": field_name,
                        "entity_name": full_name,
                    })

    return actionable


def _update_with_reason(
    item: dict[str, Any],
    reason: str,
    external_ref: str | None,
) -> None:
    """Update a NOT_FOUND value with a typed reason (in place)."""
    target = item["target"]
    field_name = item["field_name"]
    current = target.get(field_name)

    if isinstance(current, dict):
        current["not_found_reason"] = reason
        if external_ref:
            current["external_reference"] = external_ref
            current["rationale"] = f"Value is in {external_ref}"
    else:
        target[field_name] = {
            "value": "NOT_FOUND",
            "not_found_reason": reason,
            "external_reference": external_ref,
            "rationale": (
                f"Value is in {external_ref}" if external_ref
                else "Confirmed not in document"
            ),
            "confidence": 1.0,
        }


def _apply_resolver_result(item: dict[str, Any], result: Any) -> None:
    """Apply a resolver's ExtractedValue to the original data dict (in place)."""
    target = item["target"]
    field_name = item["field_name"]
    target[field_name] = {
        "value": result.value,
        "source_page": result.source_page,
        "source_quote": result.source_quote,
        "rationale": result.rationale,
        "confidence": result.confidence,
        "not_found_reason": (
            str(result.not_found_reason) if result.not_found_reason else None
        ),
        "external_reference": result.external_reference,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def recover_failures(
    funds_data: list[dict],
    knowledge: DocumentKnowledge,
    pdf: PDFReader,
    scanned_tables: list[ScannedTable],
    resources: AgentResources,
    config: AgentConfig,
) -> ResolverResult:
    """Attempt targeted re-extraction of NOT_FOUND fields.

    Args:
        funds_data: Extracted fund dicts (will be deep-copied, not mutated).
        knowledge: Shared document knowledge store.
        pdf: PDF reader for the current document.
        scanned_tables: Tables discovered during the table scan phase.
        resources: Shared agent resources (semaphore, logger, etc.).
        config: Agent configuration.

    Returns:
        ResolverResult with recovered funds data and statistics.
    """
    from fundreader.agents.types import ResolverResult as _ResolverResult

    # Deep-copy so we never mutate the caller's data
    funds_data = copy.deepcopy(funds_data)

    # Step 1: Collect actionable NOT_FOUND fields
    actionable = _collect_actionable_fields(funds_data)

    if not actionable:
        resources.logger.log("FailureRecovery", "No actionable NOT_FOUND fields")
        return _ResolverResult(funds_data=funds_data)

    resources.logger.log(
        "FailureRecovery",
        f"Found {len(actionable)} fields needing resolution",
    )

    # Step 2: Group by field name for efficient resolver dispatch
    by_field: dict[str, list[dict[str, Any]]] = {}
    for item in actionable:
        by_field.setdefault(item["field_name"], []).append(item)

    resolved_count = 0
    upgraded_count = 0

    # Step 3: Items without a resolver -> upgrade NOT_FOUND reason
    items_without_resolver: list[dict[str, Any]] = []

    async def _resolve_one(
        item: dict[str, Any],
        resolver: Any,
    ) -> tuple[dict[str, Any], Any, Exception | None]:
        """Run a single resolver under the shared semaphore."""
        async with resources.semaphore:
            try:
                result = await resolver.resolve(
                    item["entity_name"],
                    knowledge,
                    pdf,
                    pdf,  # search_context (same reader in v2)
                )
                return (item, result, None)
            except Exception as exc:
                return (item, None, exc)

    tasks: list[Any] = []

    for field_name, items in by_field.items():
        resolver = get_resolver(
            field_name,
            llm=resources.llm,
            model=config.reader_model,
        )
        if resolver is None:
            items_without_resolver.extend(items)
            continue

        resources.logger.log(
            "FailureRecovery",
            f"Queuing {len(items)} '{field_name}' fields for resolution",
        )
        for item in items:
            tasks.append(_resolve_one(item, resolver))

    # Step 3a: Upgrade items that have no resolver
    for item in items_without_resolver:
        suggested_reason = knowledge.suggest_not_found_reason(item["field_name"])

        external_ref: str | None = None
        if suggested_reason == "in_external_doc":
            ext = knowledge.get_external_ref_for_field(item["field_name"])
            if ext:
                external_ref = ext.external_doc

        _update_with_reason(item, suggested_reason, external_ref)
        upgraded_count += 1

    # Step 4: Run resolver tasks concurrently
    if tasks:
        resources.logger.log(
            "FailureRecovery",
            f"Running {len(tasks)} resolver tasks in parallel",
        )
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.warning("Resolver task raised: %s", result)
                continue

            item, resolver_result, error = result
            if error:
                logger.warning(
                    "Resolver failed for %s/%s: %s",
                    item["field_name"],
                    item["entity_name"],
                    error,
                )
                continue

            _apply_resolver_result(item, resolver_result)

            if resolver_result.value != "NOT_FOUND":
                resolved_count += 1
            elif (
                hasattr(resolver_result, "not_found_reason")
                and resolver_result.not_found_reason is not None
                and str(resolver_result.not_found_reason) != "extraction_failed"
            ):
                upgraded_count += 1

    still_failed = len(actionable) - resolved_count - upgraded_count

    resources.logger.log(
        "FailureRecovery",
        f"Done: {resolved_count} resolved, {upgraded_count} upgraded, "
        f"{still_failed} still failed (of {len(actionable)} total)",
    )

    return _ResolverResult(
        total_actionable=len(actionable),
        resolved_count=resolved_count,
        upgraded_to_typed=upgraded_count,
        still_failed=still_failed,
        funds_data=funds_data,
    )

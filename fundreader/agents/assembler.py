"""Assembler agent -- builds the final ProspectusGraph from extracted data.

A non-LLM agent that applies umbrella constraints to funds, converts raw
extraction dicts to typed Pydantic models with provenance, and assembles the
complete ProspectusGraph.
"""

from __future__ import annotations

from datetime import date
from typing import Any, TYPE_CHECKING

from fundreader.core.value_helpers import is_not_found
from fundreader.domain.provenance import (
    to_extracted_value,
    to_name_extracted_value,
)
from fundreader.domain.gap_filling import (
    find_umbrella_gaps,
    apply_umbrella_constraints,
)
from fundreader.pydantic_models.output import (
    Umbrella,
    SubFund,
    ShareClass,
    ProspectusGraph,
    ExtractionMetadata,
    ExternalDocReference,
    ExplorationSummary,
)

if TYPE_CHECKING:
    from fundreader.core.pipeline_logger import PipelineLogger
    from fundreader.core.document_knowledge import DocumentKnowledge
    from fundreader.pydantic_models.planning_models import PlannerOutput


# ---------------------------------------------------------------------------
# Constraint fields checked during gap filling
# ---------------------------------------------------------------------------

_CONSTRAINT_FIELDS = [
    "investment_restrictions",
    "leverage_policy",
    "derivatives_usage",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def assemble_graph(
    umbrella_data: dict,
    funds_data: list[dict],
    knowledge: DocumentKnowledge,
    plan: PlannerOutput,
    external_refs: dict[str, str] | None = None,
    logger: PipelineLogger | None = None,
) -> ProspectusGraph:
    """Assemble the final ProspectusGraph from extracted data.

    This is a NON-LLM agent: no LLM calls are made. It performs three steps:
    1. Apply umbrella constraints to funds that lack them (gap filling)
    2. Convert raw dicts to typed Pydantic models with full provenance
    3. Build the complete ProspectusGraph with metadata and audit trail

    Args:
        umbrella_data: Raw extracted umbrella-level data dict.
        funds_data: List of raw extracted fund data dicts (each with share_classes).
        knowledge: DocumentKnowledge with findings, questions, and external refs.
        plan: PlannerOutput from the planning phase.
        external_refs: Optional mapping of field_name -> external_doc for fields
            found in external documents (e.g. {"isin": "KIID"}).
        logger: Optional PipelineLogger for progress messages.

    Returns:
        Complete ProspectusGraph with all entities, provenance, and metadata.
    """

    def _log(msg: str, level: str = "info") -> None:
        if logger is not None:
            logger.log(msg, level=level)

    # ------------------------------------------------------------------
    # Step 1: Gap filling - propagate umbrella constraints to funds
    # ------------------------------------------------------------------
    umbrella_gaps = find_umbrella_gaps(
        funds_data,
        constraint_fields=_CONSTRAINT_FIELDS,
        is_not_found_fn=is_not_found,
    )

    if umbrella_gaps:
        # Build umbrella constraint values from umbrella_data
        umbrella_constraints = {
            field: umbrella_data.get(field)
            for field in umbrella_gaps
            if umbrella_data.get(field) and not is_not_found(umbrella_data.get(field))
        }
        if umbrella_constraints:
            filled = apply_umbrella_constraints(
                funds_data, umbrella_constraints, is_not_found,
            )
            _log(f"Gap filling: propagated {filled} umbrella constraints to funds")
        else:
            _log("Gap filling: umbrella gaps found but no umbrella values available")
    else:
        _log("Gap filling: no common gaps detected")

    # ------------------------------------------------------------------
    # Step 2: Convert raw dicts to typed models
    # ------------------------------------------------------------------
    umbrella = _build_umbrella(
        umbrella_data,
        default_name=plan.umbrella_name if plan else "Unknown",
    )
    subfunds = [_build_subfund(fd) for fd in funds_data]

    _log(f"Built {len(subfunds)} sub-funds with "
         f"{sum(len(sf.share_classes) for sf in subfunds)} share classes")

    # ------------------------------------------------------------------
    # Step 3: Build metadata and final graph
    # ------------------------------------------------------------------
    metadata = ExtractionMetadata(
        source_file=plan.umbrella_name if plan else "Unknown",
        total_pages=0,  # caller can update after construction
        extraction_date=date.today().isoformat(),
        extraction_version="2.0",
        agent_notes=[
            f"Funds extracted: {len(subfunds)}",
            f"Planned funds: {plan.total_funds if plan else 'N/A'}",
        ],
    )

    # Collect external references from knowledge
    ext_ref_models = _collect_external_references(knowledge)

    graph = ProspectusGraph(
        umbrella=umbrella,
        sub_funds=subfunds,
        metadata=metadata,
        external_references=ext_ref_models,
    )

    # Compute provenance stats and update metadata
    stats = _count_provenance(graph)
    graph.metadata.total_extractions = stats["total"]
    graph.metadata.high_confidence_count = stats["high_confidence"]
    graph.metadata.low_confidence_count = stats["low_confidence"]
    graph.metadata.not_found_count = stats["not_found"]

    _log(
        f"Provenance: {stats['total']} extractions, "
        f"{stats['high_confidence']} high-confidence, "
        f"{stats['not_found']} not-found"
    )

    return graph


# ---------------------------------------------------------------------------
# Model builders (private)
# ---------------------------------------------------------------------------


def _build_umbrella(umbrella_data: dict, default_name: str) -> Umbrella:
    """Build the Umbrella model from raw extracted data."""
    return Umbrella(
        name=to_name_extracted_value(umbrella_data.get("name"), default=default_name),
        legal_form=to_extracted_value(umbrella_data.get("legal_form"), "legal_form"),
        product_type=to_extracted_value(umbrella_data.get("product_type"), "product_type"),
        domicile=to_extracted_value(umbrella_data.get("domicile"), "domicile"),
        inception_date=to_extracted_value(umbrella_data.get("inception_date"), "inception_date"),
        management_company=to_extracted_value(umbrella_data.get("management_company"), "management_company"),
        depositary=to_extracted_value(umbrella_data.get("depositary"), "depositary"),
        auditor=to_extracted_value(umbrella_data.get("auditor"), "auditor"),
        regulator=to_extracted_value(umbrella_data.get("regulator"), "regulator"),
        registered_office=to_extracted_value(umbrella_data.get("registered_office"), "registered_office"),
    )


def _build_share_class(sc_data: dict) -> ShareClass:
    """Build a ShareClass model from raw extracted data."""
    from fundreader.core.constraint_parser import parse_share_class_constraints

    # Convert fields needed for constraint parsing
    currency_hedged_ev = to_extracted_value(sc_data.get("currency_hedged"), "currency_hedged")
    hedging_details_ev = to_extracted_value(sc_data.get("hedging_details"), "hedging_details")
    investor_restrictions_ev = to_extracted_value(sc_data.get("investor_restrictions"), "investor_restrictions")
    minimum_investment_ev = to_extracted_value(sc_data.get("minimum_investment"), "minimum_investment")
    minimum_holding_period_ev = to_extracted_value(sc_data.get("minimum_holding_period"), "minimum_holding_period")

    sc_constraints = parse_share_class_constraints(
        currency_hedged=currency_hedged_ev,
        hedging_details=hedging_details_ev,
        investor_restrictions=investor_restrictions_ev,
        minimum_investment=minimum_investment_ev,
        minimum_holding_period=minimum_holding_period_ev,
    )

    return ShareClass(
        name=to_name_extracted_value(sc_data.get("name"), "Unknown"),
        isin=to_extracted_value(sc_data.get("isin"), "isin"),
        currency=to_extracted_value(sc_data.get("currency"), "currency"),
        currency_hedged=currency_hedged_ev,
        hedging_details=hedging_details_ev,
        distribution_policy=to_extracted_value(sc_data.get("distribution_policy"), "distribution_policy"),
        dividend_frequency=to_extracted_value(sc_data.get("dividend_frequency"), "dividend_frequency"),
        dividend_dates=to_extracted_value(sc_data.get("dividend_dates"), "dividend_dates"),
        investor_type=to_extracted_value(sc_data.get("investor_type"), "investor_type"),
        investor_restrictions=investor_restrictions_ev,
        minimum_investment=minimum_investment_ev,
        minimum_subsequent=to_extracted_value(sc_data.get("minimum_subsequent"), "minimum_subsequent"),
        minimum_holding_period=minimum_holding_period_ev,
        management_fee=to_extracted_value(sc_data.get("management_fee"), "management_fee"),
        performance_fee=to_extracted_value(sc_data.get("performance_fee"), "performance_fee"),
        entry_fee=to_extracted_value(sc_data.get("entry_fee"), "entry_fee"),
        exit_fee=to_extracted_value(sc_data.get("exit_fee"), "exit_fee"),
        ongoing_charges=to_extracted_value(sc_data.get("ongoing_charges"), "ongoing_charges"),
        dealing_frequency=to_extracted_value(sc_data.get("dealing_frequency"), "dealing_frequency"),
        dealing_cutoff=to_extracted_value(sc_data.get("dealing_cutoff"), "dealing_cutoff"),
        valuation_point=to_extracted_value(sc_data.get("valuation_point"), "valuation_point"),
        settlement_period=to_extracted_value(sc_data.get("settlement_period"), "settlement_period"),
        listing=to_extracted_value(sc_data.get("listing"), "listing"),
        launch_date=to_extracted_value(sc_data.get("launch_date"), "launch_date"),
        constraints=sc_constraints,
    )


def _build_subfund(fund_data: dict) -> SubFund:
    """Build a SubFund model from raw extracted data with share classes."""
    from fundreader.core.constraint_parser import parse_fund_constraints

    # Build share classes
    share_classes = [
        _build_share_class(sc)
        for sc in fund_data.get("share_classes", [])
    ]

    # Convert constraint fields for parsing
    investment_restrictions_ev = to_extracted_value(
        fund_data.get("investment_restrictions"), "investment_restrictions",
    )
    leverage_policy_ev = to_extracted_value(
        fund_data.get("leverage_policy"), "leverage_policy",
    )
    derivatives_usage_ev = to_extracted_value(
        fund_data.get("derivatives_usage"), "derivatives_usage",
    )

    fund_constraints = parse_fund_constraints(
        investment_restrictions=investment_restrictions_ev,
        leverage_policy=leverage_policy_ev,
        derivatives_usage=derivatives_usage_ev,
    )

    return SubFund(
        name=to_name_extracted_value(fund_data.get("name"), "Unknown"),
        investment_objective=to_extracted_value(fund_data.get("investment_objective"), "investment_objective"),
        investment_policy=to_extracted_value(fund_data.get("investment_policy"), "investment_policy"),
        benchmark=to_extracted_value(fund_data.get("benchmark"), "benchmark"),
        benchmark_usage=to_extracted_value(fund_data.get("benchmark_usage"), "benchmark_usage"),
        asset_class=to_extracted_value(fund_data.get("asset_class"), "asset_class"),
        geographic_focus=to_extracted_value(fund_data.get("geographic_focus"), "geographic_focus"),
        sector_focus=to_extracted_value(fund_data.get("sector_focus"), "sector_focus"),
        currency_base=to_extracted_value(fund_data.get("currency_base"), "currency_base"),
        risk_profile=to_extracted_value(fund_data.get("risk_profile"), "risk_profile"),
        global_investment_restrictions=investment_restrictions_ev,
        global_leverage_policy=leverage_policy_ev,
        global_derivatives_usage=derivatives_usage_ev,
        inception_date=to_extracted_value(fund_data.get("inception_date"), "inception_date"),
        share_classes=share_classes,
        constraints=fund_constraints,
    )


# ---------------------------------------------------------------------------
# External references collector (private)
# ---------------------------------------------------------------------------


def _collect_external_references(knowledge: DocumentKnowledge) -> list[ExternalDocReference]:
    """Collect external document references from knowledge graph.

    Gathers references from knowledge.external_refs and document_inventory,
    deduplicating by (field_name, document_name).

    Args:
        knowledge: DocumentKnowledge with external references.

    Returns:
        Deduplicated list of ExternalDocReference models.
    """
    refs: list[ExternalDocReference] = []
    seen: set[tuple[str, str]] = set()

    invalid_names = {"null", "none", "unknown", ""}

    def _is_valid(name: str | None) -> bool:
        return name is not None and name.lower() not in invalid_names

    # Source 1: knowledge.external_refs
    for ref in knowledge.external_refs:
        if not _is_valid(ref.field_name):
            continue
        key = (ref.field_name, ref.external_doc)
        if key not in seen:
            seen.add(key)
            refs.append(ExternalDocReference(
                document_name=ref.external_doc,
                field_name=ref.field_name,
                entity_name=ref.entity_name,
                source_page=ref.source_page,
                source_quote=ref.source_quote,
            ))

    # Source 2: document_inventory.fields_external
    if knowledge.document_inventory:
        for ext_ref in knowledge.document_inventory.fields_external:
            if not _is_valid(ext_ref.field_name):
                continue
            key = (ext_ref.field_name, ext_ref.external_doc)
            if key not in seen:
                seen.add(key)
                refs.append(ExternalDocReference(
                    document_name=ext_ref.external_doc,
                    field_name=ext_ref.field_name,
                    entity_name=None if ext_ref.applies_to == "all" else ext_ref.applies_to,
                    source_page=ext_ref.source_page,
                    source_quote=ext_ref.source_quote,
                ))

    return refs


# ---------------------------------------------------------------------------
# Provenance statistics (private)
# ---------------------------------------------------------------------------


def _count_provenance(graph: ProspectusGraph) -> dict[str, int]:
    """Count provenance statistics across the entire graph.

    Traverses umbrella, subfunds, and share classes counting:
    - Total ExtractedValue instances
    - High/low confidence values
    - NOT_FOUND values

    Args:
        graph: Complete ProspectusGraph.

    Returns:
        Dict with keys: total, high_confidence, low_confidence, not_found.
    """
    from fundreader.pydantic_models.provenance import ExtractedValue
    from fundreader.core.config import ConfidenceThresholds

    stats: dict[str, int] = {
        "total": 0,
        "high_confidence": 0,
        "low_confidence": 0,
        "not_found": 0,
    }

    def _count_model(model: Any) -> None:
        for _, value in model:
            if isinstance(value, ExtractedValue):
                stats["total"] += 1
                if value.is_not_found:
                    stats["not_found"] += 1
                elif value.confidence >= ConfidenceThresholds.HIGH:
                    stats["high_confidence"] += 1
                elif value.confidence < ConfidenceThresholds.LOW:
                    stats["low_confidence"] += 1
            elif isinstance(value, list):
                for item in value:
                    if hasattr(item, "__iter__") and not isinstance(item, str):
                        _count_model(item)

    _count_model(graph.umbrella)
    for subfund in graph.sub_funds:
        _count_model(subfund)
        for sc in subfund.share_classes:
            _count_model(sc)

    return stats

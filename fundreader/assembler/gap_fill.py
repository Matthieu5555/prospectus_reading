"""Inherit umbrella-level fields to sub-funds lacking fund-specific values.

Pure Python — no LLM calls. Implements field inheritance from umbrella
to sub-fund level, so common fields don't need to be extracted per-fund.
"""
from __future__ import annotations

from fundreader.models.output import (
    Constraint,
    ExtractedValue,
    ProspectusGraph,
    SubFund,
    Umbrella,
)

# Fields on SubFund that can be inherited from Umbrella
_INHERITABLE_FIELDS: set[str] = set()

# Umbrella constraints with scope="umbrella" are inherited to all sub-funds
# that don't have fund-specific overrides of the same constraint type.


def gap_fill(graph: ProspectusGraph) -> ProspectusGraph:
    """Fill gaps in sub-fund data by inheriting umbrella-level values.

    Rules:
    1. Umbrella constraints (scope="umbrella") are copied to each sub-fund
       unless the sub-fund already has a constraint of the same type.
    2. If a sub-fund is missing core fields that exist at umbrella level
       (currently none defined), they would be inherited here.

    Args:
        graph: The assembled ProspectusGraph (may have gaps).

    Returns:
        New ProspectusGraph with gaps filled.
    """
    umbrella = graph.umbrella
    filled_funds: list[SubFund] = []

    for fund in graph.sub_funds:
        filled_fund = _fill_fund(fund, umbrella)
        filled_funds.append(filled_fund)

    return ProspectusGraph(
        umbrella=umbrella,
        sub_funds=filled_funds,
        metadata=graph.metadata,
    )


def _fill_fund(fund: SubFund, umbrella: Umbrella) -> SubFund:
    """Fill gaps in a single sub-fund from umbrella data."""
    new_constraints = _inherit_constraints(fund.constraints, umbrella.constraints)

    if new_constraints == fund.constraints:
        return fund

    # Rebuild fund with inherited constraints
    data = fund.model_dump()
    data["constraints"] = [c.model_dump() for c in new_constraints]
    return SubFund.model_validate(data)


def _inherit_constraints(
    fund_constraints: list[Constraint],
    umbrella_constraints: list[Constraint],
) -> list[Constraint]:
    """Inherit umbrella constraints that the fund doesn't already have.

    A constraint is considered "already present" if the fund has a constraint
    of the same type. Umbrella constraints retain their scope="umbrella" when
    inherited — they're not reclassified.
    """
    if not umbrella_constraints:
        return fund_constraints

    existing_types = {c.constraint_type for c in fund_constraints}
    inherited = [
        c for c in umbrella_constraints
        if c.scope == "umbrella" and c.constraint_type not in existing_types
    ]

    if not inherited:
        return fund_constraints

    return list(fund_constraints) + inherited

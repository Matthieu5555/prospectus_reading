"""Gap analysis and umbrella constraint propagation.

Identifies fields that are NOT_FOUND across most funds and applies extracted
umbrella-level constraints to fill those gaps. The actual LLM extraction of
constraints lives in the assembler agent; this module is pure logic.
"""

from __future__ import annotations

from typing import Any


def find_umbrella_gaps(
    funds_data: list[dict[str, Any]],
    constraint_fields: list[str],
    is_not_found_fn: Any,
    gap_threshold: float = 0.8,
) -> list[str]:
    """Identify fields that are NOT_FOUND in most funds.

    When a field is NOT_FOUND across >80% of funds, it's likely an
    umbrella-level field that should be extracted once and applied to all.

    Args:
        funds_data: Extracted data for all funds.
        constraint_fields: Fields to check (e.g. CONSTRAINT_FIELDS).
        is_not_found_fn: Function to check if a value is NOT_FOUND.
        gap_threshold: Fraction of funds that must be missing a field
            for it to be considered an umbrella-level gap. Default 0.8.

    Returns:
        List of field names that are umbrella-level gaps.
    """
    if not funds_data:
        return []

    not_found_counts: dict[str, int] = {f: 0 for f in constraint_fields}

    for fund in funds_data:
        for field_name in constraint_fields:
            if is_not_found_fn(fund.get(field_name)):
                not_found_counts[field_name] += 1

    total = len(funds_data)
    return [
        field_name
        for field_name, count in not_found_counts.items()
        if count > total * gap_threshold
    ]


def apply_umbrella_constraints(
    funds_data: list[dict[str, Any]],
    constraints: dict[str, Any],
    is_not_found_fn: Any,
) -> int:
    """Apply umbrella-level constraints to funds that lack them.

    For each fund, if a field is NOT_FOUND and we have an umbrella-level
    value for it, fill it in. This propagates umbrella constraints
    down to all sub-funds.

    Args:
        funds_data: Mutable list of fund data dicts (modified in place).
        constraints: Umbrella-level field values to propagate.
        is_not_found_fn: Function to check if a value is NOT_FOUND.

    Returns:
        Number of fields filled.
    """
    filled = 0
    for fund in funds_data:
        for field_name, value in constraints.items():
            if value and value != "NOT_FOUND":
                if is_not_found_fn(fund.get(field_name)):
                    fund[field_name] = value
                    filled += 1
    return filled

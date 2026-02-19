"""Validate assembled ProspectusGraph against Pydantic schema.

Pure Python — no LLM calls. Ensures the output is well-formed before
writing to disk. Malformed output is never serialized.
"""
from __future__ import annotations

from pydantic import ValidationError as PydanticValidationError

from fundreader.models.errors import ValidationError
from fundreader.models.output import ProspectusGraph


def validate_graph(graph: ProspectusGraph) -> ProspectusGraph:
    """Validate the ProspectusGraph passes all schema constraints.

    Performs:
    1. Pydantic re-validation (catches type errors, missing required fields)
    2. Semantic checks (confidence bounds, ISIN format, etc.)

    Args:
        graph: The assembled ProspectusGraph.

    Returns:
        The validated graph (same object if valid).

    Raises:
        ValidationError: If the graph fails validation.
    """
    # Re-validate through Pydantic
    try:
        validated = ProspectusGraph.model_validate(graph.model_dump())
    except PydanticValidationError as e:
        raise ValidationError(
            f"ProspectusGraph schema validation failed: {e.error_count()} errors",
            details=str(e),
        ) from e

    # Semantic checks
    issues = _check_semantics(validated)
    if issues:
        # Log warnings but don't fail — semantic issues are non-fatal
        validated_data = validated.model_dump()
        if validated_data.get("metadata"):
            notes = validated_data["metadata"].get("agent_notes", [])
            notes.extend(f"[validation] {issue}" for issue in issues)
            validated_data["metadata"]["agent_notes"] = notes
            validated = ProspectusGraph.model_validate(validated_data)

    return validated


def _check_semantics(graph: ProspectusGraph) -> list[str]:
    """Run semantic validation checks. Returns list of warning messages."""
    issues: list[str] = []

    # Check: at least one sub-fund
    if not graph.sub_funds:
        issues.append("No sub-funds extracted — output may be incomplete")

    # Check: umbrella has a name
    umbrella_name = graph.umbrella.name
    if isinstance(umbrella_name, str):
        if not umbrella_name.strip():
            issues.append("Umbrella name is empty")
    elif hasattr(umbrella_name, "value"):
        if not umbrella_name.value or not umbrella_name.value.strip():
            issues.append("Umbrella name value is empty")

    # Check: sub-funds have names
    for fund in graph.sub_funds:
        fund_name = fund.name
        name_str = fund_name.value if hasattr(fund_name, "value") else fund_name
        if isinstance(name_str, str) and not name_str.strip():
            issues.append(f"Sub-fund has empty name")

    # Check: ISIN format where present
    for fund in graph.sub_funds:
        for sc in fund.share_classes:
            if sc.isin is not None and hasattr(sc.isin, "value"):
                isin = sc.isin.value
                if isinstance(isin, str) and isin.strip():
                    if not _is_valid_isin_format(isin.strip()):
                        sc_name = sc.name.value if hasattr(sc.name, "value") else sc.name
                        issues.append(
                            f"Invalid ISIN format '{isin}' for share class '{sc_name}'"
                        )

    return issues


def _is_valid_isin_format(isin: str) -> bool:
    """Check if a string looks like a valid ISIN (2 letters + 10 alphanumeric)."""
    if len(isin) != 12:
        return False
    if not isin[:2].isalpha():
        return False
    if not isin[2:].isalnum():
        return False
    return True

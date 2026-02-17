"""Provenance conversion and confidence scoring.

Converts raw LLM output into typed ExtractedValue models, classifies NOT_FOUND
reasons, and computes per-field confidence scores from critic verifications.
"""

from __future__ import annotations

from typing import Any


def not_found_reason_from_string(reason_str: str | None) -> Any:
    """Parse NotFoundReason from string, defaulting to EXTRACTION_FAILED.

    Args:
        reason_str: String like "not_in_document", "in_external_doc", etc.

    Returns:
        Corresponding NotFoundReason enum value.
    """
    from fundreader.pydantic_models.provenance import NotFoundReason

    if not reason_str:
        return NotFoundReason.EXTRACTION_FAILED

    reason_map = {
        "not_in_document": NotFoundReason.NOT_IN_DOCUMENT,
        "not_applicable": NotFoundReason.NOT_APPLICABLE,
        "in_external_doc": NotFoundReason.IN_EXTERNAL_DOC,
        "inherited": NotFoundReason.INHERITED,
        "extraction_failed": NotFoundReason.EXTRACTION_FAILED,
    }
    return reason_map.get(reason_str.lower(), NotFoundReason.EXTRACTION_FAILED)


def to_name_extracted_value(
    data: dict | str | None,
    default: str = "Unknown",
) -> Any:
    """Convert name data to ExtractedValue, ensuring a usable value.

    Names are special: they should never be NOT_FOUND. This function
    ensures we always get an identifier, falling back to `default`.

    Args:
        data: Input in any format (ExtractedValue, dict, str, None).
        default: Fallback value if input is None or NOT_FOUND.

    Returns:
        ExtractedValue with the name.
    """
    from fundreader.pydantic_models.provenance import ExtractedValue, NOT_FOUND

    if data is None:
        return ExtractedValue.from_simple(default)

    if isinstance(data, ExtractedValue):
        return data

    if isinstance(data, dict) and "value" in data:
        value = data.get("value")
        if value == NOT_FOUND or not value:
            return ExtractedValue.from_simple(default)
        return ExtractedValue(
            value=value,
            source_page=data.get("source_page"),
            source_quote=data.get("source_quote"),
            rationale=data.get("rationale"),
            confidence=data.get("confidence", 1.0),
        )

    if isinstance(data, str):
        if data == NOT_FOUND or not data:
            return ExtractedValue.from_simple(default)
        return ExtractedValue.from_simple(data)

    return ExtractedValue.from_simple(default)


def to_extracted_value(
    data: dict | str | bool | int | float | None,
    field_name: str = "",
) -> Any:
    """Convert LLM output to ExtractedValue.

    Handles both provenance format (dict with "value" key) and legacy
    format (plain values). This is the main conversion function.

    Args:
        data: Input value in any supported format.
        field_name: Name of the field (for error messages).

    Returns:
        ExtractedValue instance, or None if input is None.
    """
    from fundreader.pydantic_models.provenance import ExtractedValue, NOT_FOUND

    if data is None:
        return None

    if isinstance(data, dict) and "value" in data:
        value = data.get("value")
        reason = None
        external_ref = None

        if value == NOT_FOUND:
            reason = not_found_reason_from_string(data.get("not_found_reason"))
            external_ref = data.get("external_reference")

        return ExtractedValue(
            value=value,
            source_page=data.get("source_page"),
            source_quote=data.get("source_quote"),
            rationale=data.get("rationale"),
            confidence=data.get("confidence", 1.0),
            not_found_reason=reason,
            external_reference=external_ref,
        )

    if isinstance(data, (str, bool, int, float)):
        if data == NOT_FOUND:
            return ExtractedValue.extraction_failed(f"Legacy extraction - {field_name}")
        return ExtractedValue.from_simple(data)

    return ExtractedValue.from_simple(str(data) if data else NOT_FOUND)


def compute_confidence_score(verifications: list[Any]) -> float:
    """Compute aggregate confidence score from critic verifications.

    Maps each verification's confidence level to a numeric score
    and returns the average.

    Args:
        verifications: List of FieldVerification objects with .confidence attribute.

    Returns:
        Average confidence score (0.0 to 1.0). Returns 0.0 if no verifications.
    """
    if not verifications:
        return 0.0

    score_map = {
        "high": 1.0,
        "medium": 0.7,
        "low": 0.3,
        "not_found": 0.0,
    }

    scores = [score_map.get(v.confidence, 0.5) for v in verifications]
    return sum(scores) / len(scores)

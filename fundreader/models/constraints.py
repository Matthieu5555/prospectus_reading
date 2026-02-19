"""Constraint CSV output model.

ConstraintRow is the flat representation of a constraint for CSV export.
One row per constraint, matching the CSV spec from the PRD.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ConstraintRow(BaseModel):
    """A single row in the constraint CSV output.

    Maps directly to CSV columns per the PRD spec (FR24).
    Umbrella-level constraints use fund_name="UMBRELLA".
    """
    fund_name: str = Field(
        description='Sub-fund name, or "UMBRELLA" for umbrella-level constraints',
    )
    isin: str = Field(
        default="",
        description="Primary ISIN (comma-separated if multiple)",
    )
    constraint_type: str = Field(
        description=(
            "Category: geographic_limit, asset_class_limit, leverage_limit, "
            "derivative_limit, concentration_limit, borrowing_limit, other"
        ),
    )
    constraint_text: str = Field(
        description="The rule as written in the prospectus",
    )
    numeric_value: float | None = Field(
        default=None,
        description="Extracted numeric threshold if applicable",
    )
    unit: str | None = Field(
        default=None,
        description="percent, currency, ratio, count",
    )
    comparator: Literal["min", "max", "exact", "range"] | None = Field(
        default=None,
        description="How to interpret numeric_value",
    )
    scope: Literal["umbrella", "fund", "share_class"] = Field(
        description="Where the constraint applies in the hierarchy",
    )
    source_page: int = Field(description="Page number in the PDF")
    source_quote: str = Field(description="Exact quote from the prospectus")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Extraction confidence (0.0-1.0)",
    )
    rationale: str = Field(
        description="Why this constraint applies to this fund at this scope",
    )

"""Output models for Fundreader v2.

User-facing Pydantic models representing the extracted prospectus graph.
Every field is wrapped in ExtractedValue[T] for full provenance tracking.

Hierarchy: ProspectusGraph > Umbrella > SubFund > ShareClass

Backward-compatible with v1 output structure (same field names, same nesting).
"""
from __future__ import annotations

from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


# =============================================================================
# Provenance wrapper
# =============================================================================

class ExtractedValue(BaseModel, Generic[T]):
    """Provenance wrapper for every user-facing extracted value.

    Every field in the output graph is wrapped in this model so that
    downstream consumers can trace the extraction back to its source.

    Example:
        ExtractedValue(
            value="max 10% single issuer",
            source_page=45,
            source_quote="The Sub-Fund shall not invest more than 10%...",
            confidence=0.95,
            rationale="Found in Investment Restrictions section",
        )
    """
    value: T = Field(description="The extracted value")
    source_page: int = Field(description="Page number where value was found (1-indexed)")
    source_quote: str = Field(description="Verbatim quote from the document")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Extraction confidence from 0.0 to 1.0",
    )
    rationale: str = Field(description="Why this value was extracted and how it was interpreted")


# Type alias for optional extracted fields
Extracted = ExtractedValue[Any] | None


# =============================================================================
# Constraint model
# =============================================================================

class Constraint(BaseModel):
    """A binding investment constraint with full provenance.

    Constraints are compliance rules extracted from the prospectus.
    Each carries its scope (umbrella/fund/share_class) so downstream
    systems know which portfolios the rule binds.
    """
    constraint_type: str = Field(
        description=(
            "Category: geographic_limit, asset_class_limit, leverage_limit, "
            "derivative_limit, concentration_limit, borrowing_limit, "
            "duration_limit, hedging_policy, investor_eligibility, other"
        ),
    )
    constraint_text: str = Field(
        description="The rule as written in the prospectus",
    )
    numeric_value: float | None = Field(
        default=None,
        description="Numeric threshold if applicable, e.g. 10.0 for 'max 10%'",
    )
    unit: str | None = Field(
        default=None,
        description="percent, currency, ratio, count, days, years",
    )
    comparator: Literal["min", "max", "exact", "range"] | None = Field(
        default=None,
        description="How to interpret numeric_value",
    )
    scope: Literal["umbrella", "fund", "share_class"] = Field(
        description="Which hierarchy level this constraint applies to",
    )
    source_page: int = Field(description="Page number where constraint was found")
    source_quote: str = Field(description="Verbatim quote from prospectus")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Extraction confidence",
    )
    rationale: str = Field(
        description="Why this constraint applies at this scope",
    )


# =============================================================================
# Entity models
# =============================================================================

class ShareClass(BaseModel):
    """Liability side — what investors buy.

    All fields wrapped in ExtractedValue for provenance tracking.
    """
    # Identifiers
    name: ExtractedValue[str] | str = Field(
        description="Share class identifier, e.g. 'A (acc) EUR'",
    )
    isin: Extracted = Field(
        default=None, description="ISIN code, e.g. 'LU1234567890'",
    )
    currency: Extracted = Field(
        default=None, description="Share class currency, e.g. 'EUR', 'USD'",
    )

    # Hedging
    currency_hedged: Extracted = Field(
        default=None, description="Whether currency is hedged (true/false)",
    )
    hedging_details: Extracted = Field(
        default=None, description="Hedging methodology details",
    )

    # Distribution
    distribution_policy: Extracted = Field(
        default=None, description="Accumulating or Distributing",
    )
    dividend_frequency: Extracted = Field(
        default=None, description="Quarterly, Annually, Monthly, etc.",
    )
    dividend_dates: Extracted = Field(
        default=None, description="Specific dividend payment dates",
    )

    # Investor restrictions
    investor_type: Extracted = Field(
        default=None, description="Retail, Institutional, All",
    )
    investor_restrictions: Extracted = Field(
        default=None, description="Specific investor eligibility requirements",
    )
    minimum_investment: Extracted = Field(
        default=None, description="Minimum initial investment amount",
    )
    minimum_subsequent: Extracted = Field(
        default=None, description="Minimum subsequent investment",
    )
    minimum_holding_period: Extracted = Field(
        default=None, description="Required holding period",
    )

    # Fees
    management_fee: Extracted = Field(
        default=None, description="Annual management fee percentage",
    )
    performance_fee: Extracted = Field(
        default=None, description="Performance fee if any",
    )
    entry_fee: Extracted = Field(
        default=None, description="Entry/subscription fee",
    )
    exit_fee: Extracted = Field(
        default=None, description="Exit/redemption fee",
    )
    ongoing_charges: Extracted = Field(
        default=None, description="TER/OCF - total ongoing charges",
    )

    # Dealing
    dealing_frequency: Extracted = Field(
        default=None, description="Daily, Weekly, etc.",
    )
    dealing_cutoff: Extracted = Field(
        default=None, description="Order cut-off time",
    )
    valuation_point: Extracted = Field(
        default=None, description="NAV calculation time",
    )
    settlement_period: Extracted = Field(
        default=None, description="T+1, T+2, T+3, etc.",
    )

    # Other
    listing: Extracted = Field(
        default=None, description="Stock exchange listing if any",
    )
    launch_date: Extracted = Field(
        default=None, description="Share class launch date",
    )

    # Constraints specific to this share class
    constraints: list[Constraint] = Field(
        default_factory=list,
        description="Constraints specific to this share class",
    )


class SubFund(BaseModel):
    """Asset side — the actual portfolio.

    All fields wrapped in ExtractedValue for provenance tracking.
    """
    # Identifier
    name: ExtractedValue[str] | str = Field(
        description="Sub-fund name, e.g. 'Global Bond Fund'",
    )

    # Investment strategy
    investment_objective: Extracted = Field(
        default=None, description="What the fund aims to achieve",
    )
    investment_policy: Extracted = Field(
        default=None, description="How the fund invests",
    )

    # Benchmark
    benchmark: Extracted = Field(
        default=None, description="Reference benchmark index",
    )
    benchmark_usage: Extracted = Field(
        default=None, description="Target to outperform, Tracking, Reference only",
    )

    # Classification
    asset_class: Extracted = Field(
        default=None, description="Equity, Fixed Income, Multi-Asset, Money Market",
    )
    geographic_focus: Extracted = Field(
        default=None, description="Global, Europe, US, Emerging Markets, etc.",
    )
    sector_focus: Extracted = Field(
        default=None, description="Technology, Healthcare, Financials, etc.",
    )
    currency_base: Extracted = Field(
        default=None, description="Base currency of the fund",
    )
    risk_profile: Extracted = Field(
        default=None, description="SRRI 1-7 risk rating",
    )

    # Dates
    inception_date: Extracted = Field(
        default=None, description="Fund inception date",
    )

    # Constraints at fund level
    constraints: list[Constraint] = Field(
        default_factory=list,
        description="Investment constraints binding this fund",
    )

    # Nested entities
    share_classes: list[ShareClass] = Field(default_factory=list)


class Umbrella(BaseModel):
    """Top-level legal entity.

    All fields wrapped in ExtractedValue for provenance tracking.
    """
    # Identifier
    name: ExtractedValue[str] | str = Field(
        description="Official umbrella fund name",
    )

    # Legal structure
    legal_form: Extracted = Field(
        default=None, description="SICAV, FCP, OEIC, Unit Trust",
    )
    product_type: Extracted = Field(
        default=None, description="UCITS, UCI, AIF",
    )
    domicile: Extracted = Field(
        default=None, description="Luxembourg, Ireland, France, etc.",
    )

    # Dates
    inception_date: Extracted = Field(
        default=None, description="Umbrella inception date",
    )

    # Service providers (FR20)
    management_company: Extracted = Field(
        default=None, description="Name of management company",
    )
    depositary: Extracted = Field(
        default=None, description="Name of depositary/custodian bank",
    )
    auditor: Extracted = Field(
        default=None, description="Name of auditor",
    )
    regulator: Extracted = Field(
        default=None, description="Regulatory authority",
    )
    registered_office: Extracted = Field(
        default=None, description="Registered office address",
    )

    # Umbrella-level constraints (apply to ALL sub-funds)
    constraints: list[Constraint] = Field(
        default_factory=list,
        description="Investment restrictions binding all sub-funds",
    )


# =============================================================================
# Metadata & top-level graph
# =============================================================================

class ExtractionMetadata(BaseModel):
    """Metadata about the extraction process."""
    source_file: str = Field(description="Input PDF filename")
    total_pages: int = Field(description="Total pages in PDF")
    extraction_date: str = Field(description="ISO date of extraction")
    extraction_version: str = Field(default="2.0", description="Pipeline version")
    agent_notes: list[str] = Field(
        default_factory=list, description="Notes from agents during extraction",
    )
    # Quality summary (FR29)
    field_coverage: float | None = Field(
        default=None, description="Percentage of schema fields populated",
    )
    constraint_count: int = Field(
        default=0, description="Total constraints extracted",
    )
    high_confidence_count: int = Field(
        default=0, description="Extractions with confidence >= 0.8",
    )
    low_confidence_count: int = Field(
        default=0, description="Extractions with confidence < 0.5",
    )
    # Cost (FR33)
    total_tokens: int = Field(default=0, description="Total tokens used")
    total_cost_usd: float = Field(default=0.0, description="Estimated cost in USD")


class ProspectusGraph(BaseModel):
    """Complete extracted entity graph from a prospectus.

    Top-level output model containing the full extraction result:
    Umbrella > SubFunds > ShareClasses with provenance on every field.
    """
    umbrella: Umbrella
    sub_funds: list[SubFund] = Field(default_factory=list)
    metadata: ExtractionMetadata

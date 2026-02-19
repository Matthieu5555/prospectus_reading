"""Internal pipeline stage-result models for Fundreader v2.

These models define the typed contracts between pipeline stages.
All are frozen (immutable) — agents return new instances, never mutate.
No ExtractedValue wrapping — provenance is only for user-facing output.

Stage flow:
    Cartographer  → DocumentMap
    Scout (N)     → list[ChunkExploration]
    Strategist    → ExtractionPlan
    Extractor (N) → list[FundExtraction]
    Table Reader  → list[TableExtraction]
    Critic (N)    → list[VerificationResult]
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# =============================================================================
# Stage 1: Cartographer output
# =============================================================================

class Section(BaseModel):
    """A section detected in the prospectus."""
    model_config = ConfigDict(frozen=True)

    title: str = Field(description="Section title from TOC or header detection")
    start_page: int = Field(description="First page of this section (1-indexed)")
    end_page: int = Field(description="Last page of this section (1-indexed)")
    scope: Literal["umbrella", "fund", "shared"] = Field(
        description="Whether this section applies to all funds, a specific fund, or is shared",
    )


class FundReference(BaseModel):
    """A sub-fund detected in the document with its location."""
    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Fund name as it appears in the document")
    canonical_name: str = Field(description="Deduplicated canonical fund name")
    page_ranges: list[tuple[int, int]] = Field(
        description="Page ranges where this fund is discussed [(start, end), ...]",
    )
    section_indices: list[int] = Field(
        default_factory=list,
        description="Indices into DocumentMap.sections for this fund's sections",
    )


class TableLocation(BaseModel):
    """A table detected in the document."""
    model_config = ConfigDict(frozen=True)

    page: int = Field(description="Page number where table starts")
    table_type: str = Field(
        description="Detected type: isin, fee, share_class, constraint, fund_list, other",
    )
    columns: list[str] = Field(
        default_factory=list, description="Column headers if detected",
    )


class ExternalReference(BaseModel):
    """A reference to an external document detected in the prospectus."""
    model_config = ConfigDict(frozen=True)

    document_name: str = Field(description="e.g. 'KIID', 'Annual Report', 'Supplement'")
    field_name: str = Field(description="Which field is referenced externally")
    page: int = Field(description="Page where reference was found")
    quote: str = Field(description="Verbatim reference text")


class DocumentMap(BaseModel):
    """Output of the Cartographer agent — the document's structural map.

    This is the foundation that all downstream agents use to understand
    where things are in the prospectus.
    """
    model_config = ConfigDict(frozen=True)

    page_count: int = Field(description="Total pages in the document")
    sections: list[Section] = Field(
        default_factory=list,
        description="All detected sections with scope classification",
    )
    funds_detected: list[FundReference] = Field(
        default_factory=list,
        description="All sub-funds identified with page locations",
    )
    tables: list[TableLocation] = Field(
        default_factory=list,
        description="Tables detected with page numbers and types",
    )
    external_references: list[ExternalReference] = Field(
        default_factory=list,
        description="References to external documents",
    )
    is_scanned: bool = Field(
        default=False,
        description="True if document appears to be scanned/image-only",
    )


# =============================================================================
# Stage 2: Scout output
# =============================================================================

class ChunkExploration(BaseModel):
    """Output of a Scout agent — what was found in an assigned chunk."""
    model_config = ConfigDict(frozen=True)

    chunk_range: tuple[int, int] = Field(
        description="Page range explored (start, end)",
    )
    entities_found: list[str] = Field(
        default_factory=list,
        description="Fund names, share class names, ISINs discovered",
    )
    fields_found: list[str] = Field(
        default_factory=list,
        description="Schema fields detected (e.g. 'management_fee', 'benchmark')",
    )
    tables_found: list[TableLocation] = Field(
        default_factory=list,
        description="Tables discovered in this chunk",
    )
    notes: str = Field(
        default="",
        description="Free-form observations about structure and content",
    )


# =============================================================================
# Stage 3: Strategist output
# =============================================================================

class FundAssignment(BaseModel):
    """Extraction assignment for a single fund."""
    model_config = ConfigDict(frozen=True)

    fund_name: str = Field(description="Canonical fund name")
    page_ranges: list[tuple[int, int]] = Field(
        description="Pages to extract from for this fund",
    )
    section_types: list[str] = Field(
        default_factory=list,
        description="Types of sections to process (e.g. 'investment_policy', 'constraints')",
    )
    extraction_notes: str = Field(
        default="",
        description="Strategy notes for the extractor",
    )


class ExtractionPlan(BaseModel):
    """Output of the Strategist agent — the extraction plan.

    Maps each fund to specific page ranges and extraction strategies.
    """
    model_config = ConfigDict(frozen=True)

    fund_assignments: list[FundAssignment] = Field(
        description="Per-fund extraction assignments",
    )
    umbrella_pages: list[int] = Field(
        default_factory=list,
        description="Pages containing umbrella-level information",
    )
    table_groups: list[TableLocation] = Field(
        default_factory=list,
        description="Tables to be processed by Table Reader agents",
    )
    strategy_notes: str = Field(
        default="",
        description="Overall strategy reasoning",
    )


# =============================================================================
# Stage 4: Extractor + Table Reader output
# =============================================================================

class FundExtraction(BaseModel):
    """Output of an Extractor agent — raw extraction for a single fund.

    Contains all extracted fields with provenance. The Assembler will
    merge these into the final ProspectusGraph.
    """
    model_config = ConfigDict(frozen=True)

    fund_name: str = Field(description="Canonical fund name")
    extracted_fields: dict[str, Any] = Field(
        default_factory=dict,
        description="Map of field_name to ExtractedValue-compatible dicts",
    )
    raw_constraints: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Raw constraint extractions before assembly",
    )
    share_classes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Share class extractions as dicts",
    )
    notes: str = Field(default="", description="Extraction notes")


class TableExtraction(BaseModel):
    """Output of a Table Reader agent — structured table data."""
    model_config = ConfigDict(frozen=True)

    page: int = Field(description="Page where table was found")
    headers: list[str] = Field(description="Column headers")
    rows: list[list[str]] = Field(description="Table rows as lists of cell values")
    matched_fields: dict[str, str] = Field(
        default_factory=dict,
        description="Map of header → ProspectusGraph field name",
    )
    table_type: str = Field(
        default="other",
        description="Detected type: isin, fee, share_class, constraint, other",
    )


# =============================================================================
# Stage 5: Critic output
# =============================================================================

class VerificationIssue(BaseModel):
    """A single issue found by the Critic."""
    model_config = ConfigDict(frozen=True)

    field_name: str = Field(description="Field that has an issue")
    issue_type: Literal["hallucination", "scope_error", "value_mismatch", "missing_provenance"] = Field(
        description="Category of issue",
    )
    description: str = Field(description="What's wrong")
    suggested_fix: str = Field(default="", description="How to fix it")


class VerificationResult(BaseModel):
    """Output of a Critic agent — verification of a fund's extraction."""
    model_config = ConfigDict(frozen=True)

    fund_name: str = Field(description="Fund that was verified")
    verified_fields: list[str] = Field(
        default_factory=list,
        description="Fields that passed verification",
    )
    issues_found: list[VerificationIssue] = Field(
        default_factory=list,
        description="All issues detected",
    )

    @property
    def hallucinations(self) -> list[VerificationIssue]:
        """Issues where extracted value has no corresponding source text."""
        return [i for i in self.issues_found if i.issue_type == "hallucination"]

    @property
    def scope_errors(self) -> list[VerificationIssue]:
        """Issues where constraint scope is wrong."""
        return [i for i in self.issues_found if i.issue_type == "scope_error"]

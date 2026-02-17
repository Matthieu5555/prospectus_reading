"""Pydantic models for the extraction pipeline.

Each submodule defines the data contracts for one stage of the pipeline.
The provenance module wraps every extracted value with source tracking
(page, quote, confidence). The output module defines the final hierarchical
graph that the pipeline produces. Everything in between -- exploration notes,
planning tasks, critic results -- flows through typed models that make the
data shape explicit at every stage boundary.
"""

# Provenance tracking
from fundreader.pydantic_models.provenance import (
    ExtractedValue,
    MaybeExtracted,
    NOT_FOUND,
    NotFoundReason,
)

# Exploration models
from fundreader.pydantic_models.exploration_models import (
    FundMention,
    TableDiscovery,
    CrossReference,
    PageContent,
    PageIndexEntry,
    ExplorationNotes,
    FieldPresence,
    ExternalFieldRef,
    TOCEntry,
    ExplicitAbsence,
    DocumentInventory,
    SectionInfo,
    DocumentSkeleton,
)

# Extraction models
from fundreader.pydantic_models.extraction_models import (
    RawFieldValue,
    RawShareClassData,
    RawSubFundData,
    RawUmbrellaData,
    ExtractionPhaseResult,
)

# Planning models
from fundreader.pydantic_models.planning_models import (
    PageLookup,
    FundExtractionTask,
    BroadcastTable,
    PlannerOutput,
)

# Critic models
from fundreader.pydantic_models.critic_models import (
    FieldVerification,
    CriticResult,
)

# Logic models (document structure patterns)
from fundreader.pydantic_models.logic_models import (
    ISINStrategy,
    FeeStrategy,
    CrossReferenceResolution,
    DocumentLogic,
)

# Recipe models (per-field extraction strategies)
from fundreader.pydantic_models.recipe_models import (
    SourceType,
    TableLookupSource,
    TextExtractionSource,
    CrossReferenceSource,
    InheritedSource,
    FieldStrategy,
    FundExtractionRecipe,
    ExtractionRecipeSet,
)

# Constraint models
from fundreader.pydantic_models.constraints import (
    BindingStatus,
    Constraint,
    ConstraintSet,
    FundConstraintType,
    ShareClassConstraintType,
    PREDEFINED_CONSTRAINT_TYPES,
    CONSTRAINT_FIELDS,
    CONSTRAINT_FIELD_DESCRIPTIONS,
    # Helper functions
    asset_limit,
    concentration_limit,
    leverage_limit,
    hedging_policy,
    investor_eligibility,
    minimum_investment_constraint,
    holding_period,
)

# Output models
from fundreader.pydantic_models.output import (
    Extracted,
    ShareClass,
    SubFund,
    Umbrella,
    DocumentStructure,
    TableLocation,
    ExplorationSummary,
    ExtractionMetadata,
    ExternalDocReference,
    DiscoveredField,
    SchemaSuggestion,
    ProspectusGraph,
    # Audit trail models
    AgentCostBreakdown,
    CostSummary,
    UnresolvedQuestion,
    FundPageAssignment,
    ExtractionPlanSummary,
)

__all__ = [
    # Provenance
    "ExtractedValue",
    "MaybeExtracted",
    "NOT_FOUND",
    "NotFoundReason",
    "Extracted",
    # Logic models
    "ISINStrategy",
    "FeeStrategy",
    "CrossReferenceResolution",
    "DocumentLogic",
    # Recipe models
    "SourceType",
    "TableLookupSource",
    "TextExtractionSource",
    "CrossReferenceSource",
    "InheritedSource",
    "FieldStrategy",
    "FundExtractionRecipe",
    "ExtractionRecipeSet",
    # Extraction models
    "RawFieldValue",
    # Exploration models
    "FundMention",
    "TableDiscovery",
    "CrossReference",
    "PageContent",
    "PageIndexEntry",
    "ExplorationNotes",
    "FieldPresence",
    "ExternalFieldRef",
    "TOCEntry",
    "ExplicitAbsence",
    "DocumentInventory",
    "SectionInfo",
    "DocumentSkeleton",
    # Planning models
    "PageLookup",
    "FundExtractionTask",
    "BroadcastTable",
    "PlannerOutput",
    # Critic models
    "FieldVerification",
    "CriticResult",
    # Intermediate extraction models
    "RawShareClassData",
    "RawSubFundData",
    "RawUmbrellaData",
    "ExtractionPhaseResult",
    # Constraint models
    "BindingStatus",
    "Constraint",
    "ConstraintSet",
    "FundConstraintType",
    "ShareClassConstraintType",
    "PREDEFINED_CONSTRAINT_TYPES",
    "CONSTRAINT_FIELDS",
    "CONSTRAINT_FIELD_DESCRIPTIONS",
    "asset_limit",
    "concentration_limit",
    "leverage_limit",
    "hedging_policy",
    "investor_eligibility",
    "minimum_investment_constraint",
    "holding_period",
    # Output models
    "ShareClass",
    "SubFund",
    "Umbrella",
    "DocumentStructure",
    "TableLocation",
    "ExplorationSummary",
    "ExtractionMetadata",
    "ExternalDocReference",
    "DiscoveredField",
    "SchemaSuggestion",
    "ProspectusGraph",
    # Audit trail models
    "AgentCostBreakdown",
    "CostSummary",
    "UnresolvedQuestion",
    "FundPageAssignment",
    "ExtractionPlanSummary",
]

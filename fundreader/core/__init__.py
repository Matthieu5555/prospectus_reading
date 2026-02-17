"""Core utilities for the extraction pipeline.

Modules that depend on pydantic_models are imported lazily via __getattr__
to avoid circular imports (core <-> pydantic_models).
"""

from __future__ import annotations

# --- Safe eager imports (no cross-package dependencies) ---

from fundreader.core.pdf_reader import PDFReader
from fundreader.core.config import (
    LLM_PROVIDER,
    API_KEY_ENV_VAR,
    API_KEY_ENV_VARS,
    DEFAULT_MODELS,
    SMART_MODEL,
    FAST_MODEL,
    ConfidenceThresholds,
    SearchLimits,
    PageLimits,
    ChunkingConfig,
    ExtractionConfig as ExtractionConfigConstants,
    UmbrellaConfig,
    SearchPatterns,
    LLMConfig,
    RetryConfig,
    RegexPatterns,
)
from fundreader.core.llm_client import (
    LLMClient,
    LLMResponse,
    llm_complete,
)
from fundreader.core.pipeline_logger import PipelineLogger, get_logger, reset_logger
from fundreader.core.errors import (
    ErrorSeverity,
    ErrorCategory,
    ExtractionError,
    PipelineErrors,
    llm_api_error,
    llm_parse_error,
    validation_error,
    timeout_error,
    resource_error,
)
from fundreader.core.cost_tracker import (
    CostTracker,
    CallUsage,
)


# --- Lazy imports for modules that depend on pydantic_models ---
# These are deferred to break the core <-> pydantic_models circular import.

def __getattr__(name: str):
    """Lazy import for cross-package dependent modules."""
    # Map of lazy attribute names to their (module_path, attr_name) sources
    _lazy_imports: dict[str, tuple[str, str]] = {
        # document_knowledge
        "DocumentKnowledge": ("fundreader.core.document_knowledge", "DocumentKnowledge"),
        "Finding": ("fundreader.core.document_knowledge", "Finding"),
        "FindingType": ("fundreader.core.document_knowledge", "FindingType"),
        "Question": ("fundreader.core.document_knowledge", "Question"),
        "QuestionPriority": ("fundreader.core.document_knowledge", "QuestionPriority"),
        "ExternalReference": ("fundreader.core.document_knowledge", "ExternalReference"),
        # field_strategy
        "KnowledgeContext": ("fundreader.core.field_strategy", "KnowledgeContext"),
        "FieldStrategy": ("fundreader.core.field_strategy", "FieldStrategy"),
        # graph_store
        "GraphStore": ("fundreader.core.graph_store", "GraphStore"),
        # knowledge_consolidator
        "KnowledgeConsolidator": ("fundreader.core.knowledge_consolidator", "KnowledgeConsolidator"),
        "ConflictResolution": ("fundreader.core.knowledge_consolidator", "ConflictResolution"),
        "EntityMerge": ("fundreader.core.knowledge_consolidator", "EntityMerge"),
        "ReconciliationReport": ("fundreader.core.knowledge_consolidator", "ReconciliationReport"),
        "SourceType": ("fundreader.core.knowledge_consolidator", "SourceType"),
        "ResolutionStrategy": ("fundreader.core.knowledge_consolidator", "ResolutionStrategy"),
        # field_searchers
        "BaseResolver": ("fundreader.core.field_searchers", "BaseResolver"),
        "ResolverResult": ("fundreader.core.field_searchers", "ResolverResult"),
        "get_resolver": ("fundreader.core.field_searchers", "get_resolver"),
        "FIELD_RESOLVERS": ("fundreader.core.field_searchers", "FIELD_RESOLVERS"),
        # constraint_parser
        "parse_fund_constraints": ("fundreader.core.constraint_parser", "parse_fund_constraints"),
        "parse_share_class_constraints": ("fundreader.core.constraint_parser", "parse_share_class_constraints"),
        # fund_names
        "FundNameMapping": ("fundreader.core.fund_names", "FundNameMapping"),
        "deduplicate_fund_names": ("fundreader.core.fund_names", "deduplicate_fund_names"),
        "deduplicate_from_exploration_notes": ("fundreader.core.fund_names", "deduplicate_from_exploration_notes"),
        "normalize_fund_name": ("fundreader.core.fund_names", "normalize_fund_name"),
        "fund_names_match": ("fundreader.core.fund_names", "fund_names_match"),
        "strip_umbrella_prefix": ("fundreader.core.fund_names", "strip_umbrella_prefix"),
        # value_helpers
        "is_not_found": ("fundreader.core.value_helpers", "is_not_found"),
        "is_actionable_not_found": ("fundreader.core.value_helpers", "is_actionable_not_found"),
        "get_raw_value": ("fundreader.core.value_helpers", "get_raw_value"),
        # umbrella_page_selector
        "UmbrellaPagePlan": ("fundreader.core.umbrella_page_selector", "UmbrellaPagePlan"),
        "select_umbrella_pages": ("fundreader.core.umbrella_page_selector", "select_umbrella_pages"),
        "validate_umbrella_pages": ("fundreader.core.umbrella_page_selector", "validate_umbrella_pages"),
        "estimate_tokens": ("fundreader.core.umbrella_page_selector", "estimate_tokens"),
        "check_token_limit": ("fundreader.core.umbrella_page_selector", "check_token_limit"),
        # pydantic_models.constraints (cross-package, must be lazy)
        "CONSTRAINT_FIELDS": ("fundreader.pydantic_models.constraints", "CONSTRAINT_FIELDS"),
        "CONSTRAINT_FIELD_DESCRIPTIONS": ("fundreader.pydantic_models.constraints", "CONSTRAINT_FIELD_DESCRIPTIONS"),
        # smart_chunker
        "create_smart_chunks": ("fundreader.core.smart_chunker", "create_smart_chunks"),
        "create_smart_chunks_detailed": ("fundreader.core.smart_chunker", "create_smart_chunks_detailed"),
        "skeleton_from_native_toc": ("fundreader.core.smart_chunker", "skeleton_from_native_toc"),
        "ChunkInfo": ("fundreader.core.smart_chunker", "ChunkInfo"),
        # table_extraction
        "TableExtractor": ("fundreader.core.table_extraction", "TableExtractor"),
        "ParsedTable": ("fundreader.core.table_extraction", "ParsedTable"),
    }

    if name in _lazy_imports:
        import importlib
        module_path, attr_name = _lazy_imports[name]
        module = importlib.import_module(module_path)
        value = getattr(module, attr_name)
        # Cache on the module so __getattr__ isn't called again
        globals()[name] = value
        return value

    raise AttributeError(f"module 'fundreader.core' has no attribute {name!r}")


__all__ = [
    # Configuration
    "LLM_PROVIDER", "API_KEY_ENV_VAR", "API_KEY_ENV_VARS",
    "DEFAULT_MODELS", "SMART_MODEL", "FAST_MODEL",
    "ConfidenceThresholds", "SearchLimits", "PageLimits",
    "ChunkingConfig", "ExtractionConfigConstants",
    "UmbrellaConfig", "SearchPatterns", "LLMConfig", "RetryConfig", "RegexPatterns",
    # LLM Client
    "LLMClient", "LLMResponse", "llm_complete",
    # Core classes
    "PDFReader", "PipelineLogger", "get_logger", "reset_logger",
    "ErrorSeverity", "ErrorCategory", "ExtractionError", "PipelineErrors",
    "llm_api_error", "llm_parse_error", "validation_error", "timeout_error", "resource_error",
    # Cost tracking
    "CostTracker", "CallUsage",
    # Knowledge graph (lazy)
    "DocumentKnowledge", "Finding", "FindingType",
    "Question", "QuestionPriority", "ExternalReference",
    "KnowledgeContext", "FieldStrategy",
    "GraphStore",
    "KnowledgeConsolidator", "ConflictResolution", "EntityMerge",
    "ReconciliationReport", "SourceType", "ResolutionStrategy",
    # Field searchers (lazy)
    "BaseResolver", "ResolverResult", "get_resolver", "FIELD_RESOLVERS",
    # Constraint parser (lazy)
    "parse_fund_constraints", "parse_share_class_constraints",
    # Fund names (lazy)
    "FundNameMapping", "deduplicate_fund_names", "deduplicate_from_exploration_notes",
    "normalize_fund_name", "fund_names_match", "strip_umbrella_prefix",
    # Value helpers (lazy)
    "is_not_found", "is_actionable_not_found", "get_raw_value",
    # Umbrella page selection (lazy)
    "UmbrellaPagePlan", "select_umbrella_pages", "validate_umbrella_pages",
    "estimate_tokens", "check_token_limit",
    # Field constants (lazy, cross-package)
    "CONSTRAINT_FIELDS", "CONSTRAINT_FIELD_DESCRIPTIONS",
    # Smart chunking (lazy)
    "create_smart_chunks", "create_smart_chunks_detailed", "skeleton_from_native_toc", "ChunkInfo",
    # Table extraction (lazy)
    "TableExtractor", "ParsedTable",
]

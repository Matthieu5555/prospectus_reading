"""Structured error types for Fundreader v2.

Exception hierarchy:
    FundreaderError (base)
    ├── ExtractionError  - agent-level failure with typed error_type
    └── ValidationError  - Pydantic schema violation
"""
from enum import Enum


class ErrorType(Enum):
    """Machine-readable extraction error categories."""
    SCANNED_PDF = "scanned_pdf"
    UNMAPPABLE_STRUCTURE = "unmappable_structure"
    RATE_LIMIT = "rate_limit"
    CONTEXT_OVERFLOW = "context_overflow"
    MODEL_ERROR = "model_error"


class FundreaderError(Exception):
    """Base exception for all Fundreader errors."""


class ExtractionError(FundreaderError):
    """Failure during agent-level extraction.

    Attributes:
        fund_name: Fund being extracted when error occurred, or None.
        agent: Name of the agent that raised the error.
        stage: Pipeline stage name.
        error_type: Machine-readable category.
    """

    def __init__(
        self,
        message: str,
        *,
        fund_name: str | None = None,
        agent: str = "",
        stage: str = "",
        error_type: ErrorType = ErrorType.MODEL_ERROR,
    ) -> None:
        super().__init__(message)
        self.fund_name = fund_name
        self.agent = agent
        self.stage = stage
        self.error_type = error_type

    def __repr__(self) -> str:
        return (
            f"ExtractionError({self.args[0]!r}, "
            f"fund_name={self.fund_name!r}, agent={self.agent!r}, "
            f"stage={self.stage!r}, error_type={self.error_type!r})"
        )


class ValidationError(FundreaderError):
    """Pydantic schema violation during output assembly."""

    def __init__(self, message: str, *, details: str = "") -> None:
        super().__init__(message)
        self.details = details

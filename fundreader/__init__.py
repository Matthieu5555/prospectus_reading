"""Fundreader v2 — UCITS prospectus extraction library.

Public API:
    extract(pdf_path, config=None) -> ExtractResult
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.models.output import ProspectusGraph
    from fundreader.models.constraints import ConstraintRow

__version__ = "2.0.0"
__all__ = ["extract", "ExtractResult", "__version__"]


class ExtractResult:
    """Result of a fundreader extraction run.

    Attributes:
        graph: The extracted ProspectusGraph.
        constraints: Flat list of ConstraintRow objects for CSV export.
        report: Extraction metadata (cost, coverage, errors).
    """

    def __init__(
        self,
        graph: ProspectusGraph,
        constraints: list[ConstraintRow],
        report: dict,
    ) -> None:
        self.graph = graph
        self.constraints = constraints
        self.report = report


async def extract(
    pdf_path: str | Path,
    config: object | None = None,
) -> ExtractResult:
    """Extract structured data from a UCITS fund prospectus.

    Args:
        pdf_path: Path to the PDF file.
        config: Optional RuntimeConfig to override defaults.

    Returns:
        ExtractResult with graph, constraints, and report.

    Raises:
        NotImplementedError: Until the pipeline is implemented.
    """
    raise NotImplementedError(
        "fundreader.extract() is not yet implemented. "
        "This stub will be replaced in Epic 3."
    )

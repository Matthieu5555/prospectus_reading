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
    """
    from fundreader.assembler.constraints import extract_constraints
    from fundreader.orchestrator.engine import run_extraction
    from fundreader.orchestrator.state import RuntimeConfig

    if config is not None and not isinstance(config, RuntimeConfig):
        raise TypeError(f"config must be RuntimeConfig, got {type(config)}")

    graph = await run_extraction(pdf_path, config)

    # Build flat constraint list for CSV export
    constraints = extract_constraints(graph)

    # Build report
    report = {
        "source_file": graph.metadata.source_file,
        "total_pages": graph.metadata.total_pages,
        "sub_funds": len(graph.sub_funds),
        "share_classes": sum(len(f.share_classes) for f in graph.sub_funds),
        "constraints": len(constraints),
        "field_coverage": graph.metadata.field_coverage,
        "total_cost_usd": graph.metadata.total_cost_usd,
    }

    return ExtractResult(graph=graph, constraints=constraints, report=report)

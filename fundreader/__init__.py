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
    from fundreader.models.constraints import ConstraintRow
    from fundreader.models.output import Constraint
    from fundreader.orchestrator.engine import run_extraction
    from fundreader.orchestrator.state import RuntimeConfig

    if config is not None and not isinstance(config, RuntimeConfig):
        raise TypeError(f"config must be RuntimeConfig, got {type(config)}")

    graph = await run_extraction(pdf_path, config)

    # Build flat constraint list for CSV export
    constraints: list[ConstraintRow] = []
    for fund in graph.sub_funds:
        fund_name = fund.name.value if hasattr(fund.name, "value") else fund.name
        _add_constraints(constraints, fund.constraints, fund_name, "")
        for sc in fund.share_classes:
            sc_name = sc.name.value if hasattr(sc.name, "value") else sc.name
            isin = sc.isin.value if sc.isin and hasattr(sc.isin, "value") else ""
            _add_constraints(constraints, sc.constraints, fund_name, isin)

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


def _add_constraints(
    rows: list,
    constraints: list,
    fund_name: str,
    isin: str,
) -> None:
    """Convert Constraint models to ConstraintRow for CSV export."""
    from fundreader.models.constraints import ConstraintRow

    for c in constraints:
        rows.append(ConstraintRow(
            fund_name=fund_name,
            isin=isin,
            constraint_type=c.constraint_type,
            constraint_text=c.constraint_text,
            numeric_value=c.numeric_value,
            unit=c.unit,
            comparator=c.comparator,
            scope=c.scope,
            source_page=c.source_page,
            source_quote=c.source_quote,
            confidence=c.confidence,
            rationale=c.rationale,
        ))

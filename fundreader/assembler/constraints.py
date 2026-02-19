"""Generate constraint CSV from ProspectusGraph.

Pure Python — no LLM calls. Flattens the constraint hierarchy into
ConstraintRow objects for CSV export (RFC 4180, Excel-compatible).
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

from fundreader.models.constraints import ConstraintRow
from fundreader.models.output import ProspectusGraph


def extract_constraints(graph: ProspectusGraph) -> list[ConstraintRow]:
    """Flatten all constraints from the ProspectusGraph into CSV rows.

    Traverses: Umbrella → SubFunds → ShareClasses, collecting constraints
    at each level with appropriate fund_name and ISIN context.

    Args:
        graph: The validated ProspectusGraph.

    Returns:
        List of ConstraintRow objects, one per constraint.
    """
    rows: list[ConstraintRow] = []

    # Umbrella-level constraints
    for c in graph.umbrella.constraints:
        rows.append(ConstraintRow(
            fund_name="UMBRELLA",
            isin="",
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

    # Sub-fund and share-class constraints
    for fund in graph.sub_funds:
        fund_name = fund.name.value if hasattr(fund.name, "value") else fund.name

        for c in fund.constraints:
            rows.append(ConstraintRow(
                fund_name=fund_name,
                isin="",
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

        for sc in fund.share_classes:
            isin = ""
            if sc.isin and hasattr(sc.isin, "value") and sc.isin.value:
                isin = sc.isin.value

            for c in sc.constraints:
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

    return rows


def write_csv(rows: list[ConstraintRow], path: Path) -> None:
    """Write constraint rows to a CSV file (RFC 4180).

    Args:
        rows: List of ConstraintRow objects.
        path: Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(ConstraintRow.model_fields.keys()),
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())


def to_csv_string(rows: list[ConstraintRow]) -> str:
    """Serialize constraint rows to a CSV string.

    Args:
        rows: List of ConstraintRow objects.

    Returns:
        CSV-formatted string.
    """
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=list(ConstraintRow.model_fields.keys()),
        quoting=csv.QUOTE_ALL,
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row.model_dump())
    return buf.getvalue()

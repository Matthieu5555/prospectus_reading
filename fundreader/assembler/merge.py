"""Merge FundExtractions and TableExtractions, deduplicating on (fund, field, page).

Pure Python — no LLM calls. Takes raw extraction results and combines them
into a unified dict per fund with all fields and share classes.
"""
from __future__ import annotations

from fundreader.models.internal import FundExtraction, TableExtraction


def merge_extractions(
    fund_extractions: list[FundExtraction],
    table_extractions: list[TableExtraction],
) -> list[dict]:
    """Merge fund extractions with table data into unified per-fund dicts.

    Strategy:
    1. Start with each FundExtraction's extracted_fields, constraints, share_classes.
    2. For each TableExtraction, match rows to funds and enrich share classes
       (ISINs, fees, etc.) or fund-level fields.
    3. Deduplicate: if the same field appears from both agent and table,
       keep the higher-confidence one.

    Args:
        fund_extractions: Per-fund extraction results from Extractor agents.
        table_extractions: Structured table data from Table Reader agents.

    Returns:
        List of merged fund dicts, each with:
            fund_name, extracted_fields, raw_constraints, share_classes, notes
    """
    # Build per-fund lookup
    funds: dict[str, dict] = {}
    for fe in fund_extractions:
        funds[fe.fund_name] = {
            "fund_name": fe.fund_name,
            "extracted_fields": dict(fe.extracted_fields),
            "raw_constraints": list(fe.raw_constraints),
            "share_classes": list(fe.share_classes),
            "notes": fe.notes,
        }

    # Enrich from table extractions
    for te in table_extractions:
        _merge_table_into_funds(funds, te)

    return list(funds.values())


def _merge_table_into_funds(
    funds: dict[str, dict],
    table: TableExtraction,
) -> None:
    """Merge a single TableExtraction into the fund dicts.

    Maps table rows to funds based on fund_name column matching.
    Enriches share classes with ISINs, fees, and other tabular data.
    """
    if not table.rows or not table.headers:
        return

    # Find the fund_name column index
    fund_col = _find_column(table.matched_fields, "fund_name")
    share_class_col = _find_column(table.matched_fields, "share_class_name")

    for row in table.rows:
        if len(row) != len(table.headers):
            continue

        # Determine which fund this row belongs to
        fund_name = _match_fund(row, fund_col, funds)
        if not fund_name:
            continue

        fund = funds[fund_name]

        if table.table_type in ("isin", "fee", "share_class"):
            _enrich_share_class(fund, row, table, share_class_col)
        elif table.table_type == "constraint":
            _enrich_constraint(fund, row, table)
        else:
            _enrich_fields(fund, row, table)


def _find_column(matched_fields: dict[str, str], field_name: str) -> int | None:
    """Find column index for a matched field name."""
    for i, (header, matched) in enumerate(matched_fields.items()):
        if matched == field_name:
            return i
    return None


def _match_fund(
    row: list[str],
    fund_col: int | None,
    funds: dict[str, dict],
) -> str | None:
    """Match a table row to a fund by name.

    Uses fuzzy matching: checks if the fund name from the table is
    contained in (or contains) any known fund name.
    """
    if fund_col is not None and fund_col < len(row):
        cell_name = row[fund_col].strip()
        if cell_name:
            # Exact match first
            if cell_name in funds:
                return cell_name
            # Substring match
            cell_lower = cell_name.lower()
            for fname in funds:
                if cell_lower in fname.lower() or fname.lower() in cell_lower:
                    return fname
    # If no fund column, try to match against all funds from other columns
    return None


def _enrich_share_class(
    fund: dict,
    row: list[str],
    table: TableExtraction,
    share_class_col: int | None,
) -> None:
    """Enrich or add a share class from a table row."""
    # Build a dict of matched fields from this row
    row_data: dict[str, dict] = {}
    for i, header in enumerate(table.headers):
        if i >= len(row) or not row[i].strip():
            continue
        field = table.matched_fields.get(header, header)
        if field in ("fund_name", "share_class_name"):
            continue
        row_data[field] = {
            "value": row[i].strip(),
            "source_page": table.page,
            "source_quote": f"{header}: {row[i].strip()}",
            "confidence": 0.85,
            "rationale": f"From {table.table_type} table on page {table.page}",
        }

    # Get share class name from row
    sc_name = None
    if share_class_col is not None and share_class_col < len(row):
        sc_name = row[share_class_col].strip()

    if not sc_name:
        return

    # Find existing share class or create new
    existing_sc = None
    for sc in fund["share_classes"]:
        sc_ref = sc.get("name", {})
        existing_name = sc_ref.get("value", sc_ref) if isinstance(sc_ref, dict) else sc_ref
        if isinstance(existing_name, str) and _names_match(existing_name, sc_name):
            existing_sc = sc
            break

    if existing_sc:
        # Merge: table data fills gaps, doesn't overwrite higher-confidence values
        for field, val in row_data.items():
            existing_val = existing_sc.get(field)
            if existing_val is None:
                existing_sc[field] = val
            elif isinstance(existing_val, dict):
                if val.get("confidence", 0) > existing_val.get("confidence", 0):
                    existing_sc[field] = val
    else:
        # New share class from table
        new_sc = {
            "name": {
                "value": sc_name,
                "source_page": table.page,
                "source_quote": sc_name,
                "confidence": 0.90,
                "rationale": f"From {table.table_type} table on page {table.page}",
            },
        }
        new_sc.update(row_data)
        fund["share_classes"].append(new_sc)


def _enrich_constraint(fund: dict, row: list[str], table: TableExtraction) -> None:
    """Add a constraint from a table row."""
    constraint: dict = {
        "source_page": table.page,
        "confidence": 0.80,
        "rationale": f"From constraint table on page {table.page}",
    }
    for i, header in enumerate(table.headers):
        if i >= len(row) or not row[i].strip():
            continue
        field = table.matched_fields.get(header, header)
        constraint[field] = row[i].strip()

    if constraint.get("constraint_text") or constraint.get("constraint_type"):
        fund["raw_constraints"].append(constraint)


def _enrich_fields(fund: dict, row: list[str], table: TableExtraction) -> None:
    """Add generic field data from a table row."""
    for i, header in enumerate(table.headers):
        if i >= len(row) or not row[i].strip():
            continue
        field = table.matched_fields.get(header, header)
        if field in ("fund_name", "share_class_name"):
            continue
        existing = fund["extracted_fields"].get(field)
        new_val = {
            "value": row[i].strip(),
            "source_page": table.page,
            "source_quote": f"{header}: {row[i].strip()}",
            "confidence": 0.80,
            "rationale": f"From table on page {table.page}",
        }
        if existing is None:
            fund["extracted_fields"][field] = new_val
        elif isinstance(existing, dict) and new_val["confidence"] > existing.get("confidence", 0):
            fund["extracted_fields"][field] = new_val


def _names_match(a: str, b: str) -> bool:
    """Check if two names likely refer to the same entity."""
    a_lower = a.strip().lower()
    b_lower = b.strip().lower()
    return a_lower == b_lower or a_lower in b_lower or b_lower in a_lower

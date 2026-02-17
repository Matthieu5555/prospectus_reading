"""Pure domain logic for external-reference detection.

Contains vocabulary constants and heuristic functions that recognize when a
prospectus delegates field values to external documents such as KIIDs or annual
reports. The vocabulary is hand-curated from analyzing real prospectuses across
different asset managers and jurisdictions.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.state import ScannedTable

# =============================================================================
# Vocabulary constants
# =============================================================================

FIELD_KEYWORDS: dict[str, list[str]] = {
    "isin": ["isin", "isin code", "isin codes", "identifier", "identifiers"],
    "performance": [
        "performance",
        "past performance",
        "historical performance",
        "returns",
        "track record",
    ],
    "ongoing_charges": [
        "ongoing charge",
        "ongoing charges",
        "ter",
        "total expense ratio",
        "ocf",
        "ongoing cost",
    ],
    "management_fee": [
        "management fee",
        "management fees",
        "annual management charge",
        "amc",
    ],
    "entry_fee": [
        "entry fee",
        "entry charge",
        "subscription fee",
        "initial charge",
    ],
    "exit_fee": [
        "exit fee",
        "exit charge",
        "redemption fee",
        "redemption charge",
    ],
    "risk_profile": [
        "risk profile",
        "risk indicator",
        "risk level",
        "srri",
        "risk rating",
        "risk category",
    ],
    "distribution_policy": ["distribution", "dividend", "income distribution"],
    "benchmark": [
        "benchmark",
        "index",
        "reference index",
        "comparator",
        "performance comparator",
    ],
    "nav": [
        "nav",
        "net asset value",
        "nav per share",
        "unit price",
        "share price",
    ],
    "minimum_investment": [
        "minimum investment",
        "minimum subscription",
        "minimum initial",
        "investment minimum",
    ],
    "fund_size": [
        "fund size",
        "aum",
        "assets under management",
        "total assets",
        "net assets",
    ],
    "inception_date": [
        "inception",
        "launch date",
        "commencement date",
        "fund launch",
    ],
    "dealing_frequency": [
        "dealing",
        "valuation day",
        "dealing day",
        "subscription day",
        "redemption day",
    ],
    "volatility": [
        "volatility",
        "standard deviation",
        "sharpe ratio",
        "risk metrics",
    ],
}
"""Mapping of canonical field names to keyword variants used in prospectus text."""

REFERRAL_PHRASES: list[str] = [
    "see",
    "refer to",
    "refer",
    "available in",
    "available at",
    "available on",
    "found in",
    "consult",
    "published in",
    "disclosed in",
    "contained in",
    "detailed in",
    "set out in",
    "specified in",
    "listed in",
    "shown in",
    "please contact",
    "contact",
    "upon request",
    "on request",
    "not included",
    "not disclosed",
    "not available",
    "not shown",
    "please see",
    "please refer",
    "kindly refer",
    "readers should refer",
    "appendix",
    "annex",
    "schedule",
    "exhibit",
    "full details",
    "further information",
    "more information",
    "additional information",
    "available from",
    "provided by",
    "obtainable from",
    "can be obtained",
    "separately disclosed",
    "published separately",
    "disclosed separately",
    "investors should consult",
    "shareholders should refer",
]
"""Phrases that indicate redirection to another document."""

EXTERNAL_DOCS: dict[str, str] = {
    # KIID variants -> canonical "KIID"
    "kiid": "KIID",
    "kid": "KIID",
    "key investor information": "KIID",
    "key investor document": "KIID",
    "key information document": "KIID",
    "priips": "KIID",
    # Annual Report variants
    "annual report": "Annual Report",
    "semi-annual report": "Annual Report",
    "semi annual report": "Annual Report",
    "audited accounts": "Annual Report",
    # Factsheet variants
    "factsheet": "Factsheet",
    "fund factsheet": "Factsheet",
    "fact sheet": "Factsheet",
    "monthly report": "Factsheet",
    # Other documents
    "supplement": "Supplement",
    "addendum": "Supplement",
    "prospectus": "Prospectus",
    "master prospectus": "Prospectus",
    "base prospectus": "Prospectus",
    "term sheet": "TermSheet",
    "terms and conditions": "TermSheet",
    # SFDR/regulatory
    "sfdr": "SFDR",
    "art. 6": "SFDR",
    "art. 8": "SFDR",
    "art. 9": "SFDR",
    "article 6": "SFDR",
    "article 8": "SFDR",
    "article 9": "SFDR",
    "sustainability disclosure": "SFDR",
    "pre-contractual disclosure": "SFDR",
    # Website variants
    "website": "Website",
    "www.": "Website",
    "http": "Website",
    "investor portal": "Website",
    "client portal": "Website",
    "fund centre": "Website",
    "fund center": "Website",
    # Not disclosed
    "upon request": "Upon Request",
    "on request": "Upon Request",
    "not disclosed": "Not Disclosed",
    "not available": "Not Disclosed",
    "contact the administrator": "Upon Request",
    "contact the management company": "Upon Request",
}
"""Mapping of text patterns to canonical external document names (~40 entries)."""

COLUMN_TO_FIELD: dict[str, str] = {
    "isin": "isin",
    "isin code": "isin",
    "isin codes": "isin",
    "identifier": "isin",
    "management fee": "management_fee",
    "mgmt fee": "management_fee",
    "annual fee": "management_fee",
    "entry fee": "entry_fee",
    "entry charge": "entry_fee",
    "subscription fee": "entry_fee",
    "initial charge": "entry_fee",
    "exit fee": "exit_fee",
    "exit charge": "exit_fee",
    "redemption fee": "exit_fee",
    "redemption charge": "exit_fee",
    "ongoing charges": "ongoing_charges",
    "ongoing charge": "ongoing_charges",
    "ter": "ongoing_charges",
    "ocf": "ongoing_charges",
    "total expense ratio": "ongoing_charges",
    "performance fee": "performance_fee",
    "currency": "currency",
    "ccy": "currency",
    "base currency": "currency",
    "distribution": "distribution_policy",
    "distribution policy": "distribution_policy",
    "share class": "share_class_name",
    "class name": "share_class_name",
    "share class name": "share_class_name",
    "inception": "inception_date",
    "launch": "inception_date",
    "launch date": "inception_date",
    "inception date": "inception_date",
    "minimum investment": "minimum_investment",
    "min investment": "minimum_investment",
    "minimum initial": "minimum_investment",
    "srri": "risk_profile",
    "risk indicator": "risk_profile",
}
"""Mapping of table column headers (lowercased) to canonical field names."""


# =============================================================================
# Pure functions
# =============================================================================


def is_reference_cell(cell_value: str) -> tuple[bool, str | None]:
    """Detect whether a table cell contains a reference rather than an actual value.

    A cell like "See KIID" is a reference; a cell like "1.25%" is a real value.
    Uses ``EXTERNAL_DOCS`` to identify the target document and checks for
    referral language or very short cell text as confirmation.

    Args:
        cell_value: Raw cell content from a table.

    Returns:
        A 2-tuple ``(is_reference, external_doc_name)``.  When the cell is not
        a reference, returns ``(False, None)``.
    """
    if not cell_value:
        return False, None

    cell = cell_value.strip().lower()

    # Skip empty or placeholder cells
    if cell in ("", "-", "n/a", "na", "\u2014", "\u2013"):
        return False, None

    # Real values are usually short; long text is probably not a reference
    if len(cell) > 80:
        return False, None

    # Check for external doc mentions
    for doc_keyword, doc_name in EXTERNAL_DOCS.items():
        if doc_keyword in cell:
            # Confirm it's a reference (has referral language or is very short)
            has_referral = any(
                phrase in cell
                for phrase in ("see", "refer", "available", "consult")
            )
            is_short = len(cell) < 30
            if has_referral or is_short:
                return True, doc_name

    return False, None


def find_external_doc(text: str) -> str | None:
    """Identify which external document is mentioned in *text*.

    Searches ``EXTERNAL_DOCS`` keys against *text* (expected to be lowercase)
    and returns the first matching canonical document name.

    Args:
        text: Lowercase text to search.

    Returns:
        Canonical document name (e.g. ``"KIID"``, ``"Annual Report"``) or
        ``None`` if no external document pattern is found.
    """
    for doc_keyword, doc_name in EXTERNAL_DOCS.items():
        if doc_keyword in text:
            return doc_name
    return None


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentence-like segments for proximity matching.

    Uses a simple regex split on sentence-ending punctuation and newlines.
    Segments shorter than 10 characters are discarded as noise.

    Args:
        text: Full text to split.

    Returns:
        List of non-trivial text segments.
    """
    segments = re.split(r"[.!?\n]+", text)
    return [s.strip() for s in segments if s.strip() and len(s.strip()) > 10]


def scan_tables_for_external_refs(
    scanned_tables: list[ScannedTable],
    field_keywords: dict[str, list[str]],
    external_docs: dict[str, str],
    column_to_field: dict[str, str],
) -> dict[str, str]:
    """Scan pre-scanned tables for cells that reference external documents.

    Iterates over every column in every table, maps the column header to a
    canonical field name via *column_to_field* (with partial-match fallback),
    then checks each cell with :func:`is_reference_cell`.  A field is marked
    as external when more than 30% of its non-empty cells are references.

    Args:
        scanned_tables: Tables extracted by the table-scan phase.
        field_keywords: Mapping of field names to keyword variants (currently
            unused but accepted for interface symmetry with text scanning).
        external_docs: Mapping of text patterns to canonical document names
            (currently unused directly -- delegated to ``is_reference_cell``).
        column_to_field: Mapping of lowercased column headers to canonical
            field names.

    Returns:
        Dict mapping field names to the canonical external document they
        reference (e.g. ``{"ongoing_charges": "KIID"}``).
    """
    fields_external: dict[str, str] = {}

    if not scanned_tables:
        return fields_external

    for table in scanned_tables:
        for col_name in table.columns:
            col_lower = col_name.lower().strip()

            # Map column to field name -- exact match first
            field_name = column_to_field.get(col_lower)
            if not field_name:
                # Partial matching fallback
                for col_pattern, field in column_to_field.items():
                    if col_pattern in col_lower:
                        field_name = field
                        break

            if not field_name:
                continue

            # Already detected this field
            if field_name in fields_external:
                continue

            # Count reference cells vs total cells
            ref_count = 0
            total_cells = 0
            detected_doc: str | None = None

            for row in table.rows:
                cell_value = row.get(col_name, "")
                if not cell_value:
                    continue

                total_cells += 1
                is_ref, doc_name = is_reference_cell(cell_value)
                if is_ref:
                    ref_count += 1
                    if doc_name:
                        detected_doc = doc_name

            # Threshold: >30% of non-empty cells are references
            if total_cells > 0 and ref_count > total_cells * 0.3:
                external_doc = detected_doc or "KIID"
                fields_external[field_name] = external_doc

    return fields_external


def scan_text_for_external_refs(
    text: str,
    field_keywords: dict[str, list[str]],
    referral_phrases: list[str],
    external_docs: dict[str, str],
) -> dict[str, str]:
    """Find external references using proximity-based text matching.

    Splits *text* into sentences, then checks each sentence for the
    co-occurrence of three signals:

    1. An external document mention (from *external_docs*).
    2. A referral phrase (from *referral_phrases*).
    3. A field keyword (from *field_keywords*).

    When all three appear in the same sentence, the field is marked as
    externally referenced.

    Args:
        text: Full page text (will be lowercased internally).
        field_keywords: Mapping of canonical field names to keyword variants.
        referral_phrases: Phrases indicating redirection to another document.
        external_docs: Mapping of text patterns to canonical document names.

    Returns:
        Dict mapping field names to the canonical external document they
        reference (e.g. ``{"performance": "Factsheet"}``).
    """
    fields_external: dict[str, str] = {}
    text_lower = text.lower()
    sentences = split_into_sentences(text_lower)

    for sentence in sentences:
        # Check if sentence mentions an external document
        external_doc: str | None = None
        for doc_keyword, doc_name in external_docs.items():
            if doc_keyword in sentence:
                external_doc = doc_name
                break
        if not external_doc:
            continue

        # Check if sentence has a referral phrase
        has_referral = any(phrase in sentence for phrase in referral_phrases)
        if not has_referral:
            continue

        # Check which fields are mentioned
        for field_name, keywords in field_keywords.items():
            if field_name in fields_external:
                continue  # Already detected

            if any(kw in sentence for kw in keywords):
                fields_external[field_name] = external_doc

    return fields_external

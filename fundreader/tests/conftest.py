"""Shared fixtures for fundreader tests.

Provides realistic prospectus-like test data: exploration notes with fund
mentions and cross-references, fund extraction output with provenance,
and a DocumentKnowledge instance pre-loaded with findings.
"""

from unittest.mock import MagicMock

import pytest

from fundreader.core.document_knowledge import (
    DocumentKnowledge,
    Finding,
    FindingType,
    ExternalReference,
)
from fundreader.pydantic_models.exploration_models import (
    CrossReference,
    ExplorationNotes,
    FundMention,
    PageContent,
    TableDiscovery,
)
from fundreader.pydantic_models.logic_models import (
    DocumentLogic,
    FeeStrategy,
    ISINStrategy,
)
from fundreader.pydantic_models.planning_models import (
    FundExtractionTask,
    PageLookup,
    PlannerOutput,
)


# ---------------------------------------------------------------------------
# PDF reader mock
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_pdf_reader():
    """A MagicMock that behaves like a PDFReader.

    Attributes set: filename, page_count.
    Methods stubbed: read_pages (returns sample text), search (returns empty).
    """
    reader = MagicMock()
    reader.filename = "Amundi_SICAV_Prospectus_2024.pdf"
    reader.page_count = 250
    reader.read_pages.return_value = (
        "Global Equity Fund\n"
        "ISIN: LU0123456789\n"
        "Management Fee: 1.50%\n"
        "The investment objective of the Sub-Fund is to achieve long-term capital growth.\n"
    )
    reader.search.return_value = []
    return reader


# ---------------------------------------------------------------------------
# Exploration notes
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_exploration_notes():
    """A list with one ExplorationNotes spanning pages 1-50.

    Contains two fund mentions, one consolidated fee table, two cross-references
    (one internal, one external), and a page index with fund section entries.
    """
    return [
        ExplorationNotes(
            page_start=1,
            page_end=50,
            toc_pages=[2, 3],
            umbrella_info_pages=[1, 2, 3, 4, 5],
            funds_mentioned=[
                FundMention(name="Global Equity Fund", page=10, has_dedicated_section=True),
                FundMention(name="Global Bond Fund", page=25, has_dedicated_section=True),
            ],
            tables=[
                TableDiscovery(
                    table_type="fee",
                    page_start=45,
                    page_end=47,
                    columns=["Fund Name", "Management Fee", "Performance Fee"],
                    has_fund_name_column=True,
                ),
            ],
            cross_references=[
                CrossReference(
                    text="See Appendix E for fee schedule",
                    source_page=12,
                    target_description="Fee schedule",
                    is_external=False,
                    field_hint="fee",
                    target_page=45,
                ),
                CrossReference(
                    text="See KIID for performance scenarios",
                    source_page=15,
                    target_description="KIID document",
                    is_external=True,
                    external_doc="KIID",
                    field_hint="performance",
                ),
            ],
            page_index=[
                PageContent(page=10, content_type="fund_section", fund_name="Global Equity Fund"),
                PageContent(page=11, content_type="fund_section", fund_name="Global Equity Fund"),
                PageContent(page=12, content_type="fund_section", fund_name="Global Equity Fund"),
                PageContent(page=25, content_type="fund_section", fund_name="Global Bond Fund"),
                PageContent(page=26, content_type="fund_section", fund_name="Global Bond Fund"),
                PageContent(page=45, content_type="fee_table"),
                PageContent(page=46, content_type="fee_table"),
            ],
        )
    ]


# ---------------------------------------------------------------------------
# Fund extraction output (raw dict, as produced by fund extractor)
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_fund_data():
    """A dict mimicking fund extractor output with provenance dicts."""
    return {
        "name": {
            "value": "Global Equity Fund",
            "source_page": 10,
            "source_quote": "Global Equity Fund",
            "confidence": 1.0,
        },
        "investment_objective": {
            "value": "Long-term capital growth through equity investments",
            "source_page": 10,
            "source_quote": "The objective is to achieve long-term capital growth",
            "confidence": 0.95,
        },
        "management_fee": {
            "value": "1.50%",
            "source_page": 45,
            "source_quote": "Management Fee: 1.50%",
            "confidence": 0.9,
        },
        "benchmark": {
            "value": "MSCI World Index",
            "source_page": 11,
            "source_quote": "Benchmark: MSCI World Index (Net Return)",
            "confidence": 0.85,
        },
        "investment_restrictions": {
            "value": "NOT_FOUND",
            "not_found_reason": "extraction_failed",
        },
        "share_classes": [
            {
                "name": {"value": "A (acc) EUR", "source_page": 12, "confidence": 1.0},
                "isin": {"value": "LU0123456789", "source_page": 45, "confidence": 0.9},
                "currency": {"value": "EUR", "source_page": 12, "confidence": 1.0},
                "management_fee": {"value": "1.50%", "source_page": 45, "confidence": 0.9},
            },
        ],
    }


# ---------------------------------------------------------------------------
# DocumentKnowledge with pre-loaded findings
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_document_knowledge():
    """A DocumentKnowledge with ISIN table and fee table findings recorded."""
    knowledge = DocumentKnowledge()

    knowledge.add_finding(Finding(
        finding_type=FindingType.TABLE_LOCATION,
        description="ISIN table with all share class ISINs",
        source_agent="explorer_200-250",
        pages=[200, 201, 202],
        field_name="isin",
    ))
    knowledge.add_finding(Finding(
        finding_type=FindingType.TABLE_LOCATION,
        description="Fee schedule covering all sub-funds",
        source_agent="explorer_45-50",
        pages=[45, 46, 47],
        field_name="management_fee",
    ))
    knowledge.add_external_ref(ExternalReference(
        external_doc="KIID",
        field_name="ongoing_charges",
        source_page=15,
        source_quote="For ongoing charges, please refer to the relevant KIID.",
    ))

    return knowledge


# ---------------------------------------------------------------------------
# Document logic
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_document_logic():
    """A DocumentLogic with consolidated-table strategies for ISINs and fees."""
    return DocumentLogic(
        isin_strategy=ISINStrategy(
            location="consolidated_table",
            table_pages=[200, 201],
            lookup_column="Sub-Fund",
            value_column="ISIN",
        ),
        fee_strategy=FeeStrategy(
            location="consolidated_table",
            table_pages=[45, 46],
            lookup_column="Sub-Fund",
            fee_columns={
                "management_fee": "Management Fee",
                "performance_fee": "Performance Fee",
            },
        ),
    )


# ---------------------------------------------------------------------------
# Planner output
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_planner_output():
    """A PlannerOutput with two fund tasks."""
    return PlannerOutput(
        umbrella_name="Amundi Funds SICAV",
        total_funds=2,
        fund_names=["Global Equity Fund", "Global Bond Fund"],
        umbrella_pages=[1, 2, 3, 4, 5],
        fund_tasks=[
            FundExtractionTask(
                fund_name="Global Equity Fund",
                dedicated_pages=[10, 11, 12],
                isin_lookup=PageLookup(
                    table_pages=[200, 201],
                    lookup_column="Sub-Fund",
                    lookup_value="Global Equity Fund",
                ),
                fee_lookup=PageLookup(
                    table_pages=[45, 46],
                    lookup_column="Sub-Fund",
                    lookup_value="Global Equity Fund",
                ),
            ),
            FundExtractionTask(
                fund_name="Global Bond Fund",
                dedicated_pages=[25, 26],
            ),
        ],
    )

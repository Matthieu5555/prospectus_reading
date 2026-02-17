"""Tests for fundreader.core.field_searchers.

Tests the resolver registry (get_resolver) and the ISINResolver's page-level
extraction logic.
"""

import pytest

from fundreader.core.field_searchers import (
    ConstraintResolver,
    DividendResolver,
    FeeResolver,
    ISINResolver,
    ValuationPointResolver,
    FieldResolverResult,
    get_resolver,
)


# ── get_resolver registry ─────────────────────────────────────────────────

class TestGetResolver:

    def test_isin_returns_isin_resolver(self):
        resolver = get_resolver("isin")
        assert isinstance(resolver, ISINResolver)

    def test_management_fee_returns_fee_resolver(self):
        resolver = get_resolver("management_fee")
        assert isinstance(resolver, FeeResolver)
        assert resolver.field_name == "management_fee"

    def test_ongoing_charges_returns_fee_resolver(self):
        resolver = get_resolver("ongoing_charges")
        assert isinstance(resolver, FeeResolver)
        assert resolver.field_name == "ongoing_charges"

    def test_dividend_dates_returns_dividend_resolver(self):
        resolver = get_resolver("dividend_dates")
        assert isinstance(resolver, DividendResolver)

    def test_valuation_point_returns_valuation_resolver(self):
        resolver = get_resolver("valuation_point")
        assert isinstance(resolver, ValuationPointResolver)

    def test_unknown_field_returns_none(self):
        assert get_resolver("nonexistent_field") is None

    def test_constraint_field_without_llm_returns_none(self):
        assert get_resolver("investment_restrictions") is None
        assert get_resolver("leverage_policy") is None

    def test_constraint_field_with_llm_returns_constraint_resolver(self):
        from unittest.mock import MagicMock
        mock_llm = MagicMock()
        resolver = get_resolver("investment_restrictions", llm=mock_llm, model="gpt-4o")
        assert isinstance(resolver, ConstraintResolver)
        assert resolver.field_name == "investment_restrictions"

    def test_constraint_field_needs_both_llm_and_model(self):
        from unittest.mock import MagicMock
        # llm provided but model is None
        assert get_resolver("leverage_policy", llm=MagicMock(), model=None) is None
        # model provided but llm is None
        assert get_resolver("leverage_policy", llm=None, model="gpt-4o") is None


# ── ISINResolver._extract_from_pages ──────────────────────────────────────

class TestISINResolverExtract:
    """Tests the regex-based ISIN extraction and fund name matching."""

    @pytest.mark.asyncio
    async def test_finds_isin_near_fund_name(self, mock_pdf_reader):
        mock_pdf_reader.read_pages.return_value = (
            "Share Class Details\n"
            "Global Equity Fund - Class A\n"
            "ISIN: LU0123456789\n"
            "Currency: EUR\n"
        )
        resolver = ISINResolver()
        result = await resolver._extract_from_pages(
            "Global Equity Fund", [10, 11], mock_pdf_reader,
        )
        assert result is not None
        assert result.value == "LU0123456789"
        assert result.confidence >= 0.7

    @pytest.mark.asyncio
    async def test_returns_none_when_no_isins(self, mock_pdf_reader):
        mock_pdf_reader.read_pages.return_value = (
            "This fund invests in global equities.\n"
            "Management Fee: 1.50%\n"
        )
        resolver = ISINResolver()
        result = await resolver._extract_from_pages(
            "Global Equity Fund", [10], mock_pdf_reader,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_for_empty_pages(self, mock_pdf_reader):
        mock_pdf_reader.read_pages.return_value = None
        resolver = ISINResolver()
        result = await resolver._extract_from_pages(
            "Global Equity Fund", [], mock_pdf_reader,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_low_confidence_when_no_name_match(self, mock_pdf_reader):
        """When ISINs are found but not near the target fund name,
        confidence should be lower."""
        mock_pdf_reader.read_pages.return_value = (
            "Appendix Z - ISIN Codes\n"
            "IE00BFXR7900\n"
        )
        resolver = ISINResolver()
        result = await resolver._extract_from_pages(
            "Global Equity Fund", [10], mock_pdf_reader,
        )
        # Should still return the ISIN but with low confidence
        assert result is not None
        assert result.value == "IE00BFXR7900"
        assert result.confidence < 0.5

    @pytest.mark.asyncio
    async def test_isin_pattern_matches_various_prefixes(self, mock_pdf_reader):
        """ISINs from different countries should all be recognised."""
        mock_pdf_reader.read_pages.return_value = (
            "German Bond Fund\n"
            "ISIN: DE000A1EWWW0\n"
        )
        resolver = ISINResolver()
        result = await resolver._extract_from_pages(
            "German Bond Fund", [5], mock_pdf_reader,
        )
        assert result is not None
        assert result.value == "DE000A1EWWW0"


# ── FieldResolverResult dataclass ─────────────────────────────────────────

class TestFieldResolverResult:

    def test_dataclass_fields(self):
        from fundreader.pydantic_models.provenance import ExtractedValue
        result = FieldResolverResult(
            field_name="isin",
            entity_name="Global Equity Fund",
            value=ExtractedValue(value="LU0123456789", source_page=200),
            resolver_used="ISINResolver",
            pages_searched=[200, 201],
        )
        assert result.field_name == "isin"
        assert result.value.value == "LU0123456789"
        assert result.pages_searched == [200, 201]

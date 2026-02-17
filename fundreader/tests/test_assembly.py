"""Tests for fundreader.agents.assembler.

Tests the non-LLM assembly agent that converts raw extracted dicts
into a typed ProspectusGraph with provenance and gap filling.
"""

import pytest

from fundreader.agents.assembler import assemble_graph


# ── assemble_graph ────────────────────────────────────────────────────────

class TestAssembleGraph:

    @pytest.mark.asyncio
    async def test_produces_graph_with_umbrella_and_subfunds(
        self, sample_fund_data, sample_planner_output, sample_document_knowledge,
    ):
        umbrella_data = {
            "name": {"value": "Amundi Funds SICAV", "source_page": 1, "confidence": 1.0},
            "domicile": {"value": "Luxembourg", "source_page": 2, "confidence": 0.95},
            "management_company": {"value": "Amundi Luxembourg S.A.", "source_page": 3, "confidence": 0.9},
        }
        graph = await assemble_graph(
            umbrella_data=umbrella_data,
            funds_data=[sample_fund_data],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        assert graph.umbrella.name.value == "Amundi Funds SICAV"
        assert len(graph.sub_funds) == 1
        assert graph.sub_funds[0].name.value == "Global Equity Fund"

    @pytest.mark.asyncio
    async def test_share_classes_built(
        self, sample_fund_data, sample_planner_output, sample_document_knowledge,
    ):
        graph = await assemble_graph(
            umbrella_data={"name": "Amundi Funds SICAV"},
            funds_data=[sample_fund_data],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        subfund = graph.sub_funds[0]
        assert len(subfund.share_classes) == 1
        sc = subfund.share_classes[0]
        assert sc.name.value == "A (acc) EUR"
        assert sc.isin.value == "LU0123456789"

    @pytest.mark.asyncio
    async def test_metadata_populated(
        self, sample_fund_data, sample_planner_output, sample_document_knowledge,
    ):
        graph = await assemble_graph(
            umbrella_data={"name": "Amundi Funds SICAV"},
            funds_data=[sample_fund_data],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        assert graph.metadata.extraction_version == "2.0"
        assert "Funds extracted: 1" in graph.metadata.agent_notes

    @pytest.mark.asyncio
    async def test_provenance_stats_computed(
        self, sample_fund_data, sample_planner_output, sample_document_knowledge,
    ):
        graph = await assemble_graph(
            umbrella_data={"name": "Amundi Funds SICAV"},
            funds_data=[sample_fund_data],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        assert graph.metadata.total_extractions > 0

    @pytest.mark.asyncio
    async def test_external_references_collected(
        self, sample_fund_data, sample_planner_output, sample_document_knowledge,
    ):
        """External refs recorded in knowledge should appear in the graph."""
        graph = await assemble_graph(
            umbrella_data={"name": "Amundi Funds SICAV"},
            funds_data=[sample_fund_data],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        ext_ref_fields = [r.field_name for r in graph.external_references]
        assert "ongoing_charges" in ext_ref_fields

    @pytest.mark.asyncio
    async def test_gap_filling_propagates_umbrella_constraints(
        self, sample_planner_output, sample_document_knowledge,
    ):
        """When a fund is missing a constraint field that the umbrella has,
        the assembler should fill it in."""
        umbrella_data = {
            "name": "Test SICAV",
            "investment_restrictions": {
                "value": "Max 10% per issuer",
                "source_page": 5,
                "confidence": 0.9,
            },
        }
        fund_data = {
            "name": {"value": "Sub-Fund A", "source_page": 10, "confidence": 1.0},
            "investment_restrictions": {"value": "NOT_FOUND", "not_found_reason": "extraction_failed"},
            "leverage_policy": {"value": "NOT_FOUND", "not_found_reason": "extraction_failed"},
            "share_classes": [],
        }
        graph = await assemble_graph(
            umbrella_data=umbrella_data,
            funds_data=[fund_data],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        # The fund's investment_restrictions should have been filled
        subfund = graph.sub_funds[0]
        assert subfund.global_investment_restrictions is not None
        assert subfund.global_investment_restrictions.value == "Max 10% per issuer"

    @pytest.mark.asyncio
    async def test_empty_funds_list(
        self, sample_planner_output, sample_document_knowledge,
    ):
        graph = await assemble_graph(
            umbrella_data={"name": "Empty SICAV"},
            funds_data=[],
            knowledge=sample_document_knowledge,
            plan=sample_planner_output,
        )
        assert len(graph.sub_funds) == 0
        assert graph.umbrella.name.value == "Empty SICAV"

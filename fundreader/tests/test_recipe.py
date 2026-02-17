"""Tests for fundreader.agents.recipe.

Tests the non-LLM recipe agent: build_extraction_context (context
compression for the reader LLM) and generate_recipes (per-fund recipe
generation from plan + logic).
"""

import pytest

from fundreader.agents.recipe import (
    ExtractionRecipe,
    build_extraction_context,
    generate_recipes,
)


# ── build_extraction_context ──────────────────────────────────────────────

class TestBuildExtractionContext:

    def test_empty_recipe_returns_empty_string(self):
        recipe = ExtractionRecipe(fund_name="Global Equity Fund")
        assert build_extraction_context(recipe) == ""

    def test_table_context_included(self):
        recipe = ExtractionRecipe(
            fund_name="Global Equity Fund",
            table_context="ISIN table: pages [200, 201], lookup='Sub-Fund'",
        )
        ctx = build_extraction_context(recipe)
        assert "ISIN table" in ctx
        assert "200" in ctx

    def test_field_prompts_with_page_reference_included(self):
        recipe = ExtractionRecipe(
            fund_name="Global Equity Fund",
            field_prompts={
                "isin": "Look up ISINs in the consolidated table on page(s) 200, 201.",
                "investment_objective": "Extract the investment objective from the fund's dedicated pages.",
            },
        )
        ctx = build_extraction_context(recipe)
        # "isin" prompt mentions "page" so it should be included
        assert "isin" in ctx
        assert "200" in ctx

    def test_field_prompts_without_page_or_table_excluded(self):
        """Prompts that do not mention 'page' or 'table' are excluded
        to keep the context concise."""
        recipe = ExtractionRecipe(
            fund_name="Global Equity Fund",
            field_prompts={
                "risk_profile": "Extract risk profile from the fund section.",
            },
        )
        ctx = build_extraction_context(recipe)
        # "risk_profile" prompt has no "page" or "table" keyword -> excluded
        assert ctx == ""

    def test_skeleton_context_included(self):
        recipe = ExtractionRecipe(
            fund_name="Global Equity Fund",
            skeleton_context="Fund section: 'Global Equity Fund' pages 10-12",
        )
        ctx = build_extraction_context(recipe)
        assert "pages 10-12" in ctx

    def test_all_sections_combined(self):
        recipe = ExtractionRecipe(
            fund_name="Global Equity Fund",
            table_context="Fee table on pages 45-46",
            field_prompts={
                "management_fee": "Look in fee table on page 45.",
            },
            skeleton_context="Fund section pages 10-12",
        )
        ctx = build_extraction_context(recipe)
        assert "Fee table" in ctx
        assert "management_fee" in ctx
        assert "Fund section" in ctx


# ── generate_recipes ──────────────────────────────────────────────────────

class TestGenerateRecipes:

    @pytest.mark.asyncio
    async def test_generates_recipe_per_fund(
        self, sample_planner_output, sample_document_logic, sample_document_knowledge,
    ):
        recipes = await generate_recipes(
            plan=sample_planner_output,
            logic=sample_document_logic,
            knowledge=sample_document_knowledge,
        )
        assert "Global Equity Fund" in recipes
        assert "Global Bond Fund" in recipes
        assert len(recipes) == 2

    @pytest.mark.asyncio
    async def test_recipe_pages_include_dedicated_and_table(
        self, sample_planner_output, sample_document_logic, sample_document_knowledge,
    ):
        recipes = await generate_recipes(
            plan=sample_planner_output,
            logic=sample_document_logic,
            knowledge=sample_document_knowledge,
        )
        equity = recipes["Global Equity Fund"]
        # Should include dedicated pages [10, 11, 12] and table pages [45, 46, 200, 201]
        assert 10 in equity.pages
        assert 200 in equity.pages
        assert 45 in equity.pages

    @pytest.mark.asyncio
    async def test_recipe_has_isin_field_prompt(
        self, sample_planner_output, sample_document_logic, sample_document_knowledge,
    ):
        recipes = await generate_recipes(
            plan=sample_planner_output,
            logic=sample_document_logic,
            knowledge=sample_document_knowledge,
        )
        equity = recipes["Global Equity Fund"]
        assert "isin" in equity.field_prompts
        # Should reference consolidated table
        assert "table" in equity.field_prompts["isin"].lower() or "page" in equity.field_prompts["isin"].lower()

    @pytest.mark.asyncio
    async def test_recipe_has_priority_fields(
        self, sample_planner_output, sample_document_logic, sample_document_knowledge,
    ):
        recipes = await generate_recipes(
            plan=sample_planner_output,
            logic=sample_document_logic,
            knowledge=sample_document_knowledge,
        )
        equity = recipes["Global Equity Fund"]
        assert "isin" in equity.priority_fields
        assert "management_fee" in equity.priority_fields

    @pytest.mark.asyncio
    async def test_cross_ref_expansion_adds_pages(
        self,
        sample_planner_output,
        sample_document_logic,
        sample_document_knowledge,
        sample_exploration_notes,
    ):
        """When exploration notes have cross-refs from dedicated pages,
        the target pages should be added to the recipe."""
        recipes = await generate_recipes(
            plan=sample_planner_output,
            logic=sample_document_logic,
            knowledge=sample_document_knowledge,
            exploration_notes=sample_exploration_notes,
        )
        equity = recipes["Global Equity Fund"]
        # Source page 12 is in dedicated_pages [10, 11, 12], target is 45 (fee table).
        # Page 45 is also a table lookup page so it should be present.
        assert 45 in equity.pages

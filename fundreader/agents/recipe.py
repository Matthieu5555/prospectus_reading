"""Recipe agent -- generates per-fund extraction recipes from plan + logic.

This is a NON-LLM agent: pure deterministic logic, no API calls.
It translates the planner output and document logic into concrete
per-fund extraction recipes that tell downstream readers exactly
which pages to read, which fields to extract, and whether to use
table lookup or text extraction for each field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.core.document_knowledge import DocumentKnowledge
    from fundreader.pydantic_models.exploration_models import (
        DocumentSkeleton,
        ExplorationNotes,
    )
    from fundreader.pydantic_models.logic_models import DocumentLogic
    from fundreader.pydantic_models.planning_models import PlannerOutput


# ---------------------------------------------------------------------------
# Recipe dataclass (frozen, returned to orchestrator)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExtractionRecipe:
    """Concrete extraction recipe for a single fund.

    Tells the reader agent exactly what to extract and where.

    Attributes:
        fund_name: Canonical fund name.
        pages: Ordered page numbers the reader should consume.
        field_prompts: Maps field name to extraction hint for the LLM.
        table_context: Description of table lookup sources available.
        skeleton_context: Document structure context for the reader.
        priority_fields: Fields that are most important to get right.
    """

    fund_name: str
    pages: list[int] = field(default_factory=list)
    field_prompts: dict[str, str] = field(default_factory=dict)
    table_context: str = ""
    skeleton_context: str = ""
    priority_fields: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_TEXT_FIELDS: list[tuple[str, str]] = [
    ("investment_objective", "investment objective or aim of the fund"),
    ("investment_policy", "investment policy, strategy, and asset allocation"),
    ("risk_profile", "risk profile, risk factors, or risk considerations"),
    ("benchmark", "benchmark index or reference index"),
    ("base_currency", "base currency or reference currency of the fund"),
]

_FEE_FIELDS: list[tuple[str, str]] = [
    ("management_fee", "annual management fee or management charge"),
    ("performance_fee", "performance fee (may be absent)"),
    ("subscription_fee", "subscription or entry fee / initial charge"),
    ("redemption_fee", "redemption or exit fee / charge"),
]

_PRIORITY_FIELDS: list[str] = [
    "isin",
    "management_fee",
    "investment_objective",
    "base_currency",
    "share_classes",
]


def _build_field_prompts(
    logic: DocumentLogic,
    dedicated_pages: list[int],
    fund_name: str,
    knowledge: DocumentKnowledge | None = None,
) -> dict[str, str]:
    """Build per-field extraction prompts from document logic.

    For table-backed fields (ISIN, fees), the prompt tells the reader
    where the table lives and what column to look up. For text fields,
    the prompt describes what to look for in the dedicated pages.
    """
    prompts: dict[str, str] = {}

    # ISIN prompt
    isin = logic.isin_strategy
    if isin.location == "consolidated_table" and isin.table_pages:
        prompts["isin"] = (
            f"Look up ISINs in the consolidated table on page(s) "
            f"{', '.join(str(p) for p in isin.table_pages)}. "
            f"Match on column '{isin.lookup_column or 'Fund Name'}' "
            f"for fund '{fund_name}'. "
            f"Value column: '{isin.value_column}'."
        )
    elif isin.location == "external":
        prompts["isin"] = (
            f"ISINs are in an external document"
            f"{f' ({isin.external_doc})' if isin.external_doc else ''}. "
            f"Mark as NOT_FOUND with reason 'in_external_doc'."
        )
    else:
        prompts["isin"] = (
            "Extract ISIN codes (12-character alphanumeric, e.g. LU1234567890) "
            "from the fund's dedicated pages."
        )

    # Fee prompts
    fee = logic.fee_strategy
    if fee.location == "consolidated_table" and fee.table_pages:
        table_pages_str = ", ".join(str(p) for p in fee.table_pages)
        for field_name, hint in _FEE_FIELDS:
            col = fee.fee_columns.get(field_name, hint)
            prompts[field_name] = (
                f"Look up {hint} in the fee table on page(s) {table_pages_str}. "
                f"Match on column '{fee.lookup_column or 'Fund Name'}' "
                f"for fund '{fund_name}'. Target column: '{col}'."
            )
    elif fee.location == "external":
        for field_name, hint in _FEE_FIELDS:
            prompts[field_name] = (
                f"Fees are in an external document"
                f"{f' ({fee.external_doc})' if fee.external_doc else ''}. "
                f"Mark as NOT_FOUND with reason 'in_external_doc'."
            )
    else:
        for field_name, hint in _FEE_FIELDS:
            prompts[field_name] = f"Extract the {hint} from the fund's dedicated pages."

    # Text extraction fields
    for field_name, hint in _TEXT_FIELDS:
        prompts[field_name] = f"Extract the {hint} from the fund's dedicated pages."

    # Share classes
    prompts["share_classes"] = (
        "Extract all share classes with their names, ISINs, currencies, "
        "and fee details. Each share class should have its own entry."
    )

    # Augment with knowledge-sourced hints (pages discovered during exploration)
    if knowledge:
        _KNOWLEDGE_FIELDS = [
            "investment_restrictions", "leverage_policy", "derivatives_usage",
            "benchmark", "isin", "management_fee", "ongoing_charges",
        ]
        dedicated_set = set(dedicated_pages)
        for kf in _KNOWLEDGE_FIELDS:
            known_pages = knowledge.get_pages_for_field(kf)
            extra = [p for p in known_pages if p not in dedicated_set][:3]
            if extra:
                hint = f"Also check page(s) {', '.join(str(p) for p in extra)} (from document analysis)."
                if kf in prompts:
                    prompts[kf] += f" {hint}"
                else:
                    prompts[kf] = hint

    return prompts


def _build_table_context(
    logic: DocumentLogic,
    fund_name: str,
) -> str:
    """Summarise available table sources for the reader prompt."""
    parts: list[str] = []

    isin = logic.isin_strategy
    if isin.location == "consolidated_table" and isin.table_pages:
        parts.append(
            f"ISIN table: pages {isin.table_pages}, "
            f"lookup='{isin.lookup_column or 'Fund Name'}', "
            f"value='{isin.value_column}'"
        )

    fee = logic.fee_strategy
    if fee.location == "consolidated_table" and fee.table_pages:
        cols = ", ".join(f"{k}='{v}'" for k, v in fee.fee_columns.items()) if fee.fee_columns else "default columns"
        parts.append(
            f"Fee table: pages {fee.table_pages}, "
            f"lookup='{fee.lookup_column or 'Fund Name'}', "
            f"columns: {cols}"
        )

    if not parts:
        return ""

    return f"Available table lookups for '{fund_name}':\n" + "\n".join(f"  - {p}" for p in parts)


def _build_skeleton_context(
    skeleton: DocumentSkeleton | None,
    fund_name: str,
) -> str:
    """Extract relevant skeleton context for a specific fund."""
    if skeleton is None:
        return ""

    parts: list[str] = []

    # Find fund section in skeleton
    for section in skeleton.sections:
        if section.section_type == "fund_section" and section.fund_name:
            if section.fund_name == fund_name or fund_name in section.name:
                parts.append(
                    f"Fund section: '{section.name}' pages {section.page_start}-{section.page_end}"
                )

    # Include appendix info (useful for cross-references)
    if skeleton.appendix_map:
        appendix_lines = [
            f"  {name}: pages {start}-{end}"
            for name, (start, end) in sorted(skeleton.appendix_map.items())
        ]
        if appendix_lines:
            parts.append("Appendices:\n" + "\n".join(appendix_lines))

    return "\n".join(parts)


def _collect_pages_for_fund(
    plan: PlannerOutput,
    fund_name: str,
) -> list[int]:
    """Collect all relevant pages for a fund from the plan.

    Includes dedicated pages plus any table lookup pages.
    """
    pages: set[int] = set()

    # Find the fund task
    for task in plan.fund_tasks:
        if task.fund_name == fund_name:
            pages.update(task.dedicated_pages)

            # Add table lookup pages so the reader can see them
            if task.isin_lookup:
                pages.update(task.isin_lookup.table_pages)
            if task.fee_lookup:
                pages.update(task.fee_lookup.table_pages)
            if task.share_class_lookup:
                pages.update(task.share_class_lookup.table_pages)
            break

    return sorted(pages)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def generate_recipes(
    plan: PlannerOutput,
    logic: DocumentLogic,
    knowledge: DocumentKnowledge,
    skeleton: DocumentSkeleton | None = None,
    exploration_notes: list[ExplorationNotes] | None = None,
) -> dict[str, ExtractionRecipe]:
    """Generate per-fund extraction recipes from plan and document logic.

    This is a non-LLM agent: pure computation, no API calls.
    The function is async to match the agent interface convention,
    but it does not await anything.

    Args:
        plan: PlannerOutput with fund tasks and page assignments.
        logic: DocumentLogic with ISIN/fee strategies from analysis.
        knowledge: DocumentKnowledge store (consulted for field page hints).
        skeleton: Optional document skeleton for structural context.
        exploration_notes: Optional exploration notes for cross-ref page expansion.

    Returns:
        Dict mapping fund name to ExtractionRecipe.
    """
    from fundreader.domain.page_selection import expand_pages_with_cross_refs

    recipes: dict[str, ExtractionRecipe] = {}

    for task in plan.fund_tasks:
        fund_name = task.fund_name

        # Collect pages: dedicated + table lookup pages
        pages = _collect_pages_for_fund(plan, fund_name)

        # Expand with cross-referenced pages from exploration
        if exploration_notes:
            pages = expand_pages_with_cross_refs(pages, exploration_notes, fund_name)

        # Build per-field extraction prompts (with knowledge hints)
        field_prompts = _build_field_prompts(
            logic, task.dedicated_pages, fund_name, knowledge=knowledge,
        )

        # Build table context summary
        table_context = _build_table_context(logic, fund_name)

        # Build skeleton context for this fund
        skeleton_context = _build_skeleton_context(skeleton, fund_name)

        recipes[fund_name] = ExtractionRecipe(
            fund_name=fund_name,
            pages=pages,
            field_prompts=field_prompts,
            table_context=table_context,
            skeleton_context=skeleton_context,
            priority_fields=list(_PRIORITY_FIELDS),
        )

    return recipes


def build_extraction_context(recipe: ExtractionRecipe) -> str:
    """Compress a recipe into a brief context string for the fund extractor LLM.

    Includes table lookup hints, per-field prompts with page references,
    and document structure context. Kept concise to avoid bloating the
    LLM's context window.
    """
    parts: list[str] = []

    if recipe.table_context:
        parts.append(recipe.table_context)

    # Only include field prompts that reference specific pages or tables
    field_hints = []
    for field_name, hint in recipe.field_prompts.items():
        if "page" in hint.lower() or "table" in hint.lower():
            field_hints.append(f"- {field_name}: {hint}")
    if field_hints:
        parts.append("Field hints:\n" + "\n".join(field_hints))

    if recipe.skeleton_context:
        parts.append(recipe.skeleton_context)

    return "\n\n".join(parts) if parts else ""

"""Main pipeline orchestrator: runs stages in sequence.

Stages 1-3 (understanding): Cartographer → Scouts → Strategist
Stages 4-6 (extraction): Extractors → Table Readers → Assembler

The orchestrator mediates all agent communication — agents never
talk to each other directly. Each stage produces typed results
that feed the next stage.
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import date
from pathlib import Path

import fitz  # PyMuPDF
from agents import Runner, trace

from fundreader.agents.cartographer import cartographer_agent
from fundreader.agents.critic import critic_agent
from fundreader.agents.extractor import extractor_agent
from fundreader.agents.scout import scout_agent
from fundreader.agents.strategist import strategist_agent
from fundreader.agents.table_reader import table_reader_agent
from fundreader.assembler.gap_fill import gap_fill
from fundreader.assembler.merge import merge_extractions
from fundreader.assembler.validate import validate_graph
from fundreader.core.config import MAX_RETRIES, RETRY_BASE_DELAY
from fundreader.models.errors import ExtractionError, ErrorType
from fundreader.models.internal import (
    ChunkExploration,
    DocumentMap,
    ExtractionPlan,
    FundAssignment,
    FundExtraction,
    TableExtraction,
    TableLocation,
    VerificationResult,
)
from fundreader.models.output import (
    Constraint,
    ExtractionMetadata,
    ExtractedValue,
    ProspectusGraph,
    ShareClass,
    SubFund,
    Umbrella,
)
from fundreader.orchestrator.state import PipelineContext, RuntimeConfig


def _compute_chunks(page_count: int, chunk_size: int = 30) -> list[tuple[int, int]]:
    """Split a document into chunks for parallel Scout exploration.

    Args:
        page_count: Total pages in the document.
        chunk_size: Target pages per chunk.

    Returns:
        List of (start_page, end_page) tuples (1-indexed, inclusive).
    """
    chunks: list[tuple[int, int]] = []
    start = 1
    while start <= page_count:
        end = min(start + chunk_size - 1, page_count)
        chunks.append((start, end))
        start = end + 1
    return chunks


async def run_understanding(
    pdf_path: str | Path,
    config: RuntimeConfig | None = None,
) -> tuple[DocumentMap, list[ChunkExploration], ExtractionPlan]:
    """Run the understanding pipeline (stages 1-3).

    Stage 1: Cartographer maps document structure
    Stage 2: Scouts explore chunks in parallel
    Stage 3: Strategist synthesizes extraction plan

    Args:
        pdf_path: Path to the PDF file.
        config: Optional runtime configuration.

    Returns:
        Tuple of (DocumentMap, list[ChunkExploration], ExtractionPlan).

    Raises:
        ExtractionError: If the PDF is scanned or structure is unmappable.
        FileNotFoundError: If the PDF doesn't exist.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if config is None:
        config = RuntimeConfig()

    doc_map, explorations, plan, ctx = await _run_understanding_with_ctx(pdf_path, config)
    ctx.pdf_document.close()
    return doc_map, explorations, plan


async def _run_understanding_with_ctx(
    pdf_path: Path,
    config: RuntimeConfig,
) -> tuple[DocumentMap, list[ChunkExploration], ExtractionPlan, PipelineContext]:
    """Internal: run understanding stages 1-3, returning context for reuse."""
    doc = fitz.open(str(pdf_path))
    ctx = PipelineContext(pdf_document=doc, config=config)

    with trace("fundreader-understanding", metadata={"pdf": pdf_path.name}):
        # ── Stage 1: Cartographer ──
        print(f"[Stage 1] Cartographer mapping {pdf_path.name} ({len(doc)} pages)...", file=sys.stderr)

        result = await Runner.run(
            cartographer_agent,
            f"Map the structure of this {len(doc)}-page UCITS fund prospectus.",
            context=ctx,
            max_turns=25,
        )
        doc_map: DocumentMap = result.final_output

        if doc_map.is_scanned:
            raise ExtractionError(
                f"PDF appears to be scanned/image-only: {pdf_path.name}",
                agent="cartographer",
                stage="understanding",
                error_type=ErrorType.SCANNED_PDF,
            )

        print(
            f"[Stage 1] Done: {len(doc_map.sections)} sections, "
            f"{len(doc_map.funds_detected)} funds, "
            f"{len(doc_map.tables)} tables",
            file=sys.stderr,
        )

        # ── Stage 2: Scouts (parallel) ──
        chunks = _compute_chunks(doc_map.page_count)
        max_concurrent = config.max_concurrent

        print(
            f"[Stage 2] Scouting {len(chunks)} chunks "
            f"(concurrency={max_concurrent})...",
            file=sys.stderr,
        )

        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_scout(chunk: tuple[int, int]) -> ChunkExploration:
            async with semaphore:
                r = await Runner.run(
                    scout_agent,
                    f"Explore pages {chunk[0]}-{chunk[1]} of this prospectus. "
                    f"Report all entities, fields, and tables you find.",
                    context=ctx,
                    max_turns=15,
                )
                return r.final_output

        explorations: list[ChunkExploration] = await asyncio.gather(
            *(run_scout(c) for c in chunks)
        )

        total_entities = sum(len(e.entities_found) for e in explorations)
        total_fields = sum(len(e.fields_found) for e in explorations)
        print(
            f"[Stage 2] Done: {total_entities} entities, "
            f"{total_fields} fields across {len(explorations)} chunks",
            file=sys.stderr,
        )

        # ── Stage 3: Strategist ──
        print("[Stage 3] Strategist building extraction plan...", file=sys.stderr)

        strategist_input = _build_strategist_input(doc_map, explorations)

        result = await Runner.run(
            strategist_agent,
            strategist_input,
            context=ctx,
            max_turns=10,
        )
        plan: ExtractionPlan = result.final_output

        print(
            f"[Stage 3] Done: {len(plan.fund_assignments)} fund assignments, "
            f"{len(plan.table_groups)} table groups",
            file=sys.stderr,
        )

    return doc_map, explorations, plan, ctx


async def run_extraction(
    pdf_path: str | Path,
    config: RuntimeConfig | None = None,
) -> ProspectusGraph:
    """Run the full extraction pipeline (stages 1-6).

    Stage 1-3: Understanding (Cartographer → Scouts → Strategist)
    Stage 4: Extractors (parallel per-fund) + Table Readers (parallel per-table)
    Stage 5: Assembler (merge → gap-fill → validate)

    Args:
        pdf_path: Path to the PDF file.
        config: Optional runtime configuration.

    Returns:
        Validated ProspectusGraph.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if config is None:
        config = RuntimeConfig()

    # Stages 1-3
    doc_map, explorations, plan, ctx = await _run_understanding_with_ctx(pdf_path, config)

    with trace("fundreader-extraction", metadata={"pdf": pdf_path.name}):
        # ── Stage 4: Extractors + Table Readers (parallel) ──
        fund_extractions, fund_errors = await _run_extractors(plan, ctx)
        table_extractions = await _run_table_readers(plan, ctx)

        print(
            f"[Stage 4] Done: {len(fund_extractions)} funds extracted, "
            f"{len(fund_errors)} failed, "
            f"{len(table_extractions)} tables read",
            file=sys.stderr,
        )

        if not fund_extractions:
            raise ExtractionError(
                "All fund extractions failed — no data to assemble",
                agent="extractor",
                stage="extraction",
                error_type=ErrorType.MODEL_ERROR,
            )

        # ── Stage 5: Assembler ──
        print("[Stage 5] Assembling ProspectusGraph...", file=sys.stderr)

        graph = _assemble(
            plan, fund_extractions, table_extractions, fund_errors,
            pdf_path, doc_map, ctx,
        )

        print(
            f"[Stage 5] Done: {len(graph.sub_funds)} sub-funds, "
            f"{sum(len(f.share_classes) for f in graph.sub_funds)} share classes, "
            f"{sum(len(f.constraints) for f in graph.sub_funds) + len(graph.umbrella.constraints)} constraints",
            file=sys.stderr,
        )

        # ── Stage 6: Critic (optional verification) ──
        if config.enable_critic:
            verifications = await _run_critic(graph, fund_extractions, ctx)
            if verifications:
                total_issues = sum(len(v.issues_found) for v in verifications)
                total_verified = sum(len(v.verified_fields) for v in verifications)
                print(
                    f"[Stage 6] Done: {total_verified} fields verified, "
                    f"{total_issues} issues found",
                    file=sys.stderr,
                )
                # Add verification notes to metadata
                graph = _apply_verifications(graph, verifications)
        else:
            print("[Stage 6] Critic skipped (--no-critic)", file=sys.stderr)

    ctx.pdf_document.close()
    return graph


async def _run_extractors(
    plan: ExtractionPlan,
    ctx: PipelineContext,
) -> tuple[list[FundExtraction], list[dict]]:
    """Run Extractor agents in parallel, one per fund assignment.

    Returns (successful_extractions, errors).
    """
    semaphore = asyncio.Semaphore(ctx.config.max_concurrent)
    errors: list[dict] = []

    async def extract_fund(assignment: FundAssignment) -> FundExtraction | None:
        async with semaphore:
            input_text = _build_extractor_input(assignment, plan)
            for attempt in range(MAX_RETRIES):
                try:
                    result = await Runner.run(
                        extractor_agent,
                        input_text,
                        context=ctx,
                        max_turns=20,
                    )
                    return result.final_output
                except Exception as e:
                    if attempt < MAX_RETRIES - 1 and _is_retryable(e):
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        print(
                            f"[Stage 4] Retry {attempt + 1}/{MAX_RETRIES} for "
                            f"{assignment.fund_name}: {e}",
                            file=sys.stderr,
                        )
                        await asyncio.sleep(delay)
                    else:
                        print(
                            f"[Stage 4] FAILED {assignment.fund_name}: {e}",
                            file=sys.stderr,
                        )
                        errors.append({
                            "fund_name": assignment.fund_name,
                            "error": str(e),
                            "error_type": _classify_error(e),
                        })
                        return None
        return None

    results = await asyncio.gather(
        *(extract_fund(a) for a in plan.fund_assignments)
    )
    successful = [r for r in results if r is not None]
    return successful, errors


async def _run_table_readers(
    plan: ExtractionPlan,
    ctx: PipelineContext,
) -> list[TableExtraction]:
    """Run Table Reader agents in parallel, one per table group."""
    if not plan.table_groups:
        return []

    semaphore = asyncio.Semaphore(ctx.config.max_concurrent)

    async def read_table(table: TableLocation) -> TableExtraction | None:
        async with semaphore:
            try:
                result = await Runner.run(
                    table_reader_agent,
                    f"Parse the {table.table_type} table on page {table.page}. "
                    f"Columns detected: {', '.join(table.columns) if table.columns else 'unknown'}.",
                    context=ctx,
                    max_turns=10,
                )
                return result.final_output
            except Exception as e:
                print(
                    f"[Stage 4] Table read failed (page {table.page}): {e}",
                    file=sys.stderr,
                )
                return None

    results = await asyncio.gather(
        *(read_table(t) for t in plan.table_groups)
    )
    return [r for r in results if r is not None]


async def _run_critic(
    graph: ProspectusGraph,
    fund_extractions: list[FundExtraction],
    ctx: PipelineContext,
) -> list[VerificationResult]:
    """Run Critic agents in parallel, one per fund."""
    print(
        f"[Stage 6] Critic verifying {len(graph.sub_funds)} funds...",
        file=sys.stderr,
    )

    semaphore = asyncio.Semaphore(ctx.config.max_concurrent)

    async def verify_fund(
        fund_ext: FundExtraction,
    ) -> VerificationResult | None:
        async with semaphore:
            try:
                input_text = _build_critic_input(fund_ext)
                result = await Runner.run(
                    critic_agent,
                    input_text,
                    context=ctx,
                    max_turns=15,
                )
                return result.final_output
            except Exception as e:
                print(
                    f"[Stage 6] Critic failed for {fund_ext.fund_name}: {e}",
                    file=sys.stderr,
                )
                return None

    results = await asyncio.gather(
        *(verify_fund(fe) for fe in fund_extractions)
    )
    return [r for r in results if r is not None]


def _build_critic_input(fund_ext: FundExtraction) -> str:
    """Build input text for a Critic agent."""
    parts: list[str] = [
        f"# Verify Extraction: {fund_ext.fund_name}\n",
    ]

    if fund_ext.extracted_fields:
        parts.append("## Extracted Fields")
        for name, val in fund_ext.extracted_fields.items():
            if isinstance(val, dict):
                parts.append(
                    f"  - {name}: value={val.get('value', '?')!r}, "
                    f"source_page={val.get('source_page', '?')}, "
                    f"source_quote={val.get('source_quote', '?')!r}"
                )
            else:
                parts.append(f"  - {name}: {val!r}")

    if fund_ext.raw_constraints:
        parts.append("\n## Constraints")
        for i, c in enumerate(fund_ext.raw_constraints):
            if isinstance(c, dict):
                parts.append(
                    f"  [{i}] type={c.get('constraint_type', '?')}, "
                    f"scope={c.get('scope', '?')}, "
                    f"text={c.get('constraint_text', '?')!r}, "
                    f"page={c.get('source_page', '?')}"
                )

    if fund_ext.share_classes:
        parts.append("\n## Share Classes")
        for sc in fund_ext.share_classes:
            if isinstance(sc, dict):
                name = sc.get("name", {})
                name_str = name.get("value", name) if isinstance(name, dict) else name
                parts.append(f"  - {name_str}")
                for k, v in sc.items():
                    if k == "name":
                        continue
                    if isinstance(v, dict) and "value" in v:
                        parts.append(
                            f"    {k}: {v['value']!r} (page {v.get('source_page', '?')})"
                        )

    return "\n".join(parts)


def _apply_verifications(
    graph: ProspectusGraph,
    verifications: list[VerificationResult],
) -> ProspectusGraph:
    """Add verification results to the graph metadata."""
    data = graph.model_dump()
    notes = data["metadata"].get("agent_notes", [])

    for v in verifications:
        if v.issues_found:
            for issue in v.issues_found:
                notes.append(
                    f"[critic] {v.fund_name}: {issue.issue_type} on "
                    f"'{issue.field_name}' — {issue.description}"
                )

    data["metadata"]["agent_notes"] = notes
    return ProspectusGraph.model_validate(data)


def _build_extractor_input(
    assignment: FundAssignment,
    plan: ExtractionPlan,
) -> str:
    """Build input text for an Extractor agent."""
    parts: list[str] = [
        f"# Extraction Assignment: {assignment.fund_name}\n",
        f"## Pages to read",
    ]
    for start, end in assignment.page_ranges:
        parts.append(f"  - Pages {start}-{end}")

    if assignment.section_types:
        parts.append(f"\n## Section types: {', '.join(assignment.section_types)}")

    if plan.umbrella_pages:
        parts.append(f"\n## Umbrella pages (shared): {plan.umbrella_pages}")

    if assignment.extraction_notes:
        parts.append(f"\n## Strategy notes\n{assignment.extraction_notes}")

    if plan.strategy_notes:
        parts.append(f"\n## Overall strategy\n{plan.strategy_notes}")

    return "\n".join(parts)


def _assemble(
    plan: ExtractionPlan,
    fund_extractions: list[FundExtraction],
    table_extractions: list[TableExtraction],
    fund_errors: list[dict],
    pdf_path: Path,
    doc_map: DocumentMap,
    ctx: PipelineContext,
) -> ProspectusGraph:
    """Merge, gap-fill, and validate into a ProspectusGraph."""
    # Step 1: Merge
    merged_funds = merge_extractions(fund_extractions, table_extractions)

    # Step 2: Build ProspectusGraph from merged data
    umbrella = _build_umbrella(merged_funds, plan)
    sub_funds = [_build_sub_fund(f) for f in merged_funds]

    # Build metadata
    cost_summary = ctx.cost_tracker.get_summary()
    notes: list[str] = []
    if fund_errors:
        for err in fund_errors:
            notes.append(f"Failed: {err['fund_name']} ({err['error_type']})")

    total_constraints = (
        len(umbrella.constraints)
        + sum(len(f.constraints) for f in sub_funds)
        + sum(len(sc.constraints) for f in sub_funds for sc in f.share_classes)
    )

    metadata = ExtractionMetadata(
        source_file=pdf_path.name,
        total_pages=doc_map.page_count,
        extraction_date=date.today().isoformat(),
        agent_notes=notes,
        constraint_count=total_constraints,
        total_tokens=cost_summary.get("total_tokens", 0),
        total_cost_usd=cost_summary.get("total_cost_usd", 0.0),
    )

    graph = ProspectusGraph(
        umbrella=umbrella,
        sub_funds=sub_funds,
        metadata=metadata,
    )

    # Step 3: Gap-fill (inherit umbrella constraints)
    graph = gap_fill(graph)

    # Step 4: Validate
    graph = validate_graph(graph)

    # Compute field coverage
    graph = _compute_coverage(graph)

    return graph


def _build_umbrella(
    merged_funds: list[dict],
    plan: ExtractionPlan,
) -> Umbrella:
    """Build Umbrella from any umbrella-scoped extractions."""
    # Collect umbrella-level fields from the first fund that has them,
    # and umbrella-scoped constraints from all funds
    umbrella_fields: dict = {}
    umbrella_constraints: list[Constraint] = []

    for fund in merged_funds:
        for field, val in fund.get("extracted_fields", {}).items():
            if field.startswith("umbrella_") or field in (
                "legal_form", "product_type", "domicile", "management_company",
                "depositary", "auditor", "regulator", "registered_office",
                "umbrella_name", "umbrella_inception_date",
            ):
                if field not in umbrella_fields:
                    umbrella_fields[field] = val

        for c in fund.get("raw_constraints", []):
            if isinstance(c, dict) and c.get("scope") == "umbrella":
                umbrella_constraints.append(_dict_to_constraint(c))

    # Build umbrella name
    name = umbrella_fields.get("umbrella_name", umbrella_fields.get("name"))
    if name and isinstance(name, dict):
        name = ExtractedValue[str].model_validate(name)
    elif not name:
        name = "Unknown Umbrella"

    def _get_ev(key: str):
        val = umbrella_fields.get(key)
        if val and isinstance(val, dict):
            return ExtractedValue.model_validate(val)
        return None

    return Umbrella(
        name=name,
        legal_form=_get_ev("legal_form"),
        product_type=_get_ev("product_type"),
        domicile=_get_ev("domicile"),
        inception_date=_get_ev("umbrella_inception_date"),
        management_company=_get_ev("management_company"),
        depositary=_get_ev("depositary"),
        auditor=_get_ev("auditor"),
        regulator=_get_ev("regulator"),
        registered_office=_get_ev("registered_office"),
        constraints=umbrella_constraints,
    )


def _build_sub_fund(merged: dict) -> SubFund:
    """Build a SubFund from merged extraction data."""
    fields = merged.get("extracted_fields", {})

    def _get_ev(key: str):
        val = fields.get(key)
        if val and isinstance(val, dict):
            return ExtractedValue.model_validate(val)
        return None

    # Build name
    name_val = fields.get("name")
    if name_val and isinstance(name_val, dict):
        name = ExtractedValue[str].model_validate(name_val)
    else:
        name = merged.get("fund_name", "Unknown Fund")

    # Build constraints
    constraints: list[Constraint] = []
    for c in merged.get("raw_constraints", []):
        if isinstance(c, dict) and c.get("scope") != "umbrella":
            constraints.append(_dict_to_constraint(c))

    # Build share classes
    share_classes: list[ShareClass] = []
    for sc_data in merged.get("share_classes", []):
        if isinstance(sc_data, dict):
            share_classes.append(_build_share_class(sc_data))

    return SubFund(
        name=name,
        investment_objective=_get_ev("investment_objective"),
        investment_policy=_get_ev("investment_policy"),
        benchmark=_get_ev("benchmark"),
        benchmark_usage=_get_ev("benchmark_usage"),
        asset_class=_get_ev("asset_class"),
        geographic_focus=_get_ev("geographic_focus"),
        sector_focus=_get_ev("sector_focus"),
        currency_base=_get_ev("currency_base"),
        risk_profile=_get_ev("risk_profile"),
        inception_date=_get_ev("inception_date"),
        constraints=constraints,
        share_classes=share_classes,
    )


def _build_share_class(data: dict) -> ShareClass:
    """Build a ShareClass from a merged dict."""
    def _get_ev(key: str):
        val = data.get(key)
        if val and isinstance(val, dict) and "value" in val:
            return ExtractedValue.model_validate(val)
        return None

    name_val = data.get("name")
    if name_val and isinstance(name_val, dict):
        name = ExtractedValue[str].model_validate(name_val)
    elif isinstance(name_val, str):
        name = name_val
    else:
        name = "Unknown"

    # Build share-class constraints
    sc_constraints: list[Constraint] = []
    for c in data.get("constraints", []):
        if isinstance(c, dict):
            sc_constraints.append(_dict_to_constraint(c))

    return ShareClass(
        name=name,
        isin=_get_ev("isin"),
        currency=_get_ev("currency"),
        currency_hedged=_get_ev("currency_hedged"),
        hedging_details=_get_ev("hedging_details"),
        distribution_policy=_get_ev("distribution_policy"),
        dividend_frequency=_get_ev("dividend_frequency"),
        dividend_dates=_get_ev("dividend_dates"),
        investor_type=_get_ev("investor_type"),
        investor_restrictions=_get_ev("investor_restrictions"),
        minimum_investment=_get_ev("minimum_investment"),
        minimum_subsequent=_get_ev("minimum_subsequent"),
        minimum_holding_period=_get_ev("minimum_holding_period"),
        management_fee=_get_ev("management_fee"),
        performance_fee=_get_ev("performance_fee"),
        entry_fee=_get_ev("entry_fee"),
        exit_fee=_get_ev("exit_fee"),
        ongoing_charges=_get_ev("ongoing_charges"),
        dealing_frequency=_get_ev("dealing_frequency"),
        dealing_cutoff=_get_ev("dealing_cutoff"),
        valuation_point=_get_ev("valuation_point"),
        settlement_period=_get_ev("settlement_period"),
        listing=_get_ev("listing"),
        launch_date=_get_ev("launch_date"),
        constraints=sc_constraints,
    )


def _dict_to_constraint(data: dict) -> Constraint:
    """Convert a raw constraint dict to a Constraint model."""
    return Constraint(
        constraint_type=data.get("constraint_type", "other"),
        constraint_text=data.get("constraint_text", ""),
        numeric_value=data.get("numeric_value"),
        unit=data.get("unit"),
        comparator=data.get("comparator"),
        scope=data.get("scope", "fund"),
        source_page=data.get("source_page", 0),
        source_quote=data.get("source_quote", ""),
        confidence=data.get("confidence", 0.5),
        rationale=data.get("rationale", ""),
    )


def _compute_coverage(graph: ProspectusGraph) -> ProspectusGraph:
    """Compute field coverage statistics."""
    total_fields = 0
    populated_fields = 0
    high_conf = 0
    low_conf = 0

    for fund in graph.sub_funds:
        for field_name in (
            "investment_objective", "investment_policy", "benchmark",
            "asset_class", "geographic_focus", "currency_base",
        ):
            total_fields += 1
            val = getattr(fund, field_name, None)
            if val is not None:
                populated_fields += 1
                if hasattr(val, "confidence"):
                    if val.confidence >= 0.8:
                        high_conf += 1
                    elif val.confidence < 0.5:
                        low_conf += 1

        for sc in fund.share_classes:
            for field_name in ("isin", "currency", "management_fee"):
                total_fields += 1
                val = getattr(sc, field_name, None)
                if val is not None:
                    populated_fields += 1
                    if hasattr(val, "confidence"):
                        if val.confidence >= 0.8:
                            high_conf += 1
                        elif val.confidence < 0.5:
                            low_conf += 1

    coverage = populated_fields / total_fields if total_fields > 0 else 0.0

    data = graph.model_dump()
    data["metadata"]["field_coverage"] = round(coverage, 4)
    data["metadata"]["high_confidence_count"] = high_conf
    data["metadata"]["low_confidence_count"] = low_conf
    return ProspectusGraph.model_validate(data)


def _is_retryable(error: Exception) -> bool:
    """Check if an error is retryable (rate limit, transient network)."""
    msg = str(error).lower()
    return any(kw in msg for kw in ("rate_limit", "rate limit", "429", "timeout", "503"))


def _classify_error(error: Exception) -> str:
    """Classify an error for reporting."""
    msg = str(error).lower()
    if "rate_limit" in msg or "rate limit" in msg or "429" in msg:
        return "rate_limit"
    if "context" in msg and ("overflow" in msg or "length" in msg or "too long" in msg):
        return "context_overflow"
    return "model_error"


def _build_strategist_input(
    doc_map: DocumentMap,
    explorations: list[ChunkExploration],
) -> str:
    """Build a text summary for the Strategist from prior stage results."""
    parts: list[str] = []

    parts.append("# Document Structure (from Cartographer)\n")
    parts.append(f"Pages: {doc_map.page_count}")
    parts.append(f"Scanned: {doc_map.is_scanned}\n")

    if doc_map.sections:
        parts.append("## Sections")
        for i, s in enumerate(doc_map.sections):
            parts.append(f"  [{i}] {s.title} (pages {s.start_page}-{s.end_page}, scope={s.scope})")

    if doc_map.funds_detected:
        parts.append("\n## Funds Detected")
        for f in doc_map.funds_detected:
            ranges = ", ".join(f"{s}-{e}" for s, e in f.page_ranges)
            parts.append(f"  - {f.canonical_name} (pages: {ranges})")

    if doc_map.tables:
        parts.append("\n## Tables")
        for t in doc_map.tables:
            cols = ", ".join(t.columns) if t.columns else "unknown columns"
            parts.append(f"  - Page {t.page}: {t.table_type} ({cols})")

    if doc_map.external_references:
        parts.append("\n## External References")
        for r in doc_map.external_references:
            parts.append(f"  - Page {r.page}: {r.field_name} → {r.document_name}")

    parts.append("\n\n# Scout Explorations\n")
    for exp in explorations:
        parts.append(f"## Pages {exp.chunk_range[0]}-{exp.chunk_range[1]}")
        if exp.entities_found:
            parts.append(f"  Entities: {', '.join(exp.entities_found)}")
        if exp.fields_found:
            parts.append(f"  Fields: {', '.join(exp.fields_found)}")
        if exp.tables_found:
            for t in exp.tables_found:
                parts.append(f"  Table page {t.page}: {t.table_type}")
        if exp.notes:
            parts.append(f"  Notes: {exp.notes}")
        parts.append("")

    return "\n".join(parts)

"""Orchestrator engine -- staged pipeline with LLM decision points.

Drives the extraction pipeline through understand, plan, extract, and assemble
stages, consulting an LLM between stages to adapt strategy, assess quality,
and classify errors.
"""

from __future__ import annotations

import asyncio
import gc
import logging
from pathlib import Path
from typing import Any

from fundreader.core.config import DEFAULT_MODELS, SMART_MODEL, FAST_MODEL, ChunkingConfig
from fundreader.core.cost_tracker import CostTracker
from fundreader.core.document_knowledge import DocumentKnowledge
from fundreader.core.errors import PipelineErrors, ExtractionError, ErrorCategory, ErrorSeverity
from fundreader.core.graph_store import GraphStore
from fundreader.core.knowledge_consolidator import KnowledgeConsolidator
from fundreader.core.llm_client import LLMClient
from fundreader.core.pdf_reader import PDFReader
from fundreader.core.pipeline_logger import get_logger
from fundreader.pydantic_models import ProspectusGraph
from fundreader.state import ExtractionState, event

from fundreader.agents.types import (
    AgentConfig,
    AgentResources,
    FundExtractionResult,
)
from fundreader.orchestrator.mergers import (
    merge_skeleton,
    merge_table_scan,
    merge_external_refs,
    merge_exploration,
    merge_entity_resolution,
    merge_logic,
    merge_plan,
    merge_recipes,
    merge_umbrella,
    merge_fund_extraction,
    merge_failure_recovery,
    merge_strategy,
)
from fundreader.orchestrator.decisions import (
    decide_strategy,
    assess_quality,
    final_quality_gate,
    classify_error,
)

logger = logging.getLogger(__name__)


class Orchestrator:
    """LLM-powered extraction pipeline orchestrator.

    Coordinates specialized agents through a staged pipeline, consulting
    an LLM at decision points to adapt strategy and assess quality.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        smart_model: str | None = None,
        exploration_model: str | None = None,
        planner_model: str | None = None,
        reader_model: str = DEFAULT_MODELS["reader"],
        critic_model: str = DEFAULT_MODELS["critic"],
        max_concurrent: int = 5,
        chunk_size: int = ChunkingConfig.CHUNK_SIZE,
        use_critic: bool = True,
        verbose: bool = False,
        log_dir: str | Path | None = None,
        max_funds: int | None = None,
        gleaning_passes: int = 1,
        discover_bonus: bool = False,
    ):
        self.pdf = PDFReader(pdf_path)
        self.logger = get_logger(verbose=verbose, log_dir=log_dir)

        # Resolve model names
        resolved_smart = smart_model or SMART_MODEL
        resolved_exploration = exploration_model or resolved_smart
        resolved_planner = planner_model or resolved_smart

        # Agent configuration (immutable)
        self.config = AgentConfig(
            smart_model=resolved_smart,
            fast_model=FAST_MODEL,
            exploration_model=resolved_exploration,
            planner_model=resolved_planner,
            reader_model=reader_model,
            critic_model=critic_model,
            chunk_size=chunk_size,
            use_critic=use_critic,
            gleaning_passes=gleaning_passes,
            max_funds=max_funds,
            discover_bonus=discover_bonus,
            max_concurrent=max_concurrent,
        )

        # Shared resources (created once, passed to all agents)
        cost_tracker = CostTracker()
        knowledge = DocumentKnowledge()
        store = GraphStore()
        self.resources = AgentResources(
            pdf=self.pdf,
            llm=LLMClient(cost_tracker=cost_tracker),
            semaphore=asyncio.Semaphore(max_concurrent),
            cost_tracker=cost_tracker,
            logger=self.logger,
            knowledge=knowledge,
            store=store,
            consolidator=KnowledgeConsolidator(store, cost_tracker),
        )

        # Pipeline state (mutable, orchestrator-owned)
        self.state = ExtractionState(
            knowledge=knowledge,
            store=store,
            errors=PipelineErrors(),
        )

    async def run(self) -> ProspectusGraph:
        """Run the complete extraction pipeline.

        Returns:
            Extracted ProspectusGraph.
        """
        self.logger.start_pipeline(self.pdf.filename)

        try:
            # Stage 1: Document Understanding
            await self._stage_understand()

            # Decision Point 1: Strategy Selection
            strategy = await decide_strategy(self.state, self.resources, self.config)
            merge_strategy(self.state, strategy)
            self.logger.info(
                f"Strategy: {strategy.mode}",
                notes=strategy.notes,
            )

            # Stage 2: Planning
            await self._stage_plan()

            # Stage 3: Extraction
            await self._stage_extract()

            # Decision Point 2: Quality Assessment
            quality = await assess_quality(
                self.state, self._fund_results, self.resources, self.config,
            )
            self.state.record(event("extract", "orchestrator", "decision",
                                    action=quality.action, reasoning=quality.reasoning))

            if quality.action == "retry_agent" and quality.parameters.get("retry_funds"):
                await self._targeted_reextraction(quality.parameters["retry_funds"])

            # Stage 4: Assembly
            await self._stage_assemble()

            # Decision Point 3: Final Quality Gate
            final = await final_quality_gate(self.state, self.resources, self.config)
            self.state.record(event("assemble", "orchestrator", "decision",
                                    action=final.action, reasoning=final.reasoning))

            if final.action == "abort":
                self.logger.warning(f"Final gate: abort — {final.reasoning}")

            self.logger.end_pipeline(success=True, stats=self._get_stats())
            return self._graph

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}", exc=e)
            self.logger.end_pipeline(success=False, stats=self._get_stats())
            raise

        finally:
            await self._cleanup()

    # ------------------------------------------------------------------
    # Stage 1: UNDERSTAND
    # ------------------------------------------------------------------

    async def _stage_understand(self) -> None:
        """Run document understanding agents.

        Skeleton, table scan, and external refs run in parallel.
        Then exploration runs (parallel per-chunk).
        Then entity resolution runs.
        """
        self.logger.start_phase("DocumentUnderstanding")

        # Parallel: skeleton + table scan
        skeleton_task = self._safe_run(
            "skeleton", self._run_skeleton,
        )
        table_task = self._safe_run(
            "table_scan", self._run_table_scan,
        )
        await asyncio.gather(skeleton_task, table_task)

        # External refs depends on table scan results
        await self._safe_run("external_refs", self._run_external_refs)

        # Exploration depends on skeleton + tables
        await self._safe_run("explorer", self._run_exploration)

        # Entity resolution depends on exploration
        await self._safe_run("entity_resolver", self._run_entity_resolution)

        self.logger.end_phase(
            f"Found {len(self.state.canonical_funds)} funds, "
            f"{len(self.state.scanned_tables)} tables, "
            f"{len(self.state.external_refs)} external refs"
        )

    async def _run_skeleton(self) -> None:
        from fundreader.agents.skeleton import extract_skeleton

        self.state.record(event("understand", "skeleton", "started"))
        skeleton = await extract_skeleton(self.resources.pdf, self.resources.logger)
        merge_skeleton(self.state, skeleton)

    async def _run_table_scan(self) -> None:
        from fundreader.agents.table_scan import scan_tables

        self.state.record(event("understand", "table_scan", "started"))
        tables = await scan_tables(self.resources.pdf, self.resources.logger)
        merge_table_scan(self.state, tables)

    async def _run_external_refs(self) -> None:
        from fundreader.agents.external_refs import scan_external_refs

        self.state.record(event("understand", "external_refs", "started"))
        refs = await scan_external_refs(
            self.resources.pdf, self.state.scanned_tables, self.resources.logger,
        )
        merge_external_refs(self.state, refs)

    async def _run_exploration(self) -> None:
        from fundreader.agents.explorer import explore_document

        self.state.record(event("understand", "explorer", "started"))
        notes = await explore_document(
            self.resources.pdf,
            self.state.skeleton,
            self.state.scanned_tables,
            self.resources,
            self.config,
        )
        merge_exploration(self.state, notes)

    async def _run_entity_resolution(self) -> None:
        from fundreader.agents.entity_resolver import resolve_entities

        self.state.record(event("understand", "entity_resolver", "started"))
        result = await resolve_entities(
            list(self.state.exploration_notes),
            self.state.skeleton,
            self.resources,
            self.config,
        )
        merge_entity_resolution(self.state, result)

    # ------------------------------------------------------------------
    # Stage 2: PLAN
    # ------------------------------------------------------------------

    async def _stage_plan(self) -> None:
        """Run planning agents: logic -> plan -> recipes."""
        self.logger.start_phase("Planning")

        # Logic (no LLM)
        await self._safe_run("logic", self._run_logic)

        # Planner (LLM)
        await self._safe_run("planner", self._run_planner)

        # Recipes (no LLM)
        await self._safe_run("recipe", self._run_recipes)

        plan = self.state.extraction_plan
        total = plan.total_funds if plan else 0
        self.logger.end_phase(f"Planned extraction for {total} funds")

    async def _run_logic(self) -> None:
        from fundreader.agents.logic import compute_document_logic

        self.state.record(event("plan", "logic", "started"))
        logic = await compute_document_logic(
            list(self.state.exploration_notes),
            self.resources.knowledge,
            self.state.skeleton,
        )
        merge_logic(self.state, logic)

    async def _run_planner(self) -> None:
        from fundreader.agents.planner import create_plan

        self.state.record(event("plan", "planner", "started"))
        plan = await create_plan(
            list(self.state.exploration_notes),
            list(self.state.canonical_funds),
            self.state.skeleton,
            dict(self.state.fund_name_variants),
            self.resources,
            self.config,
        )
        merge_plan(self.state, plan)

    async def _run_recipes(self) -> None:
        from fundreader.agents.recipe import generate_recipes

        self.state.record(event("plan", "recipe", "started"))
        recipes = await generate_recipes(
            self.state.extraction_plan,
            self.state.document_logic,
            self.resources.knowledge,
            self.state.skeleton,
            exploration_notes=self.state.exploration_notes,
        )
        merge_recipes(self.state, recipes)

    # ------------------------------------------------------------------
    # Stage 3: EXTRACT
    # ------------------------------------------------------------------

    async def _stage_extract(self) -> None:
        """Run extraction agents: umbrella + parallel per-fund."""
        self.logger.start_phase("Extraction")

        # Umbrella extraction
        await self._safe_run("umbrella_extractor", self._run_umbrella)

        # Per-fund extraction (parallel, bounded by semaphore)
        self._fund_results: list[FundExtractionResult] = []
        plan = self.state.extraction_plan
        if not plan or not plan.fund_tasks:
            self.logger.warning("No fund tasks in plan — skipping fund extraction")
            self.logger.end_phase("No funds to extract")
            return

        # Build fund task list (respect max_funds limit)
        fund_names = [t.fund_name for t in plan.fund_tasks]
        if self.config.max_funds:
            fund_names = fund_names[: self.config.max_funds]

        self.logger.info(f"Extracting {len(fund_names)} funds in parallel")

        tasks = [
            self._extract_single_fund(name)
            for name in fund_names
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(
                    f"Fund extraction failed: {fund_names[i]}",
                    exc=result,
                )
                self.state.errors.add(ExtractionError(
                    category=ErrorCategory.UNKNOWN,
                    severity=ErrorSeverity.ERROR,
                    message=str(result),
                    phase="extraction",
                    entity_name=fund_names[i],
                    original_error=result,
                ))
            elif result is not None:
                self._fund_results.append(result)
                merge_fund_extraction(self.state, result)

        self.logger.end_phase(
            f"Extracted {len(self._fund_results)}/{len(fund_names)} funds"
        )

    async def _run_umbrella(self) -> None:
        from fundreader.agents.umbrella_extractor import extract_umbrella

        self.state.record(event("extract", "umbrella_extractor", "started"))
        umbrella = await extract_umbrella(
            self.resources.pdf,
            self.state.skeleton,
            self.state.extraction_plan,
            self.state.scanned_tables,
            self.resources,
            self.config,
        )
        merge_umbrella(self.state, umbrella)

    def _compress_umbrella_context(self) -> str:
        """Extract key umbrella defaults for fund-level context.

        Sub-funds often inherit or override umbrella-level constraints.
        Passing these as context helps the LLM recognize when a fund
        says "same restrictions as the umbrella" or simply omits them.
        """
        ud = self.state.umbrella_data
        if not ud:
            return ""
        parts: list[str] = []
        for field_name in [
            "investment_restrictions", "leverage_policy", "derivatives_usage",
            "currency_base", "benchmark",
        ]:
            val = ud.get(field_name)
            if val and isinstance(val, dict) and val.get("value") != "NOT_FOUND":
                raw = val.get("value", "")
                if raw:
                    # Truncate long values to keep context lean
                    display = raw[:200] + "..." if len(str(raw)) > 200 else raw
                    parts.append(f"- {field_name}: {display}")
        if not parts:
            return ""
        return "## Umbrella-Level Defaults (sub-funds may override)\n" + "\n".join(parts)

    def _build_fund_extraction_context(self, fund_name: str) -> str:
        """Build the full extraction context for a fund extractor.

        Combines recipe hints (table lookups, field prompts, skeleton context)
        with umbrella-level defaults into a single context string.
        """
        from fundreader.agents.recipe import build_extraction_context

        recipes = self.state.recipes or {}
        recipe = recipes.get(fund_name)

        parts: list[str] = []

        # Umbrella context
        umbrella_ctx = self._compress_umbrella_context()
        if umbrella_ctx:
            parts.append(umbrella_ctx)

        # Recipe context (table hints, field prompts, skeleton)
        if recipe:
            recipe_ctx = build_extraction_context(recipe)
            if recipe_ctx:
                parts.append(recipe_ctx)

        return "\n\n".join(parts) if parts else ""

    async def _extract_single_fund(self, fund_name: str) -> FundExtractionResult | None:
        """Extract a single fund, optionally with critic feedback loop."""
        from fundreader.agents.fund_extractor import extract_fund

        # Look up recipe for this fund
        recipes = self.state.recipes or {}
        recipe = recipes.get(fund_name)

        # Build extraction context (recipe hints + umbrella defaults)
        extraction_context = self._build_fund_extraction_context(fund_name)

        self.state.record(event("extract", "fund_extractor", "started", fund=fund_name))

        result = await extract_fund(
            fund_name=fund_name,
            recipe=recipe,
            pdf=self.resources.pdf,
            scanned_tables=self.state.scanned_tables,
            resources=self.resources,
            config=self.config,
            extraction_context=extraction_context or None,
        )

        # Critic feedback loop
        if self.config.use_critic and result.fund_data:
            result = await self._run_critic_loop(result)

        self.state.record(event("extract", "fund_extractor", "completed", fund=fund_name))
        self.logger.tick(f"Fund: {fund_name}")
        return result

    async def _run_critic_loop(
        self, result: FundExtractionResult,
    ) -> FundExtractionResult:
        """Run critic verification with optional re-extraction."""
        from fundreader.agents.critic import verify_extraction
        from fundreader.agents.fund_extractor import extract_fund

        # Build source text for critic (pages the reader saw)
        source_pages = result.pages_read or []
        source_text = ""
        for page_num in source_pages:
            text = self.resources.pdf.get_page_text(page_num)
            if text:
                source_text += f"\n--- Page {page_num} ---\n{text}"

        if not source_text:
            return result

        corrected_data, critic_result = await verify_extraction(
            entity_data=result.fund_data,
            source_text=source_text,
            parsed_tables=None,
            resources=self.resources,
            config=self.config,
        )

        # Update result with critic corrections
        updated = FundExtractionResult(
            fund_name=result.fund_name,
            fund_data=corrected_data,
            share_classes=result.share_classes,
            critic_results=[critic_result],
            pages_read=result.pages_read,
        )

        # If critical errors, re-extract with feedback
        if critic_result.critical_errors:
            self.state.record(event(
                "extract", "critic", "retry",
                fund=result.fund_name,
                errors=critic_result.critical_errors,
            ))

            recipes = self.state.recipes or {}
            recipe = recipes.get(result.fund_name)
            extraction_context = self._build_fund_extraction_context(result.fund_name)

            re_extracted = await extract_fund(
                fund_name=result.fund_name,
                recipe=recipe,
                pdf=self.resources.pdf,
                scanned_tables=self.state.scanned_tables,
                resources=self.resources,
                config=self.config,
                critic_feedback=critic_result.summary,
                extraction_context=extraction_context or None,
            )
            return FundExtractionResult(
                fund_name=re_extracted.fund_name,
                fund_data=re_extracted.fund_data,
                share_classes=re_extracted.share_classes,
                critic_results=[critic_result] + list(re_extracted.critic_results),
                pages_read=re_extracted.pages_read,
            )

        return updated

    async def _targeted_reextraction(self, fund_names: list[str]) -> None:
        """Re-extract specific funds that had quality issues."""
        self.logger.info(f"Targeted re-extraction for {len(fund_names)} funds")

        tasks = [self._extract_single_fund(name) for name in fund_names]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            if isinstance(result, FundExtractionResult):
                # Replace existing fund data
                existing = [
                    j for j, fd in enumerate(self.state.funds_data)
                    if fd.get("fund_name") == fund_names[i]
                ]
                if existing:
                    self.state.funds_data[existing[0]] = result.fund_data
                else:
                    merge_fund_extraction(self.state, result)

    # ------------------------------------------------------------------
    # Stage 4: ASSEMBLE
    # ------------------------------------------------------------------

    async def _stage_assemble(self) -> None:
        """Run assembly: failure recovery then graph building."""
        self.logger.start_phase("Assembly")

        # Failure recovery
        await self._safe_run("failure_recovery", self._run_failure_recovery)

        # Graph assembly
        await self._safe_run("assembler", self._run_assembler)

        self.logger.end_phase("Graph assembled")

    async def _run_failure_recovery(self) -> None:
        from fundreader.agents.failure_recovery import recover_failures

        self.state.record(event("assemble", "failure_recovery", "started"))
        result = await recover_failures(
            funds_data=list(self.state.funds_data),
            knowledge=self.resources.knowledge,
            pdf=self.resources.pdf,
            scanned_tables=self.state.scanned_tables,
            resources=self.resources,
            config=self.config,
        )
        merge_failure_recovery(self.state, result)

    async def _run_assembler(self) -> None:
        from fundreader.agents.assembler import assemble_graph

        self.state.record(event("assemble", "assembler", "started"))
        self._graph = await assemble_graph(
            umbrella_data=self.state.umbrella_data,
            funds_data=list(self.state.funds_data),
            knowledge=self.resources.knowledge,
            plan=self.state.extraction_plan,
            external_refs=dict(self.state.external_refs),
            logger=self.resources.logger,
        )

    # ------------------------------------------------------------------
    # Error handling and utilities
    # ------------------------------------------------------------------

    async def _safe_run(self, agent_name: str, coro_fn: Any, max_retries: int = 2) -> None:
        """Run an agent function with error classification and retry."""
        retry_count = 0
        while True:
            try:
                await coro_fn()
                return
            except Exception as e:
                retry_count += 1
                self.state.record(event(
                    "pipeline", agent_name, "failed",
                    error=str(e), retry=retry_count,
                ))

                decision = await classify_error(
                    e, agent_name, retry_count, self.resources, self.config,
                )
                self.state.record(event(
                    "pipeline", "orchestrator", "decision",
                    action=decision.action,
                    target=agent_name,
                    reasoning=decision.reasoning,
                ))

                if decision.action == "retry_agent" and retry_count <= max_retries:
                    self.logger.warning(
                        f"Retrying {agent_name} (attempt {retry_count + 1})",
                    )
                    continue
                elif decision.action == "skip_stage":
                    self.logger.warning(f"Skipping {agent_name}: {decision.reasoning}")
                    return
                else:
                    raise

    async def _cleanup(self) -> None:
        """Release resources."""
        self.pdf.close()
        await asyncio.sleep(0.1)
        gc.collect()

    def _get_stats(self) -> dict:
        """Collect pipeline statistics."""
        resolver_stats = {}
        for evt in self.state.events:
            if evt.agent == "failure_recovery" and evt.event_type == "completed":
                resolver_stats = evt.data
                break

        entity_stats = {}
        for evt in self.state.events:
            if evt.agent == "entity_resolver" and evt.event_type == "completed":
                entity_stats = evt.data
                break

        avg_confidence = 0.0
        if self.state.critic_results:
            scores = [
                getattr(cr, "overall_confidence", 0.5)
                for cr in self.state.critic_results
            ]
            avg_confidence = sum(scores) / len(scores) if scores else 0.0

        return {
            "explorers": len(self.state.exploration_notes),
            "funds_planned": (
                self.state.extraction_plan.total_funds
                if self.state.extraction_plan
                else 0
            ),
            "funds_extracted": len(self.state.funds_data),
            "broadcast_tables": self.state.parsed_broadcast_tables,
            "critic_verifications": len(self.state.critic_results),
            "average_confidence": round(avg_confidence, 4),
            "table_scan": {
                "tables_found": len(self.state.scanned_tables),
                "pages_with_tables": len(self.state.pages_with_tables),
            },
            "external_refs": {
                "refs_found": len(self.state.external_refs),
            },
            "entity_resolution": entity_stats,
            "resolver": resolver_stats,
            "errors": self.state.errors.summary() if self.state.errors else {},
            "events": len(self.state.events),
        }

    @property
    def cost_tracker(self) -> CostTracker:
        """Access cost tracker for summary."""
        return self.resources.cost_tracker

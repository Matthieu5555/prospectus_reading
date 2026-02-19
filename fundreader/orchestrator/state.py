"""Pipeline context and runtime configuration for Fundreader v2.

PipelineContext is the shared context passed to every agent via
RunContextWrapper[PipelineContext]. It is never sent to the LLM —
only accessible by tool functions.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import fitz  # PyMuPDF

from fundreader.core.config import (
    REASONING_MODEL,
    EXECUTION_MODEL,
    MAX_CONCURRENT,
)
from fundreader.tools.cost import CostTracker


@dataclass
class RuntimeConfig:
    """Runtime configuration for a single extraction run.

    Defaults come from core/config.py, overridable per-run
    via CLI flags or the library API.
    """
    reasoning_model: str = REASONING_MODEL
    execution_model: str = EXECUTION_MODEL
    max_concurrent: int = MAX_CONCURRENT
    enable_critic: bool = True
    dry_run: bool = False
    trace_verbose: bool = False


@dataclass
class PipelineContext:
    """Shared context passed to all agents via RunContextWrapper.

    Never sent to the LLM. Provides:
    - PDF document handle (PyMuPDF fitz.Document)
    - Cost tracker for token/USD accumulation
    - Runtime config (models, concurrency, flags)
    - Trace ID for correlating logs across a run
    """
    pdf_document: fitz.Document
    cost_tracker: CostTracker = field(default_factory=CostTracker)
    config: RuntimeConfig = field(default_factory=RuntimeConfig)
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))

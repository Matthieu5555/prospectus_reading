# Prospectus Reading - Project Context

## Project Overview

**Fundreader** extracts structured, machine-readable data from UCITS fund prospectuses (200-600+ page legal PDFs) into a hierarchical JSON graph: Umbrella → SubFunds → ShareClasses. Every extracted value includes full provenance (source page, exact quote, confidence score).

## BMAD Framework

This project uses the **BMAD** workflow framework (v6.0.1) for structured product development.

- BMAD root: `_bmad/`
- Configuration: `_bmad/_config/manifest.yaml`
- Memory/preferences: `_bmad/_memory/config.yaml`
- Available workflows: `_bmad/_config/workflow-manifest.csv`
- Available agents: `_bmad/_config/agent-manifest.csv`
- Documentation standards: `_bmad/_memory/tech-writer-sidecar/documentation-standards.md`

Use `/bmad-help` for guidance on workflows and next steps.

## Tech Stack & Tooling

- **Language**: Python 3.13+
- **Package manager**: `uv` (all commands via `uv run`, deps via `uv add`, install via `uv sync`)
- **Agent framework**: OpenAI Agents SDK (`openai-agents`, import as `agents`)
- **PDF parsing**: PyMuPDF (`pymupdf`)
- **Structured output**: Pydantic v2 models
- **Testing**: pytest + pytest-asyncio

### uv Rules

- **All new agents, scripts, and tools MUST use `uv`** for dependency management
- Run commands: `uv run <command>`
- Add dependencies: `uv add <package>`
- Dev dependencies: `uv add --group dev <package>`
- Never use `pip install` directly
- Lock file: `uv.lock` (committed to repo)

## Architecture

### Pipeline Architecture (v2)

A 6-stage orchestrator-mediated pipeline using OpenAI Agents SDK:

1. **Cartographer** → DocumentMap (structure, sections, fund locations)
2. **Scout** (N parallel) → ChunkExplorations (entities, fields per chunk)
3. **Strategist** → ExtractionPlan (per-fund page assignments)
4. **Extractor** (N parallel) + **Table Reader** (N parallel) → FundExtractions + TableExtractions
5. **Critic** (N parallel) → VerificationResults
6. **Assembler** (code-only) → ProspectusGraph + ConstraintCSV

Key files:
- Orchestrator: `fundreader/orchestrator/engine.py`
- Pipeline context: `fundreader/orchestrator/state.py`
- Agents: `fundreader/agents/` (one file per agent)
- Models: `fundreader/models/` (output.py, internal.py, errors.py, constraints.py)
- Tools: `fundreader/tools/` (pdf.py, cost.py)
- Prompts: `fundreader/prompts/` (.md files, one per agent)
- Config: `fundreader/core/config.py`
- Assembler: `fundreader/assembler/` (merge, gap_fill, validate, constraints)
- Tests: `tests/` (at project root)

### Agent Swarm Design

| Agent | Role | Model | Parallelism |
|-------|------|-------|-------------|
| **Cartographer** | Map document structure via vision + TOC | GPT-4o | 1 |
| **Scout** (N instances) | Explore chunks, find entities and fields | GPT-4o-mini | Per-chunk |
| **Strategist** | Synthesize exploration into extraction plan | GPT-4o | 1 |
| **Extractor** (N instances) | Extract per-fund structured data | GPT-4o-mini | Per-fund |
| **Table Reader** | Parse pre-scanned tables into structured data | GPT-4o-mini | Per-table-group |
| **Critic** (N instances) | Verify extractions against source pages | GPT-4o | Per-fund |
| **Assembler** | Merge, deduplicate, gap-fill, produce final graph | Code-only | 1 |

### Key Design Decisions

- Orchestrator-mediated pipeline: agents never communicate directly; orchestrator runs stages and feeds typed results forward
- Two-tier model strategy: REASONING_MODEL (Cartographer, Strategist, Critic) + EXECUTION_MODEL (Scout, Extractor, Table Reader)
- 7 granular PDF @function_tool functions shared across agents
- PipelineContext passed via RunContextWrapper (never sent to LLM)
- Prompts in dedicated .md files, not inline strings
- Assembler is pure Python — no LLM calls
- Exceptions with catch-at-orchestrator for per-fund fault isolation

## Output Schema

Final output is a `ProspectusGraph`:
```
ProspectusGraph
├── umbrella: Umbrella (name, legal_form, domicile, inception_date, service_providers, constraints)
├── sub_funds: list[SubFund] (objective, policy, benchmark, asset_class, geographic_focus, constraints, share_classes)
│   └── share_classes: list[ShareClass] (name, ISIN, currency, fees, dealing_info, investor_restrictions)
└── metadata: (extraction_stats, confidence_distribution, unresolved_questions)
```

Every field wrapped in `ExtractedValue` with: `value`, `source_page`, `source_quote`, `confidence`, `extraction_pass`, `rationale`.

## Development Commands

```bash
# Run extraction
uv run extract inputs/jpm_umbrella.pdf -o outputs/json/

# Run with smart models for high-impact phases
uv run extract inputs/jpm_umbrella.pdf -o outputs/json/ --smart-model

# Visualize results
uv run visualize outputs/json/jpm_umbrella.json

# Run tests
uv run pytest tests/
```

## Code Conventions

- Immutable state: agents never mutate shared state; return results for orchestrator to merge
- Type everything: all function signatures fully typed, all data classes are Pydantic models
- Prompts in dedicated .md files: `fundreader/prompts/` directory, not inline strings
- Config in one place: `fundreader/core/config.py` for all thresholds and constants
- Tests at project root: `tests/`

## Environment

- API keys in `.env` (see `.env.example`)
- Never commit secrets
- Test PDFs in `inputs/`, outputs in `outputs/`

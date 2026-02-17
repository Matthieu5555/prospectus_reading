# Prospectus Entity Extraction

This project reads UCITS fund prospectuses (those dense, 200-400 page legal PDFs that describe everything about a fund) and turns them into structured, machine-readable data. It does this using a team of AI agents that work together, much like a group of analysts would: one scans the document for structure, another plans what to extract, a third reads and extracts values, and an optional fourth double-checks the work.

The output is a hierarchical JSON graph: an **umbrella fund** contains **sub-funds**, which contain **share classes**, each annotated with provenance (which page, which quote, how confident the system is).

Think of it like this: imagine handing a 300-page legal document to a new analyst and asking them to fill out a spreadsheet with every fund's ISIN, fees, investment constraints, and objectives. This system automates that process.

## Quick start

```bash
# 1. Install dependencies
uv sync

# 2. Set up your API key
cp .env.example .env
# Edit .env and paste your OpenRouter key (https://openrouter.ai/keys)

# 3. Drop a prospectus PDF into inputs/ and run
uv run extract inputs/jpm_umbrella.pdf
```

Output lands in `outputs/json/`. That's it.

For best quality, enable critic verification and multiple extraction passes:

```bash
uv run extract --critic -g 3 inputs/jpm_umbrella.pdf
```

A few other useful flags:

```bash
# Cheap test run: only extract the first 5 funds
uv run extract --max-funds 5 inputs/jpm_umbrella.pdf

# Use a different smart model for exploration/planning (default: gpt-4o)
uv run extract --smart-model openrouter/openai/gpt-4-turbo inputs/jpm_umbrella.pdf

# Discover fields beyond the standard schema
uv run extract --discover-bonus inputs/jpm_umbrella.pdf
```

Run `uv run extract --help` for the full option list.

## Reviewing extraction quality

After an extraction completes, you'll have a JSON file in `outputs/json/`. The natural question is: did it actually work? The project ships with a visualizer that answers this:

```bash
uv run visualize outputs/json/jpm_umbrella.json
```

This opens a searchable dashboard where you can click any extracted value and see exactly where it came from: the page number, the confidence score, and the literal quote from the PDF. It's how you spot-check whether the system found real data or hallucinated something plausible-looking. The dashboard also shows cost breakdowns (how much you spent on API calls), unresolved questions (fields the system couldn't find), and schema suggestions (data patterns it noticed but couldn't categorize).

Why is this separate from the main pipeline? Because extraction and review are different activities. Extraction is automated and costs money (every LLM call has a price). Review is manual and free (you're just reading HTML). You'll often re-review old outputs days later without wanting to re-run extraction. Keeping them separate means you can iterate on the visualizer without touching the extraction code, and vice versa.

## How it works

The system is an agent-based pipeline organized into four stages. Each stage contains specialized agents that read from an immutable state snapshot, do their work, and emit events that produce the next snapshot. If you want to understand the architecture, **start by reading `fundreader/orchestrator/`** -- it dispatches agents and manages state transitions.

### Why agents and immutable state?

You might wonder: why not just have one big function that does everything? Two reasons. First, testability -- each agent can be tested in isolation with mocked inputs. Second, reliability -- immutable state snapshots with event sourcing mean you can inspect the system's state at any point without worrying about mutations from concurrent agents. Every state transition is an explicit event, which makes debugging straightforward: you can replay the event log to understand exactly what happened and why.

There's a distinction between **stages** and **agents**. Stages are orchestration boundaries that group related work and manage state transitions. Agents are the LLM-calling workers that stages spawn -- they do the actual reading and extraction. This split means you can test an agent (e.g., "does the reader correctly extract ISINs from this text?") without running the whole pipeline.

Here's what happens when you run an extraction:

**Stage 1: Discovery.** The pipeline builds a mental model of the PDF through four parallel activities. The **Skeleton** agent detects the table of contents and document structure, using PyMuPDF's native TOC extraction when available and falling back to regex-based heading detection. **TableScan** finds data tables (fee tables, ISIN listings) by scanning every page for table structures, extracting column headers and row data, then classifying tables by content type. **ExternalRefScan** identifies when field values live in external documents (KIIDs, annual reports) rather than in the prospectus itself, using both table cell detection and proximity-based text matching. Finally, **Exploration** sends LLM agents to scan the document in parallel chunks, producing structured notes about which funds appear on which pages, what relationships exist between them, and any notable patterns. The agents don't extract values yet -- they just map the territory.

**Stage 2: Planning.** The system takes the discovery output and builds a work plan. **Entity Resolution** deduplicates fund mentions across exploration chunks using fuzzy string matching, producing a canonical fund list with aliases. A **Logic** step (pure Python, no LLM) analyzes exploration notes to determine which funds share pages, which tables are "broadcast" tables that apply to all funds, and what the document's structural logic is. Then the **Planner** agent creates an extraction recipe for each fund: which pages to read, which fields to extract from text vs. look up in tables, and the extraction priority order. The quality of this stage determines the quality of everything downstream.

**Stage 3: Extraction.** The plan is executed. First, umbrella-level fields (those that apply to all funds) are extracted once. Then per-fund extraction runs in parallel: for each fund, reader agents pull actual values (ISINs, fees, constraints, objectives) from the assigned pages. Table fields are looked up directly from pre-parsed tables without LLM involvement. Text fields go through LLM extraction with provenance tracking (source page, exact quote, confidence score). If gleaning is enabled (`-g 2+`), agents re-read pages looking for missed values. The optional **Critic** agent independently verifies extracted values and assigns calibrated confidence scores, using parsed tables as authoritative ground truth.

**Stage 4: Assembly.** Everything is tied into the final hierarchical graph. A **Failure Recovery** step retries failed extractions with broader search strategies. Then the assembler converts raw extraction dicts into typed Pydantic models (Umbrella, SubFund, ShareClass), runs gap-filling for umbrella-level fields, inherits values where appropriate, and computes quality metrics (confidence distribution, coverage stats, unresolved questions). The output is a `ProspectusGraph` ready for serialization.

If that sounds like a lot, the key insight is simple: the pipeline mimics how a human analyst would work. You'd skim the table of contents, note which pages cover which funds, plan your reading, then systematically extract data. The system does the same thing, just in parallel and with structured outputs.

## When things go wrong

Extraction failed or produced garbage? Here's how to debug common problems:

**Zero funds extracted**: Check whether the TOC was detected. Run with `--verbose` and look for the Skeleton output. If it says "No native TOC found" and falls back to regex detection, your PDF probably lacks bookmarks. Try a different PDF or check if the PDF was created by scanning (scanned PDFs often lack structural metadata).

**Funds detected but values are wrong**: Open the visualizer and click on a suspicious value. Check the "source quote" -- this is the literal text the LLM saw. If the quote is correct but the extraction is wrong, the LLM hallucinated. If the quote is garbage (garbled text, wrong section), the PDF text extraction failed. Multi-column layouts and unusual fonts often cause this.

**"External reference" for fields that exist in the document**: The ExternalRefScan agent might have false-positived. Check the logs for "Text proximity: field_name -> KIID" messages. If it's matching something like "ISIN codes are assigned by..." as an external reference, the keyword detection is too aggressive.

**Token overflow errors**: Your PDF is too dense for the chunk size. Run with a smaller chunk size: `--chunk-size 15`. Or check if specific pages have unusually dense content (tables with hundreds of rows) -- the adaptive chunking should handle this, but edge cases exist.

**Extraction is slow**: Check your concurrency setting. Default is 5 parallel API calls. If you have headroom on rate limits, try `-c 10`. Also check if the critic is enabled (`--critic`) -- it doubles the LLM calls. For test runs, disable it.

**Costs are higher than expected**: Run the visualizer and check the cost breakdown. Exploration and planning use the smart model by default when `--smart-model` is set. Per-fund extraction uses the fast model. If you're extracting 100 funds, most cost comes from volume, not model choice.

## Known limitations

The pipeline works well on standard UCITS prospectuses but has known weaknesses.

On **PDF quality**: the Skeleton agent relies on embedded PDF bookmarks, and PDFs without TOC metadata (scanned documents, poorly-generated exports) fall back to regex heading detection, which is unreliable. TableScan only detects actual PDF table objects -- tables created as formatted text or embedded as images will not be parsed. PyMuPDF text extraction can also struggle with multi-column layouts, unusual fonts, or PDFs with complex formatting.

On **structural assumptions**: the pipeline assumes an umbrella, subfund, share class hierarchy. Non-standard structures (multiple umbrellas, funds without share classes) may cause incorrect data inheritance. Only one prospectus per PDF is supported, and field schemas are tuned for UCITS prospectuses -- US mutual fund prospectuses have different terminology and structure.

On **detection gaps**: ExternalRefScan catches explicit "See KIID" patterns but misses subtle references like "published separately" without naming the document. Entity resolution fuzzy matching can miss unusual name variants or incorrectly merge similarly-named but distinct funds. And despite critic verification, LLMs can confidently fabricate plausible-looking values -- always spot-check high-stakes extractions.

On **performance**: documents over 500 pages may hit token limits or memory constraints, and high concurrency with cheap models may trigger rate limiting.

## Project structure

```
inputs/                  # Place prospectus PDFs here
outputs/                 # Extraction results land here (json/, logs/)
visualizer/              # HTML report generator (see "Reviewing extraction quality")
fundreader/
  cli.py                 # CLI entry point
  state.py               # Immutable state snapshots with event sourcing
  orchestrator/          # Pipeline orchestrator, read this first
  agents/                # Specialized agents (explorer, planner, fund_extractor, critic)
  core/                  # PDF reader, search, config, logging, error handling
  domain/                # Domain logic (entity resolution, structural analysis)
  prompts/               # LLM prompt templates
  pydantic_models/       # Output schemas (Umbrella, SubFund, ShareClass)
```

The separation between `agents/` and `orchestrator/` might seem redundant -- both "do work," right? But they serve different purposes. The orchestrator manages sequencing and state: "first we discover, then we plan, then we extract." Agents do the actual LLM work: "read these pages and find the ISINs." This separation lets you unit-test agents with fake PDF text without running the whole pipeline, and it lets you add new agents without touching orchestration code.

## Using as a library

```python
import asyncio
from fundreader.orchestrator import Orchestrator

async def main():
    orchestrator = Orchestrator(
        pdf_path="prospectus.pdf",
        smart_model="openrouter/openai/gpt-4o",  # For exploration/planning
        max_concurrent=5,
        use_critic=True,
        gleaning_passes=2,
    )
    graph = await orchestrator.run()
    # graph is a ProspectusGraph, Pydantic model with .model_dump()

asyncio.run(main())
```

The main types you'll interact with are `ProspectusGraph`, `Umbrella`, `SubFund`, `ShareClass`, and `ExtractedValue`. Every field that comes from the document is wrapped in `ExtractedValue`, which carries the raw value plus provenance (source page, quote, confidence, rationale).

## Running tests

```bash
uv sync --group dev
pytest
```

The test suite covers agent logic, assembly, constraint parsing, provenance tracking, the knowledge graph, and end-to-end integration. Tests mock the PDF reader and LLM responses, so no API key is needed.

## Configuration

All tunable constants live in `fundreader/core/config.py`, heavily documented with explanations of what each value controls and why it was chosen. The defaults work well for typical prospectuses. The most common things to tweak are:

- **Smart model** (`--smart-model`): Model for high-impact agents (exploration, planning, umbrella extraction). Default `gpt-4o`. These agents require better reasoning since their output affects all downstream extraction.
- **Concurrency** (`-c`): How many API calls run in parallel. Default 5. Higher is faster but may hit rate limits.
- **Gleaning** (`-g`): Number of extraction passes. 1 means single-pass, 2+ means the system re-reads pages looking for values it missed. More passes = better recall, higher cost. 3 is a good maximum; beyond that you hit diminishing returns.
- **Critic** (`--critic`): Adds an independent verification step. Slower and more expensive, but catches hallucinations and assigns calibrated confidence scores. The critic receives parsed tables as "ground truth", so if there's a discrepancy between LLM extraction and table parsing, the table wins.

### Model tiers

The pipeline uses a two-tier model approach:

- **Smart model** (`gpt-4o` by default): Used for exploration, planning, and umbrella extraction -- agents where reasoning quality significantly impacts downstream results. Override with `--smart-model`.
- **Fast model** (`gpt-4o-mini` by default): Used for per-fund extraction and critic verification -- high-volume operations where cost matters more than reasoning depth.

Why not just use the smart model everywhere? Because errors in early stages cascade. If exploration misses a fund, planning won't include it, and extraction will never look for it. Those early agents justify the higher cost. But per-fund extraction is repetitive work -- reading pages, finding ISINs, parsing fees -- that benefits more from parallelism than deep reasoning. Running 50 parallel fast-model calls beats 5 sequential smart-model calls for this workload.

### LLM Providers

The system supports multiple LLM providers via [LiteLLM](https://docs.litellm.ai/). Set the `LLM_PROVIDER` environment variable to switch.

#### OpenRouter (default)

```bash
# .env
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-or-...
```

OpenRouter is an API gateway that provides access to multiple model providers (OpenAI, Anthropic, etc.) through a single API.

#### Azure OpenAI

For enterprise deployments on Azure:

```bash
# .env
LLM_PROVIDER=azure
AZURE_API_KEY=your-azure-api-key
AZURE_API_BASE=https://your-resource.openai.azure.com/
AZURE_API_VERSION=2024-02-15-preview

# Optional: customize deployment names (defaults to gpt-4o and gpt-4o-mini)
AZURE_DEPLOYMENT_GPT_4O=my-gpt4o-deployment
AZURE_DEPLOYMENT_GPT_4O_MINI=my-gpt4o-mini-deployment
```

The model names automatically adapt to the provider. When using Azure, the `--smart-model` flag accepts Azure deployment names:

```bash
# Azure example
uv run extract --smart-model azure/my-custom-gpt4 inputs/prospectus.pdf
```

### Programmatic configuration

```python
orchestrator = Orchestrator(
    pdf_path="prospectus.pdf",
    smart_model="openrouter/openai/gpt-4o",       # High-impact agents (default)
    reader_model="openrouter/openai/gpt-4o-mini", # Per-fund extraction (default)
)
```

"""CLI entry point for Fundreader v2.

Usage:
    uv run extract <pdf> -o <dir>
    uv run extract <pdf> -o <dir> --dry-run
    uv run extract <pdf> -o <dir> --model gpt-4o --max-concurrent 3
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Fundreader v2 — UCITS prospectus extraction",
    )
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument(
        "-o", "--output", default="outputs",
        help="Output directory (default: outputs)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override model for all agents",
    )
    parser.add_argument(
        "--smart", action="store_true",
        help="Use reasoning model for all agents",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=None,
        help="Max parallel agent runs (default: 5)",
    )
    parser.add_argument(
        "--trace", action="store_true",
        help="Enable verbose tracing output",
    )
    parser.add_argument(
        "--no-critic", action="store_true",
        help="Skip critic verification pass",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run understanding only, output extraction plan",
    )
    parser.add_argument(
        "--stdout", action="store_true",
        help="Write JSON output to stdout instead of file",
    )
    parser.add_argument(
        "--json-errors", action="store_true",
        help="Output errors as structured JSON to stderr",
    )

    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        _error(f"File not found: {pdf_path}", args.json_errors)
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build runtime config
    from fundreader.orchestrator.state import RuntimeConfig
    from fundreader.core.config import REASONING_MODEL

    config = RuntimeConfig()
    if args.model:
        config.reasoning_model = args.model
        config.execution_model = args.model
    if args.smart:
        config.reasoning_model = REASONING_MODEL
        config.execution_model = REASONING_MODEL
    if args.max_concurrent is not None:
        config.max_concurrent = args.max_concurrent
    if args.no_critic:
        config.enable_critic = False
    if args.dry_run:
        config.dry_run = True
    if args.trace:
        config.trace_verbose = True

    try:
        if args.dry_run:
            asyncio.run(_run_dry_run(pdf_path, output_dir, config, args.stdout))
        else:
            asyncio.run(_run_full(pdf_path, output_dir, config, args.stdout))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        _error(str(e), args.json_errors)
        # Determine exit code
        from fundreader.models.errors import ExtractionError
        if isinstance(e, ExtractionError):
            sys.exit(1)
        elif isinstance(e, NotImplementedError):
            sys.exit(1)
        else:
            sys.exit(1)


async def _run_dry_run(
    pdf_path: Path,
    output_dir: Path,
    config: "RuntimeConfig",
    stdout: bool,
) -> None:
    """Run understanding pipeline only and output the extraction plan."""
    from fundreader.orchestrator.engine import run_understanding

    doc_map, explorations, plan = await run_understanding(pdf_path, config)

    # Serialize plan to JSON
    plan_data = {
        "document_map": doc_map.model_dump(),
        "explorations": [e.model_dump() for e in explorations],
        "extraction_plan": plan.model_dump(),
    }
    plan_json = json.dumps(plan_data, indent=2, default=str)

    if stdout:
        print(plan_json)
    else:
        out_file = output_dir / f"{pdf_path.stem}_plan.json"
        out_file.write_text(plan_json)
        print(f"Plan written to {out_file}", file=sys.stderr)

    print(
        f"\nDry-run complete: {len(plan.fund_assignments)} funds, "
        f"{len(plan.table_groups)} table groups",
        file=sys.stderr,
    )


async def _run_full(
    pdf_path: Path,
    output_dir: Path,
    config: "RuntimeConfig",
    stdout: bool,
) -> None:
    """Run the full extraction pipeline."""
    from fundreader.assembler.constraints import extract_constraints, write_csv
    from fundreader.orchestrator.engine import run_extraction

    graph = await run_extraction(pdf_path, config)

    # Serialize ProspectusGraph to JSON
    graph_json = json.dumps(graph.model_dump(), indent=2, default=str)

    if stdout:
        print(graph_json)
    else:
        out_file = output_dir / f"{pdf_path.stem}.json"
        out_file.write_text(graph_json)
        print(f"Output written to {out_file}", file=sys.stderr)

        # Write constraint CSV
        constraints = extract_constraints(graph)
        if constraints:
            csv_file = output_dir / f"{pdf_path.stem}_constraints.csv"
            write_csv(constraints, csv_file)
            print(f"Constraints written to {csv_file} ({len(constraints)} rows)", file=sys.stderr)

    # Summary
    n_funds = len(graph.sub_funds)
    n_classes = sum(len(f.share_classes) for f in graph.sub_funds)
    n_constraints = graph.metadata.constraint_count
    cost = graph.metadata.total_cost_usd

    print(
        f"\nExtraction complete: {n_funds} funds, {n_classes} share classes, "
        f"{n_constraints} constraints (${cost:.4f})",
        file=sys.stderr,
    )


def _error(message: str, json_errors: bool) -> None:
    """Print an error message to stderr."""
    if json_errors:
        import json as _json
        print(_json.dumps({"error": message}), file=sys.stderr)
    else:
        print(f"Error: {message}", file=sys.stderr)


if __name__ == "__main__":
    main()

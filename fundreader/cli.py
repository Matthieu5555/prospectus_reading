"""CLI entry point for Fundreader v2.

Usage:
    uv run extract <pdf> -o <dir>

Full CLI flags implemented in Story 3.5.
"""
import argparse
import asyncio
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

    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    try:
        import fundreader
        asyncio.run(fundreader.extract(pdf_path))
    except NotImplementedError as e:
        print(f"Not yet implemented: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

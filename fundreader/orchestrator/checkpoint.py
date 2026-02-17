"""Pipeline checkpoint: save and restore ExtractionState.

Allows the orchestrator to save state after each stage and resume
from a checkpoint if the pipeline crashes or is interrupted.

Currently uses JSON serialization. Events and append-only stores
(knowledge, graph) are NOT checkpointed — only the stage results.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from fundreader.state import ExtractionState

logger = logging.getLogger(__name__)


def _safe_serialize(data: Any) -> Any:
    """Convert non-serializable values to strings."""
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    if isinstance(data, (list, tuple)):
        return [_safe_serialize(item) for item in data]
    if isinstance(data, dict):
        return {str(k): _safe_serialize(v) for k, v in data.items()}
    return str(data)


def _state_to_dict(state: ExtractionState, stage_name: str) -> dict:
    """Convert state to a JSON-serializable dict."""
    return {
        "stage": stage_name,
        "timestamp": datetime.now().isoformat(),
        "skeleton_found": state.skeleton is not None,
        "tables_scanned": len(state.scanned_tables),
        "pages_with_tables": sorted(state.pages_with_tables),
        "external_refs": dict(state.external_refs),
        "exploration_chunks": len(state.exploration_notes),
        "canonical_funds": list(state.canonical_funds),
        "fund_name_variants": dict(state.fund_name_variants),
        "has_logic": state.document_logic is not None,
        "has_plan": state.extraction_plan is not None,
        "umbrella_data": state.umbrella_data,
        "funds_extracted": len(state.funds_data),
        "funds_data": state.funds_data,  # These are plain dicts, should be serializable
        "events": [
            {
                "timestamp": e.timestamp.isoformat(),
                "stage": e.stage,
                "agent": e.agent,
                "event_type": e.event_type,
                "data": _safe_serialize(e.data),
            }
            for e in state.events
        ],
    }


def save_checkpoint(
    state: ExtractionState, checkpoint_dir: Path, stage_name: str
) -> Path:
    """Save current state to a JSON checkpoint file.

    The file is named with the stage and a timestamp so multiple
    checkpoints can coexist in the same directory.

    Returns the path to the written checkpoint file.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"checkpoint_{stage_name}_{timestamp}.json"
    path = checkpoint_dir / filename

    data = _state_to_dict(state, stage_name)

    try:
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        logger.info("Checkpoint saved: %s", path)
    except Exception:
        logger.exception("Failed to save checkpoint to %s", path)
        raise

    return path


def list_checkpoints(checkpoint_dir: Path) -> list[dict]:
    """List all checkpoints in *checkpoint_dir*, sorted by timestamp.

    Returns a list of dicts with keys: stage, timestamp, path.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return []

    results: list[dict] = []
    for p in checkpoint_dir.glob("checkpoint_*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            results.append(
                {
                    "stage": data.get("stage", "unknown"),
                    "timestamp": data.get("timestamp", ""),
                    "path": p,
                }
            )
        except Exception:
            logger.warning("Skipping unreadable checkpoint: %s", p)

    results.sort(key=lambda r: r["timestamp"])
    return results


def load_checkpoint(checkpoint_path: Path) -> dict:
    """Load and return the checkpoint dict from a JSON file."""
    checkpoint_path = Path(checkpoint_path)
    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    logger.info("Loaded checkpoint: %s (stage=%s)", checkpoint_path, data.get("stage"))
    return data

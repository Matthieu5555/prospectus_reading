"""Entity resolver agent -- consolidates fund names from exploration into canonical entities.

Runs after exploration and before planning to deduplicate fund mentions, resolve
variants to canonical names using the document's own TOC as ground truth, and
extract the umbrella name. An LLM is used only when heuristic matching cannot
disambiguate similar names.
"""

from __future__ import annotations

import logging
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from fundreader.core.fund_names import (
    normalize_fund_name,
    fund_names_match,
    strip_umbrella_prefix,
    deduplicate_fund_names,
    deduplicate_with_llm,
    FundNameMapping,
)

if TYPE_CHECKING:
    from fundreader.agents.types import AgentConfig, AgentResources, EntityResolutionResult
    from fundreader.pydantic_models.exploration_models import (
        DocumentSkeleton,
        ExplorationNotes,
    )

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

_MIN_CONFIDENCE = 0.4
_LLM_DISAMBIGUATION_THRESHOLD = 15  # Use LLM if more than this many unique names
_FUZZY_MATCH_THRESHOLD = 0.85


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def resolve_entities(
    exploration_notes: list[ExplorationNotes],
    skeleton: DocumentSkeleton | None,
    resources: AgentResources,
    config: AgentConfig,
) -> EntityResolutionResult:
    """Resolve fund entities from exploration notes into canonical names.

    This is the single entry-point for the entity resolver agent.

    Args:
        exploration_notes: Explorer outputs covering the whole document.
        skeleton: Document structure (TOC, sections). May be None.
        resources: Shared pipeline resources (LLM, cost tracker, logger).
        config: Agent configuration (models, concurrency limits).

    Returns:
        EntityResolutionResult with canonical fund list, variant mapping,
        and umbrella name.
    """
    from fundreader.agents.types import EntityResolutionResult

    if not exploration_notes:
        logger.warning("No exploration notes provided, returning empty resolution")
        return EntityResolutionResult(
            canonical_funds=[],
            fund_name_variants={},
            umbrella_name=None,
        )

    # Step 1: Collect all fund mentions from exploration notes
    all_mentions = _collect_fund_mentions(exploration_notes)
    total_mentions = len(all_mentions)
    logger.info("Collected %d fund mentions from %d explorer chunks", total_mentions, len(exploration_notes))

    if not all_mentions:
        umbrella = _extract_umbrella_name(skeleton, exploration_notes)
        return EntityResolutionResult(
            canonical_funds=[],
            fund_name_variants={},
            umbrella_name=umbrella,
        )

    # Step 2: Get canonical fund names from TOC (authoritative source)
    toc_fund_names = skeleton.get_toc_fund_names() if skeleton else []

    if toc_fund_names:
        # TOC-first path: map exploration mentions to TOC entries
        logger.info("Using %d canonical funds from TOC (authoritative)", len(toc_fund_names))
        name_mapping = _map_mentions_to_toc(all_mentions, toc_fund_names)
    else:
        # Fallback: deduplicate exploration mentions
        unique_names = sorted(set(m[0] for m in all_mentions))
        logger.info("No TOC funds, deduplicating %d unique names", len(unique_names))

        if len(unique_names) > _LLM_DISAMBIGUATION_THRESHOLD:
            # Many names - use LLM for better disambiguation
            name_mapping = await _deduplicate_with_llm_fallback(
                unique_names, all_mentions, resources, config
            )
        else:
            # Few names - heuristic is sufficient
            name_mapping = deduplicate_fund_names(all_mentions)

    # Step 3: Build variant mapping and score confidence
    clusters = _build_clusters(all_mentions, name_mapping, toc_fund_names)

    # Step 4: Filter low-confidence clusters
    valid_clusters: list[_FundCluster] = []
    filtered_count = 0
    for cluster in clusters:
        if cluster.confidence >= _MIN_CONFIDENCE:
            valid_clusters.append(cluster)
        else:
            filtered_count += 1
            logger.debug(
                "Filtered low-confidence cluster: %s (%.2f)",
                cluster.canonical_name,
                cluster.confidence,
            )

    # Step 5: Build final outputs
    canonical_funds = [c.canonical_name for c in valid_clusters]
    fund_name_variants: dict[str, str] = {}
    duplicates_merged = 0

    for cluster in valid_clusters:
        for variant in cluster.variants:
            fund_name_variants[variant] = cluster.canonical_name
        duplicates_merged += max(0, len(cluster.variants) - 1)

    # Step 6: Extract umbrella name
    umbrella_name = _extract_umbrella_name(skeleton, exploration_notes)

    logger.info(
        "Entity resolution complete: %d canonical funds, %d variants mapped, "
        "%d duplicates merged, %d filtered, umbrella=%s",
        len(canonical_funds),
        len(fund_name_variants),
        duplicates_merged,
        filtered_count,
        umbrella_name,
    )

    return EntityResolutionResult(
        canonical_funds=canonical_funds,
        fund_name_variants=fund_name_variants,
        umbrella_name=umbrella_name,
        total_mentions=total_mentions,
        duplicates_merged=duplicates_merged,
        low_confidence_filtered=filtered_count,
    )


# ---------------------------------------------------------------------------
# Internal types
# ---------------------------------------------------------------------------


class _FundCluster:
    """A cluster of fund name mentions that refer to the same fund."""

    __slots__ = ("canonical_name", "variants", "mention_count", "has_dedicated_section",
                 "from_toc", "explorer_chunks", "confidence")

    def __init__(self, canonical_name: str) -> None:
        self.canonical_name = canonical_name
        self.variants: list[str] = [canonical_name]
        self.mention_count: int = 0
        self.has_dedicated_section: bool = False
        self.from_toc: bool = False
        self.explorer_chunks: set[tuple[int, int]] = set()
        self.confidence: float = 0.3


# ---------------------------------------------------------------------------
# Helpers - mention collection
# ---------------------------------------------------------------------------


def _collect_fund_mentions(
    exploration_notes: list[ExplorationNotes],
) -> list[tuple[str, int]]:
    """Collect (name, page) pairs from exploration notes."""
    mentions: list[tuple[str, int]] = []
    for notes in exploration_notes:
        for fund in notes.funds_mentioned:
            mentions.append((fund.name, fund.page))
    return mentions


# ---------------------------------------------------------------------------
# Helpers - TOC mapping
# ---------------------------------------------------------------------------


def _map_mentions_to_toc(
    mentions: list[tuple[str, int]],
    toc_fund_names: list[str],
) -> FundNameMapping:
    """Map exploration mentions to TOC fund names using fuzzy matching.

    The TOC is the authoritative source. Each mention is matched to the
    best TOC entry via normalization, suffix matching, and fuzzy matching.
    """
    name_to_canonical: dict[str, str] = {}
    merge_groups: dict[str, list[str]] = {}
    duplicates_found = 0

    unique_mention_names = sorted(set(m[0] for m in mentions))

    for mention_name in unique_mention_names:
        best_match = _find_best_toc_match(mention_name, toc_fund_names)
        if best_match:
            name_to_canonical[mention_name] = best_match
            if best_match not in merge_groups:
                merge_groups[best_match] = [best_match]
            if mention_name != best_match and mention_name not in merge_groups[best_match]:
                merge_groups[best_match].append(mention_name)
                duplicates_found += 1

    # Ensure all TOC names are in the canonical list (even if no mentions matched)
    for toc_name in toc_fund_names:
        name_to_canonical.setdefault(toc_name, toc_name)

    return FundNameMapping(
        canonical_names=list(toc_fund_names),  # Preserve TOC order
        name_to_canonical=name_to_canonical,
        duplicates_found=duplicates_found,
        merge_groups={k: v for k, v in merge_groups.items() if len(v) > 1},
    )


def _find_best_toc_match(
    mention_name: str,
    toc_fund_names: list[str],
) -> str | None:
    """Find the best matching TOC fund name for a mention.

    Checks in order:
    1. Exact match after normalization
    2. Suffix match (handles "Umbrella - Fund Name" vs "Fund Name")
    3. Fuzzy match with high threshold
    """
    norm_mention = normalize_fund_name(mention_name)

    # Pass 1: exact or suffix match
    for toc_name in toc_fund_names:
        norm_toc = normalize_fund_name(toc_name)
        if norm_mention == norm_toc:
            return toc_name
        if norm_mention.endswith(norm_toc) or norm_toc.endswith(norm_mention):
            return toc_name

    # Also try after stripping umbrella prefix
    stripped = strip_umbrella_prefix(mention_name)
    if stripped != mention_name:
        norm_stripped = normalize_fund_name(stripped)
        for toc_name in toc_fund_names:
            norm_toc = normalize_fund_name(toc_name)
            if norm_stripped == norm_toc:
                return toc_name

    # Pass 2: fuzzy match
    best_match = None
    best_score = 0.0
    for toc_name in toc_fund_names:
        norm_toc = normalize_fund_name(toc_name)
        score = SequenceMatcher(None, norm_mention, norm_toc).ratio()
        if score > best_score and score >= _FUZZY_MATCH_THRESHOLD:
            best_score = score
            best_match = toc_name

    return best_match


# ---------------------------------------------------------------------------
# Helpers - LLM deduplication with fallback
# ---------------------------------------------------------------------------


async def _deduplicate_with_llm_fallback(
    unique_names: list[str],
    all_mentions: list[tuple[str, int]],
    resources: AgentResources,
    config: AgentConfig,
) -> FundNameMapping:
    """Try LLM deduplication, fall back to heuristic on failure."""
    try:
        logger.info("Using LLM for disambiguation of %d names", len(unique_names))
        mapping = await deduplicate_with_llm(
            unique_names,
            model=config.reader_model,
            cost_tracker=resources.cost_tracker,
        )
        logger.info(
            "LLM identified %d canonical funds, merged %d duplicates",
            len(mapping.canonical_names),
            mapping.duplicates_found,
        )
        return mapping
    except Exception as exc:
        logger.warning("LLM deduplication failed (%s), falling back to heuristic", exc)
        return deduplicate_fund_names(all_mentions)


# ---------------------------------------------------------------------------
# Helpers - cluster building and confidence scoring
# ---------------------------------------------------------------------------


def _build_clusters(
    all_mentions: list[tuple[str, int]],
    name_mapping: FundNameMapping,
    toc_fund_names: list[str],
) -> list[_FundCluster]:
    """Build scored clusters from name mapping and mention data."""
    # Build mention metadata keyed by name for fast lookup
    mention_meta: dict[str, _MentionMeta] = {}
    for name, page in all_mentions:
        if name not in mention_meta:
            mention_meta[name] = _MentionMeta()
        mention_meta[name].count += 1
        mention_meta[name].pages.add(page)

    toc_set = set(toc_fund_names)

    clusters_by_canonical: dict[str, _FundCluster] = {}

    # Ensure all canonical names have a cluster
    for canonical in name_mapping.canonical_names:
        cluster = _FundCluster(canonical)
        cluster.from_toc = canonical in toc_set
        clusters_by_canonical[canonical] = cluster

    # Assign mentions to clusters
    for name, page in all_mentions:
        canonical = name_mapping.name_to_canonical.get(name)
        if canonical and canonical in clusters_by_canonical:
            cluster = clusters_by_canonical[canonical]
            cluster.mention_count += 1
            if name not in cluster.variants:
                cluster.variants.append(name)

    # Score confidence
    for cluster in clusters_by_canonical.values():
        _score_confidence(cluster, toc_set)

    return list(clusters_by_canonical.values())


class _MentionMeta:
    __slots__ = ("count", "pages")

    def __init__(self) -> None:
        self.count = 0
        self.pages: set[int] = set()


def _score_confidence(cluster: _FundCluster, toc_set: set[str]) -> None:
    """Score confidence for a cluster based on evidence signals."""
    if cluster.from_toc:
        # TOC-sourced funds start high
        confidence = 0.7
    else:
        confidence = 0.3

    # Has dedicated section: not tracked at cluster level in v2,
    # but multiple mentions is a positive signal
    if cluster.mention_count >= 2:
        confidence += min(cluster.mention_count - 1, 2) * 0.05

    if cluster.mention_count >= 1:
        confidence += 0.1

    # Penalise non-TOC entries that look like umbrella names
    if not cluster.from_toc:
        name_lower = cluster.canonical_name.lower()
        if len(cluster.canonical_name) < 20 and "fund" not in name_lower:
            confidence -= 0.2
        if cluster.canonical_name.replace(" ", "").isalnum() and len(cluster.canonical_name) < 10:
            confidence -= 0.3

    cluster.confidence = max(0.0, min(1.0, confidence))


# ---------------------------------------------------------------------------
# Helpers - umbrella name extraction
# ---------------------------------------------------------------------------


def _extract_umbrella_name(
    skeleton: DocumentSkeleton | None,
    exploration_notes: list[ExplorationNotes],
) -> str | None:
    """Extract the umbrella / management company name.

    Strategy:
    1. Look for a top-level section in skeleton that is NOT a fund section
       (often the first section is the umbrella entity).
    2. Check exploration observations for umbrella mentions.
    3. Infer from fund name prefixes (e.g., "JPMorgan Investment Funds - X"
       implies umbrella is "JPMorgan Investment Funds").
    """
    # Strategy 1: skeleton top-level section
    if skeleton and skeleton.sections:
        for section in skeleton.sections:
            if section.level == 1 and section.section_type not in ("fund_section", "toc", "appendix"):
                name = section.name.strip()
                # Heuristic: umbrella names often contain "fund" or "investment"
                name_lower = name.lower()
                if any(kw in name_lower for kw in ("fund", "investment", "sicav", "ucits")):
                    return name

    # Strategy 2: exploration observations
    for notes in exploration_notes:
        for obs in notes.observations:
            obs_lower = obs.lower()
            if "umbrella" in obs_lower or "management company" in obs_lower:
                # Try to extract the name from the observation
                # Pattern: "Umbrella: XYZ" or "The umbrella fund is XYZ"
                for sep in [":", "is ", "named "]:
                    if sep in obs_lower:
                        idx = obs_lower.index(sep) + len(sep)
                        candidate = obs[idx:].strip().rstrip(".")
                        if 5 < len(candidate) < 120:
                            return candidate

    # Strategy 3: infer from fund name prefixes
    prefix_counts: dict[str, int] = {}
    for notes in exploration_notes:
        for fund in notes.funds_mentioned:
            original = fund.name
            stripped = strip_umbrella_prefix(original)
            if stripped != original:
                prefix = original[: len(original) - len(stripped)].rstrip(" -\u2013\u2014")
                prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1

    if prefix_counts:
        # Most common prefix is likely the umbrella name
        best_prefix = max(prefix_counts, key=prefix_counts.get)  # type: ignore[arg-type]
        return best_prefix

    return None

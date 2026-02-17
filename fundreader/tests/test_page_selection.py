"""Tests for fundreader.domain.page_selection.

Focuses on expand_pages_with_cross_refs (cross-reference page expansion)
and get_first_contiguous_block (page grouping helper).
"""

import pytest

from fundreader.domain.page_selection import (
    expand_pages_with_cross_refs,
    get_first_contiguous_block,
)
from fundreader.pydantic_models.exploration_models import (
    CrossReference,
    ExplorationNotes,
)


# ── expand_pages_with_cross_refs ──────────────────────────────────────────

class TestExpandPagesWithCrossRefs:
    """expand_pages_with_cross_refs adds target pages of internal
    cross-references that originate from within the fund's dedicated pages."""

    def _make_notes(self, cross_refs):
        """Helper: create minimal ExplorationNotes with given cross-references."""
        return [ExplorationNotes(
            page_start=1, page_end=100, cross_references=cross_refs,
        )]

    def test_basic_expansion(self):
        """Source page inside dedicated set, target page outside -> added."""
        notes = self._make_notes([
            CrossReference(
                text="See Appendix E",
                source_page=12,
                target_page=45,
                is_external=False,
            ),
        ])
        result = expand_pages_with_cross_refs([10, 11, 12], notes)
        assert 45 in result
        assert result == sorted(result)

    def test_no_cross_refs_returns_original(self):
        notes = self._make_notes([])
        original = [10, 11, 12]
        result = expand_pages_with_cross_refs(original, notes)
        assert result == original

    def test_external_refs_ignored(self):
        """Cross-references to external documents are not followed."""
        notes = self._make_notes([
            CrossReference(
                text="See KIID",
                source_page=12,
                target_page=None,
                is_external=True,
                external_doc="KIID",
            ),
        ])
        result = expand_pages_with_cross_refs([10, 11, 12], notes)
        assert result == [10, 11, 12]

    def test_source_outside_dedicated_not_followed(self):
        """Cross-refs from pages outside the fund's section are skipped."""
        notes = self._make_notes([
            CrossReference(
                text="See page 90",
                source_page=50,  # not in dedicated pages
                target_page=90,
                is_external=False,
            ),
        ])
        result = expand_pages_with_cross_refs([10, 11, 12], notes)
        assert result == [10, 11, 12]

    def test_target_already_in_dedicated_not_duplicated(self):
        notes = self._make_notes([
            CrossReference(
                text="See page 11",
                source_page=10,
                target_page=11,  # already in dedicated
                is_external=False,
            ),
        ])
        result = expand_pages_with_cross_refs([10, 11, 12], notes)
        assert result == [10, 11, 12]

    def test_cap_at_six_extra_pages(self):
        """At most 6 cross-ref pages are added to prevent context bloat."""
        refs = [
            CrossReference(
                text=f"See page {100 + i}",
                source_page=10,
                target_page=100 + i,
                is_external=False,
            )
            for i in range(10)
        ]
        notes = self._make_notes(refs)
        result = expand_pages_with_cross_refs([10, 11, 12], notes)
        extra_pages = [p for p in result if p not in [10, 11, 12]]
        assert len(extra_pages) == 6

    def test_unresolved_target_ignored(self):
        """Cross-refs with target_page=None are skipped."""
        notes = self._make_notes([
            CrossReference(
                text="See relevant section",
                source_page=10,
                target_page=None,
                is_external=False,
            ),
        ])
        result = expand_pages_with_cross_refs([10, 11, 12], notes)
        assert result == [10, 11, 12]


# ── get_first_contiguous_block ────────────────────────────────────────────

class TestGetFirstContiguousBlock:
    """get_first_contiguous_block returns the first run of consecutive
    pages, filtering out appendix mentions far from the fund section."""

    def test_single_block(self):
        assert get_first_contiguous_block([5, 6, 7]) == [5, 6, 7]

    def test_two_blocks_returns_first(self):
        assert get_first_contiguous_block([5, 6, 75, 76, 77]) == [5, 6]

    def test_single_page(self):
        assert get_first_contiguous_block([42]) == [42]

    def test_empty_input(self):
        assert get_first_contiguous_block([]) == []

    def test_all_non_contiguous(self):
        assert get_first_contiguous_block([10, 20, 30]) == [10]

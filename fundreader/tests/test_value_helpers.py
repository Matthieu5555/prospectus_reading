"""Tests for fundreader.core.value_helpers.

Covers the three public functions that handle NOT_FOUND detection and raw
value extraction across legacy (plain string) and provenance (dict) formats.
"""

import pytest

from fundreader.core.value_helpers import (
    get_raw_value,
    is_actionable_not_found,
    is_not_found,
)


# ── is_not_found ──────────────────────────────────────────────────────────

class TestIsNotFound:
    """is_not_found must recognise None, the sentinel string, and the
    provenance dict format, while rejecting real values."""

    def test_none_is_not_found(self):
        assert is_not_found(None) is True

    def test_plain_string_sentinel(self):
        assert is_not_found("NOT_FOUND") is True

    def test_provenance_dict_sentinel(self):
        assert is_not_found({"value": "NOT_FOUND", "source_page": None}) is True

    def test_real_string_value(self):
        assert is_not_found("LU0123456789") is False

    def test_real_provenance_dict(self):
        assert is_not_found({"value": "1.50%", "source_page": 45}) is False

    def test_empty_dict_is_not_not_found(self):
        # Empty dict has no "value" key equal to NOT_FOUND
        assert is_not_found({}) is False

    def test_dict_with_none_value(self):
        # {"value": None} -- value is None, not the sentinel string
        assert is_not_found({"value": None}) is False

    def test_numeric_value(self):
        assert is_not_found(0) is False
        assert is_not_found(1.5) is False

    def test_boolean_value(self):
        assert is_not_found(False) is False


# ── get_raw_value ─────────────────────────────────────────────────────────

class TestGetRawValue:
    """get_raw_value must unwrap provenance dicts while passing plain
    values through unchanged."""

    def test_plain_string(self):
        assert get_raw_value("Global Equity Fund") == "Global Equity Fund"

    def test_provenance_dict(self):
        data = {"value": "1.50%", "source_page": 45, "confidence": 0.9}
        assert get_raw_value(data) == "1.50%"

    def test_none_returns_default(self):
        assert get_raw_value(None) is None
        assert get_raw_value(None, default="N/A") == "N/A"

    def test_not_found_sentinel_stays_as_is(self):
        # Plain NOT_FOUND is a real string value, not a dict
        assert get_raw_value("NOT_FOUND") == "NOT_FOUND"

    def test_provenance_not_found(self):
        assert get_raw_value({"value": "NOT_FOUND"}) == "NOT_FOUND"

    def test_numeric_passthrough(self):
        assert get_raw_value(42) == 42

    def test_list_passthrough(self):
        val = ["A (acc) EUR", "B (dist) USD"]
        assert get_raw_value(val) == val


# ── is_actionable_not_found ───────────────────────────────────────────────

class TestIsActionableNotFound:
    """is_actionable_not_found should flag NOT_FOUND values that need
    investigation while accepting valid reasons for absence."""

    def test_plain_none_is_actionable(self):
        # No reason info -> needs investigation
        assert is_actionable_not_found(None) is True

    def test_plain_sentinel_is_actionable(self):
        assert is_actionable_not_found("NOT_FOUND") is True

    def test_extraction_failed_is_actionable(self):
        val = {"value": "NOT_FOUND", "not_found_reason": "extraction_failed"}
        assert is_actionable_not_found(val) is True

    def test_no_reason_dict_is_actionable(self):
        val = {"value": "NOT_FOUND"}
        assert is_actionable_not_found(val) is True

    def test_in_external_doc_not_actionable(self):
        val = {"value": "NOT_FOUND", "not_found_reason": "in_external_doc"}
        assert is_actionable_not_found(val) is False

    def test_not_applicable_not_actionable(self):
        val = {"value": "NOT_FOUND", "not_found_reason": "not_applicable"}
        assert is_actionable_not_found(val) is False

    def test_not_in_document_not_actionable(self):
        val = {"value": "NOT_FOUND", "not_found_reason": "not_in_document"}
        assert is_actionable_not_found(val) is False

    def test_inherited_not_actionable(self):
        val = {"value": "NOT_FOUND", "not_found_reason": "inherited"}
        assert is_actionable_not_found(val) is False

    def test_real_value_is_not_actionable(self):
        assert is_actionable_not_found("MSCI World") is False
        assert is_actionable_not_found({"value": "1.50%"}) is False

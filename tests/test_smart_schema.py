"""Acceptance tests for the ``smart-run/1`` protocol contract (BBA-1)."""
from __future__ import annotations

import json

from betterbench.smart_schema import (
    RC_FILL_SENTINEL,
    SMART_SCHEMA_ID,
    new_document,
    validate_smart_run,
)


def measurement() -> dict:
    return {
        "session_id": "r1-conv",
        "replicate": 1,
        "category": "conv",
        "stage": "4k",
        "target_context_tokens": 4096,
        "peer_group": "solo",
        "client_count": 1,
        "prompt_tokens": 4100,
        "delta_context_tokens": 2048,
        "cache_n": 2050,
        "prompt_n": 2050,
        "max_tokens": 256,
        "completion_tokens": 128,
        "finish_reason": "stop",
        "ttft_ms": 120.5,
        "wall_ms": 1540.0,
        "timings": {"prompt_n": 2050, "cache_n": 2050,
                    "prompt_per_second": 4200.0, "predicted_n": 128,
                    "predicted_ms": 1400.0},
        "start_monotonic_ms": 1000.0,
        "end_monotonic_ms": 2540.0,
        "engine_instance_id": "pid-1234-start-20261230T101500Z",
        "engine_state": "process_warm",
        "prefix_state": "incremental",
        "storage_state": "verified_warm",
        "status": "ok",
        "missing": [],
    }


def complete_document() -> dict:
    doc = new_document()
    doc["run"] = {
        "profile": "compact",
        "rc_fill": None,
        "ple_hot_pct": {
            "pre": 41.0, "post": 42.5, "delta": 1.5, "scope": "snapshot",
        },
    }
    doc["sessions"] = [{
        "session_id": "r1-conv",
        "replicate": 1,
        "category": "conv",
        "measurements": [measurement(), {
            **measurement(),
            "stage": "16k",
            "target_context_tokens": 16384,
            "start_monotonic_ms": 2600.0,
            "end_monotonic_ms": 5100.0,
        }],
    }]
    doc["cells"] = [{
        "category": "conv",
        "stage": "16k",
        "target_context_tokens": 16384,
        "replicate_count": 5,
        "rc_fill": RC_FILL_SENTINEL,
        "ple_hot_pct": {
            "pre": None, "post": 42.5, "delta": None, "scope": "snapshot",
        },
    }]
    return doc


def test_new_document_is_minimal_and_valid():
    doc = new_document()
    assert doc["schema"] == SMART_SCHEMA_ID
    assert validate_smart_run(doc) == []


def test_complete_document_is_valid():
    doc = complete_document()
    assert validate_smart_run(doc) == []


def test_nullable_value_with_missing_entry_is_valid():
    doc = complete_document()
    m = doc["sessions"][0]["measurements"][0]
    m["cache_n"] = None
    m["timings"] = None
    m["missing"] = ["cache_n", "timings"]
    assert validate_smart_run(doc) == []


def test_missing_cache_n_key_without_missing_entry_is_flagged():
    doc = complete_document()
    m = doc["sessions"][0]["measurements"][0]
    del m["cache_n"]
    issues = validate_smart_run(doc)
    assert any("cache_n" in x for x in issues)


def test_null_cache_n_without_missing_entry_is_flagged():
    doc = complete_document()
    m = doc["sessions"][0]["measurements"][0]
    m["cache_n"] = None
    issues = validate_smart_run(doc)
    assert any("cache_n" in x and "missing" in x for x in issues)


def test_value_listed_in_missing_is_flagged():
    doc = complete_document()
    m = doc["sessions"][0]["measurements"][0]
    m["missing"] = ["cache_n"]
    issues = validate_smart_run(doc)
    assert any("cache_n" in x and "listed in missing" in x for x in issues)


def test_rc_fill_number_in_cell_is_flagged():
    doc = complete_document()
    doc["cells"][0]["rc_fill"] = 12.5
    issues = validate_smart_run(doc)
    assert any("cells[0].rc_fill" in x for x in issues)


def test_rc_fill_cell_requires_sentinel():
    doc = complete_document()
    doc["cells"][0]["rc_fill"] = "unknown"
    issues = validate_smart_run(doc)
    assert any("not_supplied_until_basalt_change" in x for x in issues)


def test_run_rc_fill_cumulative_at_most_once():
    doc = complete_document()
    doc["run"]["rc_fill"] = 12.0
    assert validate_smart_run(doc) == []
    doc["run"]["rc_fill_pct"] = 13.0
    issues = validate_smart_run(doc)
    assert any("at most one" in x for x in issues)


def test_run_rc_fill_phase_mapping_is_flagged():
    doc = complete_document()
    doc["run"]["rc_fill"] = {"prefill": 12.0, "decode": 13.0}
    issues = validate_smart_run(doc)
    assert any("per-phase" in x for x in issues)


def test_unknown_state_values_are_flagged():
    for field, bad in (("engine_state", "warmish"),
                       ("prefix_state", "cached"),
                       ("storage_state", "maybe_warm")):
        doc = complete_document()
        doc["sessions"][0]["measurements"][0][field] = bad
        issues = validate_smart_run(doc)
        assert any(field in x for x in issues), (field, issues)


def test_explicit_unknown_state_values_are_valid():
    for field in ("engine_state", "prefix_state", "storage_state"):
        doc = complete_document()
        doc["sessions"][0]["measurements"][0][field] = "unknown"
        assert validate_smart_run(doc) == []


def test_ple_hot_snapshot_shape_and_missing_pre_rule():
    doc = complete_document()
    doc["run"]["ple_hot_pct"] = {
        "pre": None, "post": 40.0, "delta": 2.0, "scope": "snapshot",
    }
    issues = validate_smart_run(doc)
    assert any("delta must be empty" in x for x in issues)


def test_ple_hot_phase_mapping_is_flagged():
    doc = complete_document()
    doc["cells"][0]["ple_hot_pct"] = {"prefill": 40.0, "decode": 41.0}
    issues = validate_smart_run(doc)
    assert any("scope must be 'snapshot'" in x for x in issues)
    assert any("only pre/post/delta/scope" in x for x in issues)


def test_end_before_start_is_flagged():
    doc = complete_document()
    m = doc["sessions"][0]["measurements"][0]
    m["end_monotonic_ms"] = m["start_monotonic_ms"] - 1.0
    issues = validate_smart_run(doc)
    assert any("end_monotonic_ms" in x for x in issues)


def test_non_object_document_returns_issue_not_exception():
    issues = validate_smart_run(["not", "a", "document"])
    assert issues and "expected object" in issues[0]


def test_json_roundtrip_is_lossless():
    doc = complete_document()
    text = json.dumps(doc, ensure_ascii=False, sort_keys=True)
    restored = json.loads(text)
    assert restored == doc
    assert validate_smart_run(restored) == []


# --------------------------------------------------------------------------- #
# BBA-1 review fixes (Hy41 F1-F4)
# --------------------------------------------------------------------------- #
def test_cells_live_at_root_and_are_not_part_of_run_rc_scan():
    doc = complete_document()
    assert "cells" in doc and isinstance(doc["cells"], list)
    assert "cells" not in doc["run"]
    assert doc["cells"][0]["rc_fill"] == RC_FILL_SENTINEL
    assert validate_smart_run(doc) == []


def test_mixed_key_ple_hot_does_not_raise():
    doc = complete_document()
    doc["run"]["ple_hot_pct"] = {1: 1.0, "a": 2.0}
    issues = validate_smart_run(doc)
    assert isinstance(issues, list)
    assert any("ple_hot_pct" in x for x in issues)


def test_cyclic_document_reports_issue_not_recursion_error():
    doc = complete_document()
    loop: dict = {}
    loop["self"] = loop
    doc["run"]["cycle"] = loop
    issues = validate_smart_run(doc)
    assert isinstance(issues, list)
    assert any("cyclic reference" in x for x in issues)


def test_cell_metrics_rc_fill_bypass_is_flagged():
    doc = complete_document()
    doc["cells"][0]["metrics"] = {"rc_fill": 12.5}
    issues = validate_smart_run(doc)
    assert any("metrics.rc_fill" in x for x in issues)


def test_cell_rc_pct_alias_and_session_rc_number_are_flagged():
    doc = complete_document()
    doc["cells"][0]["rc_pct"] = 12.5
    doc["sessions"][0]["measurements"][0]["metrics"] = {"rc_fill": 3.0}
    issues = validate_smart_run(doc)
    assert any("rc_pct" in x for x in issues)
    assert any("measurements[0].metrics.rc_fill" in x for x in issues)


def test_ple_hot_phase_mapping_under_other_key_is_flagged():
    doc = complete_document()
    doc["run"]["ple_hot_phase"] = {"prefill": 40.0, "decode": 41.0}
    issues = validate_smart_run(doc)
    assert any("ple_hot_phase" in x for x in issues)


def test_backwards_start_monotonic_ms_is_flagged():
    doc = complete_document()
    m0 = doc["sessions"][0]["measurements"][0]
    m1 = doc["sessions"][0]["measurements"][1]
    m1["start_monotonic_ms"] = m0["start_monotonic_ms"] - 10.0
    m1["end_monotonic_ms"] = m1["start_monotonic_ms"] + 10.0
    issues = validate_smart_run(doc)
    assert any("runs backwards" in x for x in issues)


def test_cell_must_bind_to_an_existing_category_and_stage():
    doc = complete_document()
    doc["cells"][0]["stage"] = "64k"
    doc["cells"][0]["target_context_tokens"] = 65536
    issues = validate_smart_run(doc)
    assert any("has no measurement" in x for x in issues)


def test_cell_target_must_match_measurement():
    doc = complete_document()
    doc["cells"][0]["target_context_tokens"] = 9999
    issues = validate_smart_run(doc)
    assert any("does not match" in x for x in issues)

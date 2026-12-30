"""BBA-8/A5 adapter: smart-run/1 cells -> cell_plan input (fail-closed)."""
from __future__ import annotations

import json

import pytest

from betterbench.cell_plan import (
    ALLOWED_TOOLS,
    TOPIC_REGISTER,
    is_buffered_allowed_topic,
    is_issue_ref_topic,
    plan_cells,
)
from betterbench.smart_cell_adapter import (
    ADAPTER_SCHEMA,
    OPTIONAL_LOAD_KEY_FIELDS,
    adapt_smart_cells,
)

REGISTER_TOPICS = sorted(
    set(TOPIC_REGISTER["buffered_allowed"])
    | set(TOPIC_REGISTER["planner_seed"])
)

BINARY_SHA = "a" * 64
PACK_SHA = "b" * 64


def _identity(**kw):
    base = {
        "profile_hash": "p" * 64,
        "model": "qwen4",
        "endpoint": "http://127.0.0.1:8080/v1",
        "binary_sha256": BINARY_SHA,
        "pack_sha256": PACK_SHA,
    }
    base.update(kw)
    return base


def _profile():
    return {
        "stages": [1000, 4000],
        "output_tokens": 256,
        "output_rationale": "mock",
        "categories": ["prose", "conv"],
        "replicates_min": 5,
        "replicates_max": 5,
        "request_timeout_s": 600,
        "ple_io": "direct",
    }


def _mock_doc(cells=None):
    if cells is None:
        cells = [
            {"category": "prose", "stage": "1k", "rc_fill": "not_supplied_until_basalt_change"},
            {"category": "conv", "stage": "1k", "rc_fill": "not_supplied_until_basalt_change"},
        ]
    return {
        "schema": "smart-run/1",
        "run": {"rc_fill": None},
        "cells": cells,
        "sessions": [{
            "session_id": "r1-prose",
            "measurements": [{
                "session_id": "r1-prose",
                "replicate": 1,
                "category": "prose",
                "stage": "1k",
                "peer_group": "sole",
                "client_count": 1,
                "prefix_state": "cold",
                "cache_n": 0,
                "status": "ok",
            }],
        }],
    }


def _plan(adapted):
    return plan_cells(adapted["cells"], today="2026-12-30")


def test_complete_mock_cell_is_accepted_and_grouped():
    res = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["schema"] == ADAPTER_SCHEMA
    assert res["issues"] == []
    assert res["rejected_count"] == 0
    assert res["accepted_cells"] == 2
    assert res["cells"][0]["id"] == "prose-1k"
    assert res["cells"][0]["smart_measurements"][0]["peer_group"] == "sole"
    plan = _plan(res)
    assert plan["rejected_count"] == 0
    assert plan["loads_total"] == 1
    assert plan["groups"][0]["load_key"]["binary_sha"] == BINARY_SHA
    assert plan["groups"][0]["load_key"]["pack_sha"] == PACK_SHA
    assert plan["groups"][0]["load_key"]["tool"] == "betterbench"
    assert plan["groups"][0]["load_key"]["engine_flags"] == {"model": "qwen4"}
    assert plan["groups"][0]["load_key"]["ple_io"] == "direct"


def test_missing_binary_sha_rejects_cell_with_reason():
    identity = _identity(binary_sha256=None)
    res = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="betterbench",
        identity=identity, profile=_profile(),
    )
    assert res["accepted_cells"] == 0
    assert res["rejected_count"] == 2
    reason = res["rejected_cells"][0]["reason"]
    assert "missing required load key" in reason
    assert "binary_sha" in reason


def test_missing_topic_rejected_without_guessing_from_category():
    res = adapt_smart_cells(
        _mock_doc(), tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["accepted_cells"] == 0
    assert res["rejected_count"] == 2
    assert any("topic" in issue for issue in res["issues"])
    reason = res["rejected_cells"][0]["reason"]
    assert "topic" in reason
    assert "no guessing" in reason
    assert res["rejected_cells"][0]["topic"] is None


def test_invalid_tool_parameter_rejected():
    res = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="unknown-tool",
        identity=_identity(), profile=_profile(),
    )
    assert res["accepted_cells"] == 0
    assert res["rejected_count"] == 2
    assert any("tool invalid" in issue for issue in res["issues"])
    reason = res["rejected_cells"][0]["reason"]
    assert "tool" in reason
    for allowed in sorted(ALLOWED_TOOLS):
        assert allowed in reason


def test_buffered_without_exception_rejected_and_adapter_invents_none():
    profile = dict(_profile(), ple_io="buffered")
    res = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=profile,
    )
    # Non-vacuous: cell list is empty AND every rejection names the buffered
    # exception/entitlement rule; the adapter adds no exception/entitlement.
    assert res["cells"] == []
    assert res["accepted_cells"] == 0
    assert res["rejected_count"] == 2
    assert all(
        "buffered not allowed" in r["reason"] and "exception" in r["reason"]
        for r in res["rejected_cells"]
    )

@pytest.mark.parametrize("bad_topic", ["prose", "conv", "struct", "raw", "1k", "4k"])
def test_category_or_stage_value_as_topic_rejected(bad_topic):
    res = adapt_smart_cells(
        _mock_doc(), topic=bad_topic, tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["cells"] == []
    assert res["accepted_cells"] == 0
    assert res["rejected_count"] == 2
    assert any("topic invalid" in issue for issue in res["issues"])
    reason = res["rejected_cells"][0]["reason"]
    assert "topic invalid" in reason
    for allowed in REGISTER_TOPICS:
        assert allowed in reason
    assert TOPIC_REGISTER["issue_ref_pattern"] in reason
    assert "category/stage values are not topics" in reason


@pytest.mark.parametrize("valid_topic", REGISTER_TOPICS)
def test_every_valid_planner_topic_allowed(valid_topic):
    res = adapt_smart_cells(
        _mock_doc(), topic=valid_topic, tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["issues"] == []
    assert res["rejected_count"] == 0
    assert res["accepted_cells"] == 2
    plan = _plan(res)
    assert plan["rejected_count"] == 0
    assert plan["loads_total"] == 1


@pytest.mark.parametrize("issue_topic", ["#5312", "#9999", "#0", "#007"])
def test_issue_ref_topics_accepted_by_register_pattern(issue_topic):
    assert is_issue_ref_topic(issue_topic) is True
    res = adapt_smart_cells(
        _mock_doc(), topic=issue_topic, tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["issues"] == []
    assert res["rejected_count"] == 0
    assert res["accepted_cells"] == 2
    # Issue-ref topics are exception/entitlement carriers, not buffered
    # entitlement by themselves (buffered gate stays strict).
    assert is_buffered_allowed_topic(issue_topic) is False


@pytest.mark.parametrize("bad_topic", ["#5134x", "5134x", "#", "##5134"])
def test_issue_ref_pattern_edge_cases_rejected(bad_topic):
    assert is_issue_ref_topic(bad_topic) is False
    res = adapt_smart_cells(
        _mock_doc(), topic=bad_topic, tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["cells"] == []
    assert res["rejected_count"] == 2
    assert "topic invalid" in res["rejected_cells"][0]["reason"]


def test_plain_digit_topic_5134_follows_register_semantics():
    # 8e1307e ISSUE_REF_RE = ^#?\d+$ allows plain digits AND 5134 is in
    # BUFFERED_ALLOWED_TOPICS; assert the canonical register truth honestly.
    assert is_issue_ref_topic("5134") is True
    assert is_buffered_allowed_topic("5134") is True
    res = adapt_smart_cells(
        _mock_doc(), topic="5134", tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["rejected_count"] == 0
    assert res["accepted_cells"] == 2


def test_unresolved_optional_load_keys_are_visible_not_silent():
    res = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    # engine_flags is evidenced from identity model; the other five have no
    # source in existing identity/profile/session fields and must be listed.
    assert res["unresolved_optional_load_keys"] == [
        "filesystem", "gpu_assignment", "kv_format", "pack_path", "row_cache",
    ]
    assert "engine_flags" not in res["unresolved_optional_load_keys"]


def test_optional_load_keys_from_source_are_used():
    defaults = {
        "pack_path": "/srv/llm-models/qwen4.gguf",
        "filesystem": "ext4",
        "gpu_assignment": "gpu0",
        "kv_format": "q8",
        "row_cache": "off",
        "engine_flags": {"served_model": "qwen4"},
    }
    res = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=_profile(), load_defaults=defaults,
    )
    assert res["rejected_count"] == 0
    assert res["unresolved_optional_load_keys"] == []
    cell = res["cells"][0]
    for field in OPTIONAL_LOAD_KEY_FIELDS:
        assert cell[field] == defaults[field]
    plan = _plan(res)
    assert plan["rejected_count"] == 0
    assert plan["groups"][0]["load_key"]["pack_path"] == defaults["pack_path"]


def test_buffered_topic_exception_passes_unchanged():
    doc = _mock_doc(cells=[{
        "category": "prose", "stage": "1k",
        "rc_fill": "not_supplied_until_basalt_change",
        "buffered_exception": {
            "reason": "approved test",
            "task_id": "12345",
            "cells": ["prose-1k"],
            "expires_at": "2027-01-01",
        },
    }])
    profile = dict(_profile(), ple_io="buffered")
    res = adapt_smart_cells(
        doc, topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=profile, today="2026-12-30",
    )
    assert res["rejected_count"] == 0
    assert res["accepted_cells"] == 1
    assert res["cells"][0]["buffered_exception"]["task_id"] == "12345"


def test_two_tools_remain_two_loads():
    a = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    b = adapt_smart_cells(
        _mock_doc(), topic="compact_reference", tool="basalt-bench",
        identity=_identity(), profile=_profile(),
    )
    assert a["rejected_count"] == 0 and b["rejected_count"] == 0
    plan_a = _plan(a)
    plan_b = _plan(b)
    assert plan_a["rejected_count"] == 0 and plan_b["rejected_count"] == 0
    assert plan_a["loads_total"] == 1 and plan_b["loads_total"] == 1
    key_a = plan_a["groups"][0]["load_key"]
    key_b = plan_b["groups"][0]["load_key"]
    assert key_a["tool"] == "betterbench"
    assert key_b["tool"] == "basalt-bench"
    assert plan_a["groups"][0]["load_key_id"] != plan_b["groups"][0]["load_key_id"]
    # Combining two tools in one plan still needs BBA-10 approval, so it is
    # rejected rather than silently merged (adapter does not invent consent).
    combined = plan_cells(a["cells"] + b["cells"], today="2026-12-30")
    assert combined["accepted_cells"] == 0
    assert combined["rejected_count"] == 4


def test_per_cell_tool_must_equal_plan_tool():
    doc = _mock_doc(cells=[{
        "category": "prose", "stage": "1k",
        "rc_fill": "not_supplied_until_basalt_change",
        "tool": "basalt-bench",
    }])
    res = adapt_smart_cells(
        doc, topic="compact_reference", tool="betterbench",
        identity=_identity(), profile=_profile(),
    )
    assert res["accepted_cells"] == 0
    assert "must equal plan-level tool" in res["rejected_cells"][0]["reason"]


def test_adapter_output_is_stable_byte_identical():
    args = dict(topic="compact_reference", tool="betterbench",
                identity=_identity(), profile=_profile(), today="2026-12-30")
    a = json.dumps(adapt_smart_cells(_mock_doc(), **args),
                   sort_keys=True, ensure_ascii=False)
    b = json.dumps(adapt_smart_cells(_mock_doc(), **args),
                   sort_keys=True, ensure_ascii=False)
    assert a == b

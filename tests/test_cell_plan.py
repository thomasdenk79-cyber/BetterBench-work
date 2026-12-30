"""BBA-8: cell planner and buffered rule (pure planning, no engine/GPU)."""
from __future__ import annotations

import json

import pytest

from betterbench.cell_plan import (
    ABBA_ORDER,
    evaluate_buffered,
    load_key,
    plan_cells,
)


def _cell(topic: str, **kw):
    c = {"topic": topic, **kw}
    return c


# --- load key / grouping ----------------------------------------------------

def test_same_load_key_groups_into_one_group():
    # Audit BBA-8: "Gleicher Schlüssel bedeutet eine Gruppe."
    cells = [
        _cell("t", binary_sha="bin1", pack_sha="pack1", pack_path="/m/p.gguf",
              filesystem="ext4", gpu_assignment="gpu0", kv_format="q8", ple_io="direct",
              row_cache="off", engine_flags={"a": 1}),
        _cell("t", binary_sha="bin1", pack_sha="pack1", pack_path="/m/p.gguf",
              filesystem="ext4", gpu_assignment="gpu0", kv_format="q8", ple_io="direct",
              row_cache="off", engine_flags={"a": 1}),
        _cell("t", binary_sha="bin1", pack_sha="pack1", pack_path="/m/p.gguf",
              filesystem="ext4", gpu_assignment="gpu0", kv_format="q8", ple_io="direct",
              row_cache="off", engine_flags={"a": 1}),
    ]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 0
    assert plan["loads_total"] == 1
    assert len(plan["groups"]) == 1
    g = plan["groups"][0]
    assert g["load_key"]["binary_sha"] == "bin1"
    assert g["load_key"]["pack_sha"] == "pack1"
    # all 3 accepted cells are present (plus possible synthesized control mirror)
    ids = [c["id"] for c in g["cells"]]
    assert ids.count("cell[0]") + ids.count("cell[1]") + ids.count("cell[2]") >= 3


def test_different_load_keys_form_separate_groups():
    base = dict(binary_sha="bin1", pack_sha="pack1", pack_path="/m/p.gguf",
                filesystem="ext4", gpu_assignment="gpu0", kv_format="q8",
                ple_io="direct", row_cache="off", engine_flags={})
    a = _cell("t", **base)
    b = _cell("t", **{**base, "ple_io": "ram"})
    plan = plan_cells([a, b], today=None)
    assert plan["rejected_count"] == 0
    assert plan["loads_total"] == 2
    assert len(plan["groups"]) == 2
    assert plan["groups"][0]["load_key"]["ple_io"] == "direct"
    assert plan["groups"][1]["load_key"]["ple_io"] == "ram"


# --- ABBA -------------------------------------------------------------------

def test_abba_order_preserved_not_collapsed_to_aabb():
    # Audit BBA-8: "Bei A/B bleiben die Blöcke A1/B1/B2/A2 erhalten; dort nie
    # zu A-A-B-B zusammenfassen."
    shared_a = dict(binary_sha="b", pack_sha="p", pack_path="/p", filesystem="ext4",
                    gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    shared_b = dict(binary_sha="b", pack_sha="p", pack_path="/p", filesystem="ext4",
                    gpu_assignment="gpu0", kv_format="q8", ple_io="ram", row_cache="off", engine_flags={})
    cells = [
        _cell("t", id="A1", ab_block="A1", ab_sequence="s1", **shared_a),
        _cell("t", id="B1", ab_block="B1", ab_sequence="s1", **shared_b),
        _cell("t", id="B2", ab_block="B2", ab_sequence="s1", **shared_b),
        _cell("t", id="A2", ab_block="A2", ab_sequence="s1", **shared_a),
    ]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 0
    block_order = [g["ab_block"] for g in plan["groups"] if g.get("ab_block")]
    assert block_order == ["A1", "B1", "B2", "A2"]
    # Must not be collapsed to A,A,B,B.
    assert block_order != ["A1", "A2", "B1", "B2"]
    # Each ABBA block is its own load (structure preserved) => 4 loads.
    assert plan["loads_total"] == 4


# --- Buffered rule ----------------------------------------------------------

def test_buffered_5312_rejected():
    # Audit BBA-8 acceptance: "#5312 mit buffered abgelehnt"
    cells = [_cell("#5312", buffered=True, binary_sha="b", pack_sha="p")]
    plan = plan_cells(cells, today=None)
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 1
    reason = plan["rejected_cells"][0]["reason"]
    assert "5312" in reason
    assert "not allowed" in reason.lower() or "abgelehnt" in reason.lower() or "not allowed" in reason


def test_buffered_5134_allowed():
    # Audit BBA-8 acceptance: "#5134 erlaubt"
    cells = [_cell("#5134", buffered=True, binary_sha="b", pack_sha="p")]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1
    assert plan["loads_total"] == 1


def test_buffered_ple_io_mode_topic_allowed():
    cells = [_cell("ple_io_mode", ple_io="buffered", binary_sha="b", pack_sha="p")]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1


def test_buffered_statfs_direct_allowed():
    cells = [_cell("statfs_direct", buffered=True, binary_sha="b", pack_sha="p")]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 0


def test_buffered_entitled_flag_allowed():
    # BBA-9 review fix: buffered_entitled requires task_id proof.
    cells = [_cell("#9999", buffered=True, buffered_entitled=True, task_id="TASK-42", binary_sha="b", pack_sha="p")]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1


def test_buffered_entitled_without_task_id_rejected():
    # BBA-9 review fix (Hy41): entitled without task_id proof is rejected.
    cells = [_cell("#9999", buffered=True, buffered_entitled=True, binary_sha="b", pack_sha="p")]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 1
    reason = plan["rejected_cells"][0]["reason"]
    assert "task_id" in reason
    assert "buffered_entitled" in reason


def test_buffered_exception_missing_task_id_rejected():
    # Audit: "Ausnahme ohne Task-ID oder abgelaufen abgelehnt"
    cells = [_cell("#5312", buffered=True, buffered_exception={
        "reason": "needed",
        # task_id missing
        "cells": ["c1"],
        "expires_at": "2099-01-01",
    })]
    plan = plan_cells(cells, today=None)
    assert plan["rejected_count"] == 1
    reason = plan["rejected_cells"][0]["reason"]
    assert "task_id" in reason


def test_buffered_exception_expired_rejected():
    # Audit: "Ausnahme ... abgelaufen abgelehnt"
    cells = [_cell("#5312", buffered=True, buffered_exception={
        "reason": "needed",
        "task_id": "TASK-123",
        "cells": ["c1"],
        "expires_at": "2020-01-01",
    })]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["rejected_count"] == 1
    reason = plan["rejected_cells"][0]["reason"]
    assert "expired" in reason.lower()


def test_buffered_exception_valid_accepted():
    # BBA-8 review fix 2: exception releases only named cell(s).
    cells = [_cell("#5312", id="c1", buffered=True, binary_sha="b", pack_sha="p", buffered_exception={
        "reason": "kernel comparison baseline",
        "task_id": "TASK-123",
        "cells": ["c1"],
        "expires_at": "2099-01-01",
    })]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1


# --- stability --------------------------------------------------------------

def test_stable_output_same_input_byte_identical():
    # Audit BBA-8 acceptance: "stabile Ausgabe (gleiche Eingabe = gleiche Ausgabe bytegenau)"
    cells = [
        _cell("#5134", buffered=True, binary_sha="b1", pack_sha="p1", pack_path="/m", filesystem="ext4",
              gpu_assignment="gpu0", kv_format="q8", ple_io="buffered", row_cache="off", engine_flags={"t": 1}),
        _cell("#5134", buffered=True, binary_sha="b1", pack_sha="p1", pack_path="/m", filesystem="ext4",
              gpu_assignment="gpu0", kv_format="q8", ple_io="buffered", row_cache="off", engine_flags={"t": 1}),
        _cell("normal", binary_sha="b2", pack_sha="p2", pack_path="/m2", filesystem="ext4",
              gpu_assignment="gpu1", kv_format="q8", ple_io="direct", row_cache="on", engine_flags={}),
    ]
    a = plan_cells(cells, today="2026-12-30")
    b = plan_cells(cells, today="2026-12-30")
    ja = json.dumps(a, indent=2, ensure_ascii=False, sort_keys=True)
    jb = json.dumps(b, indent=2, ensure_ascii=False, sort_keys=True)
    assert ja == jb


def test_topic_missing_rejected():
    # Audit BBA-8: "Eingabe braucht `topic`."
    plan = plan_cells([{"binary_sha": "b", "buffered": False}], today="2026-12-30")
    assert plan["rejected_count"] == 1
    assert "topic" in plan["rejected_cells"][0]["reason"].lower()


def test_control_at_start_and_end_of_group():
    cells = [
        _cell("t", id="c1", control=True, binary_sha="b", pack_sha="p"),
        _cell("t", id="m1", binary_sha="b", pack_sha="p"),
        _cell("t", id="m2", binary_sha="b", pack_sha="p"),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["loads_total"] == 1
    g = plan["groups"][0]
    assert g["cells"][0]["id"] == "c1"
    assert g["cells"][-1]["id"] == "c1"
    assert g["control_at_start_and_end"] is True

# --- BBA-8 review fixes -----------------------------------------------------

def test_missing_binary_sha_rejected_not_grouped():
    # BBA-8 review fix 1: missing required load key must not silently group as None.
    plan = plan_cells([_cell("t", pack_sha="p1")], today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 1
    r = plan["rejected_cells"][0]["reason"]
    assert "binary_sha" in r
    assert "not grouped" in r.lower()


def test_missing_pack_sha_rejected_not_grouped():
    plan = plan_cells([_cell("t", binary_sha="b1")], today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 1
    r = plan["rejected_cells"][0]["reason"]
    assert "pack_sha" in r
    assert "not grouped" in r.lower()


def test_complete_cell_groups_normally():
    plan = plan_cells([_cell("t", binary_sha="b1", pack_sha="p1")], today="2026-12-30")
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1
    assert plan["loads_total"] == 1


def test_buffered_exception_only_releases_named_cell():
    # BBA-8 review fix 2: exception for cell A does NOT release cell B.
    exc = {
        "reason": "needed",
        "task_id": "TASK-9",
        "cells": ["A"],
        "expires_at": "2099-01-01",
    }
    cells = [
        _cell("#5312", id="A", buffered=True, buffered_exception=exc, binary_sha="b", pack_sha="p"),
        _cell("#5312", id="B", buffered=True, buffered_exception=exc, binary_sha="b", pack_sha="p"),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    # A is named -> allowed; B is not named -> rejected.
    assert plan["accepted_cells"] == 1
    assert plan["rejected_count"] == 1
    assert plan["rejected_cells"][0]["id"] == "B"
    assert "not named" in plan["rejected_cells"][0]["reason"].lower()


def test_5134_exact_allowed_5134x_rejected():
    # BBA-8 review fix 3: exact topic match, no prefix.
    ok = plan_cells([_cell("#5134", buffered=True, binary_sha="b", pack_sha="p")], today="2026-12-30")
    assert ok["rejected_count"] == 0
    assert ok["accepted_cells"] == 1

    bad = plan_cells([_cell("#5134x", buffered=True, binary_sha="b", pack_sha="p")], today="2026-12-30")
    assert bad["accepted_cells"] == 0
    assert bad["rejected_count"] == 1

def test_binary_sha256_alias_accepted_for_grouping():
    # BBA-9 review fix (Hy41): binary_sha256 alias treated like binary_sha.
    plan = plan_cells([_cell("t", binary_sha256="b1", pack_sha="p1")], today="2026-12-30")
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1
    assert plan["groups"][0]["load_key"]["binary_sha"] == "b1"


def test_pack_sha256_alias_accepted_for_grouping():
    # BBA-9 review fix (Hy41): pack_sha256 alias treated like pack_sha.
    plan = plan_cells([_cell("t", binary_sha="b1", pack_sha256="p1")], today="2026-12-30")
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 1
    assert plan["groups"][0]["load_key"]["pack_sha"] == "p1"


def test_missing_binary_sha_and_alias_rejected():
    # BBA-9 review fix (Hy41): missing canonical and alias is rejected.
    plan = plan_cells([_cell("t", pack_sha256="p1")], today="2026-12-30")
    assert plan["rejected_count"] == 1
    assert "binary_sha" in plan["rejected_cells"][0]["reason"]


def test_missing_pack_sha_and_alias_rejected():
    # BBA-9 review fix (Hy41): missing canonical and alias is rejected.
    plan = plan_cells([_cell("t", binary_sha256="b1")], today="2026-12-30")
    assert plan["rejected_count"] == 1
    assert "pack_sha" in plan["rejected_cells"][0]["reason"]


# --- BBA-10: tool rule ------------------------------------------------------

def _tool_cell(topic, tool, category, *, tool_comparison=False, **kw):
    c = _cell(topic, tool=tool, category=category, tool_comparison=tool_comparison, **kw)
    return c


def test_double_cell_without_approval_rejected():
    # BBA-10 acceptance: "Doppelzelle ohne Freigabe abgelehnt"
    # Two tools in the same comparison group without tool_comparison: true.
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _tool_cell("t", "betterbench", "pp", tool_comparison=False, id="a", **base),
        _tool_cell("t", "basalt-bench", "pp", tool_comparison=False, id="b", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 2
    reasons = " ".join(r["reason"] for r in plan["rejected_cells"])
    assert "tool_comparison" in reasons or "double cell" in reasons.lower()


def test_double_tool_value_in_one_cell_rejected():
    # BBA-10: a single cell must have exactly one tool.
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _cell("t", id="x", tool=["betterbench", "basalt-bench"], category="pp", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 1
    assert "exactly one tool" in plan["rejected_cells"][0]["reason"]


def test_tool_comparison_balanced_swap_accepted():
    # BBA-10 acceptance: "Tausch ausgeglichen"
    # Two categories, alternating order => balanced.
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _tool_cell("cmp", "betterbench", "cat1", tool_comparison=True, id="c1-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat1", tool_comparison=True, id="c1-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat2", tool_comparison=True, id="c2-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "betterbench", "cat2", tool_comparison=True, id="c2-bb", comparison_id="cmp1", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["rejected_count"] == 0
    assert plan["accepted_cells"] == 4


def test_tool_comparison_odd_category_count_rejected():
    # BBA-10: odd number of categories or missing swap => reject.
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _tool_cell("cmp", "betterbench", "cat1", tool_comparison=True, id="c1-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat1", tool_comparison=True, id="c1-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat2", tool_comparison=True, id="c2-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "betterbench", "cat2", tool_comparison=True, id="c2-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "betterbench", "cat3", tool_comparison=True, id="c3-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat3", tool_comparison=True, id="c3-ba", comparison_id="cmp1", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 6
    assert any("odd number of categories" in r["reason"] for r in plan["rejected_cells"])


def test_tool_comparison_missing_swap_rejected():
    # BBA-10: missing swap (same order in both categories) => reject.
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _tool_cell("cmp", "betterbench", "cat1", tool_comparison=True, id="c1-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat1", tool_comparison=True, id="c1-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "betterbench", "cat2", tool_comparison=True, id="c2-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat2", tool_comparison=True, id="c2-ba", comparison_id="cmp1", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 4
    assert any("not alternated" in r["reason"] or "not balanced" in r["reason"] for r in plan["rejected_cells"])


def test_two_tools_count_as_two_loads():
    # BBA-10 acceptance: "zwei Tools zählen als zwei Loads".
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _tool_cell("cmp", "betterbench", "cat1", tool_comparison=True, id="c1-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat1", tool_comparison=True, id="c1-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat2", tool_comparison=True, id="c2-ba", comparison_id="cmp1", **base),
        _tool_cell("cmp", "betterbench", "cat2", tool_comparison=True, id="c2-bb", comparison_id="cmp1", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["rejected_count"] == 0
    # Same load key except tool => 2 load groups (one per tool).
    assert plan["loads_total"] == 2
    tools = {g["load_key"]["tool"] for g in plan["groups"]}
    assert tools == {"betterbench", "basalt-bench"}


def test_tool_allowlist_rejects_slash_plus_ampersand():
    # BBA-10 review fix (A3): only exact tool names allowed.
    base = dict(binary_sha="b", pack_sha="p")
    bads = ["betterbench/basalt-bench", "betterbench+basalt-bench", "betterbench & basalt-bench",
            "betterbench basalt-bench", "BetterBench", "basalt_bench"]
    for val in bads:
        plan = plan_cells([_cell("t", tool=val, **base)], today="2026-12-30")
        assert plan["accepted_cells"] == 0, val
        assert plan["rejected_count"] == 1, val
        assert "tool must be one of" in plan["rejected_cells"][0]["reason"], val


def test_tool_allowlist_accepts_exact_names():
    base = dict(binary_sha="b", pack_sha="p")
    for val in ["betterbench", "basalt-bench"]:
        plan = plan_cells([_cell("t", tool=val, **base)], today="2026-12-30")
        assert plan["rejected_count"] == 0, val
        assert plan["accepted_cells"] == 1, val


def test_tool_comparison_mixed_missing_category_rejected():
    # BBA-10 review fix (A4): mixed missing category must not count as implicit category.
    base = dict(binary_sha="b", pack_sha="p", pack_path="/m", filesystem="ext4",
                gpu_assignment="gpu0", kv_format="q8", ple_io="direct", row_cache="off", engine_flags={})
    cells = [
        _tool_cell("cmp", "betterbench", "cat1", tool_comparison=True, id="c1-bb", comparison_id="cmp1", **base),
        _tool_cell("cmp", "basalt-bench", "cat1", tool_comparison=True, id="c1-ba", comparison_id="cmp1", **base),
        # missing category on these two
        _cell("cmp", tool="basalt-bench", tool_comparison=True, id="c2-ba", comparison_id="cmp1", **base),
        _cell("cmp", tool="betterbench", tool_comparison=True, id="c2-bb", comparison_id="cmp1", **base),
    ]
    plan = plan_cells(cells, today="2026-12-30")
    assert plan["accepted_cells"] == 0
    assert plan["rejected_count"] == 4
    assert any("missing category" in r["reason"] for r in plan["rejected_cells"])


def test_topic_register_canonical_contents():
    # DS-105 follow-up: canonical register in cell_plan (executing source).
    from betterbench.cell_plan import (
        BUFFERED_ALLOWED_TOPICS,
        PLANNER_TOPIC_SEED,
        TOPIC_REGISTER,
        is_buffered_allowed_topic,
        is_issue_ref_topic,
    )

    assert TOPIC_REGISTER["buffered_allowed"] is BUFFERED_ALLOWED_TOPICS
    assert {"ple_io_mode", "statfs_direct", "5134", "#5134"} == set(BUFFERED_ALLOWED_TOPICS)
    # compact_reference promoted from E2E/doc as seed (canonical here, not in E2E/doc).
    assert "compact_reference" in PLANNER_TOPIC_SEED
    assert "ple_io_mode" in PLANNER_TOPIC_SEED
    assert "statfs_direct" in PLANNER_TOPIC_SEED
    assert TOPIC_REGISTER["planner_seed"] is PLANNER_TOPIC_SEED
    assert TOPIC_REGISTER["issue_ref_pattern"] == r"^#?\d+$"

    # #NNNN issue-ref recognition: exact '#'+digits or digits; no prefix pass-through.
    assert is_issue_ref_topic("5134") is True
    assert is_issue_ref_topic("#5134") is True
    assert is_issue_ref_topic("#9999") is True
    assert is_issue_ref_topic("5312") is True
    assert is_issue_ref_topic("#5134x") is False
    assert is_issue_ref_topic("5134x") is False
    assert is_issue_ref_topic("ple_io_mode") is False
    assert is_issue_ref_topic("") is False

    # buffered allowed helper matches existing gate (rule applies here).
    assert is_buffered_allowed_topic("5134") is True
    assert is_buffered_allowed_topic("#5134") is True
    assert is_buffered_allowed_topic("ple_io_mode") is True
    assert is_buffered_allowed_topic("statfs_direct") is True
    assert is_buffered_allowed_topic("#5134x") is False
    assert is_buffered_allowed_topic("5134x") is False

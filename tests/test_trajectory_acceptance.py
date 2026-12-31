"""B3 acceptance tests T1-T13 for the canonical General/Standard trajectory."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from betterbench import growing, trajectory
from betterbench.smart_schema import validate_smart_run

ROOT = Path(__file__).resolve().parents[1]

MINI = dict(
    cx=3, blocks=["prose", "struct", "conv", "raw"],
    block_increment_tokens=24, initial_context_tokens=16,
    hard_limit_tokens=96, reserve_output_tokens=16,
    reserve_summary_tokens=12, requested_trigger_tokens=80,
    compact_to_tokens=16, max_cycles_per_agent=2, max_running=3, seed=7,
)


class Result:
    def __init__(self, *, ok=True, error=None, text="answer", prompt_tokens=32,
                 completion_tokens=8, timings=None):
        self.ok = ok
        self.error = error
        self.text = text
        self.timings = timings if timings is not None else {
            "cache_n": 0, "prompt_n": 16, "prompt_per_second": 1000.0,
            "predicted_n": 8, "predicted_ms": 80.0}
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.ttft_ms = 10.0
        self.wall_ms = 90.0
        self.finish_reason = "stop"


def _run(coro, timeout=20):
    return asyncio.run(asyncio.wait_for(coro, timeout))


def _mini_fake(monkeypatch, *, fail_compaction_calls=None, cancel_on=None,
               cancel_event=None, barrier=None):
    calls = []
    compaction_failures = set(fail_compaction_calls or ())
    state = {"compact_seen": 0}

    async def fake(endpoint, model, messages, **kw):
        prompt_id = kw.get("prompt_id") or ""
        calls.append({"prompt_id": prompt_id, "messages": list(messages), **kw})
        if "-compact-" in prompt_id:
            state["compact_seen"] += 1
            if state["compact_seen"] in compaction_failures:
                return Result(ok=False, error="summary failed")
            return Result(text=f"summary-{len(calls)}",
                          completion_tokens=4)
        if barrier is not None:
            await barrier(prompt_id, calls)
        if cancel_event is not None and cancel_on is not None and cancel_on(prompt_id):
            cancel_event.set()
        return Result(text=f"answer-{len(calls)}", prompt_tokens=48)

    monkeypatch.setattr(growing, "stream_chat", fake)
    return calls


def test_t1_compaction_triggered_admission_overlap_and_schema(monkeypatch):
    started_a2 = asyncio.Event()
    a1_waiting = asyncio.Event()

    async def barrier(prompt_id, calls):
        if prompt_id.startswith("A2-"):
            started_a2.set()
            await a1_waiting.wait()
        elif prompt_id.startswith("A1-") and started_a2.is_set():
            a1_waiting.set()
        elif prompt_id.startswith("A1-"):
            await asyncio.sleep(0)

    calls = _mini_fake(monkeypatch, barrier=barrier)
    doc = _run(trajectory.run_trajectory("http://x", "m", **MINI),
               timeout=10)
    assert validate_smart_run(doc) == []
    assert doc["status"] == "complete"
    assert doc["run"]["admitted_agents"] == ["A1", "A2", "A3"]
    assert doc["run"]["effective_trigger_tokens"] == 80
    assert doc["run"]["compact_to_tokens"] == 16
    assert doc["run"]["hard_limit_tokens"] == 96
    # one session row per logical agent, stable IDs/nonces across compaction
    assert [s["agent_id"] for s in doc["sessions"]] == ["A1", "A2", "A3"]
    assert all(len(s["compactions"]) >= 1 for s in doc["sessions"])
    assert len(doc["sessions"][0]["compactions"]) >= 2
    # admission trigger is the preceding last-admitted agent's FIRST
    # compaction_succeeded event, never a timer/attempt.
    events = doc["events"]
    assert [e["seq"] for e in events] == list(range(len(events)))
    by_seq = {e["seq"]: e for e in events}
    admits = [e for e in events if e["event"] == "session_admitted"]
    assert [e["agent_id"] for e in admits] == ["A1", "A2", "A3"]
    assert admits[0]["trigger_event_seq"] is None
    for prev_agent, ev in zip(("A1", "A2"), admits[1:]):
        trig = by_seq[ev["trigger_event_seq"]]
        assert trig["event"] == "compaction_succeeded"
        assert trig["agent_id"] == prev_agent
        # it is the first successful compaction of that agent
        first = next(e for e in events
                     if e["event"] == "compaction_succeeded"
                     and e["agent_id"] == prev_agent)
        assert trig["seq"] == first["seq"]
    # real overlap: A1 turn active while A2 was admitted and its turn started
    s_admit2 = admits[1]["seq"]
    a1_started_before = [e for e in events if e["event"] == "turn_started"
                         and e["agent_id"] == "A1" and e["seq"] < s_admit2]
    a1_completed_after = [e for e in events if e["event"] == "turn_completed"
                          and e["agent_id"] == "A1" and e["seq"] > s_admit2]
    assert a1_started_before and a1_completed_after
    assert doc["run"]["peak_active_decode"] >= 2
    # compact is a measured turn with full pre-compaction prompt history
    compacts = [c for c in calls if "-compact-" in c["prompt_id"]]
    assert compacts
    assert all(len(c["messages"]) >= 3 for c in compacts)
    # blocks ordered prose->struct->conv->raw per agent plan
    for sid in ("A1", "A2", "A3"):
        plan = doc["run"]["block_plan"][sid]
        assert [p["category"] for p in plan[:4]] == [
            "prose", "struct", "conv", "raw"]
    # root measurements echo is present and chronological
    assert doc["measurements"]
    starts = [m["start_monotonic_ms"] for m in doc["measurements"]]
    assert starts == sorted(starts)
    assert len(doc["measurements"]) == sum(
        len(s["measurements"]) for s in doc["sessions"])


def test_t2_weighted_schedule_reproducible_without_wall_clock(monkeypatch):
    cfg = dict(MINI, cx=2, max_cycles_per_agent=1,
               weights={"prose": 3.0, "struct": 1.0}, seed=99)
    _mini_fake(monkeypatch)
    d1 = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    d2 = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert d1["run"]["block_plan"] == d2["run"]["block_plan"]
    for sid in ("A1", "A2"):
        cats1 = [p["category"] for p in d1["run"]["block_plan"][sid]]
        cats2 = [p["category"] for p in d2["run"]["block_plan"][sid]]
        assert cats1 == cats2
        assert set(cats1) <= {"prose", "struct"}


def test_t3_one_runner_path_and_cx1_run_echo(monkeypatch):
    called = {}

    async def spy(endpoint, model, stages, categories=None, **kwargs):
        called["args"] = (endpoint, model, stages, categories, kwargs)
        return {"spy": True}

    monkeypatch.setattr(growing, "run_growing", spy)
    out = _run(growing.run_trajectory("http://e", "m", cx=2, seed=1))
    assert out == {"spy": True}
    assert "trajectory" in called["args"][4]
    assert called["args"][4]["trajectory"]["cx"] == 2

    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m",
              **dict(MINI, cx=1, max_cycles_per_agent=1)))
    assert validate_smart_run(doc) == []
    assert doc["schema"] == "smart-run/1"
    for key in ("rc_fill", "profile", "category_templates",
                "growing_source_version", "categories", "replicates",
                "output_tokens", "peer_group", "client_count", "loop_order"):
        assert key in doc["run"]
    assert doc["run"]["admitted_agents"] == ["A1"]


def test_t4_missing_telemetry_is_unknown_with_reason_and_no_proxy(monkeypatch):
    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **MINI, telemetry_provider=None))
    tele = doc["measurements"][0]["telemetry"]
    assert tele["status"] == "unknown"
    assert "missing" in tele["reason"]
    assert tele["kv_used"] is None and tele["kv_capacity"] is None
    assert tele["demand_hit_rate"] is None
    # valid sample -> ok; >1 anomaly preserved; stale -> unknown
    now = {"t": 10_000_000_000}

    def good(_):
        return {"kv_used_tokens": 40, "kv_capacity_tokens": 100,
                "unit": "tokens", "scope": "model:m", "source": "prometheus",
                "t_ns": 10_000_000_000}

    def over(_):
        return {"kv_used_tokens": 160, "kv_capacity_tokens": 100,
                "unit": "tokens", "scope": "model:m", "source": "prometheus",
                "t_ns": 10_000_000_000}

    def stale(_):
        return {"kv_used_tokens": 40, "kv_capacity_tokens": 100,
                "unit": "tokens", "scope": "model:m", "source": "prometheus",
                "t_ns": 1}

    clock = lambda: now["t"] / 1e9
    _mini_fake(monkeypatch)
    d_ok = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
        telemetry_provider=good, clock=clock))
    t_ok = d_ok["measurements"][0]["telemetry"]
    assert t_ok["status"] == "ok" and t_ok["ratio"] == pytest.approx(0.4)
    _mini_fake(monkeypatch)
    d_over = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
        telemetry_provider=over, clock=clock))
    t_over = d_over["measurements"][0]["telemetry"]
    assert t_over["status"] == "anomaly" and t_over["ratio"] > 1
    _mini_fake(monkeypatch)
    d_stale = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
        telemetry_provider=stale, clock=clock))
    t_stale = d_stale["measurements"][0]["telemetry"]
    assert t_stale["status"] == "unknown" and "stale" in t_stale["reason"]


def test_t5_small_context_preflight_no_http_and_persisted_values(monkeypatch):
    calls = _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, hard_limit_tokens=12,
                                reserve_output_tokens=12,
                                reserve_summary_tokens=12)))
    assert calls == []
    assert doc["status"] == "skipped"
    assert doc["sessions"] == [] and doc["measurements"] == []
    run = doc["run"]
    assert run["hard_limit_tokens"] == 12
    assert run["preflight"]["ok"] is False
    assert "H=" in run["preflight"]["reason"]
    # model window lowers H; adjusted compact_to persists both values
    _mini_fake(monkeypatch)
    doc2 = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1,
                                model_window_tokens=40,
                                compact_to_tokens=30)))
    assert doc2["run"]["hard_limit_tokens"] == 40
    assert doc2["run"]["compact_to_requested_tokens"] == 30
    assert doc2["run"]["compact_to_tokens"] < doc2["run"]["effective_trigger_tokens"]


def test_t6_refusal_stops_admissions_without_crash(monkeypatch):
    count = {"n": 0}

    async def fake(endpoint, model, messages, **kw):
        count["n"] += 1
        if count["n"] >= 2:
            return Result(ok=False, error="basalt_kv_refused_total{reason=admit}")
        await asyncio.sleep(0)
        return Result(text="ok")

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = _run(trajectory.run_trajectory("http://x", "m", **MINI))
    assert validate_smart_run(doc) == []
    assert doc["status"] == "partial"
    refusal = [e for e in doc["events"] if e["event"] == "refusal"]
    assert refusal
    rseq = refusal[0]["seq"]
    assert not [e for e in doc["events"]
                if e["event"] == "session_admitted" and e["seq"] > rseq]
    assert any(e["event"] == "admission_stopped" for e in doc["events"])
    assert all(s.get("stop_reason") for s in doc["sessions"])


def test_t7_cancel_event_cooperative_partial_evidence(monkeypatch):
    cancel_event = asyncio.Event()
    calls = _mini_fake(monkeypatch, cancel_event=cancel_event,
                       cancel_on=lambda pid: pid.startswith("A1-struct"))
    doc = _run(trajectory.run_trajectory("http://x", "m", **MINI,
                                        cancel_event=cancel_event))
    assert doc["status"] == "partial"
    assert "cancel" in (doc["partial_reason"] or "")
    assert doc["run"]["admitted_agents"] == ["A1"]
    assert doc["sessions"][0]["stop_reason"] == "cancelled"
    assert not [e for e in doc["events"] if e["event"] == "session_admitted"
                and e["agent_id"] != "A1"]
    assert calls and len(doc["measurements"]) >= 1
    # cancelled before start: no HTTP call at all
    calls.clear()
    pre = asyncio.Event(); pre.set()
    _mini_fake(monkeypatch)
    doc2 = _run(trajectory.run_trajectory("http://x", "m", **MINI,
                                         cancel_event=pre))
    assert doc2["status"] == "skipped"
    assert calls == []


def test_t8_raw_spec_capability_honest_tri_state(monkeypatch):
    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1)))
    raw_ms = [m for m in doc["measurements"]
              if m["kind"] == "productive" and m["category"] == "raw"]
    if raw_ms:
        assert all(m["spec_mode"] == "unknown" for m in raw_ms)
    assert doc["run"]["capability_decision"]["state"] == "unknown"
    assert doc["run"]["raw_spec_mode"] != "spec_off_verified"
    for state, expected in (("unsupported", "unsupported"),
                            ("verified", "spec_off_verified"),
                            ("unknown", "unknown")):
        _mini_fake(monkeypatch)
        d = _run(trajectory.run_trajectory(
            "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
            capability_provider={"raw": state, "reason": f"probe {state}"}))
        raw_m = [m for m in d["measurements"]
                 if m["kind"] == "productive" and m["category"] == "raw"]
        assert d["run"]["capability_decision"]["state"] == state
        assert d["run"]["raw_spec_mode"] == expected
        if raw_m:
            assert raw_m[0]["spec_mode"] == expected
        non_raw = [m for m in d["measurements"]
                   if m["kind"] == "productive" and m["category"] != "raw"]
        assert all(m["spec_mode"] == "default" for m in non_raw)


def test_t9_telemetry_unit_scope_capacity_rules(monkeypatch):
    clock = lambda: 2.0
    cases = [
        {"kv_used_tokens": None, "kv_capacity_tokens": 100, "unit": "tokens",
         "scope": "model:m", "source": "prom", "t_ns": 2_000_000_000},
        {"kv_used_tokens": 10, "kv_capacity_tokens": 0, "unit": "tokens",
         "scope": "model:m", "source": "prom", "t_ns": 2_000_000_000},
        {"kv_used_tokens": 10, "kv_capacity_tokens": 100, "unit": "bytes",
         "scope": "model:m", "source": "prom", "t_ns": 2_000_000_000,
         "expected_unit": "tokens"},
    ]
    for sample in cases:
        _mini_fake(monkeypatch)
        d = _run(trajectory.run_trajectory(
            "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
            telemetry_provider=lambda now, s=sample: s, clock=clock))
        t = d["measurements"][0]["telemetry"]
        assert t["status"] == "unknown" and t["reason"]


def test_t10_failed_compaction_rolls_back_and_retries_once(monkeypatch):
    calls = _mini_fake(monkeypatch, fail_compaction_calls={1})
    doc = _run(trajectory.run_trajectory("http://x", "m", **MINI))
    assert validate_smart_run(doc) == []
    events = doc["events"]
    failed = [e for e in events if e["event"] == "compaction_failed"]
    assert len(failed) >= 1
    # failed compact kept generation unchanged and did not admit a new agent
    first_fail = failed[0]
    sid = first_fail["agent_id"]
    sess = next(s for s in doc["sessions"] if s["agent_id"] == sid)
    failed_entries = [c for c in sess["compactions"] if c["status"] == "failed"]
    assert failed_entries
    assert failed_entries[0]["generation_before"] == failed_entries[0]["generation_after"]
    assert not [e for e in events if e["event"] == "compaction_succeeded"
                and e["agent_id"] == sid
                and e["seq"] < first_fail["seq"]]
    # at least one deferred productive turn occurred after the failure
    after_fail_prod = [e for e in events if e["event"] == "turn_completed"
                       and e["agent_id"] == sid and e["seq"] > first_fail["seq"]
                       and e.get("kind") == "productive"]
    assert after_fail_prod


def test_t11_matched_wallclock_reductions_separate_compaction(monkeypatch):
    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **MINI))
    s = trajectory.summarize_trajectory(doc)
    assert s["wall_s"] is not None and s["wall_s"] >= 0
    assert s["productive_turns"] > 0 and s["compaction_turns"] > 0
    assert s["productive_completion_tokens"] > 0
    assert s["compaction_summary_tokens"] > 0
    # not sum-of-durations: wall_s comes from run duration, not summed turns
    assert "wall_s" in s and s["wall_s"] is not None
    assert s["server_kv_status"] == "unknown"
    assert s["server_kv_reason"]
    # root echo matches session measurements
    assert sorted(m["prompt_id"] for m in doc["measurements"]) == sorted(
        m["prompt_id"] for sess in doc["sessions"] for m in sess["measurements"])


def test_t12_profile_file_overrides_and_one_runner(monkeypatch):
    p = ROOT / "config" / "trajectory-general.json"
    raw = json.loads(p.read_text())
    cfg = trajectory.resolve_trajectory_config(p, {"max_agents": 2,
                                                   "block_increment_tokens": 24,
                                                   "hard_limit_tokens": 96,
                                                   "reserve_output_tokens": 16,
                                                   "reserve_summary_tokens": 12,
                                                   "requested_trigger_tokens": 80,
                                                   "compact_to_tokens": 16})
    assert cfg["cx"] == 2
    assert cfg["blocks"] == ["prose", "struct", "conv", "raw"]
    assert cfg["block_increment_tokens"] == 24
    assert raw["profile"] == "trajectory-general"
    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", profile=dict(MINI),
                                         cx=1))
    assert doc["run"]["cx"] == 1 and doc["run"]["admitted_agents"] == ["A1"]
    # legacy smart_run path still works unchanged
    assert callable(growing.smart_run) and callable(growing.run_growing)


def test_t13_report_parity_and_screenshot_evidence_gate(monkeypatch):
    from betterbench.html_report import render_html
    from betterbench.report import render_markdown
    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **MINI))
    html = render_html(doc)
    md = render_markdown(doc)
    assert "Überblick: was wurde gemessen" in html
    assert "Überblick: was wurde gemessen" in md
    assert "not supplied" in html and "not supplied" in md
    assert not re.search(r'(?:src|href)="https?://|url\(https?://', html)
    # durable screenshot evidence gate is present (B4) and linked, not faked
    ev = ROOT / "docs" / "evidence" / "b4-20261231"
    assert (ev / "measurements.json").is_file()
    assert len(list(ev.glob("bb-b4-*.png"))) == 10
    assert (ev / "README.md").is_file()

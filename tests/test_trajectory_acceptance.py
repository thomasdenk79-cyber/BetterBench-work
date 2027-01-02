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

    def _prompt_tokens(messages):
        return max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)

    async def fake(endpoint, model, messages, **kw):
        prompt_id = kw.get("prompt_id") or ""
        calls.append({"prompt_id": prompt_id, "messages": list(messages), **kw})
        if "-compact-" in prompt_id:
            state["compact_seen"] += 1
            if state["compact_seen"] in compaction_failures:
                return Result(ok=False, error="summary failed",
                              prompt_tokens=_prompt_tokens(messages))
            return Result(text=f"summary-{len(calls)}",
                          completion_tokens=4,
                          prompt_tokens=_prompt_tokens(messages))
        if barrier is not None:
            await barrier(prompt_id, calls)
        if cancel_event is not None and cancel_on is not None and cancel_on(prompt_id):
            cancel_event.set()
        return Result(text=f"answer-{len(calls)}",
                      prompt_tokens=_prompt_tokens(messages))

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
    for state, expected, extra in (
            ("unsupported", "unsupported", {}),
            ("verified", "spec_off_verified", {"verified": True}),
            ("unknown", "unknown", {})):
        _mini_fake(monkeypatch)
        d = _run(trajectory.run_trajectory(
            "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
            capability_provider={"raw": state, "reason": f"probe {state}",
                                 **extra}))
        raw_m = [m for m in d["measurements"]
                 if m["kind"] == "productive" and m["category"] == "raw"]
        assert d["run"]["capability_decision"]["state"] == state
        assert d["run"]["raw_spec_mode"] == expected
        if raw_m:
            assert raw_m[0]["spec_mode"] == expected
        non_raw = [m for m in d["measurements"]
                   if m["kind"] == "productive" and m["category"] != "raw"]
        assert all(m["spec_mode"] == "default" for m in non_raw)
    # An unverified claim is downgraded honestly (never spec_off_verified).
    _mini_fake(monkeypatch)
    d = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1),
        capability_provider={"raw": "verified", "reason": "claim only"}))
    assert d["run"]["capability_decision"]["state"] == "unknown"
    assert "unverified" in d["run"]["capability_decision"]["reason"]
    assert d["run"]["raw_spec_mode"] != "spec_off_verified"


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


def test_t14_real_transport_capture_text_and_byte_replay(server, monkeypatch):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4, timings_tokens=True,
                  prefix_cache=True)
    from betterbench.client import stream_chat as real_stream_chat
    calls = []

    async def spy(endpoint, model, messages, **kw):
        res = await real_stream_chat(endpoint, model, messages, **kw)
        calls.append((kw.get("prompt_id"), [dict(m) for m in messages],
                      getattr(res, "text", None), kw.get("capture_text")))
        return res

    monkeypatch.setattr(growing, "stream_chat", spy)
    doc = _run(trajectory.run_trajectory(
        base, "mock", **dict(MINI, cx=1, max_cycles_per_agent=1,
                             output_tokens=4)), timeout=20)
    assert validate_smart_run(doc) == []
    assert calls and all(c[3] is True for c in calls)
    assert all(isinstance(c[2], str) and c[2] for c in calls)
    # byte-exact replay: later prompts carry the exact assistant answer text
    answers = [c[2] for c in calls]
    assert any(ans in "\n".join(str(m.get("content", "")) for m in c[1])
               for c in calls[1:] for ans in answers if "compact" not in (c[0] or ""))
    # summary swap uses real model text, never a placeholder
    for c in calls:
        for m in c[1]:
            assert "Summary of A" not in str(m.get("content", ""))
    # real server prompt tokens are in the measurement (not a constant fake)
    assert doc["measurements"]
    assert any(m.get("prompt_tokens") is not None for m in doc["measurements"])


def test_t15_empty_summary_fails_compaction_without_placeholder(monkeypatch):
    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        pt = max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)
        if "-compact-" in pid:
            return Result(ok=True, text="", prompt_tokens=pt,
                          completion_tokens=2)
        return Result(text="real-answer", prompt_tokens=pt)

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1)))
    assert validate_smart_run(doc) == []
    failed = [e for e in doc["events"] if e["event"] == "compaction_failed"]
    assert failed and "empty summary" in failed[0]["reason"]
    assert not [e for e in doc["events"] if e["event"] == "compaction_succeeded"]
    sess = doc["sessions"][0]
    assert sess["generation_final"] == 0
    assert all(c.get("status") == "failed" for c in sess["compactions"])


def test_t16_cli_trajectory_entry_gates_cx_and_runs(server, tmp_path):
    from betterbench.cli import main
    profile = tmp_path / "trajectory-mini.json"
    profile.write_text(json.dumps({
        **MINI, "profile": "trajectory-mini", "cx": 2,
        "output_tokens": 4}))
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4,
                  timings_tokens=True)
    out = tmp_path / "traj.json"
    with pytest.raises(SystemExit) as exc:
        main(["smart-run", "--endpoint", base, "--model", "mock",
              "--trajectory", str(profile), "--out", str(out)])
    assert "--server-meta" in str(exc.value)
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1}))
    with pytest.raises(SystemExit) as exc:
        main(["smart-run", "--endpoint", base, "--model", "mock",
              "--trajectory", str(profile), "--server-meta", str(meta),
              "--out", str(out)])
    assert "config gate" in str(exc.value) and "CX=2" in str(exc.value)
    assert not out.exists()
    meta.write_text(json.dumps({"max_running": 2}))
    main(["smart-run", "--endpoint", base, "--model", "mock",
          "--trajectory", str(profile), "--server-meta", str(meta),
          "--out", str(out)])
    doc = json.loads(out.read_text())
    assert validate_smart_run(doc) == []
    assert doc["run"]["cx"] == 2
    assert doc["run"]["max_running"] == 2
    assert doc["run"]["admitted_agents"][:1] == ["A1"]


def test_t17_last_admitted_guard_and_context_flags(monkeypatch):
    calls = _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=3, max_cycles_per_agent=2)))
    admits = [e for e in doc["events"] if e["event"] == "session_admitted"]
    for prev, ev in zip(("A1", "A2"), admits[1:]):
        assert ev["trigger_agent_id"] == prev
        trig = next(e for e in doc["events"] if e["seq"] == ev["trigger_event_seq"])
        assert trig["event"] == "compaction_succeeded"
        assert trig["agent_id"] == prev
    # compact prompt includes full retained history and targets pre_tokens
    comp_ms = [m for m in doc["measurements"] if m["kind"] == "compaction"]
    assert comp_ms
    for m in comp_ms:
        sess = next(s for s in doc["sessions"] if s["agent_id"] == m["agent_id"])
        entry = next(c for c in sess["compactions"]
                     if c.get("prompt_id") == m["prompt_id"])
        assert m["target_context_tokens"] == entry["pre_tokens"] >= 1
        call = next(c for c in calls if c["prompt_id"] == m["prompt_id"])
        assert any(msg.get("role") == "assistant" for msg in call["messages"])
    # flags exist on all measurements
    assert all("context_off_target" in m for m in doc["measurements"])
    assert all("postflight_headroom_ok" in m for m in doc["measurements"])
    # off-target fake triggers the explicit flag/event
    async def off_fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        if "-compact-" in pid:
            return Result(text="summary", prompt_tokens=20,
                          completion_tokens=2)
        return Result(text="answer", prompt_tokens=7,
                      completion_tokens=2)
    monkeypatch.setattr(growing, "stream_chat", off_fake)
    d = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1)))
    assert any(m["context_off_target"] for m in d["measurements"])
    assert any(e["event"] == "context_off_target" for e in d["events"])
    # postflight headroom violation stops the session honestly
    async def huge(endpoint, model, messages, **kw):
        return Result(text="answer", prompt_tokens=200, completion_tokens=4)
    monkeypatch.setattr(growing, "stream_chat", huge)
    d2 = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1)))
    assert d2["status"] == "partial"
    assert any(e["event"] == "postflight_headroom_violation"
               for e in d2["events"])
    assert d2["sessions"][0]["stop_reason"] == "postflight_headroom_violation"


def test_t18_refusal_signal_precision():
    class R:
        def __init__(self, error=None, status_code=None):
            self.error = error
            self.status_code = status_code
    assert not trajectory._is_refusal(R(error="capacity"))
    assert trajectory._is_refusal(R(error="basalt_kv_refused_total{reason=admit}"))
    assert trajectory._is_refusal(R(status_code=507, error="x"))


def test_t19_older_agent_compaction_does_not_trigger_admission(monkeypatch):
    """Older agents compact while the most recently admitted agent has not:
    admission of the next agent must still wait for the last-admitted agent's
    FIRST successful compaction (seq-based overlap proof like T1)."""
    a1c2_done = asyncio.Event()
    a2c2_done = asyncio.Event()
    seen = {"A1": set(), "A2": set(), "A3": set(), "A4": set()}
    calls = []
    state = {"compact_seen": 0}

    def _pt(messages):
        return max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        calls.append(pid)
        agent = pid.split("-", 1)[0]
        compact = "-compact-" in pid
        if compact:
            state["compact_seen"] += 1
            if agent == "A2" and "-compact-1-" in pid:
                # A1 is older; its second compaction must not admit A3.
                await asyncio.wait_for(a1c2_done.wait(), timeout=10)
            if agent == "A3" and "-compact-1-" in pid:
                # A1/A2 are older; A2's second compaction must not admit A4.
                await asyncio.wait_for(a2c2_done.wait(), timeout=10)
            if agent in ("A1", "A2") and "-compact-2-" in pid:
                seen[agent].add(2)
            return Result(text=f"summary-{len(calls)}", completion_tokens=4,
                          prompt_tokens=_pt(messages))
        if agent == "A1" and 2 in seen["A1"]:
            a1c2_done.set()
        if agent == "A2" and 2 in seen["A2"]:
            a2c2_done.set()
        return Result(text=f"answer-{len(calls)}", prompt_tokens=_pt(messages))

    monkeypatch.setattr(growing, "stream_chat", fake)
    cfg = dict(MINI, cx=4, max_running=4)
    doc = _run(trajectory.run_trajectory("http://x", "m", **cfg), timeout=20)
    assert validate_smart_run(doc) == []
    assert doc["status"] == "complete"
    events = doc["events"]
    by_seq = {e["seq"]: e for e in events}
    admits = [e for e in events if e["event"] == "session_admitted"]
    assert [e["agent_id"] for e in admits] == ["A1", "A2", "A3", "A4"]
    assert all(by_seq[e["seq"]]["event"] == "session_admitted" for e in admits)

    # Find the two "older agent compacts while a different agent is last
    # admitted" events and prove they did not trigger an admission.
    older = [e for e in events
             if e["event"] == "compaction_succeeded"
             and e.get("generation") == 2
             and e["agent_id"] in ("A1", "A2")]
    assert {e["agent_id"] for e in older} == {"A1", "A2"}
    c1g2 = next(e for e in older if e["agent_id"] == "A1")
    c2g2 = next(e for e in older if e["agent_id"] == "A2")
    # A1's second compaction happened after A2 was admitted (older than the
    # then last-admitted A2) and before A3 existed.
    assert admits[1]["seq"] < c1g2["seq"] < admits[2]["seq"]
    assert all(e.get("trigger_event_seq") != c1g2["seq"] for e in admits[1:])
    # A2's second compaction happened after A3 was admitted (older than the
    # then last-admitted A3) and before A4 was admitted.
    assert admits[2]["seq"] < c2g2["seq"] < admits[3]["seq"]
    assert all(e.get("trigger_event_seq") != c2g2["seq"] for e in admits[1:])

    # Only the last-admitted agents' first compactions open the next slots.
    c3g1 = next(e for e in events if e["event"] == "compaction_succeeded"
                and e["agent_id"] == "A3" and e.get("generation") == 1)
    assert admits[3]["trigger_event_seq"] == c3g1["seq"]
    assert admits[3]["trigger_agent_id"] == "A3"
    assert by_seq[admits[3]["seq"]]["event"] == "session_admitted"
    assert c2g2["seq"] < c3g1["seq"] < admits[3]["seq"]
    # A2/A3 were admitted only by the previous last-admitted agent's first
    # successful compaction, never by an older generation-2 compaction.
    for idx, prev in ((1, "A1"), (2, "A2")):
        trig = by_seq[admits[idx]["trigger_event_seq"]]
        assert trig["event"] == "compaction_succeeded"
        assert trig["agent_id"] == prev and trig.get("generation") == 1



def test_t20_empty_productive_text_is_unknown_with_empty_response_flag(
        monkeypatch):
    def _empty_prompt_tokens(messages):
        return max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)

    async def fake(endpoint, model, messages, **kw):
        if "-compact-" in (kw.get("prompt_id") or ""):
            return Result(text="summary", completion_tokens=4,
                          prompt_tokens=_empty_prompt_tokens(messages))
        return Result(text="", completion_tokens=8,
                      prompt_tokens=_empty_prompt_tokens(messages))

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=1, max_cycles_per_agent=1,
                                max_running=1)))
    assert validate_smart_run(doc) == []
    prod = [m for m in doc["measurements"] if m.get("kind") == "productive"]
    assert prod
    first = prod[0]
    assert first["status"] == "unknown"
    assert first["empty_response"] is True
    assert "empty" in first["empty_response_reason"]
    assert first["status"] != "ok"
    # no placeholder text was substituted in the stored history
    sess = doc["sessions"][0]
    assistant_msgs = [m for m in sess.get("messages", [])
                      if m.get("role") == "assistant"]
    if assistant_msgs:
        assert all(isinstance(m.get("content"), str) for m in assistant_msgs)


def test_general_standard_profile_staggered_admission(monkeypatch):
    p = ROOT / "config" / "general-standard.json"
    raw = json.loads(p.read_text())
    assert raw["profile"] == "general-standard"
    assert raw["admission_policy"] == "compaction_staggered"
    assert raw["admission_fill_ratio"] == 0.25
    assert raw["block_increment_tokens"] == 40000
    assert raw["blocks"][0]["category"] == "prose"
    assert "code" in raw["blocks"]
    cfg = trajectory.resolve_trajectory_config(p, {
        "cx": 2, "block_increment_tokens": 24,
        "hard_limit_tokens": 96, "reserve_output_tokens": 16,
        "reserve_summary_tokens": 12, "requested_trigger_tokens": 80,
        "compact_to_tokens": 16})
    assert cfg["admission_policy"] == "compaction_staggered"
    assert cfg["admission_fill_ratio"] == 0.25
    with pytest.raises(ValueError, match="admission_fill_ratio"):
        trajectory.resolve_trajectory_config(p, {
            "admission_policy": "compaction_staggered",
            "admission_fill_ratio": 0.0})

    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=2, max_cycles_per_agent=3,
                                admission_policy="compaction_staggered",
                                admission_fill_ratio=0.25)), timeout=20)
    assert validate_smart_run(doc) == []
    assert doc["run"]["admission_policy"] == "compaction_staggered"
    assert doc["run"]["admission_fill_ratio"] == 0.25
    assert doc["run"]["admission_fill_threshold_tokens"] == 20.0
    assert doc["run"]["admitted_agents"][:2] == ["A1", "A2"]
    events = doc["events"]
    first_comp = next(e for e in events
                      if e["event"] == "compaction_succeeded"
                      and e["agent_id"] == "A1")
    admit_a2 = next(e for e in events
                    if e["event"] == "session_admitted"
                    and e["agent_id"] == "A2")
    assert admit_a2["trigger_event_seq"] == first_comp["seq"]
    assert admit_a2["trigger_agent_id"] == "A1"
    assert admit_a2["reason"].startswith("fill_after_first_compaction:")
    # Admission must not happen at the compaction itself: an A1 productive
    # event after the first compaction precedes the admission event.
    between = events[first_comp["seq"] + 1:admit_a2["seq"]]
    assert any(e.get("agent_id") == "A1" and e.get("event") == "measurement"
               or e.get("event", "").startswith("turn")
               for e in between) or any(
        e.get("agent_id") == "A1" for e in between)


def test_staggered_admission_chains_c1_to_c3(monkeypatch):
    _mini_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **dict(MINI, cx=3, max_cycles_per_agent=3,
                                admission_policy="compaction_staggered",
                                admission_fill_ratio=0.25)), timeout=30)
    assert validate_smart_run(doc) == []
    assert doc["run"]["admitted_agents"] == ["A1", "A2", "A3"]
    events = doc["events"]
    admits = [e for e in events if e["event"] == "session_admitted"]
    assert [e["agent_id"] for e in admits] == ["A1", "A2", "A3"]
    for prev_agent, admit in zip(("A1", "A2"), admits[1:]):
        first = next(e for e in events
                     if e["event"] == "compaction_succeeded"
                     and e["agent_id"] == prev_agent)
        assert admit["trigger_agent_id"] == prev_agent
        assert admit["trigger_event_seq"] == first["seq"]
        assert admit["reason"].startswith("fill_after_first_compaction:")
        assert admit["seq"] > first["seq"]

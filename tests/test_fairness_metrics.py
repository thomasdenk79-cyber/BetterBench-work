"""P0-5 fairness/usefulness/energy metrics tests against the Hy4.1 matrix."""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone

import pytest

from betterbench import fairness, growing, power, trajectory
from betterbench.smart_schema import validate_smart_run

ROOT_REQUIRED = dict(
    kind="productive", status="ok", finish_reason="stop",
    context_off_target=False, postflight_headroom_ok=True,
    quality_verified=True,
    quality_verified_source="fixture:test_fairness_metrics",
)


def _m(agent, cat="prose", cycle=1, block=1, *, start_ms=0.0, **kw):
    base = dict(ROOT_REQUIRED, agent_id=agent, session_id=f"S-{agent}",
                category=cat, cycle=cycle, block=block, stage=cat,
                prompt_tokens=4, completion_tokens=8, wall_ms=1000.0,
                ttft_ms=100.0, start_monotonic_ms=start_ms,
                end_monotonic_ms=start_ms + 900.0)
    base.update(kw)
    return base


def _doc(agents, *, duration_s=10.0, cx=2, measurements=None,
         events_extra=None):
    """agents: {aid: (start_s, end_s)}; measurements list or built per agent."""
    events = [{"event": "run_started", "t_ns": 0, "seq": 0}]
    seq = 1
    for aid, (start_s, end_s) in agents.items():
        events.append({"event": "session_admitted", "agent_id": aid,
                       "t_ns": int(start_s * 1e9), "seq": seq})
        seq += 1
        events.append({"event": "session_ended", "agent_id": aid,
                       "t_ns": int(end_s * 1e9), "seq": seq})
        seq += 1
    if events_extra:
        events.extend(events_extra)
    events.sort(key=lambda e: (e["t_ns"], e["seq"]))
    for i, e in enumerate(events):
        e["seq"] = i
    events.append({"event": "run_ended",
                   "t_ns": int(duration_s * 1e9), "seq": len(events)})
    if measurements is None:
        measurements = []
        for aid in agents:
            measurements.append(_m(aid, start_ms=1000.0))
    return {
        "schema": "smart-run/1",
        "run": {"duration_s": duration_s, "cx": cx,
                "admitted_agents": list(agents)},
        "events": events,
        "measurements": measurements,
        "sessions": [],
    }


def _power_series(*, two_gpus=True, gpu_b_outside=False):
    base = 1767261000
    rows = []
    for i in range(8):
        ts = datetime.fromtimestamp(base + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        rows.append(f"{ts}, 0, GPU-A, 95, 1800, 400.0, 60, 9000")
        if two_gpus and not gpu_b_outside:
            rows.append(f"{ts}, 1, GPU-B, 10, 1200, 80.0, 34, 100")
    if gpu_b_outside:
        ts = datetime.fromtimestamp(base + 20, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        rows.append(f"{ts}, 1, GPU-B, 10, 1200, 80.0, 34, 100")
    return power.parse_power_csv("\n".join(rows) + "\n")


def test_jain_formula_and_admitted_agent_count_not_cx():
    assert fairness.jain([10.0, 10.0]) == pytest.approx(1.0)
    assert fairness.jain([18.0, 2.0]) == pytest.approx(400.0 / 656.0)
    assert fairness.jain([20.0, 0.0]) == pytest.approx(0.5)
    assert fairness.jain([5.0]) is None
    assert fairness.jain([0.0, 0.0]) is None

    # CX=3 configured, only A1/A2 admitted; A3 never admitted -> n=2.
    doc = _doc({"A1": (0.0, 20.0), "A2": (0.0, 10.0)}, cx=3,
               measurements=[
                   _m("A1", start_ms=1000.0),
                   _m("A2", start_ms=1000.0),
               ])
    # Give A1 more useful turns in the same matched stratum so raw counts
    # differ while active-normalized rates are equal (4/20 == 2/10).
    doc["measurements"] = [
        _m("A1", start_ms=1000.0), _m("A1", cycle=2, start_ms=2000.0),
        _m("A1", cycle=3, start_ms=3000.0), _m("A1", cycle=4, start_ms=4000.0),
        _m("A2", start_ms=1000.0), _m("A2", cycle=2, start_ms=2000.0),
    ]
    # strata must be identical for both agents: only cycle1/cycle2 overlap;
    # A1's cycle3/4 are missing-strata excluded and A1 matched useful = 2,
    # not 4 -> to isolate the active-time normalization use identical strata.
    doc = _doc({"A1": (0.0, 20.0), "A2": (0.0, 10.0)}, cx=3,
               measurements=[
                   _m("A1", start_ms=1000.0), _m("A1", cycle=2, start_ms=2000.0),
                   _m("A2", start_ms=1000.0), _m("A2", cycle=2, start_ms=2000.0),
               ])
    # Different active times produce rates 2/20=0.1 and 2/10=0.2 -> Jain
    # (0.3^2)/(2*(0.01+0.04)) = 0.9.
    s = fairness.fairness_summary(doc)
    assert s["denominators"]["n_admitted"] == 2
    assert "A3" not in s["per_agent"]
    assert s["per_agent"]["A1"]["useful_rate"] == pytest.approx(0.1)
    assert s["per_agent"]["A2"]["useful_rate"] == pytest.approx(0.2)
    assert s["fairness_index_useful_rate"] == pytest.approx(0.9)

    # Staggered admission: A1 active 20 s/4 useful, A2 active 10 s/2 useful
    # and both same strata/rate -> J=1.0, even though raw counts are 4 vs 2.
    doc2 = _doc({"A1": (0.0, 20.0), "A2": (10.0, 20.0)},
                duration_s=20.0, cx=2,
                measurements=[
                    _m("A1", start_ms=1000.0), _m("A1", cycle=2, start_ms=2000.0),
                    _m("A1", cycle=3, start_ms=3000.0), _m("A1", cycle=4, start_ms=4000.0),
                    _m("A2", start_ms=11000.0), _m("A2", cycle=2, start_ms=12000.0),
                    _m("A2", cycle=3, start_ms=13000.0), _m("A2", cycle=4, start_ms=14000.0),
                ])
    s2 = fairness.fairness_summary(doc2)
    assert s2["per_agent"]["A1"]["useful_completions"] == 4
    assert s2["per_agent"]["A2"]["useful_completions"] == 4
    assert s2["per_agent"]["A1"]["active_s"] == pytest.approx(20.0)
    assert s2["per_agent"]["A2"]["active_s"] == pytest.approx(10.0)
    assert s2["per_agent"]["A1"]["useful_rate"] == pytest.approx(0.2)
    assert s2["per_agent"]["A2"]["useful_rate"] == pytest.approx(0.4)
    assert s2["fairness_index_useful_rate"] == pytest.approx(
        ((0.2 + 0.4) ** 2) / (2 * (0.2 ** 2 + 0.4 ** 2)))

    # Raw counts 4 vs 2 but active times 20 s vs 10 s and identical matched
    # strata (A2's two extra turns are not useful) -> r=(0.2, 0.2), J=1.0.
    doc3 = _doc({"A1": (0.0, 20.0), "A2": (10.0, 20.0)},
                duration_s=20.0, cx=2,
                measurements=[
                    _m("A1", start_ms=1000.0), _m("A1", cycle=2, start_ms=2000.0),
                    _m("A1", cycle=3, start_ms=3000.0), _m("A1", cycle=4, start_ms=4000.0),
                    _m("A2", start_ms=11000.0), _m("A2", cycle=2, start_ms=12000.0),
                    _m("A2", cycle=3, start_ms=13000.0, finish_reason="length"),
                    _m("A2", cycle=4, start_ms=14000.0, finish_reason="length"),
                ])
    s3 = fairness.fairness_summary(doc3)
    assert s3["per_agent"]["A1"]["useful_completions"] == 4
    assert s3["per_agent"]["A2"]["useful_completions"] == 2
    assert s3["per_agent"]["A1"]["useful_rate"] == pytest.approx(0.2)
    assert s3["per_agent"]["A2"]["useful_rate"] == pytest.approx(0.2)
    assert s3["fairness_index_useful_rate"] == pytest.approx(1.0)


def test_matched_strata_exclude_missing_without_zero_fill():
    ms = [
        _m("A1", cat="prose"), _m("A1", cat="raw"),
        _m("A2", cat="prose"),
    ]
    doc = _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, measurements=ms)
    s = fairness.fairness_summary(doc)
    assert s["matched_strata"] == ["prose:c1:b1"]
    assert "raw:c1:b1" not in s["matched_strata"]
    assert {"agent": "A2", "stratum": "raw:c1:b1",
            "reason": "no productive turn in stratum"} in s["missing_strata"]
    # raw useful turn of A1 must not enter the index
    assert s["per_agent"]["A1"]["useful_completions"] == 1
    assert s["per_agent"]["A2"]["useful_completions"] == 1
    assert s["fairness_index_useful_rate"] == pytest.approx(1.0)

    # Turn-count mismatch also excludes the stratum with a reason.
    ms2 = [
        _m("A1", cat="prose"), _m("A1", cat="prose"),
        _m("A2", cat="prose"),
    ]
    s2 = fairness.fairness_summary(
        _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, measurements=ms2))
    assert s2["matched_strata"] == []
    assert any(e["agent"] == "A2" and "turn_count_mismatch" in e["reason"]
               for e in s2["missing_strata"])
    assert s2["fairness_index_useful_rate"] is None
    assert "no common strata" in s2["unknown_reasons"]


def test_usefulness_tristate_filters_and_unknown_signals():
    assert fairness.usefulness_of(_m("A1"))[0] == fairness.VERIFIED
    cases = [
        (_m("A1", finish_reason="length"), fairness.NOT_USEFUL),
        (_m("A1", status="error"), fairness.NOT_USEFUL),
        (_m("A1", context_off_target=True), fairness.NOT_USEFUL),
        (_m("A1", postflight_headroom_ok=False), fairness.NOT_USEFUL),
        (_m("A1", quality_verified=False), fairness.NOT_USEFUL),
        (_m("A1", finish_reason=None), fairness.UNKNOWN),
        (_m("A1", context_off_target=None), fairness.UNKNOWN),
        (_m("A1", postflight_headroom_ok=None), fairness.UNKNOWN),
        (_m("A1", status="unknown", empty_response=True), fairness.UNKNOWN),
        (_m("A1", quality_verified=None), fairness.UNKNOWN),
        ({k: v for k, v in _m("A1").items() if k != "quality_verified"},
         fairness.UNKNOWN),
        ({k: v for k, v in _m("A1").items()
          if k != "quality_verified_source"}, fairness.UNKNOWN),
        ({"kind": "compaction", "status": "ok"}, fairness.NOT_USEFUL),
    ]
    for m, expected in cases:
        state, reason = fairness.usefulness_of(m)
        assert state == expected and reason
    # refusal / cancel / postflight / compaction events -> not_useful
    for ev_name, needle in (
            ("refusal", "refusal"),
            ("cancellation_observed", "cancellation"),
            ("cancelled", "cancellation"),
            ("postflight_headroom_violation", "postflight"),
            ("compaction_failed", "compaction_failed")):
        ev = [{"event": ev_name, "agent_id": "A1", "t_ns": 10}]
        state, reason = fairness.usefulness_of(_m("A1"), events=ev)
        assert state == fairness.NOT_USEFUL and needle in reason
    # missing signals count as unknown_turns, not useful
    ms = [
        _m("A1"), _m("A1", finish_reason="length"),
        _m("A1", finish_reason=None), _m("A1", context_off_target=None),
    ]
    # Missing quality_verified key (default in real trajectory) -> unknown.
    no_q = {k: v for k, v in _m("A2").items() if k != "quality_verified"}
    s = fairness.fairness_summary(
        _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, measurements=ms + [no_q]))
    assert s["per_agent"]["A1"]["unknown_turns"] == 2
    assert s["per_agent"]["A1"]["not_useful_turns"] == 1
    assert s["per_agent"]["A2"]["unknown_turns"] == 1
    assert s["per_agent"]["A2"]["useful_completions_total"] == 0
    assert s["denominators"]["unknown_turns_count"] == 3
    assert any("finish_reason" in r for r in s["unknown_reasons"])
    assert any("quality_verified missing" in r for r in s["unknown_reasons"])
    assert s["provenance"]["usefulness"]["verified_source"] == "fixture:test_fairness_metrics"
    # provenance names clock/source domains explicitly
    assert s["provenance"]["active_time"]["source"].startswith("events[]")
    assert s["provenance"]["active_time"]["clock_id"] is None  # fixture has no clock_id
    assert "window_epoch_s" in s["provenance"]["energy"]


def test_honest_rename_wallclock_and_token_separation():
    ms = [_m("A1", cycle=i, start_ms=i * 100.0) for i in range(1, 6)]
    ms.append(_m("A1", kind="compaction", category="compaction",
                 stage="compaction", cycle=0, block=0, start_ms=600.0))
    doc = _doc({"A1": (0.0, 10.0)}, duration_s=10.0, cx=1,
               measurements=ms)
    s = fairness.fairness_summary(doc)
    assert s["useful_completions_total"] == 5
    assert s["useful_completions_per_s"] == pytest.approx(0.5)       # 5/10
    assert s["productive_output_tokens_per_s"] == pytest.approx(4.0)  # 40/10
    assert s["compaction_summary_tokens_per_s"] == pytest.approx(0.8)
    assert s["productive_completion_tokens"] == 40
    assert s["compaction_summary_tokens"] == 8
    assert s["useful_completions_per_s"] != s["productive_output_tokens_per_s"]
    assert s["prefill_tokens_per_s"] == pytest.approx(20 / 10.0)
    # summarize_trajectory delegates and no longer mislabels token rate
    summ = trajectory.summarize_trajectory(doc)
    assert summ["useful_completions_per_s"] == pytest.approx(0.5)
    assert summ["productive_output_tokens_per_s"] == pytest.approx(4.0)

    # Wall clock anti-test: two overlapping 10-s turns in a 12-s run use 12 s.
    doc2 = _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, duration_s=12.0,
                measurements=[_m("A1", start_ms=0.0),
                              _m("A2", start_ms=0.0)])
    s2 = fairness.fairness_summary(doc2)
    assert s2["wall_s"] == pytest.approx(12.0)
    assert s2["useful_completions_per_s"] == pytest.approx(2.0 / 12.0)
    assert s2["useful_completions_per_s"] != pytest.approx(2.0 / 20.0)


def test_energy_per_useful_task_full_missing_gpu_and_compaction_separation():
    ms = [_m("A1", cycle=1), _m("A1", cycle=2),
          _m("A1", kind="compaction", category="compaction", stage="compaction",
             cycle=0, block=0)]
    doc = _doc({"A1": (0.0, 10.0)}, measurements=ms)
    series = _power_series(two_gpus=True)
    s = fairness.fairness_summary(doc, power_series=series)
    # 400 W + 80 W over 7 s trapezoid = 3360 J; 2 useful tasks.
    assert s["energy_j"] == pytest.approx(3360.0)
    assert s["energy_coverage_fraction"] == pytest.approx(1.0)
    assert s["energy_per_useful_task_j"] == pytest.approx(1680.0)
    assert s["energy_basis"] == "measured_wall_gpu"
    assert s["useful_completions_total"] == 2  # compact not in denominator

    series_missing = _power_series(two_gpus=True, gpu_b_outside=True)
    s2 = fairness.fairness_summary(doc, power_series=series_missing)
    assert s2["energy_per_useful_task_j"] is None
    assert s2["energy_gpus_missing"]
    assert "gpus_missing" in s2["energy_reason"]
    assert any("gpus_missing" in r for r in s2["unknown_reasons"])

    # missing power series -> None + reason
    s3 = fairness.fairness_summary(doc)
    assert s3["energy_per_useful_task_j"] is None and s3["energy_reason"]


def test_per_agent_energy_shared_is_unknown_and_isolated_has_basis():
    ms = [_m("A1", start_ms=1000.0), _m("A2", start_ms=1000.0)]
    doc = _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, measurements=ms)
    series = _power_series(two_gpus=True)
    s = fairness.fairness_summary(doc, power_series=series)
    for aid in ("A1", "A2"):
        pe = s["per_agent_energy"][aid]
        assert pe["energy_j"] is None
        assert pe["basis"] is None
        assert pe["reason"] == fairness.SHARED_ENERGY_REASON

    # Isolated single active agent: energy with explicit basis.
    doc2 = _doc({"A1": (0.0, 10.0)}, measurements=[_m("A1", start_ms=1000.0)])
    s2 = fairness.fairness_summary(doc2, power_series=series)
    pe = s2["per_agent_energy"]["A1"]
    assert pe["energy_j"] == pytest.approx(3360.0)
    assert pe["basis"] == "measured_wall_gpu_isolated"
    assert pe["reason"] is None


def test_scaling_by_concurrency_observed_and_not_observed_levels():
    # A1 admitted t=0, A2 at 5s, A3 at 9s; ends at 20/15/12 -> c=1 [0,5),
    # c=2 [5,9), c=3 [9,12), c=2 [12,15), c=1 [15,20).
    events = [
        {"event": "run_started", "t_ns": 0, "seq": 0},
        {"event": "session_admitted", "agent_id": "A1", "t_ns": 0, "seq": 1},
        {"event": "session_admitted", "agent_id": "A2", "t_ns": 5_000_000_000, "seq": 2},
        {"event": "session_admitted", "agent_id": "A3", "t_ns": 9_000_000_000, "seq": 3},
        {"event": "session_ended", "agent_id": "A3", "t_ns": 12_000_000_000, "seq": 4},
        {"event": "session_ended", "agent_id": "A2", "t_ns": 15_000_000_000, "seq": 5},
        {"event": "session_ended", "agent_id": "A1", "t_ns": 20_000_000_000, "seq": 6},
        {"event": "run_ended", "t_ns": 20_000_000_000, "seq": 7},
    ]
    intervals = fairness.concurrency_intervals(events)
    assert {iv["level"] for iv in intervals} == {1, 2, 3}
    ms = [
        _m("A1", cycle=1, start_ms=1000.0),
        _m("A2", cycle=1, start_ms=6000.0),
        _m("A3", cycle=1, start_ms=10000.0),
    ]
    doc = {"schema": "smart-run/1",
           "run": {"duration_s": 20.0, "cx": 4,
                   "admitted_agents": ["A1", "A2", "A3"]},
           "events": events, "measurements": ms, "sessions": []}
    s = fairness.fairness_summary(doc)
    sc = s["scaling_by_concurrency"]
    for lv, dwell in (("1", 10.0), ("2", 7.0), ("3", 3.0)):
        assert sc[lv]["status"] == "observed"
        assert sc[lv]["dwell_s"] == pytest.approx(dwell)
        assert sc[lv]["useful_rate_c"] is not None
    assert sc["4"]["useful_rate_c"] is None
    assert sc["4"]["status"] == "not_observed"
    assert sc["4"]["reason"] == "level not observed"


def _fake_stream(monkeypatch):
    class Result:
        def __init__(self, text="answer", prompt_tokens=16):
            self.ok = True
            self.error = None
            self.text = text
            self.timings = {"cache_n": 0, "prompt_n": 8,
                            "prompt_per_second": 1000.0,
                            "predicted_n": 8, "predicted_ms": 80.0}
            self.prompt_tokens = prompt_tokens
            self.completion_tokens = 8
            self.ttft_ms = 10.0
            self.wall_ms = 90.0
            self.finish_reason = "stop"

    async def fake(endpoint, model, messages, **kw):
        pt = max(1, sum(len(str(m.get("content", "")))
                        for m in messages) // 4)
        if "-compact-" in (kw.get("prompt_id") or ""):
            return Result(text="summary", prompt_tokens=pt)
        return Result(prompt_tokens=pt)

    monkeypatch.setattr(growing, "stream_chat", fake)


def test_trajectory_persists_fairness_usefulness_and_html_md_parity(monkeypatch):
    _fake_stream(monkeypatch)
    cfg = dict(
        cx=2, blocks=["prose", "struct"], block_increment_tokens=24,
        initial_context_tokens=16, hard_limit_tokens=96,
        reserve_output_tokens=16, reserve_summary_tokens=12,
        requested_trigger_tokens=80, compact_to_tokens=16,
        max_cycles_per_agent=1, max_running=2, seed=7)
    doc = asyncio.run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert validate_smart_run(doc) == []
    assert "fairness" in doc
    assert doc["run"]["fairness_denominators"]["n_admitted"] >= 1
    # trajectory.py does not emit quality_verified: verified share is 0.
    assert doc["fairness"]["useful_completions_total"] == 0
    prov = doc["fairness"]["provenance"]["usefulness"]
    assert prov["verified_source"] == "none"
    assert prov["quality_verified_counts"]["missing_key"] > 0
    for m in doc["measurements"]:
        assert m.get("usefulness") in ("verified", "not_useful", "unknown")
        assert m.get("usefulness_reason")
    # Whether J is numeric or honestly None, HTML and MD show the same values.
    from betterbench import cli
    from betterbench.html_report import render_html
    from betterbench.report import render_markdown
    md, html = cli._render_reports_timed(doc, detail="full",
                                         markdown=True, html=True)
    assert "Fairness, useful completions und Energie" in md
    assert "Fairness, useful completions und Energie" in html
    fair = doc["fairness"]
    from betterbench.b4_report import _fair_num
    for value in (
            _fair_num(fair.get("fairness_index_useful_rate"), 4,
                      fair.get("fairness_index_useful_rate_reason")),
            _fair_num(fair.get("useful_completions_per_s"), 4),
            _fair_num(fair.get("energy_per_useful_task_j"), 4,
                      fair.get("energy_reason"))):
        assert value in md and value in html
    # B4b render metadata is still attached and not overwritten by fairness.
    assert doc["report_meta"]["render_ms"] > 0
    assert "Productive output tokens/s" in md and "Productive output tokens/s" in html
    # No real host/user identities in fairness output (pseudonym agents only).
    text = str(fair)
    assert not re.search(r"/home/|/srv/|z000g9hu", text)


def test_missing_quality_verified_key_yields_all_unknown_and_none_provenance():
    ms = []
    for aid in ("A1", "A2"):
        for cyc in (1, 2):
            m = _m(aid, cycle=cyc)
            m.pop("quality_verified", None)
            m.pop("quality_verified_source", None)
            ms.append(m)
    doc = _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, measurements=ms)
    s = fairness.fairness_summary(doc)
    assert s["useful_completions_total"] == 0
    assert s["denominators"]["unknown_turns_count"] == 4
    for aid in ("A1", "A2"):
        pa = s["per_agent"][aid]
        assert pa["unknown_turns"] == 2
        assert pa["useful_completions_total"] == 0
        assert pa["useful_completions"] == 0
        assert pa["useful_rate"] == 0.0
    assert s["fairness_index_useful_rate"] is None
    assert "all useful rates are zero" in s["fairness_index_useful_rate_reason"]
    assert s["energy_per_useful_task_j"] is None
    useful_prov = s["provenance"]["usefulness"]
    assert useful_prov["verified_source"] == "none"
    assert "verified share is honestly 0" in useful_prov["verified_source_detail"]
    assert useful_prov["quality_verified_counts"]["missing_key"] == 4
    assert useful_prov["quality_verified_counts"]["true"] == 0
    # explicitly True without source stays unknown (never verified)
    no_src = _m("A1")
    no_src.pop("quality_verified_source", None)
    st, reason = fairness.usefulness_of(no_src)
    assert st == fairness.UNKNOWN and "without provenance" in reason
    # annotate_measurements marks all as unknown with reasons
    fairness.annotate_measurements(doc)
    assert all(m["usefulness"] == "unknown" and m["usefulness_reason"]
               for m in doc["measurements"])


def test_trajectory_missing_quality_verified_yields_unknown_per_turn(monkeypatch):
    """Nachtrag 17: the real trajectory producer never sets quality_verified;
    every productive turn must stay unknown per turn (never verified)."""
    _fake_stream(monkeypatch)
    cfg = dict(
        cx=2, blocks=["prose", "struct"], block_increment_tokens=24,
        initial_context_tokens=16, hard_limit_tokens=512,
        reserve_output_tokens=16, reserve_summary_tokens=12,
        requested_trigger_tokens=60, compact_to_tokens=16,
        max_cycles_per_agent=1, max_running=2, seed=7)
    doc = asyncio.run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert validate_smart_run(doc) == []
    productive = [m for m in doc["measurements"] if m.get("kind") == "productive"]
    assert productive
    assert all("quality_verified" not in m for m in doc["measurements"])
    for m in productive:
        assert m.get("status") == "ok"
        assert m.get("usefulness") == "unknown"
        assert m.get("usefulness_reason") == (
            "quality_verified missing (no quality verification)")
    fair = doc["fairness"]
    assert fair["useful_completions_total"] == 0
    assert fair["denominators"]["unknown_turns_count"] == len(productive)
    assert fair["provenance"]["usefulness"]["verified_source"] == "none"
    assert fair["provenance"]["usefulness"]["quality_verified_counts"][
        "missing_key"] == len(doc["measurements"])


# ---------------------------------------------------------------------------
# OWNER CONTRACT gap extensions (OC-Q-02, OC-M-01..03)
# ---------------------------------------------------------------------------

def test_oc_q02_usefulness_requires_verified_source_provenance():
    """OC-Q-02: True without provenance -> UNKNOWN; accepted source taxonomy."""
    m = _m("A1", quality_verified_source="captured_model_text")
    st, reason = fairness.usefulness_of(m)
    assert st == fairness.VERIFIED and "captured_model_text" in reason
    no_src = _m("A1")
    no_src.pop("quality_verified_source", None)
    st, reason = fairness.usefulness_of(no_src)
    assert st == fairness.UNKNOWN and "without provenance" in reason
    no_src = _m("A1", cycle=2)
    no_src.pop("quality_verified_source", None)
    ms = [
        _m("A1", cycle=1, quality_verified_source="captured_model_text"),
        no_src,
        _m("A1", cycle=3, quality_verified=None, quality_verified_source=None),
    ]
    doc = _doc({"A1": (0.0, 10.0)}, measurements=ms)
    s = fairness.fairness_summary(doc)
    assert s["useful_completions_total"] == 1
    prov = s["provenance"]["usefulness"]
    assert prov["verified_source"] == "captured_model_text"
    assert prov["quality_verified_counts"] == {
        "present": 3, "true": 2, "true_with_source": 1,
        "true_without_source": 1, "false": 0, "null": 1, "missing_key": 0}
    assert prov["quality_verified_sources"] == ["captured_model_text"]


def test_oc_q02_fixture_source_rejected_on_live_doc():
    """OC-Q-02 adversarial: source='fixture' is not accepted on a live doc."""
    m = _m("A1", quality_verified=True, quality_verified_source="fixture")
    doc = _doc({"A1": (0.0, 10.0)}, measurements=[m])
    doc["synthetic"] = False
    s = fairness.fairness_summary(doc)
    assert s["useful_completions_total"] == 0
    assert fairness.usefulness_of(m)[0] == fairness.UNKNOWN


def _result_with_gaps(**kw):
    from test_trajectory_acceptance import Result as _TR
    base = {k: kw.pop(k) for k in ("ok", "error", "text", "prompt_tokens",
                                   "completion_tokens", "timings") if k in kw}
    r = _TR(**base)
    for key, val in (("ttfa_ms", 45.0), ("update_gaps_ms", [10.0, 12.0, 14.0]),
                     ("raw_delivery_gaps_ms", [9.0, 11.0]),
                     ("chunking", "per_token"), ("tokens_per_update", 1.0),
                     ("n_chunks", 8), ("decode_wall_ms", 80.0),
                     ("reasoning_tokens", 0), ("answer_tokens", 8),
                     ("reasoning_source", "heuristic"),
                     ("terminal_status", "stop"), ("completed", True),
                     ("partial", False)):
        setattr(r, key, kw.get(key, val))
    return r


def test_oc_m01_ttfa_propagation_and_null_reasons(monkeypatch):
    """OC-M-01: Result.ttfa_ms -> measurement -> fairness_summary ttfa_ms."""
    from test_trajectory_acceptance import _run, _mini_fake as _make_fake
    seen = []

    async def fake(endpoint, model, messages, **kw):
        seen.append(kw.get("prompt_id"))
        return _result_with_gaps(
            text="answer", prompt_tokens=32, completion_tokens=8,
            ttfa_ms=42.5)

    monkeypatch.setattr(growing, "stream_chat", fake)
    cfg = dict(
        cx=1, blocks=["prose"], block_increment_tokens=24,
        initial_context_tokens=16, hard_limit_tokens=512,
        reserve_output_tokens=16, reserve_summary_tokens=12,
        requested_trigger_tokens=80, compact_to_tokens=16,
        max_cycles_per_agent=1, max_running=1, seed=7)
    doc = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert seen and all(m["ttfa_ms"] == 42.5 for m in doc["measurements"])
    s = fairness.fairness_summary(doc)
    assert s["ttfa_ms"]["value"] == pytest.approx(42.5)
    assert s["ttfa_ms"]["ttfa_n"] == len(doc["measurements"])
    assert s["ttfa_ms"]["basis"] == "mean of measurements[].ttfa_ms"
    # None / non-numeric -> None + reason
    ms = [_m("A1", ttfa_ms=None), _m("A1", cycle=2, ttfa_ms="42")]
    s2 = fairness.fairness_summary(
        _doc({"A1": (0.0, 10.0)}, measurements=ms))
    assert s2["ttfa_ms"]["value"] is None and s2["ttfa_ms"]["ttfa_n"] == 0
    assert s2["ttfa_ms"]["reason"]


def test_oc_m01_negative_ttfa_ms_rejected():
    """OC-M-01 adversarial: negative ttfa_ms must not enter the average."""
    ms = [_m("A1", ttfa_ms=-5.0), _m("A1", cycle=2, ttfa_ms=40.0)]
    s = fairness.fairness_summary(
        _doc({"A1": (0.0, 10.0)}, measurements=ms))
    assert s["ttfa_ms"]["value"] is None
    assert "negative" in s["ttfa_ms"]["reason"]
    assert s["ttfa_ms"]["ttfa_n"] == 0


def test_oc_m02_update_gaps_reduced_with_all_gaps_and_denominators(monkeypatch):
    """OC-M-02: gap arrays pooled across turns; coalesced -> None, never 0."""
    from test_trajectory_acceptance import _run
    ms = [
        _m("A1", cycle=1, chunking="per_token",
           update_gaps_ms=[10.0, 12.0], raw_delivery_gaps_ms=[8.0]),
        _m("A2", cycle=1, chunking="per_token",
           update_gaps_ms=[20.0], raw_delivery_gaps_ms=[]),
    ]
    s = fairness.fairness_summary(
        _doc({"A1": (0.0, 10.0), "A2": (0.0, 10.0)}, measurements=ms))
    assert s["itl_ms"]["value"] == pytest.approx(42.0 / 3)
    assert s["itl_ms"]["n_gaps"] == 3 and s["itl_ms"]["n_turns"] == 2
    assert "all measurements" in s["itl_ms"]["basis"]
    # Real Result seam propagation (coalesced updates -> empty gap arrays)
    async def fake(endpoint, model, messages, **kw):
        r = _result_with_gaps(text="answer", prompt_tokens=32,
                              completion_tokens=8, chunking="coalesced")
        r.update_gaps_ms = []
        r.raw_delivery_gaps_ms = []
        return r

    monkeypatch.setattr(growing, "stream_chat", fake)
    cfg = dict(
        cx=1, blocks=["prose"], block_increment_tokens=24,
        initial_context_tokens=16, hard_limit_tokens=512,
        reserve_output_tokens=16, reserve_summary_tokens=12,
        requested_trigger_tokens=80, compact_to_tokens=16,
        max_cycles_per_agent=1, max_running=1, seed=7)
    doc = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert doc["measurements"]
    assert all(m["update_gaps_ms"] == [] for m in doc["measurements"])
    s2 = fairness.fairness_summary(doc)
    assert s2["itl_ms"]["value"] is None and s2["itl_ms"]["reason"]
    assert s2["itl_ms"]["n_gaps"] == 0


def test_oc_m03_shared_wall_s_and_productive_vs_compaction_denominators():
    """OC-M-03: wall_s from events; matched token denominators; HTML/MD parity."""
    from betterbench.html_report import render_html
    from betterbench.report import render_markdown
    from betterbench import trajectory as traj
    ms = [
        _m("A1", cycle=1, quality_verified_source="captured_model_text"),
        _m("A1", cycle=2, quality_verified_source="captured_model_text"),
        _m("A1", cycle=1, kind="compaction", completion_tokens=4,
           quality_verified=None, quality_verified_source=None),
    ]
    doc = _doc({"A1": (0.0, 10.0)}, duration_s=10.0, cx=1, measurements=ms)
    fairness.attach_fairness(doc)
    traj._honest_useful_rates(doc)
    s = doc["fairness"]
    assert s["wall_s"] == pytest.approx(10.0)
    assert s["useful_completions_total"] == 2
    assert s["useful_completions_per_s"] == pytest.approx(0.2)
    assert s["productive_completion_tokens"] == 16
    assert s["compaction_summary_tokens"] == 4
    assert s["productive_output_tokens_per_s"] == pytest.approx(1.6)
    assert s["compaction_summary_tokens_per_s"] == pytest.approx(0.4)
    html = render_html(doc)
    md = render_markdown(doc)
    for text in (html, md):
        assert "0.2000" in text or "0.20" in text
        assert "1.6000" in text or "1.60" in text

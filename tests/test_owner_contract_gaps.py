"""OWNER CONTRACT gap tests (OC-*) against the binding contract interface.

Every test uses synthetic/mock seams only: ``conftest.py::server``, monkeypatched
``growing.stream_chat``, mock ``/metrics``, tiny ``MINI`` thresholds.  No live GPU,
no production writes and no fabricated hardware values.  Visual checks are marked
``visual`` and require Edge/CDP or Playwright.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import time
from pathlib import Path

import pytest

from betterbench import b4_report, cli, fairness, growing, server_kv, trajectory
from betterbench.html_report import render_html
from betterbench.report import render_markdown
from betterbench.smart_schema import validate_smart_run
from test_trajectory_acceptance import MINI, Result, _run

ROOT = Path(__file__).resolve().parents[1]
FACT_RE = re.compile(r"FACT-[A-Za-z0-9-]+")


def _cfg(**kw):
    out = dict(MINI)
    out.update(kw)
    return out


def _roomy_cfg(**kw):
    """Tiny thresholds with headroom for declared/fact-bearing prompts."""
    base = dict(hard_limit_tokens=512, reserve_output_tokens=16,
                reserve_summary_tokens=12, requested_trigger_tokens=80,
                compact_to_tokens=16, block_increment_tokens=24,
                initial_context_tokens=16)
    base.update(kw)
    return _cfg(**base)


def _pt(messages):
    return max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)


def _all_facts(messages):
    out = []
    for msg in messages:
        out.extend(FACT_RE.findall(str(msg.get("content", ""))))
    return list(dict.fromkeys(out))


def _probe_fake(monkeypatch, *, mode="echo", probe_exception=False):
    """stream_chat seam that echoes injected facts in real captured model text."""
    calls = []

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        facts = _all_facts(messages)
        calls.append({"prompt_id": pid, "messages": list(messages),
                      "facts": facts, **kw})
        if "-compact-" in pid:
            if mode == "empty_summary":
                text = "   "
            elif mode == "omit":
                text = "summary without anchors"
            elif mode == "hallucinate":
                text = " ".join(facts) + " FACT-HALLUCINATED-A1-G0-T1-0-DEADBEEF"
            else:
                text = "Summary: " + " ".join(facts)
            return Result(text=text, prompt_tokens=_pt(messages),
                          completion_tokens=4)
        if probe_exception:
            raise RuntimeError("probe verifier exploded")
        if mode == "omit":
            text = "generic answer"
        elif mode == "empty":
            text = ""
        else:
            text = ("Answer with anchors: " + " ".join(facts) if facts
                    else "ordinary answer")
        return Result(text=text, prompt_tokens=_pt(messages),
                      completion_tokens=8)

    monkeypatch.setattr(growing, "stream_chat", fake)
    return calls


def _probe_cfg(**kw):
    q = {"enabled": True, "probe_turns": [1],
         "positions": ["early", "middle", "recent", "tool"],
         "verifier": "captured_model_text", "redaction": "excerpt_120"}
    q.update(kw)
    return q


# ---------------------------------------------------------------------------
# 1. Quality / retention probes (OC-Q)
# ---------------------------------------------------------------------------

def test_oc_q01_quality_probe_retention_and_tri_state(monkeypatch):
    """OC-Q-01: captured text proves fact retention; no _filler/compaction truth."""
    calls = _probe_fake(monkeypatch)
    cfg = _roomy_cfg(cx=1, max_cycles_per_agent=2, turns_per_block=1,
                     quality_probes=_probe_cfg())
    doc = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert validate_smart_run(doc) == []
    probed = [m for m in doc["measurements"]
              if m.get("retained_facts") is not None]
    assert probed and all(m["kind"] == "productive" for m in probed)
    assert all(m["quality_verified"] is True
               and m["quality_verified_source"] == "captured_model_text"
               and m["useful_turn"] is True for m in probed)
    assert all(rf["probed"] == 4 and rf["passed"] == 4
               for rf in (m["retained_facts"] for m in probed))
    # compaction turns and non-probe turns carry no proven truth
    comp = [m for m in doc["measurements"] if m["kind"] == "compaction"]
    assert comp and all("quality_verified" not in m for m in comp)
    # injected facts were actually placed in declared prose prompts
    assert any(c["facts"] for c in calls)
    # post-compaction summary retains the injected facts (real captured text)
    assert all((c.get("retained_facts") or {}).get("passed") == 4
               and c["retained_facts"]["failed"] == 0
               for s in doc["sessions"] for c in s["compactions"]
               if c["status"] == "succeeded" and c.get("retained_facts"))
    assert any((s["compactions"][0].get("retained_facts") or {}).get("passed")
               for s in doc["sessions"] if s["compactions"])

    # Adversarial: omission -> false + reason, never auto-true
    _probe_fake(monkeypatch, mode="omit")
    doc2 = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=2,
                                      turns_per_block=1,
                                      quality_probes=_probe_cfg())))
    p2 = [m for m in doc2["measurements"] if m.get("retained_facts")]
    assert p2 and all(m["quality_verified"] is False and m["quality_reason"]
                      and m["useful_turn"] is False for m in p2)

    # Adversarial: empty/whitespace summary, hallucinated extra fact,
    # probe exception and verifier=none -> unknown + reason, never auto-True.
    qcfg = _probe_cfg()
    facts = [{"probe_id": "fact-a1-0-1-00", "fact": "FACT-A1-G0-T1-0-ABCDEF12",
              "position": "early"}]
    for capture in ("", "   ", None, "unrelated text",
                    "fact-a1-g0-t1-0-abcdef12."):  # case/punctuation drift passes
        retained = trajectory._verify_probe_facts(qcfg, facts, capture)
        qm = trajectory._quality_measurement_fields(
            qcfg, retained, status="ok")
        if retained["passed"] == retained["probed"]:
            assert qm["quality_verified"] is True
        else:
            assert qm["quality_verified"] in (False, None)
            assert qm["quality_reason"]
    _probe_fake(monkeypatch, probe_exception=True)
    doc3 = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=2,
                                      turns_per_block=1,
                                      quality_probes=_probe_cfg())))
    p3 = [m for m in doc3["measurements"] if m.get("retained_facts")]
    assert p3 and all(m["quality_verified"] is not True
                      and m["quality_reason"] for m in p3)
    _probe_fake(monkeypatch)
    doc4 = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=1,
                                      turns_per_block=1,
                                      quality_probes=_probe_cfg(verifier="none"))))
    p4 = [m for m in doc4["measurements"] if m.get("retained_facts")]
    assert p4 and all(m["quality_verified"] is None
                      and m["quality_reason"] for m in p4)
    assert doc4["fairness"]["useful_completions_per_s"] is None
    assert doc4["fairness"]["useful_completions_per_s_reason"]


def test_oc_q01_hallucinated_extra_fact_not_auto_true():
    """OC-Q-01 adversarial: hallucinated extra fact -> unknown + reason."""
    qcfg = _probe_cfg()
    facts = [{"probe_id": "fact-a1-0-1-00",
              "fact": "FACT-A1-G0-T1-0-ABCDEF12", "position": "early"}]
    capture = "FACT-A1-G0-T1-0-ABCDEF12 FACT-HALLUCINATED-00000000"
    retained = trajectory._verify_probe_facts(qcfg, facts, capture)
    qm = trajectory._quality_measurement_fields(qcfg, retained, status="ok")
    assert qm["quality_verified"] is None and qm["quality_reason"]
    assert retained["unknown"] == 1


def test_oc_q01_probe_verifier_exception_is_unknown(monkeypatch):
    """OC-Q-01 adversarial: probe exception -> unknown + reason, never auto-True."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    _make_fake(monkeypatch)

    def explode(*args, **kwargs):
        raise RuntimeError("probe verifier crashed")

    monkeypatch.setattr(trajectory, "_verify_probe_facts", explode)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=1,
                                      turns_per_block=1,
                                      quality_probes=_probe_cfg())))
    p = [m for m in doc["measurements"] if m.get("retained_facts")]
    assert p and all(m["quality_verified"] is None
                     and "probe verification error" in m["quality_reason"]
                     for m in p)


def test_oc_q03_null_quality_never_zeroed_in_doc_and_reports(monkeypatch):
    """OC-Q-03: no probe/power log -> null rates with reasons in HTML/MD."""
    from betterbench import trajectory as traj
    _mini_fake = None
    from test_trajectory_acceptance import _mini_fake as _make_fake
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg()))
    traj._honest_useful_rates(doc)
    fair = doc["fairness"]
    assert fair["useful_completions_per_s"] is None
    assert fair["useful_completions_per_s_reason"]
    assert fair["energy_per_useful_task_j"] is None
    assert fair["energy_reason"]
    traj._honest_useful_rates(doc)
    assert doc["fairness"]["useful_completions_per_s"] is None
    html = render_html(doc)
    md = render_markdown(doc)
    for text in (html, md):
        assert "not supplied" in text
        assert "0.0 /s" not in text
    # Partial verification (1 of 4 productive turns) still has no energy rate.
    prod = [m for m in doc["measurements"] if m["kind"] == "productive"]
    if len(prod) >= 4:
        prod[0].update(quality_verified=True,
                       quality_verified_source="captured_model_text",
                       usefulness="verified")
        partial = fairness.fairness_summary(
            doc, power_series={"available": False, "reason": "no power log"})
        assert partial["energy_per_useful_task_j"] is None
        assert partial["energy_reason"]


# ---------------------------------------------------------------------------
# 2. Block execution (OC-B)
# ---------------------------------------------------------------------------

def _tiny_corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "prose.jsonl").write_text(json.dumps({
        "id": "odyssey-001", "category": "prose", "input_len_bucket": "short",
        "output_len_bucket": "short", "max_tokens": 8,
        "messages": [{"role": "user", "content": "Declare an Odyssey prose anchor."}]}) + "\n")
    (d / "struct.jsonl").write_text(json.dumps({
        "id": "struct-001", "category": "struct", "input_len_bucket": "short",
        "output_len_bucket": "short", "max_tokens": 8,
        "messages": [{"role": "user", "content": "Return valid JSON."}]}) + "\n")
    return d


def test_oc_b01_declared_corpus_multi_turn_blocks_and_fail_closed(monkeypatch, tmp_path):
    """OC-B-01: turns_per_block=3 repeated real turns, declared fixture, no filler work."""
    corpus_dir = _tiny_corpus(tmp_path)
    block_specs = [{"id": "prose-odyssey", "category": "prose",
                    "fixture": "odyssey", "weight": 1.0},
                   {"id": "struct", "category": "struct", "turns_per_block": 2}]
    cfg = _cfg(cx=1, max_cycles_per_agent=1, turns_per_block=3,
               blocks=block_specs, corpus_dir=str(corpus_dir))
    resolved = trajectory.resolve_trajectory_config(cfg)
    assert resolved["turns_per_block"] == 3
    assert resolved["corpus_hash"]
    calls = []

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        calls.append({"prompt_id": pid, "messages": list(messages), **kw})
        return Result(text=f"answer-{len(calls)}", prompt_tokens=_pt(messages),
                      completion_tokens=4)

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert validate_smart_run(doc) == []
    prod = [m for m in doc["measurements"] if m["kind"] == "productive"]
    assert prod and all(m["block_turns"] == 3 for m in prod if m["category"] == "prose")
    assert any(m["block_turn"] == 3 and m["category"] == "prose" for m in prod)
    for key in ("agent_id", "block", "category", "turn", "cycle", "generation",
                "target_context_tokens", "prompt_tokens", "delta_context_tokens"):
        assert all(key in m for m in prod)
    # growing measured prompt_tokens across turns of a block
    t1 = next(m for m in prod if m["category"] == "prose" and m["block_turn"] == 1)
    t3 = next(m for m in prod if m["category"] == "prose" and m["block_turn"] == 3)
    assert t3["prompt_tokens"] > t1["prompt_tokens"]
    # declared corpus prompt is present, not _filler-only transport
    first_prose = next(c for c in calls if "-prose-" in c["prompt_id"])
    assert "Odyssey prose anchor" in "\n".join(
        str(m["content"]) for m in first_prose["messages"])
    # invalid turns_per_block fails config resolution closed
    for bad in (0, -1, "3", True):
        with pytest.raises(ValueError):
            trajectory.resolve_trajectory_config(_cfg(turns_per_block=bad))
    # missing corpus category -> config error, no silent _filler substitution
    with pytest.raises(ValueError, match="missing corpus category"):
        trajectory.resolve_trajectory_config(
            _cfg(corpus_dir=str(corpus_dir),
                 blocks=["prose", "struct", "conv"]))
    # duplicate declared fixture weight -> config error
    with pytest.raises(ValueError, match="duplicate declared fixture weight"):
        trajectory.resolve_trajectory_config(
            _cfg(corpus_dir=str(corpus_dir),
                 blocks=[{"category": "prose", "fixture": "odyssey", "weight": 1.0},
                         {"category": "prose", "fixture": "odyssey", "weight": 1.0}]))


def test_oc_b02_summarize_reductions_matched_denominators(monkeypatch):
    """OC-B-02: per-block/category/request/agent/C rollups; no sum of durations."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg()))
    s = trajectory.summarize_trajectory(doc)
    assert s["wall_s"] is not None and s["wall_s"] > 0
    assert s["per_block"] and s["per_category"] and s["per_request"]["n"]
    assert s["per_agent"] and s["per_c"]
    assert s["productive_turns"] > 0 and s["compaction_turns"] > 0
    assert s["compaction_summary_tokens"] > 0
    # overlapping turns: wall_s comes from shared recorder clock, not summed wall_ms
    total_ms = sum(m["wall_ms"] or 0 for m in doc["measurements"])
    assert abs(total_ms / 1000.0 - s["wall_s"]) > 0.0 or total_ms == 0
    assert s["productive_output_tokens_per_s"] == (
        s["productive_completion_tokens"] / s["wall_s"])
    assert s["all_tokens_per_s"] == (
        (s["productive_completion_tokens"] + s["compaction_summary_tokens"])
        / s["wall_s"])
    assert s["per_request"]["n"] == len(doc["measurements"])
    for rollup in list(s["per_block"].values()) + list(s["per_category"].values()):
        assert rollup["turns"] == (rollup["productive_turns"]
                                   + rollup["compaction_turns"])


def test_oc_b03_post_compaction_context_measured_not_assumed(monkeypatch):
    """OC-B-03: post_tokens from next real prompt; off-target flagged, no assumed reset."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg()))
    for sess in doc["sessions"]:
        for entry in sess["compactions"]:
            if entry["status"] != "succeeded":
                continue
            assert entry["post_tokens_source"] == "measured"
            assert entry["post_tokens"] == entry["summary_input_tokens"] or \
                entry["post_tokens"] is not None
            assert entry["post_tokens_reason"] is None
            nxt = next((m for m in sess["measurements"]
                        if m["turn"] > entry["turn"]
                        and m["generation"] == entry["generation_after"]), None)
            if nxt:
                assert nxt["prompt_tokens"] == entry["post_tokens"]
                assert entry["discarded_tokens"] == max(
                    0, entry["pre_tokens"] - entry["post_tokens"])
    # Stale/huge post-compaction prompt count -> context_off_target flag + event
    state = {"huge": False}

    async def off_fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        pt = _pt(messages)
        if "-compact-" in pid:
            state["huge"] = True
            return Result(text="compact-summary", prompt_tokens=pt,
                          completion_tokens=4)
        if state["huge"] and "-compact-" not in pid:
            pt = 400
        return Result(text="answer", prompt_tokens=pt, completion_tokens=4)

    monkeypatch.setattr(growing, "stream_chat", off_fake)
    d2 = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=2)))
    assert any(m.get("context_off_target") for m in d2["measurements"])
    assert any(e["event"] == "context_off_target" for e in d2["events"])


def test_oc_b04_monotonic_turns_and_null_delta_on_missing_tokens(monkeypatch):
    """OC-B-04: monotonic turns incl. compaction; missing prompt count never zeroed."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg()))
    for sess in doc["sessions"]:
        turns = [m["turn"] for m in sess["measurements"]]
        assert turns == sorted(set(turns)) and all(t >= 1 for t in turns)
        by_gen = {}
        for m in sess["measurements"]:
            by_gen.setdefault(m["generation"], []).append(m)
        for gen, ms in by_gen.items():
            prev = None
            for m in ms:
                if prev is not None and m["prompt_tokens"] is not None \
                        and prev["prompt_tokens"] is not None:
                    assert m["delta_context_tokens"] == max(
                        0, m["prompt_tokens"] - prev["prompt_tokens"])
                prev = m
        for entry in sess["compactions"]:
            first = next((m for m in sess["measurements"]
                          if m["turn"] > entry["turn"]), None)
            if first and first["generation"] > entry["generation_before"]:
                assert first["delta_context_tokens"] is None
                assert first["delta_context_tokens_reason"]
    # prompt_tokens=None -> delta=None + missing entry, never 0
    async def no_pt(endpoint, model, messages, **kw):
        r = Result(text="answer", prompt_tokens=None, completion_tokens=4)
        return r

    monkeypatch.setattr(growing, "stream_chat", no_pt)
    d2 = _run(trajectory.run_trajectory(
        "http://x", "m", **_cfg(cx=1, max_cycles_per_agent=1)))
    assert d2["measurements"]
    assert all(m["delta_context_tokens"] is None
               and m["delta_context_tokens_reason"]
               and "delta_context_tokens" in m["missing"]
               for m in d2["measurements"])


def test_oc_b05_real_transport_overlap_stable_ids_unique_prompt_ids(server, monkeypatch):
    """OC-B-05: T14 real server transport with A1 4 blocks -> compact -> A2 overlap."""
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4, timings_tokens=True)
    from betterbench.client import stream_chat as real_stream_chat
    a1_after_admit = asyncio.Event()
    a2_first = asyncio.Event()
    barrier_state = {"a2_admitted": False}
    prompt_ids = []

    async def spy(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        prompt_ids.append(pid)
        res = await real_stream_chat(endpoint, model, messages, **kw)
        if pid.startswith("A2-") and not barrier_state["a2_admitted"]:
            barrier_state["a2_admitted"] = True
            a2_first.set()
            await asyncio.wait_for(a1_after_admit.wait(), timeout=8)
        elif pid.startswith("A1-") and a2_first.is_set():
            a1_after_admit.set()
        return res

    monkeypatch.setattr(growing, "stream_chat", spy)
    doc = _run(trajectory.run_trajectory(
        base, "mock", **_roomy_cfg(cx=2, max_cycles_per_agent=3,
                                   initial_context_tokens=64,
                                   output_tokens=4)),
        timeout=20)
    assert validate_smart_run(doc) == []
    assert doc["run"]["admitted_agents"][:2] == ["A1", "A2"]
    assert doc["run"]["peak_active_decode"] >= 2
    assert prompt_ids and len(prompt_ids) == len(set(prompt_ids))
    assert [s["agent_id"] for s in doc["sessions"]] == ["A1", "A2"]
    assert len({s["nonce"] for s in doc["sessions"]}) == len(doc["sessions"])
    admits = [e for e in doc["events"] if e["event"] == "session_admitted"]
    by_seq = {e["seq"]: e for e in doc["events"]}
    trig = by_seq[admits[1]["trigger_event_seq"]]
    assert trig["event"] == "compaction_succeeded" and trig["agent_id"] == "A1"
    assert any(e["event"] == "turn_completed" and e["agent_id"] == "A1"
               and e["seq"] > admits[1]["seq"] for e in doc["events"])


# ---------------------------------------------------------------------------
# 3. Capability / RAW (OC-C)
# ---------------------------------------------------------------------------

NATIVE_EVIDENCE = {"argv": ["basalt-bench", "--spec-off"],
                   "engine_version": "v0.12.0", "config_digest": "sha256:cfg"}
API_EVIDENCE = {"config_digest": "sha256:cfg", "api_baseline": "http://127.0.0.1:1"}


def test_oc_c01_capability_verified_requires_consistent_evidence():
    """OC-C-01: claim-only/empty evidence downgraded to unknown."""
    good = {"kind": "basalt", "raw_capability": {
        "verified": True, "evidence_kind": "native_exact",
        "evidence": NATIVE_EVIDENCE}}
    cap = trajectory._capability(good, "raw")
    assert cap["state"] == "verified" and cap["spec_mode"] == "spec_off_verified"
    assert cap["evidence_kind"] == "native_exact"
    assert trajectory._capability(good, "prose")["spec_mode"] == "default"
    for bad in (
        {"raw": "verified", "reason": "claim only"},
        {"kind": "basalt", "raw_capability": {
            "verified": True, "evidence_kind": "native_exact", "evidence": {}}},
        {"kind": "basalt", "raw_capability": {
            "verified": True, "evidence_kind": "api_timing",
            "evidence": {**API_EVIDENCE, "argv": ["--spec-off"]}}},
        {"kind": "basalt", "raw_capability": {
            "verified": False, "evidence_kind": "native_exact",
            "evidence": NATIVE_EVIDENCE}},
        {"kind": "basalt", "raw_capability": {
            "verified": True, "evidence_kind": "native_exact",
            "evidence": {**NATIVE_EVIDENCE, "spec_off": False}}},
        {"raw": "verified", "spec_off_verified": "true"},
    ):
        c = trajectory._capability(bad, "raw")
        assert c["state"] != "verified" and c["spec_mode"] != "spec_off_verified"
        assert c["reason"]


def test_oc_c02_unsupported_excluded_and_matched_spec_control_arm(monkeypatch):
    """OC-C-02: unsupported RAW excluded; spec-control arm hash mismatch rejected."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    cap = {"kind": "basalt", "raw_capability": {
        "verified": False, "state": "unsupported"}}
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=2,
                                      capability_provider=cap)))
    raw = [m for m in doc["measurements"] if m["category"] == "raw"]
    assert raw and all(m["spec_mode"] == "unsupported"
                       and m["excluded_from_aggregates"] is True
                       for m in raw)
    assert any(e["prompt_id"] == m["prompt_id"]
               for m in raw for e in doc["excluded_measurements"])
    cfg = trajectory.resolve_trajectory_config(_cfg(cx=1))
    ph = cfg["profile_hash"]
    matched = trajectory._resolve_spec_control_arm(
        {**cfg, "spec_control_arm": "arm-b-spec-off",
         "spec_control_arms": {"arm-b-spec-off": {
             "profile_hash": ph, "seed": cfg["seed"], "spec_off": True}}},
        ph, None)
    assert matched["matched"] is True
    mismatched = trajectory._resolve_spec_control_arm(
        {**cfg, "spec_control_arm": "arm-b-spec-off",
         "spec_control_arms": {"arm-b-spec-off": {
             "profile_hash": "deadbeef", "seed": cfg["seed"], "spec_off": True}}},
        ph, None)
    assert mismatched["matched"] is False and "profile_hash mismatch" in mismatched["reason"]
    _make_fake(monkeypatch)
    d2 = _run(trajectory.run_trajectory(
        "http://x", "m", **_cfg(cx=1, max_cycles_per_agent=1,
                                capability_provider=cap,
                                spec_control_arm="arm-b-spec-off")))
    assert d2["run"]["spec_control_arm_match"]["matched"] is False
    assert d2["run"]["capability_decision"]["state"] != "verified"
    html = render_html(d2)
    md = render_markdown(d2)
    assert "spec_control_arm" in html or "unsupported" in html
    assert "native_exact and api_timing" in html and "native_exact and api_timing" in md


def test_oc_c03_cli_capability_evidence_fail_closed_before_out_write(server, tmp_path):
    """OC-C-03: --raw-spec-off without verified evidence exits before --out."""
    profile = tmp_path / "traj-mini.json"
    profile.write_text(json.dumps({**MINI, "profile": "mini", "cx": 1,
                                   "output_tokens": 4}))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1}))
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4)
    out = tmp_path / "traj.json"
    with pytest.raises(SystemExit) as exc:
        cli.main(["smart-run", "--endpoint", base, "--model", "mock",
                  "--trajectory", str(profile), "--server-meta", str(meta),
                  "--raw-spec-off", "--out", str(out)])
    assert "unverified raw spec-off" in str(exc.value)
    assert not out.exists() and not out.with_suffix(".md").exists()
    # Verified declarative provider is wired through to the document
    prov_file = tmp_path / "cap.json"
    prov_file.write_text(json.dumps({
        "kind": "basalt", "raw_capability": {
            "verified": True, "evidence_kind": "native_exact",
            "evidence": NATIVE_EVIDENCE}}))
    cli.main(["smart-run", "--endpoint", base, "--model", "mock",
              "--trajectory", str(profile), "--server-meta", str(meta),
              "--raw-spec-off", "--capability-provider", str(prov_file),
              "--synthetic", "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["run"]["capability_decision"]["state"] == "verified"
    assert doc["run"]["capability_decision"]["evidence_kind"] == "native_exact"
    assert doc["run"]["raw_spec_mode"] == "spec_off_verified"
    prov = json.loads(out.with_suffix(".provenance.json").read_text())
    assert prov["capability_decision"]["state"] == "verified"
    assert prov["synthetic"] is True


def test_oc_c04_evidence_kind_labels_never_pooled(monkeypatch):
    """OC-C-04: native_exact vs api_timing distinct labels in HTML/MD."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    for kind, evidence in (("native_exact", NATIVE_EVIDENCE),
                           ("api_timing", API_EVIDENCE)):
        cap = {"kind": "basalt", "raw_capability": {
            "verified": True, "evidence_kind": kind, "evidence": evidence}}
        _make_fake(monkeypatch)
        doc = _run(trajectory.run_trajectory(
            "http://x", "m", **_cfg(cx=1, max_cycles_per_agent=1,
                                    capability_provider=cap)))
        doc["synthetic"] = True
        rec = b4_report.extract_run(doc, label=f"run-{kind}")
        raw_spec = rec["model"]["trajectory"]["raw_spec"]
        assert raw_spec["evidence_kind"] == kind
        assert raw_spec["raw_spec_mode"] == "spec_off_verified"
        html = render_html(doc)
        md = render_markdown(doc)
        assert kind in html and kind in md
        assert "native_exact and api_timing are distinct evidence" in html
        assert "native_exact and api_timing are distinct evidence" in md


# ---------------------------------------------------------------------------
# 4. Telemetry / report (OC-T-05; OC-T-01..04 live in their own test files)
# ---------------------------------------------------------------------------

def test_oc_t05_compaction_kv_release_and_spike_correlation_only(monkeypatch):
    """OC-T-05: server-kv drop after compaction is correlation, spike is anomaly."""
    state = {"compacted": False, "used": 180.0}

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        if "-compact-" in pid:
            state["compacted"] = True
            return Result(text="compact-summary", prompt_tokens=_pt(messages),
                          completion_tokens=4)
        return Result(text="answer", prompt_tokens=_pt(messages),
                      completion_tokens=4)

    monkeypatch.setattr(growing, "stream_chat", fake)

    def provider(now_ns):
        return {"kv_used": (70.0 if state["compacted"] else state["used"]),
                "kv_capacity": 200.0, "unit": "tokens",
                "scope": "model:m", "source": "mock-prometheus",
                "t_ns": int(now_ns), "status": "ok"}

    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=2),
        telemetry_provider=provider, clock=lambda: 10.0))
    comps = [e for e in doc["events"] if e["event"] == "compaction_succeeded"]
    assert comps
    seq = comps[0]["seq"]
    ev_by_pid = {e.get("prompt_id"): e["seq"] for e in doc["events"]
                 if e.get("prompt_id")}
    before = [m["telemetry"]["kv_used"] for m in doc["measurements"]
              if m["telemetry"]["status"] == "ok"
              and ev_by_pid.get(m["prompt_id"], -1) < seq]
    after = [m["telemetry"]["kv_used"] for m in doc["measurements"]
             if m["telemetry"]["status"] == "ok"
             and ev_by_pid.get(m["prompt_id"], 10**9) > seq]
    assert before and after and min(after) < max(before)
    assert all(m["telemetry"]["t_ns"] is not None for m in doc["measurements"])
    # Reports must not assert a causal claim from correlation.
    html = render_html(doc)
    md = render_markdown(doc)
    for text in (html, md):
        assert "caused by compaction" not in text.lower()
        assert "verursacht durch compaction" not in text.lower()

    # Spike after compaction is preserved, not smoothed away.
    state["compacted"] = False
    state["used"] = 260.0

    def spike(now_ns):
        return {"kv_used": (260.0 if state["compacted"] else 120.0),
                "kv_capacity": 200.0, "unit": "tokens", "scope": "model:m",
                "source": "mock-prometheus", "t_ns": int(now_ns)}

    d2 = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=2),
        telemetry_provider=spike, clock=lambda: 10.0))
    assert any((m["telemetry"].get("ratio") or 0) > 1
               or m["telemetry"].get("status") == "anomaly"
               for m in d2["measurements"])


# ---------------------------------------------------------------------------
# 6. Policy / CLI (OC-P)
# ---------------------------------------------------------------------------

def test_oc_p01_admission_policy_default_and_explicit_alternatives(monkeypatch):
    """OC-P-01: default compaction_triggered; explicit alternatives only; no timer."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    resolved = trajectory.resolve_trajectory_config(_cfg())
    assert resolved["admission_policy"] == "compaction_triggered"
    assert "admission_interval_s" not in resolved
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg()))
    assert doc["run"]["admission_policy"] == "compaction_triggered"
    admits = [e for e in doc["events"] if e["event"] == "session_admitted"]
    for ev in admits[1:]:
        assert ev["trigger_event_seq"] is not None
        assert doc["events"][ev["trigger_event_seq"]]["event"] == "compaction_succeeded"
    for policy, extra in (("initial", {}), ("staggered", {"admission_stagger_turns": 1}),
                          ("time", {"admission_interval_s": 0.001}),
                          ("pressure", {"admission_pressure_ratio": 0.5})):
        cfg = trajectory.resolve_trajectory_config(_cfg(admission_policy=policy, **extra))
        assert cfg["admission_policy"] == policy
    with pytest.raises(ValueError, match="admission_policy"):
        trajectory.resolve_trajectory_config(_cfg(admission_policy="timer_30s"))
    with pytest.raises(ValueError, match="admission_interval_s"):
        trajectory.resolve_trajectory_config(_cfg(admission_policy="time"))


def test_oc_p02_hold_vs_rotate_and_early_rotation_rejection(monkeypatch):
    """OC-P-02: hold keeps IDs; rotate retires ended agent with monotonic ID/nonce."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    cfg = _cfg(cx=1, max_cycles_per_agent=2, hold_policy="hold")
    _make_fake(monkeypatch)
    doc = _run(trajectory.run_trajectory("http://x", "m", **cfg))
    assert doc["run"]["hold_policy"] == "hold"
    assert [s["agent_id"] for s in doc["sessions"]] == ["A1"]
    assert doc["run"]["rotations"] == []

    # rotation before the last-admitted agent's first compaction is rejected
    a1_compacting = asyncio.Event()

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        if pid.startswith("A2-"):
            await asyncio.wait_for(a1_compacting.wait(), timeout=8)
            await asyncio.sleep(0.05)  # let A1 finish its compaction and end
        res = Result(text=f"answer-{pid}", prompt_tokens=_pt(messages),
                     completion_tokens=4)
        if pid.startswith("A1-") and "-compact-" in pid:
            a1_compacting.set()
        return res

    monkeypatch.setattr(growing, "stream_chat", fake)
    early = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=2, max_cycles_per_agent=1,
                                      admission_policy="initial",
                                      hold_policy="rotate",
                                      blocks=["prose"], turns_per_block=1,
                                      initial_context_tokens=72,
                                      block_increment_tokens=24,
                                      max_total_turns=12)))
    assert any(e["event"] == "rotation_rejected" for e in early["events"])
    assert any(e["event"] == "session_ended" and e["agent_id"] == "A1"
               for e in early["events"])

    # rotate after first compaction: retirement + monotonic id/nonce
    async def quick_finish(endpoint, model, messages, **kw):
        return Result(text="summary-or-answer", prompt_tokens=_pt(messages),
                      completion_tokens=4)

    monkeypatch.setattr(growing, "stream_chat", quick_finish)
    rot = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=1,
                                      admission_policy="initial",
                                      hold_policy="rotate",
                                      blocks=["prose"], turns_per_block=1,
                                      initial_context_tokens=72,
                                      block_increment_tokens=24,
                                      max_total_turns=8)))
    assert rot["run"]["hold_policy"] == "rotate"
    assert rot["run"]["rotations"]
    admits = [e for e in rot["events"] if e["event"] == "session_admitted"
              and e.get("reason") == "rotation"]
    assert len(admits) == len(rot["run"]["rotations"])
    for ev in admits:
        assert ev["trigger_event_seq"] is not None
        assert rot["events"][ev["trigger_event_seq"]]["event"] == "compaction_succeeded"
    for record in rot["run"]["rotations"]:
        assert record["replacement_agent_id"] != record["retired_agent_id"]
    ids = [s["agent_id"] for s in rot["sessions"]]
    assert ids == sorted(set(ids), key=lambda a: int(a[1:]))
    nonces = [s["nonce"] for s in rot["sessions"]]
    assert len(nonces) == len(set(nonces))


def test_oc_p02b_rotation_record_trigger_event_seq(monkeypatch):
    """OC-P-02: rotation record itself must carry a valid trigger_event_seq."""
    async def quick_finish(endpoint, model, messages, **kw):
        return Result(text="summary-or-answer", prompt_tokens=_pt(messages),
                      completion_tokens=4)

    monkeypatch.setattr(growing, "stream_chat", quick_finish)
    rot = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=1, max_cycles_per_agent=1,
                                      admission_policy="initial",
                                      hold_policy="rotate",
                                      blocks=["prose"], turns_per_block=1,
                                      initial_context_tokens=72,
                                      block_increment_tokens=24,
                                      max_total_turns=8)))
    assert rot["run"]["rotations"]
    assert all(r["trigger_event_seq"] is not None
               and rot["events"][r["trigger_event_seq"]]["event"]
               == "compaction_succeeded"
               for r in rot["run"]["rotations"])


def test_oc_p03_cli_precedence_persisted_and_single_runner(server, tmp_path, monkeypatch):
    """OC-P-03: --trajectory + --output-tokens + --config precedence, one runner."""
    profile = tmp_path / "traj-mini.json"
    profile.write_text(json.dumps({
        **MINI, "profile": "mini", "cx": 1, "blocks": ["prose"],
        "max_cycles_per_agent": 1, "output_tokens": 4}))
    cfg_path = tmp_path / "client.json"
    cfg_path.write_text(json.dumps({"warmup": 0, "system_sampling": False}))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1}))
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4)
    seen = {}
    orig_growing = growing.run_trajectory

    async def spy(endpoint, model, **kwargs):
        seen["kwargs"] = kwargs
        return await orig_growing(endpoint, model, **kwargs)

    monkeypatch.setattr(growing, "run_trajectory", spy)
    traj_calls = []
    orig = trajectory.run_trajectory

    async def traj_spy(*a, **kw):
        traj_calls.append(kw)
        return await orig(*a, **kw)

    monkeypatch.setattr(trajectory, "run_trajectory", traj_spy)
    out = tmp_path / "traj.json"
    cli.main(["smart-run", "--endpoint", base, "--model", "mock",
              "--trajectory", str(profile), "--config", str(cfg_path),
              "--server-meta", str(meta), "--output-tokens", "7",
              "--admission-policy", "compaction_triggered",
              "--synthetic", "--out", str(out)])
    doc = json.loads(out.read_text())
    assert len(traj_calls) == 1
    assert doc["run"]["output_tokens"] == 7
    assert doc["run"]["profile_hash"]
    assert doc["run"]["profile_overrides"]
    assert doc["run"]["max_running"] == 1
    assert doc["run"]["cx"] == 1
    assert doc["run"]["profile"] == "mini"
    assert seen["kwargs"]["output_tokens"] == 7
    assert callable(growing.smart_run) and callable(growing.run_growing)


def test_oc_p04_out_artifacts_offline_and_no_html(server, tmp_path):
    """OC-P-04: --out writes json/html/md/provenance; --no-html MD only."""
    profile = tmp_path / "traj-mini.json"
    profile.write_text(json.dumps({
        **MINI, "profile": "mini", "cx": 1, "blocks": ["prose"],
        "max_cycles_per_agent": 1, "output_tokens": 4}))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1}))
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4)
    out = tmp_path / "traj.json"
    cli.main(["smart-run", "--endpoint", base, "--model", "mock",
              "--trajectory", str(profile), "--server-meta", str(meta),
              "--synthetic", "--out", str(out)])
    md_path = out.with_suffix(".md")
    html_path = out.with_suffix(".html")
    prov_path = out.with_suffix(".provenance.json")
    assert out.is_file() and md_path.is_file() and html_path.is_file() and prov_path.is_file()
    html = html_path.read_text()
    md = md_path.read_text()
    assert not re.search(r'(?:src|href)="https?://|url\(https?://', html)
    assert "synthetisch" in html and "not supplied" in html and "not supplied" in md
    prov = json.loads(prov_path.read_text())
    for key in ("profile_hash", "server_meta", "telemetry_artifact", "synthetic",
                "git_commit", "corpus_hash", "capability_decision", "power_log_path"):
        assert key in prov
    assert prov["synthetic"] is True
    out2 = tmp_path / "nohtml.json"
    cli.main(["smart-run", "--endpoint", base, "--model", "mock",
              "--trajectory", str(profile), "--server-meta", str(meta),
              "--synthetic", "--no-html", "--out", str(out2)])
    assert out2.is_file() and out2.with_suffix(".md").is_file()
    assert not out2.with_suffix(".html").exists()


# ---------------------------------------------------------------------------
# 7. Cancellation / OOM (OC-X)
# ---------------------------------------------------------------------------

def test_oc_x01_cooperative_cancel_partial_and_pre_start_zero_calls(monkeypatch):
    """OC-X-01: cooperative cancel persists partial evidence; pre-start skips."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    cancel = asyncio.Event()
    calls = _make_fake(monkeypatch, cancel_event=cancel,
                       cancel_on=lambda pid: pid.startswith("A1-struct"))
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg(),
                                         cancel_event=cancel))
    assert doc["status"] == "partial"
    assert doc["partial_reason"] == "cancelled"
    assert any(e["event"] == "session_ended" and e.get("reason") == "cancelled"
               for e in doc["events"])
    assert doc["measurements"] and calls
    assert render_html(doc) and render_markdown(doc)
    # cancel_flag callable seam as well
    flag = {"set": False}
    orig = growing.stream_chat

    async def flag_spy(endpoint, model, messages, **kw):
        if (kw.get("prompt_id") or "").startswith("A1-struct"):
            flag["set"] = True
        return await orig(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", flag_spy)
    d_flag = _run(trajectory.run_trajectory(
        "http://x", "m", **_cfg(), cancel_flag=lambda: flag["set"]))
    assert d_flag["status"] == "partial" and d_flag["partial_reason"] == "cancelled"
    # pre-start cancellation: zero HTTP calls
    calls.clear()
    pre = asyncio.Event()
    pre.set()
    _make_fake(monkeypatch)
    d0 = _run(trajectory.run_trajectory("http://x", "m", **_cfg(),
                                        cancel_event=pre))
    assert d0["status"] == "skipped" and calls == []


def test_oc_x01b_cooperative_stop_emits_cancellation_observed(monkeypatch):
    """OC-X-01: cooperative cancel must record cancellation_observed + session_ended."""
    from test_trajectory_acceptance import _mini_fake as _make_fake
    cancel = asyncio.Event()
    _make_fake(monkeypatch, cancel_event=cancel,
               cancel_on=lambda pid: pid.startswith("A1-struct"))
    doc = _run(trajectory.run_trajectory("http://x", "m", **_cfg(),
                                         cancel_event=cancel))
    assert any(e["event"] == "cancellation_observed" for e in doc["events"])
    assert any(e["event"] == "session_ended" and e.get("reason") == "cancelled"
               for e in doc["events"])


def test_oc_x02_cancelled_error_keeps_measurements_and_valid_schema(monkeypatch):
    """OC-X-02: CancelledError from stream_chat -> partial + run_ended + schema."""
    calls = []

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        calls.append(pid)
        if "-compact-" in pid:
            raise asyncio.CancelledError()
        return Result(text=f"answer-{len(calls)}", prompt_tokens=_pt(messages),
                      completion_tokens=4)

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = _run(trajectory.run_trajectory("http://x", "m",
                                         **_roomy_cfg(cx=2)))
    assert validate_smart_run(doc) == []
    assert doc["status"] == "partial"
    assert "cancel" in (doc["partial_reason"] or "")
    assert any(e["event"] == "cancellation_observed" for e in doc["events"])
    assert any(e["event"] == "run_ended" for e in doc["events"])
    assert doc["measurements"]
    comp = [e for e in doc["events"] if e["event"] == "compaction_succeeded"]
    admits = [e for e in doc["events"] if e["event"] == "session_admitted"]
    assert not comp and [e["agent_id"] for e in admits] == ["A1"]
    assert all(s["generation_final"] == 0 and s.get("stop_reason")
               for s in doc["sessions"])


def test_oc_x03_oom_refusal_distinct_from_context_limit(monkeypatch):
    """OC-X-03: OOM / 507 / kv_refused normalized; generic context error distinct."""
    assert trajectory._classify_refusal(
        Result(ok=False, error="CUDA out of memory")) == "oom"
    assert trajectory._classify_refusal(
        Result(ok=False, error="CUDA out of memory while growing context")) == "oom"
    assert trajectory._classify_refusal(
        Result(ok=False, error="basalt_kv_refused_total{reason=oom}")) == "oom"
    class _Err:
        def __init__(self, error=None, status_code=None):
            self.error = error
            self.status_code = status_code

    assert trajectory._classify_refusal(
        _Err(status_code=507, error="insufficient capacity")) == "oom"
    assert trajectory._classify_refusal(
        _Err(error="maximum context length exceeded")) is None

    async def oom(endpoint, model, messages, **kw):
        return Result(ok=False, error="CUDA out of memory while extending context",
                      prompt_tokens=_pt(messages))

    monkeypatch.setattr(growing, "stream_chat", oom)
    d_oom = _run(trajectory.run_trajectory(
        "http://x", "m", **_cfg(cx=1, max_cycles_per_agent=1)))
    assert d_oom["status"] == "partial"
    assert d_oom["run"]["refusal_class"] == "oom"
    assert any(e["event"] == "refusal" and e["refusal_class"] == "oom"
               for e in d_oom["events"])
    assert validate_smart_run(d_oom) == []

    async def ctx(endpoint, model, messages, **kw):
        return Result(ok=False, error="maximum context length exceeded",
                      prompt_tokens=_pt(messages))

    monkeypatch.setattr(growing, "stream_chat", ctx)
    d_ctx = _run(trajectory.run_trajectory(
        "http://x", "m", **_cfg(cx=1, max_cycles_per_agent=1)))
    assert d_ctx["sessions"][0]["stop_reason"] == "context_limit"
    assert not any(e["event"] == "refusal" for e in d_ctx["events"])
    assert d_ctx["run"].get("refusal_class") is None


def test_oc_x04_first_refusal_latches_admin_lock(monkeypatch):
    """OC-X-04: first refusal latches admin_lock; second keeps first reason."""
    a2_in_flight = asyncio.Event()

    async def fake(endpoint, model, messages, **kw):
        pid = kw.get("prompt_id") or ""
        if pid.startswith("A1-"):
            await asyncio.wait_for(a2_in_flight.wait(), timeout=8)
            return Result(ok=False, error="CUDA out of memory",
                          prompt_tokens=_pt(messages))
        a2_in_flight.set()
        await asyncio.sleep(0.02)  # A1 refusal lands first
        return Result(ok=False, error="basalt_kv_refused_total{reason=admit}",
                      prompt_tokens=_pt(messages))

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **_roomy_cfg(cx=2, admission_policy="initial")))
    refusals = [e for e in doc["events"] if e["event"] == "refusal"]
    assert len(refusals) >= 2
    assert all(e["first_reason"] == refusals[0]["first_reason"] for e in refusals)
    rseq = refusals[0]["seq"]
    assert not [e for e in doc["events"]
                if e["event"] == "session_admitted" and e["seq"] > rseq]
    assert "CUDA out of memory" in (doc["partial_reason"] or "")
    assert all(s.get("stop_reason") for s in doc["sessions"])
    assert validate_smart_run(doc) == []


# ---------------------------------------------------------------------------
# 9. Layout / visual (OC-V, @pytest.mark.visual)
# ---------------------------------------------------------------------------

EVIDENCE_DIR = ROOT / "docs" / "evidence" / "oc-visual"


@pytest.mark.visual
def test_oc_v01_05_browser_visual_evidence_and_tick_bounds():
    """OC-V-01..05: Edge/CDP screenshots + measurements + visual_review.md."""
    measurements = EVIDENCE_DIR / "measurements.json"
    review = EVIDENCE_DIR / "visual_review.md"
    assert measurements.is_file(), "run docs/evidence/oc-visual/capture_oc_visual.py first"
    assert review.is_file(), "inspect screenshots and write visual_review.md"
    data = json.loads(measurements.read_text())
    assert data["tool"]["kind"] in ("edge-cdp", "playwright")
    for key, m in data["views"].items():
        assert m["page_overflow"] == 0, key
        assert m["external_network_requests"] == [], key
        assert m["external_refs"] == 0, key
        assert m["console_errors"] == [], key
        assert m["runtime_exceptions"] == [], key
        assert m["synthetic_badge"] is True, key
        assert m["pixels"]["nonwhite_fraction"] > 0.05, key
        if m["tick_count"] > 0:
            assert m["effective_tick_px"] >= 10.0, key
            assert m["axis_caption_count"] > 0, key
    assert all(data["ticks"]["kpi_first_screen_visible"].values())
    assert data["ticks"]["adjacent_overlap_px"] == 0
    assert not data["ticks"]["left_clipped"]
    assert data["ticks"]["axis_captions_present"]
    stress = data["ticks"]["stress"]
    assert stress["adjacent_overlap_px"] == 0
    assert not stress["left_clipped"]
    assert stress["effective_tick_px"] >= 10.0
    assert stress["axis_caption_count"] > 0
    assert data["animation"]["t0_png"] != data["animation"]["t1_png"]
    assert data["animation"]["reduced_motion_gif_display"] == "none"
    assert data["parity"]["html_md_core_numbers_identical"] is True
    assert data["parity"]["missing_html_md_reasons_identical"] is True
    for shot in data["screenshots"]:
        p = EVIDENCE_DIR / shot
        assert p.is_file() and p.stat().st_size > 1000, shot


@pytest.mark.visual
def test_oc_v01b_first_screen_chart_visible():
    """OC-V-01/03: executive overview AND first chart visible on first screen."""
    data = json.loads((EVIDENCE_DIR / "measurements.json").read_text())
    for key, visible in data["ticks"]["chart_first_screen_visible"].items():
        if key.startswith("populated"):
            assert visible, (
                key, "first_chart_top/bottom",
                data["views"][key]["first_chart_top"],
                data["views"][key]["first_chart_bottom"])


def test_oc_clock_epoch_offset_aligns_recorder_relative_time():
    """OC-X: recorder-relative monotonic t maps to wall epoch via T0-M0+origin."""
    from betterbench import cli
    started_wall = 1798805708.0
    mono_at_start = 288700.0
    origin_s = 288701.44
    offset = cli._wall_epoch_offset(started_wall, mono_at_start, origin_s)
    assert offset is not None
    # t = 0.044 s after recorder origin -> epoch = started_wall + 0.044 + 1.44
    assert abs((offset + 0.044) - (started_wall + 1.484)) < 1e-6
    assert cli._wall_epoch_offset(started_wall, mono_at_start, None) is None
    assert cli._wall_epoch_offset(started_wall, mono_at_start, True) is None

"""The A/B latency row printed its delta with the opposite sign convention from
the throughput row directly above it, and its CI bounds back to front."""
from __future__ import annotations

import json

from betterbench.cli import _load, main
from betterbench.client import RunResult
from betterbench.config import Config
from betterbench.metrics import paired_compare
from betterbench.report import render_ab_markdown


def test_lower_latency_reads_as_a_win_with_ordered_bounds():
    r = paired_compare([10.0] * 8, [8.0] * 8, "gap_median_ms",
                       higher_is_better=False)
    assert r.pct_diff < 0                      # B is 20% quicker
    assert r.ci_low_pct <= r.ci_high_pct       # not swapped
    assert "faster" in r.verdict


def test_higher_latency_reads_as_a_loss():
    r = paired_compare([8.0] * 8, [10.0] * 8, "gap_median_ms",
                       higher_is_better=False)
    assert r.pct_diff > 0
    assert r.ci_low_pct <= r.ci_high_pct
    assert "slower" in r.verdict


def test_direction_survives_serialisation():
    d = paired_compare([10.0] * 8, [8.0] * 8, "m", higher_is_better=False).as_dict()
    assert d["higher_is_better"] is False


def test_ab_markdown_uses_the_configured_mde_and_confidence():
    ab = {
        "endpoint_a": "a", "endpoint_b": "b", "model": "m", "pairs": 30,
        "paired_cv": 0.01, "pairs_needed_for_mde": 9,
        "target_mde_pct": 0.5, "conf": 0.99,
        "decode_tps": paired_compare([100.0] * 8, [101.0] * 8, "decode_tps",
                                     conf=0.99).as_dict(),
        "gap_median": {**paired_compare([10.0] * 8, [9.0] * 8, "gap_median_ms",
                                        conf=0.99, higher_is_better=False).as_dict(),
                       "batched": True},
    }
    md = render_ab_markdown(ab)
    assert "0.5% MDE" in md          # was hardcoded to 1.0
    assert "99% CI" in md            # was hardcoded to 95%
    assert "lower is better" in md
    assert "Stream-update gap" in md


def _fake_ab_stream(monkeypatch):
    calls = []

    async def fake(endpoint, model, messages, **kwargs):
        calls.append(endpoint)
        r = RunResult(ok=True, category="prose", prompt_id="p1")
        r.ttft_ms = 5.0
        r.decode_tps = 100.0
        r.decode_wall_ms = 70.0
        r.n_chunks = 8
        r.update_gaps_ms = [10.0] * 7
        r.completion_tokens = 8
        r.prompt_tokens = 4
        r.token_source = "server_usage"
        r.temperature = 0.0
        r.finish_reason = "stop"
        return r

    monkeypatch.setattr("betterbench.runner.stream_chat", fake)
    return calls


def test_cli_ab_config_pairs_are_not_overridden_by_cli_defaults(monkeypatch, tmp_path):
    calls = _fake_ab_stream(monkeypatch)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"warmup": 0, "ab_min_pairs": 1,
                               "ab_max_pairs": 2, "target_mde_pct": 2.5}))
    out = tmp_path / "ab.json"
    main(["ab", "--endpoint-a", "http://a.test/v1",
          "--endpoint-b", "http://b.test/v1", "--model", "mock",
          "--config", str(cfg), "--out", str(out)])
    ab = json.loads(out.read_text())
    assert len(calls) == 4                 # 2 pairs x 2 endpoints, no warmup
    assert ab["config"]["ab_max_pairs"] == 2
    assert ab["config"]["target_mde_pct"] == 2.5


def test_cli_ab_explicit_flags_override_config(monkeypatch, tmp_path):
    calls = _fake_ab_stream(monkeypatch)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"warmup": 0, "ab_min_pairs": 1,
                               "ab_max_pairs": 5, "target_mde_pct": 2.5}))
    out = tmp_path / "ab.json"
    main(["ab", "--endpoint-a", "http://a.test/v1",
          "--endpoint-b", "http://b.test/v1", "--model", "mock",
          "--config", str(cfg), "--max-pairs", "1", "--mde", "0.5",
          "--out", str(out)])
    ab = json.loads(out.read_text())
    assert len(calls) == 2                 # CLI max-pairs=1 wins over config 5
    assert ab["config"]["ab_max_pairs"] == 1
    assert ab["config"]["target_mde_pct"] == 0.5


def test_cli_ab_absent_flags_keep_config_defaults():
    cfg = _load(None, {"target_mde_pct": None, "ab_max_pairs": None})
    assert cfg.target_mde_pct == 1.0
    assert cfg.ab_max_pairs == 200
    assert Config().ab_max_pairs == 200

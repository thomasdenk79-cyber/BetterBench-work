"""Regression tests for the second DeepSeek over-review blockers."""
from __future__ import annotations

import csv
import io

from betterbench import b4_report, server_kv


def test_provider_payload_preserves_metric_types_and_field_reasons():
    raw = {
        "kv_used_tokens": 10, "kv_capacity_tokens": 100,
        "engine": "vllm", "engine_metric_map": "vllm",
        "requests_running": 2, "gpu_power_w": 250.0,
        "field_sources": {"requests_running": "vllm:num_requests_running"},
        "metric_types": {"requests_running": "gauge"},
        "field_reasons": {"gpu_temp_c": "not emitted by vllm"},
    }
    sample = server_kv.normalize_sample(
        raw, t_ns=1_000_000_000, model="m", source="metrics")
    assert sample["field_reasons"] == {"gpu_temp_c": "not emitted by vllm"}
    assert sample["metric_types"] == {"requests_running": "gauge"}
    provider = server_kv.BasaltTelemetryProvider(
        "http://127.0.0.1:1/v1", model="m", stale_after_s=1.0)
    payload = provider._provider_payload(sample)
    assert payload["metric_types"] == {"requests_running": "gauge"}
    assert payload["field_reasons"]["gpu_temp_c"] == "not emitted by vllm"
    assert payload["validity"] == sample["validity"]

    stale = provider._stale_view(sample, t_ns=12_000_000_000, clock_id="c")
    assert stale is not None
    assert stale["field_sources"] == {}
    assert stale["metric_types"] == {}
    assert stale["field_reasons"]
    assert all("stale telemetry sample" in why
               for why in stale["field_reasons"].values())


def test_csv_overall_rollup_reads_measured_counts_events_and_energy():
    doc = {
        "schema": "smart-run/1", "status": "complete",
        "run": {"model": "m", "duration_s": 1.0},
        "events": [
            {"seq": 0, "event": "run_started", "t_ns": 0},
            {"seq": 1, "event": "refusal", "t_ns": 10},
            {"seq": 2, "event": "cancellation_observed", "t_ns": 20},
            {"seq": 3, "event": "run_ended", "t_ns": 1_000_000_000},
        ],
        "measurements": [{
            "agent_id": "A1", "session_id": "S1", "cycle": 1, "block": 1,
            "block_id": "prose", "category": "prose", "stage": "prose",
            "turn": 1, "kind": "productive", "status": "ok",
            "prompt_tokens": 10, "completion_tokens": 20, "wall_ms": 100.0,
            "ttft_ms": 10.0, "useful_turn": False,
            "quality_verified": False, "excluded_from_aggregates": False,
            "terminal_status": "stop",
        }],
        "sessions": [{"agent_id": "A1", "session_id": "S1",
                      "compactions": [{"turn": 2}, {"turn": 3}]}],
        "fairness": {
            "productive_turns": 1, "compaction_turns": 0,
            "useful_completions_total": 0,
            "productive_completion_tokens": 20,
            "useful_completions_per_s": 0.0,
            "energy_j": 42.5,
            "denominators": {"unknown_turns_count": 0,
                             "wall_s": 1.0, "n_admitted": 1},
        },
    }
    out = b4_report.build_csv_sidecars(doc)
    rows = list(csv.DictReader(io.StringIO(out["rollups.csv"])))
    overall = [r for r in rows if r["scope"] == "overall"][0]
    assert overall["ok_turns"] == "1"
    assert overall["errors"] == "0"
    assert overall["unknown_turns"] == "0"
    assert overall["compactions"] == "2"
    assert overall["refusal_events"] == "1"
    assert overall["cancellation_events"] == "1"
    assert overall["energy_j"] == "42.5"
    assert overall["useful_rate"] == "0"

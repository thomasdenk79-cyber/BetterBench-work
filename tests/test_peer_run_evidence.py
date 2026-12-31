"""Nachtrag 19: peer-run evidence completeness (telemetry/fairness/HTML/MD)."""
from __future__ import annotations

import hashlib
import json

import pytest

from betterbench import peer_load


def _sb_metrics_mock(server, **extra):
    kw = dict(
        ttft_ms=1.0, itl_ms=1.0, tokens=4, max_ctx=4096,
        kv_used_tokens=120, kv_capacity_tokens=200,
        kv_refused={"admit": 1, "grow": 2}, preempted=1, preemptions=3,
        expert_total=64, expert_resident_bytes=3 * 1024 * 1024,
        expert_lookups={"vram": 10, "ram": 5}, expert_slots=8,
        vram_parts={"experts": 1048576, "kv": 2097152, "other": 524288},
        context_limited=True, elastic_kv_ceiling=200, health_200=True)
    kw.update(extra)
    return server(**kw)


def _write_json(path, obj):
    path.write_text(json.dumps(obj))
    return path


def _run_dirs(home):
    root = home / "results"
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def test_peer_run_writes_telemetry_fairness_html_md_in_run_dir(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    targets = _write_json(tmp_path / "targets.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": ["GPU-A", "GPU-B"], "slots": 4, "queue_slots": 0,
        "weight": 1.0,
    }])
    meta = _write_json(tmp_path / "meta.json", {
        "max_running": 4, "max_queue": 0, "gpu_mode": "peer",
        "gpu_devices": "0,1",
        "gpu_inventory": [
            {"index": 0, "name": "RTX PRO 6000", "vram_used_mib": 21234.0,
             "vram_total_mib": 97887.0, "power_limit_w": 450.0},
            {"index": 1, "name": "RTX 3500 Ada", "vram_used_mib": 38.0,
             "vram_total_mib": 12282.0, "power_limit_w": None},
        ],
    })
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    main([
        "peer-run", "--targets", str(targets), "--peer-group", "hy41-tp2-v1",
        "--arm", "B1-test", "--pair-id", "pair-c2", "--client-count", "2",
        "--context", "1k", "--output-tokens", "4",
        "--requests-per-client", "2", "--server-meta", str(meta),
        "--binary-sha256", "a" * 64, "--pack-sha256", "b" * 64,
        "--comment", "repo:test branch:test commit:abc", "--no-update-check",
    ])
    runs = _run_dirs(home)
    assert len(runs) == 1
    d = runs[0]
    for name in ("report.json", "report.md", "report.html",
                 "provenance.json", "power-log-ref.json", "telemetry.jsonl"):
        assert (d / name).is_file(), name
    report = json.loads((d / "report.json").read_text())
    prov = json.loads((d / "provenance.json").read_text())
    assert peer_load.validate_peer_load(report) == []
    assert report["status"] == "complete"
    assert report["partial_reason"] is None
    assert report["summary"]["request_count"] == 4
    assert report["summary"]["error_count"] == 0

    # telemetry.jsonl: append-only, hash recomputed and referenced in
    # report.json + provenance.json.
    raw = (d / "telemetry.jsonl").read_bytes()
    art = report["telemetry"]["artifact"]
    assert art["file"] == "telemetry.jsonl"
    assert art["append_only"] is True
    assert art["sha256"] == hashlib.sha256(raw).hexdigest()
    assert art["bytes"] == len(raw)
    assert prov["telemetry"]["sha256"] == art["sha256"]
    assert prov["telemetry"]["bytes"] == len(raw)
    lines = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    assert lines and art["lines"] == len(lines)
    assert all("t_ns" in rec and "source" in rec and "clock_id" in rec
               for rec in lines)
    assert report["telemetry"]["samples"]
    assert report["telemetry"]["provider"]["endpoint_base"] == base.rsplit("/v1", 1)[0]

    # Fairness block: peer turns are projected but never verified; missing
    # quality verification keeps every turn unknown and Jain useful None.
    fair = report["fairness"]
    assert fair["source_schema"] == "peer-load/1"
    assert fair["useful_completions_total"] == 0
    assert fair["denominators"]["unknown_turns_count"] == 4
    assert fair["denominators"]["n_admitted"] == 2
    assert fair["fairness_index_useful_rate"] is None
    assert fair["fairness_index_useful_rate_reason"]
    prov_u = fair["provenance"]["usefulness"]
    assert prov_u["verified_source"] == "none"
    assert prov_u["quality_verified_counts"]["missing_key"] == 4
    assert prov_u["quality_verified_counts"]["true"] == 0
    for aid in ("peer-client-0", "peer-client-1"):
        pa = fair["per_agent"][aid]
        assert pa["unknown_turns"] == 2
        assert pa["useful_completions_total"] == 0
        assert "context_off_target missing" in pa["unknown_reasons"]

    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    assert "BetterBench peer-run report" in md
    assert "B1-test" in md and "pair-c2" in md
    assert "Fairness, useful completions und Energie" in md
    assert "Verified-Quelle (quality_verified)" in md
    assert "Fairness, useful completions und Energie" in html
    assert "Verified-Quelle (quality_verified)" in html
    assert art["sha256"] in md and art["sha256"] in html
    scope = report["telemetry"]["collector_scope"]
    assert scope["mode"] == "single_endpoint"
    assert scope["target_count"] == 1
    assert scope["target_id"] == "hy41-peer"
    assert scope["covered_target_ids"] == ["hy41-peer"]
    assert scope["uncovered_target_ids"] == []
    assert "collector_scope" in md and "collector_scope" in html
    # B4 per-GPU VRAM from server_meta/server_adapter, not power CSV/index.
    assert "GPU0" in md and "21,234" in md and "97,887" in md
    assert "GPU1" in md and "12,282" in md
    assert "21,234" in html and "97,887" in html and "12,282" in html
    # Standalone HTML: no external assets/scripts/styles.
    low = html.lower()
    assert "<link" not in low
    assert "<script" not in low
    assert "<img" not in low
    assert "src=\"http" not in low and "href=\"http" not in low
    assert prov["artifacts"]["report.html"]["sha256"] == hashlib.sha256(
        (d / "report.html").read_bytes()).hexdigest()


def test_peer_run_gate_abort_writes_no_report_artifact_set(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    targets = _write_json(tmp_path / "targets.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": ["GPU-A"], "slots": 4, "weight": 1.0,
    }])
    bad_meta = _write_json(tmp_path / "meta-bad.json", {"max_running": 1})
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    with pytest.raises(SystemExit) as exc:
        main([
            "peer-run", "--targets", str(targets), "--arm", "B-probe",
            "--pair-id", "pair-c2", "--client-count", "2",
            "--context", "1k", "--output-tokens", "4",
            "--requests-per-client", "1", "--server-meta", str(bad_meta),
            "--no-update-check",
        ])
    assert "config gate" in str(exc.value)
    assert "max_running=1" in str(exc.value)
    # Gate fails closed before run-dir allocation/contact: no report bundle.
    assert _run_dirs(home) == []
    assert not home.exists() or not any(
        p.name in ("report.json", "report.html", "report.md",
                   "telemetry.jsonl", "provenance.json")
        for p in home.rglob("*"))
    # --out path likewise leaves no success artifact behind.
    out = tmp_path / "peer.json"
    with pytest.raises(SystemExit) as exc2:
        main([
            "peer-run", "--targets", str(targets), "--arm", "B-probe",
            "--pair-id", "pair-c2", "--client-count", "2",
            "--context", "1k", "--output-tokens", "4",
            "--requests-per-client", "1", "--server-meta", str(bad_meta),
            "--out", str(out), "--no-update-check",
        ])
    assert "config gate" in str(exc2.value)
    assert not out.exists()
    assert not out.with_suffix(".html").exists()
    assert not out.with_suffix(".telemetry.jsonl").exists()


def test_peer_run_partial_writes_full_artifacts_with_partial_reason(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    targets = _write_json(tmp_path / "targets.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": ["GPU-A"], "slots": 4, "weight": 1.0,
    }])
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    with pytest.raises(SystemExit) as exc:
        main([
            "peer-run", "--targets", str(targets), "--peer-group", " ",
            "--arm", "B-partial", "--pair-id", "pair-c1",
            "--client-count", "1", "--context", "1k",
            "--output-tokens", "4", "--requests-per-client", "1",
            "--no-update-check",
        ])
    assert "peer_group must be a non-empty string" in str(exc.value)
    runs = _run_dirs(home)
    assert len(runs) == 1
    d = runs[0]
    for name in ("report.json", "report.md", "report.html",
                 "provenance.json", "telemetry.jsonl"):
        assert (d / name).is_file(), name
    report = json.loads((d / "report.json").read_text())
    prov = json.loads((d / "provenance.json").read_text())
    assert report["status"] == "partial"
    assert report["partial_reason"] == "peer_group must be a non-empty string"
    raw = (d / "telemetry.jsonl").read_bytes()
    art = report["telemetry"]["artifact"]
    assert art["sha256"] == hashlib.sha256(raw).hexdigest()
    assert prov["telemetry"]["sha256"] == art["sha256"]
    assert report["fairness"]["provenance"]["usefulness"]["verified_source"] == "none"
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    assert "PARTIAL REPORT" in md and "PARTIAL REPORT" in html
    assert report["partial_reason"] in md and report["partial_reason"] in html
    assert "Fairness, useful completions und Energie" in md
    assert "Fairness, useful completions und Energie" in html
    assert "Server GPU / VRAM" in md and "not supplied" in md
    low = html.lower()
    assert "<link" not in low and "<script" not in low
    assert "src=\"http" not in low and "href=\"http" not in low

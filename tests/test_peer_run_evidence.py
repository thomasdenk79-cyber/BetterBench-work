"""Nachtrag 19: peer-run evidence completeness (telemetry/fairness/HTML/MD)."""
from __future__ import annotations

import hashlib
import json
import sys
import time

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


GPU0 = "GPU-780d3589-9811-40ec-db66-93a9146697f3"
GPU1 = "GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b"


def _sidecar_smi_stub(tmp_path, *, sleep_s: float | None = None):
    script = tmp_path / "nvidia-smi"
    body = [
        "#!" + sys.executable,
        "import os, sys, time",
        f"sleep_s = {sleep_s!r} if {sleep_s!r} is not None else float(os.environ.get('FAKE_SMI_SLEEP', '0') or 0)",
        "if sleep_s:",
        "    time.sleep(sleep_s)",
        "print('0, %s, 98, 2872, 112.99, 53.56, 96006')" % GPU0,
        "print('1, %s, 0, 210, 7.19, 44.55, 38')" % GPU1,
    ]
    script.write_text("\n".join(body) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def _sidecar_csv_with_cover(tmp_path, *, sleep_s: float | None = None,
                            gap_cover: bool = False):
    """Produce a real sidecar CSV whose wall timestamps cover the actual
    peer-run window that follows immediately afterwards."""
    from betterbench import power_sidecar
    stub = _sidecar_smi_stub(tmp_path, sleep_s=sleep_s)
    now = time.time()
    counter = {"n": 0}

    def wall_clock():
        n = counter["n"]
        counter["n"] += 1
        if gap_cover:
            # Second sample gets a future +0.5s wall stamp; with sleep_s=0.7
            # the sidecar gap interval surrounds the peer-run window that
            # starts right after the sidecar returns.
            return time.time() + (0.5 if n >= 1 else 0.0)
        return now + n * 60.0

    out = tmp_path / "power-sidecar.csv"
    summary = power_sidecar.run_sidecar(
        uuids=[GPU0, GPU1], out=out, interval=0.05, duration=0.01,
        nvidia_smi=str(stub), wall_clock=wall_clock)
    return out, summary


def _peer_meta(tmp_path, *, with_vram: bool = True):
    meta = {"max_running": 4, "max_queue": 0, "gpu_mode": "peer",
            "gpu_devices": "0,1"}
    if with_vram:
        meta["gpu_inventory"] = [
            {"index": 0, "name": "RTX PRO 6000", "uuid": GPU0,
             "vram_used_mib": 96006.0, "vram_total_mib": 97887.0,
             "power_limit_w": 450.0},
            {"index": 1, "name": "RTX 3500 Ada", "uuid": GPU1,
             "vram_used_mib": 38.0, "vram_total_mib": 12282.0,
             "power_limit_w": None},
        ]
    return _write_json(tmp_path / f"meta-{with_vram}.json", meta)


def test_peer_run_sidecar_to_report_e2e_energy_power_vram_scope(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    targets = _write_json(tmp_path / "targets.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": [GPU0, GPU1], "slots": 4, "queue_slots": 0,
        "weight": 1.0,
    }])
    meta = _peer_meta(tmp_path, with_vram=True)
    csv_path, sidecar_summary = _sidecar_csv_with_cover(tmp_path)
    assert sidecar_summary["samples"] >= 2
    assert sidecar_summary["gaps"] == 0
    text = csv_path.read_text(encoding="utf-8")
    assert "INVALID_POWER_GAP" not in text
    assert GPU0 in text and GPU1 in text
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    main([
        "peer-run", "--targets", str(targets), "--peer-group", "hy41-tp2-v1",
        "--arm", "B-e2e", "--pair-id", "pair-e2e", "--client-count", "2",
        "--context", "1k", "--output-tokens", "4",
        "--requests-per-client", "1", "--server-meta", str(meta),
        "--power-log", str(csv_path),
        "--comment", "repo:test branch:test commit:e2e",
        "--no-update-check",
    ])
    runs = _run_dirs(home)
    assert len(runs) == 1
    d = runs[0]
    report = json.loads((d / "report.json").read_text())
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()

    # Sidecar CSV -> --power-log -> parser series per UUID.
    series = report["power_series"]
    assert series["available"] is True
    assert series["gpu_count"] == 2
    assert set(series["gpus"]) == {GPU0, GPU1}
    assert series["rows_skipped"] == 0
    assert series["invalid_power_gap_count"] == 0
    assert series["duplicate_rows"] == 0
    assert series["gpus"][GPU0]["mean_w"] == pytest.approx(112.99)
    assert series["gpus"][GPU1]["mean_w"] == pytest.approx(7.19)
    assert series["gpus"][GPU0]["missing_samples"] == 0
    assert series["gpus"][GPU1]["missing_samples"] == 0
    assert series["source_sha256"] == hashlib.sha256(
        csv_path.read_bytes()).hexdigest()

    # Report contains per-GPU energy by trapezoid over the peer_run window;
    # constant stub watts => hand calculation P * (end - start).
    phase = report["power_energy"]["phases"]["peer_run"]
    dur = phase["end"] - phase["start"]
    assert dur > 0
    assert phase["per_gpu"][GPU0]["energy_j"] == pytest.approx(
        112.99 * dur, rel=2e-2)
    assert phase["per_gpu"][GPU1]["energy_j"] == pytest.approx(
        7.19 * dur, rel=2e-2)
    assert phase["energy_j"] == pytest.approx(
        (112.99 + 7.19) * dur, rel=2e-2)
    assert phase["covered_s"] == pytest.approx(dur, rel=1e-3)
    assert phase["coverage_fraction"] == pytest.approx(1.0, abs=1e-3)
    assert phase["gap_detected"] is False
    assert phase["all_gpus_covered"] is True
    assert phase["gpus_missing"] == []

    # B4 VRAM used/total + power limit from server_meta (not CSV/targets).
    assert "Server GPU / VRAM" in md and "Server GPU / VRAM" in html
    for needle in ("RTX PRO 6000", "RTX 3500 Ada", "96,006", "97,887",
                   "12,282", "450"):
        assert needle in md, needle
        assert needle in html, needle
    assert "GPU1" in md and "not supplied" in md  # Ada power.limit=[N/A]
    assert "Power / Energie" in md and "Power / Energie" in html
    assert GPU0 in md and GPU1 in md and GPU0 in html and GPU1 in html

    # collector_scope still honest for the single endpoint.
    scope = report["telemetry"]["collector_scope"]
    assert scope["mode"] == "single_endpoint"
    assert scope["target_count"] == 1
    assert scope["covered_target_ids"] == ["hy41-peer"]
    assert scope["uncovered_target_ids"] == []
    assert "collector_scope" in md and "collector_scope" in html

    # Second run with meta lacking VRAM fields -> explicit not supplied,
    # never invented from the CSV memory.used column.
    home2 = tmp_path / "bb-novram"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home2))
    main([
        "peer-run", "--targets", str(targets), "--peer-group", "hy41-tp2-v1",
        "--arm", "B-e2e-novram", "--pair-id", "pair-e2e-novram",
        "--client-count", "2", "--context", "1k", "--output-tokens", "4",
        "--requests-per-client", "1",
        "--server-meta", str(_peer_meta(tmp_path, with_vram=False)),
        "--power-log", str(csv_path),
        "--comment", "repo:test branch:test commit:e2e-novram",
        "--no-update-check",
    ])
    d2 = _run_dirs(home2)[0]
    md2 = (d2 / "report.md").read_text()
    html2 = (d2 / "report.html").read_text()
    assert "Server GPU / VRAM" in md2 and "Server GPU / VRAM" in html2
    assert "GPU0" in md2 and "not supplied" in md2
    assert "Fehlende Metadaten bleiben `not supplied`" in md2
    assert "GPU-VRAM belegt / gesamt" in md2
    assert "Feld fehlt in server_meta/server_adapter" in md2
    assert "Fehlende Metadaten bleiben" in html2 and "not supplied" in html2
    assert "96,006" not in md2 and "97,887" not in md2
    assert "96,006" not in html2 and "97,887" not in html2


def test_peer_run_missing_power_log_flag_fails_closed(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    targets = _write_json(tmp_path / "targets.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": [GPU0], "slots": 4, "weight": 1.0,
    }])
    home = tmp_path / "bb-missing-power"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    missing_csv = tmp_path / "does-not-exist.csv"
    with pytest.raises(SystemExit) as exc:
        main([
            "peer-run", "--targets", str(targets), "--arm", "B-miss",
            "--pair-id", "pair-miss", "--client-count", "1",
            "--context", "1k", "--output-tokens", "4",
            "--requests-per-client", "1",
            "--power-log", str(missing_csv),
            "--comment", "repo:test branch:test commit:miss",
            "--no-update-check",
        ])
    assert "--power-log" in str(exc.value)
    assert "unreadable" in str(exc.value)
    # No silent success / no run-dir artifact set on the fail-closed path.
    assert _run_dirs(home) == []


def test_peer_run_sidecar_gap_report_is_honest_about_coverage(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    targets = _write_json(tmp_path / "targets.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": [GPU0, GPU1], "slots": 4, "weight": 1.0,
    }])
    # Real sidecar with a slow stub => INVALID_POWER_GAP marker line.
    csv_path, summary = _sidecar_csv_with_cover(tmp_path, sleep_s=0.7,
                                                gap_cover=True)
    assert summary["gaps"] >= 1
    text = csv_path.read_text(encoding="utf-8")
    assert "INVALID_POWER_GAP" in text
    home = tmp_path / "bb-gap"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    main([
        "peer-run", "--targets", str(targets), "--arm", "B-gap",
        "--pair-id", "pair-gap", "--client-count", "1",
        "--context", "1k", "--output-tokens", "4",
        "--requests-per-client", "1",
        "--server-meta", str(_peer_meta(tmp_path, with_vram=True)),
        "--power-log", str(csv_path),
        "--comment", "repo:test branch:test commit:gap",
        "--no-update-check",
    ])
    d = _run_dirs(home)[0]
    report = json.loads((d / "report.json").read_text())
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    series = report["power_series"]
    assert series["available"] is True
    assert series["rows_skipped"] >= 1
    assert series["invalid_power_gap_count"] >= 1
    assert series["power_gaps"]
    phase = report["power_energy"]["phases"]["peer_run"]
    assert phase["gap_detected"] is True
    assert phase["gap_s"] > 0
    assert phase["coverage_fraction"] < 1.0
    assert phase["gap_coverage_note"]
    assert "invalid_power_gap_count=1" in md
    assert "gap_detected" in md and "| True |" in md
    assert "gap_detected" in html and "True" in html
    assert "coverage_fraction" in md and "coverage_fraction" in html
    assert "| 0.0000 |" in md


def test_peer_run_collector_scope_uncovered_warning_in_all_artifacts(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _sb_metrics_mock(server)
    # Both spellings hit the same loopback mock; endpoints differ, so the
    # targets[0]-only collector leaves the second target uncovered.
    targets = _write_json(tmp_path / "targets-uncovered.json", [{
        "id": "hy41-peer", "endpoint": base, "model": "mock",
        "gpu_uuids": ["GPU-A"], "slots": 4, "weight": 1.0,
    }, {
        "id": "hy41-second", "endpoint": base + "/", "model": "mock",
        "gpu_uuids": ["GPU-B"], "slots": 4, "weight": 1.0,
    }])
    home = tmp_path / "bb-uncovered"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    main([
        "peer-run", "--targets", str(targets), "--peer-group", "hy41-tp2-v1",
        "--arm", "B-uncovered", "--pair-id", "pair-uncovered",
        "--client-count", "1", "--context", "1k", "--output-tokens", "4",
        "--requests-per-client", "1",
        "--comment", "repo:test branch:test commit:uncovered",
        "--no-update-check",
    ])
    d = _run_dirs(home)[0]
    report = json.loads((d / "report.json").read_text())
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    scope = report["telemetry"]["collector_scope"]
    assert scope["mode"] == "single_endpoint"
    assert scope["target_id"] == "hy41-peer"
    assert scope["target_count"] == 2
    assert scope["covered_target_ids"] == ["hy41-peer"]
    assert scope["uncovered_target_ids"] == ["hy41-second"]
    assert "hy41-second" in (scope["warning"] or "")
    assert "not polled" in (scope["warning"] or "")
    for artifact in (md, html):
        assert "collector_scope" in artifact
        assert "hy41-second" in artifact
        assert "uncovered" in artifact
        assert "not polled" in artifact
        assert "targets[0]-only collector" in artifact

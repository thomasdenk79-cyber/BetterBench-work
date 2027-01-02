"""Adversarial hardening regressions: sidecar fail-closed, gap algebra,
clock-domain honesty, power-attach atomicity and one normalized report model."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from betterbench import b4_report, cli, fairness, html_report, power, power_sidecar
from betterbench.report import render_markdown

ROOT = Path(__file__).resolve().parents[1]


def _smi(path: Path, body: str) -> Path:
    script = path / "nvidia-smi-adv"
    script.write_text("#!" + sys.executable + "\n" + body, encoding="utf-8")
    script.chmod(0o755)
    return script


def _csv(start: float, seconds: int = 8, *, gpus=("GPU-A", "GPU-B"),
         watts: dict | None = None) -> str:
    watts = watts or {}
    lines = []
    for i in range(seconds):
        ts = datetime.fromtimestamp(start + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z")
        for j, uuid in enumerate(gpus):
            w = watts.get(uuid, 400.0)
            lines.append(f"{ts}, {j}, {uuid}, 95, 1800, {w}, 60, 9000")
    return "\n".join(lines) + "\n"


def _doc() -> dict:
    run = {
        "model": "m-adv", "endpoint": "http://127.0.0.1:18088/v1",
        "duration_s": 8.0, "cx": 1, "admitted_agents": ["A1"],
        "corpus_hash": "a" * 64, "clock_id": "monotonic_ns:seam",
        "wall_origin_monotonic_s": 50.0, "wall_start": 1.0, "wall_end": 9.0,
        "wall_offset_s": 1000.0,
    }
    measurement = {
        "agent_id": "A1", "session_id": "S-A1", "replicate": 1,
        "category": "prose", "stage": "prose", "kind": "productive",
        "turn_kind": "productive", "turn": 1, "cycle": 1, "block": 1,
        "block_id": "prose", "generation": 0, "spec_mode": "default",
        "prompt_tokens": 10, "completion_tokens": 20, "wall_ms": 1000.0,
        "ttft_ms": 100.0, "start_monotonic_ms": 1001.0,
        "end_monotonic_ms": 2002.0,
        "finish_reason": "stop", "terminal_status": "stop",
        "context_off_target": False, "postflight_headroom_ok": True,
        "status": "ok", "client_count": 1, "quality_verified": True,
        "quality_verified_source": "captured_model_text",
        "quality_reason": None, "useful_turn": True,
        "excluded_from_aggregates": False,
    }
    return {
        "schema": "smart-run/1", "status": "complete", "run": run,
        "events": [
            {"seq": 0, "event": "run_started", "t_ns": 0,
             "clock_id": "monotonic_ns:seam"},
            {"seq": 1, "event": "session_admitted", "agent_id": "A1",
             "t_ns": 1_000_000_000, "clock_id": "monotonic_ns:seam"},
            {"seq": 2, "event": "session_ended", "agent_id": "A1",
             "t_ns": 8_000_000_000, "clock_id": "monotonic_ns:seam"},
            {"seq": 3, "event": "run_ended", "t_ns": 8_000_000_000,
             "clock_id": "monotonic_ns:seam"},
        ],
        "measurements": [measurement], "sessions": [],
        "power_energy": {
            "total": {"start": 1000.0, "end": 1008.0,
                      "tokens": None, "token_basis": None},
            "stages": {"prose": {"start": 1000.0, "end": 1008.0,
                                 "tokens": None, "token_basis": None}},
        },
    }


# --- 1. Power sidecar fail-closed and signal safety ------------------------ #

@pytest.mark.parametrize("field,value", [
    ("power.draw", "-400.0"),
    ("utilization.gpu", "-1"),
    ("clocks.sm", "-1800"),
    ("temperature.gpu", "-60"),
    ("memory.used", "-9000"),
    ("index", "-1"),
    ("power.draw", "nan"),
    ("power.draw", "inf"),
])
def test_sidecar_rejects_negative_and_nonfinite_fields(tmp_path, field, value):
    fields = ["index", "uuid", "utilization.gpu", "clocks.sm", "power.draw",
              "temperature.gpu", "memory.used"]
    row = {"index": "0", "uuid": "GPU-A", "utilization.gpu": "95",
           "clocks.sm": "1800", "power.draw": "400.0",
           "temperature.gpu": "60", "memory.used": "9000"}
    row[field] = value
    stub = _smi(tmp_path, f"print({','.join(repr(row[f]) for f in fields)!r})\n"
                "print('\\n'.join([]))\n"
                "print(','.join(['0', 'GPU-A', '95', '1800', '400.0', '60', '9000']))\n")
    out = tmp_path / "neg.csv"
    with pytest.raises(power_sidecar.SidecarError):
        power_sidecar.run_sidecar(
            uuids=["GPU-A"], out=out, duration=0.05,
            nvidia_smi=str(stub), query_timeout=0.2, max_retries=0)
    assert not out.exists()
    assert not out.with_name("neg.csv.tmp").exists()
    assert not list(out.parent.glob(f".{out.name}.*.tmp"))


def test_sidecar_signal_stop_is_lock_free_and_main_uses_it(monkeypatch):
    stop = power_sidecar._SignalStop()
    assert not stop.is_set()
    t = threading.Thread(target=lambda: stop.wait(5.0))
    t.start()
    time.sleep(0.02)
    stop.set()  # must never block on a threading.Event condition lock
    t.join(timeout=1.0)
    assert not t.is_alive()
    assert stop.is_set()
    assert stop.wait(0.1) is True

    captured = {}
    def fake_run_sidecar(**kwargs):
        captured["stop"] = kwargs.get("stop_event")
        return {"out": kwargs["out"], "samples": 0, "uuids": ["GPU-A"],
                "gaps": 0, "failed_queries": 0, "stop_reason": "signal"}
    monkeypatch.setattr(power_sidecar, "run_sidecar", fake_run_sidecar)
    assert power_sidecar.main(["--uuids", "GPU-A", "--out", "unused.csv"]) == 0
    assert isinstance(captured["stop"], power_sidecar._SignalStop)


def test_sidecar_signal_during_write_finishes_cleanly(tmp_path):
    stub = _smi(tmp_path,
                "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n")
    out = tmp_path / "sig-write.csv"
    script = tmp_path / "drive.py"
    script.write_text(
        "import signal, sys\n"
        "from betterbench import power_sidecar\n"
        "real_fsync = power_sidecar.os.fsync\n"
        "sent = [False]\n"
        "def fsync(fd):\n"
        "    if not sent[0]:\n"
        "        sent[0] = True\n"
        "        signal.raise_signal(signal.SIGTERM)\n"
        "    return real_fsync(fd)\n"
        "power_sidecar.os.fsync = fsync\n"
        "raise SystemExit(power_sidecar.main(sys.argv[1:]))\n",
        encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, str(script), "--uuids", "GPU-A", "--out", str(out),
         "--interval", "0.03", "--duration", "0.01", "--nvidia-smi", str(stub)],
        env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    assert "stop=signal" in proc.stdout
    assert out.is_file()
    assert not out.with_name("sig-write.csv.tmp").exists()
    assert not list(out.parent.glob(f".{out.name}.*.tmp"))
    series = power.parse_power_csv(out.read_text(encoding="utf-8"))
    assert series["available"] is True
    assert set(series["gpus"]) == {"GPU-A"}


def test_sidecar_unique_tmp_and_immutable_output_under_race(tmp_path):
    stub = _smi(tmp_path,
                "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n")
    out = tmp_path / "race.csv"
    foreign_tmp = out.with_name(out.name + ".tmp")
    foreign_tmp.write_text("sentinel", encoding="utf-8")
    # A stale staging file from the same pid under another nonce must not be
    # clobbered: the staging name is unique per (pid, nonce).
    stale_stage = out.with_name(f".{out.name}.{os.getpid()}.deadbeef.tmp")
    stale_stage.write_text("stale-sentinel", encoding="utf-8")
    summary = power_sidecar.run_sidecar(
        uuids=["GPU-A"], out=out, duration=0.02, nvidia_smi=str(stub))
    assert summary["samples"] >= 1
    assert foreign_tmp.read_text(encoding="utf-8") == "sentinel"
    assert stale_stage.read_text(encoding="utf-8") == "stale-sentinel"
    assert not [p for p in tmp_path.glob(f".{out.name}.{os.getpid()}.*.tmp")
                if p != stale_stage]
    assert not out.with_name("race.csv." + str(os.getpid()) + ".tmp").exists()
    stale_stage.unlink()
    with pytest.raises(power_sidecar.SidecarError):
        power_sidecar.run_sidecar(
            uuids=["GPU-A"], out=out, duration=0.02, nvidia_smi=str(stub))
    # Dangling symlink at out must not be overwritten by rename.
    dangling = tmp_path / "dangling.csv"
    dangling.symlink_to(tmp_path / "does-not-exist.csv")
    with pytest.raises(power_sidecar.SidecarError):
        power_sidecar.run_sidecar(
            uuids=["GPU-A"], out=dangling, duration=0.02, nvidia_smi=str(stub))
    assert dangling.is_symlink()

    shared = tmp_path / "shared.csv"
    results = []
    def worker():
        try:
            results.append(power_sidecar.run_sidecar(
                uuids=["GPU-A"], out=shared, duration=0.02,
                nvidia_smi=str(stub)))
        except power_sidecar.SidecarError:
            results.append(None)
    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert sum(r is not None for r in results) == 1
    assert power.parse_power_csv(shared.read_text(encoding="utf-8"))["available"]


@pytest.mark.parametrize("kwargs", [
    {"query_timeout": 0.0}, {"query_timeout": -1.0},
    {"query_timeout": float("nan")}, {"query_timeout": float("inf")},
    {"query_timeout": 1e9}, {"max_retries": -1}, {"max_retries": True},
    {"max_retries": 10 ** 6},
])
def test_sidecar_bounds_query_timeout_and_max_retries(tmp_path, kwargs):
    stub = _smi(tmp_path,
                "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n")
    out = tmp_path / "bounds.csv"
    with pytest.raises(power_sidecar.SidecarError):
        power_sidecar.run_sidecar(
            uuids=["GPU-A"], out=out, duration=0.02,
            nvidia_smi=str(stub), **kwargs)
    assert not out.exists()


def test_sidecar_gap_marker_covers_time_until_next_sample(tmp_path, monkeypatch):
    counter = tmp_path / "count"
    monkeypatch.setenv("FAKE_COUNT", str(counter))
    stub = _smi(tmp_path,
                "import os\n"
                "from pathlib import Path\n"
                "c = Path(os.environ['FAKE_COUNT'])\n"
                "n = int(c.read_text()) if c.exists() else 0\n"
                "c.write_text(str(n + 1))\n"
                "if 1 <= n <= 2:\n"
                "    import time; time.sleep(1)\n"
                "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n")
    out = tmp_path / "gap-close.csv"
    power_sidecar.run_sidecar(
        uuids=["GPU-A"], out=out, interval=0.05, duration=0.25,
        nvidia_smi=str(stub), query_timeout=0.03, max_retries=1)
    text = out.read_text(encoding="utf-8")
    series = power.parse_power_csv(text)
    assert series["invalid_power_gap_count"] >= 1
    gaps = power._gap_intervals(series)
    assert gaps
    # Gaps must cover the full outage between the last good sample and the
    # next good sample, not stop early at the failed query timestamp.
    sample_ts = sorted(t for g in series["gpus"].values()
                       for s in g["samples"]
                       for t in (g["t0_epoch_s"] + s["t_rel_s"],))
    outage = (series["t0_epoch_s"] + 0.05, series["t0_epoch_s"] + 0.25)
    merged = power._merged_intervals(gaps)
    covered = sum(max(0.0, min(outage[1], b) - max(outage[0], a))
                  for a, b in merged)
    assert covered >= 0.12


# --- 2. Energy gap interval algebra --------------------------------------- #

def test_energy_overlapping_nested_and_touching_gaps_no_double_count():
    base = (
        "2026-01-01T00:00:00Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:01Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:03Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:04Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:05Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:06Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
    )
    series = power.parse_power_csv(base)
    t0 = series["t0_epoch_s"]
    series["power_gaps"] = [
        {"t_epoch_s": t0 + 3, "gap_s": 2.0},      # [1, 3]
        {"t_epoch_s": t0 + 4, "gap_s": 2.0},      # [2, 4] overlapping
        {"t_epoch_s": t0 + 3.5, "gap_s": 0.25},   # nested
    ]
    win = power.energy_windows(series, {
        "full": {"start": t0, "end": t0 + 6, "tokens": 3}})["full"]
    # Union of gaps is [1, 4] = 3 s; remaining measured 3 s * 200 W = 600 J.
    assert win["gap_s"] == pytest.approx(3.0, abs=1e-6)
    assert win["energy_j"] == pytest.approx(600.0, abs=1e-6)
    assert win["coverage_fraction"] == pytest.approx(0.5, abs=1e-6)

    # Touching gaps [1,3] + [3,5] must also union to 4 s.
    series["power_gaps"] = [
        {"t_epoch_s": t0 + 3, "gap_s": 2.0},
        {"t_epoch_s": t0 + 5, "gap_s": 2.0},
    ]
    win2 = power.energy_windows(series, {
        "full": {"start": t0, "end": t0 + 6}})["full"]
    assert win2["gap_s"] == pytest.approx(4.0, abs=1e-6)
    assert win2["energy_j"] == pytest.approx(400.0, abs=1e-6)


def test_energy_window_fully_inside_gap_and_degenerate_windows():
    text = _csv(1000.0, 8, gpus=("GPU-A",))
    series = power.parse_power_csv(text)
    series["power_gaps"] = [{"t_epoch_s": 1004.0, "gap_s": 3.0}]  # [1, 4]
    win = power.energy_windows(series, {
        "inside": {"start": 1002.0, "end": 1003.0},
        "zero": {"start": 1002.0, "end": 1002.0},
        "negative": {"start": 1004.0, "end": 1001.0},
        "nan": {"start": float("nan"), "end": 1003.0},
        "outside": {"start": 2000.0, "end": 2002.0},
    })
    assert win["inside"]["energy_j"] is None
    assert win["inside"]["covered_s"] == 0.0
    assert "INVALID_POWER_GAP" in (win["inside"]["reason"] or "")
    for key in ("zero", "negative", "nan"):
        assert win[key]["energy_j"] is None
        assert win[key]["reason"]
    assert win["outside"]["energy_j"] is None
    assert win["outside"]["reason"] == "no power samples overlap window"


def test_energy_per_gpu_gap_overlap_is_local_and_gap_s_finite():
    # GPU-A stops at t0+3, GPU-B starts at t0+5; gap [1, 4] hits only GPU-A.
    text = (
        "2026-01-01T00:00:00Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:01Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:02Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:03Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
        "2026-01-01T00:00:05Z, 1, GPU-B, 95, 1800, 100.0, 60, 9000\n"
        "2026-01-01T00:00:06Z, 1, GPU-B, 95, 1800, 100.0, 60, 9000\n"
        "2026-01-01T00:00:07Z, 1, GPU-B, 95, 1800, 100.0, 60, 9000\n"
    )
    series = power.parse_power_csv(text)
    t0 = series["t0_epoch_s"]
    series["power_gaps"] = [{"t_epoch_s": t0 + 4, "gap_s": 3.0}]  # [1, 4]
    win = power.energy_windows(series, {
        "full": {"start": t0, "end": t0 + 7}})["full"]
    assert win["per_gpu"]["GPU-A"]["gap_s"] == pytest.approx(2.0)
    assert win["per_gpu"]["GPU-B"]["gap_s"] == pytest.approx(0.0)
    assert win["per_gpu"]["GPU-B"]["coverage_fraction"] == pytest.approx(
        2.0 / 7.0, abs=1e-6)

    bad_csv = text + "INVALID_POWER_GAP, 2026-01-01T00:00:04Z, gap_s=nan\n"
    bad_csv += "INVALID_POWER_GAP, 2026-01-01T00:00:05Z, gap_s=inf\n"
    parsed = power.parse_power_csv(bad_csv)
    assert parsed["invalid_power_gap_count"] == 2
    assert all(g["gap_s"] is None for g in parsed["power_gaps"])
    json.dumps(parsed, allow_nan=False)


def test_energy_per_useful_task_j_requires_verified_useful_completions():
    doc = _doc()
    doc["measurements"][0]["quality_verified"] = None
    doc["measurements"][0]["quality_verified_source"] = None
    doc["measurements"][0]["useful_turn"] = True  # stale/invalid flag
    fair = fairness.fairness_summary(doc, power_series=power.parse_power_csv(
        _csv(1000.0, 9)))
    assert fair["useful_completions_total"] == 0
    assert fair["energy_per_useful_task_j"] is None
    assert "no useful completions" in (fair["energy_reason"] or "")


# --- 3. Report one-normalized-model / null honesty ------------------------ #

def test_report_useful_completions_matches_fairness_not_stale_flag(tmp_path):
    doc = _doc()
    doc["run"]["model"] = None
    doc["run"]["endpoint"] = None
    m = doc["measurements"][0]
    m["quality_verified"] = None
    m["quality_verified_source"] = None
    m["useful_turn"] = True  # renderer must not use this private flag
    doc["power_series"] = power.parse_power_csv(_csv(1000.0, 9))
    path = tmp_path / "report.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    fair = fairness.fairness_summary(doc)
    assert fair["useful_completions_total"] == 0
    md = render_markdown(doc, detail="full", source_path=str(path))
    html = html_report.render_html(doc, detail="full", source_path=str(path))
    assert "not supplied (no verified useful turns" in md
    assert "not supplied (no verified useful turns" in html
    # One normalized model: trajectory tables and fairness agree (0 useful).
    assert "| prose | 1 | 1 | 0 | 0 |" in md
    assert "not supplied (no useful completions" in md


def test_effective_env_precedence_env_run_provenance():
    from betterbench.report import effective_env
    doc = {"env": {"model": "env-m", "revision": "env-rev"},
           "run": {"model": "run-m", "endpoint": "run-ep",
                   "corpus_hash": "c" * 64, "git_commit": "run-sha"},
           "git_commit": "doc-sha"}
    prov = {"model": "prov-m", "endpoint": "prov-ep",
            "corpus_hash": "p" * 64, "git_commit": "prov-sha"}
    env = effective_env(doc, prov)
    assert env["model"] == "env-m"
    assert env["revision"] == "env-rev"
    assert env["endpoint"] == "run-ep"
    assert env["corpus_hash"] == "c" * 64
    doc2 = {"run": {"model": "run-m"}}
    env2 = effective_env(doc2, prov)
    assert env2["model"] == "run-m"
    assert env2["endpoint"] == "prov-ep"
    assert env2["corpus_hash"] == "p" * 64
    assert env2["revision"] == "prov-sha"


# --- 4. power-attach provenance atomicity and idempotency ------------------ #

def test_power_attach_updates_existing_name_sidecar_and_is_idempotent(tmp_path):
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(_doc()), encoding="utf-8")
    sidecar = tmp_path / "report.json.provenance.json"
    sidecar.write_text(json.dumps({"model": "m-adv", "power_log_path": None}),
                       encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv(1000.0, 8), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    assert json.loads(sidecar.read_text(encoding="utf-8"))["power_log_path"] == str(csv)
    assert not (tmp_path / "report.provenance.json").exists()
    names = ("report.json", "report.json.provenance.json", "report.md",
             "report.html")
    snapshot = {name: (tmp_path / name).read_bytes() for name in names}
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    for name in names[1:]:
        assert (tmp_path / name).read_bytes() == snapshot[name]
    # Only wall-clock render timing metadata may differ between repeats.
    def _without_timing(raw: bytes) -> dict:
        doc = json.loads(raw)
        meta = doc.get("report_meta")
        if isinstance(meta, dict):
            meta.pop("render_ms", None)
            meta.pop("render_gif_ms", None)
        return doc
    assert _without_timing((tmp_path / "report.json").read_bytes()) == \
        _without_timing(snapshot["report.json"])


def test_power_attach_does_not_mutate_inputs_when_html_target_invalid(tmp_path):
    doc_path = tmp_path / "report.json"
    doc = _doc()
    doc_path.write_text(json.dumps(doc), encoding="utf-8")
    prov_path = doc_path.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps({"model": "m-adv",
                                     "power_log_path": None}), encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv(1000.0, 8), encoding="utf-8")
    bad_html = tmp_path / "broken.html"
    bad_html.mkdir()
    with pytest.raises((OSError, SystemExit)):
        cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
                  "--html-out", str(bad_html), "--no-update-check"])
    assert json.loads(doc_path.read_text(encoding="utf-8")) == doc
    assert json.loads(prov_path.read_text(encoding="utf-8"))["power_log_path"] is None


def test_sidecar_duration_stop_final_sample_bounded(tmp_path, monkeypatch):
    counter = tmp_path / "count-dur"
    monkeypatch.setenv("FAKE_COUNT", str(counter))
    stub = _smi(tmp_path,
                "import os, time\n"
                "from pathlib import Path\n"
                "c = Path(os.environ['FAKE_COUNT'])\n"
                "n = int(c.read_text()) if c.exists() else 0\n"
                "c.write_text(str(n + 1))\n"
                "if n == 2:\n"
                "    time.sleep(10)\n"
                "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n")
    out = tmp_path / "dur.csv"
    summary = power_sidecar.run_sidecar(
        uuids=["GPU-A"], out=out, interval=0.05, duration=0.06,
        nvidia_smi=str(stub), query_timeout=6.0, max_retries=2)
    assert summary["stop_reason"] == "duration"
    assert summary["samples"] == 2  # first + one poll; final timed out
    assert summary["failed_queries"] == 1
    assert summary["duration_s"] < 2.5  # no 3 x 6 s retry burn on stop
    assert "INVALID_POWER_GAP" in out.read_text(encoding="utf-8")


def test_saved_power_groups_never_maps_relative_wall_fields_without_origin():
    doc = _doc()
    doc["power_energy"] = {"total": {"start": None, "end": None,
                                     "tokens": None, "token_basis": None}}
    del doc["run"]["wall_origin_monotonic_s"]
    # wall_start/wall_end are recorder-relative; without an origin declaration
    # _saved_power_groups must not add wall_offset_s to them.
    groups = cli._saved_power_groups(doc)
    assert groups["total"]["start"] != 1001.0
    assert groups["total"]["end"] != 1009.0


def test_sidecar_staging_uses_pid_nonce_and_exclusive_link(tmp_path, monkeypatch):
    """Staging name is pid+nonce unique and publish uses exclusive os.link."""
    stub = _smi(tmp_path,
                "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n")
    out = tmp_path / "stage.csv"
    real_link = power_sidecar.os.link
    calls = []

    def spy(src, dst, *args, **kwargs):
        calls.append((Path(src), Path(dst)))
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(power_sidecar.os, "link", spy)
    summary = power_sidecar.run_sidecar(
        uuids=["GPU-A"], out=out, duration=0.02, nvidia_smi=str(stub))
    assert summary["samples"] >= 1
    assert len(calls) == 1
    src, dst = calls[0]
    assert dst == out
    pattern = rf"\.{re.escape(out.name)}\.{os.getpid()}\.[0-9a-f]{{8,}}\.tmp"
    assert re.fullmatch(pattern, src.name), src.name
    assert src.name != f"{out.name}.{os.getpid()}.tmp"
    assert not src.exists()
    assert power.parse_power_csv(out.read_text(encoding="utf-8"))["available"]

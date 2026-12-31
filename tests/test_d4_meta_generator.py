"""D4: fresh server-meta generator per Serve start (2 GPUs, CPU load, stale rejection)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from betterbench import b4_report
from betterbench.machine import concurrency_gate_issues
from betterbench.peer_load import render_peer_load_markdown

REPO = Path(__file__).resolve().parents[1]
GENERATOR = REPO / "tools" / "g2" / "emit_guest_server_meta.py"
GPU0 = "GPU-780d3589-9811-40ec-db66-93a9146697f3"
GPU1 = "GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b"


def _make_smi(tmp_path, *, missing_gpu1: bool = False):
    script = tmp_path / "nvidia-smi-stub"
    if missing_gpu1:
        gpu1 = ("1, NVIDIA RTX 3500 Ada Generation Laptop GPU, "
                f"{GPU1}, 00000000:09:00.0, 620.70.06, [N/A], [N/A], "
                "[N/A], [N/A], 1200, 1000, 0, 34")
    else:
        gpu1 = ("1, NVIDIA RTX 3500 Ada Generation Laptop GPU, "
                f"{GPU1}, 00000000:09:00.0, 620.70.06, [N/A], [N/A], "
                "38, 12282, 1200, 1000, 0, 34")
    body = "\n".join([
        "#!" + sys.executable,
        "import sys",
        "if any('--query-gpu=' in a for a in sys.argv):",
        "    print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, "
        f"{GPU0}, 00000000:08:00.0, 620.70.06, 450.0, 212.0, "
        "21234, 97887, 1800, 10501, 95, 58')",
        "    print(" + repr(gpu1) + ")",
        "else:",
        "    print('CUDA Version: 13.5')",
    ]) + "\n"
    script.write_text(body, encoding="utf-8")
    script.chmod(0o755)
    return script


class _StatusServer:
    def __init__(self, payload: dict):
        self.payload = payload
        self.paths: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                outer.paths.append(self.path)
                if self.path.rstrip("/").endswith("/v1/status"):
                    body = json.dumps(outer.payload).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _fresh_status(serve_start: float, *, stale: bool = False,
                  omit_concurrency: bool = False,
                  omit_queue_limits: bool = False) -> dict:
    now = time.time()
    observed = now - 3600 if stale else now
    status = {
        "service": "basalt",
        "model": "mock",
        "loaded": True,
        "loading": False,
        "started": int(serve_start + 1),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                   time.gmtime(observed)),
        "context": {"native": 1048576, "max_positions": 1048576,
                    "elastic_kv_ceiling": 600000},
        "machine": {
            "at": int(observed),
            "gpu": {"name": "NVIDIA RTX PRO 6000",
                    "used_mib": 21234, "total_mib": 97887},
        },
    }
    if not omit_concurrency:
        status["concurrency"] = {
            "serving": 8, "requested": 8, "running": 0, "queued": 0,
            "preempted": 0, "preemptions": 0,
        }
    if not omit_queue_limits:
        status["queue_limits"] = {
            "max": 2, "timeout_s": None, "waiting": 0,
            "refused": {"full": 0, "timeout": 0},
        }
    return status


def _run_generator(tmp_path, status_server, *, serve_start: float | None,
                   smi: Path, out_name: str = "server-meta.json",
                   extra: list[str] | None = None):
    out = tmp_path / out_name
    tsv = tmp_path / (out_name + ".tsv")
    argv = [sys.executable, str(GENERATOR), "--out", str(out),
            "--meta-tsv", str(tsv), "--status-url", status_server.base + "/v1",
            "--nvidia-smi", str(smi)]
    if serve_start is not None:
        argv += ["--serve-start-ts",
                 time.strftime("%Y-%m-%dT%H:%M:%SZ",
                               time.gmtime(serve_start))]
    argv += extra or []
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    return proc, out, tsv


def test_d4_generator_fresh_2gpu_meta_cpu_load_and_ada_not_supplied(tmp_path):
    serve_start = time.time() - 30
    status = _StatusServer(_fresh_status(serve_start))
    try:
        proc, out, tsv = _run_generator(
            tmp_path, status, serve_start=serve_start,
            smi=_make_smi(tmp_path), extra=["--require-gpu-count", "2"])
    finally:
        status.close()
    assert proc.returncode == 0, proc.stderr
    assert out.is_file() and tsv.is_file()
    assert status.paths and status.paths[0].endswith("/v1/status")
    doc = json.loads(out.read_text())

    assert doc["meta_schema"] == "guest-server-meta/1"
    assert doc["source"] == "live" and doc["synthetic"] is False
    assert doc["max_running"] == 8
    assert doc["max_queue"] == 2
    assert doc["queue_limits"]["max"] == 2
    assert doc["v1_status"]["concurrency"]["serving"] == 8
    assert doc["v1_status"]["max_running_source"] == \
        "status.concurrency.serving (slot capacity)"
    assert doc["freshness"]["ok"] is True
    assert doc["serve_started_at"]
    assert concurrency_gate_issues(doc, 8) == []
    assert concurrency_gate_issues(doc, 9)

    inv = doc["gpu_inventory"]
    assert len(inv) == 2
    assert [g["uuid"] for g in inv] == [GPU0, GPU1]
    assert [g["vram_used_mib"] for g in inv] == [21234.0, 38.0]
    assert [g["vram_total_mib"] for g in inv] == [97887.0, 12282.0]
    assert doc["gpu_vram_used_mib"] == [21234.0, 38.0]
    assert doc["gpu_vram_total_mib"] == [97887.0, 12282.0]
    # Ada power.limit=[N/A] is null, never 0 or duplicated from GPU0.
    assert inv[0]["power_limit_w"] == 450.0
    assert inv[1]["power_limit_w"] is None
    assert doc["gpu_power_limit_w"] == [450.0, None]
    assert doc["gpu_power_limit_w"][1] != 0
    assert "GPU1=[N/A]" in doc["power_limit"]
    reason = doc["unavailable"]["gpu_inventory[1].power_limit_w"]
    assert "not supplied" in reason and "N/A" in reason and "never 0" in reason

    snap = doc["cpu_load_snapshot"]
    assert snap["loadavg_1m"] is not None
    assert snap["loadavg_5m"] is not None
    assert snap["loadavg_15m"] is not None
    assert "load average" in snap["unit"] and "runnable" in snap["unit"]
    assert snap["timestamp"] and snap["source"] == "live:os.getloadavg"
    assert "timestamp=" in doc["cpu_load"] and "unit=linux_loadavg" in doc["cpu_load"]

    # Consumer path 5d9d1c9 unchanged: peer/B4 report shows both VRAM pairs and
    # Ada lacks watt limit as not supplied with reason (no 0).
    peer_doc = {
        "schema": "peer-load/1", "run": {}, "summary": {}, "targets": [],
        "requests": [], "server_meta": doc, "server_adapter": doc,
    }
    md = render_peer_load_markdown(peer_doc)
    for needle in ("21,234", "97,887", "38", "12,282", "450",
                   "GPU-Wattlimit", "not supplied",
                   "Feld fehlt in server_meta/server_adapter"):
        assert needle in md, needle
    assert ("| GPU1 | NVIDIA RTX 3500 Ada Generation Laptop GPU | 38 | "
            "12,282 | not supplied |") in md
    assert "GPU0 0 / " not in md
    model = b4_report.build_run_b4({
        "schema": 4, "server_adapter": doc, "env": {"model": "m"},
        "config": {},
    })
    rows = {r["key"]: r for r in model["owner_fields"]}
    assert rows["gpu_vram"]["value"].startswith("GPU0 21,234 / 97,887 MiB")
    assert "GPU1 38 / 12,282 MiB" in rows["gpu_vram"]["value"]
    assert "not supplied" in rows["gpu_power_limit"]["value"]


def test_d4_generator_rejects_stale_source_before_serve_start(tmp_path):
    serve_start = time.time() - 30
    status = _StatusServer(_fresh_status(serve_start, stale=True))
    try:
        proc, out, tsv = _run_generator(
            tmp_path, status, serve_start=serve_start,
            smi=_make_smi(tmp_path))
    finally:
        status.close()
    assert proc.returncode != 0
    assert "stale source" in proc.stderr
    assert "older than serve start" in proc.stderr
    assert not out.exists() and not tsv.exists()

    # Live mode without --serve-start-ts is fail-closed as well.
    status = _StatusServer(_fresh_status(serve_start))
    try:
        proc2, out2, tsv2 = _run_generator(
            tmp_path, status, serve_start=None, smi=_make_smi(tmp_path),
            out_name="no-start.json")
    finally:
        status.close()
    assert proc2.returncode != 0
    assert "--serve-start-ts" in proc2.stderr
    assert not out2.exists() and not tsv2.exists()


def test_d4_generator_missing_source_fields_stay_not_supplied(tmp_path):
    serve_start = time.time() - 30
    status = _StatusServer(_fresh_status(
        serve_start, omit_concurrency=True, omit_queue_limits=True))
    try:
        proc, out, _ = _run_generator(
            tmp_path, status, serve_start=serve_start,
            smi=_make_smi(tmp_path, missing_gpu1=True),
            out_name="missing-fields.json")
    finally:
        status.close()
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(out.read_text())
    # Missing status gate fields are null/not supplied, never invented.
    assert doc["max_running"] is None
    assert "max_running" in doc["missing"]
    assert "not supplied" in doc["unavailable"]["max_running"]
    assert doc["max_queue"] is None and doc["queue_limits"] is None
    assert "not supplied" in doc["unavailable"]["max_queue"]
    assert "not supplied" in doc["unavailable"]["queue_limits"]
    # Missing GPU1 VRAM/total fields are null + per-field reason, no duplicate.
    inv = doc["gpu_inventory"]
    assert inv[1]["vram_used_mib"] is None
    assert inv[1]["vram_total_mib"] is None
    assert doc["gpu_vram_used_mib"] == [21234.0, None]
    assert doc["gpu_vram_total_mib"] == [97887.0, None]
    for key in ("gpu_inventory[1].vram_used_mib",
                "gpu_inventory[1].vram_total_mib",
                "gpu_inventory[1].power_limit_w"):
        assert key in doc["unavailable"]
        assert "not supplied" in doc["unavailable"][key]
    peer_md = render_peer_load_markdown({
        "schema": "peer-load/1", "run": {}, "summary": {}, "targets": [],
        "requests": [], "server_meta": doc, "server_adapter": doc,
    })
    assert "GPU1" in peer_md and "not supplied" in peer_md
    assert "GPU-VRAM belegt / gesamt" in peer_md
    assert "GPU1 0 /" not in peer_md

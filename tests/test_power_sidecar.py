"""B1 power sidecar: strict UUID 1-Hz producer for --power-log (no GPU)."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from betterbench import power, power_sidecar

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUEST_GPU0 = "GPU-780d3589-9811-40ec-db66-93a9146697f3"
GUEST_GPU1 = "GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b"


def _fake_smi(tmp_path):
    script = tmp_path / "nvidia-smi"
    script.write_text(
        "#!" + sys.executable + "\n"
        "import os, sys, time\n"
        "mode = os.environ.get('FAKE_SMI_MODE', 'ok')\n"
        "sleep_s = float(os.environ.get('FAKE_SMI_SLEEP', '0') or 0)\n"
        "if sleep_s:\n"
        "    time.sleep(sleep_s)\n"
        "if mode == 'missing_gpuA':\n"
        "    print('1, GPU-B, 10, 1200, 80.0, 55, 100')\n"
        "elif mode == 'extra_unknown':\n"
        "    print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n"
        "    print('1, GPU-B, 10, 1200, 80.0, 55, 100')\n"
        "    print('2, GPU-X, 0, 300, 5.0, 40, 10')\n"
        "elif mode == 'fail':\n"
        "    sys.stderr.write('NVML error: no devices\\n')\n"
        "    sys.exit(9)\n"
        "else:\n"
        "    print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n"
        "    print('1, GPU-B, 10, 1200, 80.0, 55, 100')\n",
        encoding="utf-8")
    script.chmod(0o755)
    return script


def _parse_rows(text):
    return [[c.strip() for c in line.split(",")]
            for line in text.splitlines() if line.strip()]


def test_sidecar_csv_parser_contract_and_energy_hand_calc(tmp_path):
    stub = _fake_smi(tmp_path)
    out = tmp_path / "gpu-power-A.csv"
    summary = power_sidecar.run_sidecar(
        uuids=["GPU-A", "GPU-B"], out=out, interval=0.05, duration=0.12,
        nvidia_smi=str(stub))
    assert summary["schema"] == "power-sidecar/1"
    assert summary["samples"] >= 2
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    rows = _parse_rows(text)
    # Headerless 8-column nvidia-smi format; no invented columns/header.
    assert rows
    assert "wall_time_utc" not in text
    assert all(len(row) == 8 for row in rows)
    assert {row[2] for row in rows} == {"GPU-A", "GPU-B"}
    assert all(row[0].endswith("Z") for row in rows)
    # Column 5 is power.draw per parser contract.
    by_uuid = {row[2]: float(row[5]) for row in rows}
    assert by_uuid == {"GPU-A": 400.0, "GPU-B": 80.0}

    series = power.parse_power_csv(text)
    assert series["available"] is True
    assert series["gpu_count"] == 2
    assert set(series["gpus"]) == {"GPU-A", "GPU-B"}
    assert series["rows_skipped"] == 0
    assert series["duplicate_rows"] == 0
    assert all(g["missing_samples"] == 0 for g in series["gpus"].values())
    assert series["gpus"]["GPU-A"]["mean_w"] == pytest.approx(400.0)
    assert series["gpus"]["GPU-B"]["mean_w"] == pytest.approx(80.0)

    # Hand calculation: 400 W + 80 W over the sampled span = 480 W * span.
    span = series["duration_s"]
    t0 = series["t0_epoch_s"]
    result = power.energy_windows(series, {
        "arm": {"start": t0, "end": t0 + span, "tokens": 10,
                "token_basis": "completion_tokens"}})
    arm = result["arm"]
    assert arm["per_gpu"]["GPU-A"]["energy_j"] == pytest.approx(
        400.0 * span, abs=1e-3)
    assert arm["per_gpu"]["GPU-B"]["energy_j"] == pytest.approx(
        80.0 * span, abs=1e-3)
    assert arm["energy_j"] == pytest.approx(480.0 * span, abs=1e-3)
    assert arm["energy_per_token_j"] == pytest.approx(
        480.0 * span / 10.0, abs=1e-3)
    assert arm["all_gpus_covered"] is True
    assert arm["gpus_missing"] == []


def test_sidecar_missing_uuid_is_hard_error_no_csv(tmp_path):
    stub = _fake_smi(tmp_path)
    out = tmp_path / "gpu-power-missing.csv"
    env = {**os.environ, "FAKE_SMI_MODE": "missing_gpuA"}
    proc = subprocess.run(
        [sys.executable, "-m", "betterbench.power_sidecar",
         "--uuids", "GPU-A", "GPU-B", "--out", str(out),
         "--duration", "0.1", "--nvidia-smi", str(stub)],
        capture_output=True, text=True, env=env, timeout=20)
    assert proc.returncode != 0
    assert "missing requested UUID" in proc.stderr
    assert "GPU-A" in proc.stderr
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def test_sidecar_unknown_uuid_and_nvidia_smi_error_are_hard(tmp_path):
    stub = _fake_smi(tmp_path)
    out = tmp_path / "gpu-power-unknown.csv"
    env = {**os.environ, "FAKE_SMI_MODE": "extra_unknown"}
    proc = subprocess.run(
        [sys.executable, "-m", "betterbench.power_sidecar",
         "--uuids", "GPU-A", "GPU-B", "--out", str(out),
         "--duration", "0.1", "--nvidia-smi", str(stub)],
        capture_output=True, text=True, env=env, timeout=20)
    assert proc.returncode != 0
    assert "not in --uuids" in proc.stderr and "GPU-X" in proc.stderr
    assert not out.exists()

    out2 = tmp_path / "gpu-power-fail.csv"
    env2 = {**os.environ, "FAKE_SMI_MODE": "fail"}
    proc2 = subprocess.run(
        [sys.executable, "-m", "betterbench.power_sidecar",
         "--uuids", "GPU-A", "GPU-B", "--out", str(out2),
         "--duration", "0.1", "--nvidia-smi", str(stub)],
        capture_output=True, text=True, env=env2, timeout=20)
    assert proc2.returncode != 0
    assert "nvidia-smi failed" in proc2.stderr
    assert not out2.exists()


def test_sidecar_marker_gap_no_zero_fill(tmp_path, monkeypatch):
    stub = _fake_smi(tmp_path)
    monkeypatch.setenv("FAKE_SMI_SLEEP", "0.7")
    out = tmp_path / "gpu-power-gap.csv"
    summary = power_sidecar.run_sidecar(
        uuids=["GPU-A", "GPU-B"], out=out, interval=0.05, duration=0.01,
        nvidia_smi=str(stub))
    assert summary["gaps"] >= 1
    text = out.read_text(encoding="utf-8")
    assert "INVALID_POWER_GAP" in text
    series = power.parse_power_csv(text)
    assert series["available"] is True
    assert series["rows_skipped"] >= 1
    assert set(series["gpus"]) == {"GPU-A", "GPU-B"}
    # No fabricated zero-watt rows were added.
    assert series["gpus"]["GPU-A"]["min_w"] == pytest.approx(400.0)
    assert series["gpus"]["GPU-B"]["min_w"] == pytest.approx(80.0)


def test_sidecar_sigterm_writes_final_line(tmp_path):
    stub = _fake_smi(tmp_path)
    out = tmp_path / "gpu-power-sigterm.csv"
    proc = subprocess.Popen(
        [sys.executable, "-m", "betterbench.power_sidecar",
         "--uuids", "GPU-A", "GPU-B", "--out", str(out),
         "--interval", "0.05", "--nvidia-smi", str(stub)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.25)
    proc.send_signal(signal.SIGTERM)
    stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, stderr
    assert "stop=signal" in stdout
    assert out.is_file()
    rows = _parse_rows(out.read_text(encoding="utf-8"))
    assert all(len(row) == 8 for row in rows)
    assert len(rows) >= 4  # >=2 samples * 2 UUIDs incl. final line
    series = power.parse_power_csv(out.read_text(encoding="utf-8"))
    assert series["available"] is True
    assert set(series["gpus"]) == {"GPU-A", "GPU-B"}


def test_sidecar_targets_derives_uuids_and_cli_subcommand(tmp_path):
    from betterbench.cli import main
    stub = _fake_smi(tmp_path)
    targets = tmp_path / "targets.json"
    targets.write_text('{"targets":[{"id":"t","gpu_uuids":["GPU-A","GPU-B"]}]}')
    out = tmp_path / "gpu-power-cli.csv"
    main(["power-sidecar", "--targets", str(targets), "--out", str(out),
          "--interval", "0.05", "--duration", "0.1",
          "--nvidia-smi", str(stub), "--no-update-check"])
    assert out.is_file()
    series = power.parse_power_csv(out.read_text(encoding="utf-8"))
    assert set(series["gpus"]) == {"GPU-A", "GPU-B"}
    assert series["available"] is True


def _guest_stub(tmp_path, *, missing: bool = False):
    script = tmp_path / "nvidia-smi-guest"
    body = [
        "#!" + sys.executable,
        "import sys",
        "if %r:" % missing,
        "    print('1, %s, 0, 210, 7.19, 44.55, 38')" % GUEST_GPU1,
        "else:",
        "    print('0, %s, 98, 2872, 112.99, 53.56, 96006')" % GUEST_GPU0,
        "    print('1, %s, 0, 210, 7.19, 44.55, 38')" % GUEST_GPU1,
    ]
    script.write_text("\n".join(body) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def _standalone_copy(tmp_path):
    dest = tmp_path / "DEST_DIR"
    dest.mkdir()
    target = dest / "power_sidecar.py"
    shutil.copyfile(ROOT / "betterbench" / "power_sidecar.py", target)
    return dest, target


def _standalone_env(tmp_path):
    # env -i-like: no PYTHONPATH, no wt-bba checkout, foreign HOME.
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": "",
        "PYTHONNOUSERSITE": "1",
        "HOME": str(tmp_path / "foreign-home"),
        "LANG": "C.UTF-8",
    }


def _standalone_python():
    # Prefer the guest-like Python 3.14 when present; otherwise current venv.
    return shutil.which("python3.14") or sys.executable


def test_sidecar_standalone_copy_runs_from_foreign_cwd_without_pythonpath(
        tmp_path):
    dest, script = _standalone_copy(tmp_path)
    foreign = tmp_path / "foreign-cwd"
    foreign.mkdir()
    stub = _guest_stub(tmp_path)
    out = dest / "power.csv"
    python = _standalone_python()
    proc = subprocess.run(
        [python, str(script),
         "--uuids", GUEST_GPU0, GUEST_GPU1,
         "--interval", "0.05", "--duration", "0.12",
         "--out", str(out), "--nvidia-smi", str(stub)],
        cwd=str(foreign), env=_standalone_env(tmp_path),
        capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert out.is_file()
    assert not out.with_name(out.name + ".tmp").exists()
    text = out.read_text(encoding="utf-8")
    rows = _parse_rows(text)
    assert rows and all(len(row) == 8 for row in rows)
    assert all(row[0].endswith("Z") for row in rows)
    assert {row[2] for row in rows} == {GUEST_GPU0, GUEST_GPU1}
    assert "INVALID_POWER_GAP" not in text
    # Same parser + energy contract as the module/peer-run path (9e75744).
    series = power.parse_power_csv(text)
    assert series["available"] is True
    assert series["gpu_count"] == 2
    assert series["rows_skipped"] == 0
    assert series["gpus"][GUEST_GPU0]["mean_w"] == pytest.approx(112.99)
    assert series["gpus"][GUEST_GPU1]["mean_w"] == pytest.approx(7.19)
    span = series["duration_s"]
    t0 = series["t0_epoch_s"]
    result = power.energy_windows(series, {
        "arm": {"start": t0, "end": t0 + span, "tokens": 10,
                "token_basis": "completion_tokens"}})
    arm = result["arm"]
    assert arm["per_gpu"][GUEST_GPU0]["energy_j"] == pytest.approx(
        112.99 * span, abs=1e-2)
    assert arm["per_gpu"][GUEST_GPU1]["energy_j"] == pytest.approx(
        7.19 * span, abs=1e-2)
    assert arm["energy_j"] == pytest.approx((112.99 + 7.19) * span, abs=1e-2)
    assert arm["coverage_fraction"] == pytest.approx(1.0, abs=1e-3)


def test_sidecar_standalone_missing_uuid_exits_nonzero_without_csv(tmp_path):
    dest, script = _standalone_copy(tmp_path)
    foreign = tmp_path / "foreign-cwd-missing"
    foreign.mkdir()
    stub = _guest_stub(tmp_path, missing=True)
    out = dest / "power-missing.csv"
    proc = subprocess.run(
        [_standalone_python(), str(script),
         "--uuids", GUEST_GPU0, GUEST_GPU1,
         "--out", str(out), "--duration", "0.1",
         "--nvidia-smi", str(stub)],
        cwd=str(foreign), env=_standalone_env(tmp_path),
        capture_output=True, text=True, timeout=20)
    assert proc.returncode != 0
    assert "missing requested UUID" in proc.stderr
    assert GUEST_GPU0 in proc.stderr
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()

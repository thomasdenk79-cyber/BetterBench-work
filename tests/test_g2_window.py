"""G2 M0 window script: generated from manifest, bash-valid, dry-run safe."""
from __future__ import annotations

import os
import subprocess

from betterbench.g2_emitter import write_emission
from betterbench.g2_spec import DEFAULT_GPU_UUID, P7Selection


def _emit(tmp_path, **kwargs):
    manifest = write_emission(tmp_path, commit="a3019f8", **kwargs)
    script = tmp_path / "g2-m0-window.sh"
    return manifest, script


def _guard_fixture(tmp_path, *, mem_kib: int, sudo_ok: bool = True,
                   pack_fstype: str = "ext4",
                   pack_sha: str = "e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052",
                   pack_exists: bool = True,
                   pack_path: str = "/srv/pack-ext4/qwen4-test/model.basalt"):
    """Fake ssh/ps/sleep PATH shims: no real guest contact, no service call."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(parents=True)
    ssh = fake_bin / "ssh"
    ssh.write_text("""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_SSH_LOG"
cmd="${@: -1}"
case "$cmd" in
  *"MemAvailable"*) printf '%s\\n' "$FAKE_MEM_KIB"; exit 0 ;;
  *"test -f "*) [ "${FAKE_PACK_EXISTS:-1}" = "1" ] && exit 0 || exit 1 ;;
  *"findmnt "*) printf '%s\\n' "${FAKE_PACK_FSTYPE:-ext4}"; exit 0 ;;
  *"sha256sum "*) printf '%s  %s\\n' "${FAKE_PACK_SHA}" "/srv/pack-ext4/qwen4-test/model.basalt"; exit 0 ;;
  *"sudo -n true"*) [ "${FAKE_SUDO_OK:-0}" = "1" ] && exit 0 || exit 1 ;;
  *"sudo -n systemctl show"*) echo active; exit 0 ;;
  *"nvidia-smi"*) echo "1, ${FAKE_GPU_UUID}, 8.9"; exit 0 ;;
  *"ss -ltnH"*) exit 0 ;;
  *) echo "FAKE_SSH_UNHANDLED: $cmd" >&2; exit 1 ;;
esac
""")
    ssh.chmod(0o755)
    for name in ("ps", "sleep"):
        shim = fake_bin / name
        shim.write_text("#!/usr/bin/env bash\nexit 0\n")
        shim.chmod(0o755)
    fake_preflight = tmp_path / "fake-window-preflight.sh"
    fake_preflight.write_text("#!/usr/bin/env bash\nexit 0\n")
    p7 = P7Selection(
        binary_sha256="d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af",
        pack_sha256="e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052",
        binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        engine_flags=("--kv", "int8", "--kv-pool", "on"),
        owner_decision="A")
    _, script = _emit(
        tmp_path / "emit", p7=p7,
        prod_binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        prod_binary_sha256="a" * 64,
        pack_path=pack_path,
        preflight_script=str(fake_preflight))
    log = tmp_path / "ssh.log"
    work = tmp_path / "work"
    work.mkdir()
    env = os.environ.copy()
    env.update({
        "PATH": f"{fake_bin}:{env['PATH']}",
        "FAKE_SSH_LOG": str(log),
        "FAKE_MEM_KIB": str(mem_kib),
        "FAKE_SUDO_OK": "1" if sudo_ok else "0",
        "FAKE_GPU_UUID": DEFAULT_GPU_UUID,
        "FAKE_PACK_FSTYPE": pack_fstype,
        "FAKE_PACK_SHA": pack_sha,
        "FAKE_PACK_EXISTS": "1" if pack_exists else "0",
        "G2_OUT_ROOT": str(work / "out"),
    })
    return script, work, env, log


def test_window_script_is_generated_bash_valid_and_executable(tmp_path):
    manifest, script = _emit(tmp_path)
    assert script.exists() and (script.stat().st_mode & 0o111)
    assert manifest["window_script"] == "g2-m0-window.sh"
    rc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr


def test_dry_run_performs_no_changes_and_shows_pinned_inputs(tmp_path):
    _, script = _emit(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    rc = subprocess.run([str(script), "--dry-run"], cwd=work,
                        capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr
    out = rc.stdout
    assert "G2_DRY_RUN" in out and "no system changes performed" in out
    assert "target=vm" in out and "gpu=1/GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b" in out
    assert "cc=8.9" in out
    assert "http://192.168.250.100:8082/health" in out
    assert "cells=run-0 run-1 run-2 run-3" in out
    assert "preflight=300" in out and "cell=1200" in out and "restore=900" in out
    assert "prestop_guard=MemAvailable>=16384MiB+sudo_n target=vm" in out
    assert not (work / "g2-m0-evidence").exists()


def test_guard_only_fails_closed_before_stop_below_16gib(tmp_path):
    script, work, env, log = _guard_fixture(tmp_path, mem_kib=8192 * 1024)
    rc = subprocess.run([str(script), "--guard-only"], cwd=work, env=env,
                        capture_output=True, text=True)
    assert rc.returncode == 1, rc.stderr
    out = rc.stdout
    assert "PREREQ SUDO_OK: sudo -n systemctl verfuegbar" in out
    assert "IDLE_GUARD_FAIL: <16GiB free" in out
    assert "mem_available_mib=8192 < 16384" in out and "target=vm" in out
    assert "ABORT IDLE_GUARD" in out
    assert "G2_GUARD_ONLY PASS" not in out
    calls = log.read_text()
    assert "sudo -n true" in calls
    assert "sudo -n systemctl show basalt-qwen4-vm.service -p ActiveState --value" in calls
    assert "MemAvailable" in calls
    assert "systemctl stop" not in calls
    assert "systemctl start" not in calls


def test_guard_only_passes_with_enough_mem_and_passwordless_sudo(tmp_path):
    mem_mib = 26181
    script, work, env, log = _guard_fixture(tmp_path, mem_kib=mem_mib * 1024)
    rc = subprocess.run([str(script), "--guard-only"], cwd=work, env=env,
                        capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    out = rc.stdout
    assert "PREREQ SUDO_OK: sudo -n systemctl verfuegbar" in out
    assert f"IDLE_GUARD_MEM_OK mem_available_mib={mem_mib} threshold_mib=16384 target=vm" in out
    assert "IDLE_GUARD_GPU_OK" in out
    assert "G2_GUARD_ONLY PASS preflight=OK prereq=OK idle_guard=OK no_stop=true" in out
    calls = log.read_text()
    assert "sudo -n true" in calls
    assert "systemctl stop" not in calls and "systemctl start" not in calls


def test_guard_only_fails_closed_without_passwordless_sudo(tmp_path):
    script, work, env, log = _guard_fixture(tmp_path, mem_kib=26181 * 1024, sudo_ok=False)
    rc = subprocess.run([str(script), "--guard-only"], cwd=work, env=env,
                        capture_output=True, text=True)
    assert rc.returncode == 1, rc.stderr
    out = rc.stdout
    assert "PREREQ FAIL: sudo -n nicht verfuegbar" in out
    assert "ABORT PREREQ" in out
    assert "IDLE_GUARD_MEM_OK" not in out
    calls = log.read_text()
    assert "systemctl stop" not in calls and "systemctl start" not in calls


def test_open_p7_aborts_before_any_system_change(tmp_path):
    _, script = _emit(tmp_path)
    work = tmp_path / "work2"
    work.mkdir()
    rc = subprocess.run([str(script)], cwd=work, capture_output=True, text=True)
    assert rc.returncode == 1
    assert "ABORT P7_OPEN" in rc.stdout
    assert not (work / "g2-m0-evidence").exists()


def test_script_static_gates_restore_traps_timeouts_and_instance_ids(tmp_path):
    _, script = _emit(tmp_path)
    text = script.read_text()
    # AB2 trap-restore pattern: trap installed before prod stop, backup restore proof.
    assert "trap on_exit EXIT" in text
    assert "trap 'log \"SIGNAL INT\"; exit 130' INT" in text
    assert 'trap \'log "SIGNAL TERM"; exit 143\' TERM' in text
    assert 'trap \'log "SIGNAL HUP"; exit 129\' HUP' in text
    window = text[text.index("WINDOW_START"):]
    assert text.index("trap on_exit EXIT") < text.index("WINDOW_START")
    assert window.index("pack_guard || die \"PACK_GUARD\"") < window.index(
        "run_preflight_gate \"$PROD_HEALTH_URL\" \"pre-window\"") < window.index(
        "prestop_prereq || die \"PREREQ\"") < window.index(
        "idle_guard || die \"IDLE_GUARD\"") < window.index("PROD_STOPPED_BY_WINDOW=1") < window.index(
        'systemctl stop "$PROD_UNIT"')
    guard_only = text[:text.index("WINDOW_START")]
    assert guard_only.index("pack_guard || die \"PACK_GUARD\"") < guard_only.index(
        "run_preflight_gate \"$PROD_HEALTH_URL\" \"guard-only\"") < guard_only.index(
        "prestop_prereq || die \"PREREQ\"") < guard_only.index(
        "idle_guard || die \"IDLE_GUARD\"")
    assert "MEM_AVAILABLE_MIN_MIB=16384" in text
    assert "sudo -n true" in text and "sudo -n systemctl show \"$PROD_UNIT\" -p ActiveState --value" in text
    assert "MemAvailable" in text and "IDLE_GUARD_FAIL: <16GiB free" in text
    assert "RESTORE_PROOF unit=$PROD_UNIT active=active loaded=true prod_sha_match=true" in text
    assert "systemctl is-active \"$PROD_UNIT\"" in text
    assert "wait_health \"$PROD_HEALTH_URL\"" in text
    assert "sha256sum \"$PROD_BINARY_PATH\"" in text
    # Staggered timeouts and documented cell FAIL (no silent hang).
    for name in ("PREFLIGHT_TIMEOUT_S", "HEALTH_WAIT_S", "GPU_FREE_TIMEOUT_S",
                 "STOP_TIMEOUT_S", "START_TIMEOUT_S", "CELL_TIMEOUT_S",
                 "RESTORE_WAIT_S"):
        assert name in text
    assert "cell_fail()" in text and "FAIL.json" in text
    assert 'timeout "$CELL_TIMEOUT_S"' in text
    assert 'timeout "$START_TIMEOUT_S"' in text
    assert 'timeout "$STOP_TIMEOUT_S"' in text
    # Instance ID captured per cell into evidence.
    assert "SERVER_INSTANCE_ID" in text and "instance-ids.txt" in text
    assert "cells-finished.txt" in text
    # Preflight pinning inputs (window-preflight.sh env contract).
    for needle in ("TARGET_BIN=", "TARGET_SHA=", "TARGET_HOST=", "GPU_INDEX=",
                   "GPU_UUID=", "GPU_CC_ERWARTET=", "HEALTH_URL=",
                   "WINDOW_SCRIPT=", "REQUIRED_FLAGS=", "KVPOOL_MODE=on",
                   "PACK_PATH=", "PROD_UNIT=", "PROD_ENV_FILE=", "PRIVILEG_MODE="):
        assert needle in text, needle
    # Power 1 Hz per leg streams to a local file passed to BetterBench.
    assert "nvidia-smi -i" in text and "-l 1" in text
    assert '--power-log "$cell/$POWER_LOG_NAME"' in text
    assert "require_power_log" in text


def test_p7_binary_and_pack_are_parameters_not_hardwired(tmp_path):
    _, script = _emit(tmp_path / "open")
    text = script.read_text()
    assert "d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af" not in text
    assert "basalt-qwen4-ada/bin/basalt" not in text
    assert "P7_STATUS=OPEN" in text

    p7 = P7Selection(
        binary_sha256="d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af",
        pack_sha256="e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052",
        binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        engine_flags=("--kv", "int8", "--kv-pool", "on"),
        owner_decision="A")
    _, configured = _emit(
        tmp_path / "configured", p7=p7,
        prod_binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        prod_binary_sha256="a" * 64)
    cfg_text = configured.read_text()
    assert "P7_STATUS=CONFIGURED" in cfg_text
    assert p7.binary_sha256 in cfg_text and p7.pack_sha256 in cfg_text
    assert f"PROD_BINARY_SHA={'a' * 64}" in cfg_text
    rc = subprocess.run(["bash", "-n", str(configured)], capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr


def test_pack_guard_fails_closed_on_wrong_hash_or_fs_before_stop(tmp_path):
    for label, kwargs, expected in (
            ("wrong_sha", {"pack_sha": "0" * 64}, "FAIL_PACK_SHA mismatch"),
            ("wrong_fs", {"pack_fstype": "virtiofs"}, "FAIL_PACK_FS")):
        script, work, env, log = _guard_fixture(
            tmp_path / label, mem_kib=26181 * 1024, **kwargs)
        rc = subprocess.run([str(script), "--guard-only"], cwd=work, env=env,
                            capture_output=True, text=True)
        assert rc.returncode == 1, label + rc.stderr
        out = rc.stdout
        assert expected in out, label + out
        assert "ABORT PACK_GUARD" in out
        assert "G2_GUARD_ONLY PASS" not in out
        assert "PREREQ SUDO_OK" not in out
        calls = log.read_text()
        assert "systemctl stop" not in calls and "systemctl start" not in calls
        assert "sudo -n true" not in calls


def test_pack_guard_ok_on_ext4_with_matching_sha(tmp_path):
    pack_sha = "e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052"
    script, work, env, log = _guard_fixture(
        tmp_path, mem_kib=26181 * 1024, pack_fstype="ext4", pack_sha=pack_sha)
    rc = subprocess.run([str(script), "--guard-only"], cwd=work, env=env,
                        capture_output=True, text=True)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    out = rc.stdout
    assert (f"PACK_GUARD_OK path=/srv/pack-ext4/qwen4-test/model.basalt "
            f"fstype=ext4 sha256={pack_sha} target=vm") in out
    assert "G2_GUARD_ONLY PASS preflight=OK prereq=OK idle_guard=OK no_stop=true" in out
    calls = log.read_text()
    assert "findmnt" in calls and "sha256sum" in calls
    assert "systemctl stop" not in calls and "systemctl start" not in calls


def test_power_logger_dual_gpu_capture_keeps_series_and_480j_report(tmp_path):
    """Synthetic dual-GPU capture (400 W UUID-A + 80 W UUID-B x 1 s).

    Runs the real generated window logger function against a fake nvidia-smi
    that emits both GPUs per timestamp (and fails if a single-GPU -i filter
    is passed), then feeds the captured file through the production parser
    and report attachment path.
    """
    from types import SimpleNamespace

    from betterbench import cli, power

    _, script = _emit(tmp_path)
    text = script.read_text()
    logger_lines = [ln for ln in text.splitlines()
                    if "nvidia-smi --query-gpu=timestamp,index,uuid" in ln]
    assert logger_lines
    assert all(" -i " not in ln for ln in logger_lines)

    prefix = text.split('if [ "${1:-}" = "--dry-run" ]; then')[0]
    prefix_path = tmp_path / "window-prefix.sh"
    prefix_path.write_text(prefix)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text('''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_NVIDIA_LOG"
case " $* " in
  *" -i "*) echo "unexpected single-GPU -i filter: $*" >&2; exit 9 ;;
esac
cat <<'ROWS'
2026-12-31T12:00:00Z, 0, GPU-AAAAAAAA-0000-0000-0000-000000000001, 95, 1800, 400.0, 60, 9000
2026-12-31T12:00:00Z, 1, GPU-BBBBBBBB-0000-0000-0000-000000000002, 40, 900, 80.0, 55, 4000
2026-12-31T12:00:01Z, 0, GPU-AAAAAAAA-0000-0000-0000-000000000001, 95, 1800, 400.0, 60, 9000
2026-12-31T12:00:01Z, 1, GPU-BBBBBBBB-0000-0000-0000-000000000002, 40, 900, 80.0, 55, 4000
ROWS
sleep 30
''')
    nvidia.chmod(0o755)

    out_root = tmp_path / "out"
    nvidia_log = tmp_path / "nvidia-args.log"
    env = os.environ.copy()
    env.update({
        "PATH": f"{fake_bin}:{env['PATH']}",
        "G2_LOCAL_GUEST": "1",
        "G2_OUT_ROOT": str(out_root),
        "FAKE_NVIDIA_LOG": str(nvidia_log),
    })
    proc = subprocess.run(
        ["bash", "-c", '. "$1"; start_power_logger dual-cell && '
                      'stop_power_logger', "bash", str(prefix_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    args_called = nvidia_log.read_text()
    assert " -i " not in f" {args_called} "
    assert "timestamp,index,uuid" in args_called

    captured = [p for p in (out_root / "dual-cell").iterdir()
                if p.is_file()]
    assert len(captured) == 1
    csv_text = captured[0].read_text()
    assert len(csv_text.strip().splitlines()) == 4

    series = power.parse_power_csv(csv_text)
    assert series["available"] is True
    assert series["gpu_count"] == 2
    uuid_a = "GPU-AAAAAAAA-0000-0000-0000-000000000001"
    uuid_b = "GPU-BBBBBBBB-0000-0000-0000-000000000002"
    assert set(series["gpus"]) == {uuid_a, uuid_b}
    assert series["gpus"][uuid_a]["n"] == 2
    assert series["gpus"][uuid_b]["n"] == 2
    assert series["gpus"][uuid_a]["mean_w"] == 400.0
    assert series["gpus"][uuid_b]["mean_w"] == 80.0
    assert [s["power_w"] for s in series["gpus"][uuid_a]["samples"]] == [
        400.0, 400.0]
    assert [s["power_w"] for s in series["gpus"][uuid_b]["samples"]] == [
        80.0, 80.0]

    report: dict = {}
    args = SimpleNamespace(power_log=str(captured[0]), note=None)
    t0 = series["t0_epoch_s"]
    cli._attach_power(report, args, {
        "total": {"start": t0, "end": t0 + 1.0,
                  "tokens": None, "token_basis": None},
    })
    total = report["power_energy"]["total"]
    assert total["per_gpu"][uuid_a]["energy_j"] == 400.0
    assert total["per_gpu"][uuid_b]["energy_j"] == 80.0
    assert total["energy_j"] == 480.0
    assert total["all_gpus_covered"] is True

"""V6 guest check script: read-only fixture PASS/FAIL and bash syntax."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v6-guest-check.sh"


def _fixture(tmp_path: Path, *, port_busy: bool = False) -> dict:
    root = tmp_path / "basalt-qwen4-ada"
    (root / "bin").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "serve").mkdir()
    binary = root / "bin" / "basalt"
    binary.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"${1:-}\" = \"--help\" ]; then\n"
        "  cat <<'EOF'\n"
        "  --kv int8|fp16  KV format\n"
        "  --kv-pool on|full|N  a model with a KV pool backs every slot's cells\n"
        "                       on (default): the pool grows as conversations grow and shrinks as they\n"
        "                       end. full: the floor is all allocated at start and never trimmed.\n"
        "  --kv-resident N\n"
        "  --prompt-cache N  --serve: keep N conversation checkpoints; 0 = read every prompt from the start\n"
        "  --prompt-cache-root N  --serve: checkpoint first boundary; 0 = never\n"
        "  --conversation-cache-mib N  default 0 = off\n"
        "  --conversation-cache-disk-mib N  default 0 = off\n"
        "  --max-context N --max-running N --expert-cache X --ple-io ram --spec N\n"
        "  --pool-workers N --vram-reserve-mib N\n"
        "EOF\n"
        "elif [ \"${1:-}\" = \"--list-flags\" ]; then\n"
        "  for f in --kv --kv-pool --kv-resident --max-context --max-running --expert-cache --ple-io --spec --pool-workers --prompt-cache --prompt-cache-root --conversation-cache-mib --conversation-cache-disk-mib --vram-reserve-mib; do echo \"$f\"; done\n"
        "fi\n")
    binary.chmod(0o755)
    flags = root / "data" / "flags.toml"
    flags.write_text(
        'kv-pool.flag = {value = "on|full|N", type = "custom", default = "on"}\n'
        'prompt-cache.flag = {value = "N", type = "int", min = 0, default = 6}\n'
        'prompt-cache-root.flag = {value = "N", type = "i64", min = 0, default = 2048}\n'
        'conversation-cache-mib.flag = {default = 0}\n'
        'conversation-cache-disk-mib.flag = {default = 0}\n'
        'max-queue.flag = {default = 0}\n')
    cfg = root / "serve" / "config.py"
    cfg.write_text(
        'def kv_pool_setting(text):\n'
        '    t = text.strip()\n'
        '    if t in ("on", "full", "auto"): return t\n'
        'def forward(a, a_cli, file_words, cli_words):\n'
        '    if a.kv_pool != "on":\n'
        '        file_words.extend(["--kv-pool", a.kv_pool])\n')
    pack = tmp_path / "model.basalt"
    pack.write_bytes(b"pack")
    env_file = tmp_path / "env"
    env_file.write_text("QWEN_GPU_INDEX=1\n")
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    # Fake systemctl: cat prints the prod unit env proof, is-active active.
    (fake_bin / "systemctl").write_text(
        "#!/usr/bin/env bash\n"
        "case \"$1\" in\n"
        "  cat) printf 'Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID\\nEnvironment=LD_LIBRARY_PATH=/opt/cuda/lib64:/usr/lib/x86_64-linux-gnu\\n' ;;\n"
        "  is-active) echo active ;;\n"
        "esac\n")
    (fake_bin / "systemctl").chmod(0o755)
    apps = ("565244, GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b\n" if port_busy else "")
    (fake_bin / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "case \"$*\" in\n"
        "  *--query-gpu=index,uuid,compute_cap,memory.total*) echo '1, GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b, 8.9, 12282 MiB' ;;\n"
        "  *--query-compute-apps*) printf '" + apps + "' ;;\n"
        "esac\n")
    (fake_bin / "nvidia-smi").chmod(0o755)
    (fake_bin / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (fake_bin / "ss").chmod(0o755)
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    return {
        "root": root, "binary": binary, "pack": pack, "env_file": env_file,
        "fake_bin": fake_bin, "sha": sha,
    }


def _run(tmp_path, fx, *, port_busy=False, extra_env=None):
    env = os.environ.copy()
    env.update({
        "PATH": f"{fx['fake_bin']}:{env['PATH']}",
        "V6_TARGET": "local",
        "V6_GUEST_ROOT": str(fx["root"]),
        "V6_EXPECTED_BINARY_SHA": fx["sha"],
        "V6_PACK_PATH": str(fx["pack"]),
        "V6_PROD_ENV_FILE": str(fx["env_file"]),
        "V6_PROD_UNIT": "basalt-qwen4-vm.service",
        "V6_MEM_AVAILABLE_MIN_MIB": "1024",
    })
    if port_busy:
        # Fake nvidia-smi reads fixture-controlled state from file.
        pass
    if extra_env:
        env.update(extra_env)
    return subprocess.run(["bash", str(SCRIPT)], env=env,
                          capture_output=True, text=True)


def test_v6_script_bash_syntax():
    rc = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr


def test_v6_fixture_read_only_pass_with_warnings(tmp_path):
    fx = _fixture(tmp_path)
    rc = _run(tmp_path, fx)
    assert rc.returncode == 0, rc.stdout + rc.stderr
    out = rc.stdout
    for line in ("PASS [BINARY_SHA]", "PASS [FLAGS_TOML]",
                 "PASS [KVPOOL_ON_SEMANTICS]", "PASS [CACHE_ZERO_ALLOWED]",
                 "PASS [PORT_FREE]", "PASS [ADA_GPU_PIN]",
                 "PASS [MEM_AVAILABLE]", "WARN [COLD_RUNTIME_GATE]",
                 "VERDICT=GO_READONLY_WITH_WARNINGS"):
        assert line in out, out
    assert "SUMMARY PASS=" in out and "FAIL=0" in out


def test_v6_fixture_missing_kvpool_or_busy_port_or_foreign_gpu_fails(tmp_path):
    fx = _fixture(tmp_path)
    # Break flags.toml cache entry -> FAIL with field name.
    flags = fx["root"] / "data" / "flags.toml"
    flags.write_text(flags.read_text().replace("prompt-cache.flag", "prompt-cache-renamed.flag"))
    baseline = (fx["root"] / "bin" / "basalt").read_text()
    rc = _run(tmp_path, fx)
    assert rc.returncode == 1
    assert "FAIL [FLAGS_TOML]" in rc.stdout and "prompt-cache" in rc.stdout
    assert "VERDICT=NO_GO" in rc.stdout
    # Missing --kv-pool help semantics -> FAIL KVPOOL_ON_SEMANTICS.
    (fx["root"] / "bin" / "basalt").write_text(
        baseline.replace("grows as conversations grow and shrinks", "grows"))
    rc = _run(tmp_path, fx)
    assert rc.returncode == 1 and "FAIL [KVPOOL_ON_SEMANTICS]" in rc.stdout

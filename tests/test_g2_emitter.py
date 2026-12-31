"""G2 M0 emitter: cells, configs, comments, P7 parameters and pins."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from betterbench.g2_emitter import build_manifest, main, write_emission
from betterbench.g2_spec import (
    DECODE_CATEGORIES, DEFAULT_PACK_PATH, P7Selection, PASS_RUNS, PREFILL_DEPTHS,
    REQUIRED_TIMING_KEYS, SERVER_COLD_MESSAGE, build_comment,
    build_pass_config, build_zero_run_config,
)


def test_m0_configs_and_cells():
    manifest = build_manifest(commit="a3019f8")
    cells = {c["cell"]: c for c in manifest["cells"]}
    assert set(cells) == {"run-0", "run-1", "run-2", "run-3"}
    assert cells["run-0"]["role"] == "reference"
    assert cells["run-0"]["pass_eligible"] is False
    assert [cells[f"run-{n}"]["role"] for n in range(1, 4)] == ["pass"] * PASS_RUNS
    pass_cfg = build_pass_config()
    zero_cfg = build_zero_run_config()
    assert pass_cfg["runs_per_category"] == 3
    assert zero_cfg["runs_per_category"] == 1
    assert pass_cfg["prefill_runs"] == 3 and zero_cfg["prefill_runs"] == 1
    assert pass_cfg["prefill_depths"] == list(PREFILL_DEPTHS)
    assert pass_cfg["prefill_max_tokens"] == 128
    assert pass_cfg["unique_nonce"] is True and pass_cfg["run_cache"] is False
    assert pass_cfg["run_concurrency"] is False
    assert manifest["decode_categories"] == list(DECODE_CATEGORIES)
    assert manifest["required_timing_keys"] == list(REQUIRED_TIMING_KEYS)
    assert manifest["server_cold_message"] == SERVER_COLD_MESSAGE


def test_p7_is_parameter_and_default_open_without_hardwired_binary():
    manifest = build_manifest()
    p7 = manifest["p7"]
    assert p7["status"] == "OPEN"
    assert p7["owner_decision_required"] is True
    assert p7["binary_sha256"] is None and p7["pack_sha256"] is None
    assert p7["binary_path"] is None
    # flags are configurable parameters, not a binary pin
    assert "--kv-pool" in p7["engine_flags"] and "on" in p7["engine_flags"]
    # no command/config/manifest hardwires a concrete .bin/basalt binary
    blob = json.dumps(manifest)
    assert "/srv/llm-tools/" not in blob or "preflight_script" in blob
    assert "basalt-qwen4-ada/bin/basalt" not in blob

    configured = P7Selection(
        binary_sha256="d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af",
        pack_sha256="e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052",
        binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        engine_flags=("--kv", "int8", "--kv-pool", "on"),
        owner_decision="A")
    man = build_manifest(p7=configured, commit="a3019f8")
    assert man["p7"]["status"] == "CONFIGURED"
    assert man["cells"][1]["command"][man["cells"][1]["command"].index("--binary-sha256") + 1] == (
        "d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af")


def test_comment_reference_text_and_command_uses_storage_v2_defaults():
    comment = build_comment(run_index=1, endpoint="http://192.168.250.100:8082/v1",
                            commit="a3019f8",
                            binary_sha256="d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af",
                            pack_sha256="e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052")
    for prefix in ("url:", "repo:", "branch:", "commit:", "patch:"):
        assert prefix in comment
    assert "run:1/3" in comment and "gate:G2" in comment
    open_comment = build_comment(run_index=2)
    assert "commit:<COMMIT_AT_WINDOW>" in open_comment
    assert "binary:PENDING_P7" in open_comment
    manifest = build_manifest(commit="a3019f8")
    cmd = manifest["cells"][1]["command"]
    assert cmd[:3] == ["run", "--endpoint", manifest["endpoint"]]
    assert "--decode" in cmd and "--prefill" in cmd and "--no-concurrency" in cmd
    assert "--no-cache" not in cmd
    assert "--out" not in cmd                      # storage-v2 default run-dir
    assert "--comment" in cmd
    assert "--power-log" in cmd and "--server-meta" in cmd
    assert "--baseline-ref" in cmd and cmd[cmd.index("--baseline-ref") + 1] == "run-0"
    # open P7 omits hash flags rather than inventing a binary; configured adds them
    assert "--pack-sha256" not in cmd and "--binary-sha256" not in cmd
    configured = build_manifest(
        commit="a3019f8",
        p7=P7Selection(
            binary_sha256="d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af",
            pack_sha256="e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052",
            binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
            owner_decision="A"))
    cfg_cmd = configured["cells"][1]["command"]
    assert "--pack-sha256" in cfg_cmd and "--binary-sha256" in cfg_cmd
    # 0-run is short and has no baseline ref
    zero_cmd = manifest["cells"][0]["command"]
    assert "--baseline-ref" not in zero_cmd
    assert zero_cmd[zero_cmd.index("--passes") + 1] == "1"


def test_write_emission_creates_configs_comments_and_manifest(tmp_path):
    manifest = write_emission(tmp_path, commit="a3019f8")
    for name in ("m0-g2-evidence.json", "m0-g2-evidence-zero.json",
                 "g2-plan-manifest.json", "comments.txt"):
        assert (tmp_path / name).exists(), name
    assert json.loads((tmp_path / "m0-g2-evidence.json").read_text()) == build_pass_config()
    assert json.loads((tmp_path / "m0-g2-evidence-zero.json").read_text()) == build_zero_run_config()
    loaded = json.loads((tmp_path / "g2-plan-manifest.json").read_text())
    assert loaded["p7"] == manifest["p7"]
    comments = (tmp_path / "comments.txt").read_text()
    assert "run-1:" in comments and "url:" in comments
    # pins are present for preflight/window
    pins = manifest["pins"]
    assert pins["gpu_index"] == 1
    assert pins["gpu_uuid"].startswith("GPU-")
    assert pins["health_url"].endswith(":8082/health")
    assert pins["preflight_script"].endswith("window-preflight.sh")


def test_cli_pack_path_matches_api_ext4_emission(tmp_path):
    ext4_pack = "/srv/pack-ext4/qwen4-test/model.basalt"
    binary_sha = "d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af"
    pack_sha = "e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052"
    binary_path = "/srv/llm-tools/basalt-qwen4-ada/bin/basalt"
    cli_out, api_out = tmp_path / "cli", tmp_path / "api"
    rc = main([
        "--out", str(cli_out), "--owner-decision", "A",
        "--binary-sha256", binary_sha, "--pack-sha256", pack_sha,
        "--binary-path", binary_path,
        "--prod-binary-path", binary_path,
        "--prod-binary-sha256", binary_sha,
        "--pack-path", ext4_pack, "--commit", "4a5f7b6",
    ])
    assert rc == 0
    p7 = P7Selection(
        owner_decision="A", binary_sha256=binary_sha, pack_sha256=pack_sha,
        binary_path=binary_path)
    write_emission(
        api_out, p7=p7, commit="4a5f7b6", pack_path=ext4_pack,
        prod_binary_path=binary_path, prod_binary_sha256=binary_sha)
    for name in ("g2-m0-window.sh", "g2-plan-manifest.json",
                 "m0-g2-evidence.json", "m0-g2-evidence-zero.json",
                 "comments.txt"):
        assert (cli_out / name).read_bytes() == (api_out / name).read_bytes(), name
    script_sha = hashlib.sha256(
        (cli_out / "g2-m0-window.sh").read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(
        (cli_out / "g2-plan-manifest.json").read_bytes()).hexdigest()
    assert script_sha == (
        "95b1419354ee05e5e7318082f37ec8e2c6f3d8ef1d3148d5f17c81d66a11e674")
    assert manifest_sha == (
        "465dbca5e54ed80e24963633b3e2ecc67b13bdb0891f8b2c02167b463a62b3d1")
    assert json.loads((cli_out / "g2-plan-manifest.json").read_text())[
        "pins"]["pack_path"] == ext4_pack


def test_cli_pack_path_default_is_unchanged(tmp_path):
    assert main(["--out", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "g2-plan-manifest.json").read_text())
    assert manifest["pins"]["pack_path"] == DEFAULT_PACK_PATH

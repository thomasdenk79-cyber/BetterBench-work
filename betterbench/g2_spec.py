"""G2 M0 specification: shared constants, cell configs and P7 parameters.

Paper/dry-run only: nothing here starts a serve, stops a unit or touches a
GPU.  The emitter and validator both import these definitions so the generated
plan and the acceptance gate cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PLAN_VERSION = "g2-m0-plan-v2"
MEASUREMENT_SCHEMA_VERSION = 4
DECODE_CATEGORIES = ("prose", "conv", "struct", "raw")
PREFILL_DEPTHS = (16000, 64000)
PREFILL_MAX_TOKENS = 128
PREFILL_CTX_MARGIN = 256
REQUIRED_TIMING_KEYS = (
    "cache_n", "prompt_n", "prompt_ms", "prompt_per_second",
    "predicted_n", "predicted_ms", "predicted_per_second",
)
OPTIONAL_TIMING_KEYS = (
    "decode_windows", "decode_window_tokens", "draft_n", "draft_n_accepted",
    "read_ms", "read_per_second",
)
ALLOWED_TIMING_KEYS = frozenset(REQUIRED_TIMING_KEYS) | frozenset(OPTIONAL_TIMING_KEYS)
SERVER_COLD_MESSAGE = "server adapter reports warm_verified=false (ARC/pagecache cold)"
PASS_RUNS = 3

# Planned engine flags from the G2 design/plan.  These are flags, not a
# binary pin: binary path/SHA and pack SHA stay explicit P7 parameters.
DEFAULT_ENGINE_FLAGS = (
    "--kv", "int8", "--kv-pool", "on", "--max-context", "1048576",
    "--max-running", "1", "--max-queue", "2", "--expert-cache", "auto",
    "--ple-io", "ram", "--spec", "8", "--pool-workers", "8",
    "--prompt-cache", "0", "--prompt-cache-root", "0",
    "--conversation-cache-mib", "0", "--conversation-cache-disk-mib", "0",
    "--vram-reserve-mib", "0",
)

DEFAULT_ENDPOINT = "http://192.168.250.100:8082/v1"
DEFAULT_MODEL = "qwen4-bench"
DEFAULT_TARGET_HOST = "vm"
DEFAULT_GPU_INDEX = 1
DEFAULT_GPU_UUID = "GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b"
DEFAULT_GPU_CC = "8.9"
DEFAULT_BENCH_HEALTH_URL = "http://192.168.250.100:8082/health"
DEFAULT_PROD_HEALTH_URL = "http://192.168.250.100:8081/health"
DEFAULT_HY41_HEALTH_URL = "http://192.168.250.100:8080/health"
DEFAULT_PACK_PATH = ("/srv/llm-models/qwen4-ple-ab/"
                     "Swift-Qwen4-35B-A3B-Basalt/"
                     "Swift-Qwen4-35B-A3B-NVFP4.basalt")
DEFAULT_BENCH_UNIT = "basalt-qwen4-bench.service"
DEFAULT_PROD_UNIT = "basalt-qwen4-vm.service"
DEFAULT_HEALTH_TIMER = "basalt-qwen4-vm-health.timer"
DEFAULT_PROD_ENV_FILE = "/run/p16-qwen4-vm/env"
DEFAULT_META_PATH = "/run/basalt-qwen4-bench/server-meta.json"
DEFAULT_PREFLIGHT_SCRIPT = (
    "/srv/luni-repos/luni-lab-agent-memory/scripts/window-preflight.sh"
)
DEFAULT_WINDOW_SCRIPT_PATH = "/srv/llm-tools/betterbench-benchserve/g2-m0-window.sh"
DEFAULT_BENCH_PORT = 8082


@dataclass(frozen=True)
class P7Selection:
    """Owner P7 binary/pack decision as parameters; nothing is hardwired."""

    binary_sha256: str | None = None
    pack_sha256: str | None = None
    binary_path: str | None = None
    binary_version: str | None = None
    build_commit: str | None = None
    engine_flags: tuple[str, ...] = DEFAULT_ENGINE_FLAGS
    owner_decision: str = "OPEN"       # OPEN | A | B

    def status(self) -> str:
        if (self.owner_decision == "OPEN" or not self.binary_sha256
                or not self.pack_sha256 or not self.binary_path):
            return "OPEN"
        return "CONFIGURED"

    def as_manifest(self) -> dict[str, Any]:
        return {
            "owner_decision": self.owner_decision,
            "status": self.status(),
            "owner_decision_required": True,
            "note": ("Owner-Entscheid P7 offen; keine Binary hart verdrahtet. "
                     "binary_sha256/pack_sha256/binary_path/flags sind "
                     "Konfigurationsparameter."),
            "binary_sha256": self.binary_sha256,
            "binary_path": self.binary_path,
            "binary_version": self.binary_version,
            "build_commit": self.build_commit,
            "pack_sha256": self.pack_sha256,
            "engine_flags": list(self.engine_flags),
        }


def build_pass_config() -> dict[str, Any]:
    return {
        "runs_per_category": 3,
        "warmup": 2,
        "unique_nonce": True,
        "greedy": True,
        "seed": 42,
        "run_single_stream": True,
        "run_prefill": True,
        "run_concurrency": False,
        "run_cache": False,
        "prefill_depths": list(PREFILL_DEPTHS),
        "prefill_warmup": 2,
        "prefill_runs": 3,
        "prefill_max_tokens": PREFILL_MAX_TOKENS,
        "prefill_ctx_margin": PREFILL_CTX_MARGIN,
        "system_sampling": True,
        "system_sample_interval_s": 1.0,
        "report_detail": "full",
    }


def build_zero_run_config() -> dict[str, Any]:
    cfg = build_pass_config()
    cfg.update({
        "runs_per_category": 1,
        "prefill_runs": 1,
    })
    return cfg


def build_comment(*, run_index: int, total: int = PASS_RUNS,
                  endpoint: str = DEFAULT_ENDPOINT,
                  repo: str = "luni-lab-agent-memory",
                  branch: str = "bench/bba-smartrun",
                  commit: str | None = None,
                  binary_sha256: str | None = None,
                  pack_sha256: str | None = None) -> str:
    """Reference comment with the storage-v2 prefix convention.

    Prefix values are parsed as ``comment_keys`` side fields; the full text is
    stored verbatim.  Unknown/missing P7 values stay explicit placeholders.
    """
    commit_text = commit or "<COMMIT_AT_WINDOW>"
    bin_tag = (binary_sha256[:8] if binary_sha256 else "PENDING_P7")
    pack_tag = (pack_sha256[:8] if pack_sha256 else "PENDING_P7")
    return (f"url:{endpoint} repo:{repo} branch:{branch} commit:{commit_text} "
            f"patch:M0-G2 run:{run_index}/{total} gate:G2 phase:M0 "
            f"binary:{bin_tag} pack:{pack_tag}")


def _base_run_flags(*, config_path: str, server_meta_path: str,
                    power_log_path: str, model: str, endpoint: str,
                    name: str, comment: str, baseline_ref: str | None,
                    pass_runs: int, warmup: int,
                    binary_sha256: str | None,
                    pack_sha256: str | None,
                    client_gpu_index: int | None) -> list[str]:
    argv = [
        "run", "--endpoint", endpoint, "--model", model,
        "--config", config_path,
        "--server-meta", server_meta_path,
        "--decode", "--prefill", "--no-concurrency", "--unique-nonce",
        "--passes", str(pass_runs), "--warmup", str(warmup),
        "--seed", "42", "--greedy",
        "--name", name,
        "--comment", comment,
    ]
    if baseline_ref:
        argv += ["--baseline-ref", baseline_ref]
    if binary_sha256:
        argv += ["--binary-sha256", binary_sha256]
    if pack_sha256:
        argv += ["--pack-sha256", pack_sha256]
    argv += ["--power-log", power_log_path]
    if client_gpu_index is not None:
        argv += ["--client-gpu-index", str(client_gpu_index)]
    argv += ["--note", "gate=G2", "--note", "phase=M0"]
    archive = ("run_id=0/3" if pass_runs == 1 and name.endswith("-run-0")
               else f"run_id={name.rsplit('-', 1)[-1]}/3")
    argv += ["--note", archive]
    return argv


def build_run_command(*, run_index: int, pass_runs: int = 3,
                      config_path: str, server_meta_path: str,
                      power_log_path: str,
                      endpoint: str = DEFAULT_ENDPOINT,
                      model: str = DEFAULT_MODEL,
                      comment: str,
                      baseline_ref: str | None = None,
                      binary_sha256: str | None = None,
                      pack_sha256: str | None = None,
                      client_gpu_index: int | None = 0,
                      warmup: int = 2) -> list[str]:
    name = f"m0-g2-run-{run_index}"
    return _base_run_flags(
        config_path=config_path, server_meta_path=server_meta_path,
        power_log_path=power_log_path, model=model, endpoint=endpoint,
        name=name, comment=comment,
        baseline_ref=(baseline_ref if run_index > 0 else None),
        pass_runs=pass_runs, warmup=warmup,
        binary_sha256=binary_sha256, pack_sha256=pack_sha256,
        client_gpu_index=client_gpu_index)

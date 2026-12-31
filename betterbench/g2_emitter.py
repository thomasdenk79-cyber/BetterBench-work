"""G2 M0 emitter: writes cell configs, comments, commands and window script.

Dry-run/paper generator only.  It never deploys, starts or stops a service.
The generated files are the single source for the G2 M0 window and are later
validated by :mod:`betterbench.g2_validator` against runs written by the
storage-v2 contract (results/<run-id>/ with report.json, provenance.json,
power-log-ref.json and raw/ power-log copy).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .g2_spec import (
    DECODE_CATEGORIES, DEFAULT_BENCH_HEALTH_URL, DEFAULT_BENCH_PORT,
    DEFAULT_BENCH_UNIT, DEFAULT_WINDOW_SCRIPT_PATH,
    DEFAULT_ENDPOINT, DEFAULT_ENGINE_FLAGS, DEFAULT_GPU_CC, DEFAULT_GPU_INDEX,
    DEFAULT_GPU_UUID, DEFAULT_HEALTH_TIMER, DEFAULT_HY41_HEALTH_URL,
    DEFAULT_META_PATH, DEFAULT_MODEL, DEFAULT_PACK_PATH, DEFAULT_PREFLIGHT_SCRIPT,
    DEFAULT_PROD_ENV_FILE, DEFAULT_PROD_HEALTH_URL, DEFAULT_PROD_UNIT,
    DEFAULT_TARGET_HOST, OPTIONAL_TIMING_KEYS, P7Selection, PASS_RUNS,
    PLAN_VERSION, PREFILL_DEPTHS, PREFILL_MAX_TOKENS, REQUIRED_TIMING_KEYS,
    SERVER_COLD_MESSAGE, build_comment, build_pass_config, build_run_command,
    build_zero_run_config,
)


def build_manifest(*, p7: P7Selection | None = None,
                   endpoint: str = DEFAULT_ENDPOINT,
                   model: str = DEFAULT_MODEL,
                   repo: str = "luni-lab-agent-memory",
                   branch: str = "bench/bba-smartrun",
                   commit: str | None = None,
                   client_gpu_index: int | None = 0,
                   target_host: str = DEFAULT_TARGET_HOST,
                   gpu_index: int = DEFAULT_GPU_INDEX,
                   gpu_uuid: str = DEFAULT_GPU_UUID,
                   gpu_cc: str = DEFAULT_GPU_CC,
                   health_url: str = DEFAULT_BENCH_HEALTH_URL,
                   prod_health_url: str = DEFAULT_PROD_HEALTH_URL,
                   hy41_health_url: str = DEFAULT_HY41_HEALTH_URL,
                   pack_path: str = DEFAULT_PACK_PATH,
                   bench_unit: str = DEFAULT_BENCH_UNIT,
                   prod_unit: str = DEFAULT_PROD_UNIT,
                   health_timer: str = DEFAULT_HEALTH_TIMER,
                   meta_path: str = DEFAULT_META_PATH,
                   preflight_script: str = DEFAULT_PREFLIGHT_SCRIPT,
                   prod_env_file: str = DEFAULT_PROD_ENV_FILE,
                   power_log_name: str = "power-1hz.csv",
                   window_script_path: str = DEFAULT_WINDOW_SCRIPT_PATH,
                   bench_port: int = DEFAULT_BENCH_PORT,
                   prod_binary_path: str | None = None,
                   prod_binary_sha256: str | None = None) -> dict[str, Any]:
    p7 = p7 or P7Selection()
    cells = []
    zero_comment = build_comment(
        run_index=0, total=PASS_RUNS, endpoint=endpoint, repo=repo,
        branch=branch, commit=commit, binary_sha256=p7.binary_sha256,
        pack_sha256=p7.pack_sha256)
    zero_cmd = build_run_command(
        run_index=0, pass_runs=1, config_path="m0-g2-evidence-zero.json",
        server_meta_path="run-0/server-meta.json",
        power_log_path=f"run-0/{power_log_name}",
        endpoint=endpoint, model=model, comment=zero_comment,
        binary_sha256=p7.binary_sha256, pack_sha256=p7.pack_sha256,
        client_gpu_index=client_gpu_index)
    cells.append({
        "cell": "run-0", "role": "reference", "pass_number": 0,
        "config_file": "m0-g2-evidence-zero.json",
        "comment": zero_comment,
        "command": zero_cmd,
        "expected_cold_records": 6,
        "pass_eligible": False,
    })
    for n in range(1, PASS_RUNS + 1):
        comment = build_comment(
            run_index=n, total=PASS_RUNS, endpoint=endpoint, repo=repo,
            branch=branch, commit=commit, binary_sha256=p7.binary_sha256,
            pack_sha256=p7.pack_sha256)
        cmd = build_run_command(
            run_index=n, pass_runs=PASS_RUNS,
            config_path="m0-g2-evidence.json",
            server_meta_path=f"run-{n}/server-meta.json",
            power_log_path=f"run-{n}/{power_log_name}",
            endpoint=endpoint, model=model, comment=comment,
            baseline_ref="run-0", binary_sha256=p7.binary_sha256,
            pack_sha256=p7.pack_sha256, client_gpu_index=client_gpu_index)
        cells.append({
            "cell": f"run-{n}", "role": "pass", "pass_number": n,
            "config_file": "m0-g2-evidence.json",
            "comment": comment,
            "command": cmd,
            "expected_cold_records": 6,
            "pass_eligible": True,
        })
    return {
        "schema_version": 4,
        "plan_version": PLAN_VERSION,
        "endpoint": endpoint,
        "model": model,
        "p7": p7.as_manifest(),
        "cells": cells,
        "decode_categories": list(DECODE_CATEGORIES),
        "prefill_depths": list(PREFILL_DEPTHS),
        "prefill_max_tokens": PREFILL_MAX_TOKENS,
        "required_timing_keys": list(REQUIRED_TIMING_KEYS),
        "optional_timing_keys": list(OPTIONAL_TIMING_KEYS),
        "server_cold_message": SERVER_COLD_MESSAGE,
        "pins": {
            "target_host": target_host,
            "gpu_index": gpu_index,
            "gpu_uuid": gpu_uuid,
            "gpu_cc": gpu_cc,
            "health_url": health_url,
            "prod_health_url": prod_health_url,
            "hy41_health_url": hy41_health_url,
            "pack_path": pack_path,
            "bench_unit": bench_unit,
            "prod_unit": prod_unit,
            "health_timer": health_timer,
            "meta_path": meta_path,
            "preflight_script": preflight_script,
            "prod_env_file": prod_env_file,
            "power_log_name": power_log_name,
            "window_script_path": window_script_path,
            "bench_port": bench_port,
            "binary_path": p7.binary_path,
            "binary_sha256": p7.binary_sha256,
            "binary_version": p7.binary_version,
            "build_commit": p7.build_commit,
            "pack_sha256": p7.pack_sha256,
            "prod_binary_path": prod_binary_path,
            "prod_binary_sha256": prod_binary_sha256,
            "engine_flags": list(p7.engine_flags),
        },
        "storage_contract": {
            "run_dir": "$BETTERBENCH_HOME/results/<run-id>/",
            "files": ["report.json", "report.md", "provenance.json",
                      "power-log-ref.json", "raw/" + power_log_name],
            "schema_version": 4,
            "comment_required": True,
            "baseline_ref": "run-0",
        },
        "window_script": None,
    }


def write_emission(out_dir: str | Path, *, p7: P7Selection | None = None,
                   **kwargs) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(p7=p7, **kwargs)
    manifest["window_script"] = "g2-m0-window.sh"
    files = {
        "m0-g2-evidence.json": build_pass_config(),
        "m0-g2-evidence-zero.json": build_zero_run_config(),
        "g2-plan-manifest.json": manifest,
        "comments.txt": "".join(
            f"{cell['cell']}: {cell['comment']}\n"
            for cell in manifest["cells"]),
    }
    for name, content in files.items():
        text = (content if isinstance(content, str)
                else json.dumps(content, indent=2, ensure_ascii=False) + "\n")
        (out / name).write_text(text, encoding="utf-8")
    from .g2_window import render_window_script
    script_path = out / "g2-m0-window.sh"
    script_path.write_text(render_window_script(manifest), encoding="utf-8")
    script_path.chmod(0o755)
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Emit G2 M0 configs and window script (paper only).")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--binary-sha256", default=None)
    p.add_argument("--pack-sha256", default=None)
    p.add_argument("--binary-path", default=None)
    p.add_argument("--binary-version", default=None)
    p.add_argument("--build-commit", default=None)
    p.add_argument("--pack-path", default=DEFAULT_PACK_PATH)
    p.add_argument("--owner-decision", default="OPEN", choices=("OPEN", "A", "B"))
    p.add_argument("--engine-flag", action="append", default=None,
                   help="engine flag token (defaults to planned flags)")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p.add_argument("--commit", default=None)
    p.add_argument("--client-gpu-index", type=int, default=0)
    p.add_argument("--prod-binary-path", default=None)
    p.add_argument("--prod-binary-sha256", default=None)
    p.add_argument("--window-script-path", default=DEFAULT_WINDOW_SCRIPT_PATH)
    args = p.parse_args(argv)
    flags = tuple(args.engine_flag) if args.engine_flag else DEFAULT_ENGINE_FLAGS
    p7 = P7Selection(
        binary_sha256=args.binary_sha256, pack_sha256=args.pack_sha256,
        binary_path=args.binary_path, binary_version=args.binary_version,
        build_commit=args.build_commit, engine_flags=flags,
        owner_decision=args.owner_decision)
    manifest = write_emission(
        args.out, p7=p7, endpoint=args.endpoint, commit=args.commit,
        client_gpu_index=args.client_gpu_index,
        prod_binary_path=args.prod_binary_path,
        prod_binary_sha256=args.prod_binary_sha256,
        window_script_path=args.window_script_path,
        pack_path=args.pack_path)
    print(json.dumps({"out": args.out, "p7": manifest["p7"],
                      "cells": [c["cell"] for c in manifest["cells"]]},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

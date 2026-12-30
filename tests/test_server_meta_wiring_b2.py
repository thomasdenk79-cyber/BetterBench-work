"""Stufe B2 wiring: ``--server-meta`` validates server-adapter/1 documents.

The legacy flat format (``power_limit`` etc.) must keep passing through;
an adapter document that fails validation aborts with every reason instead
of reaching ``results["server_adapter"]`` silently.
"""
from __future__ import annotations

import json

import pytest

from betterbench.cli import _load_server_meta
from betterbench.server_adapter import SCHEMA_ID


def make_adapter() -> dict:
    return {
        "schema": SCHEMA_ID,
        "captured_at": "2026-12-30T14:30:00Z",
        "cell": {"id": "ex4-buf-rc1M", "arm": "A1", "tool": "betterbench"},
        "host": {
            "name": "P16",
            "bdf_host": ["0000:01:00.0"],
            "egpu_link": "thunderbolt4",
        },
        "guest": {
            "os": "Linux", "kernel": "6.8.0", "cpu": "AMD Ryzen 9 7950X",
            "ram_gib": 128,
        },
        "gpus": [{
            "index": 0, "name": "RTX PRO 6000 Blackwell", "uuid": "GPU-1234",
            "bdf_guest": "0000:01:00.0", "bdf_host": "0000:01:00.0",
            "vram_gib": 96, "driver": "620.70", "cuda": "13.5",
            "power_limit_w": 600, "power_limit_source": "nvidia-smi",
            "pcie": {"current": "5.0 x16", "max": "5.0 x16"},
            "sampler": {
                "n": 312,
                "power_draw_w": {"mean": 412.3, "max": 589.1},
                "sm_mhz": {"mean": 1980, "peak": 2437},
                "mem_mhz": {"mean": 2619, "peak": 2619},
            },
        }],
        "warm": {
            "verified": True,
            "arc_gib": {"pre": 2.1, "post_warmup": 39.0},
            "pagecache_gib": {"pre": 1.2, "post_warmup": 41.5},
            "predicate": "arc_post>=arc_pre and pagecache_post>=pagecache_pre and warmup>=2",
        },
        "engine": {
            "binary_path": "/usr/local/bin/basalt",
            "binary_sha256": "a" * 64,
            "binary_version": "0.1.0",
            "build_commit": "abc1234",
            "pack_path": "/models/qwen4.pack",
            "pack_sha256": "b" * 64,
            "quant": "NVFP4", "kv": "fp16", "load_s": 125.0,
            "placement": {"gpu0_gib": 61.2, "ram_gib": 34.1,
                          "file_gib": 12.0, "source": "serve-load-log"},
        },
        "engine_fields": {
            "expert_vram_hit_pct": [{
                "phase": "single_stream", "value": 96.7, "n": 20,
                "hits": 19340, "lookups": 20000,
                "source": "serve-log:decode expert cache hit rate",
            }],
        },
        "missing": ["ple_rc_hit_pct", "ple_rc_fill_pct", "pcie_tx_rx"],
    }


def write(tmp_path, payload):
    path = tmp_path / "meta.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    return path


def test_valid_adapter_passes_through_unchanged(tmp_path):
    adapter = make_adapter()
    assert _load_server_meta(write(tmp_path, adapter)) == adapter


def test_adapter_null_with_missing_entry_passes(tmp_path):
    adapter = make_adapter()
    adapter["gpus"][0]["uuid"] = None
    adapter["gpus"][0]["sampler"] = None
    adapter["missing"] += ["uuid", "sampler"]
    assert _load_server_meta(write(tmp_path, adapter)) == adapter


def test_invalid_adapter_schema_is_rejected_with_reason(tmp_path):
    adapter = make_adapter()
    adapter["schema"] = "server-adapter/2"
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(write(tmp_path, adapter))
    assert "invalid server-adapter/1" in str(excinfo.value.code)
    assert "schema must be" in str(excinfo.value.code)


def test_adapter_null_without_missing_entry_is_rejected(tmp_path):
    adapter = make_adapter()
    adapter["gpus"][0]["uuid"] = None  # no missing[] entry: not repaired
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(write(tmp_path, adapter))
    assert "gpus[0].uuid" in str(excinfo.value.code)
    assert "null value must be listed in missing[]" in str(excinfo.value.code)


def test_adapter_missing_samplers_key_is_rejected(tmp_path):
    adapter = make_adapter()
    adapter["gpus"][0].pop("sampler")
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(write(tmp_path, adapter))
    assert "sampler" in str(excinfo.value.code)


def test_adapter_without_schema_key_is_still_validated(tmp_path):
    adapter = make_adapter()
    adapter.pop("schema")  # adapter-shaped (gpus/cell/...), not legacy flat
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(write(tmp_path, adapter))
    assert "schema must be" in str(excinfo.value.code)


def test_legacy_flat_server_meta_passes_through(tmp_path):
    legacy = {"host": "P16", "power_limit": "GPU0 600 W",
              "basalt_bench": "v0.9.3"}
    assert _load_server_meta(write(tmp_path, legacy)) == legacy


def test_non_object_json_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(write(tmp_path, "[1, 2]"))
    assert "must be an object" in str(excinfo.value.code)


def test_broken_json_and_missing_file_are_rejected(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(write(tmp_path, "{not json"))
    assert str(excinfo.value.code).startswith("--server-meta: ")
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(tmp_path / "absent.json")
    assert str(excinfo.value.code).startswith("--server-meta: ")

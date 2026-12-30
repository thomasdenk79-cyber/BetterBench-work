"""Stufe B1: server-adapter/1 validation and community-row mapping."""
from __future__ import annotations

import json

import pytest

from betterbench.engine_fields import MISSING
from betterbench.server_adapter import (
    AdapterError,
    GPU_ORDER,
    ROW_ORDER,
    SCHEMA_ID,
    load_server_adapter,
    map_community_row,
    validate_server_adapter,
)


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
            "engine_args": "--gpu 0 --ctx 4096 --model /models/qwen4.pack",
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


def make_results() -> dict:
    return {
        "schema": 3,
        "env": {
            "timestamp": "2026-12-30T14:30:00Z",
            "model": "Qwen4-35B-A3B",
            "revision": "bb-rev",
        },
        "single_stream": {
            "conv": [{
                "ok": True, "completion_tokens": 999,
                "decode_wall_ms": 1.0,
                "timings": {
                    "predicted_n": 100, "predicted_ms": 1000.0,
                    "draft_n": 40, "draft_n_accepted": 30,
                    "decode_windows": 20,
                },
            }],
            "struct": [{
                "ok": True,
                "timings": {
                    "predicted_n": 100, "predicted_ms": 2000.0,
                    "draft_n": 10, "draft_n_accepted": 5,
                    "decode_windows": 5,
                },
            }],
            "prose": [{
                "ok": True,
                "timings": {
                    "predicted_n": 200, "predicted_ms": 1000.0,
                    "draft_n": 20, "draft_n_accepted": 0,
                    "decode_windows": 10,
                },
            }],
        },
        "prefill": [
            {
                "target_depth": 16000, "cacheable": False,
                "cold_first": {"prompt_tokens": 16000, "pp_tps": 7777},
                "pp_tps": [7777],
                "timings": {"prompt_per_second": 8000.0, "cache_n": 0},
            },
            {
                "target_depth": 64000, "cacheable": False,
                "cold_first": {"prompt_tokens": 64000, "pp_tps": 3333},
                "pp_tps": [3333],
                "timings": {"prompt_per_second": 5000.0, "cache_n": 0},
            },
        ],
    }


def test_valid_adapter_loads_and_validates(tmp_path):
    adapter = make_adapter()
    assert validate_server_adapter(adapter) == []
    path = tmp_path / "cell.json"
    path.write_text(json.dumps(adapter))
    assert load_server_adapter(path) == adapter


def test_adapter_null_plus_missing_entry_is_accepted():
    adapter = make_adapter()
    adapter["host"]["egpu_link"] = None
    adapter["gpus"][0]["uuid"] = None
    adapter["gpus"][0]["sampler"] = None
    adapter["missing"] += ["egpu_link", "uuid", "sampler"]
    assert validate_server_adapter(adapter) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda a: a.update(schema="server-adapter/2"), "schema must be"),
    (lambda a: a.update(captured_at="yesterday"), "captured_at"),
    (lambda a: a["gpus"][0].update(name=""), "gpus[0].name"),
    (lambda a: a["engine"].update(binary_sha256="abc"),
     "binary_sha256"),
    (lambda a: a["engine"].update(build_commit="not-hex"), "build_commit"),
    (lambda a: a["gpus"][0].update(uuid=None), "null value must be listed"),
    (lambda a: a["gpus"][0]["sampler"].update(n=0), "sampler.n"),
    (lambda a: a["gpus"][0].pop("sampler"), "sampler"),
    (lambda a: a["gpus"][0].update(power_limit_source="guess"),
     "power_limit_source"),
    (lambda a: a["gpus"][0]["pcie"].update(max="x16"), "pcie.max"),
    (lambda a: a["gpus"][0].update(bdf_guest="01:00.0"), "bdf_guest"),
    (lambda a: a["engine_fields"].update(ple_rc_hit_pct=[{
        "phase": "single_stream", "value": 71.0, "source": "log"}]),
     "PLE row-cache"),
    (lambda a: a["engine_fields"]["expert_vram_hit_pct"][0].update(value=150),
     "0-100"),
    (lambda a: a["gpus"].append(dict(a["gpus"][0], uuid="GPU-2")),
     "duplicate GPU index"),
    (lambda a: a.update(missing=a["missing"] + ["name"]),
     "supplied but listed in missing"),
])
def test_invalid_adapter_is_rejected(mutate, needle):
    adapter = make_adapter()
    mutate(adapter)
    issues = validate_server_adapter(adapter)
    assert issues, "expected validation issues"
    assert any(needle in issue for issue in issues), issues


def test_invalid_adapter_file_raises_adapter_error(tmp_path):
    adapter = make_adapter()
    adapter["schema"] = "wrong"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(adapter))
    with pytest.raises(AdapterError) as exc:
        load_server_adapter(path)
    assert any("schema must be" in issue for issue in exc.value.issues)


def test_community_mapping_complete_fixture():
    out = map_community_row(
        make_results(), make_adapter(), submitter="tester",
        notes="standard parity cell")
    assert out["can_export"] is True
    assert out["refusals"] == []
    assert out["missing_required"] == []
    row = out["row"]
    assert row["submitter"] == "tester"
    assert row["date"] == "2026-12-30"
    # commit is the adapter's Basalt build, never BetterBench env.revision.
    assert row["commit"] == "abc1234" and row["commit"] != "bb-rev"
    assert row["engine_version"] == "0.1.0"
    assert row["preset"] == "community-1"
    assert row["model"] == "Qwen4-35B-A3B"
    assert row["ram_gib"] == 128
    assert row["cpu"] == "AMD Ryzen 9 7950X"
    assert row["os"] == "Linux"
    assert row["quant"] == "NVFP4"
    assert row["kv"] == "fp16"
    gpu = row["gpus"][0]
    assert gpu["name"] == "RTX PRO 6000 Blackwell"
    assert gpu["vram_gib"] == 96
    assert gpu["power_w"] == 600
    assert gpu["pcie"] == "5.0 x16"
    assert gpu["sm_mhz"] == 2437
    assert gpu["mem_mhz"] == 2619
    assert "h2d_gbps" not in gpu
    assert row["prefill_16k_tps"] == 8000.0
    assert row["prefill_64k_tps"] == 5000.0
    assert row["decode_conv_tps"] == pytest.approx(100.0)
    assert row["decode_struct_tps"] == pytest.approx(50.0)
    assert row["decode_prose_tps"] == pytest.approx(200.0)
    assert row["decode_tps"] == pytest.approx(100.0)
    assert row["accept_conv_pct"] == pytest.approx(75.0)
    assert row["draft_len_conv"] == pytest.approx(2.0)
    # A real 0 % draft acceptance is a measured zero, not "not supplied".
    assert row["accept_prose_pct"] == 0.0
    assert "accept_prose_pct" not in out["not_supplied"]
    assert row["engine_args"] == "--gpu 0 --ctx 4096"
    assert row["notes"] == "standard parity cell"
    # No adapter query exists for these: omitted and honestly labelled.
    assert "ram_gbps" not in row
    assert out["not_supplied"]["ram_gbps"] == MISSING
    assert out["not_supplied"]["gpus[].h2d_gbps"] == MISSING
    # Canonical key order for the row and every GPU.
    assert list(row) == [k for k in ROW_ORDER if k in row]
    assert list(gpu) == [k for k in GPU_ORDER if k in gpu]
    # PLE row-cache values stay missing; nothing invented.
    assert "ple_rc_hit_pct" in out["adapter_missing"]
    assert "ple_rc_fill_pct" in out["adapter_missing"]
    assert not any("ple" in key for key in row)


def test_missing_adapter_fields_are_not_supplied_not_zero():
    adapter = make_adapter()
    adapter["engine"]["build_commit"] = None
    adapter["engine"]["binary_version"] = None
    adapter["gpus"][0]["sampler"] = None
    adapter["missing"] += ["build_commit", "binary_version", "sampler"]
    assert validate_server_adapter(adapter) == []
    out = map_community_row(make_results(), adapter, submitter="tester")
    row = out["row"]
    assert out["can_export"] is False
    assert "commit" in out["missing_required"]
    assert "commit" not in row
    assert out["not_supplied"]["commit"] == MISSING
    # env.revision is not substituted for the missing Basalt build commit.
    assert row.get("commit") != "bb-rev"
    assert "engine_version" in out["missing_optional"]
    assert "engine_version" not in row
    assert out["not_supplied"]["engine_version"] == MISSING
    gpu = row["gpus"][0]
    for key in ("sm_mhz", "mem_mhz"):
        assert key not in gpu
        assert out["not_supplied"][f"gpus[0].{key}"] == MISSING


def test_mapping_refuses_unknown_model_and_bad_kv():
    results = make_results()
    results["env"]["model"] = "mock"
    out = map_community_row(results, make_adapter(), submitter="tester")
    assert out["can_export"] is False
    assert "model" in out["missing_required"]
    assert "model" not in out["row"]
    assert any("MODELS" in reason for reason in out["refusals"])

    adapter = make_adapter()
    adapter["engine"]["kv"] = "bogus"
    out2 = map_community_row(make_results(), adapter, submitter="tester")
    assert out2["can_export"] is False
    assert "kv" in out2["missing_required"]
    assert "kv" not in out2["row"]
    assert any("KV_FORMATS" in reason for reason in out2["refusals"])


def test_lowercase_model_id_resolves_to_registry_name():
    results = make_results()
    results["env"]["model"] = "qwen4-35b-a3b"
    out = map_community_row(results, make_adapter(), submitter="tester")
    assert out["row"]["model"] == "Qwen4-35B-A3B"
    assert out["can_export"] is True


def test_prefill_mapping_refuses_client_pp_tps_without_cold_engine_timings():
    results = make_results()
    for row in results["prefill"]:
        row.pop("timings")
    out = map_community_row(results, make_adapter(), submitter="tester")
    assert out["can_export"] is False
    for key in ("prefill_16k_tps", "prefill_64k_tps"):
        assert key in out["missing_required"]
        assert key not in out["row"]
        assert out["not_supplied"][key] == MISSING
    assert any("pp_tps" in reason for reason in out["refusals"])

    # A warm pass (cache_n != 0 or cacheable) is not a cold prefill.
    warm = make_results()
    warm["prefill"][0]["timings"]["cache_n"] = 12
    out2 = map_community_row(warm, make_adapter(), submitter="tester")
    assert "prefill_16k_tps" in out2["missing_required"]
    assert any("cache_n" in reason for reason in out2["refusals"])

    cacheable = make_results()
    cacheable["prefill"][0]["cacheable"] = True
    out3 = map_community_row(cacheable, make_adapter(), submitter="tester")
    assert "prefill_16k_tps" in out3["missing_required"]
    assert any("cacheable" in reason for reason in out3["refusals"])


def test_decode_mapping_never_falls_back_to_client_clocks():
    results = make_results()
    for recs in results["single_stream"].values():
        for rec in recs:
            rec.pop("timings")
            rec["decode_wall_ms"] = 1000.0
            rec["completion_tokens"] = 100
    out = map_community_row(results, make_adapter(), submitter="tester")
    assert out["can_export"] is False
    assert "decode_tps" in out["missing_required"]
    assert "decode_tps" not in out["row"]
    for fixture in ("conv", "struct", "prose"):
        assert f"decode_{fixture}_tps" not in out["row"]
        assert out["not_supplied"][f"decode_{fixture}_tps"] == MISSING


def test_optional_draft_fields_absent_are_omitted_not_zero():
    results = make_results()
    for recs in results["single_stream"].values():
        for rec in recs:
            for key in ("draft_n", "draft_n_accepted", "decode_windows"):
                rec["timings"].pop(key, None)
    out = map_community_row(results, make_adapter(), submitter="tester")
    assert out["can_export"] is True
    for fixture in ("conv", "struct", "prose"):
        for key in (f"accept_{fixture}_pct", f"draft_len_{fixture}"):
            assert key not in out["row"]
            assert key in out["missing_optional"]
            assert out["not_supplied"][key] == MISSING


def test_mapping_rejects_invalid_adapter():
    adapter = make_adapter()
    adapter["schema"] = "server-adapter/0"
    with pytest.raises(AdapterError):
        map_community_row(make_results(), adapter, submitter="tester")


def test_mapping_refuses_invalid_submitter_and_notes():
    out = map_community_row(make_results(), make_adapter(),
                            submitter="two words", notes="x" * 201)
    assert out["can_export"] is False
    assert "submitter" in out["missing_required"]
    assert "submitter" not in out["row"]
    assert any("notes" in reason for reason in out["refusals"])

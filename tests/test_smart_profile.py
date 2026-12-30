"""BBA-2: smart-run tier profiles (strict loader, no Config.load changes)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench.smart_profile import (
    ALLOWED_PLE_IO,
    REQUIRED_KEYS,
    SmartProfile,
    load_profile,
    load_profile_data,
    validate_profile,
)

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config"


def _valid_profile() -> dict:
    return {
        "stages": [1000, 4000, 16000],
        "output_tokens": 256,
        "output_rationale": "Short decode cap for quick smoke runs.",
        "categories": ["prose", "conv", "struct", "raw"],
        "replicates_min": 5,
        "replicates_max": 5,
        "request_timeout_s": 600,
        "ple_io": "direct",
    }


# --- bundled profiles -------------------------------------------------------

@pytest.mark.parametrize("name,stages,output,rmin,rmax,timeout", [
    ("smart-compact", [1000, 4000, 16000], 256, 5, 5, 600),
    ("smart-standard", [1000, 4000, 16000, 64000], 512, 5, 5, 900),
    ("smart-full", [1000, 4000, 16000, 64000, 250000], 1024, 3, 5, 1200),
])
def test_bundled_profile_loads_and_values(name, stages, output, rmin, rmax, timeout):
    p = load_profile(CONFIG / f"{name}.json")
    assert isinstance(p, SmartProfile)
    assert p.name == name
    assert p.stages == tuple(stages)
    assert p.output_tokens == output
    assert p.categories == ("prose", "conv", "struct", "raw")
    assert p.replicates_min == rmin
    assert p.replicates_max == rmax
    assert p.request_timeout_s == timeout
    assert p.ple_io in ALLOWED_PLE_IO
    assert p.ple_io == "direct"  # solo reference profiles: non-buffered per audit §2.3
    assert p.output_rationale.strip()


def test_all_bundled_profiles_are_valid():
    for name in ("smart-compact.json", "smart-standard.json", "smart-full.json"):
        data = json.loads((CONFIG / name).read_text())
        assert validate_profile(data, source=name) == []
        assert set(data.keys()) == set(REQUIRED_KEYS)


def test_bundled_profiles_cover_audit_values():
    compact = load_profile(CONFIG / "smart-compact.json")
    standard = load_profile(CONFIG / "smart-standard.json")
    full = load_profile(CONFIG / "smart-full.json")
    assert compact.stages == (1000, 4000, 16000)
    assert standard.stages == (1000, 4000, 16000, 64000)
    assert full.stages == (1000, 4000, 16000, 64000, 250000)
    assert (compact.output_tokens, standard.output_tokens, full.output_tokens) == (256, 512, 1024)
    assert (compact.replicates_min, compact.replicates_max) == (5, 5)
    assert (standard.replicates_min, standard.replicates_max) == (5, 5)
    assert (full.replicates_min, full.replicates_max) == (3, 5)


# --- strict validation / loader errors --------------------------------------

def test_typo_key_breaks_validation_and_load():
    data = _valid_profile()
    data["output_token"] = data.pop("output_tokens")  # typo
    issues = validate_profile(data, source="typo")
    assert any("unknown key: output_token" in i for i in issues)
    assert any("missing required key: output_tokens" in i for i in issues)
    with pytest.raises(ValueError) as exc:
        load_profile_data(data, source="typo")
    msg = str(exc.value)
    assert "output_token" in msg
    assert "output_tokens" in msg


def test_missing_output_rationale_breaks():
    data = _valid_profile()
    del data["output_rationale"]
    issues = validate_profile(data, source="missing-rationale")
    assert issues == ["missing-rationale: missing required key: output_rationale"]
    with pytest.raises(ValueError) as exc:
        load_profile_data(data, source="missing-rationale")
    assert "output_rationale" in str(exc.value)


def test_empty_output_rationale_breaks():
    data = _valid_profile()
    data["output_rationale"] = "   "
    issues = validate_profile(data, source="empty-rationale")
    assert any("output_rationale must be a non-empty string" in i for i in issues)
    with pytest.raises(ValueError):
        load_profile_data(data, source="empty-rationale")


def test_replicates_min_greater_than_max_breaks():
    data = _valid_profile()
    data["replicates_min"] = 6
    data["replicates_max"] = 5
    issues = validate_profile(data, source="bad-repl")
    assert any("replicates_min (6) must be <= replicates_max (5)" in i for i in issues)
    with pytest.raises(ValueError) as exc:
        load_profile_data(data, source="bad-repl")
    assert "replicates_min" in str(exc.value)


def test_replicates_max_one_is_allowed():
    # Audit: replicates_max=1 allowed (CV gate handled by later schema/gate tasks).
    data = _valid_profile()
    data["replicates_min"] = 1
    data["replicates_max"] = 1
    assert validate_profile(data) == []
    p = load_profile_data(data)
    assert (p.replicates_min, p.replicates_max) == (1, 1)


def test_stages_must_be_ascending():
    data = _valid_profile()
    data["stages"] = [4000, 1000, 16000]
    issues = validate_profile(data, source="order")
    assert any("strictly ascending" in i for i in issues)


def test_stages_must_be_positive_ints():
    data = _valid_profile()
    data["stages"] = [1000, 0, 16000]
    issues = validate_profile(data, source="zero")
    assert any("stages[1]" in i for i in issues)


def test_output_tokens_must_be_positive():
    data = _valid_profile()
    data["output_tokens"] = 0
    issues = validate_profile(data, source="out0")
    assert any("output_tokens must be a positive integer" in i for i in issues)


def test_ple_io_must_be_known_mode():
    data = _valid_profile()
    data["ple_io"] = "bufferred"  # typo
    issues = validate_profile(data, source="ple")
    assert any("ple_io must be one of" in i for i in issues)
    assert any("bufferred" in i for i in issues)


def test_unknown_extra_key_breaks():
    data = _valid_profile()
    data["max_tokens"] = 256
    issues = validate_profile(data, source="extra")
    assert any("unknown key: max_tokens" in i for i in issues)


def test_non_object_breaks():
    issues = validate_profile(["not", "a", "dict"], source="list")
    assert issues == ["list: profile must be a JSON object, got list"]
    with pytest.raises(ValueError):
        load_profile_data(["not", "a", "dict"], source="list")


def test_load_profile_reads_file(tmp_path):
    p = tmp_path / "smart-test.json"
    p.write_text(json.dumps(_valid_profile()))
    prof = load_profile(p)
    assert prof.name == "smart-test"
    assert prof.stages == (1000, 4000, 16000)


# --- parity/standard configs untouched -------------------------------------

def test_parity_and_standard_configs_unchanged():
    # BBA-2 acceptance: parity files and standard*.json must not be touched.
    # Git status is the authoritative check; this guards file presence/content.
    standard_names = sorted(p.name for p in CONFIG.glob("standard*.json"))
    parity_names = sorted(p.name for p in CONFIG.glob("*parity*.json"))
    smart_names = sorted(p.name for p in CONFIG.glob("smart-*.json"))
    assert "standard.json" in standard_names
    assert smart_names == ["smart-compact.json", "smart-full.json", "smart-standard.json"]
    # Sanity: standard configs still load via the existing Config loader.
    from betterbench.config import Config
    for name in standard_names:
        cfg = Config.load(CONFIG / name)
        assert cfg.timeout_s > 0
    # Parity/standard files must not carry smart-profile keys.
    for name in (*standard_names, *parity_names):
        data = json.loads((CONFIG / name).read_text())
        assert "ple_io" not in data
        assert "output_rationale" not in data

# --- Hy41 review follow-ups (BBA-2) ----------------------------------------
# request_timeout_s values 600/900/1200 are UNCALIBRATED assumptions (set before
# BBA-5). BBA-5 calibrates and enforces request_timeout_s >= 2x longest expected
# TTFT (audit BBA-5, 80/74 tok/s assumptions). No value change without BBA-5 evidence.


def test_stages_as_string_rejected():
    data = _valid_profile()
    data["stages"] = "1000,4000,16000"
    issues = validate_profile(data, source="type")
    assert any("stages must be a non-empty list" in i for i in issues)
    with pytest.raises(ValueError):
        load_profile_data(data, source="type")


def test_output_tokens_string_rejected():
    data = _valid_profile()
    data["output_tokens"] = "256"
    issues = validate_profile(data, source="type")
    assert any("output_tokens must be a positive integer" in i for i in issues)
    with pytest.raises(ValueError):
        load_profile_data(data, source="type")


def test_output_tokens_float_rejected():
    data = _valid_profile()
    data["output_tokens"] = 256.0
    issues = validate_profile(data, source="type")
    assert any("output_tokens must be a positive integer" in i for i in issues)
    with pytest.raises(ValueError):
        load_profile_data(data, source="type")


def test_request_timeout_missing_rejected():
    data = _valid_profile()
    del data["request_timeout_s"]
    issues = validate_profile(data, source="missing-timeout")
    assert issues == ["missing-timeout: missing required key: request_timeout_s"]
    with pytest.raises(ValueError) as exc:
        load_profile_data(data, source="missing-timeout")
    assert "request_timeout_s" in str(exc.value)


def test_request_timeout_zero_rejected():
    data = _valid_profile()
    data["request_timeout_s"] = 0
    issues = validate_profile(data, source="timeout0")
    assert any("request_timeout_s must be a positive number" in i for i in issues)
    with pytest.raises(ValueError):
        load_profile_data(data, source="timeout0")


def test_request_timeout_negative_rejected():
    data = _valid_profile()
    data["request_timeout_s"] = -1
    issues = validate_profile(data, source="timeoutneg")
    assert any("request_timeout_s must be a positive number" in i for i in issues)


def test_duplicate_stages_rejected():
    data = _valid_profile()
    data["stages"] = [1000, 4000, 4000]
    issues = validate_profile(data, source="dup")
    assert any("must not contain duplicates" in i for i in issues)
    with pytest.raises(ValueError):
        load_profile_data(data, source="dup")

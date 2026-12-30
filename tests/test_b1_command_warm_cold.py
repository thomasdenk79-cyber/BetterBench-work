"""B1 (Design-B1): env.command redaction and explicit env.warm_cold."""
from __future__ import annotations

import json

from betterbench.env import derive_warm_cold, fingerprint


def test_fingerprint_records_redacted_command_and_warm_cold():
    fp = fingerprint(
        "http://example/v1", "model",
        command=["betterbench", "run", "--api-key", "SECRET",
                 "--api-key-a=TOPSECRET", "--warmup", "2"],
        warm_cold="cold")
    dumped = json.dumps(fp)
    assert "SECRET" not in dumped and "TOPSECRET" not in dumped
    assert fp["command"] == [
        "betterbench", "run", "--api-key", "<redacted>",
        "--api-key-a=<redacted>", "--warmup", "2"]
    assert fp["warm_cold"] == "cold"
    for key in ("timestamp", "host", "os", "python", "endpoint", "model",
                "hardware_source", "revision"):
        assert key in fp


def test_warm_cold_is_derived_from_nonce_and_warmup():
    assert derive_warm_cold({"unique_nonce": True, "warmup": 3,
                             "prefill_cacheable": False}) == "cold"
    assert derive_warm_cold({"unique_nonce": False, "warmup": 1,
                             "prefill_cacheable": False}) == "cold"
    assert derive_warm_cold({"unique_nonce": False, "warmup": 2,
                             "prefill_cacheable": False}) == "warm"
    assert derive_warm_cold({"unique_nonce": True, "warmup": 2,
                             "prefill_cacheable": True}) == "warm"

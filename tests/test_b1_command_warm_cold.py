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


def _leak_free(fp, *secrets):
    dumped = json.dumps(fp)
    for s in secrets:
        assert s not in dumped, (s, dumped)


# --- R1: header flags (Name: Value) -----------------------------------------

def test_r1_header_sensitive_redacts_value_only():
    # space and = forms; value redacted, header name preserved
    fp = fingerprint("http://e/v1", "m",
                     command=["cmd", "--header", "Authorization: Bearer abc123"])
    assert fp["command"] == ["cmd", "--header", "Authorization: <redacted>"]
    _leak_free(fp, "abc123")

    fp2 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--header=Authorization: Bearer abc123"])
    assert fp2["command"] == ["cmd", "--header=Authorization: <redacted>"]
    _leak_free(fp2, "abc123")


def test_r1_header_multi_and_benign():
    # multi-header: sensitive redacted, benign unchanged
    argv = ["-H", "Authorization: Bearer x", "-H", "Accept: json",
            "-H", "Cookie: sid=y"]
    fp = fingerprint("http://e/v1", "m", command=argv)
    assert fp["command"] == [
        "-H", "Authorization: <redacted>", "-H", "Accept: json",
        "-H", "Cookie: <redacted>"]
    _leak_free(fp, "Bearer x", "sid=y")
    dumped = json.dumps(fp)
    assert "Accept: json" in dumped

    benign = ["-H", "Accept: json", "-H", "User-Agent: curl/7.68.0"]
    fp2 = fingerprint("http://e/v1", "m", command=benign)
    assert fp2["command"] == benign

    # single benign forms
    fp3 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--header", "Accept: application/json"])
    assert fp3["command"] == ["cmd", "--header", "Accept: application/json"]
    fp4 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--header=Accept: application/json"])
    assert fp4["command"] == ["cmd", "--header=Accept: application/json"]


# --- R1: whole-value secret flags -------------------------------------------

def test_r1_auth_cookie_proxyuser_u_whole_value():
    # no benign case for --proxy-user/-u/--cookie: whole-value redaction is intentional
    cases = [
        (["cmd", "--auth", "SECRET"], ["cmd", "--auth", "<redacted>"], "SECRET"),
        (["cmd", "--auth=SECRET"], ["cmd", "--auth=<redacted>"], "SECRET"),
        (["cmd", "--cookie", "sid=abc"], ["cmd", "--cookie", "<redacted>"], "sid=abc"),
        (["cmd", "--cookie=sid=abc"], ["cmd", "--cookie=<redacted>"], "sid=abc"),
        (["cmd", "--proxy-user", "u:p"], ["cmd", "--proxy-user", "<redacted>"], "u:p"),
        (["cmd", "--proxy-user=u:p"], ["cmd", "--proxy-user=<redacted>"], "u:p"),
        (["cmd", "-u", "alice:pw"], ["cmd", "-u", "<redacted>"], "alice:pw"),
    ]
    for argv, expected, secret in cases:
        fp = fingerprint("http://e/v1", "m", command=argv)
        assert fp["command"] == expected, argv
        _leak_free(fp, secret)


def test_r1_tokenizer_benign_unchanged():
    fp = fingerprint("http://e/v1", "m", command=["cmd", "--tokenizer", "foo"])
    assert fp["command"] == ["cmd", "--tokenizer", "foo"]


def test_r1_named_secret_flags_leak_one_form_each():
    # Nemotron gap: --authorization/--token/--secret/--password/--api-key* listed in R1
    cases = [
        (["cmd", "--authorization", "BearerTopSecret"],
         ["cmd", "--authorization", "<redacted>"], "BearerTopSecret"),
        (["cmd", "--authorization=BearerTopSecret"],
         ["cmd", "--authorization=<redacted>"], "BearerTopSecret"),
        (["cmd", "--token", "tok123secret"],
         ["cmd", "--token", "<redacted>"], "tok123secret"),
        (["cmd", "--token=tok123secret"],
         ["cmd", "--token=<redacted>"], "tok123secret"),
        (["cmd", "--secret", "s3cr3t"],
         ["cmd", "--secret", "<redacted>"], "s3cr3t"),
        (["cmd", "--secret=s3cr3t"],
         ["cmd", "--secret=<redacted>"], "s3cr3t"),
        (["cmd", "--password", "p@ss"],
         ["cmd", "--password", "<redacted>"], "p@ss"),
        (["cmd", "--password=p@ss"],
         ["cmd", "--password=<redacted>"], "p@ss"),
        (["cmd", "--api-key", "K1"],
         ["cmd", "--api-key", "<redacted>"], "K1"),
        (["cmd", "--api_key=K2"],
         ["cmd", "--api_key=<redacted>"], "K2"),
    ]
    for argv, expected, secret in cases:
        fp = fingerprint("http://e/v1", "m", command=argv)
        assert fp["command"] == expected, argv
        _leak_free(fp, secret)


# --- R1 proxy / user-agent (name not redacted; delegate to R3/R2) -----------

def test_r1_proxy_only_userinfo_redacted():
    fp = fingerprint("http://e/v1", "m",
                     command=["cmd", "--proxy", "http://u:p@proxy:3128"])
    assert fp["command"] == ["cmd", "--proxy", "http://<redacted>:<redacted>@proxy:3128"]
    _leak_free(fp, "u:p")

    fp2 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--proxy=http://u:p@squid:3128"])
    assert fp2["command"] == ["cmd", "--proxy=http://<redacted>:<redacted>@squid:3128"]
    _leak_free(fp2, "u:p")

    # benign: no userinfo
    fp3 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--proxy", "http://proxy:8080"])
    assert fp3["command"] == ["cmd", "--proxy", "http://proxy:8080"]


def test_r1_user_agent_not_redacted_by_name_only_r2():
    fp = fingerprint("http://e/v1", "m",
                     command=["cmd", "--user-agent", "curl/7.68.0"])
    assert fp["command"] == ["cmd", "--user-agent", "curl/7.68.0"]
    fp2 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--user-agent=Mozilla/5.0"])
    assert fp2["command"] == ["cmd", "--user-agent=Mozilla/5.0"]


# --- R2: auth-scheme value pattern -----------------------------------------

def test_r2_scheme_redacts_and_keeps_keyword():
    # --user-agent with scheme token: R2 applies (name not redacted) -> keyword kept
    fp = fingerprint("http://e/v1", "m",
                     command=["cmd", "--user-agent", "Bearer abc123def456"])
    assert fp["command"] == ["cmd", "--user-agent", "Bearer <redacted>"]
    _leak_free(fp, "abc123def456")

    # = form on unknown flag: R2 value-start
    fp2 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--custom-header=Basic dXNlcjpwYXNz"])
    assert fp2["command"] == ["cmd", "--custom-header=Basic <redacted>"]
    _leak_free(fp2, "dXNlcjpwYXNz")

    # unknown flag space form with header-shaped value: R2 header form
    fp3 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--custom-header", "X-Foo: Basic dXNlcjpwYXNz"])
    assert fp3["command"] == ["cmd", "--custom-header", "X-Foo: Basic <redacted>"]
    _leak_free(fp3, "dXNlcjpwYXNz")

    # --auth with scheme: R1 whole-value takes precedence (entire value redacted)
    fp4 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--auth", "Bearer abc123def456"])
    assert fp4["command"] == ["cmd", "--auth", "<redacted>"]
    _leak_free(fp4, "abc123def456")
    fp5 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--auth=Bearer abc123def456"])
    assert fp5["command"] == ["cmd", "--auth=<redacted>"]
    _leak_free(fp5, "abc123def456")


def test_r2_benign_prose_unchanged():
    benign = [
        ["cmd", "--note", "token budget 4096"],
        ["cmd", "--note=token budget 4096"],
        ["cmd", "--note", "auth token budget"],
        ["cmd", "--note", "basic example"],
        ["cmd", "--note", "basic auth"],
        ["cmd", "--reasoning", "basic"],
    ]
    for argv in benign:
        fp = fingerprint("http://e/v1", "m", command=argv)
        assert fp["command"] == argv, argv


def test_r2_header_form_on_non_sensitive_header_name():
    # Nemotron gap: R2 header-form catches scheme in non-sensitive header name
    fp = fingerprint("http://e/v1", "m",
                     command=["cmd", "--header", "X-Custom: Bearer abc123def456"])
    assert fp["command"] == ["cmd", "--header", "X-Custom: Bearer <redacted>"]
    _leak_free(fp, "abc123def456")


# --- R3: URL userinfo -------------------------------------------------------

def test_r3_url_userinfo_redacted():
    fp = fingerprint("http://e/v1", "m",
                     command=["cmd", "--url", "https://alice:s3cr3t@api.example/v1"])
    assert fp["command"] == [
        "cmd", "--url", "https://<redacted>:<redacted>@api.example/v1"]
    _leak_free(fp, "alice", "s3cr3t")

    fp2 = fingerprint("http://e/v1", "m",
                      command=["cmd", "--endpoint=http://u:p@host:8000"])
    assert fp2["command"] == ["cmd", "--endpoint=http://<redacted>:<redacted>@host:8000"]
    _leak_free(fp2, "u:p")


def test_r3_benign_urls_unchanged():
    benign = [
        ["cmd", "--url", "http://192.168.0.123:30032/v1"],
        ["cmd", "--url", "https://api.example/v1"],
        ["cmd", "--url", "http://host:8080/path@seg"],
    ]
    for argv in benign:
        fp = fingerprint("http://e/v1", "m", command=argv)
        assert fp["command"] == argv, argv

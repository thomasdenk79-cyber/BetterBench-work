"""Run fingerprint for reproducibility (plan §6.5).

Hardware is deliberately not detected: BetterBench usually runs on a different
machine from the inference server, so local CPU/GPU/memory would describe the
client, not the server. Record server hardware with ``--note`` instead.
Whatever the fingerprint does carry (host, os, python) is client-local and is
labelled as such with ``hardware_source: "client_local"`` so no reader can
mistake it for server-side provenance.

B1 adds two optional, additive provenance fields:

* ``command`` -- the effective argv as a list, with API-key/token/secret/
  password values redacted.  Never includes the API-key value.
* ``warm_cold`` -- explicit cache condition of the measured prompts, derived
  from the run config: ``warm`` only when the prompt is reused (``unique_nonce``
  is false or ``prefill_cacheable`` is true) and at least two warmup passes
  were configured; otherwise ``cold`` (fresh nonce per pass defeats the prefix
  cache).  The raw config (``warmup``, ``unique_nonce``, ``prefill_cacheable``)
  stays recorded alongside it.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any

_SECRET_FLAG = re.compile(
    r"(api[-_]?key|token|secret|password)", re.IGNORECASE)

# R1: explicit per-name sensitive flags (whole-value redaction). Case-insensitive
# exact names; api-key/api_key is a prefix family so --api-key-a still matches.
_SECRET_WHOLE_VALUE_NAMES = {
    "auth", "authorization", "cookie", "token", "secret", "password",
    "proxy-user",
}
_SECRET_API_KEY_PREFIX = re.compile(r"^api[-_]?key", re.IGNORECASE)
# R1: header flags whose value is "Name: Value" (redact only the value part
# when the header name is sensitive; otherwise leave to R2).
_HEADER_FLAGS = {"--header", "-H"}
_SENSITIVE_HEADER_NAMES = {
    "authorization", "proxy-authorization", "cookie", "set-cookie",
    "x-api-key", "api-key", "x-auth-token", "token", "secret", "password",
}
# R2: auth-scheme at value start or after a header ":", followed by a credential
# token (>=8 chars) and anchored to end. Keeps the scheme keyword.
_AUTH_SCHEME_VALUE = re.compile(
    r"^(\s*(?i:bearer|basic|digest|token)\s+)"
    r"([A-Za-z0-9+/=_.-]{8,})\s*$")
_AUTH_SCHEME_HEADER = re.compile(
    r"^(\s*[A-Za-z0-9-]+:\s*(?i:bearer|basic|digest|token)\s+)"
    r"([A-Za-z0-9+/=_.-]{8,})\s*$")
# R3: URL userinfo (user[:pass]@) in any argv token.
_URL_USERINFO = re.compile(
    r"([a-z][a-z0-9+.-]*://)([^/@\s:]+)(:[^/@\s]*)?@")


def _is_secret_whole_value_name(name: str) -> bool:
    n = name.lower()
    return n in _SECRET_WHOLE_VALUE_NAMES or bool(_SECRET_API_KEY_PREFIX.match(n))


def _redact_header_value(value: str) -> str:
    """R1 header rule + R2 fallback for a 'Name: Value' (or bare) header value."""
    if ":" in value:
        hname, _, _hval = value.partition(":")
        if hname.strip().lower() in _SENSITIVE_HEADER_NAMES:
            return f"{hname}: <redacted>"
        # Non-sensitive header name: still apply R2 header-form safety net.
        m = _AUTH_SCHEME_HEADER.match(value)
        if m:
            return m.group(1) + "<redacted>"
        return value
    # No ':' -> leave to R2 (value-start form may still catch a bare scheme).
    return _redact_auth_scheme(value)


def _redact_auth_scheme(value: str) -> str:
    """R2: redact auth-scheme credential at value start or header form."""
    m = _AUTH_SCHEME_VALUE.match(value)
    if m:
        return m.group(1) + "<redacted>"
    m = _AUTH_SCHEME_HEADER.match(value)
    if m:
        return m.group(1) + "<redacted>"
    return value


def _redact_url_userinfo(text: str) -> str:
    """R3: replace URL userinfo with <redacted> (keep scheme/host/path)."""
    def _repl(m: re.Match[str]) -> str:
        scheme = m.group(1)
        has_pass = m.group(3) is not None
        if has_pass:
            return f"{scheme}<redacted>:<redacted>@"
        return f"{scheme}<redacted>@"
    return _URL_USERINFO.sub(_repl, text)


def _redact_value(value: str) -> str:
    """Apply R2 then R3 to a non-secret-named value string."""
    return _redact_url_userinfo(_redact_auth_scheme(value))


def redact_command(argv: list[str] | tuple[str, ...] | None) -> list[str] | None:
    """Return argv as a list with secret values replaced by ``<redacted>``.

    R1 redacts whole values for explicit secret flag names (and header
    Name: Value payloads for sensitive header names). R2 redacts auth-scheme
    tokens (Bearer/Basic/Digest/Token + credential) at value start or in a
    header form. R3 redacts URL userinfo in every token. --proxy is never
    redacted by name (R3 only); --user-agent is never redacted by name (R2
    only). R4 (generic entropy) is intentionally not implemented here.
    """
    if argv is None:
        return None
    out: list[str] = []
    # redact_next: None | "whole" | "header" | "value"
    redact_next: str | None = None
    for item in argv:
        text = str(item)
        if redact_next == "whole":
            out.append("<redacted>")
            redact_next = None
            continue
        if redact_next == "header":
            out.append(_redact_url_userinfo(_redact_header_value(text)))
            redact_next = None
            continue
        if redact_next == "value":
            out.append(_redact_value(text))
            redact_next = None
            continue
        if text.startswith("-"):
            name, sep, value = text.partition("=")
            lname = name.lower()
            # -u short flag (R1 whole value)
            if name == "-u" or name == "-U":
                if sep:
                    out.append(f"{name}=<redacted>")
                else:
                    out.append(text)
                    redact_next = "whole"
                continue
            # R1: explicit whole-value secret names (includes --proxy-user,
            # excludes --proxy and --user-agent and --tokenizer by design).
            if lname.startswith("--") and _is_secret_whole_value_name(lname[2:]):
                if sep:
                    out.append(f"{name}=<redacted>")
                else:
                    out.append(text)
                    redact_next = "whole"
                continue
            # R1: header flags (-H/--header) parse Name: Value
            if name in _HEADER_FLAGS or lname == "--header":
                if sep:
                    out.append(f"{name}={_redact_url_userinfo(_redact_header_value(value))}")
                else:
                    out.append(text)
                    redact_next = "header"
                continue
            # Non-secret flag name: keep flag, but sanitize its =value (R2/R3).
            if sep:
                out.append(f"{name}={_redact_value(value)}")
                continue
            # Unknown flag (space form): do not consume the next token as a
            # value (it might be another flag). The next token will be processed
            # normally and still get R2/R3 as a positional/standalone value.
            out.append(text)
            continue
        # Positional / standalone token: apply R3 and R2.
        out.append(_redact_value(text))
    return out


def derive_warm_cold(cfg: Any) -> str:
    """Explicit warm/cold label for measured prompts (see module docstring)."""
    def get(key: str, default: Any) -> Any:
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    reused = get("unique_nonce", True) is False or bool(
        get("prefill_cacheable", False))
    warmup = get("warmup", 0) or 0
    return "warm" if reused and int(warmup) >= 2 else "cold"


def fingerprint(endpoint: str, model: str, extra: dict | None = None, *,
                command: list[str] | tuple[str, ...] | None = None,
                warm_cold: str | None = None) -> dict[str, Any]:
    fp = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "endpoint": endpoint,
        "model": model,
        # Everything above describes the machine BetterBench ran ON, not the
        # machine that served the tokens. Say so in the data, not only in docs.
        "hardware_source": "client_local",
        "revision": git_revision(),
    }
    if command is not None:
        fp["command"] = redact_command(command)
    if warm_cold is not None:
        fp["warm_cold"] = warm_cold
    if extra:
        # Never let caller-supplied metadata shadow a measured fact: --note
        # host=whatever must not overwrite the real host this ran on.
        clash = sorted(set(extra) & set(fp))
        if clash:
            raise ValueError(f"metadata keys collide with the environment "
                             f"fingerprint: {', '.join(clash)}")
        fp.update(extra)
    return fp


def content_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def git_revision() -> str | None:
    """The git commit this package tree sits on, or None (reported, never
    guessed). A wheel install has no .git — None is the honest answer there,
    and the report warns about it instead of staying silent. The revision is
    reported only when this imported package file is actually tracked by
    that repository; an enclosing unrelated checkout must not claim it."""
    try:
        here = Path(__file__).resolve().parent
        top_out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5)
        if top_out.returncode != 0:
            return None
        top = Path(top_out.stdout.strip()).resolve()
        rel = Path(__file__).resolve().relative_to(top)
        tracked = subprocess.run(
            ["git", "-C", str(top), "ls-files", "--error-unmatch", "--",
             str(rel)],
            capture_output=True, text=True, timeout=5)
        if tracked.returncode != 0:
            return None
        out = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        rev = out.stdout.strip() if out.returncode == 0 else ""
        if not rev:
            return None
        # Uncommitted changes are not the recorded commit: mark the tree dirty
        # instead of silently attributing a modified tree to the clean SHA.
        dirty = subprocess.run(
            ["git", "-C", str(top), "status", "--porcelain", "--",
             "betterbench", "config", "tests", "tools", "pyproject.toml"],
            capture_output=True, text=True, timeout=5)
        if dirty.returncode != 0:
            return None
        if dirty.stdout.strip():
            rev += "-dirty"
        return rev
    except Exception:
        return None


def corpus_content_hash(corpus: dict, synthetic: dict | None = None) -> str:
    """Full 64-hex SHA-256 over the corpus and optional synthetic descriptors.

    Every loaded prompt object (messages, caps, buckets) is canonically
    serialized. ``synthetic`` is a stable, versioned descriptor of the prompt
    generators actually selected by the run; it deliberately excludes random
    nonces and server-generated replies. Omitting it preserves the legacy
    corpus-only digest byte-for-byte.

    Schema-3 compatibility: old envelopes remain valid and renderable. Hashes
    from old synthetic-phase runs were corpus-only, however, and are not directly
    comparable with new hashes that include synthetic descriptors.
    """
    corpus_payload = {c: [p.__dict__ if hasattr(p, "__dict__") else p
                          for p in ps] for c, ps in sorted(corpus.items())}
    payload = corpus_payload if synthetic is None else {
        "corpus": corpus_payload,
        "synthetic": synthetic,
    }
    canon = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()

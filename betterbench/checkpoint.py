"""Per-session checkpointing for ``smart-run`` (BBA-6).

Every completed session is appended as one JSON line to
``measurements.jsonl`` and immediately flushed and ``fsync``-ed.  A crash can
therefore cost at most the running session.  Writes happen only after a
session is complete, never while a request is in flight.

Resume is deliberately strict: it is allowed only when the profile hash,
model, endpoint, binary SHA-256 and pack SHA-256 of the new run match the
checkpoint identity, and every one of those values is present.  A missing SHA
refuses resume instead of guessing.  An incomplete last line (interrupted
write) is reported and ignored; all complete earlier lines are kept.

Field names for the profile hash are defined here as an assumption until the
BBA-2 profile module (Iceman) lands: an explicit non-empty ``profile_hash``
key in a profile dict wins, otherwise the SHA-256 of the canonical JSON of the
profile dict is used.  A plain string profile label is hashed as
``sha256("profile:" + label)`` so it can still participate in the gate.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .atomic_io import _atomic_write

CHECKPOINT_FILENAME = "measurements.jsonl"
IDENTITY_FIELDS = (
    "profile_hash", "model", "endpoint", "binary_sha256", "pack_sha256",
)


class ResumeRefused(ValueError):
    """Raised when ``--resume`` cannot be proven safe."""


def profile_hash(profile) -> str | None:
    """Deterministic profile hash; ``None`` when no profile is supplied."""
    if profile is None:
        return None
    # Contract with BBA-2 ``smart_profile.SmartProfile`` (without importing
    # it): its ``as_dict()`` provides the canonical profile payload.  Iceman's
    # module currently exposes no dedicated profile_hash field, so hashing the
    # canonical JSON of that payload is the integration contract.
    as_dict = getattr(profile, "as_dict", None)
    if not isinstance(profile, (dict, str)) and callable(as_dict):
        try:
            converted = as_dict()
        except Exception:
            converted = None
        if isinstance(converted, dict):
            profile = converted
    if isinstance(profile, dict):
        explicit = profile.get("profile_hash")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        canonical = json.dumps(profile, sort_keys=True,
                               separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()
    if isinstance(profile, str):
        text = profile.strip()
        if not text:
            return None
        return hashlib.sha256(f"profile:{text}".encode("utf-8")).hexdigest()
    canonical = json.dumps(profile, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_identity(*, profile=None, model: str, endpoint: str,
                   binary_sha256: str | None = None,
                   pack_sha256: str | None = None,
                   profile_hash_value: str | None = None) -> dict:
    """Identity block stored with every checkpoint line."""
    def _text(value):
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    ph = _text(profile_hash_value) or profile_hash(profile)
    return {
        "profile_hash": ph,
        "model": _text(model),
        "endpoint": _text(endpoint),
        "binary_sha256": _text(binary_sha256),
        "pack_sha256": _text(pack_sha256),
    }


def identity_missing(identity: dict | None) -> list[str]:
    """All missing required identity fields (SHAs and run coordinates)."""
    if not isinstance(identity, dict):
        return list(IDENTITY_FIELDS)
    return [name for name in IDENTITY_FIELDS
            if not (isinstance(identity.get(name), str)
                    and identity.get(name).strip())]


def check_resume_identity(current: dict, existing: dict | None) -> list[str]:
    """Return refusal reasons; empty list means resume is allowed."""
    reasons: list[str] = []
    missing = identity_missing(current)
    if missing:
        reasons.append(
            "resume refused: missing required identity field(s): "
            + ", ".join(missing))
    if not isinstance(existing, dict):
        reasons.append("resume refused: checkpoint carries no identity")
    else:
        existing_missing = identity_missing(existing)
        if existing_missing:
            reasons.append(
                "resume refused: checkpoint identity missing field(s): "
                + ", ".join(existing_missing))
        for name in IDENTITY_FIELDS:
            if name in missing or name in existing_missing:
                continue
            if current.get(name) != existing.get(name):
                reasons.append(
                    f"resume refused: {name} differs "
                    f"(checkpoint={existing.get(name)!r}, "
                    f"current={current.get(name)!r})")
    return reasons


def reset_checkpoint(path: str | Path) -> None:
    """Start a fresh checkpoint (truncate any previous file)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8"):
        pass


def _fsync_dir(directory: Path) -> None:
    """Directory fsync so a newly created checkpoint entry is durable.

    Failures are never silent (BBA-7 integration requirement): the caller gets
    a RuntimeWarning naming the directory and OS error; the already-appended
    checkpoint line stays valid.
    """
    import warnings
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError as e:
        warnings.warn(
            f"checkpoint directory fsync skipped: cannot open {directory}: {e}",
            RuntimeWarning, stacklevel=2)
        return
    try:
        os.fsync(fd)
    except OSError as e:
        warnings.warn(
            f"checkpoint directory fsync failed for {directory}: {e}",
            RuntimeWarning, stacklevel=2)
    finally:
        os.close(fd)


def append_session_timed(path: str | Path, session: dict,
                         identity: dict) -> float:
    """Append one completed session; return non-negative persist time in ms.

    When the checkpoint file is newly created, its directory entry is fsynced
    once as well; otherwise a crash could lose the filename even though the
    file data was fsynced, breaking the "crash costs at most the running
    session" guarantee for session 1.
    """
    import time
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    created = not p.exists()
    record = {"identity": identity, "session": session}
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    t_start = time.perf_counter()
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    if created:
        _fsync_dir(p.parent)
    return max(0.0, (time.perf_counter() - t_start) * 1000.0)


def append_session(path: str | Path, session: dict, identity: dict) -> None:
    """Append one completed session as a single JSON line, flush + fsync."""
    append_session_timed(path, session, identity)

def read_checkpoint(path: str | Path) -> tuple[list[dict], list[str], dict | None]:
    """Read complete sessions, warnings and the stored identity.

    An incomplete last line (no trailing newline or invalid JSON) is reported
    in the warnings list and ignored.  Any other corrupt line is likewise
    reported and ignored rather than silently dropped.
    """
    p = Path(path)
    if not p.exists():
        return [], [], None
    raw = p.read_bytes()
    if not raw:
        return [], [], None
    warnings: list[str] = []
    parts = raw.split(b"\n")
    trailing_newline = raw.endswith(b"\n")
    if trailing_newline:
        parts = parts[:-1]
    sessions: list[dict] = []
    identity: dict | None = None
    for idx, chunk in enumerate(parts, start=1):
        is_last = idx == len(parts)
        if is_last and not trailing_newline:
            warnings.append(
                f"checkpoint {p}: incomplete last line ({len(chunk)} bytes) "
                "reported and ignored")
            continue
        if not chunk.strip():
            continue
        try:
            record = json.loads(chunk.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            label = "incomplete last line" if is_last else f"invalid line {idx}"
            warnings.append(
                f"checkpoint {p}: {label} reported and ignored ({e})")
            continue
        if not isinstance(record, dict) or not isinstance(
                record.get("session"), dict):
            warnings.append(
                f"checkpoint {p}: line {idx} has no session object; ignored")
            continue
        rec_identity = record.get("identity")
        if identity is None and isinstance(rec_identity, dict):
            identity = dict(rec_identity)
        elif (isinstance(rec_identity, dict)
              and isinstance(identity, dict)
              and rec_identity != identity):
            warnings.append(
                f"checkpoint {p}: line {idx} has a different identity; "
                "ignored for identity comparison")
        sessions.append(record["session"])
    return sessions, warnings, identity


def prepare_resume(path: str | Path, current_identity: dict
                   ) -> tuple[list[dict], list[str]]:
    """Validate resume gates and return existing sessions + warnings."""
    p = Path(path)
    if not p.exists():
        raise ResumeRefused(
            f"resume refused: checkpoint {p} does not exist")
    sessions, warnings, existing_identity = read_checkpoint(p)
    reasons = check_resume_identity(current_identity, existing_identity)
    if reasons:
        raise ResumeRefused("; ".join(reasons))
    return sessions, warnings


def write_document(path: str | Path, doc: dict) -> None:
    """Atomic end-document write (uses the shared ``_atomic_write``)."""
    _atomic_write(path, json.dumps(doc, indent=2))

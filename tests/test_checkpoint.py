"""Acceptance tests for BBA-6 checkpointing and resume."""
from __future__ import annotations

import asyncio
import json
import random
import time

import pytest

from betterbench import checkpoint, growing
from betterbench.checkpoint import (
    ResumeRefused,
    append_session,
    build_identity,
    check_resume_identity,
    prepare_resume,
    read_checkpoint,
)
from betterbench.growing import run_growing


PROFILE = {"name": "compact", "stages": [1024, 2048], "output_tokens": 16}
IDENTITY = build_identity(
    profile=PROFILE, model="mock", endpoint="http://127.0.0.1:1/v1",
    binary_sha256="a" * 64, pack_sha256="b" * 64)


def test_abort_after_session_2_keeps_both_and_resume_completes(server, tmp_path,
                                                               monkeypatch):
    cp = tmp_path / "measurements.jsonl"
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    opts = dict(stages=[1024], categories=["prose", "conv", "struct"],
                replicates=1, output_tokens=16, profile=PROFILE,
                checkpoint_path=cp, binary_sha256="a" * 64,
                pack_sha256="b" * 64, rng=random.Random(7))
    real_stream = growing.stream_chat
    calls = {"n": 0}

    async def crashing(endpoint, model, messages, **kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated crash at session 3")
        return await real_stream(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", crashing)
    with pytest.raises(RuntimeError):
        asyncio.run(run_growing(base, "mock", **opts))
    sessions, warnings, identity = read_checkpoint(cp)
    assert warnings == []
    assert [s["session_id"] for s in sessions] == ["r1-prose", "r1-conv"]
    assert identity["profile_hash"] == IDENTITY["profile_hash"]
    assert identity["model"] == IDENTITY["model"]
    assert identity["endpoint"] == base
    assert identity["binary_sha256"] == IDENTITY["binary_sha256"]
    assert identity["pack_sha256"] == IDENTITY["pack_sha256"]

    resume_calls = []

    async def spy(endpoint, model, messages, **kw):
        resume_calls.append(kw)
        return await real_stream(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", spy)
    opts2 = dict(opts)
    opts2["rng"] = random.Random(8)
    doc = asyncio.run(run_growing(base, "mock", resume=True, **opts2))
    assert doc["run"]["resumed"] is True
    assert [s["session_id"] for s in doc["sessions"]] == [
        "r1-prose", "r1-conv", "r1-struct"]
    # Fresh warmup first, then the single remaining session request.
    assert len(resume_calls) == 2
    assert resume_calls[0].get("prompt_id") == "resume-warmup"
    assert resume_calls[1].get("prompt_id") == "r1-struct-1k"
    sessions_after, warnings_after, _ = read_checkpoint(cp)
    assert warnings_after == []
    assert len(sessions_after) == 3


def test_incomplete_last_line_reported_and_ignored(tmp_path):
    cp = tmp_path / "measurements.jsonl"
    append_session(cp, {"session_id": "r1-prose", "measurements": []},
                   IDENTITY)
    with open(cp, "ab") as f:
        f.write(b'{"identity": {"profile_hash": "x"}, "ses')
    sessions, warnings, identity = read_checkpoint(cp)
    assert [s["session_id"] for s in sessions] == ["r1-prose"]
    assert len(warnings) == 1
    assert "incomplete last line" in warnings[0]
    assert identity == IDENTITY
    resumed, resume_warnings = prepare_resume(cp, IDENTITY)
    assert [s["session_id"] for s in resumed] == ["r1-prose"]
    assert len(resume_warnings) == 1


def test_changed_or_missing_sha_refuses_resume(tmp_path):
    cp = tmp_path / "measurements.jsonl"
    append_session(cp, {"session_id": "r1-prose", "measurements": []},
                   IDENTITY)
    changed = dict(IDENTITY)
    changed["binary_sha256"] = "c" * 64
    reasons = check_resume_identity(changed, IDENTITY)
    assert any("binary_sha256 differs" in r for r in reasons)
    with pytest.raises(ResumeRefused):
        prepare_resume(cp, changed)
    changed_pack = dict(IDENTITY)
    changed_pack["pack_sha256"] = "d" * 64
    with pytest.raises(ResumeRefused):
        prepare_resume(cp, changed_pack)
    missing = dict(IDENTITY)
    missing["pack_sha256"] = None
    reasons = check_resume_identity(missing, IDENTITY)
    assert any("missing required identity field" in r for r in reasons)
    with pytest.raises(ResumeRefused):
        prepare_resume(cp, missing)


def test_append_uses_fsync_and_single_json_line(tmp_path, monkeypatch):
    cp = tmp_path / "measurements.jsonl"
    calls = []
    real_fsync = checkpoint.os.fsync

    def spy(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(checkpoint.os, "fsync", spy)
    append_session(cp, {"session_id": "r1-prose", "measurements": []},
                   IDENTITY)
    assert len(calls) >= 1  # file fsync (+ directory fsync for a new file)
    raw = cp.read_text(encoding="utf-8")
    assert raw.endswith("\n") and raw.count("\n") == 1
    record = json.loads(raw)
    assert record["identity"] == IDENTITY
    assert record["session"]["session_id"] == "r1-prose"


def test_no_checkpoint_write_between_request_start_and_end(server, tmp_path,
                                                            monkeypatch):
    cp = tmp_path / "measurements.jsonl"
    base = server(ttft_ms=5.0, itl_ms=1.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    intervals = []
    real_stream = growing.stream_chat

    async def timed_stream(endpoint, model, messages, **kw):
        start = time.monotonic()
        try:
            return await real_stream(endpoint, model, messages, **kw)
        finally:
            intervals.append((start, time.monotonic()))

    writes = []
    real_append = checkpoint.append_session

    def timed_append(path, session, identity):
        writes.append(time.monotonic())
        return real_append(path, session, identity)

    monkeypatch.setattr(growing, "stream_chat", timed_stream)
    monkeypatch.setattr(growing.checkpoint_mod, "append_session", timed_append)
    asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose", "conv"], replicates=1,
        output_tokens=16, profile=PROFILE, checkpoint_path=cp,
        binary_sha256="a" * 64, pack_sha256="b" * 64,
        rng=random.Random(7)))
    assert len(intervals) == 4
    assert len(writes) == 2
    for wt in writes:
        for start, end in intervals:
            assert not (start <= wt <= end), (
                "checkpoint written while a request was running")
    # Each write follows the last request of its completed session.
    assert writes[0] >= intervals[1][1]
    assert writes[1] >= intervals[3][1]


def test_profile_hash_field_name_assumption():
    explicit = build_identity(profile={"profile_hash": "abc123"},
                              model="m", endpoint="e",
                              binary_sha256="a", pack_sha256="b")
    assert explicit["profile_hash"] == "abc123"
    canonical = build_identity(profile=PROFILE, model="m", endpoint="e",
                               binary_sha256="a", pack_sha256="b")
    again = build_identity(profile=dict(PROFILE), model="m", endpoint="e",
                           binary_sha256="a", pack_sha256="b")
    assert canonical["profile_hash"] == again["profile_hash"]
    assert canonical["profile_hash"] != explicit["profile_hash"]


def test_cli_resume_refuses_changed_sha_before_calibration(tmp_path):
    from betterbench.cli import main

    cp = tmp_path / "measurements.jsonl"
    append_session(cp, {"session_id": "r1-prose", "measurements": []},
                   IDENTITY)
    with pytest.raises(SystemExit) as exc:
        main(["smart-run", "--endpoint", "http://unused/v1", "--model", "mock",
              "--stages", "1k", "--categories", "prose",
              "--profile", "compact", "--checkpoint", str(cp),
              "--resume", "--binary-sha256", "c" * 64,
              "--pack-sha256", "b" * 64,
              "--out", str(tmp_path / "smart.json"), "--no-update-check"])
    assert "differs" in str(exc.value)
    assert not (tmp_path / "smart.json").exists()


def test_new_checkpoint_file_fsyncs_directory_once(monkeypatch, tmp_path):
    import os as os_mod

    cp = tmp_path / "measurements.jsonl"
    calls = []
    real_fsync = os_mod.fsync

    def spy(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os_mod, "fsync", spy)
    append_session(cp, {"session_id": "s1", "measurements": []}, IDENTITY)
    first = len(calls)
    append_session(cp, {"session_id": "s2", "measurements": []}, IDENTITY)
    second = len(calls)
    assert first >= 2          # file fsync + directory fsync
    assert second == first + 1  # only file fsync on append to existing file


def test_profile_hash_uses_as_dict_contract():
    class Profile:
        def as_dict(self):
            return {"stages": [1024], "output_tokens": 16,
                    "request_timeout_s": 600.0}

    plain = Profile().as_dict()
    assert (checkpoint.profile_hash(Profile())
            == checkpoint.profile_hash(plain))


def test_dir_fsync_error_warns_not_silent(monkeypatch, tmp_path):
    import os as os_mod

    cp = tmp_path / "measurements.jsonl"
    real_fsync = os_mod.fsync
    calls = {"n": 0}

    def fail_dir_fsync(fd):
        calls["n"] += 1
        if calls["n"] == 2:  # file fsync first, directory fsync second
            raise OSError("simulated directory fsync failure")
        return real_fsync(fd)

    monkeypatch.setattr(os_mod, "fsync", fail_dir_fsync)
    with pytest.warns(RuntimeWarning, match="directory fsync failed"):
        append_session(cp, {"session_id": "s1", "measurements": []}, IDENTITY)
    assert calls["n"] == 2
    # The session line is still readable despite the directory-fsync error.
    sessions, warnings_, _ = read_checkpoint(cp)
    assert [s["session_id"] for s in sessions] == ["s1"]

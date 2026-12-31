"""Result files are written atomically: text is put into a temp file in
the same directory, fsync'd, and renamed onto the target. A run that
dies mid-write must never leave behind a half-written file that a
reader would mistake for complete."""
from __future__ import annotations

import os
import threading

import pytest

from betterbench.atomic_io import atomic_create
from betterbench.cli import _atomic_write


def test_atomic_write_creates_parents_and_leaves_no_tmp(tmp_path):
    p = tmp_path / "a" / "b" / "results.json"
    atomic_create(p, "hello")
    assert p.read_text(encoding="utf-8") == "hello"
    assert list(p.parent.iterdir()) == [p]        # no .tmp residue, no extra files


def test_atomic_create_refuses_existing_target(tmp_path):
    """Create-new is the contract: an existing target is an error, never replaced."""
    p = tmp_path / "r.json"
    p.write_text("old complete results")
    with pytest.raises(FileExistsError):
        atomic_create(p, "new must not overwrite")
    assert p.read_text(encoding="utf-8") == "old complete results"
    assert not [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]


def test_atomic_write_keeps_the_old_file_when_the_write_fails(tmp_path, monkeypatch):
    """A failure mid-write (disk full here, simulated with a fsync raise)
    must not touch the existing target: the half-written bytes live in the
    gone .tmp, and the on-disk result stays exactly what it was before."""
    p = tmp_path / "results.json"
    p.write_text("old complete results")

    def boom(fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError):
        _atomic_write(p, "partial junk that must never land on the target")
    assert p.read_text(encoding="utf-8") == "old complete results"
    assert not [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]  # tmp cleaned up


def test_atomic_write_cleanups_the_tmp_when_replacement_fails(tmp_path, monkeypatch):
    """Even when the rename itself fails, the .tmp in the same directory must
    not be left dangling: it holds bytes that belong nowhere."""
    p = tmp_path / "r.json"
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("nope")))
    with pytest.raises(OSError):
        _atomic_write(p, "data")
    assert not [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]


def test_atomic_create_final_path_race_allows_exactly_one_winner(tmp_path, monkeypatch):
    """Two writers racing on the same new target: create-new must yield one
    winner and one FileExistsError; never a silent overwrite or corrupt mix."""
    p = tmp_path / "results.json"
    barrier = threading.Barrier(2, timeout=5)
    orig_link = os.link
    links = []

    def link(src, dst):
        links.append((str(src), str(dst)))
        barrier.wait()
        return orig_link(src, dst)

    monkeypatch.setattr(os, "link", link)
    errors = []
    contents = ("A" * 100_000, "B" * 100_000)

    def writer(text):
        try:
            atomic_create(p, text)
        except Exception as exc:  # keep both threads alive for the barrier
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(text,)) for text in contents]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert len(links) == 2
    assert len([e for e in errors if isinstance(e, FileExistsError)]) == 1
    assert len(errors) == 1
    assert p.read_text(encoding="utf-8") in contents
    assert not [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]


def test_atomic_create_rename_noreplace_fallback_is_also_create_new(tmp_path, monkeypatch):
    """When hard links are not permitted (EPERM), renameat2(RENAME_NOREPLACE)
    still creates exactly once and refuses an existing target."""
    import errno
    p = tmp_path / "r.json"
    monkeypatch.setattr(os, "link",
                        lambda *a: (_ for _ in ()).throw(
                            OSError(errno.EPERM, "no hard links")))
    atomic_create(p, "first")
    assert p.read_text(encoding="utf-8") == "first"
    with pytest.raises(FileExistsError):
        atomic_create(p, "second")
    assert p.read_text(encoding="utf-8") == "first"
    assert not [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]

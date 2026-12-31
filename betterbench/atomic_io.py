"""Atomic file write helper shared by the CLI and checkpoint module.

Moved out of ``cli.py`` for BBA-6: ``growing`` imports ``checkpoint`` which
needs ``_atomic_write`` for the end document.  Keeping the function in
``cli.py`` would create a ``cli -> growing -> checkpoint -> cli`` import cycle,
so it lives here and ``cli.py`` re-exports the same name.
"""
from __future__ import annotations

import ctypes
import errno
import os
import secrets
import sys
from pathlib import Path


def fsync_dir(directory: str | Path) -> None:
    """Best-effort directory fsync after creating/renaming an entry."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _rename_noreplace(src: Path, dst: Path) -> None:
    """Linux renameat2(RENAME_NOREPLACE) fallback when hard links are absent."""
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            AT_FDCWD = -100
            RENAME_NOREPLACE = 1
            rc = fn(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst),
                    RENAME_NOREPLACE)
            if rc == 0:
                return
            err = ctypes.get_errno()
            if err == errno.EEXIST:
                raise FileExistsError(f"target already exists: {dst}")
            raise OSError(err, os.strerror(err))
    raise OSError(errno.ENOSYS,
                  "no create-new rename primitive available on this platform")


def atomic_create(path: str | Path, data: str | bytes,
                  mode: int = 0o600) -> None:
    """Create a new file atomically, never overwriting an existing target.

    The temp file lives in the target directory, is opened with O_EXCL, fsynced
    and made visible with link()+unlink() (or renameat2 RENAME_NOREPLACE where
    hard links are unavailable). The target is therefore created exactly once
    even under a final-path race; an existing target raises FileExistsError.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"target already exists: {path}")
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    linked = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
            linked = True
            os.unlink(tmp)
        except FileExistsError:
            raise
        except OSError as e:
            if e.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS,
                           errno.EXDEV):
                _rename_noreplace(tmp, path)
                linked = True
            else:
                raise
        fsync_dir(path.parent)
    except BaseException:
        if not linked:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _atomic_write(path: str | Path, text: str) -> None:
    """Write `text` to `path`: a temp file in the same directory, fsync'd,
    then renamed onto the target. A run that dies mid-write therefore
    leaves neither a half-written file — the target is either old or
    complete new, never part of both — nor a stray temp file: the temp is
    cleaned up on failure. The temp name includes a random suffix so two
    writers in the same process never share a staging file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

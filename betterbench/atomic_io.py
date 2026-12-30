"""Atomic file write helper shared by the CLI and checkpoint module.

Moved out of ``cli.py`` for BBA-6: ``growing`` imports ``checkpoint`` which
needs ``_atomic_write`` for the end document.  Keeping the function in
``cli.py`` would create a ``cli -> growing -> checkpoint -> cli`` import cycle,
so it lives here and ``cli.py`` re-exports the same name.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path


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

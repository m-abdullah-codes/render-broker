"""Small state files shared by several render-broker processes (one per agent session).

On Windows a file can't be opened or replaced for the moment another process has it open: that is a
PermissionError which is over in milliseconds, so it is waited out here instead of failing the caller.
"""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

WAIT_S = 5.0


def _patiently(fn):
    end, pause = time.monotonic() + WAIT_S, 0.005
    while True:
        try:
            return fn()
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(pause)
            pause = min(pause * 2, 0.1)


def read_text(path: Path) -> str:
    """The file's text. A missing file is a FileNotFoundError; a file that stays locked is a PermissionError."""
    return _patiently(lambda: path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    """Replaces the file as a whole: readers see the old text or the new one, never a part of it."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")  # never shared with another process
    try:
        tmp.write_text(text, encoding="utf-8")
        _patiently(lambda: os.replace(tmp, path))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

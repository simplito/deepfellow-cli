# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""File helpers."""

import os
import stat
import tempfile
from pathlib import Path


def _replace_file(path: Path, content: str, mode: int | None) -> None:
    """Write `content` to a temp file next to `path` (created 0600), set `mode` if given, and rename it over `path`."""
    fd, tmp_path_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(content)
        if mode is not None:
            tmp_path.chmod(mode)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_private_file(path: Path, content: str) -> None:
    """Write `content` to `path` readable and writable by the owner only (0600), regardless of umask.

    Writes to a temp file in the same directory (`tempfile.mkstemp` creates it with 0600) and atomically
    renames it over `path`, so an existing file with broader permissions ends up narrowed too and a crash
    mid-write (OOM kill, Ctrl+C, power loss) cannot leave a truncated file. On Windows POSIX permission bits
    have no effect, which is harmless.

    Args:
        path: Destination file.
        content: Text to write.
    """
    _replace_file(path, content, None)


def write_file_atomically(path: Path, content: str) -> None:
    """Write `content` to `path` so that a crash or a signal mid-write never leaves a truncated file.

    Like `write_private_file()`, but keeps the permissions of an existing `path`, and gives a new
    one the permissions `Path.write_text()` would (`0666` less the umask).

    Args:
        path: Destination file.
        content: Text to write.
    """
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    _replace_file(path, content, mode)

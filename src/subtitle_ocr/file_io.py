"""Publish complete UTF-8 files from unique, same-directory temporary files."""

from __future__ import annotations

import errno
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_text_atomic(path: Path, content: str, *, overwrite: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    )
    source = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        if overwrite:
            source.replace(path)
        else:
            try:
                # Publish only if the name is still free, even across processes.
                os.link(source, path)
            except OSError as exc:
                if exc.errno not in {errno.ENOSYS, errno.ENOTSUP, errno.EPERM, errno.EINVAL}:
                    raise
                # FAT/exFAT shares cannot link. Keep exclusive creation there.
                with path.open("x", encoding="utf-8", newline="\n") as out:
                    out.write(content)
        return path
    finally:
        source.unlink(missing_ok=True)

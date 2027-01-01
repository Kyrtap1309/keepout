"""The cache of downloaded data: its location and verified atomic writes.

Every cached file has a pinned SHA-256 digest; a file is written under a
unique temporary name and renamed into place only once its digest matches,
so the cache never uses a partial or unverified file (:func:`store`). Bytes
already in memory are written the same way, without a digest to match
(:func:`store_bytes`). A hard kill (SIGKILL, power loss) mid-write can leave
the temporary ``.part`` file behind; it is never read.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import platformdirs

from keepout._environment import CACHE_DIR_VARIABLE
from keepout.errors import ChecksumMismatch

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from keepout.sources._http import Sink

__all__ = [
    "cache_dir",
    "has_digest",
    "store",
    "store_bytes",
    "store_json",
]


def cache_dir(given: Path | None = None) -> Path:
    """Root cache directory for downloaded reference data.

    ``given`` if not ``None``, else ``$KEEPOUT_CACHE_DIR`` if set, else the
    platform's user cache directory for keepout (on Linux
    ``$XDG_CACHE_HOME/keepout`` or ``~/.cache/keepout``; on macOS
    ``~/Library/Caches/keepout``). The directory is not created here.
    """
    if given is not None:
        return given
    override = os.environ.get(CACHE_DIR_VARIABLE)
    if override:
        return Path(override)
    return platformdirs.user_cache_path("keepout")


def sha256_of(path: Path) -> str:
    """The SHA-256 (hex) of the file at ``path``.

    Raises
    ------
    OSError
        If the file cannot be read.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def has_digest(path: Path, sha256: str) -> bool:
    """Whether ``path`` is a file with SHA-256 digest ``sha256``."""
    return path.is_file() and sha256_of(path) == sha256


class _Hashing:
    """A sink that hashes what it writes to ``stream``."""

    def __init__(self, stream: Sink) -> None:
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data: bytes, /) -> object:
        self.digest.update(data)
        return self.stream.write(data)


def store(
    target: Path, write: Callable[[Sink], object], sha256: str, source: str
) -> None:
    """Write ``target`` atomically, keeping it only if its SHA-256 hex digest
    is ``sha256``; parent directories are created.

    ``write`` writes the contents to the sink it is given. ``source`` is where
    they come from, for the error message.

    Raises
    ------
    ChecksumMismatch
        If the contents do not have digest ``sha256``; ``target`` is then left
        unchanged.
    """

    def check(actual: str) -> None:
        if actual != sha256:
            raise ChecksumMismatch(f"{source}: expected sha256 {sha256}, got {actual}")

    _write(target, write, check)


def store_bytes(target: Path, data: bytes) -> str:
    """Write ``data`` to ``target`` atomically, as :func:`store` does, and
    return its SHA-256 hex digest: there is none to check it against."""
    return _write(target, lambda sink: sink.write(data))


def store_json(target: Path, record: Mapping[str, object]) -> str:
    """Write ``record`` to ``target`` atomically, as indented JSON text; the
    SHA-256 hex digest of the text."""
    return store_bytes(target, (json.dumps(record, indent=2) + "\n").encode())


def _write(
    target: Path,
    write: Callable[[Sink], object],
    check: Callable[[str], None] | None = None,
) -> str:
    """The atomic write of ``target``: the SHA-256 hex digest of what was
    written, which ``check`` may refuse.

    If ``write`` or ``check`` raises, ``target`` is left unchanged.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary name, so concurrent writers never share a partial file.
    descriptor, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".part"
    )
    partial = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            hashing = _Hashing(stream)
            write(hashing)
        actual = hashing.digest.hexdigest()
        if check is not None:
            check(actual)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return actual

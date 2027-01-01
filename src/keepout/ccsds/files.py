"""Message files: UTF-8 text, gzip-compressed or not.

:func:`gunzip` (with its bomb guard) also serves the downloads of
:mod:`keepout.sources`.
"""

from __future__ import annotations

import gzip
import io
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from keepout.ccsds.message import Family

__all__ = [
    "BOM",
    "GzipError",
    "decode_file",
    "gunzip",
    "is_xml",
    "read_file",
    "strip_bom",
]

_GZIP_MAGIC: Final = b"\x1f\x8b"

BOM: Final = "\ufeff"
"""The Unicode byte-order mark, which some files start with."""


class GzipError(ValueError):
    """Data that is not intact gzip data, or inflates past its limit."""


def strip_bom(text: str) -> str:
    """``text`` without its leading byte-order mark, if it has one."""
    return text.removeprefix(BOM)


def is_xml(text: str) -> bool:
    """Whether a message's text, without a byte-order mark, is XML: its first
    non-blank character is ``<``."""
    return text.lstrip().startswith("<")


def read_file(path: str | Path, family: Family) -> str:
    """The text of a UTF-8 file, decompressed first if it is gzip data.

    gzip data is recognised by its magic bytes, whatever the file name. A
    byte-order mark is ignored.

    Parameters
    ----------
    path
        File to read.
    family
        The message family, whose parse error a broken file raises.

    Returns
    -------
    str
        The file's text, without a byte-order mark.

    Raises
    ------
    CcsdsParseError
        The family's, if the file is broken gzip data or not UTF-8 text.
    """
    return decode_file(Path(path).read_bytes(), path, family)


def gunzip(data: bytes, max_bytes: int | None = None) -> bytes:
    """Gzip ``data`` decompressed, every member of it.

    Zero padding after a member is allowed, as :func:`gzip.decompress` allows
    it. Nothing is inflated past ``max_bytes`` (None for no limit), so a small
    "gzip bomb" cannot exhaust memory.

    Raises
    ------
    GzipError
        If the data is not intact gzip data or decompresses to more than
        ``max_bytes``.
    """
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as file:
            out = file.read(-1 if max_bytes is None else max_bytes + 1)
    except (OSError, EOFError, zlib.error) as exc:
        raise GzipError(f"invalid gzip data: {exc}") from exc
    if max_bytes is not None and len(out) > max_bytes:
        raise GzipError(f"larger than {max_bytes} bytes once decompressed")
    return out


def decode_file(
    data: bytes, path: str | Path, family: Family, *, max_bytes: int | None = None
) -> str:
    """The text of a file's bytes, as :func:`read_file` reads them.

    ``path`` is for the error message. ``max_bytes`` limits the file and, for
    gzip data, what it decompresses to (None for no limit); nothing is inflated
    past it.

    Raises
    ------
    CcsdsParseError
        The family's, if the data is broken gzip data, not UTF-8 text, or
        larger than ``max_bytes`` (before or after decompression).
    """
    if max_bytes is not None and len(data) > max_bytes:
        raise family.parse_error(f"{path}: larger than {max_bytes} bytes")
    if data.startswith(_GZIP_MAGIC):
        try:
            data = gunzip(data, max_bytes)
        except GzipError as exc:
            raise family.parse_error(f"{path}: {exc}") from exc
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise family.parse_error(f"{path}: not UTF-8 text: {exc}") from exc

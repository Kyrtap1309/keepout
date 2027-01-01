"""Errors for downloads that are not in the format a source should send."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NoReturn

from keepout.errors import OmmParseError, SourceFormatError

if TYPE_CHECKING:
    from collections.abc import Callable

    from keepout.omm.model import Omm

__all__ = ["FORMAT_EXCERPT_BYTES", "omm_reader", "refuse_format"]

FORMAT_EXCERPT_BYTES: Final = 60
"""Bytes of a download quoted when it is not what was expected."""


def refuse_format(
    source: str, expected: str, data: bytes, cause: Exception | None = None
) -> NoReturn:
    """A refusal of ``data`` from ``source`` (a URL or a service name) for not
    being ``expected`` (e.g. ``"OMM JSON"``), chained to ``cause`` if reading
    it failed.

    Raises
    ------
    SourceFormatError
        Always:
        ``<source> did not send <expected> (<cause>); it starts with b'...'``,
        quoting the first :data:`FORMAT_EXCERPT_BYTES` bytes.
    """
    because = "" if cause is None else f" ({cause})"
    error = SourceFormatError(
        f"{source} did not send {expected}{because}; "
        f"it starts with {data[:FORMAT_EXCERPT_BYTES]!r}"
    )
    if cause is None:
        raise error
    raise error from cause


def omm_reader(
    loads: Callable[[str], tuple[Omm, ...]], source: str, expected: str
) -> Callable[[bytes], tuple[Omm, ...]]:
    """A reader of the element sets in a download from ``source``: UTF-8 text
    parsed by ``loads``, an OMM reader such as
    :func:`~keepout.omm.celestrak.loads_json`.

    The reader raises :class:`~keepout.errors.SourceFormatError`
    (:func:`refuse_format`), naming ``source`` and the ``expected`` format, if
    the download is not UTF-8 or ``loads`` refuses it.
    """

    def read(data: bytes) -> tuple[Omm, ...]:
        try:
            return loads(data.decode("utf-8"))
        except (UnicodeDecodeError, OmmParseError) as exc:
            refuse_format(source, expected, data, exc)

    return read

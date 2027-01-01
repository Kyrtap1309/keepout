"""What the commands print and the status they exit with.

A command prints its result to standard output, as tables and text for
people or, with ``--json``, as one JSON document (:func:`show`). Errors go
to standard error as one line, ``Error: ...``, without a traceback
(:func:`fail`, :func:`reported`).
"""

from __future__ import annotations

import enum
import functools
import inspect
import json
import sys
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final, NoReturn, ParamSpec, TypeAlias, TypeVar

import typer
from rich import box
from rich.console import Console, RenderableType
from rich.table import Table

from keepout._text import (
    ASSUMED_COVARIANCES,
    duration_words,
    isot,
    minute,
    pc_text,
    plural,
    utc,
)
from keepout.cli.extras import missing_extra
from keepout.errors import HardBodyRadiusError, KeepoutError

if TYPE_CHECKING:
    from keepout.cdm import Cdm

__all__ = [
    "ASSUMED_COVARIANCES",
    "JSON_SCHEMA",
    "ExitCode",
    "JsonOut",
    "duration_words",
    "fail",
    "help_values",
    "isot",
    "minute",
    "needing_extra",
    "objects",
    "pc_text",
    "plural",
    "progress",
    "reported",
    "show",
    "table",
    "utc",
]


JSON_SCHEMA: Final = 1
"""The ``"schema"`` of every ``--json`` document: bumped on a breaking change
of the keys."""


class ExitCode(enum.IntEnum):
    """Exit status of ``keepout``."""

    OK = 0
    """Done."""
    ERROR = 1
    """A data, network or file error (a :class:`~keepout.errors.KeepoutError`
    or :class:`OSError`), a failed validation, or the ``cli`` extra missing."""
    USAGE = 2
    """A wrong command line (Typer's status for it)."""
    MANEUVER = 3
    """``keepout assess`` and ``keepout store add``: at least one event's
    decision is to maneuver."""
    NO_SAFE_BURN = 4
    """``keepout maneuver``: no burn exists, the burn given misses the target,
    or every burn brings an approach at red or the event's pair back above the
    target."""


JsonOut: TypeAlias = (
    "str | int | float | bool | Sequence[JsonOut] | Mapping[str, JsonOut] | None"
)
"""A value :func:`json.dumps` writes as JSON: what a command prints with
``--json``. Unlike :data:`keepout._types.JsonValue`, what :func:`json.loads`
returns (``dict`` and ``list``, to narrow with ``isinstance``), it takes any
sequence and mapping, so a command can pass tuples and read-only mappings."""


def show(payload: Mapping[str, JsonOut], *text: RenderableType, as_json: bool) -> None:
    """The output of a command: ``payload`` as JSON, after
    ``"schema": JSON_SCHEMA``, if ``as_json``; otherwise ``text`` for people.

    The text (strings, rich tables) is printed as is (no rich markup or emoji
    codes) and long lines are not broken. Unless standard output is a terminal,
    a table is printed at its full width.

    Raises
    ------
    ValueError
        If ``payload`` holds a NaN or an infinity (not valid JSON).
    """
    if as_json:
        document = {"schema": JSON_SCHEMA, **payload}
        typer.echo(json.dumps(document, indent=2, allow_nan=False))
        return
    console = Console(markup=False, emoji=False, highlight=False, soft_wrap=True)
    if not console.is_terminal:
        # Piped or redirected: each table whole, a row a line, not cut to
        # 80 columns.
        unbounded = console.options.update_width(sys.maxsize)
        widths = [
            console.measure(item, options=unbounded).maximum
            for item in text
            if isinstance(item, Table)
        ]
        console.width = max([console.width, *widths])
    for item in text:
        console.print(item)


@contextmanager
def progress(message: str) -> Generator[None]:
    """A spinner and ``message`` on standard error while in the context, if
    standard error is a terminal; nothing otherwise. Standard output is left
    alone, so a command's output, text or JSON, is the same either way."""
    if not sys.stderr.isatty():
        yield
        return
    from rich.live import Live
    from rich.spinner import Spinner

    spinner = Spinner("dots", text=message)
    with Live(
        spinner,
        console=Console(stderr=True),
        transient=True,
        redirect_stdout=False,
    ):
        yield


def fail(message: str, status: ExitCode = ExitCode.ERROR) -> NoReturn:
    """The end of a failed command: ``Error: message`` on standard error, then
    an exit with ``status``.

    Raises
    ------
    typer.Exit
        Always.
    """
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(status)


@contextmanager
def needing_extra(modules: Collection[str], hint: str) -> Generator[None]:
    """A block that imports ``modules``, the top-level packages of an extra:
    without the extra, it ends the command with ``hint``.

    Raises
    ------
    typer.Exit
        If the block cannot import a package of the extra: status 1.
    ModuleNotFoundError
        If it cannot import another module.
    """
    try:
        yield
    except ModuleNotFoundError as exc:
        if not missing_extra(exc, modules):
            raise
        fail(hint)


def objects(cdm: Cdm) -> str:
    """The pair of a CDM: ``"<object1> / <object2>"``."""
    return f"{cdm.object1.object_id} / {cdm.object2.object_id}"


def table(title: str) -> Table:
    """An empty table with a header rule and no borders, narrow enough for
    rows of events in 80 columns."""
    return Table(
        title=title,
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        collapse_padding=True,
    )


_P = ParamSpec("_P")
_R = TypeVar("_R")
_F = TypeVar("_F", bound=Callable[..., object])


def help_values(**values: object) -> Callable[[_F], _F]:
    """A decorator filling the ``{name}`` fields of a command's docstring, its
    ``--help``, with ``values``: the library's defaults, not copies of them."""

    def fill(command: _F) -> _F:
        if command.__doc__ is not None:  # None under python -OO
            command.__doc__ = command.__doc__.format_map(values)
        return command

    return fill


def _radius_hint(command: Callable[..., object]) -> str:
    """How a user of ``command`` gives the combined hard-body radius: the
    options it has for it (``--hbr``, ``hbr_m`` in ``--settings``)."""
    options = inspect.signature(command).parameters
    ways = [
        way
        for name, way in (
            ("hbr", "pass --hbr METRES"),
            ("settings", "set hbr_m in the --settings file"),
        )
        if name in options
    ]
    return " or ".join(ways) or "give HBR for both objects in the CDMs"


def reported(command: Callable[_P, _R]) -> Callable[_P, _R]:
    """``command``, reporting its keepout and file errors with :func:`fail`.

    A :class:`~keepout.errors.KeepoutError` or :class:`OSError` becomes
    ``Error: <message>`` and :attr:`ExitCode.ERROR`; anything else is a bug
    and keeps its traceback. A
    :class:`~keepout.errors.HardBodyRadiusError` keeps its detail with the
    command's own way to give the radius instead of the library's keyword
    argument. Every command is registered through it
    (:mod:`keepout.cli.app`).
    """
    hint = _radius_hint(command)

    @functools.wraps(command)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return command(*args, **kwargs)
        except HardBodyRadiusError as exc:
            fail(f"{exc.detail}: {hint}")
        except (KeepoutError, OSError) as exc:
            fail(str(exc))

    return run
